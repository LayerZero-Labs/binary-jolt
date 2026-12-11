//! The Jolt code table (specs/nullstar/jolt/J9-program.md J9.1-J9.2): halfword rows over
//! the code window from `RAM_START`, guest slots j < J_G, pool rows for sequence rows, zero rows elsewhere; templates
//! instantiated per site; every premise checked fail closed.

pub mod compile;
pub mod place;
pub mod premises;
pub mod sweep;
pub mod wvec;

use super::params::{ProgramRecord, Refusal};
use super::templates::TemplateProvider;
use super::types::ProgGroup;
use wvec::RowJ;

/// The code table of a program (2^w_f halfword rows). `Default` is the empty table (stage tests' placeholder).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct TableJ {
    /// Index width (2^w_f rows); w_pc = w_f + 1.
    pub w_f: u32,
    /// Guest slots and pool rows (J9.1).
    pub j_g: u64,
    pub r_pool: u64,
    /// The operation set P: the OR of `mop` over every row (P2J).
    pub ops: u16,
    /// SHA-256 over the rows in index order (pinned per external ELF by `tests/j4b1_table.rs`).
    pub digest: [u8; 32],
    pub(crate) modules: Vec<super::modules::Table>,
    rows: Vec<RowJ>,
}

impl TableJ {
    /// The table of Π with the templates of `providers` (A's J8 and C's J11/J12), every premise of J9.2 checked.
    /// Deterministic: a function of Π and the templates.
    pub fn build(
        record: &ProgramRecord,
        providers: &[&dyn TemplateProvider],
    ) -> Result<TableJ, Refusal> {
        // Rebuild the verifier image and its instruction starts from the original ELF.
        match &record.elf {
            Some(elf) => Self::build_elf(elf.bytes(), record, providers),
            None => Err(Refusal {
                row: "J9.2",
                why: "the record carries no ELF: the table builder needs the admission image"
                    .into(),
            }),
        }
    }

    /// The spec table (every template instruction provided) of the program whose ELF is `elf`.
    pub fn build_elf(
        elf: &[u8],
        record: &ProgramRecord,
        providers: &[&dyn TemplateProvider],
    ) -> Result<TableJ, Refusal> {
        Self::build_with(elf, record, providers, place::Unprovided::Refuse).map(|(t, _)| t)
    }

    /// [`TableJ::build_elf`] with a policy for template instructions no provider answers: `Refuse` is the spec's table;
    /// `NonLive` makes them non-live rows (a stand-in until A's and C's providers land; not the spec table). Checks that
    /// `elf` is the record's program (its parsed image equals `record.image`, else Π1), sweeps the ELF's admission image
    /// (J9.2) and returns the instruction starts too, whose digest the full-mode key binds (J4.2).
    pub fn build_with(
        elf: &[u8],
        record: &ProgramRecord,
        providers: &[&dyn TemplateProvider],
        unprovided: place::Unprovided,
    ) -> Result<(TableJ, sweep::Starts), Refusal> {
        let parsed =
            crate::zkvm::jolt_eei::image::Image::parse(elf).map_err(|why| Refusal { row: "Π1", why })?;
        let same = |a: &crate::zkvm::jolt_eei::image::Image, b: &crate::zkvm::jolt_eei::image::Image| {
            (a.entry, a.text_start, a.text_end, a.program_end)
                == (b.entry, b.text_start, b.text_end, b.program_end)
                && a.sections == b.sections
                && a.loaded == b.loaded
        };
        if !same(&parsed, &record.image) {
            return Err(Refusal {
                row: "Π1",
                why: "the ELF is not the record's program image".into(),
            });
        }
        let admission = sweep::Starts {
            ranges: sweep::merged_ranges(&parsed.sections),
            starts: parsed.starts().iter().copied().collect(),
        };
        Self::build_admitted(record, &admission, providers, unprovided)
    }

    /// The table from the admission image's instruction starts `admission` (J9.2: `sweep::starts_from_elf`), which
    /// must be over the record's merged executable ranges. Crate-private: outside the crate the
    /// starts always come from the ELF through [`TableJ::build_with`], so no caller can skip J9.2's admission sweep.
    pub(crate) fn build_admitted(
        record: &ProgramRecord,
        admission: &sweep::Starts,
        providers: &[&dyn TemplateProvider],
        unprovided: place::Unprovided,
    ) -> Result<(TableJ, sweep::Starts), Refusal> {
        use crate::zkvm::jolt_eei::layout::RAM_START;
        let image = &record.image;
        if admission.ranges != sweep::merged_ranges(&image.sections) {
            return Err(Refusal {
                row: "J9.2",
                why: "the instruction starts are not over the record's ranges".into(),
            });
        }
        let starts = admission.clone();
        let pl = place::classify(image, &starts, RAM_START, providers, unprovided)?;
        let w_f = width_rule(pl.j_g, pl.r_pool)?;
        full_mode_bounds(record, w_f)?;
        let ctx = compile::GuestCtx::new(RAM_START, w_f + 1, record.layout.io_start());
        let rows = place::emit(&pl, w_f, &ctx)?;
        #[cfg(feature = "pcs-flock")]
        let modules = super::keccak_shout::program_modules(&rows, providers)?;
        #[cfg(not(feature = "pcs-flock"))]
        let modules = providers.iter().filter_map(|p| p.module()).collect();
        let ops = rows.iter().fold(0u16, |p, r| p | r.mop);
        let mut t = TableJ {
            w_f,
            j_g: pl.j_g,
            r_pool: pl.r_pool,
            ops,
            digest: [0; 32],
            modules,
            rows,
        };
        t.digest = t.compute_digest();
        premises::check(&t)?;
        premises::check_placement(&t, &pl, &ctx)?;
        premises::check_entry(&t, image.entry, image.text_start, image.text_end, &starts)?;
        Ok((t, starts))
    }

    /// The table digest: SHA-256 over u64_le(w_f), then every row in index order as its W vector at w_pc (4 × u64 LE)
    /// and its selectors q_kind, q_ld, q_st (one byte each). Not a transcript input (the full-mode
    /// key binds the image and the start map, J4.2); pinned per external ELF by `tests/j4b1_table.rs`.
    /// On a pool worker ([`parallel`]) the rows' bytes are laid out in parallel, [`DIGEST_BATCH`] rows at a time into one
    /// buffer, and each batch is hashed in order; elsewhere they are hashed a row at a time. The same bytes either way.
    fn compute_digest(&self) -> [u8; 32] {
        use rayon::prelude::*;
        use sha2::{Digest, Sha256};
        const ROWS: usize = 1 << 10;
        let w_pc = self.w_pc();
        let mut h = Sha256::new();
        h.update((self.w_f as u64).to_le_bytes());
        if !parallel(self.rows.len()) {
            let mut out = [0u8; DIGEST_ROW];
            for r in &self.rows {
                digest_row(&mut out, r, w_pc);
                h.update(out);
            }
            return h.finalize().into();
        }
        let mut bytes = vec![0u8; DIGEST_ROW * DIGEST_BATCH.min(self.rows.len())];
        for batch in self.rows.chunks(DIGEST_BATCH) {
            let bytes = &mut bytes[..DIGEST_ROW * batch.len()];
            bytes.par_chunks_mut(DIGEST_ROW * ROWS).zip(batch.par_chunks(ROWS)).for_each(|(out, rows)| {
                for (out, r) in out.chunks_exact_mut(DIGEST_ROW).zip(rows) {
                    digest_row(out.try_into().expect("a row's bytes"), r, w_pc);
                }
            });
            h.update(&*bytes);
        }
        h.finalize().into()
    }

    /// Compact module descriptors bound to this program table.
    pub fn modules(&self) -> &[super::modules::Table] {
        &self.modules
    }

    /// Every row, in index order (2^w_f).
    pub fn rows(&self) -> &[RowJ] {
        &self.rows
    }

    /// A table from given rows, for stage tests: rows beyond `rows.len()` up to 2^w_f are zero rows, P is the OR
    /// of `mop` over the rows, and the digest is zero.
    #[cfg(all(test, feature = "pcs-whir"))]
    pub(crate) fn from_rows(w_f: u32, mut rows: Vec<RowJ>, j_g: u64, r_pool: u64) -> TableJ {
        assert!(rows.len() <= 1 << w_f, "more rows than 2^w_f");
        let ops = rows.iter().fold(0u16, |a, r| a | r.mop);
        rows.resize(1 << w_f, RowJ::default());
        TableJ {
            w_f,
            j_g,
            r_pool,
            ops,
            digest: [0; 32],
            modules: Vec::new(),
            rows,
        }
    }

    pub fn w_pc(&self) -> u32 {
        self.w_f + 1
    }

    /// The row at index j < 2^w_f (zero rows included).
    pub fn row(&self, j: usize) -> &RowJ {
        &self.rows[j]
    }

    /// The row fetched at fetch coordinate pc_F (index pc_F[1..w_f+1]).
    pub fn fetch(&self, pc_f: u64) -> &RowJ {
        self.row(((pc_f >> 1) & ((1u64 << self.w_f) - 1)) as usize)
    }

    /// The bits of row j in column group `g` (rom0: W bits 0..127; rom1: the W bits between rom0 and `mop`;
    /// rom3: `mop`; q_kind, q_ld, q_st; the effective write address; the one-hot register selector views), column f
    /// at bit f.
    pub fn group(&self, g: ProgGroup, j: usize) -> u128 {
        wvec::group_bits(self.row(j), g, self.w_pc())
    }
}

/// Tables from this many rows on are digested and checked in parallel ([`parallel`]).
const PARALLEL_ROWS: usize = 1 << 14;

/// Whether a pass over a table of `rows` rows runs in parallel: a large table, on a worker of a rayon pool (the
/// prover's, where the program key is built), whose pool then runs it. On any other thread it runs on that thread: a
/// parallel iterator there would build rayon's global pool, which panics when the OS refuses its threads.
fn parallel(rows: usize) -> bool {
    rows >= PARALLEL_ROWS && rayon::current_thread_index().is_some()
}

/// A row's bytes in the digest: its W vector at w_pc (4 × u64 LE), then q_kind, q_ld, q_st.
const DIGEST_ROW: usize = 4 * 8 + 3;

/// The rows the parallel digest lays out at a time (2.2 MiB of bytes), whatever the table's size.
const DIGEST_BATCH: usize = 1 << 16;

fn digest_row(out: &mut [u8; DIGEST_ROW], r: &RowJ, w_pc: u32) {
    for (o, x) in out.chunks_exact_mut(8).zip(r.w_bits(w_pc)) {
        o.copy_from_slice(&x.to_le_bytes());
    }
    out[4 * 8..].copy_from_slice(&[r.q_kind, r.q_ld, r.q_st]);
}

/// J9.3: full-program mode (the verifier rebuilds the table) is admitted only for w_f <= 15 and an image of at most
/// 2^13 doublewords (N = ⌈program_size/8⌉, J9.5); outside, a typed refusal before the transcript (J14.4, Π7).
pub fn full_mode_bounds(record: &ProgramRecord, w_f: u32) -> Result<(), Refusal> {
    use super::params::ProgramMode;
    if record.mode != ProgramMode::Full {
        return Ok(());
    }
    if w_f > super::FULL_MODE_MAX_W_F {
        return Err(Refusal {
            row: "Π7",
            why: format!(
                "full-program mode with w_f = {w_f} > {}",
                super::FULL_MODE_MAX_W_F
            ),
        });
    }
    let n = record.config.program_size.div_ceil(8);
    if n > super::FULL_MODE_MAX_IMAGE_WORDS {
        return Err(Refusal {
            row: "Π7",
            why: format!(
                "full-program mode with an image of {n} > {} doublewords",
                super::FULL_MODE_MAX_IMAGE_WORDS
            ),
        });
    }
    Ok(())
}

/// The width rule (J9.1): w_f = max(W_F_MIN, ⌈log2(J_G + R_pool)⌉), refused above W_F_MAX (J14.4) with a typed error.
pub fn width_rule(j_g: u64, r_pool: u64) -> Result<u32, Refusal> {
    use crate::zkvm::prover::{W_F_MAX, W_F_MIN};
    let rows = j_g.checked_add(r_pool).ok_or_else(|| Refusal {
        row: "Π2",
        why: "row count overflows".into(),
    })?;
    let log = if rows <= 1 {
        0
    } else {
        64 - (rows - 1).leading_zeros()
    };
    let w_f = log.max(W_F_MIN);
    if w_f > W_F_MAX {
        return Err(Refusal {
            row: "Π2",
            why: format!("J_G + R_pool = {rows} needs w_f = {w_f} > {W_F_MAX}"),
        });
    }
    Ok(w_f)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::zkvm::jolt_eei::image::Image;
    use crate::zkvm::jolt_eei::layout::{Layout, MemConfig, RAM_START};
    use crate::zkvm::prover::params::{ElfBytes, ProgramMode};
    use crate::zkvm::prover::templates::{Exit, Imm, Provided, Reg, Site, Template, TemplateRow};
    use wvec::{kflag, kmode};

    /// A little-endian ELF64 RISC-V file: `.text` (PROGBITS, ALLOC | EXECINSTR) holding `text` at RAM_START (file
    /// offset 0x1000), then the `extra` sections (sh_type, sh_flags, address, bytes), then `.shstrtab`; entry RAM_START.
    fn elf_file(text: &[u8], extra: &[(u32, u64, u64, &[u8])]) -> Vec<u8> {
        let names = b"\0.text\0.extra\0.shstrtab\0";
        let mut f = vec![0u8; 0x1000];
        // (sh_name, sh_type, sh_flags, sh_addr, sh_offset, sh_size)
        let mut secs = vec![(0u32, 0u32, 0u64, 0u64, 0u64, 0u64)];
        secs.push((1, 1, 6, RAM_START, f.len() as u64, text.len() as u64));
        f.extend_from_slice(text);
        for &(sh_type, flags, addr, data) in extra {
            secs.push((7, sh_type, flags, addr, f.len() as u64, data.len() as u64));
            f.extend_from_slice(data);
        }
        secs.push((14, 3, 0, 0, f.len() as u64, names.len() as u64));
        f.extend_from_slice(names);
        f.resize(f.len().next_multiple_of(8), 0);
        let shoff = f.len() as u64;
        for &(name, sh_type, flags, addr, offset, size) in &secs {
            let mut h = [0u8; 64];
            h[0..4].copy_from_slice(&name.to_le_bytes());
            h[4..8].copy_from_slice(&sh_type.to_le_bytes());
            h[8..16].copy_from_slice(&flags.to_le_bytes());
            h[16..24].copy_from_slice(&addr.to_le_bytes());
            h[24..32].copy_from_slice(&offset.to_le_bytes());
            h[32..40].copy_from_slice(&size.to_le_bytes());
            f.extend_from_slice(&h);
        }
        f[0..7].copy_from_slice(b"\x7fELF\x02\x01\x01");
        f[16..18].copy_from_slice(&2u16.to_le_bytes()); // ET_EXEC
        f[18..20].copy_from_slice(&243u16.to_le_bytes()); // EM_RISCV
        f[20..24].copy_from_slice(&1u32.to_le_bytes());
        f[24..32].copy_from_slice(&RAM_START.to_le_bytes());
        f[40..48].copy_from_slice(&shoff.to_le_bytes());
        f[52..54].copy_from_slice(&64u16.to_le_bytes());
        f[58..60].copy_from_slice(&64u16.to_le_bytes());
        f[60..62].copy_from_slice(&(secs.len() as u16).to_le_bytes());
        f[62..64].copy_from_slice(&(secs.len() as u16 - 1).to_le_bytes());
        f
    }

    /// A program of 32-bit words at RAM_START (one text section), entry at its first word.
    fn record(words: &[u32]) -> ProgramRecord {
        record_with(words, &[])
    }

    /// [`record`] with `extra` sections in its ELF (see [`elf_file`]); the image is parsed from the ELF (J2's parser),
    /// and the ELF is the record's admission source (`ProgramRecord::elf`).
    fn record_with(words: &[u32], extra: &[(u32, u64, u64, &[u8])]) -> ProgramRecord {
        let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
        let elf = elf_file(&bytes, extra);
        let image = Image::parse(&elf).unwrap();
        let config = MemConfig {
            max_input_size: 4096,
            max_trusted_advice_size: 0,
            max_untrusted_advice_size: 0,
            max_output_size: 4096,
            stack_size: 4096,
            heap_size: 4096,
            program_size: image.program_size(),
        };
        let layout = Layout::new(&config).unwrap();
        ProgramRecord {
            image,
            elf: Some(ElfBytes::new(elf)),
            config,
            layout,
            mode: ProgramMode::Full,
            n_max: 20,
            mldsa: None,
        }
    }

    /// A provider answering ECALL with a three-row template (an IMM row, a load, a register jump).
    struct Ecall(TemplateRow);
    impl TemplateProvider for Ecall {
        fn name(&self) -> &'static str {
            "test ECALL"
        }
        fn provide(&self, site: &Site) -> Provided {
            if site.word != 0x0000_0073 {
                return Provided::NotMine;
            }
            let imm = RowJ {
                flags: kflag::LIVE | kflag::USE_IMM,
                mode: 1 << kmode::IMM,
                ..RowJ::default()
            };
            let jalr = RowJ {
                flags: kflag::LIVE | kflag::JUMP | kflag::JALR | kflag::USE_IMM,
                ..RowJ::default()
            };
            let row = |row, ra1, wd| TemplateRow {
                row,
                ra1,
                ra2: Reg::Cell(0),
                wd,
                imm: Imm::PcA,
                sink: false,
            };
            Provided::Template(Template {
                rows: vec![
                    row(imm, Reg::Cell(0), Reg::Cell(36)),
                    self.0,
                    TemplateRow {
                        imm: Imm::Const(0),
                        ..row(jalr, Reg::Cell(34), Reg::Cell(0))
                    },
                ],
                exit: Exit::RegisterJump,
            })
        }
    }

    fn load() -> TemplateRow {
        let ld = RowJ {
            flags: kflag::LIVE | kflag::MEM | kflag::LD | kflag::USE_IMM,
            ..RowJ::default()
        };
        TemplateRow {
            row: ld,
            ra1: Reg::Cell(34),
            ra2: Reg::Cell(0),
            wd: Reg::Cell(35),
            imm: Imm::Const(0),
            sink: false,
        }
    }

    /// The ELF of a `record`.
    fn elf_of(rec: &ProgramRecord) -> Vec<u8> {
        rec.elf.as_ref().unwrap().bytes().to_vec()
    }

    /// The admission-image sweep of a synthetic record (J9.2).
    fn admission(rec: &ProgramRecord) -> sweep::Starts {
        sweep::starts_from_elf(&elf_of(rec), &rec.image).unwrap()
    }

    fn build(rec: &ProgramRecord, providers: &[&dyn TemplateProvider]) -> Result<TableJ, Refusal> {
        TableJ::build_admitted(rec, &admission(rec), providers, place::Unprovided::Refuse)
            .map(|(t, _)| t)
    }

    const PROGRAM: [u32; 4] = [0x0010_0513, 0x0000_0073, 0x0000_0013, 0x0000_006f]; // addi, ecall, nop, j .

    #[test]
    fn only_jolt_decoded_starts_have_live_guest_rows() {
        // A 32-bit ADDI with a valid compressed NOP in its upper half.
        // A local ELF $d symbol marks the next NOP as data; $x resumes code.
        let mut symbols = vec![0u8; 24];
        for (name, offset) in [(1u32, 4), (4, 8)] {
            let mut symbol = [0u8; 24];
            symbol[..4].copy_from_slice(&name.to_le_bytes());
            symbol[6..8].copy_from_slice(&1u16.to_le_bytes());
            symbol[8..16].copy_from_slice(&(RAM_START + offset).to_le_bytes());
            symbols.extend_from_slice(&symbol);
        }
        let mut rec = record(&[0x0001_0013, 0x0000_0013, 0x0000_0013]);
        let text = &elf_of(&rec)[0x1000..0x100c];
        let mut elf = elf_file(text, &[(2, 0, 0, &symbols), (3, 0, 0, b"\0$d\0$x\0")]);
        let shoff = u64::from_le_bytes(elf[40..48].try_into().unwrap()) as usize;
        let symtab = shoff + 2 * 64;
        elf[symtab + 40..symtab + 44].copy_from_slice(&3u32.to_le_bytes());
        elf[symtab + 44..symtab + 48].copy_from_slice(&3u32.to_le_bytes());
        elf[symtab + 56..symtab + 64].copy_from_slice(&24u64.to_le_bytes());
        rec.image = Image::parse(&elf).unwrap();
        let decoded = jolt_program::image::decode_elf(&elf, jolt_tracer::emulator::GUEST_PROFILE).unwrap();
        let starts: Vec<_> = decoded.instructions.iter().map(|i| i.row().address as u64).collect();
        assert_eq!(starts, [RAM_START, RAM_START + 8]);
        rec.elf = Some(ElfBytes::new(elf));
        let table = TableJ::build(&rec, &[]).unwrap();
        for j in 0..table.j_g {
            assert_eq!(table.row(j as usize).flags & kflag::LIVE != 0, starts.contains(&(RAM_START + 2 * j)));
        }
    }

    #[test]
    fn ram_and_rom_use_jolts_preprocessed_section_bytes() {
        // A later SHT_NOTE replaces the second NOP with ADDI and initializes a data byte.
        let overlay = [0x13, 0x05, 0x10, 0, 0x42];
        let rec = record_with(&[0x13, 0x13], &[(7, 2, RAM_START + 4, &overlay)]);
        let elf = elf_of(&rec);
        let decoded = jolt_program::image::decode_elf(&elf, jolt_tracer::emulator::GUEST_PROFILE).unwrap();
        let ram = jolt_program::preprocess::RAMPreprocessing::preprocess(decoded.memory_init);
        let words = crate::zkvm::prover::program_slot::image_words(&rec.image);
        assert_eq!(words, [0x0010_0513_0000_0013, 0x42]);
        assert_eq!(words, ram.bytecode_words[..words.len()]);
        let expected = record(&[0x13, 0x0010_0513]);
        assert_eq!(TableJ::build(&rec, &[]).unwrap().rows(), TableJ::build(&expected, &[]).unwrap().rows());
        assert_eq!(crate::zkvm::prover::keygen::runtime_bytes(&rec)[4..9], overlay);
    }

    #[test]
    fn premise_mutations_are_refused() {
        let rec = record(&PROGRAM);
        // P_mem: a memory row without ld or store.
        let mut no_ld = load();
        no_ld.row.flags &= !kflag::LD;
        assert_eq!(build(&rec, &[&Ecall(no_ld)]).unwrap_err().row, "P_mem");
        // P_mem (b), (c) (security review D, V6): a store row without q_st, a row that writes RAM through q_st without
        // `store` (only `ld`), and a load into a register without `ld` (only `store`).
        let mut no_q_st = load();
        no_q_st.row.flags |= kflag::STORE;
        assert_eq!(build(&rec, &[&Ecall(no_q_st)]).unwrap_err().row, "P_mem");
        let mut hidden_store = load();
        hidden_store.row.q_st = 1 << 3;
        assert_eq!(build(&rec, &[&Ecall(hidden_store)]).unwrap_err().row, "P_mem");
        let mut load_without_ld = load();
        load_without_ld.row.flags = (load_without_ld.row.flags & !kflag::LD) | kflag::STORE;
        load_without_ld.row.q_st = 1 << 3;
        load_without_ld.row.mode = 1 << kmode::LOAD;
        assert_eq!(build(&rec, &[&Ecall(load_without_ld)]).unwrap_err().row, "P_mem");
    }

    /// The digest before batching: SHA-256 over u64_le(w_f), then each row's W words and selectors, a row at a time.
    fn streamed_digest(t: &TableJ) -> [u8; 32] {
        use sha2::{Digest, Sha256};
        let mut h = Sha256::new();
        h.update((t.w_f as u64).to_le_bytes());
        for r in &t.rows {
            for x in r.w_bits(t.w_pc()) {
                h.update(x.to_le_bytes());
            }
            h.update([r.q_kind, r.q_ld, r.q_st]);
        }
        h.finalize().into()
    }

    /// `n` rows whose every W field fits its width at w_pc, from a fixed seed.
    fn varied_rows(n: usize, w_pc: u32) -> Vec<RowJ> {
        let mut s = 0x9e37_79b9_7f4a_7c15u64;
        let mut next = move || {
            s = s.wrapping_add(0x9e37_79b9_7f4a_7c15);
            let z = (s ^ (s >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            let z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
            z ^ (z >> 31)
        };
        let reg = (1u64 << wvec::REG_BITS) - 1;
        let pc = (1u64 << (w_pc + 1)) - 1;
        (0..n)
            .map(|_| {
                let (a, b, c) = (next(), next(), next());
                let r = RowJ {
                    flags: a as u32,
                    scause: (a >> 32) as u8 & 0xf,
                    ra1: ((a >> 40) & reg) as u8,
                    ra2: ((a >> 48) & reg) as u8,
                    wd: ((a >> 56) & reg) as u8,
                    mode: (b as u16) & ((1 << kmode::COUNT) - 1),
                    imm: c,
                    pc4: ((b >> 16) & pc) as u32,
                    target: ((b >> 40) & pc) as u32,
                    mop: (c >> 7) as u16,
                    q_kind: (b >> 8) as u8,
                    q_ld: (c >> 24) as u8,
                    q_st: (c >> 40) as u8 & 0xf,
                };
                assert!(r.fits(w_pc));
                r
            })
            .collect()
    }

    fn table_of(w_f: u32, rows: Vec<RowJ>, j_g: u64, r_pool: u64) -> TableJ {
        TableJ { w_f, j_g, r_pool, ops: 0, digest: [0; 32], rows, modules: Vec::new() }
    }

    /// The batched digest is the streamed one at the batch boundaries (and below the parallel size), on a pool worker
    /// (laid out in parallel) and on a plain thread (a row at a time). Where the OS refuses the pool's threads, only the
    /// plain thread is checked.
    #[test]
    fn batched_digest_is_the_streamed_one() {
        let pool = rayon::ThreadPoolBuilder::new().num_threads(3).build().ok();
        let w_f = 17;
        let all = varied_rows(2 * DIGEST_BATCH + 1, w_f + 1);
        for n in [0, 1, PARALLEL_ROWS - 1, PARALLEL_ROWS, DIGEST_BATCH - 1, DIGEST_BATCH, DIGEST_BATCH + 1, 2 * DIGEST_BATCH + 1] {
            let t = table_of(w_f, all[..n].to_vec(), 0, 0);
            let want = streamed_digest(&t);
            assert_eq!(t.compute_digest(), want, "{n} rows, plain thread");
            if let Some(pool) = &pool {
                assert_eq!(pool.install(|| t.compute_digest()), want, "{n} rows, pool worker");
            }
        }
    }

    /// The premise check refuses the lowest failing row of a large table on a pool worker as on a plain thread, and
    /// passes the empty table. Where the OS refuses the pool's threads, only the plain thread is checked.
    #[test]
    fn premise_check_refuses_the_lowest_failing_row() {
        let pool = rayon::ThreadPoolBuilder::new().num_threads(3).build().ok();
        assert!(premises::check(&TableJ::default()).is_ok());
        if let Some(pool) = &pool {
            assert!(pool.install(|| premises::check(&TableJ::default())).is_ok());
        }
        let w_f = 15;
        let mut rows = vec![RowJ::default(); 1 << w_f];
        assert!(premises::check(&table_of(w_f, rows.clone(), 1 << w_f, 0)).is_ok());
        for j in [30_000, 20_000, 25_000] {
            rows[j].scause = 1;
        }
        let t = table_of(w_f, rows, 1 << w_f, 0);
        let mut refusals = vec![premises::check(&t).unwrap_err()];
        if let Some(pool) = &pool {
            refusals.push(pool.install(|| premises::check(&t)).unwrap_err());
        }
        for refusal in refusals {
            assert_eq!(refusal.row, "P_zero");
            assert!(refusal.why.starts_with("row 20000:"), "{}", refusal.why);
        }
    }
}
