//! The kind-1 code table (specs/binary-jolt/jolt/J9-program.md J9.1-J9.2): halfword rows over
//! the code window from `RAM_START`, guest slots j < J_G, pool rows for sequence rows, zero rows elsewhere; templates
//! instantiated per site; every premise checked fail closed.
//!
//! J4 skeleton (J4.0): [`TableJ`]'s public surface and [`wvec::RowJ`] are frozen; J4b1 implements the builder.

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
    /// SHA-256 over the rows in index order (J4b1 fixes the encoding; pinned per external ELF).
    pub digest: [u8; 32],
    rows: Vec<RowJ>,
}

impl TableJ {
    /// The table of Π with the templates of `providers` (A's J8 and C's J11/J12), every premise of J9.2 checked.
    /// Deterministic: a function of Π and the templates.
    pub fn build(
        record: &ProgramRecord,
        providers: &[&dyn TemplateProvider],
    ) -> Result<TableJ, Refusal> {
        // J9.2 sweeps the **admission image** (decode_elf's view: every section at or above RAM_START, a later header
        // winning), which the runtime `image` does not determine: building from it would let two ELFs that differ only
        // in admission bytes share a start map and a key (review F1). So the table comes from the ELF the
        // record was parsed from (`record.elf`, J4s), and a record without it fails closed.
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
            crate::jolt_eei::image::Image::parse(elf).map_err(|why| Refusal { row: "Π1", why })?;
        let same = |a: &crate::jolt_eei::image::Image, b: &crate::jolt_eei::image::Image| {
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
        let admission = sweep::starts_from_elf(elf, &record.image)
            .map_err(|why| Refusal { row: "Π1", why })?;
        Self::build_admitted(record, &admission, providers, unprovided)
    }

    /// The table from the admission image's instruction starts `admission` (J9.2: `sweep::starts_from_elf`), which
    /// must be over the record's merged executable ranges. Crate-private: outside the crate the
    /// starts always come from the ELF through [`TableJ::build_with`], so no caller can skip J9.2's admission sweep. N9's phantom words, P_entry and the start-map digest follow
    /// them; the rows are compiled from the runtime image (what the tracer executes, J5.3).
    pub(crate) fn build_admitted(
        record: &ProgramRecord,
        admission: &sweep::Starts,
        providers: &[&dyn TemplateProvider],
        unprovided: place::Unprovided,
    ) -> Result<(TableJ, sweep::Starts), Refusal> {
        use crate::jolt_eei::layout::RAM_START;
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
        let ops = rows.iter().fold(0u16, |p, r| p | r.mop);
        let mut t = TableJ {
            w_f,
            j_g: pl.j_g,
            r_pool: pl.r_pool,
            ops,
            digest: [0; 32],
            rows,
        };
        t.digest = t.compute_digest();
        premises::check(&t)?;
        premises::check_placement(&t, &pl, &ctx)?;
        premises::check_entry(&t, image.entry, image.text_start, image.text_end, &starts)?;
        Ok((t, starts))
    }

    /// The table digest: SHA-256 over u64_le(w_f), then every row in index order as its W vector at w_pc (4 × u64 LE)
    /// and its selectors q_kind, q_ld, q_st (one byte each). J4b1's encoding (not a transcript input; the full-mode
    /// key binds the image and the start map, J4.2); pinned per external ELF by `tests/j4b1_table.rs`.
    fn compute_digest(&self) -> [u8; 32] {
        use sha2::{Digest, Sha256};
        let mut h = Sha256::new();
        h.update((self.w_f as u64).to_le_bytes());
        for r in &self.rows {
            for x in r.w_bits(self.w_pc()) {
                h.update(x.to_le_bytes());
            }
            h.update([r.q_kind, r.q_ld, r.q_st]);
        }
        h.finalize().into()
    }

    /// Every row, in index order (2^w_f).
    pub fn rows(&self) -> &[RowJ] {
        &self.rows
    }

    /// A table from given rows, for stage tests until `build` lands (J4.0, for the Routers'
    /// tests): rows beyond `rows.len()` up to 2^w_f are zero rows, P is the OR of `mop` over the rows,
    /// and the digest is zero (J4b1 fixes its encoding).
    #[cfg(test)]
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
    /// rom3: `mop`; q_kind, q_ld, q_st), column f at bit f.
    pub fn group(&self, g: ProgGroup, j: usize) -> u128 {
        wvec::group_bits(self.row(j), g, self.w_pc())
    }
}

/// D.pc_hi's width (J9.1, O4): w_hi = 0 if w_pc <= 16, else 2^⌈log2(w_pc − 16)⌉; the committed PC has 16 + w_hi bits.
pub fn w_hi(w_pc: u32) -> u32 {
    if w_pc <= 16 {
        0
    } else {
        (w_pc - 16).next_power_of_two()
    }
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
    use crate::jolt_mode::{W_F_MAX, W_F_MIN};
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
    use crate::jolt_eei::image::Image;
    use crate::jolt_eei::layout::{Layout, MemConfig, RAM_START};
    use crate::jolt_mode::params::{ElfBytes, ProgramMode};
    use crate::jolt_mode::templates::{Exit, Imm, Provided, Reg, Site, Template, TemplateRow};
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
    /// and the ELF is the record's admission source (`ProgramRecord::elf`, J4s).
    fn record_with(words: &[u32], extra: &[(u32, u64, u64, &[u8])]) -> ProgramRecord {
        let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
        let end = RAM_START + bytes.len() as u64;
        let elf = elf_file(&bytes, extra);
        let image = Image::parse(&elf).unwrap();
        let config = MemConfig {
            max_input_size: 4096,
            max_trusted_advice_size: 0,
            max_untrusted_advice_size: 0,
            max_output_size: 4096,
            stack_size: 4096,
            heap_size: 4096,
            program_size: end - RAM_START,
        };
        let layout = Layout::new(&config).unwrap();
        ProgramRecord {
            image,
            elf: Some(ElfBytes::new(elf)),
            config,
            layout,
            mode: ProgramMode::Full,
            n_max: 20,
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

    fn build_with(
        rec: &ProgramRecord,
        providers: &[&dyn TemplateProvider],
        unprovided: place::Unprovided,
    ) -> Result<(TableJ, sweep::Starts), Refusal> {
        TableJ::build_admitted(rec, &admission(rec), providers, unprovided)
    }

    #[test]
    fn the_builder_sweeps_the_admission_image() {
        // A SHT_NOTE section, which the runtime image does not load, overlays the first word of
        // .text with two c.nop parcels. J9.2's sweep reads the admission image, so it sees a start at +2, and the
        // start-map digest (the full-mode key's) differs from the ELF without the overlay (J9.2's key test).
        let words = [0x0000_0013u32, 0x0000_006f]; // addi x0, x0, 0; j .
        let plain = record(&words);
        let note = [0x01u8, 0x00, 0x01, 0x00];
        let over = record_with(&words, &[(7, 2, RAM_START, &note)]); // SHT_NOTE, SHF_ALLOC
        let adm = sweep::starts_from_elf(&elf_of(&over), &over.image).unwrap();
        let runtime = sweep::starts_from_image(&over.image).unwrap();
        assert!(adm.is_start(RAM_START + 2) && !runtime.is_start(RAM_START + 2));
        let (_, used) =
            TableJ::build_admitted(&over, &adm, &[], place::Unprovided::Refuse).unwrap();
        assert_eq!(used, adm, "the builder uses the admission starts");
        let (_, base) =
            TableJ::build_admitted(&plain, &admission(&plain), &[], place::Unprovided::Refuse)
                .unwrap();
        // Same runtime bytes, different admission bytes: different start-map digests, so different full-mode keys.
        assert_eq!(over.image.loaded, plain.image.loaded);
        assert_ne!(used.digest(4).unwrap(), base.digest(4).unwrap());
        // `build` takes the record's ELF (J4s's `ProgramRecord::elf`) as the admission source: it equals `build_with`
        // on that ELF, refuses an ELF that is not the record's program (Π1: the overlay's ELF under the plain image,
        // whose sections differ) and fails closed without one (J9.2); starts over other ranges are refused. (The
        // overlay moves the start map, which the key binds, not the rows: they are compiled from the runtime image.)
        assert_eq!(
            TableJ::build(&over, &[]).unwrap(),
            TableJ::build_with(&elf_of(&over), &over, &[], place::Unprovided::Refuse)
                .unwrap()
                .0
        );
        let swapped = ProgramRecord {
            elf: over.elf.clone(),
            ..plain.clone()
        };
        assert_eq!(TableJ::build(&swapped, &[]).unwrap_err().row, "Π1");
        let bare = ProgramRecord {
            elf: None,
            ..plain.clone()
        };
        assert_eq!(TableJ::build(&bare, &[]).unwrap_err().row, "J9.2");
        let other = sweep::Starts {
            ranges: vec![(RAM_START, RAM_START + 4)],
            starts: adm.starts.clone(),
        };
        assert_eq!(
            TableJ::build_admitted(&plain, &other, &[], place::Unprovided::Refuse)
                .unwrap_err()
                .row,
            "J9.2"
        );
    }

    #[test]
    fn q_ld_bit_7_is_refused() {
        // The circuit reads 7 of q_ld's 8 columns (J4k's Router), so a row with q_ld bit 7 is refused.
        let mut q = load();
        q.row.q_ld = 0x80;
        assert_eq!(
            build(&record(&PROGRAM), &[&Ecall(q)]).unwrap_err().row,
            "J9.1"
        );
    }

    const PROGRAM: [u32; 4] = [0x0010_0513, 0x0000_0073, 0x0000_0013, 0x0000_006f]; // addi, ecall, nop, j .

    #[test]
    fn build_places_a_template_and_checks_the_premises() {
        let rec = record(&PROGRAM);
        let p = Ecall(load());
        let (t, starts) = build_with(&rec, &[&p], place::Unprovided::Refuse).unwrap();
        assert_eq!((t.j_g, t.r_pool, t.w_f), (8, 2, 8));
        assert_eq!(starts.starts.len(), 4);
        let (entry, r1, r2) = (t.row(2), t.row(8), t.row(9));
        assert_eq!((entry.pc4, entry.imm, entry.wd), (17, RAM_START + 4, 36));
        assert_eq!(
            (r1.pc4, r2.pc4),
            (19, 8),
            "pool rows chain, the last's pc4 = 2j + len"
        );
        assert_eq!(
            r1.imm,
            rec.layout.io_start().wrapping_neg(),
            "a memory row's immediate is biased"
        );
        assert_eq!(t.row(0).flags & kflag::HALT_OK, kflag::HALT_OK);
        assert_eq!(
            t.row(1),
            &RowJ::default(),
            "the interior halfword of a 32-bit word at an even PC"
        );
        assert_eq!(t.fetch(17), r1, "pool row p is fetched at pc_F = 2p + 1");
        assert_eq!(t.ops, 0);
        // Deterministic: the same table and digest again.
        assert_eq!(build(&rec, &[&p]).unwrap(), t);
        // Without a provider the spec builder refuses; the stand-in makes the slot non-live.
        assert_eq!(build(&rec, &[]).unwrap_err().row, "J3.2");
        let (u, _) = build_with(&rec, &[], place::Unprovided::NonLive).unwrap();
        assert_eq!((u.r_pool, u.row(2).flags & kflag::LIVE), (0, 0));
        assert_ne!(u.digest, t.digest);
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
        // P4J.3: a LINK row in a sequence.
        let mut link = load();
        link.row = RowJ {
            flags: kflag::LIVE | kflag::USE_IMM,
            mode: 1 << kmode::LINK,
            ..RowJ::default()
        };
        assert_eq!(build(&rec, &[&Ecall(link)]).unwrap_err().row, "P4J.3");
        // P1: br_eq with use_imm.
        let mut p1 = load();
        p1.row = RowJ {
            flags: kflag::LIVE | kflag::BR_EQ | kflag::USE_IMM,
            ..RowJ::default()
        };
        assert_eq!(build(&rec, &[&Ecall(p1)]).unwrap_err().row, "P1");
        // P2J: two operations in mop.
        let mut p2 = load();
        p2.row = RowJ {
            flags: kflag::LIVE | kflag::USE_IMM,
            mop: 0b11,
            ..RowJ::default()
        };
        assert_eq!(build(&rec, &[&Ecall(p2)]).unwrap_err().row, "P2J");
        // P4J.2: an exit-(b) template whose last row is not the JALR row (its exit kind).
        struct NoJalr;
        impl TemplateProvider for NoJalr {
            fn name(&self) -> &'static str {
                "test"
            }
            fn provide(&self, site: &Site) -> Provided {
                match Ecall(load()).provide(site) {
                    Provided::Template(mut t) => {
                        t.rows[2] = load();
                        Provided::Template(t)
                    }
                    other => other,
                }
            }
        }
        assert_eq!(build(&rec, &[&NoJalr]).unwrap_err().row, "P4J.2");
        // P4J.1: an entry that is a (non-SINK) control row.
        struct JumpEntry;
        impl TemplateProvider for JumpEntry {
            fn name(&self) -> &'static str {
                "test"
            }
            fn provide(&self, site: &Site) -> Provided {
                match Ecall(load()).provide(site) {
                    Provided::Template(mut t) => {
                        t.rows[0].row.flags |= kflag::JUMP;
                        Provided::Template(t)
                    }
                    other => other,
                }
            }
        }
        assert_eq!(build(&rec, &[&JumpEntry]).unwrap_err().row, "P4J.1");
        // P_T and P_noTrap: a row with mode TARGET, a row with strap.
        let mut target = load();
        target.row = RowJ {
            flags: kflag::LIVE | kflag::USE_IMM,
            mode: 1 << kmode::TARGET,
            ..RowJ::default()
        };
        assert_eq!(build(&rec, &[&Ecall(target)]).unwrap_err().row, "P_T");
        let mut trap = load();
        trap.row = RowJ {
            flags: kflag::LIVE | kflag::STRAP,
            scause: 2,
            ..RowJ::default()
        };
        assert_eq!(build(&rec, &[&Ecall(trap)]).unwrap_err().row, "P_noTrap");
        // P5J for C's templates: a C instance naming cell 33, and one reading cell 50 before writing it.
        struct CTemplate(TemplateRow);
        impl TemplateProvider for CTemplate {
            fn name(&self) -> &'static str {
                "test C"
            }
            fn provide(&self, site: &Site) -> Provided {
                if site.word & 0x7f != 0x0b {
                    return Provided::NotMine;
                }
                let nop = RowJ {
                    flags: kflag::LIVE | kflag::USE_IMM,
                    ..RowJ::default()
                };
                let first = TemplateRow {
                    row: nop,
                    ra1: Reg::Cell(0),
                    ra2: Reg::Cell(0),
                    wd: Reg::Cell(40),
                    imm: Imm::Const(0),
                    sink: false,
                };
                Provided::Template(Template {
                    rows: vec![first, self.0],
                    exit: Exit::Sequential,
                })
            }
        }
        let inline = record(&[0x0010_0513, 0x0000_000b, 0x0000_0013, 0x0000_006f]);
        let row = RowJ {
            flags: kflag::LIVE | kflag::USE_IMM,
            ..RowJ::default()
        };
        let named33 = TemplateRow {
            row,
            ra1: Reg::Cell(33),
            ra2: Reg::Cell(0),
            wd: Reg::Cell(0),
            imm: Imm::Const(0),
            sink: false,
        };
        assert_eq!(
            build(&inline, &[&CTemplate(named33)]).unwrap_err().row,
            "P5J"
        );
        let unwritten = TemplateRow {
            ra1: Reg::Cell(50),
            ..named33
        };
        assert_eq!(
            build(&inline, &[&CTemplate(unwritten)]).unwrap_err().row,
            "P5J"
        );
        let ok = TemplateRow {
            ra1: Reg::Cell(40),
            ..named33
        };
        assert!(
            build(&inline, &[&CTemplate(ok)]).is_ok(),
            "reading cell 40 after the entry wrote it"
        );
        let writes_operand = TemplateRow { wd: Reg::Rs1, ..ok };
        assert_eq!(
            build(&inline, &[&CTemplate(writes_operand)])
                .unwrap_err()
                .row,
            "P5J",
            "an inline sequence never writes a site operand (P-I5)"
        );
        // P5J for C's 0x5B templates (J12's P-V): a row writes only x0 or the instruction's rd and reads only x0 or the
        // instruction's register fields, named as concrete cells as J4d's 0x5B rows do. The word is VirtualRev8W x10, x10
        // (0x0A05055B: rd = rs1 = 10, rs2 = 0).
        struct VTemplate(TemplateRow);
        impl TemplateProvider for VTemplate {
            fn name(&self) -> &'static str {
                "test 0x5B"
            }
            fn provide(&self, site: &Site) -> Provided {
                if site.word & 0x7f != 0x5b {
                    return Provided::NotMine;
                }
                Provided::Template(Template {
                    rows: vec![self.0],
                    exit: Exit::Sequential,
                })
            }
        }
        let virt = record(&[0x0a05_055b, 0x0000_0013, 0x0000_006f]);
        let rev8w = TemplateRow {
            ra1: Reg::Cell(10),
            ra2: Reg::Cell(0),
            wd: Reg::Cell(10),
            ..named33
        };
        assert!(
            build(&virt, &[&VTemplate(rev8w)]).is_ok(),
            "rd and rs1 as concrete cells"
        );
        let symbolic = TemplateRow {
            ra1: Reg::Rs1,
            wd: Reg::Rd,
            ..rev8w
        };
        assert!(
            build(&virt, &[&VTemplate(symbolic)]).is_ok(),
            "rd and rs1 symbolic"
        );
        for (bad, why) in [
            (
                TemplateRow {
                    ra1: Reg::Cell(11),
                    ..rev8w
                },
                "reads x11, not a field",
            ),
            (
                TemplateRow {
                    wd: Reg::Cell(11),
                    ..rev8w
                },
                "writes x11, not its rd",
            ),
            (
                TemplateRow {
                    wd: Reg::Rs2,
                    ..rev8w
                },
                "writes its rs2 field",
            ),
            (
                TemplateRow {
                    wd: Reg::Cell(40),
                    ..rev8w
                },
                "names cell 40",
            ),
            (
                TemplateRow {
                    ra2: Reg::Cell(33),
                    ..rev8w
                },
                "names cell 33",
            ),
        ] {
            assert_eq!(
                build(&virt, &[&VTemplate(bad)]).unwrap_err().row,
                "P5J",
                "{why}"
            );
        }
        // J9.3: full-program mode outside its bounds (w_f > 15, or an image above 2^13 doublewords) is refused; committed
        // mode is not bounded there.
        let big: Vec<u32> = std::iter::repeat_n(0x0000_0013, 1 << 15)
            .chain([0x0000_006f])
            .collect();
        let r_big = record(&big);
        assert_eq!(build(&r_big, &[]).unwrap_err().row, "Π7");
        let committed = ProgramRecord {
            mode: ProgramMode::Committed,
            ..record(&big)
        };
        assert_eq!(build(&committed, &[]).unwrap().w_f, 17);
        let mut wide_image = record(&PROGRAM);
        wide_image.config.program_size = 8 * (1 << 13) + 1;
        assert_eq!(build(&wide_image, &[&Ecall(load())]).unwrap_err().row, "Π7");
        // P_entry: an odd entry, an entry outside the text, an entry that is not a sweep start.
        for (entry, why) in [
            (RAM_START + 1, "odd"),
            (RAM_START + 16, "outside"),
            (RAM_START + 2, "not an instruction start"),
        ] {
            let mut r = record(&PROGRAM);
            r.image.entry = entry;
            let e = build(&r, &[&Ecall(load())]).unwrap_err();
            assert_eq!(e.row, "P_entry");
            assert!(e.why.contains(why), "{}", e.why);
        }
    }

    #[test]
    fn w_hi_matches_j9_1() {
        let want = [
            (9, 0),
            (16, 0),
            (17, 1),
            (18, 2),
            (19, 4),
            (20, 4),
            (21, 8),
            (24, 8),
            (25, 16),
            (30, 16),
        ];
        for (w_pc, h) in want {
            assert_eq!(w_hi(w_pc), h, "w_pc = {w_pc}");
        }
        // 232 + w_hi committed bits per cycle: 240 at w_pc = 22.
        assert_eq!(232 + w_hi(22), 240);
    }

    #[test]
    fn width_rule_matches_j9_1() {
        assert_eq!(width_rule(0, 0).unwrap(), 8);
        assert_eq!(width_rule(256, 0).unwrap(), 8);
        assert_eq!(width_rule(256, 1).unwrap(), 9);
        assert_eq!(width_rule(1 << 20, 1).unwrap(), 21);
        // About 1.53 M rows: w_f = 21 (J9.1's example).
        assert_eq!(width_rule(1_300_000, 230_000).unwrap(), 21);
        assert_eq!(width_rule(1 << 29, 0).unwrap(), 29);
        let r = width_rule(1 << 29, 1).unwrap_err();
        assert_eq!(r.row, "Π2");
    }

    #[test]
    fn from_rows_fetches_by_halfword_index() {
        let row = |imm: u64, mop: u16| RowJ {
            imm,
            mop,
            ..RowJ::default()
        };
        let t = TableJ::from_rows(8, vec![row(1, 0), row(2, 1 << 3), row(3, 1)], 2, 1);
        assert_eq!((t.w_pc(), t.ops, t.j_g, t.r_pool), (9, (1 << 3) | 1, 2, 1));
        // pc_F = 2j for a guest row, 2j + 1 for a pool row: both fetch row j.
        assert_eq!((t.fetch(0).imm, t.fetch(2).imm, t.fetch(5).imm), (1, 2, 3));
        assert_eq!(*t.fetch(6), RowJ::default());
        assert_eq!(t.row(255), &RowJ::default());
    }

    /// P5J's boundaries for C's two classes
    /// (J3.1 item 3, J11's P-I5, J12's P-V), with a 0x2B site too; and m1: a 0x5B row names only its word's fields.
    #[test]
    fn w19_p5j_boundaries() {
        struct Inline(TemplateRow);
        impl TemplateProvider for Inline {
            fn name(&self) -> &'static str {
                "w19 inline"
            }
            fn provide(&self, site: &Site) -> Provided {
                if !matches!(site.word & 0x7f, 0x0b | 0x2b) {
                    return Provided::NotMine;
                }
                let first = TemplateRow {
                    wd: Reg::Cell(40),
                    ..self.0
                };
                let first = TemplateRow {
                    ra1: Reg::Cell(0),
                    ra2: Reg::Cell(0),
                    ..first
                };
                Provided::Template(Template {
                    rows: vec![first, self.0],
                    exit: Exit::Sequential,
                })
            }
        }
        struct Virt(TemplateRow);
        impl TemplateProvider for Virt {
            fn name(&self) -> &'static str {
                "w19 0x5B"
            }
            fn provide(&self, site: &Site) -> Provided {
                if site.word & 0x7f != 0x5b {
                    return Provided::NotMine;
                }
                Provided::Template(Template {
                    rows: vec![self.0],
                    exit: Exit::Sequential,
                })
            }
        }
        let row = RowJ {
            flags: kflag::LIVE | kflag::USE_IMM,
            ..RowJ::default()
        };
        let base = TemplateRow {
            row,
            ra1: Reg::Cell(0),
            ra2: Reg::Cell(0),
            wd: Reg::Cell(0),
            imm: Imm::Const(0),
            sink: false,
        };
        let p5j = |r: Result<TableJ, Refusal>| r.err().map(|e| e.row);
        // 0x0B and 0x2B: cells 1..39 refused, read or written, at both ends; a symbolic operand is never written.
        for (op, word) in [("0x0B", 0x0000_000bu32), ("0x2B", 0x0000_002b)] {
            let inline = record(&[0x0010_0513, word, 0x0000_0013, 0x0000_006f]);
            // The control: a row naming only x0 is placed (0x0B must be; a 0x2B site the builder cannot place is reported).
            match build(&inline, &[&Inline(base)]) {
                Ok(_) => eprintln!("W19 {op}: the control row is placed"),
                Err(e) => {
                    assert_ne!(
                        op, "0x0B",
                        "the 0x0B control row is refused: {}: {}",
                        e.row, e.why
                    );
                    eprintln!(
                        "W19 {op}: the control row is refused ({}: {}); skipped",
                        e.row, e.why
                    );
                    continue;
                }
            }
            for c in [1u8, 31, 32, 39] {
                let read = TemplateRow {
                    ra1: Reg::Cell(c),
                    ..base
                };
                assert_eq!(
                    p5j(build(&inline, &[&Inline(read)])),
                    Some("P5J"),
                    "{op} reads cell {c}"
                );
                let write = TemplateRow {
                    wd: Reg::Cell(c),
                    ..base
                };
                assert_eq!(
                    p5j(build(&inline, &[&Inline(write)])),
                    Some("P5J"),
                    "{op} writes cell {c}"
                );
            }
            for r in [Reg::Rd, Reg::Rs1, Reg::Rs2, Reg::Rs3] {
                let write = TemplateRow { wd: r, ..base };
                assert_eq!(
                    p5j(build(&inline, &[&Inline(write)])),
                    Some("P5J"),
                    "{op} writes operand {r:?}"
                );
            }
        }
        // 0x5B (VirtualRev8W x10, x10): cells 32..127 refused, read or written, at both ends.
        let virt = record(&[0x0a05_055b, 0x0000_0013, 0x0000_006f]);
        for c in [32u8, 39, 40, 127] {
            let read = TemplateRow {
                ra1: Reg::Cell(c),
                wd: Reg::Cell(10),
                ..base
            };
            assert_eq!(
                p5j(build(&virt, &[&Virt(read)])),
                Some("P5J"),
                "0x5B reads cell {c}"
            );
            let write = TemplateRow {
                ra1: Reg::Cell(10),
                wd: Reg::Cell(c),
                ..base
            };
            assert_eq!(
                p5j(build(&virt, &[&Virt(write)])),
                Some("P5J"),
                "0x5B writes cell {c}"
            );
        }
        // m1 (review finding, invalid templates refused): a 0x5B row names only its word's register fields, per
        // the word's format (J12's table, P-V). VirtualAssertEQ x10, x11 with imm 8 (0x00B5145B, B format: w[11:7] = 8
        // are immediate bits, not an rd) writes nothing: writing cell 8, or `Rd`, is refused; reading rs1 and rs2,
        // concrete or symbolic, is accepted.
        let assert_eq = record(&[0x00b5_145b, 0x0000_0013, 0x0000_006f]);
        let eq_row = TemplateRow {
            ra1: Reg::Cell(10),
            ra2: Reg::Cell(11),
            ..base
        };
        assert!(build(&assert_eq, &[&Virt(eq_row)]).is_ok());
        let eq_symbolic = TemplateRow {
            ra1: Reg::Rs1,
            ra2: Reg::Rs2,
            ..base
        };
        assert!(build(&assert_eq, &[&Virt(eq_symbolic)]).is_ok());
        for (bad, why) in [
            (
                TemplateRow {
                    wd: Reg::Cell(8),
                    ..eq_row
                },
                "writes w[11:7] = x8",
            ),
            (
                TemplateRow {
                    wd: Reg::Rd,
                    ..eq_symbolic
                },
                "writes Rd",
            ),
            (
                TemplateRow {
                    wd: Reg::Cell(10),
                    ..eq_row
                },
                "writes its rs1",
            ),
            (
                TemplateRow {
                    ra1: Reg::Cell(8),
                    ..eq_row
                },
                "reads w[11:7] = x8",
            ),
            (
                TemplateRow {
                    ra1: Reg::Rd,
                    ..eq_symbolic
                },
                "reads Rd",
            ),
        ] {
            assert_eq!(
                p5j(build(&assert_eq, &[&Virt(bad)])),
                Some("P5J"),
                "AssertEQ {why}"
            );
        }
        // AdviceLB x10 whose rs1 field is 11 (0x0005855B; AdviceL* has only rd): reading x11 or Rs1 is refused, rd is
        // read and written.
        let advice = record(&[0x0005_855b, 0x0000_0013, 0x0000_006f]);
        let adv_row = TemplateRow {
            ra1: Reg::Cell(10),
            wd: Reg::Cell(10),
            ..base
        };
        assert!(build(&advice, &[&Virt(adv_row)]).is_ok());
        for (bad, why) in [
            (
                TemplateRow {
                    ra1: Reg::Cell(11),
                    ..adv_row
                },
                "reads its rs1 field x11",
            ),
            (
                TemplateRow {
                    ra1: Reg::Rs1,
                    ..adv_row
                },
                "reads Rs1",
            ),
            (
                TemplateRow {
                    wd: Reg::Rs1,
                    ..adv_row
                },
                "writes Rs1",
            ),
        ] {
            assert_eq!(
                p5j(build(&advice, &[&Virt(bad)])),
                Some("P5J"),
                "AdviceLB {why}"
            );
        }
        // VirtualHostIO (0x0000205B) names no field; VirtualRev8W never names Rs3.
        let host_io = record(&[0x0000_205b, 0x0000_0013, 0x0000_006f]);
        assert!(build(&host_io, &[&Virt(base)]).is_ok());
        for bad in [
            TemplateRow {
                ra1: Reg::Rs1,
                ..base
            },
            TemplateRow {
                wd: Reg::Rd,
                ..base
            },
        ] {
            assert_eq!(
                p5j(build(&host_io, &[&Virt(bad)])),
                Some("P5J"),
                "HostIO {bad:?}"
            );
        }
        let rs3 = TemplateRow {
            ra1: Reg::Rs3,
            wd: Reg::Cell(10),
            ..base
        };
        assert_eq!(
            p5j(build(&virt, &[&Virt(rs3)])),
            Some("P5J"),
            "Rev8W reads Rs3"
        );
    }
}
