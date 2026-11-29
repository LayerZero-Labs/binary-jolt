//! Kind-1 preprocessing (docs/j4-implementation-plan.md §5.1): ELF and `MemoryConfig` → Π (J14.1
//! checks) → the code table (J4b1) → the program mode → Prog and C_P in committed mode (J4b2, J4m) → the
//! [`ProgramKey`].

use super::params::{ElfBytes, ProgramKey, ProgramMode, ProgramRecord, Refusal};
use super::program_slot::{commit_program, CommittedProgram};
use super::table::{place::Unprovided, TableJ};
use super::templates::TemplateProvider;
use crate::jolt_eei::image::Image;
use crate::jolt_eei::layout::{Layout, MemConfig};
use crate::jolt_mode::RAM_START;

/// n_max(Π) when the caller gives none: the largest n any trace layout describes (`pcs::seam::N_LIMIT`), until J4m's
/// certified rows give the backend's own bound (Π5).
pub const DEFAULT_N_MAX: u8 = crate::pcs::seam::N_LIMIT as u8;

/// Key-generation choices that are not derived from the ELF.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct KeygenOptions {
    /// `None`: full mode (J9.3); the key refuses it (Π7) where full mode is not admitted, and the caller asks for
    /// committed mode.
    pub mode: Option<ProgramMode>,
    /// n_max(Π) (Π5); `None`: [`DEFAULT_N_MAX`].
    pub n_max: Option<u8>,
}

fn refuse(row: &'static str, why: impl Into<String>) -> Refusal {
    Refusal { row, why: why.into() }
}

/// Π from an ELF and its `program.json` (Jolt's `MemoryConfig`; `#[jolt::provable]` attributes are the same
/// record), refused where J14.1 refuses. program_size is the ELF's (Π3).
pub fn program_record(elf: &[u8], program_json: &[u8], opts: &KeygenOptions) -> Result<ProgramRecord, Refusal> {
    let image = Image::parse(elf).map_err(|e| refuse("Π1", e))?;
    let config = MemConfig::from_program_json(program_json, image.program_size()).map_err(|e| refuse("Π4", e))?;
    record(elf, image, config, opts)
}

/// Π from an ELF and a `MemoryConfig` already in hand (its program_size is replaced by the ELF's, Π3).
pub fn program_record_with(elf: &[u8], mut config: MemConfig, opts: &KeygenOptions) -> Result<ProgramRecord, Refusal> {
    let image = Image::parse(elf).map_err(|e| refuse("Π1", e))?;
    config.program_size = image.program_size();
    record(elf, image, config, opts)
}

fn record(elf: &[u8], image: Image, config: MemConfig, opts: &KeygenOptions) -> Result<ProgramRecord, Refusal> {
    let layout = Layout::new(&config).map_err(|e| refuse("Π4", e))?;
    Ok(ProgramRecord {
        image,
        elf: Some(ElfBytes::new(elf.to_vec())),
        config,
        layout,
        mode: opts.mode.unwrap_or(ProgramMode::Full),
        n_max: opts.n_max.unwrap_or(DEFAULT_N_MAX),
    })
}

/// The loaded bytes of [`RAM_START`, stack_end) (J5.3's runtime image; zero where no section writes), the first part
/// of the full-mode image digest (J4.2 item 2).
pub fn runtime_bytes(record: &ProgramRecord) -> Vec<u8> {
    let end = record.layout.stack_end;
    let mut bytes = vec![0u8; (end - RAM_START) as usize];
    for (a, run) in &record.image.loaded {
        for (i, &b) in run.iter().enumerate() {
            if let Some(o) = (a + i as u64).checked_sub(RAM_START).filter(|&o| o < bytes.len() as u64) {
                bytes[o as usize] = b;
            }
        }
    }
    bytes
}

/// The record's checks and its table (J9.2, every premise fail closed), shared by both modes: the table from the ELF's
/// admission sweep with every provider, and the instruction starts.
fn checked_table(record: &ProgramRecord, providers: &[&dyn TemplateProvider]) -> Result<(TableJ, super::table::sweep::Starts), Refusal> {
    let elf = record.elf.as_ref().ok_or_else(|| refuse("J9.2", "the record carries no ELF"))?;
    // A hand-built record is checked as `program_record` builds one (review m1): program_size is the image's
    // (Π3) and the layout is Jolt's for the record's MemoryConfig (Π4), else `runtime_bytes` would drop loaded bytes.
    if record.config.program_size != record.image.program_size() {
        return Err(refuse("Π3", format!("program_size {} is not the image's {}", record.config.program_size, record.image.program_size())));
    }
    if Layout::new(&record.config).ok() != Some(record.layout) {
        return Err(refuse("Π4", "the record's layout is not Jolt's for its MemoryConfig"));
    }
    TableJ::build_with(elf.bytes(), record, providers, Unprovided::Refuse)
}

/// The fields both modes' keys share (J4.2): the text range, e_entry, the `MemoryConfig`, n_max and the table
/// builder's outputs.
fn key_fields(record: &ProgramRecord, table: &TableJ, mode: ProgramMode) -> ProgramKey {
    let image = &record.image;
    ProgramKey {
        mode,
        image_digest: None,
        program_commitment: None,
        text_start: image.text_start,
        text_end: image.text_end,
        entry: image.entry,
        config: record.config,
        n_max: record.n_max,
        w_f: table.w_f,
        j_g: table.j_g,
        r_pool: table.r_pool,
        n_p: 0,
        ops: table.ops,
    }
}

/// The program key and the table. Full mode: the table from the ELF's admission sweep (J9.2) with every provider,
/// the image digest over the runtime bytes, the text range, e_entry and the instruction-start digest (J4.2 item 2).
/// Committed mode needs the program slot's commitment under the parameter set's backend: [`program_key_committed`]
/// (refused here, Π7).
pub fn program_key(record: &ProgramRecord, providers: &[&dyn TemplateProvider]) -> Result<(ProgramKey, TableJ), Refusal> {
    let (table, starts) = checked_table(record, providers)?;
    let image = &record.image;
    let key = match record.mode {
        ProgramMode::Full => {
            let starts_digest = starts.digest(table.j_g).map_err(|e| refuse("J9.2", e))?;
            let digest = crate::statement_jolt::program_image_digest(
                &runtime_bytes(record),
                image.text_start,
                image.text_end,
                image.entry,
                &starts_digest,
            );
            ProgramKey { image_digest: Some(digest), ..key_fields(record, &table, ProgramMode::Full) }
        }
        ProgramMode::Committed => return Err(refuse("Π7", "committed mode: program_key_committed (the program slot's commitment)")),
    };
    key.check()?;
    Ok((key, table))
}

/// The program key of committed-program mode (J9.3 mode 1; J4.2 items 4, 5): the table (J9.2), Prog (J9.3: the
/// table's column groups and Img′ of J9.5's block) committed as C_P under backend `B` on the program slot's certified
/// row (J10.5) through J4m's slot-local precommitment (`env`: `B`'s key environment), and the key with C_P's canonical
/// encoding and Prog's logical n_P; no image digest. The record must ask for committed mode. Refused, typed, before any
/// proof: the record's own checks (Π3, Π4, J9.2), a block no admitted window holds (Π4), no row of `B` for n_P
/// (J14.4), and [`ProgramKey::check`].
pub fn program_key_committed<B: crate::pcs::Pcs>(
    record: &ProgramRecord,
    providers: &[&dyn TemplateProvider],
    env: &crate::pcs::KeyEnv,
) -> Result<(ProgramKey, TableJ, CommittedProgram<B>), Refusal> {
    // On the prover's rayon pool ([`crate::workers`]): C_P's commitment.
    crate::workers::install("jolt_mode::keygen::program_key_committed", || {
        if record.mode != ProgramMode::Committed {
            return Err(refuse("Π7", "program_key_committed for a record in full mode"));
        }
        let (table, _starts) = checked_table(record, providers)?;
        let (_, l_hi) = super::ram::window::Window::bounds(&record.layout, (record.image.text_start, record.image.text_end))?;
        let committed = commit_program::<B>(&table, &record.image, &record.layout, l_hi, env)?;
        let key = ProgramKey {
            program_commitment: Some(committed.encoding.clone()),
            n_p: committed.slot.n_p,
            ..key_fields(record, &table, ProgramMode::Committed)
        };
        key.check()?;
        Ok((key, table, committed))
    })
}

/// Key-generation review tests (local): key generation from a real ELF against J4.2's known answers, and every
/// refusal of the keygen path.
#[cfg(test)]
mod w19_tests {
    use super::*;
    use crate::jolt_mode::params::ProgramMode;

    /// A little-endian ELF64 RISC-V file (J4b1's test helper): `.text` (PROGBITS, ALLOC | EXECINSTR) holding `text`
    /// at RAM_START, then the `extra` sections (sh_type, sh_flags, address, bytes), then `.shstrtab`; entry RAM_START.
    fn elf_file(text: &[u8], extra: &[(u32, u64, u64, &[u8])]) -> Vec<u8> {
        let names = b"\0.text\0.extra\0.shstrtab\0";
        let mut f = vec![0u8; 0x1000];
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
        f[16..18].copy_from_slice(&2u16.to_le_bytes());
        f[18..20].copy_from_slice(&243u16.to_le_bytes());
        f[20..24].copy_from_slice(&1u32.to_le_bytes());
        f[24..32].copy_from_slice(&RAM_START.to_le_bytes());
        f[40..48].copy_from_slice(&shoff.to_le_bytes());
        f[52..54].copy_from_slice(&64u16.to_le_bytes());
        f[58..60].copy_from_slice(&64u16.to_le_bytes());
        f[60..62].copy_from_slice(&(secs.len() as u16).to_le_bytes());
        f[62..64].copy_from_slice(&(secs.len() as u16 - 1).to_le_bytes());
        f
    }

    fn hex(b: &[u8]) -> String {
        b.iter().map(|x| format!("{x:02x}")).collect()
    }

    /// J4.2's KAT program: addi x0, x0, 0 at offsets 0 and 6, c.nop at 4 and 10, then a 4-byte data section.
    fn kat_elf() -> Vec<u8> {
        let text = [0x13, 0, 0, 0, 1, 0, 0x13, 0, 0, 0, 1, 0];
        elf_file(&text, &[(1, 3, RAM_START + 12, &[0xaa, 0xbb, 0xcc, 0xdd])])
    }

    /// J4.2's KAT MemoryConfig (program_size is replaced by the ELF's: Π3).
    fn kat_config(program_size: u64) -> MemConfig {
        MemConfig {
            max_input_size: 100,
            max_output_size: 4,
            max_trusted_advice_size: 0,
            max_untrusted_advice_size: 8,
            stack_size: 4096,
            heap_size: 1 << 20,
            program_size,
        }
    }

    const KAT_JSON: &[u8] = br#"{"mem_conf": {"max_input_size": 100, "max_output_size": 4, "max_trusted_advice_size": 0,
        "max_untrusted_advice_size": 8, "stack_size": 4096, "heap_size": 1048576}}"#;

    fn opts(mode: Option<ProgramMode>, n_max: Option<u8>) -> KeygenOptions {
        KeygenOptions { mode, n_max }
    }

    #[test]
    fn w19_keygen_matches_j4_2s_known_answers() {
        let full = opts(None, Some(26));
        for record in [
            program_record_with(&kat_elf(), kat_config(0), &full).expect("record"),
            program_record(&kat_elf(), KAT_JSON, &full).expect("record from program.json"),
        ] {
            assert_eq!(record.config.program_size, 16, "Π3: program_size is the ELF's");
            assert_eq!(record.mode, ProgramMode::Full);
            assert_eq!(hex(&runtime_bytes(&record)), "130000000100130000000100aabbccdd", "J5.3's runtime image, program_size bytes");
            let (key, table) = program_key(&record, &[]).expect("key");
            assert_eq!((table.w_f, table.j_g, table.r_pool), (8, 6, 0));
            assert_eq!(hex(&key.image_digest.expect("full mode")), "c939020841bdd342739d7fb2031e55bcf3ea96a9f48624e241c580cbcca5a28d");
            assert_eq!(
                hex(&crate::statement_jolt::program_key_digest(&key).unwrap()),
                "f2cf3ace77223820f8982d57b68e1bec1f90e37ab4afae066ecda3edeb231dd8"
            );
        }
        // n_max defaults to DEFAULT_N_MAX; the default mode is full.
        let record = program_record(&kat_elf(), KAT_JSON, &opts(None, None)).unwrap();
        assert_eq!(record.n_max, DEFAULT_N_MAX);
    }

    #[test]
    fn w19_keygen_refusals() {
        let full = opts(None, Some(26));
        let row = |r: Result<ProgramRecord, Refusal>| r.err().map(|e| e.row);
        // Π1: not an ELF; an ELF with no executable section at or above RAM_START.
        assert_eq!(row(program_record(b"not an elf", KAT_JSON, &full)), Some("Π1"));
        assert_eq!(row(program_record_with(&elf_file(&[], &[]), kat_config(0), &full)), Some("Π1"));
        // Π4: program.json without mem_conf; a layout Jolt refuses (an advice size that is not a power of two).
        assert_eq!(row(program_record(&kat_elf(), b"{}", &full)), Some("Π4"));
        assert_eq!(row(program_record_with(&kat_elf(), MemConfig { max_untrusted_advice_size: 24, ..kat_config(0) }, &full)), Some("Π4"));
        let key_row = |rec: &ProgramRecord| program_key(rec, &[]).err().map(|e| e.row);
        // J9.2: a record without its ELF.
        let mut rec = program_record(&kat_elf(), KAT_JSON, &full).unwrap();
        rec.elf = None;
        assert_eq!(key_row(&rec), Some("J9.2"));
        // Π7: committed mode (until J4b2 + J4m), and full mode above J9.3's bounds (80 000 bytes of addi).
        let rec = program_record(&kat_elf(), KAT_JSON, &opts(Some(ProgramMode::Committed), Some(26))).unwrap();
        assert_eq!(key_row(&rec), Some("Π7"));
        let big: Vec<u8> = std::iter::repeat_n([0x13u8, 0, 0, 0], 20_000).flatten().collect();
        let rec = program_record_with(&elf_file(&big, &[]), kat_config(0), &full).unwrap();
        assert_eq!(key_row(&rec), Some("Π7"));
        // Π5: n_max below N_MIN (ProgramKey::check).
        let rec = program_record(&kat_elf(), KAT_JSON, &opts(None, Some(1))).unwrap();
        assert_eq!(key_row(&rec), Some("Π5"));
    }

    /// Review m1: a hand-built record whose program_size or layout disagrees with its image or
    /// MemoryConfig is refused (Π3, Π4).
    #[test]
    fn a_hand_built_record_is_checked() {
        let rec = program_record(&kat_elf(), KAT_JSON, &opts(None, Some(26))).unwrap();
        let mut bad = rec.clone();
        bad.config.program_size += 8;
        assert_eq!(program_key(&bad, &[]).err().map(|e| e.row), Some("Π3"));
        let mut bad = rec.clone();
        bad.layout = Layout::new(&MemConfig { stack_size: rec.config.stack_size * 2, ..rec.config }).unwrap();
        assert_eq!(program_key(&bad, &[]).err().map(|e| e.row), Some("Π4"));
    }

    /// Review m2: the instruction-start bitmap spans exactly J_G slots, also when J_G is a multiple of 8
    /// (four 32-bit words: J_G = 8, one bitmap byte 0x55; J_G + 1 slots would take two bytes).
    #[test]
    fn the_starts_digest_spans_j_g_slots_at_a_byte_boundary() {
        let text: Vec<u8> = std::iter::repeat_n([0x13u8, 0, 0, 0], 4).flatten().collect();
        let rec = program_record_with(&elf_file(&text, &[]), kat_config(0), &opts(None, Some(26))).unwrap();
        let (key, table) = program_key(&rec, &[]).unwrap();
        assert_eq!(table.j_g, 8);
        let ranges: Vec<u8> = [1, RAM_START, RAM_START + 16].iter().flat_map(|x| x.to_le_bytes()).collect();
        let starts = crate::statement::digest_framed(b"magnetar/jolt/instruction-starts", &[&ranges, &[0b0101_0101]]);
        let want = crate::statement_jolt::program_image_digest(&runtime_bytes(&rec), RAM_START, RAM_START + 16, RAM_START, &starts);
        assert_eq!(key.image_digest, Some(want));
    }
}
