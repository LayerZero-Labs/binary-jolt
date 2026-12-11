//! Jolt preprocessing (docs/j4-implementation-plan.md §5.1): ELF and `MemoryConfig` → Π (J14.1
//! checks) → the code table → the program mode → Prog and C_P in committed mode (J4b2) → the
//! [`ProgramKey`].

use super::params::{ElfBytes, ProgramKey, ProgramMode, ProgramRecord, Refusal};
use super::program_slot::{commit_program, CommittedProgram};
use super::table::{place::Unprovided, TableJ};
use super::templates::TemplateProvider;
use crate::zkvm::jolt_eei::image::Image;
use crate::zkvm::jolt_eei::layout::{Layout, MemConfig};
use crate::zkvm::prover::RAM_START;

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
    /// The ML-DSA lane the program declares for linked mode (V12.5); `None`: none, unless program.json declares one
    /// (`"mldsa_lane": {"set": 44 or 87, "b": b}`), which must then agree.
    pub mldsa: Option<crate::mldsa::lane::Lane>,
}

fn refuse(row: &'static str, why: impl Into<String>) -> Refusal {
    Refusal { row, why: why.into() }
}

/// Π from an ELF and its `program.json` (Jolt's `MemoryConfig`; `#[jolt::provable]` attributes are the same
/// record), refused where J14.1 refuses. program_size is the ELF's (Π3).
pub fn program_record(elf: &[u8], program_json: &[u8], opts: &KeygenOptions) -> Result<ProgramRecord, Refusal> {
    let image = Image::parse(elf).map_err(|e| refuse("Π1", e))?;
    let config = MemConfig::from_program_json(program_json, image.program_size()).map_err(|e| refuse("Π4", e))?;
    let declared = mldsa_from_program_json(program_json)?;
    let mldsa = match (opts.mldsa, declared) {
        (Some(a), Some(b)) if a != b => return Err(refuse("V12", format!("ML-DSA lane {a:?} in the options, {b:?} in program.json"))),
        (a, b) => a.or(b),
    };
    record(elf, image, config, &KeygenOptions { mldsa, ..*opts })
}

/// program.json's optional `mldsa_lane`: `{"set": 44 or 87, "b": b}`, the ML-DSA lane the guest declares (Π8).
fn mldsa_from_program_json(json: &[u8]) -> Result<Option<crate::mldsa::lane::Lane>, Refusal> {
    let v: serde_json::Value = serde_json::from_slice(json).map_err(|e| refuse("Π4", format!("program.json: {e}")))?;
    let x = &v["mldsa_lane"];
    if x.is_null() {
        return Ok(None);
    }
    // `message_bytes` (V17): the fixed-length variant's message length; absent or 0 for the default variant.
    let msg = x["message_bytes"].as_u64().unwrap_or(0) as usize;
    let set = x["set"].as_u64().and_then(|id| u8::try_from(id).ok()).and_then(|id| crate::mldsa::lane::Set::from_parts(id, msg));
    let b = x["b"].as_u64().and_then(|b| u8::try_from(b).ok());
    match (set, b) {
        (Some(set), Some(b)) => Ok(Some(crate::mldsa::lane::Lane::new(set, b))),
        _ => Err(refuse("V12", format!("program.json: mldsa_lane = {x} is not {{\"set\": 44 or 87, \"b\": b, optionally \"message_bytes\": 512}}"))),
    }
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
        mldsa: opts.mldsa,
    })
}

/// The loaded bytes of [`RAM_START`, stack_end) (J5.3's verifier image; zero where no section writes), the first part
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
        mldsa: record.mldsa,
    }
}

/// The program key and the table. Full mode: the table from the ELF's admission sweep (J9.2) with every provider,
/// the image digest over the verifier image bytes, the text range, e_entry and the instruction-start digest (J4.2 item 2).
/// Committed mode needs the program slot's commitment under the parameter set's backend: [`program_key_committed`]
/// (refused here, Π7).
pub fn program_key(record: &ProgramRecord, providers: &[&dyn TemplateProvider]) -> Result<(ProgramKey, TableJ), Refusal> {
    let (table, starts) = checked_table(record, providers)?;
    let image = &record.image;
    let key = match record.mode {
        ProgramMode::Full => {
            let starts_digest = starts.digest(table.j_g).map_err(|e| refuse("J9.2", e))?;
            let digest = crate::zkvm::statement::program_image_digest(
                &runtime_bytes(record),
                image.text_start,
                image.text_end,
                image.entry,
                &starts_digest,
            );
            let digest = if table.modules.is_empty() {
                digest
            } else {
                let profile = super::modules::instance(digest, &table.modules);
                crate::zkvm::statement::digest_framed(b"nullstar/module-program/v1", &[&profile, &table.digest])
            };
            ProgramKey { image_digest: Some(digest), ..key_fields(record, &table, ProgramMode::Full) }
        }
        ProgramMode::Committed => return Err(refuse("Π7", "committed mode: program_key_committed (the program slot's commitment)")),
    };
    key.check()?;
    Ok((key, table))
}

/// The program key of committed-program mode (J9.3 mode 1; J4.2 items 4, 5): the table (J9.2), Prog (J9.3: the
/// table's column groups and Img′ of J9.5's block) committed as C_P under backend `B` on the program slot's certified
/// row (J10.5) through slot-local precommitment (`env`: `B`'s key environment), and the key with C_P's canonical
/// encoding and Prog's logical n_P; no image digest. The record must ask for committed mode. Refused, typed, before any
/// proof: the record's own checks (Π3, Π4, J9.2), a block no admitted window holds (Π4), no row of `B` for n_P
/// (J14.4), and [`ProgramKey::check`].
pub fn program_key_committed<B: crate::pcs::Pcs>(
    record: &ProgramRecord,
    providers: &[&dyn TemplateProvider],
    env: &crate::pcs::KeyEnv,
) -> Result<(ProgramKey, TableJ, CommittedProgram<B>), Refusal> {
    // On the prover's rayon pool ([`crate::runtime::workers`]): C_P's commitment.
    crate::runtime::workers::install("prover::keygen::program_key_committed", || {
        if record.mode != ProgramMode::Committed {
            return Err(refuse("Π7", "program_key_committed for a record in full mode"));
        }
        let (table, _starts) = checked_table(record, providers)?;
        if !table.modules.is_empty() { return Err(refuse("module", "module-backed templates require full program mode")); }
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
