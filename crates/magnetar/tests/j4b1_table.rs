//! J4b1: the code table's pieces on the repository's guest ELFs, and on the external guest programs when
//! `MAGNETAR_EXTERNAL_GUESTS` names their directory (`*/program.elf`) (plan §4.3).
//!
//! - Guest rows on every instruction start of those ELFs: AUIPC as mode IMM equals Jolt's value
//!   pc_A + sext(imm20 << 12); LINK = code_base | pc4 equals pc_A + len on every guest control row in the window.
//! - The table builds on every ELF, without providers and with J4g's providers.
//! - An EBREAK halt away from RAM_START targets its own slot (`tests/fixtures/vr40-classes`).

use magnetar::zkvm::jolt_eei::image::Image;
use magnetar::zkvm::jolt_eei::layout::{Layout, MemConfig, RAM_START};
use magnetar::zkvm::prover::params::{ElfBytes, ProgramMode, ProgramRecord};
use magnetar::zkvm::prover::table::compile::{guest, Guest, GuestCtx};
use magnetar::zkvm::prover::table::place::Unprovided;
use magnetar::zkvm::prover::table::sweep::{guest_slots, starts_from_elf};
use magnetar::zkvm::prover::table::width_rule;
use magnetar::zkvm::prover::table::wvec::{kflag, kmode};
use magnetar::zkvm::prover::table::TableJ;
use sha2::{Digest, Sha256};
use std::collections::HashMap;
use std::path::{Path, PathBuf};

fn repo() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn hex(b: &[u8]) -> String {
    b.iter().map(|x| format!("{x:02x}")).collect()
}

fn by_sha(paths: Vec<PathBuf>) -> HashMap<String, Vec<u8>> {
    paths
        .into_iter()
        .filter_map(|p| std::fs::read(p).ok())
        .map(|b| (hex(&Sha256::digest(&b)), b))
        .collect()
}

/// The repository's tracked guest ELFs, by sha256.
fn repo_elfs() -> HashMap<String, Vec<u8>> {
    let mut paths: Vec<PathBuf> = Vec::new();
    for dir in [
        "tests/fixtures/guests-phase-a",
        "tests/fixtures/m-isa/rv64i",
        "tests/fixtures/m-isa/rv64im",
    ] {
        let rd = std::fs::read_dir(repo().join(dir)).unwrap();
        paths.extend(
            rd.flatten()
                .map(|e| e.path())
                .filter(|p| p.extension().is_some_and(|x| x == "elf")),
        );
    }
    by_sha(paths)
}

/// The external guest programs' `program.json` texts, by the sha256 of their ELF.
fn external_configs() -> HashMap<String, Vec<u8>> {
    let Some(dir) = std::env::var_os("MAGNETAR_EXTERNAL_GUESTS") else {
        return HashMap::new();
    };
    let rd = std::fs::read_dir(dir).unwrap();
    rd.flatten()
        .filter_map(|e| {
            Some((
                std::fs::read(e.path().join("program.elf")).ok()?,
                std::fs::read(e.path().join("program.json")).ok()?,
            ))
        })
        .map(|(elf, json)| (hex(&Sha256::digest(&elf)), json))
        .collect()
}

/// The external guest programs, by sha256, when `MAGNETAR_EXTERNAL_GUESTS` names their directory.
fn external_elfs() -> HashMap<String, Vec<u8>> {
    let Some(dir) = std::env::var_os("MAGNETAR_EXTERNAL_GUESTS") else {
        return HashMap::new();
    };
    let rd = std::fs::read_dir(dir).unwrap();
    by_sha(
        rd.flatten()
            .map(|e| e.path().join("program.elf"))
            .filter(|p| p.exists())
            .collect(),
    )
}

#[test]
fn auipc_and_link_on_every_start() {
    let mut have = external_elfs();
    have.extend(repo_elfs());
    let (mut auipc, mut control) = (0u64, 0u64);
    for (sha, elf) in &have {
        let image = Image::parse(elf).unwrap();
        let st = starts_from_elf(elf, &image).unwrap();
        let w_pc = width_rule(guest_slots(image.text_end), 0).unwrap() + 1;
        let ctx = GuestCtx::new(RAM_START, w_pc, 0);
        // The loaded bytes (a later run wins, as the image's byte map), read without materializing a map.
        let byte = |a: u64| {
            image
                .loaded
                .iter()
                .rev()
                .find_map(|(at, d)| a.checked_sub(*at).and_then(|i| d.get(i as usize)).copied())
                .unwrap_or(0)
        };
        let half = |a: u64| u16::from_le_bytes([byte(a), byte(a + 1)]);
        for &pc in st.starts.iter().filter(|&&pc| pc & 1 == 0) {
            let (p, next) = (half(pc), half(pc + 2));
            let Guest::Row(r) = guest(p, next, pc, &ctx) else {
                continue;
            };
            let len = if p & 3 == 3 { 4 } else { 2 };
            let w = if len == 4 {
                p as u32 | (next as u32) << 16
            } else {
                0
            };
            if len == 4 && w & 0x7f == 0x17 && (w >> 7) & 31 != 0 {
                // Jolt's AUIPC: rd = pc + sext(imm20 << 12) (tracer/src/instruction/auipc.rs).
                let want = pc.wrapping_add(((w & 0xffff_f000) as i32) as i64 as u64);
                assert_eq!(
                    (r.mode, r.imm),
                    (1 << kmode::IMM, want),
                    "{sha}: auipc at {pc:#x}"
                );
                auipc += 1;
            }
            let ctl = r.flags & (kflag::JUMP | kflag::BR_EQ | kflag::BR_LT) != 0;
            if ctl && r.pc4 != ctx.marker() {
                assert_eq!(RAM_START | r.pc4 as u64, pc + len, "{sha}: LINK at {pc:#x}");
                control += 1;
            }
        }
    }
    eprintln!("AUIPC rows checked: {auipc}; control rows with LINK = pc_A + len: {control}");
    assert!(auipc > 0 && control > 0);
}

/// Π for an ELF: its program.json's `MemoryConfig` when it has one, else a small default.
fn record(elf: &[u8], json: Option<&Vec<u8>>) -> ProgramRecord {
    let image = Image::parse(elf).unwrap();
    let size = image.program_size();
    let config = match json {
        Some(j) => MemConfig::from_program_json(j, size).unwrap(),
        None => MemConfig {
            max_input_size: 4096,
            max_trusted_advice_size: 0,
            max_untrusted_advice_size: 0,
            max_output_size: 4096,
            stack_size: 1 << 20,
            heap_size: 1 << 20,
            program_size: size,
        },
    };
    let layout = Layout::new(&config).unwrap();
    ProgramRecord {
        image,
        elf: Some(ElfBytes::new(elf.to_vec())),
        config,
        layout,
        mode: ProgramMode::Committed, // the corpus has tables above J9.3's full-mode bounds; the table is the same in both modes
        n_max: 24,
        mldsa: None,
    }
}

#[test]
fn the_table_builds_on_every_elf_without_providers() {
    // Without providers template instructions are non-live (Unprovided::NonLive). Checked: every premise of
    // `premises::check` and P_entry hold; J_G; every plain start's row is `compile::guest`'s at the table's w_pc.
    let configs = external_configs();
    let mut have = external_elfs();
    have.extend(repo_elfs());
    for (sha, elf) in &have {
        let rec = record(elf, configs.get(sha));
        let (t, st) = TableJ::build_with(elf, &rec, &[], Unprovided::NonLive)
            .unwrap_or_else(|e| panic!("{sha}: {e}"));
        assert_eq!(t.j_g, guest_slots(rec.image.text_end));
        assert_eq!(t.r_pool, 0);
        let ctx = GuestCtx::new(RAM_START, t.w_pc(), rec.layout.io_start());
        let (mut live, mut plain) = (0u64, 0u64);
        for &pc in st.starts.iter().filter(|&&pc| pc & 1 == 0) {
            let j = ((pc - RAM_START) / 2) as usize;
            let half = |a: u64| u16::from_le_bytes([sweep_byte(&rec, a), sweep_byte(&rec, a + 1)]);
            if let Guest::Row(r) = guest(half(pc), half(pc + 2), pc, &ctx) {
                assert_eq!(t.row(j), &r, "{sha}: row {j}");
                plain += 1;
            }
        }
        for j in 0..t.j_g {
            if !st.is_start(RAM_START + 2 * j) {
                assert_eq!(t.row(j as usize).flags & kflag::LIVE, 0, "{sha}: non-start {j}");
            }
        }
        live += t
            .rows()
            .iter()
            .filter(|r| r.flags & kflag::LIVE != 0)
            .count() as u64;
        eprintln!(
            "{sha}: w_f {} J_G {} live {live} plain starts {plain} digest {}",
            t.w_f,
            t.j_g,
            hex(&t.digest)
        );
        assert!(live >= plain);
    }
}

fn sweep_byte(rec: &ProgramRecord, a: u64) -> u8 {
    magnetar::zkvm::prover::table::sweep::image_byte(&rec.image, a)
}

/// J4g's `System` answering only EBREAK (it also provides FENCE): the integration's replacement for J4b1's stand-in
/// Every other template instruction is left to `Unprovided::NonLive`.
struct J4gEbreakOnly;

impl magnetar::zkvm::prover::templates::TemplateProvider for J4gEbreakOnly {
    fn name(&self) -> &'static str {
        "J4g's System, EBREAK only"
    }
    fn provide(
        &self,
        site: &magnetar::zkvm::prover::templates::Site,
    ) -> magnetar::zkvm::prover::templates::Provided {
        if site.word != 0x0010_0073 {
            return magnetar::zkvm::prover::templates::Provided::NotMine;
        }
        magnetar::zkvm::prover::templates::system::System.provide(site)
    }
}

#[test]
fn an_ebreak_halt_away_from_ram_start_targets_its_own_slot() {
    // J9.2 "Targets", erratum E5: the guest halts with C.EBREAK at 0x80000b7a. A template's static target is relocated
    // by pc_A (place::instantiate), so the row targets its own slot (a self-jump, the halt), not coordinate 0.
    // Fixture: tests/fixtures/vr40-classes (a generated guest; tools/fixture-guests/asm/gen_j2fix_elfs.py).
    let dir = repo().join("tests/fixtures/vr40-classes");
    let elf = std::fs::read(dir.join("program.elf")).unwrap();
    assert_eq!(
        hex(&Sha256::digest(&elf)),
        "3dde5f97dd7cb8e5c942b7a7a9ca7b018c814d6d07298048aa49034f6b00b93b"
    );
    let rec = record(
        &elf,
        Some(&std::fs::read(dir.join("program.json")).unwrap()),
    );
    let (t, _) = TableJ::build_with(&elf, &rec, &[&J4gEbreakOnly], Unprovided::NonLive).unwrap();
    let pc = 0x8000_0b7au64;
    assert_eq!(
        sweep_byte(&rec, pc) as u16 | (sweep_byte(&rec, pc + 1) as u16) << 8,
        0x9002,
        "C.EBREAK"
    );
    let j = ((pc - RAM_START) / 2) as usize;
    let r = t.row(j);
    assert_eq!(
        r.flags & (kflag::LIVE | kflag::JUMP | kflag::EBREAK),
        kflag::LIVE | kflag::JUMP | kflag::EBREAK
    );
    assert_eq!(
        r.target as u64,
        pc - RAM_START,
        "the EBREAK self-jump targets its own slot"
    );
    assert_eq!(r.pc4 as u64, pc - RAM_START + 2);
    // The whole table with this stand-in: w_f 11, J_G 1480.
    assert_eq!((t.w_f, t.j_g), (11, 1480));
    assert_eq!(
        hex(&t.digest),
        "cd0b21254003e5f21e61f2ebba6432c95e61f11a474e494843d200dcf724de9f"
    );
}

/// J4g's three providers on every ELF (gap 1's obligation): the table with A's real templates (C's left non-live), its
/// R_pool and digest, and the census of A's instructions it instantiates, per kind.
#[test]
fn the_table_with_j4g_providers() {
    use magnetar::zkvm::prover::templates::{atomic, system, traps};
    let configs = external_configs();
    let mut have = external_elfs();
    have.extend(repo_elfs());
    let mut names: Vec<&String> = have.keys().collect();
    names.sort();
    for sha in names {
        let elf = &have[sha];
        let rec = record(elf, configs.get(sha));
        let providers: [&dyn magnetar::zkvm::prover::templates::TemplateProvider; 3] =
            [&traps::Traps, &atomic::Atomics, &system::System];
        let (t, st) = TableJ::build_with(elf, &rec, &providers, Unprovided::NonLive)
            .unwrap_or_else(|e| panic!("{sha}: {e}"));
        let mut census: std::collections::BTreeMap<String, u64> = Default::default();
        for j in 0..t.j_g {
            let pc = RAM_START + 2 * j;
            if pc < rec.image.text_start || pc >= rec.image.text_end {
                continue;
            }
            let p = sweep_byte(&rec, pc) as u16 | (sweep_byte(&rec, pc + 1) as u16) << 8;
            let next = sweep_byte(&rec, pc + 2) as u16 | (sweep_byte(&rec, pc + 3) as u16) << 8;
            let Ok((w, _)) = magnetar::zkvm::jolt_eei::decode::instruction(
                p,
                next,
                magnetar::zkvm::jolt_eei::decode::When::Execute,
            ) else {
                continue;
            };
            let key = match w & 0x7f {
                0x0f => "fence".to_string(),
                0x73 => format!("system {:#x} f3 {}", w >> 20, (w >> 12) & 7),
                0x2f => format!("amo f5 {:#x} f3 {}", w >> 27, (w >> 12) & 7),
                _ => continue,
            };
            let live = t.row(j as usize).flags & kflag::LIVE != 0;
            *census
                .entry(format!(
                    "{key} {}{}",
                    if live { "live" } else { "nonlive" },
                    if st.is_start(pc) { "" } else { " nonstart" }
                ))
                .or_default() += 1;
        }
        let live = t
            .rows()
            .iter()
            .filter(|r| r.flags & kflag::LIVE != 0)
            .count();
        eprintln!(
            "J4G {sha}: w_f {} J_G {} R_pool {} live {live} digest {} census {:?}",
            t.w_f,
            t.j_g,
            t.r_pool,
            hex(&t.digest),
            census
        );
    }
}
