//! J4b1: the code table's pieces against an independent model of J9.2 (`table_model.py`, written from the spec and
//! not shipped; its outputs are the fixtures in `tests/fixtures/table-model/`) (plan §4.3).
//!
//! - The instruction-start map (J9.2): merged ranges, starts and the encoding's digest of every ELF in
//!   `tests/fixtures/table-model/starts-model.jsonl` (the model's output) that is present: the repository's guest ELFs always,
//!   the external guest programs when `BINARY_JOLT_EXTERNAL_GUESTS` names their directory (`*/program.elf`).
//! - The sweep accepts exactly the ELFs `Image::parse` accepts on that set.
//!
//! - Guest rows on every instruction start of those ELFs (plan §4.3): AUIPC as mode IMM equals Jolt's value
//!   pc_A + sext(imm20 << 12); LINK = code_base | pc4 equals pc_A + len on every guest control row in the window.
//!
//! TODO(J9.2): the table digest (`TableJ::build`) against the model once placement lands.

use binary_jolt::jolt_eei::image::Image;
use binary_jolt::jolt_eei::layout::{Layout, MemConfig, RAM_START};
use binary_jolt::jolt_mode::params::{ElfBytes, ProgramMode, ProgramRecord};
use binary_jolt::jolt_mode::table::compile::{guest, Guest, GuestCtx};
use binary_jolt::jolt_mode::table::place::Unprovided;
use binary_jolt::jolt_mode::table::sweep::{guest_slots, starts_from_elf};
use binary_jolt::jolt_mode::table::width_rule;
use binary_jolt::jolt_mode::table::wvec::{kflag, kmode};
use binary_jolt::jolt_mode::table::TableJ;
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
    let Some(dir) = std::env::var_os("BINARY_JOLT_EXTERNAL_GUESTS") else {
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

/// The external guest programs, by sha256, when `BINARY_JOLT_EXTERNAL_GUESTS` names their directory.
fn external_elfs() -> HashMap<String, Vec<u8>> {
    let Some(dir) = std::env::var_os("BINARY_JOLT_EXTERNAL_GUESTS") else {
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
fn start_maps_equal_the_model() {
    let model =
        std::fs::read_to_string(repo().join("tests/fixtures/table-model/starts-model.jsonl")).unwrap();
    let repo_shas = repo_elfs();
    let mut have = external_elfs();
    have.extend(repo_shas.clone());
    let mut checked = std::collections::HashSet::new();
    for line in model.lines() {
        let r: serde_json::Value = serde_json::from_str(line).unwrap();
        let sha = r["elf_sha256"].as_str().unwrap();
        let Some(elf) = have.get(sha) else { continue };
        let image = Image::parse(elf).expect("the model's ELFs are admitted by Image::parse");
        let st = starts_from_elf(elf, &image).unwrap();
        let j_g = guest_slots(image.text_end);
        assert_eq!(j_g, r["j_g"].as_u64().unwrap(), "{sha}: J_G");
        assert_eq!(
            st.starts.len() as u64,
            r["starts"].as_u64().unwrap(),
            "{sha}: start count"
        );
        let ranges: Vec<(u64, u64)> = r["ranges"]
            .as_array()
            .unwrap()
            .iter()
            .map(|p| {
                let f = |i: usize| {
                    u64::from_str_radix(p[i].as_str().unwrap().trim_start_matches("0x"), 16)
                        .unwrap()
                };
                (f(0), f(1))
            })
            .collect();
        assert_eq!(st.ranges, ranges, "{sha}: merged ranges");
        assert_eq!(
            hex(&st.digest(j_g).unwrap()),
            r["digest"].as_str().unwrap(),
            "{sha}: start-map digest"
        );
        checked.insert(sha.to_string());
    }
    eprintln!(
        "start maps checked against the model: {} distinct ELFs",
        checked.len()
    );
    for sha in repo_shas.keys() {
        assert!(
            checked.contains(sha),
            "the repository's guest ELF {sha} is missing from the model's output"
        );
    }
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
    }
}

#[test]
fn the_table_builds_on_every_elf_without_providers() {
    // Before A's and C's providers land: template instructions are non-live (Unprovided::NonLive), so the tables are
    // not the spec's yet. Checked: every premise of `premises::check` and P_entry hold; J_G; every plain start's row
    // is `compile::guest`'s at the table's w_pc.
    // The table digests equal the independent model's (`table_model.py --table`, tests/fixtures/table-model/table-model.jsonl),
    // and every repository ELF is in it. TODO(J9.2): with A's and C's providers once their Python sources exist.
    let model: HashMap<String, serde_json::Value> =
        std::fs::read_to_string(repo().join("tests/fixtures/table-model/table-model.jsonl"))
            .unwrap()
            .lines()
            .map(|l| serde_json::from_str::<serde_json::Value>(l).unwrap())
            .map(|r| (r["elf_sha256"].as_str().unwrap().to_string(), r))
            .collect();
    for sha in repo_elfs().keys() {
        assert!(
            model.contains_key(sha),
            "{sha}: missing from table-model.jsonl"
        );
    }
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
        if let Some(m) = model.get(sha) {
            let want = (
                m["w_f"].as_u64().unwrap(),
                m["j_g"].as_u64().unwrap(),
                m["live"].as_u64().unwrap(),
                m["table_digest"].as_str().unwrap().to_string(),
            );
            assert_eq!(
                (t.w_f as u64, t.j_g, live, hex(&t.digest)),
                want,
                "{sha}: the table against the model"
            );
        }
    }
}

fn sweep_byte(rec: &ProgramRecord, a: u64) -> u8 {
    binary_jolt::jolt_mode::table::sweep::image_byte(&rec.image, a)
}

/// J4g's `System` answering only EBREAK (it also provides FENCE): the integration's replacement for J4b1's stand-in
/// Every other template instruction is left to `Unprovided::NonLive`.
struct J4gEbreakOnly;

impl binary_jolt::jolt_mode::templates::TemplateProvider for J4gEbreakOnly {
    fn name(&self) -> &'static str {
        "J4g's System, EBREAK only"
    }
    fn provide(
        &self,
        site: &binary_jolt::jolt_mode::templates::Site,
    ) -> binary_jolt::jolt_mode::templates::Provided {
        if site.word != 0x0010_0073 {
            return binary_jolt::jolt_mode::templates::Provided::NotMine;
        }
        binary_jolt::jolt_mode::templates::system::System.provide(site)
    }
}

#[test]
fn an_ebreak_halt_away_from_ram_start_targets_its_own_slot() {
    // The corpus finding (J4h c3, j2fix/vr40-classes; J9.2 "Targets", erratum E5 at spec 11c570f04): the guest
    // halts with C.EBREAK at 0x80000b7a. A template's
    // static target is relocated by pc_A (place::instantiate), so the row targets its own slot (a self-jump, the
    // halt), not coordinate 0. Fixture: tests/fixtures/table-model/fixtures/vr40-classes (J2-fix's generated guest).
    let dir = repo().join("tests/fixtures/table-model/fixtures/vr40-classes");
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
        r.flags & (kflag::LIVE | kflag::JUMP | kflag::HALT_OK),
        kflag::LIVE | kflag::JUMP | kflag::HALT_OK
    );
    assert_eq!(
        r.target as u64,
        pc - RAM_START,
        "the EBREAK self-jump targets its own slot"
    );
    assert_eq!(r.pc4 as u64, pc - RAM_START + 2);
    // The whole table equals the independent model's with the same stand-in (written from J8.5 and J9.2's erratum E5):
    // `table_model.py --ebreak --table program.elf:program.json` (w_f 11, J_G 1480, 932 live rows; without the
    // stand-in 931 rows, bbcac827...).
    assert_eq!((t.w_f, t.j_g), (11, 1480));
    assert_eq!(
        hex(&t.digest),
        "c6f4a9967f9914bd3668cda48bd3c04340a96892c2fc8a42b198572781009e09"
    );
}

/// J4g's three providers on every ELF (gap 1's obligation): the table with A's real templates (C's left non-live), its
/// R_pool and digest, and the census of A's instructions it instantiates, per kind. The model comparison
/// (`table_model.py --providers a`) reads the printed lines.
#[test]
fn the_table_with_j4g_providers() {
    use binary_jolt::jolt_mode::templates::{atomic, system, traps};
    let configs = external_configs();
    let mut have = external_elfs();
    have.extend(repo_elfs());
    let model_a: HashMap<String, serde_json::Value> =
        std::fs::read_to_string(repo().join("tests/fixtures/table-model/table-model-a.jsonl"))
            .unwrap()
            .lines()
            .map(|l| serde_json::from_str::<serde_json::Value>(l).unwrap())
            .map(|r| (r["elf_sha256"].as_str().unwrap().to_string(), r))
            .collect();
    let mut names: Vec<&String> = have.keys().collect();
    names.sort();
    for sha in names {
        let elf = &have[sha];
        let rec = record(elf, configs.get(sha));
        let providers: [&dyn binary_jolt::jolt_mode::templates::TemplateProvider; 3] =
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
            let Ok((w, _)) = binary_jolt::jolt_eei::decode::instruction(
                p,
                next,
                binary_jolt::jolt_eei::decode::When::Execute,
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
        // The independent model with A's templates written from J8 (and E5, E6 at spec c83bc750e, 02f1bb5f0, 813798656):
        // `table_model.py --providers a --table` (tests/fixtures/table-model/table-model-a.jsonl) gives the same table on every ELF.
        let m = &model_a[sha];
        let want = (
            m["w_f"].as_u64().unwrap(),
            m["j_g"].as_u64().unwrap(),
            m["r_pool"].as_u64().unwrap(),
            m["live"].as_u64().unwrap(),
            m["table_digest"].as_str().unwrap().to_string(),
        );
        assert_eq!(
            (t.w_f as u64, t.j_g, t.r_pool, live as u64, hex(&t.digest)),
            want,
            "{sha}: the table with A's providers against the model"
        );
    }
}
