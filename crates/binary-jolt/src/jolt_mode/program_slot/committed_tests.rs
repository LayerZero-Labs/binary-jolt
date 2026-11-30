//! J4b2's I1-02 tests: committed-program mode end to end (J9.3 mode 1; key generation with C_P under the backend, the
//! program slot first in the layout, Shout's V_i and RAM Twist's u_q as program-slot claims, one opening per slot),
//! with an independent oracle for Prog and C_P and the invalid witnesses of the program slot: a wrong C_P, another
//! program's C_P, and a prover table that is not the committed one.
//!
//! Programs (each skipped without its variable): `fibonacci` under `BINARY_JOLT_EXTERNAL_GUESTS`; a corpus program full mode
//! refuses (Π7) from `J4B2_PI7_GUEST`, with its fixture's trusted advice committed as C_T after C_P (the
//! full slot set); and generated programs whose text exceeds full mode's 2^15 rows, so committed mode is their only mode: w_f = 16
//! end to end, and w_f = 21 for the program slot at J10's w_f = 21 shape (n_P = 29, 2^22 carriers).

use super::*;
use crate::jolt_eei::layout::{Layout, MemConfig};
use crate::jolt_eei::Fixture;
use crate::pcs::{KeyEnv, Lifetime, Pcs, Precommitment, Role, SlotSpec, TRACE};
use crate::jolt_mode::advice::{d_u_byte, trusted_digest, trusted_slot_spec, AdvicePublic, TrustedAdvice};
use crate::jolt_mode::assemble::parts_from_elf_committed;
use crate::jolt_mode::e2e::{prove, verify_unadmitted};
use crate::jolt_mode::keygen::{program_key, program_key_committed, program_record_with, KeygenOptions};
use crate::jolt_mode::params::{ProgramKey, ProgramMode};
use crate::jolt_mode::slots::{committed_log, precommit, SlotLayout, PROGRAM, TRUSTED};
use crate::jolt_mode::templates::TemplateProvider;
use crate::jolt_mode::testkit::Parts;
use crate::jolt_mode::types::PublicJ;
use std::path::PathBuf;
use std::time::Instant;

/// Every template provider (J4d's, then J4g's), as key generation uses them.
fn providers() -> Vec<&'static dyn TemplateProvider> {
    use crate::jolt_mode::templates::{atomic::Atomics, system::System, traps::Traps};
    let mut all = crate::jolt_mode::testkit::honest::gen::providers();
    all.extend([&System as &dyn TemplateProvider, &Traps, &Atomics]);
    all
}

fn name<B: Pcs>() -> String {
    std::any::type_name::<B>().replace("binary_jolt::pcs::", "")
}

fn scratch<B: Pcs>(what: &str) -> PathBuf {
    let tag: String = name::<B>().chars().map(|c| if c.is_ascii_alphanumeric() { c } else { '-' }).collect();
    std::env::temp_dir().join(format!("binary-jolt-i1-02-{tag}-{what}-{}", std::process::id()))
}

fn keys<B: Pcs>(layout: &crate::pcs::Layout, env: &KeyEnv) -> (B::ProverKey, B::VerifierKey) {
    let params = B::params(layout).unwrap();
    (B::prover_key(&params, env).unwrap(), B::verifier_key(&params, env).unwrap())
}

/// The external guest program `<name>` under `BINARY_JOLT_EXTERNAL_GUESTS`: program.elf, program.json and its inputs.
fn example(name: &str) -> Option<(Vec<u8>, MemConfig, Fixture)> {
    let Ok(examples) = std::env::var("BINARY_JOLT_EXTERNAL_GUESTS") else {
        eprintln!("BINARY_JOLT_EXTERNAL_GUESTS unset: skipping {name}");
        return None;
    };
    let dir = std::path::Path::new(&examples).join(name);
    let elf = std::fs::read(dir.join("program.elf")).unwrap();
    let json = std::fs::read(dir.join("program.json")).unwrap();
    let image = crate::jolt_eei::image::Image::parse(&elf).unwrap();
    let config = MemConfig::from_program_json(&json, image.program_size()).unwrap();
    Some((elf, config, Fixture::read(&dir).unwrap()))
}

/// A little-endian ELF64 RISC-V file with `.text` (PROGBITS, ALLOC | EXECINSTR) holding `text` at RAM_START, then
/// `.shstrtab`; the entry is RAM_START (as J4b1's test helpers build it).
fn elf_file(text: &[u8]) -> Vec<u8> {
    let names = b"\0.text\0.shstrtab\0";
    let mut f = vec![0u8; 0x1000];
    let mut secs = vec![(0u32, 0u32, 0u64, 0u64, 0u64, 0u64)];
    secs.push((1, 1, 6, RAM_START, f.len() as u64, text.len() as u64));
    f.extend_from_slice(text);
    secs.push((7, 3, 0, 0, f.len() as u64, names.len() as u64));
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

/// The generated committed-only program: `count` times `addi x5, x5, 1`, then the end J6.4 proves (store 1 to the
/// termination word, as a Jolt guest does) and the stall `jal x0, 0` (J5.7's halt). Its text of 4·(count + 5) bytes
/// gives J_G = 2·(count + 5) guest slots: above 2^15 (w_f = 16) for count ≥ 16 380.
fn long_program(count: usize) -> (Vec<u8>, MemConfig, Fixture) {
    long_program_with(count, 0)
}

/// [`long_program`] with `max_trusted` bytes of trusted advice declared in its memory configuration.
fn long_program_with(count: usize, max_trusted: u64) -> (Vec<u8>, MemConfig, Fixture) {
    let config = MemConfig { max_input_size: 64, max_trusted_advice_size: max_trusted, max_untrusted_advice_size: 0, max_output_size: 64, stack_size: 4096, heap_size: 32768, program_size: 0 };
    let text = |termination: u64| -> Vec<u8> {
        // `li x6, termination` (below RAM_START = 2^31): lui's 20 bits, then addiw adds the sign-extended low 12 in 32
        // bits (lui of 0x80000 sign-extends; addiw's 32-bit result does not).
        assert!(termination < RAM_START, "the I/O region is below RAM_START");
        let hi = (termination + 0x800) >> 12;
        let lo = termination.wrapping_sub(hi << 12) as u32 & 0xfff;
        let mut words = vec![0x0012_8293u32; count]; // addi x5, x5, 1
        words.push((hi as u32 & 0xf_ffff) << 12 | 6 << 7 | 0x37); // lui x6, hi
        words.push(lo << 20 | 6 << 15 | 6 << 7 | 0x1b); // addiw x6, x6, lo
        words.push(1 << 20 | 7 << 7 | 0x13); // addi x7, x0, 1
        words.push(7 << 20 | 6 << 15 | 0x23); // sb x7, 0(x6)
        words.push(0x0000_006f); // jal x0, 0
        words.iter().flat_map(|w| w.to_le_bytes()).collect()
    };
    // The termination word's address is the layout's for the image's program_size (the text's length is fixed).
    let program_size = Image::parse(&elf_file(&text(0))).unwrap().program_size();
    let termination = Layout::new(&MemConfig { program_size, ..config }).unwrap().termination;
    (elf_file(&text(termination)), config, Fixture::default())
}

/// Prog's bits from the table and the image directly, by J9.3's placement and J10.4's bit order (the oracle, written
/// without `ProgramSlot`): column group X at its base, bit f + 2^c_X·k = bit f of X at row k; Img′ at its base, bit
/// b + 64·j = bit b of doubleword j of the aligned block; zero elsewhere.
fn oracle_prog(table: &TableJ, image: &Image, layout: &Layout) -> (u32, Vec<bool>) {
    let words = image_words(image);
    let ram_w = (RAM_START - layout.io_start()) / 8;
    let (m, a0) = image_block(words.len() as u64, ram_w);
    // J9.3's placement (rv64m.md M12), written here again: sizes descending, ties in J9.3's order, each at the running
    // sum of the larger ones (a descending list of powers of two packs without gaps).
    use ProgGroup::*;
    let w = table.w_f;
    let mut comps: Vec<(SlotPoly, u32)> = vec![
        (SlotPoly::Program(Rom0), w + 7),
        (SlotPoly::Program(Rom1), w + 6),
        (SlotPoly::Program(Rom3), w + 4),
        (SlotPoly::Program(QKind), w + 3),
        (SlotPoly::Program(QLd), w + 3),
        (SlotPoly::Program(QSt), w + 2),
        (SlotPoly::ProgramImage, m + 6),
    ];
    comps.sort_by_key(|c| std::cmp::Reverse(c.1));
    let total: u64 = comps.iter().map(|c| 1u64 << c.1).sum();
    let n_p = 64 - (total - 1).leading_zeros();
    let mut at = 0u64;
    let comps: Vec<Component> = comps
        .into_iter()
        .map(|(poly, log_size)| {
            let c = Component { poly, log_size, base: at };
            at += 1 << log_size;
            c
        })
        .collect();
    let mut bits = vec![false; 1 << n_p];
    for c in &comps {
        match c.poly {
            SlotPoly::Program(g) => {
                let cols = group_vars(g) as u64;
                for k in 0..1u64 << table.w_f {
                    let v = table.group(g, k as usize);
                    for f in 0..1u64 << cols {
                        bits[(c.base + (k << cols) + f) as usize] = (v >> f) & 1 == 1;
                    }
                }
            }
            SlotPoly::ProgramImage => {
                for j in 0..1u64 << m {
                    let at = a0 + j;
                    let w = if at >= ram_w && at - ram_w < words.len() as u64 { words[(at - ram_w) as usize] } else { 0 };
                    for b in 0..64 {
                        bits[(c.base + 64 * j + b) as usize] = (w >> b) & 1 == 1;
                    }
                }
            }
            SlotPoly::TrustedAdvice => unreachable!(),
        }
    }
    (n_p, bits)
}

/// Key generation in committed mode against the oracle: Prog's n_P and every bit, the carriers at c_P (zero above
/// 2^n_P), C_P equal to J4m's precommitment of the oracle's carriers, the key's fields (committed, no image digest,
/// C_P's encoding, n_P), and the record checks shared with full mode; the generated program is refused in full mode
/// (Π7) and accepted in committed mode.
fn keygen_matches_the_oracle<B: Pcs>() {
    let dir = scratch::<B>("keygen");
    std::fs::create_dir_all(&dir).unwrap();
    let env = KeyEnv { scratch: &dir };
    let (elf, config, _) = long_program(20_000);
    let committed = KeygenOptions { mode: Some(ProgramMode::Committed), n_max: None };
    let full = KeygenOptions { mode: Some(ProgramMode::Full), n_max: None };
    let record = program_record_with(&elf, config, &committed).unwrap();
    assert_eq!(program_key(&program_record_with(&elf, config, &full).unwrap(), &providers()).err().map(|e| e.row), Some("Π7"), "full mode refuses w_f = 16");
    assert_eq!(program_key(&record, &providers()).err().map(|e| e.row), Some("Π7"), "program_key never makes a committed key");
    let (key, table, cp) = program_key_committed::<B>(&record, &providers(), &env).unwrap();
    assert_eq!((table.w_f, key.mode, key.image_digest), (16, ProgramMode::Committed, None));
    let (n_p, bits) = oracle_prog(&table, &record.image, &record.layout);
    assert_eq!((key.n_p, cp.slot.n_p), (n_p, n_p));
    assert!((0..1u64 << n_p).all(|x| cp.slot.bit(x) == bits[x as usize]), "Prog equals the oracle bit for bit");
    let carriers = cp.slot.committed_carriers(cp.log_carriers);
    assert_eq!(carriers.len(), 1 << cp.log_carriers);
    assert!(carriers[1 << (n_p - 7)..].iter().all(|&w| w == 0), "zero above 2^n_P");
    let spec = SlotSpec { id: PROGRAM, role: Role::Program, lifetime: Lifetime::Preprocessed, log_carriers: cp.log_carriers, live_carriers: None };
    let oracle_carriers: Vec<u128> = (0..1usize << cp.log_carriers)
        .map(|c| (0..128).fold(0u128, |w, i| w | ((bits.get(128 * c + i).copied().unwrap_or(false) as u128) << i)))
        .collect();
    let (_, oracle_encoding) = precommit::<B>(&spec, &oracle_carriers, &env).unwrap();
    assert_eq!(key.program_commitment.as_deref(), Some(oracle_encoding.as_slice()), "C_P is J4m's commitment of the oracle's Prog");
    assert_eq!(cp.encoding, oracle_encoding);
    key.check().unwrap();
    // A record in full mode is refused by the committed entry.
    assert_eq!(program_key_committed::<B>(&program_record_with(&elf, config, &full).unwrap(), &providers(), &env).err().map(|e| e.row), Some("Π7"));
    let _ = std::fs::remove_dir_all(&dir);
}

/// The program slot at J10's w_f = 21 shape: a generated program with w_f = 21 has n_P = 29 and c_P = 22 on a
/// backend whose least committed size is at most 22 (2^22 carriers, 64 MiB); key generation commits it, the carriers
/// above 2^(n_P − 7) are zero, and C_P is reproducible. Prints the times of key generation and of C_P alone.
fn keygen_at_the_large_shape<B: Pcs>() {
    let dir = scratch::<B>("large-shape");
    std::fs::create_dir_all(&dir).unwrap();
    let env = KeyEnv { scratch: &dir };
    let (elf, config, _) = long_program(600_000);
    let record = program_record_with(&elf, config, &KeygenOptions { mode: Some(ProgramMode::Committed), n_max: None }).unwrap();
    let t = Instant::now();
    let (key, table, cp) = program_key_committed::<B>(&record, &providers(), &env).unwrap();
    let keygen_s = t.elapsed().as_secs_f64();
    assert_eq!((table.w_f, key.n_p, cp.slot.n_p), (21, 29, 29));
    assert!(cp.log_carriers >= 22, "c_P = max(n_P − 7, c_min(B))");
    let carriers = cp.slot.committed_carriers(cp.log_carriers);
    assert_eq!(carriers.len(), 1 << cp.log_carriers);
    assert!(carriers[1 << 22..].iter().all(|&w| w == 0), "zero above 2^n_P");
    let t = Instant::now();
    let (_, again) = cp.slot.commit::<B>(cp.log_carriers, &env).unwrap();
    let commit_s = t.elapsed().as_secs_f64();
    assert_eq!(key.program_commitment.as_deref(), Some(again.as_slice()), "C_P is reproducible");
    key.check().unwrap();
    eprintln!(
        "I1-02 {}: the program slot at w_f = 21: n_P = {}, c_P = {} ({} carriers), C_P {} bytes; key generation {keygen_s:.2} s, C_P alone {commit_s:.2} s",
        name::<B>(),
        key.n_p,
        cp.log_carriers,
        carriers.len(),
        again.len()
    );
    let _ = std::fs::remove_dir_all(&dir);
}

/// C_T of `trusted` under `B` (J4m's slot-local precommitment of T's carriers at J10.5's committed size), its encoding
/// and the carriers, as e2e's I1-13 tests make it.
fn commit_trusted<B: Pcs>(config: &MemConfig, trusted: &[u8], env: &KeyEnv) -> (Precommitment<B>, Vec<u8>, Vec<u128>) {
    let t = TrustedAdvice::new(trusted, config.max_trusted_advice_size).unwrap();
    let log = committed_log::<B>(TRUSTED, Role::TrustedAdvice, Lifetime::Trusted, t.n_t()).unwrap();
    let carriers = t.carriers(log).unwrap();
    let (pre, encoding) = precommit::<B>(&trusted_slot_spec(log), &carriers, env).unwrap();
    (pre, encoding, carriers)
}

/// Makes `parts` carry the run's trusted advice `trusted` committed as C_T (`encoding`, `carriers`), as e2e's I1-13
/// tests do: the statement binds C_T's digest, the advice part has its trusted term, the slots gain the trusted slot
/// (J10.1: the program slot, then trusted advice, then the trace) and the witness T's carriers. The run is unchanged:
/// the fixture already put `trusted` in the trusted region.
fn add_trusted_advice<B: Pcs>(parts: &mut Parts, trusted: &[u8], encoding: &[u8], carriers: Vec<u128>) {
    parts.statement.trusted_advice = Some(trusted_digest(parts.params.backend as u8, encoding));
    parts.advice = AdvicePublic::new(&parts.key.config, parts.params.l_ram, d_u_byte(parts.statement.d_u), true).unwrap();
    parts.advice_w.trusted = trusted.to_vec();
    parts.slots = SlotLayout::kind1::<B>(&parts.key, &parts.params, &parts.statement).unwrap();
    parts.slots_w.trusted = Some(carriers);
}

/// The honest committed proof of `parts` under `B`: proves through e2e with `pre` as the precommitments (C_P, then
/// C_T with trusted advice), verifies with the verifier's C_T encoding `c_t`; returns the NARG.
fn honest<B: Pcs>(keys: &(B::ProverKey, B::VerifierKey), parts: &Parts, pre: Vec<Precommitment<B>>, c_t: Option<&[u8]>, what: &str) -> Vec<u8> {
    let (pk, vk) = keys;
    let (public, witness) = (parts.public(), parts.witness());
    let t = Instant::now();
    // Kind 1's prover and verifier run on the prover's pool (crate::workers).
    let narg = crate::workers::pins::on_the_pool(&["jolt_mode::e2e::prove_owned"], || prove::<B>(pk, &public, &witness, pre)).unwrap_or_else(|e| panic!("{what}: prove: {e:?}"));
    let prove_s = t.elapsed().as_secs_f64();
    crate::workers::pins::on_the_pool(&["jolt_mode::e2e::verify_unadmitted"], || verify_unadmitted::<B>(vk, &public, c_t, &narg)).unwrap_or_else(|e| panic!("{what}: verify: {e:?}"));
    eprintln!(
        "I1-02 {}: {what}: PROVED AND VERIFIED in committed mode, slots {:?}, n = {}, w_f = {}, n_P = {}, NARG {} bytes, prove {prove_s:.2} s",
        name::<B>(),
        parts.slots.pcs.slots(),
        parts.params.n,
        parts.key.w_f,
        parts.key.n_p,
        narg.len()
    );
    narg
}

fn rejected<E: std::fmt::Debug>(what: &str, r: std::result::Result<(), E>) {
    assert!(r.is_err(), "{what}: accepted");
    eprintln!("  rejected: {what}: {:?}", r.unwrap_err());
}

/// End to end in committed mode under `B`, on `elf`, with the program slot's invalid witnesses:
/// - the honest proof (C_P from key generation, the program slot first; C_T next when the fixture has trusted advice)
///   verifies;
/// - a wrong C_P (Prog with one bit flipped, committed): the verifier with that key rejects the honest NARG, and the
///   prover refuses the honest precommitment against it;
/// - another program's C_P (`other`'s): the verifier rejects; a prover holding that key and its precommitment but this
///   program's Prog makes a proof the verifier rejects, or refuses;
/// - the prover's table differs from the committed one in a row no cycle fetches (a zero row's imm): Shout's sumcheck
///   still balances, but its V_i are not Prog's, and the proof is rejected.
fn committed_end_to_end<B: Pcs>(what: &str, elf: &[u8], config: MemConfig, fixture: &Fixture, other: &[u8], other_config: MemConfig) {
    let dir = scratch::<B>(what);
    std::fs::create_dir_all(&dir).unwrap();
    let env = KeyEnv { scratch: &dir };
    let committed = ["jolt_mode::assemble::Preprocessed::committed", "jolt_mode::assemble::Preprocessed::assemble", "jolt_mode::keygen::program_key_committed"];
    let (mut parts, h, cp) = crate::workers::pins::on_the_pool(&committed, || parts_from_elf_committed::<B>(elf, config, fixture, &providers(), &env).unwrap());
    let trusted = &fixture.trusted_advice;
    let c_t = (!trusted.is_empty()).then(|| {
        let (_, encoding, carriers) = commit_trusted::<B>(&config, trusted, &env);
        add_trusted_advice::<B>(&mut parts, trusted, &encoding, carriers);
        encoding
    });
    let c_t = c_t.as_deref();
    let ids: Vec<_> = parts.slots.pcs.slots().iter().map(|s| s.id).collect();
    let expected = if c_t.is_some() { vec![PROGRAM, TRUSTED, TRACE] } else { vec![PROGRAM, TRACE] };
    assert_eq!(ids, expected, "J10.1: the program slot, trusted advice, the trace");
    assert_eq!(parts.slots_w.program.as_ref().map(|c| c.len()), Some(1 << cp.log_carriers));
    eprintln!(
        "I1-02 {}: {what}: n = {}, L = {}, w_f = {}, n_P = {}, c_P = {}, trusted advice {} bytes",
        name::<B>(),
        h.n,
        h.l_ram,
        parts.key.w_f,
        cp.slot.n_p,
        cp.log_carriers,
        trusted.len()
    );
    // The precommitments in layout order, fresh for each prove call (a precommitment is not Clone; both commitments
    // are deterministic): `c_p`, then C_T with trusted advice.
    let pre = |c_p: Precommitment<B>| -> Vec<Precommitment<B>> {
        std::iter::once(c_p).chain(c_t.map(|_| commit_trusted::<B>(&config, trusted, &env).0)).collect()
    };
    let pair = keys::<B>(&parts.slots.pcs, &env);
    let narg = honest::<B>(&pair, &parts, pre(cp.precommitment), c_t, what);
    let (pk, vk) = &pair;
    let witness = parts.witness();
    let record = program_record_with(elf, config, &KeygenOptions { mode: Some(ProgramMode::Committed), n_max: None }).unwrap();
    let fresh = || commit_program::<B>(&parts.table, &record.image, &record.layout, crate::jolt_mode::L_MAX, &env).unwrap();
    assert_eq!(fresh().encoding, cp.encoding, "commit_program is deterministic");
    // A wrong C_P: Prog with one bit flipped (in rom0 of row 0), committed under the same row.
    let mut flipped = cp.slot.committed_carriers(cp.log_carriers);
    let rom0 = cp.slot.component(SlotPoly::Program(ProgGroup::Rom0)).unwrap().base;
    flipped[(rom0 >> 7) as usize] ^= 1;
    let spec = SlotSpec { id: PROGRAM, role: Role::Program, lifetime: Lifetime::Preprocessed, log_carriers: cp.log_carriers, live_carriers: None };
    let (_, wrong) = precommit::<B>(&spec, &flipped, &env).unwrap();
    assert_ne!(wrong, cp.encoding);
    let wrong_key = ProgramKey { program_commitment: Some(wrong), ..parts.key.clone() };
    rejected("a wrong C_P in the verifier's key", verify_unadmitted::<B>(vk, &PublicJ { key: &wrong_key, ..parts.public() }, c_t, &narg));
    rejected(
        "the honest C_P against a key with a wrong C_P (prover)",
        prove::<B>(pk, &PublicJ { key: &wrong_key, ..parts.public() }, &witness, pre(fresh().precommitment)).map(|_| ()),
    );
    // Another program's C_P (its own n_P and encoding).
    let other_record = program_record_with(other, other_config, &KeygenOptions { mode: Some(ProgramMode::Committed), n_max: None }).unwrap();
    let (other_key, _, other_cp) = program_key_committed::<B>(&other_record, &providers(), &env).unwrap();
    assert_ne!(other_key.program_commitment, parts.key.program_commitment);
    let swapped = ProgramKey { program_commitment: other_key.program_commitment.clone(), n_p: other_key.n_p, ..parts.key.clone() };
    let swapped_public = PublicJ { key: &swapped, ..parts.public() };
    rejected("another program's C_P in the verifier's key", verify_unadmitted::<B>(vk, &swapped_public, c_t, &narg));
    if other_key.n_p == parts.key.n_p {
        // Same slot shape: a prover with that key and C_P but this program's Prog and table.
        match prove::<B>(pk, &swapped_public, &witness, pre(other_cp.precommitment)) {
            Ok(bad) => rejected("a proof made against another program's C_P", verify_unadmitted::<B>(vk, &swapped_public, c_t, &bad)),
            Err(e) => eprintln!("  refused at the prover: another program's C_P: {e:?}"),
        }
    }
    // The prover's table is not the committed one: a zero row above J_G + R_pool gets an imm bit.
    let mut rows = parts.table.rows().to_vec();
    let z = rows.len() - 1;
    assert_eq!(rows[z], Default::default(), "the last row is a zero row");
    rows[z].imm = 1 << 7;
    let other_table = TableJ::from_rows(parts.table.w_f, rows, parts.table.j_g, parts.table.r_pool);
    let bad_witness = crate::jolt_mode::types::WitnessJ { table: &other_table, ..parts.witness() };
    match prove::<B>(pk, &parts.public(), &bad_witness, pre(fresh().precommitment)) {
        Ok(bad) => rejected("a prover table that is not the committed one (an unfetched row)", verify_unadmitted::<B>(vk, &parts.public(), c_t, &bad)),
        Err(e) => panic!("the prover should produce a proof the verifier rejects, not refuse: {e:?}"),
    }
    let _ = std::fs::remove_dir_all(&dir);
}

fn fibonacci_committed<B: Pcs>() {
    let Some((elf, config, fixture)) = example("fibonacci") else { return };
    let (other, other_config, _) = long_program(20_000);
    committed_end_to_end::<B>("fibonacci", &elf, config, &fixture, &other, other_config);
}

fn long_program_committed<B: Pcs>() {
    let (elf, config, fixture) = long_program(20_000);
    let (other, other_config, _) = long_program(20_001);
    committed_end_to_end::<B>("a program above full mode's rows (w_f = 16)", &elf, config, &fixture, &other, other_config);
}

/// A program full mode refuses with Π7 (w_f > 15), from `J4B2_PI7_GUEST` (a guest directory with `program.elf` and
/// `program.json`) and `J4B2_PI7_FIXTURE` (its fixture directory; default the guest directory): e.g. the J4h corpus's
/// `jolt-examples/merkle-tree` (I1-18's r2 table). `None` (the test skips) without the variable.
fn pi7_example() -> Option<(String, Vec<u8>, MemConfig, Fixture)> {
    let Ok(guest) = std::env::var("J4B2_PI7_GUEST") else {
        eprintln!("J4B2_PI7_GUEST unset: skipping the Π7 example");
        return None;
    };
    let guest = std::path::PathBuf::from(guest);
    let fixture = std::env::var("J4B2_PI7_FIXTURE").map(std::path::PathBuf::from).unwrap_or_else(|_| guest.clone());
    let elf = std::fs::read(guest.join("program.elf")).unwrap();
    let json = std::fs::read(guest.join("program.json")).unwrap();
    let image = crate::jolt_eei::image::Image::parse(&elf).unwrap();
    let config = MemConfig::from_program_json(&json, image.program_size()).unwrap();
    Some((guest.display().to_string(), elf, config, Fixture::read(&fixture).unwrap()))
}

/// A corpus program full mode refuses (Π7, w_f > 15) proves and verifies in committed mode, with the program slot's
/// invalid witnesses.
fn pi7_example_committed<B: Pcs>() {
    let Some((name, elf, config, fixture)) = pi7_example() else { return };
    let full = program_record_with(&elf, config, &KeygenOptions { mode: Some(ProgramMode::Full), n_max: None }).unwrap();
    let refusal = program_key(&full, &providers()).err().expect("full mode refuses it");
    assert_eq!(refusal.row, "Π7", "{name}: {refusal}");
    let (other, other_config, _) = long_program(20_000);
    committed_end_to_end::<B>(&name, &elf, config, &fixture, &other, other_config);
}

#[cfg(feature = "pcs-akita")]
#[test]
fn i1_02_pi7_example_committed_under_akita() {
    pi7_example_committed::<crate::pcs::Akita>();
}

#[cfg(all(any(feature = "pcs-whir", feature = "pcs-flock"), not(feature = "default-pcs-akita")))]
#[test]
fn i1_02_pi7_example_committed_under_the_default_backend() {
    pi7_example_committed::<crate::pcs::DefaultPcs>();
}

#[cfg(feature = "pcs-akita")]
#[test]
fn i1_02_keygen_matches_the_oracle_under_akita() {
    keygen_matches_the_oracle::<crate::pcs::Akita>();
}

#[cfg(feature = "pcs-akita")]
#[test]
fn i1_02_keygen_at_the_large_shape_under_akita() {
    keygen_at_the_large_shape::<crate::pcs::Akita>();
}

#[cfg(all(any(feature = "pcs-whir", feature = "pcs-flock"), not(feature = "default-pcs-akita")))]
#[test]
fn i1_02_keygen_at_the_large_shape_under_the_default_backend() {
    keygen_at_the_large_shape::<crate::pcs::DefaultPcs>();
}

#[cfg(feature = "pcs-akita")]
#[test]
fn i1_02_fibonacci_committed_under_akita() {
    fibonacci_committed::<crate::pcs::Akita>();
}

#[cfg(feature = "pcs-akita")]
#[test]
fn i1_02_long_program_committed_under_akita() {
    long_program_committed::<crate::pcs::Akita>();
}

#[cfg(all(any(feature = "pcs-whir", feature = "pcs-flock"), not(feature = "default-pcs-akita")))]
#[test]
fn i1_02_keygen_matches_the_oracle_under_the_default_backend() {
    keygen_matches_the_oracle::<crate::pcs::DefaultPcs>();
}

#[cfg(all(any(feature = "pcs-whir", feature = "pcs-flock"), not(feature = "default-pcs-akita")))]
#[test]
fn i1_02_fibonacci_committed_under_the_default_backend() {
    fibonacci_committed::<crate::pcs::DefaultPcs>();
}

/// Committed-program mode under the opt-in per-role WHIR set, selected explicitly (C_P committed at rate 1/16), on the
/// in-tree program above full mode's rows: no external guest needed.
#[cfg(feature = "pcs-whir")]
#[test]
fn i1_02_long_program_committed_under_whir_per_role() {
    long_program_committed::<crate::pcs::hash::PerRoleHash>();
}

/// A real kind-1 statement with all three slots under the opt-in per-role WHIR set, selected explicitly: the in-tree
/// program above full mode's rows, in committed-program mode, with trusted advice ([P, T, G]). The statement's PCS
/// identity binds protocol_R and the layout's rows at their rates, the precommitments' headers name rate 1/16, the
/// proof verifies, and its statement digest and NARG string are pinned.
#[cfg(feature = "pcs-whir")]
#[test]
fn i1_02_per_role_mixed_statement_known_answer() {
    use crate::pcs::hash::{whir::protocol_r, PerRoleHash as B};
    use crate::pcs::PcsKey;
    use sha2::Digest;
    let hex = |b: &[u8]| b.iter().map(|x| format!("{x:02x}")).collect::<String>();
    let (elf, config, mut fixture) = long_program_with(20_000, 64);
    fixture.trusted_advice = b"per-role known answer: trusted advice".to_vec();
    let dir = scratch::<B>("mixed-kat");
    std::fs::create_dir_all(&dir).unwrap();
    let env = KeyEnv { scratch: &dir };
    let (mut parts, _, cp) = parts_from_elf_committed::<B>(&elf, config, &fixture, &providers(), &env).unwrap();
    let (c_t, encoding, carriers) = commit_trusted::<B>(&config, &fixture.trusted_advice, &env);
    add_trusted_advice::<B>(&mut parts, &fixture.trusted_advice, &encoding, carriers);
    let ids: Vec<_> = parts.slots.pcs.slots().iter().map(|s| s.id).collect();
    assert_eq!(ids, [PROGRAM, TRUSTED, TRACE], "[P, T, G]");
    assert_eq!((cp.encoding[0], cp.encoding[1], cp.encoding[3]), (0x58, 3, 4), "C_P's header: the program at rate 1/16");
    assert_eq!((encoding[0], encoding[1], encoding[3]), (0x58, 2, 4), "C_T's header: trusted advice at rate 1/16");
    let (pk, vk) = keys::<B>(&parts.slots.pcs, &env);
    assert_eq!(vk.identity().protocol, protocol_r(), "the statement's PCS identity binds protocol_R");
    let public = parts.public();
    let narg = prove::<B>(&pk, &public, &parts.witness(), vec![cp.precommitment, c_t]).unwrap();
    verify_unadmitted::<B>(&vk, &public, Some(&encoding), &narg).expect("the mixed proof verifies");
    let digest = crate::jolt_mode::e2e::instance(&vk, &public).unwrap();
    let got = [hex(&digest), hex(&sha2::Sha256::digest(&narg)), narg.len().to_string()];
    let _ = std::fs::remove_dir_all(&dir);
    assert_eq!(got, PER_ROLE_MIXED_KAT, "the per-role [P, T, G] statement digest, NARG SHA-256 and length");
}

/// [`i1_02_per_role_mixed_statement_known_answer`]'s statement digest, NARG SHA-256 and NARG length.
#[cfg(feature = "pcs-whir")]
const PER_ROLE_MIXED_KAT: [&str; 3] = [
    "b2fd7e3e0854273872d221bd6c3fd4bb6a28eed195d2e709533ba9ee1b5dab13",
    "26aec5da7775b859d08e3e240c7549834a2c803d3d99c52a5aa280d5dd812dd5",
    "423226",
];

#[cfg(all(any(feature = "pcs-whir", feature = "pcs-flock"), not(feature = "default-pcs-akita")))]
#[test]
fn i1_02_long_program_committed_under_the_default_backend() {
    long_program_committed::<crate::pcs::DefaultPcs>();
}
