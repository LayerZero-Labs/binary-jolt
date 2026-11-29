//! The end-to-end M-extension proof (feature `pcs-akita`) at n = 17, the smallest admitted size, of an RV64IM
//! program (about a fifth of the cycles are M instructions, so ℓ = n − 2 and N = 2^(n+2): the
//! carrier count crosses, M12): the honest proof verifies with exact EOF, every binding requirement (F1/P3, R1–R5) rejects its tampering,
//! and a v_G that the frontend accepts but the committed P does not satisfy is rejected by the
//! opening. Set BINARY_SOURCE_CATALOG_CACHE to the `wide-c-v1` catalog directory (otherwise the
//! row is planned).
use binary_jolt::circuit::Circuit;
use binary_jolt::frontend::{Public, Witness};
use binary_jolt::mosaic::GClaim;
use binary_jolt::pcs::{self, ProverKey, VerifierKey, PINS};
use binary_jolt::protocol::{zero, K};
use binary_jolt::rom::Rom;
use binary_jolt::testkit::{self, Fixture};
use binary_jolt::{eq, exec, twist};
use std::path::PathBuf;
use std::sync::OnceLock;

const N: usize = 17;

struct Context {
    prover: ProverKey,
    verifier: VerifierKey,
    fixture: Fixture,
    public_memory: Vec<(u64, u64)>,
    narg: Vec<u8>,
    commitment_len: usize,
    frontend_len: usize,
}

fn scratch(name: &str) -> PathBuf {
    std::env::temp_dir().join(format!("binary-jolt-e2e-binding-{}-{name}", std::process::id()))
}

fn public<'a>(f: &'a Fixture, pm: &'a [(u64, u64)]) -> Public<'a> {
    f.public(pm)
}

fn owned(f: &Fixture, words: Vec<u128>, private: [u64; 16]) -> pcs::OwnedWitness {
    pcs::OwnedWitness { planes: f.planes.clone(), trace: f.columns.clone(), mplanes: f.mplanes.clone(), tau: f.mt.tau.clone(), words, private }
}

fn log(f: &Fixture) -> usize {
    pcs::log_carriers(f.n, f.l).unwrap()
}

fn prove(key: &ProverKey, f: &Fixture, pm: &[(u64, u64)]) -> (Vec<u8>, pcs::Sizes) {
    let private = [0u64; 16];
    let words = f.pack(&private);
    let witness = owned(f, words, private);
    let (narg, sizes, _) = pcs::prove(key, &public(f, pm), witness).expect("honest proof");
    (narg, sizes)
}

fn context() -> &'static Context {
    static CONTEXT: OnceLock<Context> = OnceLock::new();
    CONTEXT.get_or_init(|| {
        let fixture = testkit::fixture_m(N, 0xE2E);
        assert_eq!(log(&fixture), N + 2, "l = {}: the M-heavy fixture crosses", fixture.l);
        let prover = ProverKey::new(log(&fixture), &scratch("prover")).expect("prover key");
        let verifier = VerifierKey::new(log(&fixture), &scratch("verifier")).expect("verifier key");
        let public_memory = twist::ram::public_memory(&exec::Init::eei(&[0; 128], &[0; 128], &[]).unwrap());
        let (narg, sizes) = prove(&prover, &fixture, &public_memory);
        Context { prover, verifier, fixture, public_memory, narg, commitment_len: sizes.commitment, frontend_len: sizes.frontend }
    })
}

/// Both prover modes make the honest proof byte for byte, twice each in one process: the
/// single-proof key releases Akita's setup caches after each commit and derives them again
/// during Mosaic; the repeated key (the context's) keeps them.
#[test]
fn single_proof_and_repeated_modes_make_the_same_proof() {
    let c = context();
    assert_eq!(c.prover.mode(), pcs::ProverMode::Repeated);
    let single = ProverKey::new(log(&c.fixture), &scratch("prover-single")).unwrap().with_mode(pcs::ProverMode::SingleProof);
    for _ in 0..2 {
        assert_eq!(prove(&single, &c.fixture, &c.public_memory).0, c.narg);
        assert_eq!(prove(&c.prover, &c.fixture, &c.public_memory).0, c.narg);
    }
}

/// Verifies, printing the rejection reason (shown with --nocapture).
fn accepts(key: &VerifierKey, public: &Public, narg: &[u8]) -> bool {
    match pcs::verify(key, public, narg) {
        Ok(_) => true,
        Err(e) => {
            eprintln!("rejected: {e}");
            false
        }
    }
}

#[test]
fn honest_proof_verifies_with_exact_eof() {
    let c = context();
    let p = public(&c.fixture, &c.public_memory);
    let (claim, _) = pcs::verify(&c.verifier, &p, &c.narg).expect("honest proof verifies");
    // the M extension: the opened claim is Mosaic's bit claim on G (n_G = n + 9 coordinates: the crossing).
    assert_eq!(claim.r_g.len(), N + 9);
    // R1: exact EOF, no trailing or missing byte.
    let mut longer = c.narg.clone();
    longer.push(0);
    assert!(!accepts(&c.verifier, &p, &longer));
    assert!(!accepts(&c.verifier, &p, &c.narg[..c.narg.len() - 1]));
    // A flipped byte in the opening part is rejected.
    let mut bad = c.narg.clone();
    let last = bad.len() - 40;
    bad[last] ^= 1;
    assert!(!accepts(&c.verifier, &p, &bad));
}

#[test]
fn every_statement_field_is_bound() {
    let c = context();
    let f = &c.fixture;
    let p = public(f, &c.public_memory);
    // Item 5: public output.
    assert!(!accepts(&c.verifier, &Public { public_output: p.public_output ^ 1, ..p }, &c.narg));
    // Item 3: a code-image word no cycle executes.
    let mut image = f.rom.words().to_vec();
    *image.last_mut().unwrap() = 0x0000_0013;
    let rom = Rom::rv64imc(&image).unwrap();
    assert!(!accepts(&c.verifier, &Public { rom: &rom, ..p }, &c.narg));
    // Item 4: a public memory word, and the public input window.
    let extra = vec![(1u64 << 19, 9u64)];
    assert!(!accepts(&c.verifier, &Public { public_memory: &extra, ..p }, &c.narg));
    let mut input = [0u8; 128];
    input[8] = 1;
    let pm = twist::ram::public_memory(&exec::Init::eei(&input, &[0; 128], &[]).unwrap());
    assert!(!accepts(&c.verifier, &Public { public_memory: &pm, ..p }, &c.narg));
    // Item 2: the circuit manifest digest (same circuit, other identity).
    let mut renamed = Circuit::ram20();
    renamed.manifest_digest[5] ^= 1;
    assert!(!accepts(&c.verifier, &Public { circuit: &renamed, ..p }, &c.narg));
    // Item 2: the M circuit digest, which binds the op set (same circuit, other identity), and an M
    // circuit of another op set (refused before the transcript).
    let ops = f.rom.m_ops();
    let mut mrenamed = Circuit::m_table_for(N, ops);
    mrenamed.manifest_digest[7] ^= 1;
    assert!(!accepts(&c.verifier, &Public { mcircuit: &mrenamed, ..p }, &c.narg));
    let other_ops = Circuit::m_table_for(N, ops ^ 1);
    assert!(!accepts(&c.verifier, &Public { mcircuit: &other_ops, ..p }, &c.narg));
    // Item 2: the A mode byte (rv64imac.md C8, C9). The proof is made under A mode 0; the image's A mode 1
    // table is admitted and is rejected for it: through the parameter set alone when the image has no
    // A parcel (the two tables are then equal), through Shout's table too otherwise.
    let a1 = Rom::rv64imac(f.rom.words()).unwrap();
    assert_eq!(a1.admit(), Ok(()));
    assert_eq!(a1.rows() == f.rom.rows(), f.rom.a_parcels() == 0);
    assert!(!accepts(&c.verifier, &Public { rom: &a1, ..p }, &c.narg));
}

#[test]
fn parameter_set_names_the_pcs_protocol_geometry_and_setup() {
    let c = context();
    let p = public(&c.fixture, &c.public_memory);
    for i in 0..3 {
        let mut key = VerifierKey::new(log(&c.fixture), &scratch(&format!("identity-{i}"))).unwrap();
        let id = &mut key.geometry.identity;
        [&mut id.protocol, &mut id.geometry, &mut id.setup][i][0] ^= 1;
        assert!(!accepts(&key, &p, &c.narg), "PCS identity component {i}");
    }
    assert_eq!(c.verifier.geometry.identity.setup, pcs::REGISTERED_SETUP_SEED_DIGEST);
    assert_eq!(c.verifier.geometry.identity, c.prover.geometry.identity);
}

#[test]
fn the_commitment_is_bound_and_canonical() {
    let c = context();
    let p = public(&c.fixture, &c.public_memory);
    // A byte of the length prefix, of the kind header (binary manifest) and of the rows.
    for pos in [0, 8 + 4, c.commitment_len / 2, c.commitment_len - 1] {
        let mut bad = c.narg.clone();
        bad[pos] ^= 0x10;
        assert!(!accepts(&c.verifier, &p, &bad), "commitment byte {pos}");
    }
    // Another prover's commitment of the same shape, spliced in.
    // (testkit seeds are odd-normalized: 0xE2E and 0xE2F are the same program.)
    let other = testkit::fixture_m(N, 0x5EED);
    assert_eq!(log(&other), log(&c.fixture));
    let (other_narg, sizes) = prove(&c.prover, &other, &c.public_memory);
    assert_eq!(sizes.commitment, c.commitment_len);
    let mut spliced = c.narg.clone();
    spliced[..c.commitment_len].copy_from_slice(&other_narg[..c.commitment_len]);
    assert_ne!(spliced, c.narg);
    assert!(!accepts(&c.verifier, &p, &spliced));
    // That proof verifies for its own statement.
    assert!(accepts(&c.verifier, &public(&other, &c.public_memory), &other_narg));
}

#[test]
fn a_setup_from_another_seed_is_rejected() {
    let c = context();
    let p = public(&c.fixture, &c.public_memory);
    let mut seed = pcs::REGISTERED_SEED;
    seed[31] = 1;
    let rogue = ProverKey::with_unregistered_seed(log(&c.fixture), &scratch("rogue"), seed).unwrap();
    // Same parameter-set identity (it names the registered seed), other public matrix.
    assert_eq!(rogue.geometry.identity, c.verifier.geometry.identity);
    let (narg, _) = prove(&rogue, &c.fixture, &c.public_memory);
    assert!(!accepts(&c.verifier, &p, &narg));
}

#[test]
fn only_the_admitted_geometry_and_pinned_rows_are_accepted() {
    let c = context();
    // R4: N without a certified row (below 2^18, above the last pinned row) has no key and no source.
    for log in [17, pcs::LOG_MAX + 1] {
        assert!(VerifierKey::new(log, &scratch("range")).is_err());
        assert!(pcs::source_descriptor(log).is_err());
    }
    // R4: an instance of another size or another l against this key.
    let f18 = Public { n: N + 1, ..public(&c.fixture, &c.public_memory) };
    assert!(!accepts(&c.verifier, &f18, &c.narg));
    let small_l = Public { l: 8, ..public(&c.fixture, &c.public_memory) };
    assert!(!accepts(&c.verifier, &small_l, &c.narg), "l = 8 names N = 2^18");
    let other_l = Public { l: c.fixture.l - 1, ..public(&c.fixture, &c.public_memory) };
    assert!(!accepts(&c.verifier, &other_l, &c.narg), "l is bound by the statement");
    // R5: the row and plan are the pinned ones, and no other pin admits them.
    let g = &c.verifier.geometry;
    let k = log(&c.fixture) - pcs::LOG_MIN;
    assert!(g.check_pin(&PINS[k]).is_ok());
    for (i, pin) in PINS.iter().enumerate() {
        if i != k {
            assert!(g.check_pin(pin).is_err());
        }
    }
    let mut row = PINS[k];
    row.row_digest[0] ^= 1;
    assert!(g.check_pin(&row).is_err());
    let mut plan = PINS[k];
    plan.grinding_plan_digest[0] ^= 1;
    assert!(g.check_pin(&plan).is_err());
}

/// G~(r) for the bits of `words` (bit j of word w at G index 128 w + j).
fn bit_claim_value(words: &[u128], r: &[K]) -> K {
    let (low, high) = (eq::eq_table(&r[..7]), eq::eq_table(&r[7..]));
    words.iter().zip(&high).fold(zero(), |acc, (&w, &e)| {
        acc + e * (0..128).filter(|&j| (w >> j) & 1 == 1).fold(zero(), |s, j| s + low[j])
    })
}

#[test]
fn a_wrong_v_g_is_rejected() {
    let c = context();
    let f = &c.fixture;
    let p = public(f, &c.public_memory);
    let (claim, _) = pcs::verify(&c.verifier, &p, &c.narg).unwrap();
    // v_G is the frontend's last message: any change to it is rejected.
    let end = c.commitment_len + c.frontend_len;
    for bit in [0, 77, 127] {
        let mut bad = c.narg.clone();
        bad[end - 16 + bit / 8] ^= 1 << (bit % 8);
        assert!(!accepts(&c.verifier, &p, &bad), "v_G bit {bit}");
    }

    // A frontend run on words that differ from the committed P in a bit no Mosaic claim reads
    // (the zero tail of G above 232 T + 1024): every frontend check passes and Mosaic ends in a
    // v_G that P does not satisfy. Opening that false claim fails at the prover; opening P's true
    // value at the same point instead is rejected by the verifier's opening, which takes v_G from
    // the frontend.
    let private = [0u64; 16];
    let words = f.pack(&private);
    let mut other = words.clone();
    *other.last_mut().unwrap() ^= 1;
    assert_eq!(bit_claim_value(&words, &claim.r_g), claim.v_g);
    let wit = Witness { stages: f.stages(&private), words: &other };
    let lie = pcs::prove_dishonest(&c.prover, &p, &wit, &words, GClaim::clone);
    assert!(lie.is_err(), "Akita's prover refuses a false claim");
    let mut opened = None;
    let (narg, _, _) = pcs::prove_dishonest(&c.prover, &p, &wit, &words, |g| {
        let truth = GClaim { r_g: g.r_g.clone(), v_g: bit_claim_value(&words, &g.r_g) };
        opened = Some((g.clone(), truth.clone()));
        truth
    })
    .expect("the opening of P's true value is produced");
    let (frontend_claim, truth) = opened.unwrap();
    assert_eq!(frontend_claim.r_g, truth.r_g);
    assert_ne!(frontend_claim.v_g, truth.v_g, "the tail bit is visible at r_G");
    assert_eq!(frontend_claim.v_g, bit_claim_value(&other, &frontend_claim.r_g));
    match pcs::verify(&c.verifier, &p, &narg) {
        Ok(_) => panic!("a false v_G was accepted"),
        Err(e) => {
            let e = e.to_string();
            eprintln!("rejected: {e}");
            assert!(!e.starts_with("frontend verify") && !e.starts_with("commitment"), "rejected by the opening, not earlier: {e}");
        }
    }
}

#[test]
fn an_rv64i_program_proves_without_an_m_block() {
    // ROM specialization: an image without M operations has no M table (ℓ = 0) and no M block.
    let f = testkit::fixture(N, 0xE2F);
    assert_eq!((f.l, log(&f)), (binary_jolt::mtable::NO_TABLE, N + 1));
    assert_eq!(f.layout().n_g, N + 8);
    let pm = twist::ram::public_memory(&exec::Init::eei(&[0; 128], &[0; 128], &[]).unwrap());
    let prover = ProverKey::new(N + 1, &scratch("rv64i-prover")).unwrap();
    let verifier = VerifierKey::new(N + 1, &scratch("rv64i-verifier")).unwrap();
    let (narg, _) = prove(&prover, &f, &pm);
    assert!(accepts(&verifier, &public(&f, &pm), &narg));
    // Wrong image: an M word appended after the EBREAK changes the program image digest and the op
    // set; the verifier of that image (its M circuit, ℓ = L_MIN) rejects the proof without M block.
    let mut image = f.words.clone();
    image.push(binary_jolt::rom::enc::mword(binary_jolt::rom::MOp::Mulhu, 1, 2, 3));
    let rom = Rom::rv64imc(&image).unwrap();
    assert!(!accepts(&verifier, &Public { rom: &rom, ..public(&f, &pm) }, &narg));
    let mc = Circuit::m_table_for(N, rom.m_ops());
    let mmap = binary_jolt::columns::ColumnMap::new(&mc);
    let with_m = Public { rom: &rom, mcircuit: &mc, mmap: &mmap, l: binary_jolt::mtable::L_MIN, ..public(&f, &pm) };
    assert!(!accepts(&verifier, &with_m, &narg));
}
