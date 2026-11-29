//! Register and RAM Twist (README 5.6, 5.7): honest round trips checked claim by claim against
//! dense oracles, adversarial witnesses and proofs, and (ignored) component benchmarks.
//!
//! The oracles never use the prover's sparse algorithm: Val is simulated from the definition
//! Val(k, t) = M0(k) + sum_{t' < t} [addr(t') = k] Inc(t') as a dense table (RAM: restricted to the
//! touched and initialized words, the only ones with nonzero Val), addresses come from the
//! committed bit columns of the witness, and every MLE is a dense fold.

use binary_jolt::circuit::Circuit;
use binary_jolt::columns::{roles, Component};
use binary_jolt::exec::{self, inputs::TraceInputs, Config, Cycle, Init, Trace, TraceColumns};
use binary_jolt::protocol::{jt, mle, one, zero, Claim, EqAddrClaim, Poly, Segment, TestRng, K};
use binary_jolt::rom::{enc::*, Rom};
use binary_jolt::testkit::random_program;
use binary_jolt::twist::{ram, register};
use binary_jolt::twist::TwistOutput;
use binary_jolt::witness::{self, Planes};
use rayon::prelude::*;
use std::alloc::{GlobalAlloc, Layout, System};
use std::collections::{BTreeMap, BTreeSet};
use std::sync::atomic::{AtomicUsize, Ordering};

// ---------------------------------------------------------------------------------------------
// Heap accounting for the benchmarks.
// ---------------------------------------------------------------------------------------------

struct Counting;
static CURRENT: AtomicUsize = AtomicUsize::new(0);
static PEAK: AtomicUsize = AtomicUsize::new(0);

unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let p = System.alloc(layout);
        if !p.is_null() {
            let now = CURRENT.fetch_add(layout.size(), Ordering::Relaxed) + layout.size();
            PEAK.fetch_max(now, Ordering::Relaxed);
        }
        p
    }
    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        System.dealloc(ptr, layout);
        CURRENT.fetch_sub(layout.size(), Ordering::Relaxed);
    }
    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        let p = System.realloc(ptr, layout, new_size);
        if !p.is_null() {
            if new_size >= layout.size() {
                let now = CURRENT.fetch_add(new_size - layout.size(), Ordering::Relaxed) + new_size - layout.size();
                PEAK.fetch_max(now, Ordering::Relaxed);
            } else {
                CURRENT.fetch_sub(layout.size() - new_size, Ordering::Relaxed);
            }
        }
        p
    }
}

#[global_allocator]
static ALLOC: Counting = Counting;

// ---------------------------------------------------------------------------------------------
// Fixtures
// ---------------------------------------------------------------------------------------------

struct Fix {
    n: usize,
    trace: Trace,
    circuit: Circuit,
    planes: Planes,
    init: Init,
}

impl Fix {
    fn t(&self) -> usize {
        1 << self.n
    }
    fn cycles(&self) -> &[Cycle] {
        &self.trace.cycles
    }
    fn bit(&self, z: usize, u: usize) -> bool {
        (self.planes.word(z, u >> 6) >> (u & 63)) & 1 == 1
    }
    /// A segment's value at cycle u, read from the witness bit columns.
    fn seg(&self, name: &str, u: usize) -> u64 {
        self.circuit.segments[name].iter().enumerate().fold(0, |a, (i, &z)| a | (self.bit(z, u) as u64) << i)
    }
    fn seg_words(&self, name: &str) -> Vec<u64> {
        (0..self.t()).map(|u| self.seg(name, u)).collect()
    }
}

/// Loads and stores over both input windows and two public words, before the random loop.
fn window_prologue() -> Vec<u32> {
    let ld = |rd, off, rs1| iword(0x03, 3, off, rd, rs1);
    vec![
        ld(7, 0, 10),                  // public input word 512
        ld(8, 128, 10),                // private word 528
        ld(9, 248, 10),                // private word 543
        rword(4, 0, false, 11, 7, 8),  // xor
        sword(3, 136, 10, 11),         // private word 529 <- write
        sword(3, 8, 10, 9),            // public input word 513 <- write
        ld(12, 136, 10),               // read back 529
        lui(13, 2),                    // 0x2000
        ld(14, 0, 13),                 // public word 1024
        sword(3, 16, 13, 14),          // word 1026 <- write
        sword(2, 4, 10, 12),           // SW into the high half of word 512
        iword(0x03, 2, 4, 15, 10),     // LW it back
    ]
}

/// An honest execution of 2^n cycles. `inputs`: random input windows and three public words;
/// `prologue`: also read and write them.
fn fixture(n: usize, seed: u64, inputs: bool, prologue: bool) -> Fix {
    let t = 1usize << n;
    let mut rng = TestRng(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1);
    let init = if inputs {
        let mut pub_in = [0u8; 128];
        let mut priv_in = [0u8; 128];
        for b in pub_in.iter_mut().chain(priv_in.iter_mut()) {
            *b = rng.next_u64() as u8;
        }
        let words = [(0x100u64, rng.next_u64() | 1), (0x2000, rng.next_u64() | 1), (0x7ff8, rng.next_u64() | 1)];
        Init::eei(&pub_in, &priv_in, &words).unwrap()
    } else {
        Init::eei(&[0; 128], &[0; 128], &[]).unwrap()
    };
    let mut words = if prologue { window_prologue() } else { Vec::new() };
    let target = t - t / 8 - 4 - words.len();
    words.extend(random_program(seed, target));
    let rom = Rom::rv64imc(&words).unwrap();
    let trace = exec::run_with(&rom, t, &init, Config::default()).expect("satisfiable");
    assert!(trace.cycles.last().unwrap().halt(), "fixture halts before T");
    let circuit = Circuit::ram20();
    let planes = witness::generate(&circuit, t, &TraceInputs::new(&circuit, &trace, &rom));
    Fix { n, trace, circuit, planes, init }
}

// ---------------------------------------------------------------------------------------------
// Dense oracles
// ---------------------------------------------------------------------------------------------

fn kbit(b: bool) -> K {
    K::from_raw(b as u128)
}

/// eq(r, x) from the definition, x an integer read low bit first.
fn eq_at(r: &[K], x: u64) -> K {
    r.iter().enumerate().fold(one(), |a, (i, &ri)| {
        let b = kbit((x >> i) & 1 == 1);
        a * (ri * b + (one() + ri) * (one() + b))
    })
}

/// sum_o eq(nu, o) bit_o(w).
fn fold(nu: &[K], w: u64) -> K {
    (0..64).filter(|o| (w >> o) & 1 == 1).fold(zero(), |a, o| a + eq_at(nu, o))
}

/// MLE of a per-cycle 64-bit word column at (word point ‖ cycle point): index o + 64 t.
fn word_claim(words: &[u64], point: &[K]) -> K {
    let table: Vec<K> = words.iter().flat_map(|&w| (0..64).map(move |o| kbit((w >> o) & 1 == 1))).collect();
    mle(&table, point)
}

/// MLE over cycles of prod_i eq(rho_i, a_i(u)), with a_i read from the committed bit columns.
fn eq_addr_oracle(f: &Fix, c: &EqAddrClaim) -> K {
    let table: Vec<K> = (0..f.t())
        .map(|u| c.bits.iter().zip(&c.rho).fold(one(), |a, (&z, &r)| a * (one() + r + kbit(f.bit(z, u)))))
        .collect();
    mle(&table, &c.point)
}

/// Val_nu(r_k, r_t) of a memory restricted to `series`: word k -> its value before each cycle.
fn val_oracle(series: &BTreeMap<u64, Vec<u64>>, nu: &[K], r_k: &[K], r_t: &[K]) -> K {
    series.iter().fold(zero(), |acc, (&k, s)| {
        let table: Vec<K> = s.iter().map(|&w| fold(nu, w)).collect();
        acc + eq_at(r_k, k) * mle(&table, r_t)
    })
}

/// Value of every word in `words` before each cycle, from M0 and the increments.
fn simulate(words: &BTreeSet<u64>, m0: &BTreeMap<u64, u64>, addr: &[u64], inc: &[u64]) -> BTreeMap<u64, Vec<u64>> {
    words
        .iter()
        .map(|&k| {
            let mut cur = m0.get(&k).copied().unwrap_or(0);
            let s = addr
                .iter()
                .zip(inc)
                .map(|(&a, &d)| {
                    let before = cur;
                    if a == k {
                        cur ^= d;
                    }
                    before
                })
                .collect();
            (k, s)
        })
        .collect()
}

fn random_point(rng: &mut TestRng, n: usize) -> Vec<K> {
    rng.ks(6 + n)
}

// ---------------------------------------------------------------------------------------------
// Register Twist helpers
// ---------------------------------------------------------------------------------------------

/// A register input list: (segment, value-point index, cycle-point index) per claim.
type Shape = &'static [(Segment, usize, usize)];

/// The base lists: Spartan's point with rv1/rv2/wv, the store point with rv2, and the operand
/// definition layer's third point with rv1/rv2.
const SHAPE3: Shape = &[
    (Segment::Rv1, 0, 0),
    (Segment::Rv2, 0, 0),
    (Segment::Wv, 0, 0),
    (Segment::Rv2, 1, 1),
    (Segment::Rv1, 2, 2),
    (Segment::Rv2, 2, 2),
];
/// The same three points in another caller order.
const SHAPE3_SHUFFLED: Shape = &[
    (Segment::Rv2, 2, 2),
    (Segment::Wv, 0, 0),
    (Segment::Rv1, 0, 0),
    (Segment::Rv2, 1, 1),
    (Segment::Rv1, 2, 2),
    (Segment::Rv2, 0, 0),
];
/// The list shape `frontend::register_inputs` passes: the third point's rv1 and rv2 claims share
/// the cycle point but not the word point (4 value points, 4 terms).
const SHAPE_FRONTEND: Shape = &[
    (Segment::Rv1, 0, 0),
    (Segment::Rv2, 0, 0),
    (Segment::Wv, 0, 0),
    (Segment::Rv2, 1, 1),
    (Segment::Rv1, 2, 2),
    (Segment::Rv2, 3, 2),
];
/// The binary-jolt list (README 5.6).
const SHAPE_BINARY_JOLT: Shape = &[(Segment::Rv1, 0, 0), (Segment::Rv2, 0, 0), (Segment::Wv, 0, 0), (Segment::Rv2, 1, 1)];
/// Two write points, a value point shared by two cycle points, a repeated claim.
const SHAPE_MIXED: Shape = &[
    (Segment::Wv, 1, 0),
    (Segment::Rv1, 0, 1),
    (Segment::Rv1, 0, 1),
    (Segment::Wv, 0, 2),
    (Segment::Rv2, 1, 1),
    (Segment::Rv1, 1, 0),
];
const SHAPE_READ_ONLY: Shape = &[(Segment::Rv2, 0, 0)];
const SHAPE_WRITE_ONLY: Shape = &[(Segment::Wv, 0, 0)];

/// Input claims of the given shape from the committed rv1/rv2/wv columns (or substitutes).
fn register_claims_shaped(f: &Fix, rng: &mut TestRng, shape: Shape, rv1: &[u64], rv2: &[u64], wv: &[u64]) -> Vec<Claim> {
    let count = |i: usize| shape.iter().map(|x| [x.1, x.2][i]).max().unwrap() + 1;
    let os: Vec<Vec<K>> = (0..count(0)).map(|_| rng.ks(6)).collect();
    let ts: Vec<Vec<K>> = (0..count(1)).map(|_| rng.ks(f.n)).collect();
    shape
        .iter()
        .map(|&(s, o, t)| {
            let point = [os[o].clone(), ts[t].clone()].concat();
            let words = match s {
                Segment::Rv1 => rv1,
                Segment::Rv2 => rv2,
                _ => wv,
            };
            Claim { poly: Poly::Virtual(s), value: word_claim(words, &point), point }
        })
        .collect()
}

fn register_claims(f: &Fix, rng: &mut TestRng, rv1: &[u64], rv2: &[u64], wv: &[u64]) -> Vec<Claim> {
    register_claims_shaped(f, rng, SHAPE3, rv1, rv2, wv)
}

fn honest_register_claims(f: &Fix, rng: &mut TestRng) -> Vec<Claim> {
    register_claims(f, rng, &f.seg_words(roles::RV1), &f.seg_words(roles::RV2), &f.seg_words(roles::WV))
}

/// Distinct items in order of first appearance.
fn distinct<T: PartialEq>(items: impl Iterator<Item = T>) -> Vec<T> {
    let mut out = Vec::new();
    for x in items {
        if !out.contains(&x) {
            out.push(x);
        }
    }
    out
}

/// (value points, write points) of an input list.
fn register_points(claims: &[Claim]) -> (Vec<&[K]>, Vec<&[K]>) {
    let values = distinct(claims.iter().map(|c| &c.point[..6]));
    let writes = distinct(claims.iter().filter(|c| c.poly == Poly::Virtual(Segment::Wv)).map(|c| &c.point[..6]));
    (values, writes)
}

fn prove_registers(f: &Fix, cycles: &[Cycle], claims: &[Claim]) -> (TwistOutput, Vec<u8>) {
    let mut p = jt::prover(b"twist-test");
    let out = register::prove(&mut p, &f.circuit, &TraceColumns::new(cycles), claims).unwrap();
    (out, p.narg().to_vec())
}

fn verify_registers(f: &Fix, claims: &[Claim], narg: &[u8]) -> Option<TwistOutput> {
    let mut v = jt::verifier(b"twist-test", narg);
    let out = register::verify(&mut v, &f.circuit, claims).ok()?;
    v.finish().ok()?;
    Some(out)
}

/// Every output claim of the register Twist against the dense oracle (true = all hold).
fn register_claims_hold(f: &Fix, claims: &[Claim], out: &TwistOutput, inc: &[u64]) -> bool {
    let mosaic_ok = out.mosaic.iter().all(|c| c.poly == Poly::Committed(Component::IncReg) && c.value == word_claim(inc, &c.point));
    let addr_ok = out.addr.iter().all(|c| c.value == eq_addr_oracle(f, c));
    // Val by the definition over all 64 cells (the RV64IMAC protocol).
    let wa = f.seg_words(roles::WA);
    let cells: BTreeSet<u64> = (0..register::CELLS as u64).collect();
    let m0: BTreeMap<u64, u64> = register::INIT.iter().map(|&(k, v)| (k as u64, v)).collect();
    let series = simulate(&cells, &m0, &wa, inc);
    let (values, _) = register_points(claims);
    let val_ok = out.val.len() == values.len()
        && values.iter().zip(&out.val).all(|(nu, &v)| v == val_oracle(&series, nu, &out.r_k, &out.r_t));
    mosaic_ok && addr_ok && val_ok
}

fn check_register_structure(f: &Fix, claims: &[Claim], out: &TwistOutput) {
    let seg = |name: &str| &f.circuit.segments[name];
    let (values, writes) = register_points(claims);
    assert_eq!((out.r_t.len(), out.r_k.len(), out.r_val.len()), (f.n, register::LOG_CELLS, f.n));
    // Mosaic: Inc_reg at (write point ‖ r_t) per write point, then (value point ‖ r') per value point.
    let pts: Vec<Vec<K>> = out.mosaic.iter().map(|c| c.point.clone()).collect();
    let mut want: Vec<Vec<K>> = writes.iter().map(|o| [o, &out.r_t[..]].concat()).collect();
    want.extend(values.iter().map(|o| [o, &out.r_val[..]].concat()));
    assert_eq!(pts, want);
    // Address claims: RA1, RA2, WA at r_t for the ports some claim reads, then WA at r'.
    let has = |s: Segment| claims.iter().any(|c| c.poly == Poly::Virtual(s));
    let shape: Vec<(&Vec<usize>, &Vec<K>)> = out.addr.iter().map(|c| (&c.bits, &c.point)).collect();
    let mut want = vec![];
    for (s, role) in [(Segment::Rv1, roles::RA1), (Segment::Rv2, roles::RA2), (Segment::Wv, roles::WA)] {
        if has(s) {
            want.push((seg(role), &out.r_t));
        }
    }
    want.push((seg(roles::WA), &out.r_val));
    assert_eq!(shape, want);
    assert!(out.addr.iter().all(|c| c.rho == out.r_k));
}

// ---------------------------------------------------------------------------------------------
// RAM Twist helpers
// ---------------------------------------------------------------------------------------------

/// Input claims [ramrv at the load point, ramrv at the store point].
fn ram_claims(f: &Fix, rng: &mut TestRng, ramrv: &[u64]) -> Vec<Claim> {
    let (p1, p2) = (random_point(rng, f.n), random_point(rng, f.n));
    let claim = |p: Vec<K>| Claim { poly: Poly::Virtual(Segment::RamRv), value: word_claim(ramrv, &p), point: p };
    vec![claim(p1), claim(p2)]
}

fn honest_ram_claims(f: &Fix, rng: &mut TestRng) -> Vec<Claim> {
    let ramrv: Vec<u64> = f.cycles().iter().map(|c| c.ramrv).collect();
    ram_claims(f, rng, &ramrv)
}

/// RAM proof with M0 = the fixture's public memory plus `private` (default: its private window).
fn prove_ram(f: &Fix, cycles: &[Cycle], private: Option<[u64; 16]>, claims: &[Claim]) -> (TwistOutput, Vec<u8>) {
    let mut p = jt::prover(b"twist-test");
    let private = private.unwrap_or_else(|| ram::private_window(&f.init));
    let out = ram::prove(&mut p, &f.circuit, &TraceColumns::new(cycles), &ram::public_memory(&f.init), &private, claims).unwrap();
    (out, p.narg().to_vec())
}

fn verify_ram(f: &Fix, public: &[(u64, u64)], claims: &[Claim], narg: &[u8]) -> Option<TwistOutput> {
    let mut v = jt::verifier(b"twist-test", narg);
    let out = ram::verify(&mut v, &f.circuit, public, claims).ok()?;
    v.finish().ok()?;
    Some(out)
}

/// Committed PI table p(b, w) = bit b of initial word 528 + w (index b + 64 w).
fn pi_table(init: &Init) -> Vec<K> {
    let m0: BTreeMap<u64, u64> = init.memory.iter().copied().collect();
    (0..1024).map(|i| kbit((m0.get(&(528 + (i >> 6))).copied().unwrap_or(0) >> (i & 63)) & 1 == 1)).collect()
}

/// Every output claim of the RAM Twist against the dense oracle: [PI, Inc, RA, Val] each true.
fn ram_claims_hold(f: &Fix, claims: &[Claim], out: &TwistOutput, inc: &[u64]) -> [bool; 4] {
    let (rho1_o, rho2_o) = (&claims[0].point[..6], &claims[1].point[..6]);
    let pi = pi_table(&f.init);
    let pi_ok = out.mosaic[..2].iter().all(|c| c.poly == Poly::Committed(Component::Pi) && c.value == mle(&pi, &c.point));
    let inc_ok = out.mosaic[2..].iter().all(|c| c.poly == Poly::Committed(Component::IncRam) && c.value == word_claim(inc, &c.point));
    let addr_ok = out.addr.iter().all(|c| c.value == eq_addr_oracle(f, c));
    let addr = f.seg_words(roles::RAMADDR);
    let m0: BTreeMap<u64, u64> = f.init.memory.iter().copied().collect();
    let words: BTreeSet<u64> = addr.iter().copied().chain(m0.keys().copied()).collect();
    let series = simulate(&words, &m0, &addr, inc);
    let val_ok = out.val[0] == val_oracle(&series, rho1_o, &out.r_k, &out.r_t)
        && out.val[1] == val_oracle(&series, rho2_o, &out.r_k, &out.r_t);
    [pi_ok, inc_ok, addr_ok, val_ok]
}

fn check_ram_structure(f: &Fix, claims: &[Claim], out: &TwistOutput) {
    let (rho1_o, rho2_o) = (&claims[0].point[..6], &claims[1].point[..6]);
    assert_eq!((out.r_t.len(), out.r_k.len(), out.r_val.len()), (f.n, 20, f.n));
    let pts: Vec<Vec<K>> = out.mosaic.iter().map(|c| c.point.clone()).collect();
    let w = &out.r_k[..4];
    assert_eq!(
        pts,
        vec![[rho1_o, w].concat(), [rho2_o, w].concat(), [rho1_o, &out.r_val].concat(), [rho2_o, &out.r_val].concat()]
    );
    let bits = &f.circuit.segments[roles::RAMADDR];
    assert_eq!(bits.len(), 20);
    assert!(out.addr.iter().all(|c| &c.bits == bits && c.rho == out.r_k));
    assert_eq!(out.addr.iter().map(|c| c.point.clone()).collect::<Vec<_>>(), vec![out.r_t.clone(), out.r_val.clone()]);
}

fn incs(cycles: &[Cycle]) -> (Vec<u64>, Vec<u64>) {
    (cycles.iter().map(|c| c.inc_reg).collect(), cycles.iter().map(|c| c.inc_ram).collect())
}

// ---------------------------------------------------------------------------------------------
// Honest round trips
// ---------------------------------------------------------------------------------------------

const CASES: [(usize, u64, bool, bool); 7] =
    [(8, 1, false, false), (8, 2, true, true), (8, 3, true, false), (10, 4, true, true), (10, 5, false, false), (12, 6, true, true), (12, 7, false, false)];

#[test]
fn layout_word_segments_are_bit_ordered() {
    // The Twist input claims are MLEs over (bit o, cycle): Spartan's block value at r_y,low is that
    // MLE only if each virtual word block lists its bits in order.
    let c = Circuit::ram20();
    for (seg, block) in [(roles::RV1, "virtual.rv1"), (roles::RV2, "virtual.rv2"), (roles::WV, "virtual.wv")] {
        let b = c.blocks.iter().find(|b| b.name == block).unwrap();
        let z = &c.segments[seg];
        assert_eq!(z.len(), 64);
        assert!(z.iter().enumerate().all(|(i, &zi)| zi == b.base + i), "{seg}");
    }
    assert_eq!(c.segments[roles::RAMADDR].len(), 20);
}

#[test]
fn register_twist_round_trips_against_dense_oracle() {
    for (n, seed, inputs, prologue) in CASES {
        let f = fixture(n, seed, inputs, prologue);
        // The committed columns agree with the executor.
        for (u, c) in f.cycles().iter().enumerate() {
            assert_eq!((f.seg(roles::RV1, u), f.seg(roles::WA, u)), (c.rv1, c.wa as u64));
        }
        let mut rng = TestRng(seed + 100);
        let words = [f.seg_words(roles::RV1), f.seg_words(roles::RV2), f.seg_words(roles::WV)];
        for (i, shape) in [SHAPE3, SHAPE3_SHUFFLED, SHAPE_FRONTEND, SHAPE_BINARY_JOLT, SHAPE_MIXED, SHAPE_READ_ONLY, SHAPE_WRITE_ONLY].into_iter().enumerate() {
            let claims = register_claims_shaped(&f, &mut rng, shape, &words[0], &words[1], &words[2]);
            let (out, narg) = prove_registers(&f, f.cycles(), &claims);
            let vout = verify_registers(&f, &claims, &narg).expect("honest register proof verifies");
            assert_eq!(out, vout);
            check_register_structure(&f, &claims, &out);
            assert!(register_claims_hold(&f, &claims, &out, &incs(f.cycles()).0), "n={n} seed={seed} shape {i}");
        }
    }
}

#[test]
fn ram_twist_round_trips_against_dense_oracle() {
    for (n, seed, inputs, prologue) in CASES {
        let f = fixture(n, seed, inputs, prologue);
        let mut rng = TestRng(seed + 200);
        let claims = honest_ram_claims(&f, &mut rng);
        let public = ram::public_memory(&f.init);
        let (out, narg) = prove_ram(&f, f.cycles(), None, &claims);
        let vout = verify_ram(&f, &public, &claims, &narg).expect("honest RAM proof verifies");
        assert_eq!(out, vout);
        check_ram_structure(&f, &claims, &out);
        assert_eq!(ram_claims_hold(&f, &claims, &out, &incs(f.cycles()).1), [true; 4], "n={n} seed={seed}");
        if prologue {
            // The prologue really reads initialized words of both windows.
            let read = |w: u64| f.cycles().iter().any(|c| c.memory_access() && c.ramaddr as u64 == w);
            assert!(read(512) && read(528) && read(543) && read(1024));
        }
    }
}

// ---------------------------------------------------------------------------------------------
// Adversarial cases
// ---------------------------------------------------------------------------------------------

#[test]
fn wrong_input_values_are_rejected() {
    let f = fixture(8, 11, true, true);
    let mut rng = TestRng(311);
    let claims = honest_register_claims(&f, &mut rng);
    let (_, narg) = prove_registers(&f, f.cycles(), &claims);
    assert!(verify_registers(&f, &claims, &narg).is_some());
    for which in 0..claims.len() {
        let mut bad = claims.clone();
        bad[which].value += one();
        assert!(verify_registers(&f, &bad, &narg).is_none(), "register claim {which}");
        let mut bad = claims.clone();
        bad[which].point[2] += one();
        assert!(verify_registers(&f, &bad, &narg).is_none(), "register claim {which} moved");
    }
    // The proof binds the caller's order (gamma_i batches claim i) and the whole list.
    for (a, b) in [(0, 2), (1, 3), (3, 5)] {
        let mut swapped = claims.clone();
        swapped.swap(a, b);
        assert!(verify_registers(&f, &swapped, &narg).is_none(), "swap {a} {b}");
    }
    assert!(verify_registers(&f, &claims[..5], &narg).is_none());
    assert!(verify_registers(&f, &[claims.clone(), vec![claims[1].clone()]].concat(), &narg).is_none());
    // Malformed lists fail closed.
    let mut other = claims.clone();
    other[4].poly = Poly::Virtual(Segment::Rx);
    assert!(verify_registers(&f, &other, &narg).is_none());
    let mut short = claims.clone();
    short[2].point.pop();
    assert!(verify_registers(&f, &short, &narg).is_none());
    assert!(verify_registers(&f, &[], &narg).is_none());
    let claims = honest_ram_claims(&f, &mut rng);
    let public = ram::public_memory(&f.init);
    let (_, narg) = prove_ram(&f, f.cycles(), None, &claims);
    assert!(verify_ram(&f, &public, &claims, &narg).is_some());
    for which in 0..2 {
        let mut bad = claims.clone();
        bad[which].value += K::from_raw(1 << 77);
        assert!(verify_ram(&f, &public, &bad, &narg).is_none(), "RAM claim {which}");
    }
    let mut swapped = claims.clone();
    swapped.swap(0, 1);
    assert!(verify_ram(&f, &public, &swapped, &narg).is_none(), "load and store points swapped");
    assert!(verify_ram(&f, &public, &claims[..1], &narg).is_none());
    // A different point with the old value also fails.
    let mut bad = claims.clone();
    bad[0].point[3] += one();
    assert!(verify_ram(&f, &public, &bad, &narg).is_none());
}

#[test]
fn tampered_proof_bytes_are_rejected() {
    let f = fixture(8, 12, true, true);
    let mut rng = TestRng(312);
    let claims = honest_register_claims(&f, &mut rng);
    let (_, narg) = prove_registers(&f, f.cycles(), &claims);
    for i in 0..narg.len() {
        let mut bad = narg.clone();
        bad[i] ^= 1 << (i % 8);
        assert!(verify_registers(&f, &claims, &bad).is_none(), "register proof byte {i} of {}", narg.len());
    }
    assert!(verify_registers(&f, &claims, &narg[..narg.len() - 1]).is_none());
    assert!(verify_registers(&f, &claims, &[narg.clone(), vec![0]].concat()).is_none());

    let claims = honest_ram_claims(&f, &mut rng);
    let public = ram::public_memory(&f.init);
    let (_, narg) = prove_ram(&f, f.cycles(), None, &claims);
    for i in 0..narg.len() {
        let mut bad = narg.clone();
        bad[i] ^= 1 << (i % 8);
        assert!(verify_ram(&f, &public, &claims, &bad).is_none(), "RAM proof byte {i} of {}", narg.len());
    }
    assert!(verify_ram(&f, &public, &claims, &narg[..narg.len() - 1]).is_none());
}

/// Caught: the verifier rejects, or it accepts and some output claim is false.
fn caught(accepted: Option<bool>) -> bool {
    accepted != Some(true)
}

#[test]
fn register_read_disagreeing_with_last_write_is_caught() {
    for (n, seed) in [(8, 21u64), (10, 22)] {
        let f = fixture(n, seed, false, false);
        let t = f.t();
        // A running cycle reading a data register that an earlier cycle wrote.
        let star = (t / 2..t)
            .find(|&u| {
                let c = &f.cycles()[u];
                c.active() && c.ra1 >= 7 && f.cycles()[..u].iter().any(|w| w.wa == c.ra1)
            })
            .expect("a read after a write");
        let mut rv1 = f.seg_words(roles::RV1);
        rv1[star] ^= 1 << 13;
        let mut rng = TestRng(seed);
        let claims = register_claims(&f, &mut rng, &rv1, &f.seg_words(roles::RV2), &f.seg_words(roles::WV));
        // The prover keeps the committed (consistent) increments.
        let (out, narg) = prove_registers(&f, f.cycles(), &claims);
        let verdict = verify_registers(&f, &claims, &narg).map(|_| register_claims_hold(&f, &claims, &out, &incs(f.cycles()).0));
        assert!(caught(verdict), "n={n}: forged rv1 at cycle {star} accepted with true claims");
        assert!(verdict.is_none(), "honest-algorithm prover on a forged read fails the first round");

        // A prover that makes Val agree with the forged reads by shifting the last increment to
        // that register: reads and writes of it change from there on, and the Inc claims it hands
        // to Mosaic are false.
        let reg = f.cycles()[star].ra1;
        let last = (0..star).rev().find(|&u| f.cycles()[u].wa == reg).unwrap();
        let mut forged = f.cycles().to_vec();
        forged[last].inc_reg ^= 1 << 13;
        let (mut rv1, mut rv2, mut wv) = (f.seg_words(roles::RV1), f.seg_words(roles::RV2), f.seg_words(roles::WV));
        for u in last + 1..t {
            let c = &forged[u];
            if c.ra1 == reg {
                rv1[u] ^= 1 << 13;
            }
            if c.ra2 == reg {
                rv2[u] ^= 1 << 13;
            }
            if c.wa == reg {
                wv[u] ^= 1 << 13;
            }
        }
        wv[last] ^= 1 << 13;
        let claims = register_claims(&f, &mut rng, &rv1, &rv2, &wv);
        let (out, narg) = prove_registers(&f, &forged, &claims);
        let accepted = verify_registers(&f, &claims, &narg);
        assert!(accepted.is_some(), "the forged-increment proof is internally consistent");
        // Its Inc_reg claims describe the forged increments, not the committed ones.
        assert!(!register_claims_hold(&f, &claims, &out, &incs(f.cycles()).0));
        assert!(out.mosaic.iter().any(|c| c.value != word_claim(&incs(f.cycles()).0, &c.point)));
    }
}

#[test]
fn stale_ram_read_is_caught() {
    for (n, seed) in [(8, 31u64), (10, 32)] {
        let f = fixture(n, seed, true, true);
        let cyc = f.cycles();
        // A nonzero store at s and the next access to the same word at r > s.
        let (s, r) = (0..f.t())
            .filter(|&s| cyc[s].inc_ram != 0)
            .find_map(|s| {
                let a = cyc[s].ramaddr;
                (s + 1..f.t()).find(|&r| cyc[r].ramaddr == a).filter(|&r| cyc[r].memory_access()).map(|r| (s, r))
            })
            .expect("a store followed by a read");
        assert_eq!(cyc[r].ramrv, cyc[s].ramrv ^ cyc[s].inc_ram);
        let public = ram::public_memory(&f.init);
        let (_, inc_ram) = incs(cyc);

        // (a) The read at r returns the value from before the store; Inc stays committed.
        let mut ramrv: Vec<u64> = cyc.iter().map(|c| c.ramrv).collect();
        ramrv[r] = cyc[s].ramrv;
        let mut rng = TestRng(seed);
        let claims = ram_claims(&f, &mut rng, &ramrv);
        let (out, narg) = prove_ram(&f, cyc, None, &claims);
        let verdict = verify_ram(&f, &public, &claims, &narg).map(|_| ram_claims_hold(&f, &claims, &out, &inc_ram) == [true; 4]);
        assert!(caught(verdict) && verdict.is_none(), "n={n}: stale read at {r} not rejected");

        // (b) A prover whose memory drops the store, so every later read of the word is stale and
        // consistent with its Val: the proof verifies, but its Inc_ram claims are false.
        let mut forged = cyc.to_vec();
        forged[s].inc_ram = 0;
        let mut mem: BTreeMap<u64, u64> = f.init.memory.iter().copied().collect();
        let stale: Vec<u64> = forged
            .iter()
            .map(|c| {
                let w = mem.entry(c.ramaddr as u64).or_insert(0);
                let before = *w;
                *w ^= c.inc_ram;
                before
            })
            .collect();
        assert_eq!(stale[r], cyc[s].ramrv);
        let claims = ram_claims(&f, &mut rng, &stale);
        let (out, narg) = prove_ram(&f, &forged, None, &claims);
        assert!(verify_ram(&f, &public, &claims, &narg).is_some());
        let holds = ram_claims_hold(&f, &claims, &out, &inc_ram);
        assert!(!holds[1], "n={n}: Inc_ram claims must expose the dropped store");
        assert!(holds[0] && holds[2], "PI and address claims stay true");
    }
}

#[test]
fn wrong_private_input_is_caught_by_the_pi_claim() {
    // Inputs present, never read: the prover's private window can differ from the committed PI
    // without touching any read, so only the PI Mosaic claim can expose it.
    let f = fixture(8, 41, true, false);
    let mut rng = TestRng(41);
    let claims = honest_ram_claims(&f, &mut rng);
    let public = ram::public_memory(&f.init);
    let mut private = ram::private_window(&f.init);
    private[2] ^= 0x8000_0000_0000_0001; // word 530
    let (out, narg) = prove_ram(&f, f.cycles(), Some(private), &claims);
    assert!(verify_ram(&f, &public, &claims, &narg).is_some(), "Twist alone cannot see the private window");
    // [PI, Inc, RA, Val]: the Mosaic PI claims are false, the Inc and address claims true (the
    // prover's Val, an intermediate value, follows its own window and differs from the oracle's).
    let holds = ram_claims_hold(&f, &claims, &out, &incs(f.cycles()).1);
    assert_eq!(holds, [false, true, true, false]);
    let pi = pi_table(&f.init);
    assert!(out.mosaic[..2].iter().all(|c| c.value != mle(&pi, &c.point)));

    // Replacing a PI value inside an honest proof is rejected outright.
    let (honest, narg) = prove_ram(&f, f.cycles(), None, &claims);
    assert!(honest.mosaic[0].value != zero() && honest.mosaic[1].value != zero());
    let v = |j: usize| K::from_raw(u128::from_le_bytes(narg[j..j + 16].try_into().unwrap()));
    let i = (0..narg.len() - 32)
        .find(|&i| v(i) == honest.mosaic[0].value && v(i + 16) == honest.mosaic[1].value)
        .expect("the PI pair in the proof");
    let mut bad = narg.clone();
    bad[i + 3] ^= 0x10;
    assert!(verify_ram(&f, &public, &claims, &bad).is_none());
}

#[test]
fn ram_verifier_binds_the_public_memory() {
    let f = fixture(8, 51, true, true);
    let mut rng = TestRng(51);
    let claims = honest_ram_claims(&f, &mut rng);
    let public = ram::public_memory(&f.init);
    let (_, narg) = prove_ram(&f, f.cycles(), None, &claims);
    assert!(verify_ram(&f, &public, &claims, &narg).is_some());
    let mut bad = public.clone();
    bad[0].1 ^= 4;
    assert!(verify_ram(&f, &bad, &claims, &narg).is_none(), "changed public word");
    let mut bad = public.clone();
    bad.push((530, 1));
    bad.sort_unstable();
    assert!(verify_ram(&f, &bad, &claims, &narg).is_none(), "public list inside the private window");
    let mut bad = public.clone();
    bad.push(bad[0]);
    assert!(verify_ram(&f, &bad, &claims, &narg).is_none(), "non-ascending public list");
}

// ---------------------------------------------------------------------------------------------
// Benchmarks: cargo test --release --test twist -- --ignored --nocapture bench_twist
// ---------------------------------------------------------------------------------------------

/// sum_t eq(r_t, t) fold_nu(w_t), parallel (honest claim values for the benchmark).
fn fast_word_claim(words: &[u64], point: &[K]) -> K {
    let (nu, r) = point.split_at(6);
    let eq_nu: Vec<K> = (0..64).map(|o| eq_at(nu, o)).collect();
    let eq_t = binary_jolt::eq::eq_table_par(r);
    words
        .par_iter()
        .zip(eq_t.par_iter())
        .map(|(&w, &e)| e * (0..64).filter(|o| (w >> o) & 1 == 1).fold(zero(), |a, o| a + eq_nu[o]))
        .reduce(zero, |a, b| a + b)
}

#[test]
#[ignore]
fn bench_twist_components() {
    let ns: Vec<usize> = std::env::var("TWIST_BENCH_N")
        .unwrap_or_else(|_| "20,22".into())
        .split(',')
        .map(|s| s.trim().parse().unwrap())
        .collect();
    let circuit = Circuit::ram20();
    for n in ns {
        let t = 1usize << n;
        let init = Init::eei(&[0; 128], &[0; 128], &[]).unwrap();
        let rom = Rom::rv64imc(&random_program(n as u64, t - t / 8 - 4)).unwrap();
        let trace = exec::run_with(&rom, t, &init, Config::default()).unwrap();
        let cyc = &trace.cycles;
        let columns = TraceColumns::new(cyc);
        let mem = cyc.iter().filter(|c| c.memory_access()).count();
        let mut rng = TestRng(n as u64);
        let words = |f: fn(&Cycle) -> u64| cyc.iter().map(f).collect::<Vec<u64>>();
        let (p1, p2, p3) = (rng.ks(6 + n), rng.ks(6 + n), rng.ks(6 + n));
        let p3b = [rng.ks(6), p3[6..].to_vec()].concat();
        let claim = |s, w: &[u64], p: &Vec<K>| Claim { poly: Poly::Virtual(s), point: p.clone(), value: fast_word_claim(w, p) };
        let (rv1, rv2, wv) = (words(|c| c.rv1), words(|c| c.rv2), words(|c| c.wv));
        // the base protocol: Spartan's point (rv1, rv2, wv), the store point (rv2), the operand layer's point
        // (rv1, rv2); and the binary-jolt list for comparison.
        let three = vec![
            claim(Segment::Rv1, &rv1, &p1),
            claim(Segment::Rv2, &rv2, &p1),
            claim(Segment::Wv, &wv, &p1),
            claim(Segment::Rv2, &rv2, &p2),
            claim(Segment::Rv1, &rv1, &p3),
            claim(Segment::Rv2, &rv2, &p3),
        ];
        let mut frontend = three.clone();
        frontend[5] = claim(Segment::Rv2, &rv2, &p3b);
        let lists = [("3-point", three.clone()), ("3-point-frontend", frontend), ("base-2-point", three[..4].to_vec())];
        let ramrv = words(|c| c.ramrv);
        let ramc = vec![claim(Segment::RamRv, &ramrv, &p1), claim(Segment::RamRv, &ramrv, &p2)];
        let (public, private) = (ram::public_memory(&init), ram::private_window(&init));
        for rep in 0..2 {
          for (label, reg) in &lists {
            let base = CURRENT.load(Ordering::Relaxed);
            PEAK.store(base, Ordering::Relaxed);
            let t0 = std::time::Instant::now();
            let mut p = jt::prover(b"bench");
            let out = register::prove(&mut p, &circuit, &columns, reg).unwrap();
            let prove = t0.elapsed().as_secs_f64();
            let peak = PEAK.load(Ordering::Relaxed) - base;
            let narg = p.narg().to_vec();
            let t1 = std::time::Instant::now();
            let mut v = jt::verifier(b"bench", &narg);
            let vout = register::verify(&mut v, &circuit, reg).unwrap();
            v.finish().unwrap();
            let verify = t1.elapsed().as_secs_f64();
            assert_eq!(out, vout);
            println!(
                "bench register-twist {label} n={n} rep={rep} prove={prove:.3}s peak_heap={:.1}MiB verify={:.2}ms proof={}B",
                peak as f64 / (1 << 20) as f64,
                verify * 1e3,
                narg.len()
            );
          }

            let base = CURRENT.load(Ordering::Relaxed);
            PEAK.store(base, Ordering::Relaxed);
            let t0 = std::time::Instant::now();
            let mut p = jt::prover(b"bench");
            let out = ram::prove(&mut p, &circuit, &columns, &public, &private, &ramc).unwrap();
            let prove = t0.elapsed().as_secs_f64();
            let peak = PEAK.load(Ordering::Relaxed) - base;
            let narg = p.narg().to_vec();
            let t1 = std::time::Instant::now();
            let mut v = jt::verifier(b"bench", &narg);
            let vout = ram::verify(&mut v, &circuit, &public, &ramc).unwrap();
            v.finish().unwrap();
            let verify = t1.elapsed().as_secs_f64();
            assert_eq!(out, vout);
            println!(
                "bench ram-twist n={n} rep={rep} prove={prove:.3}s peak_heap={:.1}MiB verify={:.2}ms proof={}B memory_cycles={mem}",
                peak as f64 / (1 << 20) as f64,
                verify * 1e3,
                narg.len()
            );
        }
    }
}

// ---------------------------------------------------------------------------------------------
// Proof-byte pins: the prover may be optimized, the transcript may not change.
// ---------------------------------------------------------------------------------------------

/// A 128-bit fingerprint of proof bytes (two independent FNV-1a lanes and the length).
fn fingerprint(bytes: &[u8]) -> String {
    let lane = |basis: u64, prime: u64| bytes.iter().fold(basis, |h, &b| (h ^ b as u64).wrapping_mul(prime));
    format!("{}:{:016x}{:016x}", bytes.len(), lane(0xcbf2_9ce4_8422_2325, 0x0000_0100_0000_01b3), lane(0x6c62_272e_07bb_0142, 0x0000_0100_0000_0193))
}

/// Proofs of the register and RAM Twists on fixed inputs, for every register claim shape. The
/// pinned values were recorded after the full frontend proof of the optimized prover was shown
/// byte-identical to the unoptimized one at n = 12 and 16, and re-recorded under the base session
/// tag `magnetar/base/1` after the base frontend proof (base tag) was shown to be a prefix of the
/// base one at n = 12 and 16 (the Twist code is unchanged); set TWIST_PIN_RECORD=1 to print the
/// current ones.
#[test]
fn proof_bytes_are_pinned() {
    // the RV64IMAC protocol: re-recorded after the register Twist went to K = 64 (6 address rounds: +33 bytes per register proof)
    // under the session tag `magnetar/rv64imac/1` (the RAM proof keeps its size; only the tag changed). The register
    // prover's paths were shown identical to each other (`virtual_and_stored_rounds_give_identical_proofs`) and
    // every output claim against the dense oracle (`register_twist_round_trips_against_dense_oracle`) first.
    const PINS: &[(&str, &str)] = &[
        ("reg-3point", "1354:27f901e57e7cf9396e934a18bab7f476"),
        ("reg-3point-shuffled", "1354:9a0e394ce8a095e2d1cd3237b9696389"),
        ("reg-frontend-4value", "1386:4d15f200d721d3fdb6ce2e4830a9b3be"),
        ("reg-binary-jolt", "1322:85af235dc1f74dc7327f6899c1ebf9a8"),
        ("reg-mixed", "1338:c187d84964e8dc1813ed33e2100c0d6f"),
        ("reg-read-only", "1242:7dafa165bf9e42a8d1014031773b752b"),
        ("reg-write-only", "1258:49111af1d9675cb0d24ca76323e7ca67"),
        ("ram", "1768:e282cb072d185c0b8969dd21acd74318"),
    ];
    let record = std::env::var_os("TWIST_PIN_RECORD").is_some();
    let f = fixture(10, 61, true, true);
    let words = [f.seg_words(roles::RV1), f.seg_words(roles::RV2), f.seg_words(roles::WV)];
    let shapes: [(&str, Shape); 7] = [
        ("reg-3point", SHAPE3),
        ("reg-3point-shuffled", SHAPE3_SHUFFLED),
        ("reg-frontend-4value", SHAPE_FRONTEND),
        ("reg-binary-jolt", SHAPE_BINARY_JOLT),
        ("reg-mixed", SHAPE_MIXED),
        ("reg-read-only", SHAPE_READ_ONLY),
        ("reg-write-only", SHAPE_WRITE_ONLY),
    ];
    let mut got = Vec::new();
    for (name, shape) in shapes {
        let mut rng = TestRng(611);
        let claims = register_claims_shaped(&f, &mut rng, shape, &words[0], &words[1], &words[2]);
        let (_, narg) = prove_registers(&f, f.cycles(), &claims);
        got.push((name, fingerprint(&narg)));
    }
    let mut rng = TestRng(612);
    let claims = honest_ram_claims(&f, &mut rng);
    let (_, narg) = prove_ram(&f, f.cycles(), None, &claims);
    got.push(("ram", fingerprint(&narg)));
    if record {
        for (name, fp) in &got {
            println!("        (\"{name}\", \"{fp}\"),");
        }
        return;
    }
    assert_eq!(got.len(), PINS.len(), "record the pins first (TWIST_PIN_RECORD=1)");
    for ((name, fp), &(pname, pfp)) in got.iter().zip(PINS) {
        assert_eq!((*name, fp.as_str()), (pname, pfp), "proof bytes changed for {name}");
    }
}

/// Register Twist prover benchmark on the base frontend's claim list (Spartan's point with
/// rv1/rv2/wv, the store point with rv2, the DL-B point with rv1/rv2 at a shared value point):
/// median and minimum of TWIST_BENCH_REPS runs after one warm-up, peak heap, proof fingerprint.
/// cargo test --release --test twist -- --ignored --nocapture bench_register_twist
#[test]
#[ignore]
fn bench_register_twist() {
    let ns: Vec<usize> = std::env::var("TWIST_BENCH_N")
        .unwrap_or_else(|_| "20,22".into())
        .split(',')
        .map(|s| s.trim().parse().unwrap())
        .collect();
    let reps: usize = std::env::var("TWIST_BENCH_REPS").ok().and_then(|s| s.parse().ok()).unwrap_or(5);
    let circuit = Circuit::ram20();
    for n in ns {
        let t = 1usize << n;
        let init = Init::eei(&[0; 128], &[0; 128], &[]).unwrap();
        let rom = Rom::rv64imc(&random_program(n as u64, t - t / 8 - 4)).unwrap();
        let trace = exec::run_with(&rom, t, &init, Config::default()).unwrap();
        let cyc = &trace.cycles;
        let columns = TraceColumns::new(cyc);
        let mut rng = TestRng(n as u64);
        let words = |f: fn(&Cycle) -> u64| cyc.iter().map(f).collect::<Vec<u64>>();
        let (p1, p2, p3) = (rng.ks(6 + n), rng.ks(6 + n), rng.ks(6 + n));
        let claim = |s, w: &[u64], p: &Vec<K>| Claim { poly: Poly::Virtual(s), point: p.clone(), value: fast_word_claim(w, p) };
        let (rv1, rv2, wv) = (words(|c| c.rv1), words(|c| c.rv2), words(|c| c.wv));
        let reg = vec![
            claim(Segment::Rv1, &rv1, &p1),
            claim(Segment::Rv2, &rv2, &p1),
            claim(Segment::Wv, &wv, &p1),
            claim(Segment::Rv2, &rv2, &p2),
            claim(Segment::Rv1, &rv1, &p3),
            claim(Segment::Rv2, &rv2, &p3),
        ];
        let mut times = Vec::new();
        let mut peak = 0usize;
        let mut fp = String::new();
        for rep in 0..=reps {
            let base = CURRENT.load(Ordering::Relaxed);
            PEAK.store(base, Ordering::Relaxed);
            let t0 = std::time::Instant::now();
            let mut p = jt::prover(b"bench");
            let out = register::prove(&mut p, &circuit, &columns, &reg).unwrap();
            let dt = t0.elapsed().as_secs_f64();
            let pk = PEAK.load(Ordering::Relaxed) - base;
            let mut v = jt::verifier(b"bench", p.narg());
            assert_eq!(register::verify(&mut v, &circuit, &reg).unwrap(), out);
            v.finish().unwrap();
            let f = fingerprint(p.narg());
            assert!(fp.is_empty() || fp == f, "nondeterministic proof");
            fp = f;
            if rep > 0 {
                times.push(dt);
                peak = peak.max(pk);
            }
        }
        times.sort_by(|a, b| a.partial_cmp(b).unwrap());
        println!(
            "bench register-twist n={n} threads={} reps={reps} median={:.4}s min={:.4}s max={:.4}s peak_heap={:.1}MiB proof={fp}",
            rayon::current_num_threads(),
            times[times.len() / 2],
            times[0],
            times[times.len() - 1],
            peak as f64 / (1 << 20) as f64
        );
    }
}
