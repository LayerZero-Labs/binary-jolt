//! Router reductions (specs/binary-jolt README 5.3-5.5) against dense oracles over honest
//! fixtures, plus adversarial and mutation tests, the tensor evaluators against brute-force MLE
//! tables built from exec.rs's tensors, and an ignored prover timing run.

use binary_jolt::columns::Component;
use binary_jolt::eq::{eq_table, eq_table_par, ByteTables};
use binary_jolt::exec::{load_route, shift_route, store_route};
use binary_jolt::protocol::{bits_point, jt, mle, one, zero, Claim, EqAddrClaim, Error, Poly, Segment, TestRng, K};
use binary_jolt::router::{self, Columns, LoadOut, LoadRow, Rows, ShiftOut, ShiftRow, StoreOut, StoreRow};
use binary_jolt::testkit::{fixture, Fixture};
use binary_jolt::tree;
use rayon::prelude::*;

const STMT: &[u8] = b"magnetar router test";
const OTHER_STMT: &[u8] = b"magnetar router test'";
/// (n, seed) of the honest round-trip fixtures.
const CASES: [(usize, u64); 6] = [(8, 1), (8, 2), (10, 3), (10, 4), (12, 5), (12, 6)];

fn kbit(b: bool) -> K {
    K::from_raw(b as u128)
}

/// MLE of per-cycle words of `width` bits at `point` (bit variables first): table o + 2^width t.
fn word_mle(words: &[u64], width: usize, point: &[K]) -> K {
    let mut tab = vec![zero(); words.len() << width];
    for (t, &w) in words.iter().enumerate() {
        for o in 0..1usize << width {
            tab[o + (t << width)] = kbit((w >> o) & 1 == 1);
        }
    }
    mle(&tab, point)
}

/// The witness as the owners see it, read independently of the Router code: committed columns
/// and virtual ports from the fixture's z planes, selectors from the ROM row at the committed
/// pc[0:16], ramrv and Inc_ram from the executed trace.
struct Truth<'a> {
    fx: &'a Fixture,
}

impl<'a> Truth<'a> {
    fn new(fx: &'a Fixture) -> Self {
        Truth { fx }
    }

    fn cycles(&self) -> usize {
        1 << self.fx.n
    }

    fn segment(&self, name: &str) -> Vec<u64> {
        (0..self.cycles()).map(|u| self.fx.value(name, u)).collect()
    }

    fn selectors(&self) -> Vec<(u8, u8, u8)> {
        (0..self.cycles()).map(|u| self.fx.rom.row(self.fx.value("c0.state.pc", u) as usize).selectors()).collect()
    }

    fn committed(&self, comp: Component, point: &[K]) -> K {
        let k = comp.log_width();
        if comp == Component::IncRam {
            let inc: Vec<u64> = self.fx.trace.cycles.iter().map(|c| c.inc_ram).collect();
            return word_mle(&inc, k, point);
        }
        let mut tab = vec![zero(); self.cycles() << k];
        for z in 0..self.fx.planes.z_cols {
            if let Some((c, off)) = self.fx.map.of(z) {
                if c == comp {
                    for u in 0..self.cycles() {
                        tab[off + (u << k)] = kbit(self.fx.bit(z, u));
                    }
                }
            }
        }
        mle(&tab, point)
    }

    fn virtual_(&self, seg: Segment, point: &[K]) -> K {
        let (words, width): (Vec<u64>, usize) = match seg {
            Segment::QKind => (self.selectors().iter().map(|s| s.0 as u64).collect(), 3),
            Segment::QSt => (self.selectors().iter().map(|s| s.1 as u64).collect(), 2),
            Segment::QLd => (self.selectors().iter().map(|s| s.2 as u64).collect(), 3),
            Segment::RamRv => (self.fx.trace.cycles.iter().map(|c| c.ramrv).collect(), 6),
            Segment::Rv2 => (self.segment("c0.rv2"), 6),
            Segment::Xa => (self.segment("c0.xa"), 6),
            Segment::B => (self.segment("c0.b"), 6),
            Segment::Rx => (self.segment("c0.rx"), 6),
            Segment::Ly => (self.segment("c0.ly"), 6),
            other => panic!("no oracle for {other:?}"),
        };
        word_mle(&words, width, point)
    }

    fn holds(&self, c: &Claim) -> bool {
        c.value
            == match c.poly {
                Poly::Committed(comp) => self.committed(comp, &c.point),
                Poly::Virtual(seg) => self.virtual_(seg, &c.point),
            }
    }

    /// MLE of u -> prod_j eq(rho_j, a_j(u)) over the committed address bits.
    fn eq_addr_holds(&self, c: &EqAddrClaim) -> bool {
        let tab: Vec<K> = (0..self.cycles())
            .map(|u| c.bits.iter().zip(&c.rho).fold(one(), |acc, (&z, &r)| acc * (one() + r + kbit(self.fx.bit(z, u)))))
            .collect();
        mle(&tab, &c.point) == c.value
    }

    /// A true claim on a Router input port at a random point.
    fn input(&self, seg: Segment, rng: &mut TestRng) -> Claim {
        let point = rng.ks(6 + self.fx.n);
        let value = self.virtual_(seg, &point);
        Claim { poly: Poly::Virtual(seg), point, value }
    }

    /// A claim on `seg` (Rx or Ly) with the port replaced by `words`, as Spartan would hand over
    /// for a witness whose virtual port was changed.
    fn input_from(&self, seg: Segment, words: &[u64], point: Vec<K>) -> Claim {
        Claim { poly: Poly::Virtual(seg), value: word_mle(words, 6, &point), point }
    }

    fn shift_holds(&self, o: &ShiftOut) -> bool {
        self.holds(&o.q_kind) && self.holds(&o.xa) && self.eq_addr_holds(&o.amount)
    }

    fn load_holds(&self, o: &LoadOut) -> bool {
        self.holds(&o.q_ld) && self.holds(&o.ramrv) && self.eq_addr_holds(&o.offset)
    }

    fn store_holds(&self, o: &StoreOut) -> bool {
        self.holds(&o.inc_ram)
            && self.holds(&o.memory_access)
            && self.holds(&o.q_st)
            && self.holds(&o.ramrv)
            && self.holds(&o.rv2)
            && self.eq_addr_holds(&o.offset)
    }
}

struct Ctx {
    fx: Fixture,
    cols: Columns,
}

impl Ctx {
    fn new(n: usize, seed: u64) -> Self {
        let fx = fixture(n, seed);
        let cols = Columns::new(&fx.circuit);
        Ctx { fx, cols }
    }
    fn truth(&self) -> Truth<'_> {
        Truth::new(&self.fx)
    }
    fn shift_rows(&self) -> Vec<ShiftRow> {
        router::shift_rows(&self.cols, &self.fx.rom, &self.fx.columns, &self.fx.planes)
    }
    fn load_rows(&self) -> Vec<LoadRow> {
        router::load_rows(&self.cols, &self.fx.rom, &self.fx.columns, &self.fx.planes)
    }
    fn store_rows(&self) -> Vec<StoreRow> {
        router::store_rows(&self.cols, &self.fx.rom, &self.fx.columns, &self.fx.planes)
    }

    fn prove_shift(&self, rows: &[ShiftRow], input: &Claim, stmt: &[u8]) -> (Vec<u8>, ShiftOut) {
        let mut p = jt::prover(stmt);
        let out = router::shift::prove(&mut p, &self.cols, rows, input).expect("prove");
        (p.narg().to_vec(), out)
    }
    fn verify_shift(&self, input: &Claim, stmt: &[u8], narg: &[u8]) -> Result<ShiftOut, Error> {
        let mut v = jt::verifier(stmt, narg);
        let out = router::shift::verify(&mut v, &self.cols, self.fx.n, input)?;
        v.finish()?;
        Ok(out)
    }

    fn prove_load(&self, rows: &[LoadRow], input: &Claim, stmt: &[u8]) -> (Vec<u8>, LoadOut) {
        let mut p = jt::prover(stmt);
        let out = router::load::prove(&mut p, &self.cols, rows, input).expect("prove");
        (p.narg().to_vec(), out)
    }
    fn verify_load(&self, input: &Claim, stmt: &[u8], narg: &[u8]) -> Result<LoadOut, Error> {
        let mut v = jt::verifier(stmt, narg);
        let out = router::load::verify(&mut v, &self.cols, self.fx.n, input)?;
        v.finish()?;
        Ok(out)
    }

    fn prove_store(&self, rows: &[StoreRow], stmt: &[u8]) -> (Vec<u8>, StoreOut) {
        let mut p = jt::prover(stmt);
        let out = router::store::prove(&mut p, &self.cols, rows).expect("prove");
        (p.narg().to_vec(), out)
    }
    fn verify_store(&self, stmt: &[u8], narg: &[u8]) -> Result<StoreOut, Error> {
        let mut v = jt::verifier(stmt, narg);
        let out = router::store::verify(&mut v, &self.cols, self.fx.n)?;
        v.finish()?;
        Ok(out)
    }
}

/// Every single-bit flip of the proof bytes, a truncation and a trailing byte are caught: the
/// verifier rejects, or it accepts output claims of which at least one disagrees with the true
/// MLE (a later owner then rejects). `check` returns None on rejection, else whether every output
/// claim holds. Returns the number of flips caught only by a false output claim.
fn assert_tamper_caught(narg: &[u8], check: impl Fn(&[u8]) -> Option<bool>) -> usize {
    assert_eq!(check(narg), Some(true), "honest proof accepted with true outputs");
    let mut false_outputs = 0;
    for i in 0..narg.len() {
        let mut bad = narg.to_vec();
        bad[i] ^= 1 << (i % 8);
        match check(&bad) {
            None => {}
            Some(false) => false_outputs += 1,
            Some(true) => panic!("flip of byte {i} of {} accepted with true outputs", narg.len()),
        }
    }
    assert_eq!(check(&narg[..narg.len() - 1]), None, "truncated proof accepted");
    let mut long = narg.to_vec();
    long.push(0);
    assert_eq!(check(&long), None, "trailing byte accepted");
    false_outputs
}

// ---------------------------------------------------------------------------------------------
// Tensor MLE evaluators against brute-force tables from exec.rs
// ---------------------------------------------------------------------------------------------

/// Random field points and random Boolean points.
fn sample_points(rng: &mut TestRng, vars: usize) -> Vec<Vec<K>> {
    let mut pts: Vec<Vec<K>> = (0..4).map(|_| rng.ks(vars)).collect();
    for _ in 0..8 {
        let x = rng.next_u64();
        pts.push((0..vars).map(|i| kbit((x >> i) & 1 == 1)).collect());
    }
    pts
}

#[test]
fn shift_tensor_mle_matches_exec_route() {
    // R_sh(o, h, s, i), index o | h << 6 | s << 9 | i << 15: shift_route is linear in the source,
    // so basis inputs give the tensor; kinds 6, 7 are padding.
    let mut tab = vec![zero(); 1 << 21];
    for h in 0..8 {
        for s in 0..64u64 {
            for i in 0..64 {
                let y = shift_route(1u8 << h, s, 1u64 << i);
                for o in 0..64 {
                    tab[o | h << 6 | (s as usize) << 9 | i << 15] = kbit((y >> o) & 1 == 1);
                }
            }
        }
    }
    let mut rng = TestRng(0x5417);
    for p in sample_points(&mut rng, 21) {
        assert_eq!(router::shift_mle(&p[..6], &p[6..9], &p[9..15], &p[15..]), mle(&tab, &p));
    }
}

#[test]
fn load_tensor_mle_matches_exec_route() {
    // R_ld(o, x, h, a), index o | x << 6 | h << 12 | a << 15 (h = 7 is padding).
    let mut tab = vec![zero(); 1 << 18];
    for x in 0..64 {
        for h in 0..8 {
            for a in 0..8u32 {
                let y = load_route(1u64 << x, 1u8 << h, a);
                for o in 0..64 {
                    tab[o | x << 6 | h << 12 | (a as usize) << 15] = kbit((y >> o) & 1 == 1);
                }
            }
        }
    }
    let mut rng = TestRng(0x10ad);
    for p in sample_points(&mut rng, 18) {
        assert_eq!(router::load_mle(&p[..6], &p[6..12], &p[12..15], &p[15..]), mle(&tab, &p));
    }
}

#[test]
fn store_tensor_mle_matches_exec_route() {
    // R_st(o, x, h, a), index o | x << 6 | h << 13 | a << 15; x < 64 is the old word, x >= 64 the
    // store source.
    let mut tab = vec![zero(); 1 << 18];
    for x in 0..128 {
        let (xm, xs) = if x < 64 { (1u64 << x, 0) } else { (0, 1u64 << (x - 64)) };
        for h in 0..4 {
            for a in 0..8u32 {
                let y = store_route(xm, xs, 1u8 << h, a);
                for o in 0..64 {
                    tab[o | x << 6 | h << 13 | (a as usize) << 15] = kbit((y >> o) & 1 == 1);
                }
            }
        }
    }
    let mut rng = TestRng(0x5707e);
    for p in sample_points(&mut rng, 18) {
        assert_eq!(router::store_mle(&p[..6], &p[6..13], &p[13..15], &p[15..]), mle(&tab, &p));
    }
}

// ---------------------------------------------------------------------------------------------
// Witness rows
// ---------------------------------------------------------------------------------------------

#[test]
fn rows_satisfy_boolean_router_relations() {
    for (n, seed) in CASES {
        let ctx = Ctx::new(n, seed);
        let t = ctx.truth();
        let (rx, ly, rv2) = (t.segment("c0.rx"), t.segment("c0.ly"), t.segment("c0.rv2"));
        let sel = t.selectors();
        let (sh, ld, st) = (ctx.shift_rows(), ctx.load_rows(), ctx.store_rows());
        let mut seen = [0usize; 3];
        for u in 0..1 << n {
            let (s, l, w) = (sh[u], ld[u], st[u]);
            assert_eq!((s.q_kind, w.q_st, l.q_ld), sel[u], "selectors at the committed pc, cycle {u}");
            assert_eq!(shift_route(s.q_kind, s.amount as u64, s.xa), rx[u], "shift cycle {u}");
            assert_eq!(load_route(l.ramrv, l.q_ld, l.offset as u32), ly[u], "load cycle {u}");
            assert_eq!(w.rv2, rv2[u]);
            let inc = if w.memory_access { store_route(w.ramrv, w.rv2, w.q_st, w.offset as u32) } else { 0 };
            assert_eq!(inc, w.inc_ram, "store cycle {u}");
            seen[0] += (s.q_kind != 0) as usize;
            seen[1] += (l.q_ld != 0 && l.offset == 0) as usize;
            seen[2] += (w.memory_access && w.q_st != 0) as usize;
        }
        assert!(seen.iter().all(|&c| c > 0), "n={n} seed={seed}: shift/load/store cycles {seen:?}");
    }
}

// ---------------------------------------------------------------------------------------------
// Honest round-trips
// ---------------------------------------------------------------------------------------------

#[test]
fn shift_honest_roundtrips_match_dense_oracles() {
    for (n, seed) in CASES {
        let ctx = Ctx::new(n, seed);
        let t = ctx.truth();
        let rows = ctx.shift_rows();
        let mut rng = TestRng(0x5417 ^ seed << 8 ^ n as u64);
        for _ in 0..2 {
            let input = t.input(Segment::Rx, &mut rng);
            let (narg, out) = ctx.prove_shift(&rows, &input, STMT);
            let vout = ctx.verify_shift(&input, STMT, &narg).expect("honest shift proof");
            assert_eq!(out, vout);
            assert!(t.holds(&out.q_kind), "Q_kind claim");
            assert!(t.holds(&out.xa), "XA claim");
            assert!(t.eq_addr_holds(&out.amount), "amount E claim");
            assert_eq!(out.amount.bits, ctx.fx.circuit.segments["c0.b"][..6]);
            assert_eq!((out.q_kind.point.len(), out.xa.point.len(), out.amount.rho.len()), (3 + n, 6 + n, 6));
            assert_eq!(&out.xa.point[6..], &out.amount.point[..]);
        }
    }
}

#[test]
fn shift_amount_tree_leaves_are_virtual_b_claims() {
    // the base protocol: the amount bits are b[0..6] of the virtual-defined b block, so the amount tree ends in
    // point claims on virtual.b (owned by DL-B), and XA is a virtual.xa claim.
    for (n, seed) in [(8, 15u64), (10, 16)] {
        let ctx = Ctx::new(n, seed);
        let t = ctx.truth();
        let mut rng = TestRng(0xb0 ^ seed);
        let input = t.input(Segment::Rx, &mut rng);
        let (narg, out) = ctx.prove_shift(&ctx.shift_rows(), &input, STMT);
        let out = {
            let v = ctx.verify_shift(&input, STMT, &narg).expect("honest shift proof");
            assert_eq!(v, out);
            v
        };
        assert_eq!(out.xa.poly, Poly::Virtual(Segment::Xa));
        assert!(t.holds(&out.xa), "XA claim");
        let amount = std::slice::from_ref(&out.amount);
        let mut p = jt::prover(STMT);
        let leaves = tree::prove(&mut p, &ctx.fx.planes, &ctx.fx.map, amount).expect("amount tree");
        let narg = p.narg().to_vec();
        let mut v = jt::verifier(STMT, &narg);
        let vleaves = tree::verify(&mut v, &ctx.fx.map, amount).expect("amount tree verifies");
        v.finish().unwrap();
        assert_eq!(leaves, vleaves);
        assert_eq!(vleaves.len(), 6);
        for (k, leaf) in vleaves.iter().enumerate() {
            assert_eq!(leaf.poly, Poly::Virtual(Segment::B), "leaf {k}");
            assert_eq!(&leaf.point[..6], &bits_point(k, 6)[..], "leaf {k} is column b[{k}]");
            assert!(t.holds(leaf), "leaf {k} is a true virtual.b claim");
            let mut bad = leaf.clone();
            bad.value += one();
            assert!(!t.holds(&bad));
        }
    }
}

#[test]
fn load_honest_roundtrips_match_dense_oracles() {
    for (n, seed) in CASES {
        let ctx = Ctx::new(n, seed);
        let t = ctx.truth();
        let rows = ctx.load_rows();
        let mut rng = TestRng(0x10ad ^ seed << 8 ^ n as u64);
        for _ in 0..2 {
            let input = t.input(Segment::Ly, &mut rng);
            let (narg, out) = ctx.prove_load(&rows, &input, STMT);
            let vout = ctx.verify_load(&input, STMT, &narg).expect("honest load proof");
            assert_eq!(out, vout);
            assert!(t.holds(&out.q_ld), "Q_ld claim");
            assert!(t.holds(&out.ramrv), "ramrv claim");
            assert!(t.eq_addr_holds(&out.offset), "offset E claim");
            assert_eq!(out.offset.bits, ctx.fx.circuit.segments["c0.offset"]);
            assert_eq!((out.q_ld.point.len(), out.ramrv.point.len(), out.offset.rho.len()), (3 + n, 6 + n, 3));
        }
    }
}

#[test]
fn store_honest_roundtrips_match_dense_oracles() {
    for (n, seed) in CASES {
        let ctx = Ctx::new(n, seed);
        let t = ctx.truth();
        let rows = ctx.store_rows();
        for stmt in [STMT, OTHER_STMT] {
            let (narg, out) = ctx.prove_store(&rows, stmt);
            let vout = ctx.verify_store(stmt, &narg).expect("honest store proof");
            assert_eq!(out, vout);
            assert!(t.holds(&out.inc_ram), "Inc_ram claim");
            assert!(t.holds(&out.memory_access), "memory_access claim");
            assert!(t.holds(&out.q_st), "Q_st claim");
            assert!(t.holds(&out.ramrv), "ramrv claim");
            assert!(t.holds(&out.rv2), "rv2 claim");
            assert!(t.eq_addr_holds(&out.offset), "offset E claim");
            assert_eq!(out.inc_ram.poly, Poly::Committed(Component::IncRam));
            assert_eq!(out.inc_ram.point.len(), 6 + n);
            let g_point = &out.memory_access.point;
            assert_eq!(&g_point[g_point.len() - n..], &out.offset.point[..], "g at r'_t");
            assert_eq!(&out.ramrv.point, &out.rv2.point);
        }
    }
}

// ---------------------------------------------------------------------------------------------
// Adversarial: wrong inputs, tampered proofs, statement binding
// ---------------------------------------------------------------------------------------------

#[test]
fn wrong_input_claims_are_rejected() {
    let ctx = Ctx::new(8, 11);
    let t = ctx.truth();
    let mut rng = TestRng(77);
    // Shift: an honest proof checked against another value, and a proof run on the false value.
    let (sr, input) = (ctx.shift_rows(), t.input(Segment::Rx, &mut rng));
    let (narg, _) = ctx.prove_shift(&sr, &input, STMT);
    let mut bad = input.clone();
    bad.value += one();
    assert!(ctx.verify_shift(&bad, STMT, &narg).is_err());
    let (narg, _) = ctx.prove_shift(&sr, &bad, STMT);
    assert!(ctx.verify_shift(&bad, STMT, &narg).is_err());
    // The right value at another point.
    let mut moved = input.clone();
    moved.point[0] += one();
    assert!(ctx.verify_shift(&moved, STMT, &narg).is_err());
    // Load.
    let (lr, input) = (ctx.load_rows(), t.input(Segment::Ly, &mut rng));
    let (narg, _) = ctx.prove_load(&lr, &input, STMT);
    let mut bad = input.clone();
    bad.value += one();
    assert!(ctx.verify_load(&bad, STMT, &narg).is_err());
    let (narg, _) = ctx.prove_load(&lr, &bad, STMT);
    assert!(ctx.verify_load(&bad, STMT, &narg).is_err());
    // Malformed input claim shapes are rejected, not panics.
    let mut short = input.clone();
    short.point.pop();
    assert!(ctx.verify_load(&short, STMT, &narg).is_err());
    let mut other = input.clone();
    other.poly = Poly::Virtual(Segment::Rx);
    assert!(ctx.verify_load(&other, STMT, &narg).is_err());
}

#[test]
fn flipped_proof_bytes_are_rejected() {
    // (8, 12) has ramrv = 0 on every cycle (no store has run yet), so the load identity cannot pin
    // Q_ld or E there: those flips are accepted with false Q_ld / E claims, which Shout and the
    // offset product tree reject. (10, 12) has live RAM data.
    for (n, seed) in [(8, 12u64), (10, 12)] {
        let ctx = Ctx::new(n, seed);
        let t = ctx.truth();
        let mut rng = TestRng(78 + n as u64);
        let input = t.input(Segment::Rx, &mut rng);
        let (narg, _) = ctx.prove_shift(&ctx.shift_rows(), &input, STMT);
        let shift = assert_tamper_caught(&narg, |b| ctx.verify_shift(&input, STMT, b).ok().map(|o| t.shift_holds(&o)));
        let input = t.input(Segment::Ly, &mut rng);
        let (narg, _) = ctx.prove_load(&ctx.load_rows(), &input, STMT);
        let load = assert_tamper_caught(&narg, |b| ctx.verify_load(&input, STMT, b).ok().map(|o| t.load_holds(&o)));
        let (narg, _) = ctx.prove_store(&ctx.store_rows(), STMT);
        let store = assert_tamper_caught(&narg, |b| ctx.verify_store(STMT, b).ok().map(|o| t.store_holds(&o)));
        let ramrv_live = ctx.fx.trace.cycles.iter().any(|c| c.ramrv != 0);
        eprintln!("n={n} seed={seed}: flips caught only by a false output claim: shift {shift} load {load} store {store}");
        assert_eq!(shift, 0, "the shift identity pins every sent value on this fixture");
        if ramrv_live {
            assert_eq!(load, 0, "live ramrv pins every sent load value");
        }
    }
}

#[test]
fn statement_change_alters_challenges() {
    let ctx = Ctx::new(8, 13);
    let t = ctx.truth();
    let mut rng = TestRng(79);
    let input = t.input(Segment::Rx, &mut rng);
    let rows = ctx.shift_rows();
    let (narg, a) = ctx.prove_shift(&rows, &input, STMT);
    let (_, b) = ctx.prove_shift(&rows, &input, OTHER_STMT);
    assert_ne!(a.xa.point, b.xa.point);
    assert_ne!(a.amount.rho, b.amount.rho);
    assert!(ctx.verify_shift(&input, OTHER_STMT, &narg).is_err());

    let input = t.input(Segment::Ly, &mut rng);
    let rows = ctx.load_rows();
    let (narg, a) = ctx.prove_load(&rows, &input, STMT);
    let (_, b) = ctx.prove_load(&rows, &input, OTHER_STMT);
    assert_ne!(a.ramrv.point, b.ramrv.point);
    assert!(ctx.verify_load(&input, OTHER_STMT, &narg).is_err());

    let rows = ctx.store_rows();
    let (narg, a) = ctx.prove_store(&rows, STMT);
    let (_, b) = ctx.prove_store(&rows, OTHER_STMT);
    assert_ne!(a.inc_ram.point, b.inc_ram.point, "the fresh point depends on the statement");
    assert_ne!(a.rv2.point, b.rv2.point);
    assert!(ctx.verify_store(OTHER_STMT, &narg).is_err());
}

// ---------------------------------------------------------------------------------------------
// Malicious provers on modified witnesses: the verifier rejects, or an output claim disagrees
// with the true committed or virtual MLE.
// ---------------------------------------------------------------------------------------------

/// First cycle satisfying `pred`, scanning from the middle of the trace.
fn find(len: usize, pred: impl Fn(usize) -> bool) -> usize {
    (len / 2..len).chain(0..len / 2).find(|&u| pred(u)).expect("cycle")
}

#[test]
fn shift_malicious_witnesses_are_caught() {
    for (n, seed) in [(8, 21u64), (10, 22)] {
        let ctx = Ctx::new(n, seed);
        let t = ctx.truth();
        let rows = ctx.shift_rows();
        let rx = t.segment("c0.rx");
        let mut rng = TestRng(seed);
        let u = find(rows.len(), |u| rows[u].q_kind != 0);

        // rx changed on one cycle; the prover keeps the committed witness: rejected.
        let mut bad_rx = rx.clone();
        bad_rx[u] ^= 1 << 5;
        let input = t.input_from(Segment::Rx, &bad_rx, rng.ks(6 + n));
        let (narg, _) = ctx.prove_shift(&rows, &input, STMT);
        assert!(ctx.verify_shift(&input, STMT, &narg).is_err(), "rx changed on cycle {u}");

        // Consistent cheats: change XA, the amount or Q on one cycle and rx to match it.
        let r = rows[u];
        let i = (0..64).find(|&i| shift_route(r.q_kind, r.amount as u64, r.xa ^ 1 << i) != rx[u]).unwrap();
        let v = find(rows.len(), |v| rows[v].q_kind == 0 && rows[v].xa != 0);
        let mutants = [
            (u, ShiftRow { xa: r.xa ^ 1 << i, ..r }),
            (u, ShiftRow { amount: (r.amount + 1) & 63, ..r }),
            (v, ShiftRow { q_kind: 1, ..rows[v] }),
        ];
        for (c, m) in mutants {
            let mut bad_rows = rows.clone();
            bad_rows[c] = m;
            let mut bad_rx = rx.clone();
            bad_rx[c] = shift_route(m.q_kind, m.amount as u64, m.xa);
            if bad_rx[c] == rx[c] {
                continue;
            }
            let input = t.input_from(Segment::Rx, &bad_rx, rng.ks(6 + n));
            let (narg, _) = ctx.prove_shift(&bad_rows, &input, STMT);
            let caught = match ctx.verify_shift(&input, STMT, &narg) {
                Err(_) => true,
                Ok(out) => !t.shift_holds(&out),
            };
            assert!(caught, "consistent cheat {m:?} on cycle {c} not caught");
            // Also: the honest rows with the cheat's claim are rejected.
            let (narg, _) = ctx.prove_shift(&rows, &input, STMT);
            assert!(ctx.verify_shift(&input, STMT, &narg).is_err());
        }
    }
}

#[test]
fn load_malicious_witnesses_are_caught() {
    for (n, seed) in [(8, 31u64), (10, 32)] {
        let ctx = Ctx::new(n, seed);
        let t = ctx.truth();
        let rows = ctx.load_rows();
        let ly = t.segment("c0.ly");
        let mut rng = TestRng(seed);
        let u = find(rows.len(), |u| rows[u].q_ld != 0);

        // ly changed on one cycle: rejected.
        let mut bad_ly = ly.clone();
        bad_ly[u] ^= 1;
        let input = t.input_from(Segment::Ly, &bad_ly, rng.ks(6 + n));
        let (narg, _) = ctx.prove_load(&rows, &input, STMT);
        assert!(ctx.verify_load(&input, STMT, &narg).is_err(), "ly changed on cycle {u}");

        // Consistent cheats on ramrv, the offset or Q_ld.
        let r = rows[u];
        let x = (0..64).find(|&x| load_route(r.ramrv ^ 1 << x, r.q_ld, r.offset as u32) != ly[u]).unwrap();
        let v = find(rows.len(), |v| rows[v].q_ld == 0 && rows[v].ramrv != 0);
        let mutants = [
            (u, LoadRow { ramrv: r.ramrv ^ 1 << x, ..r }),
            (u, LoadRow { offset: (r.offset + 1) & 7, ..r }),
            (v, LoadRow { q_ld: 1 << 3, ..rows[v] }),
        ];
        for (c, m) in mutants {
            let mut bad_rows = rows.clone();
            bad_rows[c] = m;
            let mut bad_ly = ly.clone();
            bad_ly[c] = load_route(m.ramrv, m.q_ld, m.offset as u32);
            if bad_ly[c] == ly[c] {
                continue;
            }
            let input = t.input_from(Segment::Ly, &bad_ly, rng.ks(6 + n));
            let (narg, _) = ctx.prove_load(&bad_rows, &input, STMT);
            let caught = match ctx.verify_load(&input, STMT, &narg) {
                Err(_) => true,
                Ok(out) => !t.load_holds(&out),
            };
            assert!(caught, "consistent cheat {m:?} on cycle {c} not caught");
        }
    }
}

#[test]
fn store_malicious_witnesses_are_caught() {
    for (n, seed) in [(8, 41u64), (10, 42)] {
        let ctx = Ctx::new(n, seed);
        let t = ctx.truth();
        let rows = ctx.store_rows();
        let u = find(rows.len(), |u| rows[u].memory_access && rows[u].q_st != 0);
        let r = rows[u];

        // Inc_ram changed on a store cycle (the prover opens its modified Inc_ram): rejected.
        for bit in [0, 9, 63] {
            let mut bad = rows.clone();
            bad[u].inc_ram ^= 1 << bit;
            let (narg, _) = ctx.prove_store(&bad, STMT);
            assert!(ctx.verify_store(STMT, &narg).is_err(), "Inc_ram bit {bit} changed on store cycle {u}");
        }
        // memory_access cleared on that store cycle, Inc_ram kept: rejected.
        let mut bad = rows.clone();
        bad[u].memory_access = false;
        if r.inc_ram != 0 {
            let (narg, _) = ctx.prove_store(&bad, STMT);
            assert!(ctx.verify_store(STMT, &narg).is_err(), "g cleared on store cycle {u}");
        }

        // Consistent cheats: rv2, ramrv, the offset, Q_st or g changed and Inc_ram recomputed.
        let v = find(rows.len(), |v| !rows[v].memory_access && rows[v].ramrv | rows[v].rv2 != 0);
        let mutants = [
            (u, StoreRow { rv2: r.rv2 ^ 1, ..r }),
            (u, StoreRow { ramrv: r.ramrv ^ 1 << 40, ..r }),
            (u, StoreRow { offset: (r.offset + 1) & 7, ..r }),
            (u, StoreRow { q_st: 8, ..r }),
            (v, StoreRow { memory_access: true, q_st: 8, ..rows[v] }),
        ];
        for (c, mut m) in mutants {
            m.inc_ram = if m.memory_access { store_route(m.ramrv, m.rv2, m.q_st, m.offset as u32) } else { 0 };
            if m.inc_ram == rows[c].inc_ram && m == rows[c] {
                continue;
            }
            let mut bad = rows.clone();
            bad[c] = m;
            let (narg, _) = ctx.prove_store(&bad, STMT);
            let caught = match ctx.verify_store(STMT, &narg) {
                Err(_) => true,
                Ok(out) => !t.store_holds(&out),
            };
            assert!(caught, "consistent cheat {m:?} on cycle {c} not caught");
        }
    }
}

// ---------------------------------------------------------------------------------------------
// Timing (component prover times; run with --ignored on an otherwise idle host)
// ---------------------------------------------------------------------------------------------

/// word~(r_o, r_t) for 64-bit per-cycle words.
fn fast_word_mle(words: &[u64], point: &[K]) -> K {
    let (r_o, r_t) = point.split_at(6);
    let e = eq_table_par(r_t);
    let bytes = ByteTables::new(&eq_table(r_o));
    words.par_iter().zip(&e).map(|(&w, &et)| et * bytes.sum_bits(&[w])).reduce(zero, |a, b| a + b)
}

fn median(mut v: Vec<f64>) -> f64 {
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    v[v.len() / 2]
}

#[test]
#[ignore]
fn router_prover_timings() {
    use std::time::Instant;
    let ns: Vec<usize> = std::env::var("ROUTER_BENCH_N")
        .map(|s| s.split(',').map(|x| x.trim().parse().unwrap()).collect())
        .unwrap_or_else(|_| vec![20, 22]);
    let reps: usize = std::env::var("ROUTER_BENCH_REPS").map(|s| s.parse().unwrap()).unwrap_or(5);
    eprintln!("router timings: rayon threads {}", rayon::current_num_threads());
    for n in ns {
        let t0 = Instant::now();
        let ctx = Ctx::new(n, 0xbe7c4);
        eprintln!("n={n}: fixture {:.2} s", t0.elapsed().as_secs_f64());
        let cyc = &ctx.fx.trace.cycles;
        let mut rng = TestRng(n as u64);
        let ms = |t: Instant| t.elapsed().as_secs_f64() * 1e3;

        let t = Instant::now();
        let rows = ctx.shift_rows();
        let rows_ms = ms(t);
        let point = rng.ks(6 + n);
        let input = Claim {
            poly: Poly::Virtual(Segment::Rx),
            value: fast_word_mle(&cyc.iter().map(|c| c.rx).collect::<Vec<_>>(), &point),
            point,
        };
        let (mut prove, mut verify, mut bytes) = (Vec::new(), Vec::new(), 0);
        for _ in 0..reps {
            let t = Instant::now();
            let (narg, _) = ctx.prove_shift(&rows, &input, STMT);
            prove.push(ms(t));
            let t = Instant::now();
            ctx.verify_shift(&input, STMT, &narg).expect("shift verifies");
            verify.push(ms(t));
            bytes = narg.len();
        }
        eprintln!(
            "ROUTER n={n} shift rows {rows_ms:.1} ms prove median {:.1} ms (all {prove:.1?}) verify median {:.2} ms proof {bytes} B",
            median(prove.clone()),
            median(verify.clone())
        );

        let t = Instant::now();
        let rows = ctx.load_rows();
        let rows_ms = ms(t);
        let point = rng.ks(6 + n);
        let input = Claim {
            poly: Poly::Virtual(Segment::Ly),
            value: fast_word_mle(&cyc.iter().map(|c| c.ly).collect::<Vec<_>>(), &point),
            point,
        };
        let (mut prove, mut verify) = (Vec::new(), Vec::new());
        for _ in 0..reps {
            let t = Instant::now();
            let (narg, _) = ctx.prove_load(&rows, &input, STMT);
            prove.push(ms(t));
            let t = Instant::now();
            ctx.verify_load(&input, STMT, &narg).expect("load verifies");
            verify.push(ms(t));
            bytes = narg.len();
        }
        eprintln!(
            "ROUTER n={n} load rows {rows_ms:.1} ms prove median {:.1} ms (all {prove:.1?}) verify median {:.2} ms proof {bytes} B",
            median(prove.clone()),
            median(verify.clone())
        );

        let t = Instant::now();
        let rows = ctx.store_rows();
        let rows_ms = ms(t);
        let (mut prove, mut verify) = (Vec::new(), Vec::new());
        for _ in 0..reps {
            let t = Instant::now();
            let (narg, _) = ctx.prove_store(&rows, STMT);
            prove.push(ms(t));
            let t = Instant::now();
            ctx.verify_store(STMT, &narg).expect("store verifies");
            verify.push(ms(t));
            bytes = narg.len();
        }
        eprintln!(
            "ROUTER n={n} store rows {rows_ms:.1} ms prove median {:.1} ms (all {prove:.1?}) verify median {:.2} ms proof {bytes} B",
            median(prove.clone()),
            median(verify.clone())
        );
    }
}


/// The fused shift/load builder's and the store builder's pooled rows equal the separate builders' rows
/// (three rounds per case, so the later rows land in recycled pool storage). Review m2.
/// The load and store rows each hold a read guard on the ramrv column, as do the separate builders
/// while they run: the test holds one at a time (`RwLock::read` may panic on a recursive read).
#[test]
fn pooled_rows_match_the_separate_builders() {
    for (n, seed) in CASES {
        let ctx = Ctx::new(n, seed);
        for _ in 0..3 {
            let (shift, load, store) = (ctx.shift_rows(), ctx.load_rows(), ctx.store_rows());
            let t = shift.len();
            {
                let (sh, ld) = router::shift_load_rows(&ctx.cols, &ctx.fx.rom, &ctx.fx.columns, &ctx.fx.planes);
                assert_eq!((Rows::len(&sh), Rows::len(&ld)), (t, t), "n={n}");
                assert_eq!((0..t).map(|i| sh.get(i)).collect::<Vec<_>>(), shift, "n={n}");
                assert_eq!((0..t).map(|i| ld.get(i)).collect::<Vec<_>>(), load, "n={n}");
            }
            let st = router::store_rows_pooled(&ctx.cols, &ctx.fx.rom, &ctx.fx.columns, &ctx.fx.planes);
            assert_eq!(Rows::len(&st), t, "n={n}");
            assert_eq!((0..t).map(|i| st.get(i)).collect::<Vec<_>>(), store, "n={n}");
        }
    }
}
