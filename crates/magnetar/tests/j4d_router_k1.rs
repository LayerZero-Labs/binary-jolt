//! J4d: the Routers' Jolt rows over the code table (`router::rows`; specs/binary-jolt/jolt/J9-program.md J9.1,
//! J11-inlines.md J11.4). The fixtures are J4d's own until J4k's Jolt roles and J4x's trace land: fixture columns
//! behind `RouterColumns` over synthetic dense planes, a fixture code table behind `FetchTable` (the row at
//! pc_F[1..w_f+1], as `TableJ::fetch`), and per-cycle fetch coordinates of both parities. The rows must be the table's
//! selectors and the planes' bits; the three Routers must prove and verify on them under Jolt; and every invalid
//! witness below must be rejected by the Router or leave a selector claim that differs from the table's (Shout's
//! binding, J9.4).

use magnetar::zkvm::columns::Component;
use magnetar::subprotocols::router::route::{load_route, store_route};
use magnetar::protocol::{jt, mle, one, zero, Claim, Error, Poly, Segment, TestRng, K};
use magnetar::subprotocols::router::rows::{self, FetchTable};
use magnetar::subprotocols::router::{self, tensor, LoadOut, LoadRow, RouterColumns, Rows, ShiftOut, ShiftRow, StoreOut, StoreRow};
use magnetar::zkvm::prover::table::wvec::RowJ;
use magnetar::zkvm::witness::Planes;
use std::sync::RwLock;

const STMT: &[u8] = b"magnetar jolt kind-1 Router rows";

fn kbit(b: bool) -> K {
    K::from_raw(b as u128)
}

/// MLE of per-cycle words of `width` bits at `point` (bit variables first).
fn word_mle(words: &[u64], width: usize, point: &[K]) -> K {
    let mut tab = vec![zero(); words.len() << width];
    for (t, &w) in words.iter().enumerate() {
        for o in 0..1usize << width {
            tab[o + (t << width)] = kbit((w >> o) & 1 == 1);
        }
    }
    mle(&tab, point)
}

/// E_rho(t) = prod_k (1 + rho_k + bit_k(t)), as an MLE over the cycles at `point`.
fn eq_addr_mle(vals: &[u64], rho: &[K], point: &[K]) -> K {
    let e: Vec<K> = vals.iter().map(|&v| rho.iter().enumerate().fold(one(), |acc, (k, &rk)| acc * (one() + rk + kbit((v >> k) & 1 == 1)))).collect();
    mle(&e, point)
}

/// Fixture columns, deliberately scattered over the planes.
struct Cols {
    xa: Vec<usize>,
    amount: Vec<usize>,
    offset: Vec<usize>,
    g: usize,
    rv2: Vec<usize>,
}

const Z_COLS: usize = 160;

impl Cols {
    fn new() -> Cols {
        Cols { xa: (3..67).rev().collect(), amount: vec![70, 72, 74, 76, 78, 80], offset: vec![85, 81, 83], g: 87, rv2: (96..160).collect() }
    }
}

impl RouterColumns for Cols {
    fn xa(&self) -> &[usize] {
        &self.xa
    }
    fn amount(&self) -> &[usize] {
        &self.amount
    }
    fn offset(&self) -> &[usize] {
        &self.offset
    }
    fn memory_access(&self) -> usize {
        self.g
    }
    fn rv2(&self) -> &[usize] {
        &self.rv2
    }
    fn column_claim(&self, _z: usize, r_u: &[K], value: K) -> Claim {
        Claim { poly: Poly::Committed(Component::Rest0), point: r_u.to_vec(), value }
    }
}

/// A fixture code table of 2^w_f rows (J9.1: the row index is pc_F[1..w_f+1]).
#[derive(Clone)]
struct Table {
    w_f: u32,
    rows: Vec<RowJ>,
}

impl FetchTable for Table {
    fn row_at(&self, pc_f: u64) -> &RowJ {
        &self.rows[((pc_f >> 1) & ((1u64 << self.w_f) - 1)) as usize]
    }
}

/// One-hot-or-zero over `kinds` columns.
fn sel(rng: &mut TestRng, kinds: u32) -> u8 {
    let k = (rng.next_u64() % (kinds as u64 + 1)) as u32;
    if k == kinds { 0 } else { 1 << k }
}

/// A Jolt witness of 2^n cycles with its truth.
struct Fx {
    n: usize,
    cols: Cols,
    table: Table,
    pc_f: Vec<u64>,
    planes: Planes,
    ramrv: RwLock<Vec<u64>>,
    inc_ram: Vec<u64>,
    xa: Vec<u64>,
    amount: Vec<u64>,
    offset: Vec<u64>,
    g: Vec<bool>,
    rv2: Vec<u64>,
}

impl Fx {
    fn new(n: usize, seed: u64) -> Fx {
        let mut rng = TestRng(seed);
        let t = 1usize << n;
        let w_f = 6;
        let rows = (0..1usize << w_f)
            .map(|_| RowJ { q_kind: sel(&mut rng, 8), q_ld: sel(&mut rng, 7), q_st: sel(&mut rng, 4), ..RowJ::default() })
            .collect();
        let table = Table { w_f, rows };
        let pc_f: Vec<u64> = (0..t).map(|_| rng.next_u64() % (1 << (w_f + 1))).collect();
        let xa: Vec<u64> = (0..t).map(|_| rng.next_u64()).collect();
        let amount: Vec<u64> = (0..t).map(|_| rng.next_u64() % 64).collect();
        let offset: Vec<u64> = (0..t).map(|_| rng.next_u64() % 8).collect();
        let g: Vec<bool> = (0..t).map(|_| !rng.next_u64().is_multiple_of(3)).collect();
        let rv2: Vec<u64> = (0..t).map(|_| rng.next_u64()).collect();
        let ramrv: Vec<u64> = (0..t).map(|_| rng.next_u64()).collect();
        let cols = Cols::new();
        let mut chunk = vec![0u64; Z_COLS * (t / 64)];
        let mut put = |y: usize, cycle: usize, bit: bool| {
            if bit {
                chunk[(cycle / 64) * Z_COLS + y] |= 1 << (cycle % 64);
            }
        };
        for c in 0..t {
            for (k, &y) in cols.xa.iter().enumerate() {
                put(y, c, (xa[c] >> k) & 1 == 1);
            }
            for (k, &y) in cols.amount.iter().enumerate() {
                put(y, c, (amount[c] >> k) & 1 == 1);
            }
            for (k, &y) in cols.offset.iter().enumerate() {
                put(y, c, (offset[c] >> k) & 1 == 1);
            }
            put(cols.g, c, g[c]);
            for (k, &y) in cols.rv2.iter().enumerate() {
                put(y, c, (rv2[c] >> k) & 1 == 1);
            }
        }
        let planes = Planes::dense(Z_COLS, t / 64, chunk);
        let mut fx = Fx { n, cols, table, pc_f, planes, ramrv: RwLock::new(ramrv), inc_ram: vec![], xa, amount, offset, g, rv2 };
        fx.inc_ram = fx.honest_inc_ram(&fx.table);
        fx
    }

    fn t(&self) -> usize {
        1 << self.n
    }

    fn row(&self, table: &Table, c: usize) -> RowJ {
        *table.row_at(self.pc_f[c])
    }

    /// Inc_ram(t) = g(t)·R_st(ramrv, rv2, q_st, offset) (README 5.5).
    fn honest_inc_ram(&self, table: &Table) -> Vec<u64> {
        let ramrv = self.ramrv.read().unwrap();
        (0..self.t()).map(|c| if self.g[c] { store_route(ramrv[c], self.rv2[c], self.row(table, c).q_st, self.offset[c] as u32) } else { 0 }).collect()
    }

    fn rx(&self, table: &Table) -> Vec<u64> {
        (0..self.t()).map(|c| tensor::shift_apply(self.row(table, c).q_kind, self.amount[c], self.xa[c])).collect()
    }

    fn ly(&self, table: &Table) -> Vec<u64> {
        let ramrv = self.ramrv.read().unwrap();
        (0..self.t()).map(|c| load_route(ramrv[c], self.row(table, c).q_ld, self.offset[c] as u32)).collect()
    }

    fn selectors(&self, table: &Table, f: impl Fn(&RowJ) -> u8) -> Vec<u64> {
        (0..self.t()).map(|c| f(&self.row(table, c)) as u64).collect()
    }
}

fn input(seg: Segment, words: &[u64], rng: &mut TestRng, n: usize) -> Claim {
    let point = rng.ks(6 + n);
    Claim { poly: Poly::Virtual(seg), value: word_mle(words, 6, &point), point }
}

fn shift_pv<R: Rows<ShiftRow>>(fx: &Fx, rows: R, input: &Claim) -> (Vec<u8>, Result<ShiftOut, Error>) {
    let mut p = jt::prover(STMT);
    let out = router::shift::prove(&mut p, &fx.cols, rows, input).expect("prove");
    let narg = p.narg().to_vec();
    let mut v = jt::verifier(STMT, &narg);
    let vout = router::shift::verify(&mut v, &fx.cols, fx.n, input).and_then(|o| v.finish().map(|_| o));
    if let Ok(vo) = &vout {
        assert_eq!(&out, vo, "prover and verifier outputs");
    }
    (narg, vout)
}

fn load_pv<R: Rows<LoadRow>>(fx: &Fx, rows: R, input: &Claim) -> Result<LoadOut, Error> {
    let mut p = jt::prover(STMT);
    let out = router::load::prove(&mut p, &fx.cols, rows, input).expect("prove");
    let narg = p.narg().to_vec();
    let mut v = jt::verifier(STMT, &narg);
    let vout = router::load::verify(&mut v, &fx.cols, fx.n, input).and_then(|o| v.finish().map(|_| o));
    if let Ok(vo) = &vout {
        assert_eq!(&out, vo);
    }
    vout
}

fn store_pv<R: Rows<StoreRow>>(fx: &Fx, rows: R) -> Result<StoreOut, Error> {
    let mut p = jt::prover(STMT);
    let out = router::store::prove(&mut p, &fx.cols, rows).expect("prove");
    let narg = p.narg().to_vec();
    let mut v = jt::verifier(STMT, &narg);
    let vout = router::store::verify(&mut v, &fx.cols, fx.n).and_then(|o| v.finish().map(|_| o));
    if let Ok(vo) = &vout {
        assert_eq!(&out, vo);
    }
    vout
}

#[test]
fn rows_are_the_tables_selectors_and_the_planes_bits() {
    for (n, seed) in [(6, 1u64), (8, 2), (10, 3)] {
        let fx = Fx::new(n, seed);
        let (sh, ld) = rows::shift_load_rows(&fx.cols, &fx.table, |c| fx.pc_f[c], fx.ramrv.read().unwrap(), &fx.planes);
        let st = rows::store_rows(&fx.cols, &fx.table, |c| fx.pc_f[c], fx.ramrv.read().unwrap(), &fx.inc_ram, &fx.planes);
        let ramrv = fx.ramrv.read().unwrap();
        assert_eq!((sh.len(), ld.len(), st.len()), (fx.t(), fx.t(), fx.t()));
        for c in 0..fx.t() {
            let r = fx.row(&fx.table, c);
            assert_eq!(sh.get(c), ShiftRow { q_kind: r.q_kind, amount: fx.amount[c] as u8, xa: fx.xa[c] }, "shift row {c}");
            assert_eq!(ld.get(c), LoadRow { q_ld: r.q_ld, offset: fx.offset[c] as u8, ramrv: ramrv[c] }, "load row {c}");
            let want = StoreRow { memory_access: fx.g[c], q_st: r.q_st, offset: fx.offset[c] as u8, ramrv: ramrv[c], rv2: fx.rv2[c], inc_ram: fx.inc_ram[c] };
            assert_eq!(st.get(c), want, "store row {c}");
        }
        // Both parities of pc_F occur (guest slots and pool rows), and the Jolt kinds 6 and 7.
        assert!(fx.pc_f.iter().any(|p| p & 1 == 1) && fx.pc_f.iter().any(|p| p & 1 == 0));
        assert!((0..fx.t()).any(|c| fx.row(&fx.table, c).q_kind >= 1 << 6));
    }
}

#[test]
fn kind1_routers_prove_and_verify_on_the_rows() {
    let fx = Fx::new(8, 4);
    let mut rng = TestRng(0x4d71);
    let (sh, ld) = rows::shift_load_rows(&fx.cols, &fx.table, |c| fx.pc_f[c], fx.ramrv.read().unwrap(), &fx.planes);
    let st = rows::store_rows(&fx.cols, &fx.table, |c| fx.pc_f[c], fx.ramrv.read().unwrap(), &fx.inc_ram, &fx.planes);
    // Shift: the outputs are the table's q_kind, the planes' xa and the amount's E.
    let rx = input(Segment::Rx, &fx.rx(&fx.table), &mut rng, fx.n);
    let (_, out) = shift_pv(&fx, &sh, &rx);
    let out = out.expect("honest kind-1 shift proof");
    assert_eq!(out.q_kind.value, word_mle(&fx.selectors(&fx.table, |r| r.q_kind), 3, &out.q_kind.point));
    assert_eq!(out.xa.value, word_mle(&fx.xa, 6, &out.xa.point));
    assert_eq!(out.amount.value, eq_addr_mle(&fx.amount, &out.amount.rho, &out.amount.point));
    assert_eq!(out.amount.bits, fx.cols.amount);
    // Load.
    let ly = input(Segment::Ly, &fx.ly(&fx.table), &mut rng, fx.n);
    let out = load_pv(&fx, &ld, &ly).expect("honest kind-1 load proof");
    assert_eq!(out.q_ld.value, word_mle(&fx.selectors(&fx.table, |r| r.q_ld), 3, &out.q_ld.point));
    assert_eq!(out.ramrv.value, word_mle(&fx.ramrv.read().unwrap(), 6, &out.ramrv.point));
    assert_eq!(out.offset.value, eq_addr_mle(&fx.offset, &out.offset.rho, &out.offset.point));
    // Store.
    let out = store_pv(&fx, &st).expect("honest kind-1 store proof");
    assert_eq!(out.inc_ram.value, word_mle(&fx.inc_ram, 6, &out.inc_ram.point));
    assert_eq!(out.q_st.value, word_mle(&fx.selectors(&fx.table, |r| r.q_st), 2, &out.q_st.point));
    let g: Vec<u64> = fx.g.iter().map(|&b| b as u64).collect();
    assert_eq!(out.memory_access.value, word_mle(&g, 0, &out.memory_access.point));
    assert_eq!(out.rv2.value, word_mle(&fx.rv2, 6, &out.rv2.point));
}

/// Compare the batched transcript on two representations of identical semantic rows. Alternating the unused
/// high amount and offset bits defeats the constant-tail shortcut, giving a dense reference for each message.
#[test]
fn batched_shift_load_matches_dense_with_different_constant_tails() {
    let n = 8;
    let count = 1 << n;
    let cols = Cols::new();
    let mut rng = TestRng(37);
    let mut sh: Vec<_> = (0..count).map(|_| ShiftRow {
        q_kind: sel(&mut rng, 8), amount: rng.next_u64() as u8 & 63, xa: rng.next_u64(),
    }).collect();
    let mut ld: Vec<_> = (0..count).map(|_| LoadRow {
        q_ld: sel(&mut rng, 7), offset: rng.next_u64() as u8 & 7, ramrv: rng.next_u64(),
    }).collect();
    sh[17..].fill(ShiftRow { q_kind: 0, amount: 19, xa: 0x1234 });
    ld[83..].fill(LoadRow { q_ld: 1, offset: 3, ramrv: 0x7654_3210 });
    let rx = input(Segment::Rx, &sh.iter().map(|r| tensor::shift_apply(r.q_kind, r.amount as u64, r.xa)).collect::<Vec<_>>(), &mut rng, n);
    let load_values: Vec<_> = ld.iter().map(|r| load_route(r.ramrv, r.q_ld, r.offset as u32)).collect();
    let point = [rng.ks(6), rx.point[6..].to_vec()].concat();
    let ly = Claim { poly: Poly::Virtual(Segment::Ly), value: word_mle(&load_values, 6, &point), point };

    let prove = |sh: &[ShiftRow], ld: &[LoadRow]| {
        let mut tr = jt::prover(STMT);
        let out = router::shift_load::prove(&mut tr, &cols, sh, ld, &rx, &ly).unwrap();
        (tr.narg().to_vec(), out)
    };
    let (proof, (so, lo)) = prove(&sh, &ld);
    let mut tr = jt::verifier(STMT, &proof);
    let verified = router::shift_load::verify(&mut tr, &cols, n, &rx, &ly).unwrap();
    tr.finish().unwrap();
    assert_eq!((&verified.0, &verified.1), (&so, &lo));
    // The six uncompressed terminal field elements immediately follow the last cycle round.
    let last = proof.len() - 6 * 16;
    for i in 0..6 {
        let mut changed = proof.clone();
        changed[last + i * 16] ^= 1;
        let mut tr = jt::verifier(STMT, &changed);
        assert!(router::shift_load::verify(&mut tr, &cols, n, &rx, &ly).is_err(), "terminal {i}");
    }
    assert_eq!(so.amount.point, lo.offset.point);
    assert_eq!(so.q_kind.value, word_mle(&sh.iter().map(|r| u64::from(r.q_kind)).collect::<Vec<_>>(), 3, &so.q_kind.point));
    assert_eq!(so.xa.value, word_mle(&sh.iter().map(|r| r.xa).collect::<Vec<_>>(), 6, &so.xa.point));
    assert_eq!(so.amount.value, eq_addr_mle(&sh.iter().map(|r| u64::from(r.amount)).collect::<Vec<_>>(), &so.amount.rho, &so.amount.point));
    assert_eq!(lo.q_ld.value, word_mle(&ld.iter().map(|r| u64::from(r.q_ld)).collect::<Vec<_>>(), 3, &lo.q_ld.point));
    assert_eq!(lo.ramrv.value, word_mle(&ld.iter().map(|r| r.ramrv).collect::<Vec<_>>(), 6, &lo.ramrv.point));
    assert_eq!(lo.offset.value, eq_addr_mle(&ld.iter().map(|r| u64::from(r.offset)).collect::<Vec<_>>(), &lo.offset.rho, &lo.offset.point));
    for i in (0..count).step_by(2) {
        sh[i].amount ^= 0x80;
        ld[i].offset ^= 0x80;
    }
    assert_eq!(prove(&sh, &ld), (proof, (so, lo)));
}

/// Exercise the exceptional public tensor weights without waiting for a zero field challenge.
#[test]
fn zero_weight_routers_still_open_the_original_selectors() {
    use magnetar::protocol::{ProverTr, Result, VerifierTr};

    struct Script<P> {
        inner: P,
        overrides: std::vec::IntoIter<Option<K>>,
    }
    impl<P: ProverTr> ProverTr for Script<P> {
        fn send(&mut self, values: &[K]) {
            self.inner.send(values);
        }
        fn grind(&mut self, bits: u32) {
            self.inner.grind(bits);
        }
        fn challenge(&mut self) -> K {
            let r = self.inner.challenge();
            self.overrides.next().flatten().unwrap_or(r)
        }
    }
    impl<V: VerifierTr> VerifierTr for Script<V> {
        fn recv(&mut self, n: usize) -> Result<Vec<K>> {
            self.inner.recv(n)
        }
        fn check_grind(&mut self, bits: u32) -> Result<()> {
            self.inner.check_grind(bits)
        }
        fn challenge(&mut self) -> K {
            let r = self.inner.challenge();
            self.overrides.next().flatten().unwrap_or(r)
        }
    }

    let fx = Fx::new(6, 17);
    let mut rng = TestRng(191);
    // o=1 and small coordinates all zero select source bit 0 of a zero-amount logical shift
    // or signed-byte load. Both router tensor entries are zero (the selected source is bit 1).
    let mut point = vec![zero(); 6];
    point[0] = one();
    point.extend(rng.ks(fx.n));
    let claim = |segment, words: Vec<u64>| Claim { poly: Poly::Virtual(segment), value: word_mle(&words, 6, &point), point: point.clone() };
    let rx = claim(Segment::Rx, fx.rx(&fx.table));
    let ly = claim(Segment::Ly, fx.ly(&fx.table));
    for zero_tensors in [false, true] {
        // Three shift-only draws, λ, then the remaining twelve small draws.
        let mut overrides = vec![zero_tensors.then_some(zero()); 16];
        overrides[3] = Some(if zero_tensors { one() } else { zero() });
        let mut tr = Script { inner: jt::prover(STMT), overrides: overrides.clone().into_iter() };
        let (sh, ld) = rows::shift_load_rows(&fx.cols, &fx.table, |c| fx.pc_f[c], fx.ramrv.read().unwrap(), &fx.planes);
        let (sh, ld) = router::shift_load::prove(&mut tr, &fx.cols, sh, ld, &rx, &ly).unwrap();
        let mut verifier = Script { inner: jt::verifier(STMT, tr.inner.narg()), overrides: overrides.into_iter() };
        let verified = router::shift_load::verify(&mut verifier, &fx.cols, fx.n, &rx, &ly).unwrap();
        verifier.inner.finish().unwrap();
        assert_eq!((&verified.0, &verified.1), (&sh, &ld));
        let expected_shift = word_mle(&fx.selectors(&fx.table, |r| r.q_kind), 3, &sh.q_kind.point);
        let expected_load = word_mle(&fx.selectors(&fx.table, |r| r.q_ld), 3, &ld.q_ld.point);
        assert_ne!(expected_shift, zero());
        assert_ne!(expected_load, zero());
        assert_eq!(sh.q_kind.value, expected_shift);
        assert_eq!(ld.q_ld.value, expected_load);
    }
}

/// A table whose row `j` has its `which` selector moved to another kind.
fn forged_table(fx: &Fx, which: usize) -> (Table, usize) {
    let mut t = fx.table.clone();
    // A row some cycle fetches.
    let j = ((fx.pc_f[17] >> 1) & ((1 << t.w_f) - 1)) as usize;
    let r = &mut t.rows[j];
    match which {
        0 => r.q_kind = if r.q_kind == 1 << 6 { 1 << 7 } else { 1 << 6 },
        1 => r.q_ld = if r.q_ld == 1 << 3 { 1 << 2 } else { 1 << 3 },
        _ => r.q_st = if r.q_st == 1 << 3 { 1 << 2 } else { 1 << 3 },
    }
    (t, j)
}

#[test]
fn invalid_witnesses_are_rejected() {
    let fx = Fx::new(8, 5);
    let mut rng = TestRng(0x4d72);
    let (sh, ld) = rows::shift_load_rows(&fx.cols, &fx.table, |c| fx.pc_f[c], fx.ramrv.read().unwrap(), &fx.planes);
    let st = rows::store_rows(&fx.cols, &fx.table, |c| fx.pc_f[c], fx.ramrv.read().unwrap(), &fx.inc_ram, &fx.planes);

    // A forged rx (a wrong rotate at one cycle) and a forged ly: rejected.
    for c in [0usize, 17, 200] {
        let mut bad = fx.rx(&fx.table);
        bad[c] ^= 1 << (c % 64);
        assert!(shift_pv(&fx, &sh, &input(Segment::Rx, &bad, &mut rng, fx.n)).1.is_err(), "forged rx at {c}");
        let mut bad = fx.ly(&fx.table);
        bad[c] ^= 1 << 63;
        assert!(load_pv(&fx, &ld, &input(Segment::Ly, &bad, &mut rng, fx.n)).is_err(), "forged ly at {c}");
    }

    // A prover that reads another table (a selector moved to another kind) against the honest rx / ly / Inc_ram:
    // rejected by the Router.
    for which in 0..3 {
        let (forged, _) = forged_table(&fx, which);
        let (sh2, ld2) = rows::shift_load_rows(&fx.cols, &forged, |c| fx.pc_f[c], fx.ramrv.read().unwrap(), &fx.planes);
        let st2 = rows::store_rows(&fx.cols, &forged, |c| fx.pc_f[c], fx.ramrv.read().unwrap(), &fx.inc_ram, &fx.planes);
        let honest_rx = input(Segment::Rx, &fx.rx(&fx.table), &mut rng, fx.n);
        let honest_ly = input(Segment::Ly, &fx.ly(&fx.table), &mut rng, fx.n);
        match which {
            0 => assert!(shift_pv(&fx, &sh2, &honest_rx).1.is_err() || fx.rx(&forged) == fx.rx(&fx.table)),
            1 => assert!(load_pv(&fx, &ld2, &honest_ly).is_err() || fx.ly(&forged) == fx.ly(&fx.table)),
            _ => assert!(store_pv(&fx, &st2).is_err() || fx.honest_inc_ram(&forged) == fx.inc_ram),
        }
        // The same forged table with rx / ly / Inc_ram made consistent with it: the Router accepts, but its selector
        // claim is not the honest table's at that point, so Shout's check against the table rejects it.
        match which {
            0 => {
                let out = shift_pv(&fx, &sh2, &input(Segment::Rx, &fx.rx(&forged), &mut rng, fx.n)).1.expect("consistent forgery");
                assert_ne!(out.q_kind.value, word_mle(&fx.selectors(&fx.table, |r| r.q_kind), 3, &out.q_kind.point));
            }
            1 => {
                let out = load_pv(&fx, &ld2, &input(Segment::Ly, &fx.ly(&forged), &mut rng, fx.n)).expect("consistent forgery");
                assert_ne!(out.q_ld.value, word_mle(&fx.selectors(&fx.table, |r| r.q_ld), 3, &out.q_ld.point));
            }
            _ => {
                let inc = fx.honest_inc_ram(&forged);
                let st3 = rows::store_rows(&fx.cols, &forged, |c| fx.pc_f[c], fx.ramrv.read().unwrap(), &inc, &fx.planes);
                let out = store_pv(&fx, &st3).expect("consistent forgery");
                assert_ne!(out.q_st.value, word_mle(&fx.selectors(&fx.table, |r| r.q_st), 2, &out.q_st.point));
            }
        }
    }

    // Inc_ram inconsistent with the store route at one cycle, and a flipped g with the honest Inc_ram: rejected.
    let c = (0..fx.t()).find(|&c| fx.g[c] && fx.inc_ram[c] != 0).expect("a storing cycle");
    let mut inc = fx.inc_ram.clone();
    inc[c] ^= 1;
    let bad = rows::store_rows(&fx.cols, &fx.table, |c| fx.pc_f[c], fx.ramrv.read().unwrap(), &inc, &fx.planes);
    assert!(store_pv(&fx, &bad).is_err(), "forged Inc_ram");
    let mut planes = fx.planes.clone();
    *planes.dense_word_mut(fx.cols.g, c / 64) ^= 1 << (c % 64);
    let bad = rows::store_rows(&fx.cols, &fx.table, |c| fx.pc_f[c], fx.ramrv.read().unwrap(), &fx.inc_ram, &planes);
    assert!(store_pv(&fx, &bad).is_err(), "flipped g");
    // Honest rows still verify (the forgeries above did not alter the fixture).
    assert!(store_pv(&fx, &st).is_ok());
}

#[test]
fn outputs_reach_the_pool_in_interface_18s_layout() {
    use magnetar::zkvm::prover::stage::routers::{routers_claims, store_claims};
    use magnetar::zkvm::prover::types::{tag, Pool};
    let fx = Fx::new(8, 6);
    let mut rng = TestRng(0x4d73);
    let (sh, ld) = rows::shift_load_rows(&fx.cols, &fx.table, |c| fx.pc_f[c], fx.ramrv.read().unwrap(), &fx.planes);
    let st = rows::store_rows(&fx.cols, &fx.table, |c| fx.pc_f[c], fx.ramrv.read().unwrap(), &fx.inc_ram, &fx.planes);
    let so = shift_pv(&fx, &sh, &input(Segment::Rx, &fx.rx(&fx.table), &mut rng, fx.n)).1.unwrap();
    let lo = load_pv(&fx, &ld, &input(Segment::Ly, &fx.ly(&fx.table), &mut rng, fx.n)).unwrap();
    let sto = store_pv(&fx, &st).unwrap();
    let mut pool = Pool::default();
    pool.push(tag::ROUTERS, routers_claims(&so, &lo));
    pool.push(tag::STORE, store_claims(&sto));
    // RAM Twist's two ramrv inputs: the load Router's, then the store Router's.
    let ramrv = pool.take(&[Segment::RamRv]);
    assert_eq!(ramrv, vec![(tag::ROUTERS, lo.ramrv.clone()), (tag::STORE, sto.ramrv.clone())]);
    // Trees A: amount, load offset, store offset.
    let addr: Vec<_> = pool.take_addr().into_iter().map(|(t, a)| (t, a.bits)).collect();
    assert_eq!(addr, vec![(tag::ROUTERS, fx.cols.amount.clone()), (tag::ROUTERS, fx.cols.offset.clone()), (tag::STORE, fx.cols.offset.clone())]);
    // Mosaic: Inc_ram, memory_access.
    let committed: Vec<_> = pool.committed().iter().map(|(t, c)| (*t, c.clone())).collect();
    assert_eq!(committed, vec![(tag::STORE, sto.inc_ram.clone()), (tag::STORE, sto.memory_access.clone())]);
    // DL-B and Shout: q_kind, xa, q_ld, q_st; the register Twist: rv2.
    let rest = pool.take(&[Segment::QKind, Segment::Xa, Segment::QLd, Segment::QSt, Segment::Rv2]);
    let want = vec![(tag::ROUTERS, so.q_kind), (tag::ROUTERS, so.xa), (tag::ROUTERS, lo.q_ld), (tag::STORE, sto.q_st), (tag::STORE, sto.rv2)];
    assert_eq!(rest, want);
}
