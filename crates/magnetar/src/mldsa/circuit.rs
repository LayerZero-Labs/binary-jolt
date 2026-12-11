// SPDX-License-Identifier: MIT OR Apache-2.0
//! The F2 lane's circuit and its witness (specs/nullstar/mldsa.md V3, V4.1): every obligation of one call that the
//! prime lane does not prove, as uniform GF(2) rows over the call's 2^21 bits ([`super::f2`]).
//!
//! **One code path.** [`build`] and [`call_bits`] run the same `define`: in circuit mode it records rows, in witness
//! mode it evaluates them on the call's bits and sets every fresh bit. Allocation is identical in both modes, so the
//! layout ([`CircuitLayout`]) agrees by construction. Almost every F2 bit is a deterministic function of the statement
//! and the prime words (Keccak slot states, comparator chains, counters, the compaction networks, the swap states, the
//! hint scatter); the only free witness is UseHint's (w1′, a, b), which the rows pin down uniquely.
//!
//! **Sections, in row order.**
//! 1. `bind`: the prime lane's Ze words = σ's 18-bit z fields, T1 = pk's 10-bit t1 fields (one row per bit).
//! 2. `expand_a`: K·L × SHAKE128(ρ ‖ s ‖ r), 5 permutations each. Sample n is the low 23 bits of squeeze bytes
//!    3n..3n+3; acc = [sample < q] by a comparator chain; the count A of accepted samples before n (9 bits, in the
//!    rank block at `f2::RANK_BASE`) and a = acc·¬A₈ (the accepted column at `f2::ACC_BASE`) are what ExpandA's filter
//!    (`expand_filter`, V14) reads to prove that Â is the sequence of accepted samples; ok_e = bit 8 of the final count
//!    ([at least 256 accepted], exact), expA_ok = AND of the ok_e. No row reads Â: the filter does.
//! 3. `ball`: SHAKE256(c̃), 2 permutations. A scan over the 264 index bytes with a threshold counter i (217 → 256):
//!    byte p is taken iff [byte ≤ i] ∧ i < 256 (so no acceptable byte is skipped and every skipped byte is > i);
//!    ball_ok = [i reaches 256]. A compaction network (8 stages) routes the taken bytes to j_0..j_38; each swap step
//!    decodes j_t to a one-hot over [0, i_t) and updates the (c⁺, c⁻) state; S_{t+1}[i_t] = sgn ⊕ Σ_m Δ_m, which is
//!    S_t[j_t] when j_t < i_t and sgn when j_t = i_t. The final state is written into the prime lane's Cp/Cn bits.
//! 4. `hint`: HintBitUnpack's ⊥ conditions as an exact AND (hok): cnt_i ≤ ω, cnt_i ≥ cnt_{i−1}, strictly increasing
//!    indices inside a block, zero padding after cnt_3. Then h[i][m] = Σ_t (hok ∧ t < cnt_3 ∧ act(t, i)) ·
//!    [y_t = m], by one decoder tree per (t, i) rooted at the gated membership bit.
//! 5. `norm`: zok = ∧ over the 1024 Ze words of β < e < 2γ₁ − β.
//! 6. `decompose`: w < q, R0 < 2γ₂ and u ≤ 44 (hard); pos = [R0 ≥ γ₂]; w1′ ≤ 43 and
//!    w1′ + 44a + h·¬pos = u + 44b + h·pos over the integers (two 6-bit ripple adders), which forces
//!    w1′ = (u + h·(2pos − 1)) mod 44, including u = 44 → 0 when h = 0.
//! 7. `challenge`: SHAKE256(μ ‖ w1Encode(w1′)), 7 permutations; eq = [c̃′ = c̃] exact.
//! 8. `out`: out = hok ∧ zok ∧ eq ∧ expA_ok ∧ ball_ok, equal to bit 0 of the statement's out byte, bits 1..7 zero.
//! 9. `keccak_slots`: the unused GKR slots' inputs are 0.
//!
//! The permutations' slot rows (input binding, padding) sit inside the section that runs the sponge.
//!
//! **Keccak.** No round is arithmetized here: permutation k (in [`perm_order`]) owns GKR slot k, its input state at
//! KECCAK_IN_BASE + k·2^11 + g and its output at KECCAK_OUT_BASE + k·2^11 + g (g = 64·lane + bit, lane = x + 5y as in
//! `keccak.rs`), and `keccak_gkr` proves out = Keccak-f[1600](in) for every slot. This circuit binds the sponge by
//! linear rows: the first block's input bits are the padded message block (SHAKE padding 0x1F … 0x80, zero
//! capacity), a later absorb's input is the previous output ⊕ its block, a squeeze's input is the previous output,
//! and the slot padding g ≥ 1600 is 0. Everything that consumes squeezed bytes (ExpandA samples, SampleInBall bytes,
//! c̃′) reads the output slots. The unused slots k ≥ [`USED_PERMS`] have input 0 (rows) and output Keccak-f(0)
//! (witness).
//!
//! Every flag (hok, zok, eq, expA_ok, ball_ok, out) is a committed bit equal to an exact AND of exact comparator
//! bits, so it is constrained in both directions.

use super::f2::{
    self, Builder, Circuit, Lin, CALL_LOG, KECCAK_IN_BASE, KECCAK_OUT_BASE, PERMS_LOG, PRIME_BASE, STATE_LOG, STMT_BASE, STMT_BYTES, STMT_LOG, STMT_MU, STMT_OUT, STMT_PK, STMT_SIG, STMT_TR, STMT_MSG,
};
use super::keccak::f1600;
use super::params::*;
use super::prime::{self, Grp};
use super::reference::Trace;
use std::ops::Range;

/// Bits of a Keccak state.
const STATE_BITS: usize = 1600;

/// Permutations per call: K·L ExpandA entries × 5, SampleInBall 2, the challenge hash, tr's hash (ML-DSA-44: 80 + 2
/// + 7 + 10 = 99; ML-DSA-87: 280 + 2 + 9 + 20 = 311).
pub const USED_PERMS: usize = K * L * EXPANDA_BLOCKS + BALL_BLOCKS + CHALLENGE_BLOCKS + TR_BLOCKS + MSG_BLOCKS;
/// SHAKE256 blocks of tr = SHAKE256(pk, 64): PK_BYTES at rate 136 plus padding (ML-DSA-44: 10; ML-DSA-87: 20); the
/// 64 output bytes are the last block's first.
pub const TR_BLOCKS: usize = PK_BYTES / 136 + 1;
/// SHAKE256 blocks of μ = SHAKE256(tr ‖ 0 ‖ 0 ‖ M, 64) in the fixed-length variant (V17): 66 + MSG_BYTES bytes at rate
/// 136 plus padding (2 for 128-byte messages); none in the default variant.
pub const MSG_BLOCKS: usize = if MSG_BYTES == 0 { 0 } else { (66 + MSG_BYTES) / 136 + 1 };
/// SHAKE256 blocks of the challenge hash: (64 + K·256·W1_BITS/8) bytes at rate 136, plus padding (ML-DSA-44: 832
/// bytes, 7 blocks; ML-DSA-87: 1088 bytes, 9 blocks).
pub const CHALLENGE_BLOCKS: usize = (64 + K * N * W1_BITS / 8) / 136 + 1;
const _: () = assert!(USED_PERMS <= 1 << PERMS_LOG && USED_PERMS > 1 << (PERMS_LOG - 1));

/// Which sponge block a permutation slot computes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Perm {
    /// ExpandA entry Â[r][s] (SHAKE128(ρ ‖ s ‖ r)), block b < 5.
    ExpandA { r: usize, s: usize, block: usize },
    /// SampleInBall (SHAKE256(c̃)), block b < 2.
    Ball { block: usize },
    /// The challenge hash (SHAKE256(μ ‖ w1Encode(w1′))), block b < 7.
    Challenge { block: usize },
    /// tr = SHAKE256(pk, 64), block b < TR_BLOCKS.
    Tr { block: usize },
    /// μ = SHAKE256(tr ‖ 0 ‖ 0 ‖ M, 64), block b < MSG_BLOCKS (the fixed-length variant, V17).
    Msg { block: usize },
}

/// Slot k's permutation, k < [`USED_PERMS`]: the ExpandA entries in order (r, s) row-major, each's 5 blocks, then
/// SampleInBall's 2, then the challenge hash's 7 (the order of `Trace::perms`).
pub fn perm_order() -> Vec<Perm> {
    let mut v = Vec::with_capacity(USED_PERMS);
    for r in 0..K {
        for s in 0..L {
            v.extend((0..EXPANDA_BLOCKS).map(|block| Perm::ExpandA { r, s, block }));
        }
    }
    v.extend((0..BALL_BLOCKS).map(|block| Perm::Ball { block }));
    v.extend((0..CHALLENGE_BLOCKS).map(|block| Perm::Challenge { block }));
    v.extend((0..TR_BLOCKS).map(|block| Perm::Tr { block }));
    v.extend((0..MSG_BLOCKS).map(|block| Perm::Msg { block }));
    v
}

/// The output flags, each a committed bit.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Flag {
    Hok,
    Zok,
    Eq,
    ExpA,
    Ball,
    Tr,
    Msg,
    Out,
}

/// Where the circuit's pieces live (bit offsets in the call) and which rows each section owns.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct CircuitLayout {
    /// First bit of permutation k's input / output slot (KECCAK_IN_BASE / KECCAK_OUT_BASE + k·2^STATE_LOG), in
    /// [`perm_order`]; slots k ≥ [`USED_PERMS`] are unused (input 0, output Keccak-f(0)).
    pub keccak_in: Vec<usize>,
    pub keccak_out: Vec<usize>,
    /// Rows of each permutation (its input binding and slot padding).
    pub keccak_rows: Vec<Range<usize>>,
    /// Rows of each section, in order.
    pub sections: Vec<(&'static str, Range<usize>)>,
    /// The flags' bits.
    pub flags: Vec<(Flag, usize)>,
    /// First bit of coefficient x's w1′ (6 bits, then a, b), x = i·256 + m.
    pub w1p: Vec<usize>,
    /// F2 witness bits allocated (`f2::Builder`), and where: the prime region's free bits, then from F2_REST_BASE.
    pub bits: usize,
    pub f2: Vec<Range<usize>>,
    /// Rows.
    pub rows: usize,
}

impl CircuitLayout {
    pub fn flag(&self, f: Flag) -> usize {
        self.flags.iter().find(|(g, _)| *g == f).map(|&(_, b)| b).expect("flag")
    }
    /// The section owning row i.
    pub fn section_of(&self, i: usize) -> &'static str {
        self.sections.iter().find(|(_, r)| r.contains(&i)).map(|&(n, _)| n).unwrap_or("?")
    }
}

/// Deviations from the honest witness (tests only): forced flag values and an overridden UseHint witness.
#[derive(Clone, Debug, Default)]
pub(crate) struct Tweak {
    pub force: Vec<(Flag, bool)>,
    /// (coefficient x, w1′, a, b).
    pub w1: Option<(usize, u32, bool, bool)>,
}

/// The canonical circuit, built once per process: the only circuit a verifier uses (`batch::verify`,
/// `link::LanePublic`). The relation a proof certifies is this circuit's, and neither the parameter-set identity nor
/// the transcript names the circuit, so a verifier must never take one from its caller (the J4 rule: every public field
/// is computed by the verifier). The prover may use any circuit; one that differs only fails to verify.
pub fn canonical() -> &'static Circuit {
    static CANONICAL: std::sync::OnceLock<Circuit> = std::sync::OnceLock::new();
    CANONICAL.get_or_init(|| build().0)
}

/// The uniform circuit of one call and its layout.
pub fn build() -> (Circuit, CircuitLayout) {
    let tw = Tweak::default();
    let mut cx = Cx::new(None, &tw);
    cx.b.circuit.rows.reserve(1_400_000);
    define(&mut cx);
    let lay = cx.finish();
    (cx.b.circuit, lay)
}

/// The call's full 2^CALL_LOG-bit vector: the prime words at PRIME_BASE, the statement (pk ‖ σ ‖ μ ‖ tr ‖ out, tr the
/// trace's) at STMT_BASE and
/// the honest F2 witness. `out` is the claimed verdict written into the statement (the rows hold iff it is
/// `trace.out`). Panics if the Keccak inputs disagree with the trace's recorded permutations.
pub fn call_bits(pk: &[u8; PK_BYTES], mu: &[u8; 64], sig: &[u8; SIG_BYTES], trace: &Trace, prime_words: &prime::Words, out: bool) -> Vec<u64> {
    gen(pk, mu, sig, Some(trace), prime_words, out, &Tweak::default()).0
}

/// [`call_bits`] with a tweak, also returning the layout.
pub(crate) fn gen(
    pk: &[u8; PK_BYTES],
    mu: &[u8; 64],
    sig: &[u8; SIG_BYTES],
    trace: Option<&Trace>,
    words: &prime::Words,
    out: bool,
    tweak: &Tweak,
) -> (Vec<u64>, CircuitLayout) {
    let mut w = vec![0u64; (1 << CALL_LOG) / 64];
    let pb = words.bits(&prime::Layout::new());
    w[PRIME_BASE / 64..PRIME_BASE / 64 + pb.len()].copy_from_slice(&pb);
    let mut stmt = Vec::with_capacity(f2::STMT_BYTES);
    stmt.extend_from_slice(pk);
    stmt.extend_from_slice(sig);
    stmt.extend_from_slice(mu);
    stmt.extend_from_slice(&trace.map_or_else(|| super::reference::tr_of(pk).0, |t| t.tr));
    stmt.extend_from_slice(&trace.map_or([0; MSG_BYTES], |t| t.msg));
    stmt.push(out as u8);
    debug_assert_eq!(stmt.len(), f2::STMT_BYTES);
    for (i, &byte) in stmt.iter().enumerate() {
        for j in 0..8 {
            f2::set(&mut w, STMT_BASE + 8 * i + j, (byte >> j) & 1 == 1);
        }
    }
    let mut cx = Cx::new(Some(w), tweak);
    define(&mut cx);
    if let Some(t) = trace {
        assert!(cx.perm_inputs == t.perms, "the F2 witness's Keccak inputs differ from the trace");
    }
    let lay = cx.finish();
    (cx.w.take().expect("witness"), lay)
}

// ---------------------------------------------------------------------------------------------------------------
// The builder context: circuit mode (rows) or witness mode (values).
// ---------------------------------------------------------------------------------------------------------------

fn cst(v: bool) -> Lin {
    if v {
        Lin::one()
    } else {
        Lin::zero()
    }
}

fn bit(b: usize) -> Lin {
    Lin::bit(b)
}

/// Sort and cancel repeated bits.
fn norm(l: Lin) -> Lin {
    let mut bits = l.bits;
    bits.sort_unstable();
    let mut out: Vec<u32> = Vec::with_capacity(bits.len());
    for b in bits {
        if out.last() == Some(&b) {
            out.pop();
        } else {
            out.push(b);
        }
    }
    Lin { bits: out, one: l.one }
}

fn stmt_bit(byte: usize, j: usize) -> Lin {
    bit(STMT_BASE + 8 * byte + j)
}

/// A payload routed by the compaction network: data bits, its shift (LSB first) and its valid bit.
struct Item {
    data: Vec<Lin>,
    ctrl: Vec<Lin>,
    valid: Lin,
}

struct Cx<'t> {
    b: Builder,
    w: Option<Vec<u64>>,
    nrows: usize,
    tweak: &'t Tweak,
    lay: CircuitLayout,
    perm_inputs: Vec<[u64; 25]>,
    plo: prime::Layout,
}

impl<'t> Cx<'t> {
    fn new(w: Option<Vec<u64>>, tweak: &'t Tweak) -> Self {
        Cx { b: Builder::new(), w, nrows: 0, tweak, lay: CircuitLayout::default(), perm_inputs: Vec::new(), plo: prime::Layout::new() }
    }

    fn finish(&mut self) -> CircuitLayout {
        let mut lay = std::mem::take(&mut self.lay);
        lay.bits = self.b.used();
        lay.f2 = self.b.used_ranges();
        lay.rows = self.nrows;
        if self.w.is_none() {
            assert_eq!(lay.rows, self.b.circuit.rows.len());
        }
        lay
    }

    fn val(&self, l: &Lin) -> bool {
        l.eval(self.w.as_ref().expect("witness mode"))
    }

    fn set(&mut self, z: usize, v: bool) {
        if let Some(w) = self.w.as_mut() {
            f2::set(w, z, v);
        }
    }

    fn row(&mut self, a: Lin, b: Lin, c: Lin) {
        self.nrows += 1;
        if self.w.is_none() {
            self.b.row(a, b, c);
        }
    }

    /// e = 0.
    fn zero(&mut self, e: Lin) {
        self.row(Lin::one(), e, Lin::zero());
    }

    /// x = y.
    fn eq(&mut self, x: Lin, y: &Lin) {
        self.zero(x.xor(y));
    }

    /// x·y: linear if either side is constant, else a fresh bit with one row.
    fn mul(&mut self, x: &Lin, y: &Lin) -> Lin {
        if x.bits.is_empty() {
            return if x.one { y.clone() } else { Lin::zero() };
        }
        if y.bits.is_empty() {
            return if y.one { x.clone() } else { Lin::zero() };
        }
        let z = self.b.alloc(1);
        if self.w.is_some() {
            let v = self.val(x) & self.val(y);
            self.set(z, v);
        }
        self.row(x.clone(), y.clone(), bit(z));
        bit(z)
    }

    /// A form as a bit: itself if it has at most one bit, else a fresh bit with one linear row.
    fn commit(&mut self, l: Lin) -> Lin {
        let l = norm(l);
        if l.bits.len() <= 1 {
            return l;
        }
        let z = self.b.alloc(1);
        if self.w.is_some() {
            let v = self.val(&l);
            self.set(z, v);
        }
        self.eq(bit(z), &l);
        bit(z)
    }

    /// A flag: always a fresh committed bit equal to `l` (forcible in witness mode by the tweak).
    fn flag(&mut self, f: Flag, l: Lin) -> Lin {
        let z = self.b.alloc(1);
        if self.w.is_some() {
            let forced = self.tweak.force.iter().find(|(g, _)| *g == f).map(|&(_, v)| v);
            let v = forced.unwrap_or_else(|| self.val(&l));
            self.set(z, v);
        }
        self.eq(bit(z), &l);
        self.lay.flags.push((f, z));
        bit(z)
    }

    /// stay ⊕ sel·(stay ⊕ mv): `mv` if sel, else `stay`. Written into `target` if given, else a fresh bit (or a form
    /// when sel or the difference is constant).
    fn mux(&mut self, sel: &Lin, stay: &Lin, mv: &Lin, target: Option<Lin>) -> Lin {
        let d = norm(stay.clone().xor(mv));
        if d.bits.is_empty() || sel.bits.is_empty() {
            let r = if sel.bits.is_empty() {
                if sel.one {
                    mv.clone()
                } else {
                    stay.clone()
                }
            } else if d.one {
                norm(stay.clone().xor(sel))
            } else {
                stay.clone()
            };
            return self.pass(&r, target);
        }
        let res = match target {
            Some(t) => t,
            None => {
                let z = self.b.alloc(1);
                if self.w.is_some() {
                    let v = self.val(stay) ^ (self.val(sel) & self.val(&d));
                    self.set(z, v);
                }
                bit(z)
            }
        };
        self.row(sel.clone(), d, res.clone().xor(stay));
        res
    }

    /// x, or target = x.
    fn pass(&mut self, x: &Lin, target: Option<Lin>) -> Lin {
        match target {
            Some(t) => {
                self.eq(t.clone(), x);
                t
            }
            None => x.clone(),
        }
    }

    fn and_all(&mut self, ls: &[Lin]) -> Lin {
        let mut acc = Lin::one();
        for l in ls {
            acc = self.mul(&acc, l);
        }
        acc
    }

    /// [x < c] for an LSB-first x: the MSB-first prefix-equality chain e (one product per bit down to c's lowest set
    /// bit); [x < c] = ⊕_{c_i = 1} e_{i+1}·¬x_i = ⊕_{c_i = 1} (e_{i+1} ⊕ e_i), exclusive events.
    fn lt_const(&mut self, x: &[Lin], c: u64) -> Lin {
        let n = x.len();
        if c >> n != 0 {
            return Lin::one();
        }
        if c == 0 {
            return Lin::zero();
        }
        let low = c.trailing_zeros() as usize;
        let mut e = Lin::one();
        let mut lt = Lin::zero();
        for i in (low..n).rev() {
            if (c >> i) & 1 == 1 {
                let e2 = self.mul(&e, &x[i]);
                lt = lt.xor(&e).xor(&e2);
                e = e2;
            } else {
                e = self.mul(&e, &x[i].clone().not());
            }
        }
        norm(lt)
    }

    /// [x < y] for LSB-first x, y of equal width: ne_i = eq_{i+1}·(x_i ⊕ y_i) and the term ne_i·y_i at the first
    /// difference (two products per bit).
    fn lt_var(&mut self, x: &[Lin], y: &[Lin]) -> Lin {
        assert_eq!(x.len(), y.len());
        let mut eq = Lin::one();
        let mut lt = Lin::zero();
        for i in (0..x.len()).rev() {
            let d = norm(x[i].clone().xor(&y[i]));
            let ne = self.mul(&eq, &d);
            let t = self.mul(&ne, &y[i]);
            lt = lt.xor(&t);
            if i > 0 {
                eq = norm(eq.xor(&ne));
            }
        }
        norm(lt)
    }

    /// x + c0 (LSB first), sums committed; returns the sums and the carry out (if asked).
    fn increment(&mut self, x: &[Lin], c0: Lin, carry_out: bool) -> (Vec<Lin>, Lin) {
        let mut c = c0;
        let mut s = Vec::with_capacity(x.len());
        for (k, xk) in x.iter().enumerate() {
            s.push(self.commit(xk.clone().xor(&c)));
            if k + 1 < x.len() || carry_out {
                c = self.mul(xk, &c);
            } else {
                c = Lin::zero();
            }
        }
        (s, c)
    }

    /// x + cm·bit + cin over the integers (x LSB first, cm a constant): |x| + 1 output bits. The carry is
    /// maj(x, y, c) = (x ⊕ c)·(y ⊕ c) ⊕ c, one product per bit.
    fn add_cm(&mut self, x: &[Lin], bitl: &Lin, cm: u32, cin: Lin) -> Vec<Lin> {
        let mut carry = cin;
        let mut s = Vec::with_capacity(x.len() + 1);
        for (k, xk) in x.iter().enumerate() {
            if (cm >> k) & 1 == 1 {
                s.push(norm(xk.clone().xor(bitl).xor(&carry)));
                let p = self.mul(&norm(xk.clone().xor(&carry)), &norm(bitl.clone().xor(&carry)));
                carry = norm(p.xor(&carry));
            } else {
                s.push(norm(xk.clone().xor(&carry)));
                carry = self.mul(xk, &carry);
            }
        }
        assert!(cm >> x.len() == 0);
        s.push(carry);
        s
    }

    /// root·[bits = v] for v < limit (bits LSB first): a decoder tree, MSB first, one product per internal node
    /// (child0 = node·¬b, child1 = node ⊕ child0).
    fn decode(&mut self, root: Lin, bits: &[Lin], limit: usize) -> Vec<Lin> {
        let mut out = vec![Lin::zero(); limit];
        self.dec_rec(root, bits, bits.len(), 0, limit, &mut out);
        out
    }

    fn dec_rec(&mut self, node: Lin, bits: &[Lin], level: usize, lo: usize, limit: usize, out: &mut [Lin]) {
        if lo >= limit {
            return;
        }
        if level == 0 {
            out[lo] = node;
            return;
        }
        let half = 1 << (level - 1);
        let c0 = self.mul(&node, &bits[level - 1].clone().not());
        if lo + half < limit {
            let c1 = norm(node.xor(&c0));
            self.dec_rec(c1, bits, level - 1, lo + half, limit, out);
        }
        self.dec_rec(c0, bits, level - 1, lo, limit, out);
    }

    /// A word of the prime lane as bit forms.
    fn word(&self, g: Grp, n: usize) -> Vec<Lin> {
        let b = PRIME_BASE + self.plo.bit(g, n);
        (0..prime::Layout::width(g)).map(|f| bit(b + f)).collect()
    }

    fn val_word(&self, x: &[Lin]) -> u64 {
        x.iter().enumerate().fold(0, |acc, (f, l)| acc | (self.val(l) as u64) << f)
    }

    fn section<R>(&mut self, name: &'static str, f: impl FnOnce(&mut Self) -> R) -> R {
        let s = self.nrows;
        let r = f(self);
        self.lay.sections.push((name, s..self.nrows));
        r
    }

    // -----------------------------------------------------------------------------------------------------------
    // Keccak.
    // -----------------------------------------------------------------------------------------------------------

    /// Keccak-f[1600] on an input state given as 1600 forms (bit z of lane x + 5y at 64·(x + 5y) + z): takes the next
    /// GKR slot k, constrains its input bits to the forms (and its padding g ≥ 1600, input and output, to 0) and
    /// returns the first bit of its output slot. out = Keccak-f(in) is the GKR's (`keccak_gkr`), not a row here.
    fn perm(&mut self, input: &[Lin]) -> usize {
        assert_eq!(input.len(), STATE_BITS);
        let k = self.lay.keccak_in.len();
        assert!(k < 1 << PERMS_LOG, "more permutations than GKR slots");
        let (ib, ob) = (KECCAK_IN_BASE + (k << STATE_LOG), KECCAK_OUT_BASE + (k << STATE_LOG));
        let r0 = self.nrows;
        if let Some(w) = self.w.as_mut() {
            let mut st = [0u64; 25];
            for (i, l) in input.iter().enumerate() {
                if l.eval(w) {
                    st[i / 64] |= 1 << (i % 64);
                }
            }
            self.perm_inputs.push(st);
            w[ib / 64..ib / 64 + 25].copy_from_slice(&st);
            f1600(&mut st);
            w[ob / 64..ob / 64 + 25].copy_from_slice(&st);
        }
        for (g, l) in input.iter().enumerate() {
            self.eq(bit(ib + g), l);
        }
        for g in STATE_BITS..1 << STATE_LOG {
            self.zero(bit(ib + g));
            self.zero(bit(ob + g));
        }
        self.lay.keccak_in.push(ib);
        self.lay.keccak_out.push(ob);
        self.lay.keccak_rows.push(r0..self.nrows);
        ob
    }

    /// The unused GKR slots: input 0 (rows), output Keccak-f(0) (witness only; the GKR proves it).
    fn unused_slots(&mut self) {
        let mut z = [0u64; 25];
        f1600(&mut z);
        // The instances' unused slots (below KECCAK_COVER): zero input, Keccak-f(0) output, proved by the GKR. The slots
        // above hold zeros in both regions, proved by the zero claims (V16), with no rows.
        for k in self.lay.keccak_in.len()..super::keccak_gkr::KECCAK_COVER {
            let (ib, ob) = (KECCAK_IN_BASE + (k << STATE_LOG), KECCAK_OUT_BASE + (k << STATE_LOG));
            if let Some(w) = self.w.as_mut() {
                w[ob / 64..ob / 64 + 25].copy_from_slice(&z);
            }
            for g in 0..1 << STATE_LOG {
                self.zero(bit(ib + g));
            }
        }
    }

    /// SHAKE with the given rate (bytes) on a message of bit forms (whole bytes), `nperms` permutations. Returns the
    /// first bit of each permutation's output state.
    fn sponge(&mut self, rate: usize, msg: &[Lin], nperms: usize) -> Vec<usize> {
        assert_eq!(msg.len() % 8, 0);
        let len = msg.len() / 8;
        let blocks = len / rate + 1;
        assert!(blocks <= nperms);
        let mut padded: Vec<Lin> = msg.to_vec();
        padded.resize(blocks * rate * 8, Lin::zero());
        for j in 0..8 {
            if (0x1f >> j) & 1 == 1 {
                let i = 8 * len + j;
                padded[i] = padded[i].clone().not();
            }
        }
        let last = 8 * (blocks * rate - 1) + 7;
        padded[last] = padded[last].clone().not();
        let mut st: Vec<Lin> = vec![Lin::zero(); 1600];
        let mut outs = Vec::with_capacity(nperms);
        for p in 0..nperms {
            if p < blocks {
                for k in 0..8 * rate {
                    st[k] = norm(st[k].clone().xor(&padded[8 * rate * p + k]));
                }
            }
            let ob = self.perm(&st);
            outs.push(ob);
            st = (0..1600).map(|i| bit(ob + i)).collect();
        }
        outs
    }

    // -----------------------------------------------------------------------------------------------------------
    // The compaction network.
    // -----------------------------------------------------------------------------------------------------------

    /// Moves every valid item n to position n − shift_n (shifts non-decreasing among valid items and at most n), by
    /// stages shifting by 2^k when bit k of the item's shift is set, LSB first; no two valid items ever meet. Returns
    /// the data and valid bits of positions [0, n_out). If `targets` is given, the last stage writes the data into
    /// them.
    fn compact(&mut self, mut cur: Vec<Item>, n_out: usize, targets: Option<&[Vec<Lin>]>) -> (Vec<Vec<Lin>>, Vec<Lin>) {
        let s = cur[0].ctrl.len();
        let n = cur.len();
        let mut sizes = vec![0; s + 1];
        sizes[s] = n_out;
        for k in (0..s).rev() {
            sizes[k] = n.min(sizes[k + 1] + (1 << k));
        }
        cur.truncate(sizes[0]);
        for k in 0..s {
            let last = k + 1 == s;
            let mv: Vec<Lin> = (0..cur.len()).map(|j| self.mul(&cur[j].valid, &cur[j].ctrl[k])).collect();
            let mut next = Vec::with_capacity(sizes[k + 1]);
            for i in 0..sizes[k + 1] {
                let src = i + (1 << k);
                let has = src < cur.len();
                let mut data = Vec::with_capacity(cur[i].data.len());
                for f in 0..cur[i].data.len() {
                    let tgt = if last { targets.map(|t| t[i][f].clone()) } else { None };
                    let x = if has { self.mux(&mv[src], &cur[i].data[f], &cur[src].data[f], tgt) } else { self.pass(&cur[i].data[f], tgt) };
                    data.push(x);
                }
                let mut ctrl = vec![Lin::zero(); s];
                for t in k + 1..s {
                    ctrl[t] = if has { self.mux(&mv[src], &cur[i].ctrl[t], &cur[src].ctrl[t], None) } else { cur[i].ctrl[t].clone() };
                }
                let mut v = cur[i].valid.clone().xor(&mv[i]);
                if has {
                    v = v.xor(&mv[src]);
                }
                let valid = self.commit(v);
                next.push(Item { data, ctrl, valid });
            }
            cur = next;
        }
        let data = cur.iter().map(|it| it.data.clone()).collect();
        (data, cur.into_iter().map(|it| it.valid).collect())
    }

    // -----------------------------------------------------------------------------------------------------------
    // The sections.
    // -----------------------------------------------------------------------------------------------------------

    fn bind(&mut self) {
        for x in 0..L * N {
            let b = PRIME_BASE + self.plo.bit(Grp::Ze, x);
            for f in 0..Z_BITS {
                let s = STMT_BASE + 8 * STMT_SIG + 8 * CTILDE_BYTES + Z_BITS * x + f;
                self.eq(bit(b + f), &bit(s));
            }
        }
        for x in 0..K * N {
            let b = PRIME_BASE + self.plo.bit(Grp::T1, x);
            for f in 0..10 {
                let s = STMT_BASE + 8 * STMT_PK + 8 * 32 + 10 * x + f;
                self.eq(bit(b + f), &bit(s));
            }
        }
    }

    /// target = x·y (a row x·y = target, or the linear row target = x·y when a factor is constant).
    fn mul_into(&mut self, x: &Lin, y: &Lin, target: usize) {
        if x.bits.is_empty() || y.bits.is_empty() {
            let v = if x.bits.is_empty() { if x.one { y.clone() } else { Lin::zero() } } else if y.one { x.clone() } else { Lin::zero() };
            if self.w.is_some() {
                let b = self.val(&v);
                self.set(target, b);
            }
            self.eq(bit(target), &v);
            return;
        }
        if self.w.is_some() {
            let b = self.val(x) & self.val(y);
            self.set(target, b);
        }
        self.row(x.clone(), y.clone(), bit(target));
    }

    /// x + c0 for a 9-bit count x (LSB first) that never overflows: the sum bits, the low 8 written into `targets`
    /// (each row target = x_k ⊕ c) when given, else committed; one product per carry.
    fn count_step(&mut self, x: &[Lin], c0: Lin, targets: Option<[usize; 8]>) -> Vec<Lin> {
        let mut c = c0;
        let mut out = Vec::with_capacity(9);
        for (k, xk) in x.iter().enumerate() {
            let sum = norm(xk.clone().xor(&c));
            let s = match targets {
                Some(t) if k < 8 => {
                    let tb = t[k];
                    if self.w.is_some() {
                        let v = self.val(&sum);
                        self.set(tb, v);
                    }
                    self.eq(bit(tb), &sum);
                    bit(tb)
                }
                _ => self.commit(sum),
            };
            out.push(s);
            if k + 1 < x.len() {
                c = self.mul(xk, &c);
            }
        }
        out
    }

    /// One ExpandA entry Â[r][s] (V14.3); returns its ok bit. Sample n of the entry is t = 280·e + n, e = r·L + s:
    /// acc(t) = [sample < q] by the comparator, the count A(t) of accepted samples before n in the rank block (A = 0
    /// at n = 0, A(t + 1) = A(t) + acc(t)), a(t) = acc(t)·¬A₈(t) in the accepted column, and ok = bit 8 of the final
    /// count ([at least 256 accepted]; the count is at most 280 < 512). Â itself is the filter's (`expand_filter`):
    /// these rows only define the columns its identity reads.
    fn expand_entry(&mut self, r: usize, s: usize) -> Lin {
        use super::f2::{ACC_BASE, RANK_BASE, SAMPLES_LOG, SAMPLES_PER_ENTRY};
        let mut msg: Vec<Lin> = (0..256).map(|k| stmt_bit(STMT_PK + k / 8, k % 8)).collect();
        for byte in [s as u8, r as u8] {
            for j in 0..8 {
                msg.push(cst((byte >> j) & 1 == 1));
            }
        }
        let outs = self.sponge(168, &msg, EXPANDA_BLOCKS);
        let per = 168 / 3;
        let ns = SAMPLES_PER_ENTRY;
        debug_assert_eq!(ns, EXPANDA_BLOCKS * per);
        let e = r * L + s;
        let rank = |t: usize| -> [usize; 8] { std::array::from_fn(|i| RANK_BASE + (i << SAMPLES_LOG) + t) };
        // A(280e) = 0.
        let t0 = e * ns;
        for tb in rank(t0) {
            self.zero(bit(tb));
        }
        let mut cnt: Vec<Lin> = rank(t0).iter().map(|&tb| bit(tb)).chain([Lin::zero()]).collect();
        for n in 0..ns {
            let t = t0 + n;
            let ob = outs[n / per] + 24 * (n % per);
            let data: Vec<Lin> = (0..23).map(|f| bit(ob + f)).collect();
            let acc = self.lt_const(&data, Q as u64);
            self.mul_into(&acc, &cnt[8].clone().not(), ACC_BASE + t);
            let targets = if n + 1 < ns { Some(rank(t + 1)) } else { None };
            cnt = self.count_step(&cnt, acc, targets);
        }
        cnt[8].clone()
    }

    fn expand_a(&mut self) -> Lin {
        use super::f2::{ACC_BASE, RANK_BASE, SAMPLES, SAMPLES_LOG};
        let mut oks = Vec::with_capacity(K * L);
        for r in 0..K {
            for s in 0..L {
                oks.push(self.expand_entry(r, s));
            }
        }
        // The filter columns' padding t ≥ 280·K·L is zero.
        for t in SAMPLES..1 << SAMPLES_LOG {
            self.zero(bit(ACC_BASE + t));
            for i in 0..8 {
                self.zero(bit(RANK_BASE + (i << SAMPLES_LOG) + t));
            }
        }
        let all = self.and_all(&oks);
        self.flag(Flag::ExpA, all)
    }

    /// The prime lane's c⁺ (c = 0) or c⁻ (c = 1) bit at position m.
    fn cbit(&self, c: usize, m: usize) -> Lin {
        bit(PRIME_BASE + self.plo.bit(if c == 0 { Grp::Cp } else { Grp::Cn }, m))
    }

    fn ball(&mut self) -> Lin {
        let msg: Vec<Lin> = (0..8 * CTILDE_BYTES).map(|k| stmt_bit(STMT_SIG + k / 8, k % 8)).collect();
        let outs = self.sponge(136, &msg, BALL_BLOCKS);
        let sbit = |k: usize| bit(outs[k / 1088] + k % 1088);
        let nb = BALL_BLOCKS * 136 - 8;
        let mut thr: Vec<Lin> = (0..9).map(|j| cst(((N - TAU) >> j) & 1 == 1)).collect();
        let mut skip: Vec<Lin> = vec![Lin::zero(); 8];
        let mut items = Vec::with_capacity(nb);
        for p in 0..nb {
            let byte: Vec<Lin> = (0..8).map(|j| sbit(8 * (8 + p) + j)).collect();
            let done = thr[8].clone();
            let above = self.lt_var(&thr[..8], &byte);
            let take = self.mul(&above.not(), &done.not());
            let (t2, _) = self.increment(&thr, take.clone(), false);
            let (k2, _) = self.increment(&skip, take.clone().not(), false);
            items.push(Item { data: byte, ctrl: std::mem::replace(&mut skip, k2), valid: take });
            thr = t2;
        }
        let ok = self.flag(Flag::Ball, thr[8].clone());
        let (js, valid) = self.compact(items, TAU, None);
        for v in valid {
            self.row(ok.clone(), v.not(), Lin::zero());
        }
        // The swaps: S_0 = 0; S_{t+1}[m] = sgn if j_t = m (m < i_t), else S_t[m]; S_{t+1}[i_t] = sgn ⊕ Σ_m Δ_m.
        let mut st: Vec<[Lin; 2]> = vec![[Lin::zero(), Lin::zero()]; N];
        for (t, j) in js.iter().enumerate() {
            let it = N - TAU + t;
            let last = t + 1 == TAU;
            let leaves = self.decode(Lin::one(), j, it);
            let sg = sbit(t);
            let sgn = [sg.clone().not(), sg];
            let mut sum = [Lin::zero(), Lin::zero()];
            for m in 0..it {
                for c in 0..2 {
                    let tgt = if last { Some(self.cbit(c, m)) } else { None };
                    let old = st[m][c].clone();
                    let new = self.mux(&leaves[m], &old, &sgn[c], tgt);
                    sum[c] = sum[c].clone().xor(&new).xor(&old);
                    st[m][c] = new;
                }
            }
            for c in 0..2 {
                let v = norm(sgn[c].clone().xor(&sum[c]));
                st[it][c] = if last {
                    let tg = self.cbit(c, it);
                    self.eq(tg.clone(), &v);
                    tg
                } else {
                    self.commit(v)
                };
            }
        }
        ok
    }

    /// hok and the gated hint bits h[i·256 + m].
    fn hint(&mut self) -> (Lin, Vec<Lin>) {
        let hb = STMT_SIG + CTILDE_BYTES + L * Z_POLY_BYTES;
        let byte = |i: usize| -> Vec<Lin> { (0..8).map(|j| stmt_bit(hb + i, j)).collect() };
        let y: Vec<Vec<Lin>> = (0..OMEGA).map(byte).collect();
        let cnt: Vec<Vec<Lin>> = (0..K).map(|i| byte(OMEGA + i)).collect();
        let mut conds = Vec::new();
        for c in &cnt {
            conds.push(self.lt_const(c, OMEGA as u64 + 1));
        }
        for i in 1..K {
            conds.push(self.lt_var(&cnt[i], &cnt[i - 1]).not());
        }
        // lt[i][t] = [t < cnt_i]; act(t, i) = [cnt_{i−1} ≤ t < cnt_i] under monotone counts (else hok = 0).
        let lt: Vec<Vec<Lin>> = (0..K).map(|i| (0..OMEGA).map(|t| self.lt_const(&cnt[i], t as u64 + 1).not()).collect()).collect();
        let act = |i: usize, t: usize| if i == 0 { lt[0][t].clone() } else { norm(lt[i][t].clone().xor(&lt[i - 1][t])) };
        for t in 1..OMEGA {
            let mut same = Lin::zero();
            for i in 0..K {
                let p = self.mul(&act(i, t), &act(i, t - 1));
                same = same.xor(&p);
            }
            let inc = self.lt_var(&y[t - 1], &y[t]);
            let bad = self.mul(&same, &inc.not());
            conds.push(bad.not());
        }
        for (t, yt) in y.iter().enumerate() {
            let zs: Vec<Lin> = yt.iter().map(|b| b.clone().not()).collect();
            let allz = self.and_all(&zs);
            let bad = self.mul(&lt[K - 1][t].clone().not(), &allz.not());
            conds.push(bad.not());
        }
        let all = self.and_all(&conds);
        let hok = self.flag(Flag::Hok, all);
        let mut h = vec![Lin::zero(); K * N];
        for (t, yt) in y.iter().enumerate() {
            let g = self.mul(&hok, &lt[K - 1][t]);
            let mut roots = Vec::with_capacity(K);
            let mut rest = g.clone();
            for i in 0..K - 1 {
                let n = self.mul(&g, &act(i, t));
                rest = rest.xor(&n);
                roots.push(n);
            }
            roots.push(norm(rest));
            for (i, root) in roots.into_iter().enumerate() {
                let leaves = self.decode(root, yt, N);
                for (m, l) in leaves.into_iter().enumerate() {
                    let hx = &mut h[i * N + m];
                    *hx = std::mem::take(hx).xor(&l);
                }
            }
        }
        let h = h.into_iter().map(|l| self.commit(l)).collect();
        (hok, h)
    }

    fn norm_check(&mut self) -> Lin {
        let mut conds = Vec::with_capacity(2 * L * N);
        for x in 0..L * N {
            let e = self.word(Grp::Ze, x);
            conds.push(self.lt_const(&e, BETA as u64 + 1).not());
            conds.push(self.lt_const(&e, (2 * GAMMA1 - BETA) as u64));
        }
        let all = self.and_all(&conds);
        self.flag(Flag::Zok, all)
    }

    /// The ranges, pos and UseHint; returns w1′ (W1_BITS bits) per coefficient.
    fn decompose(&mut self, h: &[Lin]) -> Vec<Vec<Lin>> {
        let mut out = Vec::with_capacity(K * N);
        for (x, hx) in h.iter().enumerate() {
            let w = self.word(Grp::W, x);
            let u = self.word(Grp::U, x);
            let r0 = self.word(Grp::R0, x);
            let l = self.lt_const(&w, Q as u64);
            self.zero(l.not());
            let l = self.lt_const(&r0, 2 * GAMMA2 as u64);
            self.zero(l.not());
            let l = self.lt_const(&u, W1_MOD as u64 + 1);
            self.zero(l.not());
            let pos = self.lt_const(&r0, GAMMA2 as u64).not();
            let hp = self.mul(hx, &pos);
            let hn = norm(hx.clone().xor(&hp));
            let base = self.b.alloc(W1_BITS + 2);
            if self.w.is_some() {
                let cand = self.val_word(&u) as i64 + self.val(&hp) as i64 - self.val(&hn) as i64;
                let honest = (cand.rem_euclid(W1_MOD as i64) as u32, cand >= W1_MOD as i64, cand < 0);
                let (w1, a, b) = match self.tweak.w1 {
                    Some((tx, w1, a, b)) if tx == x => (w1, a, b),
                    _ => honest,
                };
                for f in 0..W1_BITS {
                    self.set(base + f, (w1 >> f) & 1 == 1);
                }
                self.set(base + W1_BITS, a);
                self.set(base + W1_BITS + 1, b);
            }
            let w1: Vec<Lin> = (0..W1_BITS).map(|f| bit(base + f)).collect();
            let l = self.lt_const(&w1, W1_MOD as u64);
            self.zero(l.not());
            // Both sides of w1′ + M·a + h·¬pos = u + M·b + h·pos at u's width, so the sums have equal length and every
            // bit is equated (ML-DSA-87: w1′ has 4 bits, u 5, and M = 16 needs the fifth).
            let mut w1x = w1.clone();
            w1x.resize(u.len(), Lin::zero());
            let s1 = self.add_cm(&w1x, &bit(base + W1_BITS), W1_MOD, hn);
            let s2 = self.add_cm(&u, &bit(base + W1_BITS + 1), W1_MOD, hp);
            assert_eq!(s1.len(), s2.len());
            for (a, b) in s1.into_iter().zip(&s2) {
                self.eq(a, b);
            }
            self.lay.w1p.push(base);
            out.push(w1);
        }
        out
    }

    fn challenge(&mut self, w1: &[Vec<Lin>]) -> Lin {
        let mut msg: Vec<Lin> = (0..512).map(|k| stmt_bit(STMT_MU + k / 8, k % 8)).collect();
        for c in w1 {
            msg.extend(c.iter().cloned());
        }
        assert_eq!(msg.len() / 8 / 136 + 1, CHALLENGE_BLOCKS);
        let outs = self.sponge(136, &msg, CHALLENGE_BLOCKS);
        let last = outs[CHALLENGE_BLOCKS - 1];
        let same: Vec<Lin> = (0..8 * CTILDE_BYTES).map(|k| bit(last + k).xor(&stmt_bit(STMT_SIG + k / 8, k % 8)).not()).collect();
        let all = self.and_all(&same);
        self.flag(Flag::Eq, all)
    }

    /// tr = SHAKE256(pk, 64) (V15): the flag that the record's tr is the hash of its pk. A flag, so that every record
    /// keeps a verdict (an all-zero slot's tr is not SHAKE256(0…)).
    fn tr(&mut self) -> Lin {
        let msg: Vec<Lin> = (0..8 * PK_BYTES).map(|k| stmt_bit(STMT_PK + k / 8, k % 8)).collect();
        let outs = self.sponge(136, &msg, TR_BLOCKS);
        let last = outs[TR_BLOCKS - 1];
        let same: Vec<Lin> = (0..512).map(|k| bit(last + k).xor(&stmt_bit(STMT_TR + k / 8, k % 8)).not()).collect();
        let all = self.and_all(&same);
        self.flag(Flag::Tr, all)
    }

    /// The fixed-length variant (V17): the flag that μ = SHAKE256(tr ‖ 0x00 ‖ 0x00 ‖ M, 64), from the record's tr, μ and
    /// M. With the tr flag it binds σ to M itself.
    fn message(&mut self) -> Lin {
        let mut msg: Vec<Lin> = (0..512).map(|k| stmt_bit(STMT_TR + k / 8, k % 8)).collect();
        msg.extend((0..16).map(|_| Lin::zero()));
        msg.extend((0..8 * MSG_BYTES).map(|k| stmt_bit(STMT_MSG + k / 8, k % 8)));
        let outs = self.sponge(136, &msg, MSG_BLOCKS);
        let last = outs[outs.len() - 1];
        let same: Vec<Lin> = (0..512).map(|k| bit(last + k).xor(&stmt_bit(STMT_MU + k / 8, k % 8)).not()).collect();
        let all = self.and_all(&same);
        self.flag(Flag::Msg, all)
    }
}

fn define(cx: &mut Cx) {
    cx.section("bind", |cx| cx.bind());
    let expa = cx.section("expand_a", |cx| cx.expand_a());
    let ball = cx.section("ball", |cx| cx.ball());
    let (hok, h) = cx.section("hint", |cx| cx.hint());
    let zok = cx.section("norm", |cx| cx.norm_check());
    let w1 = cx.section("decompose", |cx| cx.decompose(&h));
    let eq = cx.section("challenge", |cx| cx.challenge(&w1));
    let tr = cx.section("tr", |cx| cx.tr());
    let msg = if MSG_BYTES != 0 { cx.section("message", |cx| cx.message()) } else { Lin::one() };
    cx.section("out", |cx| {
        let all = cx.and_all(&[hok, zok, eq, expa, ball, tr, msg]);
        let out = cx.flag(Flag::Out, all);
        cx.eq(out, &stmt_bit(STMT_OUT, 0));
        for j in 1..8 {
            cx.zero(stmt_bit(STMT_OUT, j));
        }
        // The rest of the statement region is zero (V12.1): in linked mode it is T's record tail, which the identity
        // makes equal to W's, so a record with a nonzero tail has no satisfying W, as the spec says.
        for byte in STMT_BYTES..1 << (STMT_LOG - 3) {
            for j in 0..8 {
                cx.zero(stmt_bit(byte, j));
            }
        }
    });
    assert_eq!(cx.lay.keccak_in.len(), USED_PERMS);
    cx.section("keccak_slots", |cx| cx.unused_slots());
}

#[cfg(test)]
#[path = "circuit/tests.rs"]
mod tests;
