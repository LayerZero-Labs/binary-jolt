//! The Routers' public 0/1 tensors R(o, h, m, x) (output bit o, kind h, middle variable m: the shift
//! amount s or the offset a, source bit x): their supports, the verifier's evaluations of R~ and the
//! prover's contraction of R(r_o, .).

use crate::field::eq::{eq_table, Acc};
use crate::protocol::{zero, K};
use jolt_algebra::Accumulator;

/// Shift kinds: the universal SLL64 SRL64 SRA64 SLLW SRLW SRAW, then 6 = ROTR and 7 = ROTRW/REV8W (J11.4).
pub const SHIFT_KINDS_JOLT: usize = 8;
/// Kind 6 (ROTR).
pub const ROTR: usize = 6;
/// Kind 7 (ROTRW for s < 32, REV8W for s >= 32).
pub const ROTRW_REV8W: usize = 7;
/// The amount at which kind 7 is REV8W (J12.3; any s >= 32 is).
pub const REV8W_AMOUNT: u64 = 32;

/// rx for one cycle: the XOR over the set bits of `q_kind` of each kind's route of `x` by s = b & 63, i.e.
/// rx_o = XOR_h q_h · x[shift_source(o, h, s)]. For kinds 0..6 it equals `route::shift_route`; the Jolt executor uses it
/// for ROTR, ROTRW and REV8W rows.
pub fn shift_apply(q_kind: u8, b: u64, x: u64) -> u64 {
    let s = (b & 63) as usize;
    let mut y = 0u64;
    let mut q = q_kind;
    while q != 0 {
        let h = q.trailing_zeros() as usize;
        for o in 0..64 {
            if let Some(i) = shift_source(o, h, s) {
                y ^= ((x >> i) & 1) << o;
            }
        }
        q &= q - 1;
    }
    y
}

/// Load kinds LB LH LW LD LBU LHU LWU (3 kind bits; 7 is padding).
pub const LOAD_KINDS: usize = 7;
/// Store kinds SB SH SW SD (2 kind bits).
pub const STORE_KINDS: usize = 4;

/// R_sh(o, h, s, i) = 1 exactly at i = shift_source(o, h, s): for h < 6 the universal shifts (onecycle_router.source),
/// R_sh(o, 6, s, i) = [i = (o + s) mod 64], R_sh(o, 7, s, i) = [o < 32]·[i = (o + s) mod 32] for s < 32 and
/// [i = 32·floor(o/32) + 8·(3 - floor((o mod 32)/8)) + o mod 8] for s >= 32 (J11.4 item 2).
pub fn shift_source(o: usize, h: usize, s: usize) -> Option<usize> {
    match h {
        ROTR => return Some((o + s) % 64),
        ROTRW_REV8W if s < 32 => return (o < 32).then_some((o + s) % 32),
        ROTRW_REV8W => return Some(32 * (o / 32) + 8 * (3 - (o % 32) / 8) + o % 8),
        h if h >= SHIFT_KINDS_JOLT => return None,
        _ => {}
    }
    let width = if h < 3 { 64 } else { 32 };
    let a = s % width;
    let out = if h < 3 { o } else { o.min(31) };
    match h % 3 {
        0 => (out >= a).then(|| out - a),
        1 => (out + a < width).then_some(out + a),
        _ => Some((out + a).min(width - 1)),
    }
}

/// R_ld(o, x, h, a) = 1 exactly at x = load_source(o, h, a) (datapath.load_sources): bit o < w
/// reads 8a + o, LB/LH/LW fill o >= w from 8a + w - 1, and sources >= 64 are absent.
pub fn load_source(o: usize, h: usize, a: usize) -> Option<usize> {
    const BYTES: [usize; LOAD_KINDS] = [1, 2, 4, 8, 1, 2, 4];
    if h >= LOAD_KINDS {
        return None;
    }
    let (w, base) = (8 * BYTES[h], 8 * a);
    let x = if o < w {
        base + o
    } else if h < 3 {
        base + w - 1
    } else {
        return None;
    };
    (x < 64).then_some(x)
}

/// R_st(o, x, h, a) = 1 exactly at x = o (old word) and x = 64 + o - 8a (store source) for o in
/// the window [8a, min(8a + w, 64)) (datapath.store_sources).
pub fn store_sources(o: usize, h: usize, a: usize) -> Option<[usize; 2]> {
    const BYTES: [usize; STORE_KINDS] = [1, 2, 4, 8];
    let (lo, w) = (8 * a, 8 * BYTES[h]);
    (lo <= o && o < (lo + w).min(64)).then(|| [o, 64 + o - lo])
}

/// A Router tensor: `sources(o, h, m)` lists the x with R(o, h, m, x) = 1, for h < `kinds` and
/// m < `mids`. The small variables bind h first, then m before x (`x_last`) or x before m.
pub(super) struct Tensor {
    kinds: usize,
    mids: usize,
    /// Variables of (h, m, x).
    pub vars: [usize; 3],
    x_last: bool,
    sources: fn(usize, usize, usize) -> [Option<usize>; 2],
}

/// R_sh(o, h, s, i); small variables (h, s, i).
pub(super) const SHIFT: Tensor = Tensor {
    kinds: SHIFT_KINDS_JOLT,
    mids: 64,
    vars: [3, 6, 6],
    x_last: true,
    sources: |o, h, s| [shift_source(o, h, s), None],
};

/// R_ld(o, x, h, a); small variables (h, x, a).
pub(super) const LOAD: Tensor = Tensor {
    kinds: LOAD_KINDS,
    mids: 8,
    vars: [3, 3, 6],
    x_last: false,
    sources: |o, h, a| [load_source(o, h, a), None],
};

/// R_st(o, x, h, a), x < 128 (x_6 = 0: old word, x_6 = 1: store source); small variables (h, x, a).
pub(super) const STORE: Tensor = Tensor {
    kinds: STORE_KINDS,
    mids: 8,
    vars: [2, 3, 7],
    x_last: false,
    sources: |o, h, a| match store_sources(o, h, a) {
        Some([old, src]) => [Some(old), Some(src)],
        None => [None, None],
    },
};

impl Tensor {
    /// The small variables.
    pub fn small_vars(&self) -> usize {
        self.vars.iter().sum()
    }

    /// The binding-order index of (h, m, x).
    #[inline]
    pub fn index(&self, h: usize, m: usize, x: usize) -> usize {
        let [vh, vm, vx] = self.vars;
        if self.x_last {
            h | m << vh | x << (vh + vm)
        } else {
            h | x << vh | m << (vh + vx)
        }
    }

    /// The small point's (eta, mu, xi) parts: the coordinates of h, m and x.
    pub fn split<'a>(&self, small: &'a [K]) -> (&'a [K], &'a [K], &'a [K]) {
        let [vh, vm, vx] = self.vars;
        assert_eq!(small.len(), vh + vm + vx, "Router small point");
        let (eta, rest) = small.split_at(vh);
        if self.x_last {
            let (mu, xi) = rest.split_at(vm);
            (eta, mu, xi)
        } else {
            let (xi, mu) = rest.split_at(vx);
            (eta, mu, xi)
        }
    }

    fn support(&self, mut f: impl FnMut(usize, usize, usize, usize)) {
        for h in 0..self.kinds {
            for m in 0..self.mids {
                for o in 0..64 {
                    for x in (self.sources)(o, h, m).into_iter().flatten() {
                        f(o, h, m, x);
                    }
                }
            }
        }
    }

    /// Verifier: R~(r_o, eta, mu, xi) in O(|support|), summed per kind and middle value.
    pub fn mle(&self, r_o: &[K], eta: &[K], mu: &[K], xi: &[K]) -> K {
        assert_eq!((r_o.len(), [eta.len(), mu.len(), xi.len()]), (6, self.vars), "Router tensor point arity");
        let (eo, eh, em, ex) = (eq_table(r_o), eq_table(eta), eq_table(mu), eq_table(xi));
        let mut total = Acc::default();
        for (h, &e_h) in eh.iter().enumerate().take(self.kinds) {
            let mut by_kind = Acc::default();
            for (m, &e_m) in em.iter().enumerate().take(self.mids) {
                let mut inner = Acc::default();
                for (o, &e_o) in eo.iter().enumerate() {
                    for x in (self.sources)(o, h, m).into_iter().flatten() {
                        inner.fmadd(e_o, ex[x]);
                    }
                }
                by_kind.fmadd(e_m, inner.reduce());
            }
            total.fmadd(e_h, by_kind.reduce());
        }
        total.reduce()
    }

    /// Prover: R(r_o, .) contracted over o as a dense table in binding order (low variable first).
    pub fn contract(&self, r_o: &[K]) -> Vec<K> {
        let eo = eq_table(r_o);
        let mut t = vec![zero(); 1 << self.small_vars()];
        self.support(|o, h, m, x| t[self.index(h, m, x)] += eo[o]);
        t
    }
}

/// Verifier: R~_sh(r_o, eta, sigma, iota).
pub fn shift_mle(r_o: &[K], eta: &[K], sigma: &[K], iota: &[K]) -> K {
    SHIFT.mle(r_o, eta, sigma, iota)
}

/// Verifier: R~_ld(r_o, xi, eta, alpha).
pub fn load_mle(r_o: &[K], xi: &[K], eta: &[K], alpha: &[K]) -> K {
    LOAD.mle(r_o, eta, alpha, xi)
}

/// Verifier: R~_st(r_o, xi, eta, alpha); xi has 7 coordinates (x_6 = 0: old word, x_6 = 1: store source).
pub fn store_mle(r_o: &[K], xi: &[K], eta: &[K], alpha: &[K]) -> K {
    STORE.mle(r_o, eta, alpha, xi)
}
