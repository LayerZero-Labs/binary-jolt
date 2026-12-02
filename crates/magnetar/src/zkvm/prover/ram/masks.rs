//! The region masks F_ld and F_st of J6.3 as unions of intervals of window indices, and their
//! multilinear extensions (LT_c, including the prefix form at partly bound points for the sparse kernel's
//! untouched siblings, J6.5).

use super::window::Window;
use crate::protocol::{one, zero, K};

/// Sorted disjoint half-open intervals [a, b) of window indices.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Mask(pub Vec<(u64, u64)>);

/// F_ld and F_st for a window and the statement's panic bit p.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Masks {
    pub ld: Mask,
    pub st: Mask,
}

impl super::super::exec::Regions for Masks {
    fn load_forbidden(&self, k: u64) -> bool {
        self.ld.contains(k)
    }
    fn store_forbidden(&self, k: u64) -> bool {
        self.st.contains(k)
    }
}

impl Masks {
    /// J6.3: F_ld = [k_pan, k_ram) ∪ [k_h, 2^L) and F_st = [0, k_out) ∪ P_p ∪ [k_ioend, k_ram) ∪ [k_t0, k_t1) ∪
    /// [k_c0, k_c1) ∪ [k_h, 2^L), P_p = {k_pan} iff p = 0, each clipped to [0, 2^L), sorted and merged.
    pub fn new(w: &Window, panic: bool) -> Masks {
        let top = w.words();
        let ld = [(w.k_pan, w.k_ram), (w.k_h, top)];
        let pan = if panic { (0, 0) } else { (w.k_pan, w.k_pan + 1) };
        let st = [(0, w.k_out), pan, (w.k_ioend, w.k_ram), (w.k_t0, w.k_t1), (w.k_c0, w.k_c1), (w.k_h, top)];
        Masks { ld: Mask::merged(&ld, top), st: Mask::merged(&st, top) }
    }
}

impl Mask {
    /// F~(r) for r in K^L (variables low first), O(L·m). The intervals lie in [0, 2^L).
    pub fn mle(&self, r: &[K]) -> K {
        self.bound(r).at(0)
    }

    /// The prefix form (J6.5): F~(r ‖ h) for the low coordinates bound at r and the free ones h (an integer
    /// below 2^(L - len(r)), low bit first). [a, b) has the MLE LT_b + LT_a, and LT_c(r ‖ h) = [h < c_hi] +
    /// [h = c_hi] LT_{c_lo}(r) with c_hi = c >> len(r) and c_lo = c mod 2^len(r): the high part decides unless it is
    /// equal (also for c = 2^L, where LT_c = 1). O(len(r)·m) here, then O(m) per h.
    pub fn bound(&self, r: &[K]) -> BoundMask {
        let j = r.len();
        assert!(j < 64, "at most 63 bound coordinates");
        let cuts = self.0.iter().flat_map(|&(a, b)| [a, b]).map(|c| (c >> j, lt_int(r, c & ((1 << j) - 1)))).collect();
        BoundMask { cuts }
    }
}

/// A mask with its low coordinates bound ([`Mask::bound`]): per interval end c, (c_hi, LT_{c_lo}(r)).
pub struct BoundMask {
    cuts: Vec<(u64, K)>,
}

impl BoundMask {
    /// F~(r ‖ h).
    pub fn at(&self, h: u64) -> K {
        self.cuts.iter().fold(zero(), |acc, &(c_hi, lt)| {
            acc + if h < c_hi {
                one()
            } else if h == c_hi {
                lt
            } else {
                zero()
            }
        })
    }
}

impl crate::subprotocols::twist::ram::PartialMle for Mask {
    fn bind(&self, r: &[K]) -> Box<dyn Fn(u64) -> K + Sync + '_> {
        let b = self.bound(r);
        Box::new(move |h| b.at(h))
    }
}

/// LT(r, c) for an integer c below 2^len(r): the sum over the bits i with c_i = 1 of (1 + r_i) prod_{i < i' <
/// len(r)} eq(r_i', c_i'), from the top bit down. O(len(r)).
fn lt_int(r: &[K], c: u64) -> K {
    let (mut acc, mut eq) = (zero(), one());
    for (i, &ri) in r.iter().enumerate().rev() {
        if c >> i & 1 == 1 {
            acc += (one() + ri) * eq;
            eq *= ri;
        } else {
            eq *= one() + ri;
        }
    }
    acc
}

impl Mask {
    /// Intervals clipped to [0, top), empty ones dropped, sorted and merged (touching ones too).
    pub fn merged(intervals: &[(u64, u64)], top: u64) -> Mask {
        let mut v: Vec<(u64, u64)> =
            intervals.iter().map(|&(a, b)| (a.min(top), b.min(top))).filter(|&(a, b)| a < b).collect();
        v.sort_unstable();
        let mut out: Vec<(u64, u64)> = Vec::with_capacity(v.len());
        for (a, b) in v {
            match out.last_mut() {
                Some(last) if a <= last.1 => last.1 = last.1.max(b),
                _ => out.push((a, b)),
            }
        }
        Mask(out)
    }

    /// Whether window index k is in the mask.
    pub fn contains(&self, k: u64) -> bool {
        self.0.iter().any(|&(a, b)| a <= k && k < b)
    }
}
