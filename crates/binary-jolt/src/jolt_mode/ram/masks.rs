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

    /// The prefix form (J6.5, J4a-p): F~(r ‖ h) for the low coordinates bound at r and the free ones h (an integer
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

impl crate::twist::ram::PartialMle for Mask {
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::protocol::{bits_point, mle, TestRng};

    /// Random sorted disjoint intervals in [0, 2^l), with 0 and 2^l as ends now and then.
    fn random_mask(rng: &mut TestRng, l: usize) -> Mask {
        let top = 1u64 << l;
        let mut ends: Vec<u64> = (0..2 * (1 + rng.next_u64() % 6)).map(|_| rng.next_u64() % (top + 1)).collect();
        if rng.next_u64().is_multiple_of(3) {
            ends[0] = 0;
        }
        if rng.next_u64().is_multiple_of(3) {
            ends[1] = top;
        }
        ends.sort_unstable();
        ends.dedup();
        if ends.len() % 2 == 1 {
            ends.pop();
        }
        Mask(ends.chunks(2).map(|c| (c[0], c[1])).collect())
    }

    fn table(m: &Mask, l: usize) -> Vec<K> {
        (0..1u64 << l).map(|k| if m.0.iter().any(|&(a, b)| a <= k && k < b) { one() } else { zero() }).collect()
    }

    /// The table's MLE with its low coordinates bound at r, indexed by the free ones.
    fn fold_low(t: &[K], r: &[K]) -> Vec<K> {
        let mut t = t.to_vec();
        for &x in r {
            t = (0..t.len() / 2).map(|j| t[2 * j] + x * (t[2 * j] + t[2 * j + 1])).collect();
        }
        t
    }

    /// Mask::mle and the prefix form against the dense indicator's MLE at Boolean, random and partly bound points,
    /// for random interval unions (the empty one included) and L <= 12.
    #[test]
    fn prefix_form_matches_the_dense_mle() {
        let mut rng = TestRng(0x6a4a);
        for l in [1usize, 2, 3, 5, 8, 12] {
            for case in 0..12 {
                let m = if case == 0 { Mask::default() } else { random_mask(&mut rng, l) };
                let t = table(&m, l);
                for k in (0..1usize << l).step_by(1 + (1 << l) / 64) {
                    assert_eq!(m.mle(&bits_point(k, l)), t[k], "l={l} {m:?} k={k}");
                }
                let r = rng.ks(l);
                assert_eq!(m.mle(&r), mle(&t, &r), "l={l} {m:?}");
                for j in 0..=l {
                    let b = m.bound(&r[..j]);
                    for (h, &want) in fold_low(&t, &r[..j]).iter().enumerate() {
                        assert_eq!(b.at(h as u64), want, "l={l} j={j} h={h} {m:?}");
                    }
                }
            }
        }
    }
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

#[cfg(test)]
mod masks_new_tests {
    use super::*;
    use crate::jolt_eei::layout::{Layout, MemConfig};
    use crate::jolt_mode::RAM_START;

    #[test]
    fn masks_match_j6_3_pointwise() {
        let c = MemConfig {
            max_input_size: 24,
            max_trusted_advice_size: 16,
            max_untrusted_advice_size: 32,
            max_output_size: 16,
            stack_size: 512,
            heap_size: 1 << 16,
            program_size: 0x1004,
        };
        let layout = Layout::new(&c).unwrap();
        let w = Window::new(&layout, (RAM_START + 0x10, RAM_START + 0xff2), 17).unwrap();
        for panic in [false, true] {
            let m = Masks::new(&w, panic);
            assert!(m.ld.0.len() <= 6 && m.st.0.len() <= 6);
            assert!(m.st.0.windows(2).all(|p| p[0].1 < p[1].0), "disjoint, sorted, not touching");
            for k in 0..w.words() {
                let ld = (w.k_pan..w.k_ram).contains(&k) || k >= w.k_h;
                let st = k < w.k_out
                    || (!panic && k == w.k_pan)
                    || (w.k_ioend..w.k_ram).contains(&k)
                    || (w.k_t0..w.k_t1).contains(&k)
                    || (w.k_c0..w.k_c1).contains(&k)
                    || k >= w.k_h;
                assert_eq!((m.ld.contains(k), m.st.contains(k)), (ld, st), "k {k} panic {panic}");
            }
        }
    }

    #[test]
    fn merged_clips_and_joins() {
        let m = Mask::merged(&[(5, 9), (0, 0), (9, 12), (2, 4), (30, 40), (3, 5)], 32);
        assert_eq!(m, Mask(vec![(2, 12), (30, 32)]));
    }
}
