//! Gate tables and the children values L(u), R(u) as lookups on the address.

use super::*;

/// Gate values of layer `l` as tables: gate j covers leaves [j 2^l, (j+1) 2^l) and depends on
/// those 2^l address bits: table[j][m] = prod_k f_{j 2^l + k}(bit k of m).
pub(super) fn gate_tables(rho: &[K], d: usize, l: usize) -> Vec<Vec<K>> {
    let w = 1usize << l;
    (0..(1usize << log_d(d)) >> l).map(|j| gate_tables_at(rho, d, j * w, w)).collect()
}

/// Byte tables over the raw address: child c covers address bits [c w, (c+1) w) (w <= 8, so every
/// byte holds whole children) and adds weight(c) V_c(bits) into one output slot; one lookup per
/// address byte returns the byte's contributions to its few slots.
pub(super) struct ByteSlots {
    /// Per address byte: the byte's slots as runs of consecutive slots ((first, count) each) and
    /// its table [256][total count].
    bytes: Vec<(Vec<(usize, usize)>, usize, Vec<K>)>,
}

impl ByteSlots {
    pub(super) fn new<'a>(children: usize, w: usize, tab: impl Fn(usize) -> &'a [K], target: impl Fn(usize) -> (usize, K)) -> Self {
        assert!(w <= 8);
        let nb = (children * w).div_ceil(8);
        let bytes = (0..nb)
            .map(|b| {
                let cs: Vec<usize> = (0..children).filter(|c| c * w >= 8 * b && c * w < 8 * b + 8).collect();
                let mut slots: Vec<usize> = cs.iter().map(|&c| target(c).0).collect();
                slots.sort_unstable();
                slots.dedup();
                let mut runs: Vec<(usize, usize)> = Vec::new();
                for &x in &slots {
                    match runs.last_mut() {
                        Some((f, cnt)) if *f + *cnt == x => *cnt += 1,
                        _ => runs.push((x, 1)),
                    }
                }
                let total = slots.len();
                let mut t = vec![zero(); 256 * total];
                for m in 0..256usize {
                    for &c in &cs {
                        let (slot, weight) = target(c);
                        let k = slots.iter().position(|&x| x == slot).unwrap();
                        t[m * total + k] += weight * tab(c)[(m >> (c * w - 8 * b)) & ((1usize << w) - 1)];
                    }
                }
                (runs, total, t)
            })
            .collect();
        ByteSlots { bytes }
    }

    #[inline]
    pub(super) fn add(&self, a: u32, out: &mut [K]) {
        for b in 0..self.bytes.len() {
            self.add_byte(b, ((a >> (8 * b)) & 0xff) as usize, out);
        }
    }

    /// Contributions of address byte b with value m.
    #[inline]
    fn add_byte(&self, b: usize, m: usize, out: &mut [K]) {
        let (runs, total, t) = &self.bytes[b];
        let mut row = &t[m * total..(m + 1) * total];
        for &(first, count) in runs {
            for (o, &v) in out[first..first + count].iter_mut().zip(&row[..count]) {
                *o += v;
            }
            row = &row[count..];
        }
    }
}

/// Children values of the bound gate index at a Boolean cycle: L(u) = sum_i e[i] V(2i, u) and
/// R(u) = sum_i e[i] V(2i+1, u), as lookups on the address. Children of at most 8 bits: byte
/// tables (slot 0 = L, 1 = R). Wider children (16 bits, the root of a 32-leaf tree): the product
/// of the child's two byte-factor tables.
pub(super) enum ChildValues {
    /// Per address byte: (L, R) contribution of the byte's children.
    Bytes(Vec<[[K; 2]; 256]>),
    Wide { e: Vec<K>, factors: Vec<[Vec<K>; 2]> },
}

impl ChildValues {
    pub(super) fn new(rho: &[K], d: usize, child_tabs: &[Vec<K>], e: &[K], w: usize) -> Self {
        if w <= 8 {
            // Only the bytes holding address bits; the constant rest (padded leaves) folds into
            // byte 0.
            let bs = ByteSlots::new(child_tabs.len(), w, |c| &child_tabs[c], |c| (c & 1, e[c / 2]));
            let nb = d.div_ceil(8).max(1);
            let mut tabs = vec![[[zero(); 2]; 256]; nb];
            for (b, t) in tabs.iter_mut().enumerate() {
                for (m, o) in t.iter_mut().enumerate() {
                    let mut v = [zero(); 2];
                    bs.add_byte(b, m, &mut v);
                    *o = v;
                }
            }
            let mut rest = [zero(); 2];
            for b in nb..bs.bytes.len() {
                bs.add_byte(b, 0, &mut rest);
            }
            for o in tabs[0].iter_mut() {
                o[0] += rest[0];
                o[1] += rest[1];
            }
            return ChildValues::Bytes(tabs);
        }
        assert_eq!(w, 16);
        // Child c's value is the product over its two bytes of prod_k f_{16c + 8h + k}(bit k).
        let factors = (0..child_tabs.len()).map(|c| [0, 1].map(|h| gate_tables_at(rho, d, 16 * c + 8 * h, 8))).collect();
        ChildValues::Wide { e: e.to_vec(), factors }
    }

    /// The values times f (both are linear in the tables).
    pub(super) fn scaled(&self, f: K) -> Self {
        match self {
            ChildValues::Bytes(tabs) => ChildValues::Bytes(tabs.iter().map(|t| t.map(|[x, y]| [f * x, f * y])).collect()),
            ChildValues::Wide { e, factors } => ChildValues::Wide { e: e.iter().map(|&x| f * x).collect(), factors: factors.clone() },
        }
    }

    #[inline]
    pub(super) fn at(&self, a: u32) -> (K, K) {
        match self {
            ChildValues::Bytes(tabs) => {
                let (mut l, mut r) = (zero(), zero());
                for (b, t) in tabs.iter().enumerate() {
                    let [x, y] = t[((a >> (8 * b)) & 0xff) as usize];
                    l += x;
                    r += y;
                }
                (l, r)
            }
            ChildValues::Wide { e, factors } => {
                let v = |c: usize| {
                    let x = (a >> (16 * c)) as usize;
                    factors[c][0][x & 0xff] * factors[c][1][(x >> 8) & 0xff]
                };
                let (mut l, mut r) = (zero(), zero());
                for (i, &ei) in e.iter().enumerate() {
                    l += ei * v(2 * i);
                    r += ei * v(2 * i + 1);
                }
                (l, r)
            }
        }
    }
}

/// prod_{k < w} f_{t0 + k}(bit k of m) for m < 2^w (padded leaves are 1).
pub(super) fn gate_tables_at(rho: &[K], d: usize, t0: usize, w: usize) -> Vec<K> {
    let mut tab = vec![one(); 1 << w];
    for k in 0..w {
        let t = t0 + k;
        let (f0, f1) = if t < d { (one() + rho[t], rho[t]) } else { (one(), one()) };
        for (m, v) in tab.iter_mut().enumerate() {
            *v *= if (m >> k) & 1 == 0 { f0 } else { f1 };
        }
    }
    tab
}

/// Byte-slot tables of i-round j (children of w <= 8 bits): with gate i = pre + npre (x + 2 rest),
/// slots hold L_{x,rest} = sum_pre e_pre[pre] V(2i) (slot x + 2 rest) and R_{x,rest} alike scaled
/// by eq_rest[rest] (slot 2 nrest + x + 2 rest), as byte-table sums over the address.
pub(super) fn i_round_slots(tl: &TreeLayer, child_tabs: &[Vec<K>], r_pre: &[K], j: usize, ivars: usize, w: usize) -> ByteSlots {
    let npre = 1usize << j;
    let ns = 2usize << (ivars - 1 - j);
    let e_pre = eq_table(r_pre);
    let eq_rest = eq_table(&tl.point[j + 1..ivars]);
    ByteSlots::new(child_tabs.len(), w, |c| &child_tabs[c], |c| {
        let (i, side) = (c / 2, c & 1);
        let weight = if side == 0 { e_pre[i % npre] } else { e_pre[i % npre] * eq_rest[i / (2 * npre)] };
        (i / npre + side * ns, weight)
    })
}

/// (s0, s_inf) of an i round at one address: sum_rest L_{0,rest} R_{0,rest} and
/// sum_rest (L_0 + L_1)(R_0 + R_1).
#[cfg(not(all(target_arch = "x86_64", target_feature = "pclmulqdq", target_feature = "avx512f", target_feature = "vpclmulqdq")))]
#[inline]
pub(super) fn i_round_value(bs: &ByteSlots, a: u32, nrest: usize) -> (K, K) {
    let mut buf = [zero(); 32];
    let v = &mut buf[..4 * nrest];
    bs.add(a, v);
    let (l, r) = v.split_at(2 * nrest);
    let (mut s0, mut si) = (zero(), zero());
    for rest in 0..nrest {
        s0 += l[2 * rest] * r[2 * rest];
        si += (l[2 * rest] + l[2 * rest + 1]) * (r[2 * rest] + r[2 * rest + 1]);
    }
    (s0, si)
}
