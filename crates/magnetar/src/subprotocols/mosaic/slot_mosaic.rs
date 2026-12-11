use super::{eq_eval, eq_table, zero, Error, Result, K};
use crate::field::eq::ByteTables;
use crate::protocol::{eq1, one, prove_round, verify_rounds, ProverTr, VerifierTr};
use rayon::prelude::*;

const GRIND: u32 = 1; // loss 2 per round, as G's Mosaic

/// A claim on a component of S: `point` over the component's variables (low first), the component's base in S as
/// `suffix`, its high bits (S's variables above the component's, little-endian), and the claimed value.
#[derive(Clone, Debug, PartialEq)]
pub struct SlotLift {
    pub point: Vec<K>,
    pub suffix: Vec<bool>,
    pub value: K,
}

impl SlotLift {
    /// The claim's point in S's n_S variables: the component's point, then its suffix bits as 0/1.
    fn lifted(&self) -> Vec<K> {
        let one = K::from_raw(1);
        self.point.iter().copied().chain(self.suffix.iter().map(|&b| if b { one } else { zero() })).collect()
    }
}

fn check(n_s: usize, claims: &[SlotLift]) -> Result<()> {
    if claims.is_empty() || claims.iter().any(|c| c.point.len() + c.suffix.len() != n_s) {
        return Err(Error::Reject("slot mosaic claim list"));
    }
    Ok(())
}

/// One claim on the whole of S (no suffix): S's PCS claim as it is, nothing sent or sampled.
fn pass_through(claims: &[SlotLift]) -> Option<(Vec<K>, K)> {
    match claims {
        [only] if only.suffix.is_empty() => Some((only.point.clone(), only.value)),
        _ => None,
    }
}

/// The prover: `bits` is S's logical bits (2^n_S, each 0 or 1). Returns (r_S, v_S).
pub fn prove<P: ProverTr>(tr: &mut P, bits: &[K], claims: &[SlotLift]) -> Result<(Vec<K>, K)> {
    let n_s = bits.len().trailing_zeros() as usize;
    if !bits.len().is_power_of_two() {
        return Err(Error::Reject("slot mosaic: a slot of 2^n bits"));
    }
    check(n_s, claims)?;
    if let Some(out) = pass_through(claims) {
        return Ok(out);
    }
    tr.grind(0);
    let alpha = tr.challenges(claims.len());
    let mut w = vec![zero(); bits.len()];
    for (c, &a) in claims.iter().zip(&alpha) {
        for (wi, e) in w.iter_mut().zip(eq_table(&c.lifted())) {
            *wi += a * e;
        }
    }
    let mut s = bits.to_vec();
    let mut r = Vec::with_capacity(n_s);
    for _ in 0..n_s {
        let half = w.len() / 2;
        let (mut c0, mut c1, mut c2) = (zero(), zero(), zero());
        for j in 0..half {
            let (w0, w1, s0, s1) = (w[2 * j], w[2 * j + 1], s[2 * j], s[2 * j + 1]);
            let (dw, ds) = (w1 + w0, s1 + s0); // characteristic 2: w1 - w0
            c0 += w0 * s0;
            c1 += w0 * ds + dw * s0;
            c2 += dw * ds;
        }
        let x = prove_round(tr, &[c0, c1, c2], GRIND);
        for j in 0..half {
            w[j] = w[2 * j] + x * (w[2 * j + 1] + w[2 * j]);
            s[j] = s[2 * j] + x * (s[2 * j + 1] + s[2 * j]);
        }
        w.truncate(half);
        s.truncate(half);
        r.push(x);
    }
    let v_s = s[0];
    tr.send(&[v_s]);
    Ok((r, v_s))
}

/// The variables inside one 128-bit carrier.
const IN_CARRIER: usize = 7;

/// [`prove`] on S's carriers (bit i of S is bit i % 128 of `words[i / 128]`; S is the first 2^n_s bits), with the
/// same transcript, without holding S as field elements (2^n_s of them: 8 GiB at n_P = 29).
///
/// w = Σ_c α_c eq(l_c, ·) is a sum of eq tables, so at every round it factors per claim. The first seven rounds
/// bind the bits inside a carrier: claim c reaches S through its 128 weighted column sums
/// A_c(x) = Σ_v eq(l_c[7..], v) bit_x(words[v]), over the carriers its suffix selects, and its weight
/// β_c = α_c eq(l_c[..i], r[..i]). With T_c(b) = Σ_y eq(l_c[i+1..7], y) A_c(b, y) and e_c = eq(l_c[i], 0), the round's
/// coefficients are c0 = Σ β_c e_c T_c(0), c1 = Σ β_c (e_c (T_c(0) + T_c(1)) + T_c(0)), c2 = Σ β_c (T_c(0) + T_c(1)):
/// the dense prover's sums regrouped (characteristic 2: eq(l, 0) + eq(l, 1) = 1). Then S folded at r[..7] and w are
/// dense over the 2^(n_s − 7) carriers, and the remaining rounds are the dense prover's. A slot inside one carrier
/// takes the dense prover.
pub fn prove_words<P: ProverTr>(tr: &mut P, words: &[u128], n_s: usize, claims: &[SlotLift]) -> Result<(Vec<K>, K)> {
    if words.len() * 128 < 1 << n_s {
        return Err(Error::Witness("a slot's carriers below its logical size"));
    }
    if n_s < IN_CARRIER {
        let bits: Vec<K> = (0..1usize << n_s).map(|i| K::from_raw((words[0] >> i) & 1)).collect();
        return prove(tr, &bits, claims);
    }
    check(n_s, claims)?;
    if let Some(out) = pass_through(claims) {
        return Ok(out);
    }
    tr.grind(0);
    let alpha = tr.challenges(claims.len());
    let words = &words[..1 << (n_s - IN_CARRIER)];
    let lifted: Vec<Vec<K>> = claims.iter().map(SlotLift::lifted).collect();
    // Bind three carrier coordinates with the bit coordinates on large slots.
    // Only the remaining high coordinates need two dense field tables.
    let low = if n_s >= 23 && claims.iter().all(|c| c.point.len() >= IN_CARRIER + 3) {
        IN_CARRIER + 3
    } else {
        IN_CARRIER
    };
    let group = 1 << (low - IN_CARRIER);
    let carriers: Vec<_> = claims.iter().map(|c| carrier_weights(c, low)).collect();
    let mut cols: Vec<_> = carriers.iter().map(|(start, eq)| {
        weighted_columns(&words[start * group..(start + eq.len()) * group], eq, group)
    }).collect();
    let mut beta = alpha;
    let mut r = Vec::with_capacity(n_s);
    for i in 0..low {
        let (mut c0, mut c1, mut c2) = (zero(), zero(), zero());
        for ((col, l), &b) in cols.iter().zip(&lifted).zip(&beta) {
            let (mut t0, mut t1) = (zero(), zero());
            for (y, &e) in eq_table(&l[i + 1..low]).iter().enumerate() {
                t0 += e * col[2 * y];
                t1 += e * col[2 * y + 1];
            }
            let (e0, d) = (one() + l[i], t0 + t1);
            c0 += b * e0 * t0;
            c1 += b * (e0 * d + t0);
            c2 += b * d;
        }
        let x = prove_round(tr, &[c0, c1, c2], GRIND);
        for ((col, l), b) in cols.iter_mut().zip(&lifted).zip(beta.iter_mut()) {
            let half = col.len() / 2;
            for y in 0..half {
                col[y] = col[2 * y] + x * (col[2 * y + 1] + col[2 * y]);
            }
            col.truncate(half);
            *b *= eq1(l[i], x);
        }
        r.push(x);
    }
    let low_weights = eq_table(&r);
    let tables: Vec<_> = low_weights.chunks_exact(128).map(ByteTables::new).collect();
    let mut s: Vec<K> = words.par_chunks_exact(group).map(|chunk| {
        chunk.iter().zip(&tables).fold(zero(), |v, (&w, table)| v + table.sum_bits(&[w as u64, (w >> 64) as u64]))
    }).collect();
    let mut w = vec![zero(); s.len()];
    for ((start, eq), b) in carriers.into_iter().zip(beta) {
        w[start..start + eq.len()].par_iter_mut().zip(&eq).for_each(|(wi, &e)| *wi += b * e);
    }
    for _ in low..n_s {
        let half = w.len() / 2;
        let (c0, c1, c2) = (0..half)
            .into_par_iter()
            .with_min_len(1 << 12)
            .map(|j| {
                let (w0, w1, s0, s1) = (w[2 * j], w[2 * j + 1], s[2 * j], s[2 * j + 1]);
                let (dw, ds) = (w1 + w0, s1 + s0);
                (w0 * s0, w0 * ds + dw * s0, dw * ds)
            })
            .reduce(|| (zero(), zero(), zero()), |a, b| (a.0 + b.0, a.1 + b.1, a.2 + b.2));
        let x = prove_round(tr, &[c0, c1, c2], GRIND);
        w = (0..half).into_par_iter().map(|j| w[2 * j] + x * (w[2 * j + 1] + w[2 * j])).collect();
        s = (0..half).into_par_iter().map(|j| s[2 * j] + x * (s[2 * j + 1] + s[2 * j])).collect();
        r.push(x);
    }
    let v_s = s[0];
    tr.send(&[v_s]);
    Ok((r, v_s))
}

/// The carriers a claim's eq weight is nonzero on, and the weights: its suffix bits fix every carrier variable above
/// its point, so they are the aligned block of 2^(len(point) − 7) carriers (one carrier for a point inside a
/// carrier) weighted by eq(point[7..], ·).
fn carrier_weights(c: &SlotLift, low: usize) -> (usize, Vec<K>) {
    let vars = c.point.len();
    let above = c.suffix.iter().enumerate().skip(low.saturating_sub(vars));
    let start = above.map(|(j, &b)| (b as usize) << (vars + j - low)).sum();
    let eq = if vars > low { super::eq_table_par(&c.point[low..]) } else { vec![one()] };
    (start, eq)
}

/// Weighted bit sums for each position in a group of adjacent carriers.
fn weighted_columns(words: &[u128], eq: &[K], group: usize) -> Vec<K> {
    words.par_chunks_exact(group).zip(eq.par_iter()).with_min_len(1 << 10)
        .fold(|| vec![zero(); 128 * group], |mut a, (chunk, &e)| {
            for (&word, sums) in chunk.iter().zip(a.chunks_exact_mut(128)) {
                let mut bits = word;
                while bits != 0 {
                    sums[bits.trailing_zeros() as usize] += e;
                    bits &= bits - 1;
                }
            }
            a
        })
        .reduce(|| vec![zero(); 128 * group], |mut a, b| {
            a.iter_mut().zip(&b).for_each(|(x, &y)| *x += y);
            a
        })
}

/// The verifier's side of [`prove`] for a slot of 2^n_s bits. Returns (r_S, v_S).
pub fn verify<V: VerifierTr>(tr: &mut V, n_s: usize, claims: &[SlotLift]) -> Result<(Vec<K>, K)> {
    check(n_s, claims)?;
    if let Some(out) = pass_through(claims) {
        return Ok(out);
    }
    tr.check_grind(0)?;
    let alpha = tr.challenges(claims.len());
    let claim = claims.iter().zip(&alpha).fold(zero(), |acc, (c, &a)| acc + a * c.value);
    let (r, fin) = verify_rounds(tr, claim, n_s, 2, GRIND)?;
    let v_s = tr.recv(1)?[0];
    let w = claims.iter().zip(&alpha).fold(zero(), |acc, (c, &a)| acc + a * eq_eval(&c.lifted(), &r));
    if fin != w * v_s {
        return Err(Error::Reject("slot mosaic final check"));
    }
    Ok((r, v_s))
}
