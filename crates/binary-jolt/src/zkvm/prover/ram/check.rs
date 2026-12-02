//! The honest RAM witness's obligations (J6, J5.8's lemmas on the witness side): what an honest Jolt
//! run must satisfy for RAM Twist Jolt to accept it. The stage's prover (`crate::zkvm::prover::stage::ram::prove`) runs
//! [`check`] before the transcript (a failed
//! check is a witness error, never a proof of a false statement), and the tests run it on every honest J2 run.
//!
//! - **Lemma W** (J6.1): every ramaddr is a window index, below 2^L.
//! - **Lemma R** (J6.3): no load at F_ld, no store at F_st; a cycle without a store has a zero increment.
//! - **M0** (J6.2): M0's words are ascending window indices; the input term's words are M0's at [k_in, k_out).
//! - **Lemma O** (J6.4): M0 is zero on W_o, and the final RAM holds E there (the outputs, p and 1 - p).
//!
//! [`identities`] evaluates the two new zero-sums of J6.5 sparsely at a point (the region terms' sum at ρ_z and the
//! final-RAM claim at (r_f, r_o)): both hold on a witness that passes [`check`].

use super::{RamPublic, RamWitness};
use crate::field::eq::eq_table;
use crate::protocol::{zero, K};
use crate::field::eq::eq_at;
use crate::subprotocols::twist::WordFold;
use std::collections::HashMap;

/// Why a witness fails RAM Twist Jolt (the first failing obligation and its cycle or index).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Violation {
    Shape(&'static str),
    /// Lemma W: ramaddr at cycle t is not below 2^L.
    Window { t: usize },
    /// Lemma R: a load of a load-forbidden word, or a store into a store-forbidden word, at cycle t.
    Load { t: usize, k: u64 },
    Store { t: usize, k: u64 },
    /// A nonzero increment on a cycle without a store.
    Increment { t: usize },
    /// M0's list is not ascending, or leaves the window.
    M0 { k: u64 },
    /// The input term's word j differs from M0 at k_in + j.
    Input { j: usize },
    /// Lemma O: M0 or the final word at window index k on W_o differs from what J6.4 requires.
    Output { k: u64 },
}

/// The words of `m0` (ascending) on [lo, hi).
fn m0_range(m0: &[(u64, u64)], lo: u64, hi: u64) -> impl Iterator<Item = (u64, u64)> + '_ {
    let at = m0.partition_point(|&(k, _)| k < lo);
    m0[at..].iter().copied().take_while(move |&(k, _)| k < hi)
}

/// Checks the obligations above.
pub fn check(p: &RamPublic, w: &RamWitness) -> Result<(), Violation> {
    let t_len = w.addr.len();
    if !t_len.is_power_of_two() || [w.inc.len(), w.acc_ld.len(), w.acc_st.len()] != [t_len; 3] {
        return Err(Violation::Shape("the four columns have 2^n entries"));
    }
    let l = p.window.l;
    for t in 0..t_len {
        let k = w.addr[t] as u64;
        if k >> l != 0 {
            return Err(Violation::Window { t });
        }
        if w.acc_ld[t] && p.masks.ld.contains(k) {
            return Err(Violation::Load { t, k });
        }
        if w.acc_st[t] && p.masks.st.contains(k) {
            return Err(Violation::Store { t, k });
        }
        if !w.acc_st[t] && w.inc[t] != 0 {
            return Err(Violation::Increment { t });
        }
    }
    if let Some(i) = (0..w.m0.len()).find(|&i| w.m0[i].0 >> l != 0 || (i > 0 && w.m0[i - 1].0 >= w.m0[i].0)) {
        return Err(Violation::M0 { k: w.m0[i].0 });
    }
    let (k_in, k_out) = (p.input.k_in, p.window.k_out);
    let mut input: HashMap<u64, u64> = m0_range(&w.m0, k_in, k_out).collect();
    for (j, &word) in p.input.words.iter().enumerate() {
        if input.remove(&(k_in + j as u64)).unwrap_or(0) != word {
            return Err(Violation::Input { j });
        }
    }
    if let Some(&k) = input.keys().min() {
        // A nonzero M0 word past the statement's input bytes, inside the input region.
        return Err(Violation::Input { j: (k - k_in) as usize });
    }
    // Lemma O: the final words on W_o, replayed from M0 (zero there) and the increments at W_o.
    let (lo, hi) = (p.window.k_out, p.window.k_ioend);
    if let Some((k, _)) = m0_range(&w.m0, lo, hi).next() {
        return Err(Violation::Output { k });
    }
    let mut fin = vec![0u64; (hi - lo) as usize];
    for t in 0..t_len {
        let k = w.addr[t] as u64;
        if (lo..hi).contains(&k) {
            fin[(k - lo) as usize] ^= w.inc[t];
        }
    }
    if let Some(i) = (0..fin.len()).find(|&i| fin[i] != p.output.expected[i]) {
        return Err(Violation::Output { k: lo + i as u64 });
    }
    Ok(())
}

/// The two zero-sums J6.5 adds, at a point, from the witness alone (O(T) each):
/// - the region terms' sum at ρ_z with weights (g_ld, g_st): Σ_t eq(ρ_z, t)·(g_ld acc_ld(t) F_ld(ramaddr(t)) +
///   g_st acc_st(t) F_st(ramaddr(t))), zero on a witness without a forbidden access;
/// - the final-RAM claim at (r_f, r_o): Σ_t RA((r_f ‖ c), t)·Ĩnc(r_o, t) + D̃(r_f, r_o), zero when the final RAM
///   holds E on W_o (characteristic 2: the claim's two sides are equal).
pub fn identities(p: &RamPublic, w: &RamWitness, rho_z: &[K], g: (K, K), r_f: &[K], r_o: &[K]) -> (K, K) {
    let ez = eq_table(rho_z);
    let bit = |b: bool| if b { K::from_raw(1) } else { zero() };
    let region = (0..w.addr.len()).fold(zero(), |acc, t| {
        let k = w.addr[t] as u64;
        acc + ez[t] * (g.0 * bit(w.acc_ld[t] && p.masks.ld.contains(k)) + g.1 * bit(w.acc_st[t] && p.masks.st.contains(k)))
    });
    let point = p.output.point(r_f, p.window.l);
    let fold = WordFold::at(r_o);
    let ra_inc = (0..w.addr.len()).fold(zero(), |acc, t| match w.inc[t] {
        0 => acc,
        x => acc + eq_at(&point, w.addr[t] as usize) * fold.fold(x),
    });
    (region, ra_inc + p.output.d_mle(r_f, r_o))
}
