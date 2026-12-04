//! Honest-witness checks for the RAM domain, value-preserving writes and public I/O.

use super::{RamPublic, RamWitness};
use crate::field::eq::eq_table;
use crate::protocol::{zero, K};
use crate::field::eq::eq_at;
use crate::subprotocols::twist::WordFold;
use rayon::prelude::*;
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

/// Cycles per task of the parallel pass over the trace in [`check`].
const CHECK_CHUNK: usize = 1 << 14;

/// Checks the obligations above. One parallel pass over the trace finds the first cycle that breaks Lemma W or R
/// (the violation a pass in cycle order meets first) and collects the nonzero increments at W_o for Lemma O.
pub fn check(p: &RamPublic, w: &RamWitness) -> Result<(), Violation> {
    let t_len = w.addr.len();
    if !t_len.is_power_of_two() || w.inc.len() != t_len {
        return Err(Violation::Shape("the address and increment columns have 2^n entries"));
    }
    let l = p.window.l;
    let (lo, hi) = (p.window.k_out, p.window.k_ioend);
    let (cycle, output): (Vec<_>, Vec<_>) = w
        .addr
        .par_chunks(CHECK_CHUNK)
        .zip(w.inc.par_chunks(CHECK_CHUNK))
        .enumerate()
        .map(|(c, (addr, inc))| {
            let mut output = Vec::new();
            // The previous cycle's address, which passed Lemmas W and R's load check (a run of one address checks once).
            let mut last: Option<u32> = None;
            for (i, (&a, &x)) in addr.iter().zip(inc).enumerate() {
                let (t, k) = (c * CHECK_CHUNK + i, a as u64);
                if last != Some(a) {
                    if k >> l != 0 {
                        return (Some(Violation::Window { t }), output);
                    }
                    if p.masks.outside.contains(k) {
                        return (Some(Violation::Load { t, k }), output);
                    }
                    last = Some(a);
                }
                if x != 0 && p.masks.protected.contains(k) {
                    return (Some(Violation::Store { t, k }), output);
                }
                if x != 0 && (lo..hi).contains(&k) {
                    output.push((k, x));
                }
            }
            (None, output)
        })
        .unzip();
    if let Some(v) = cycle.into_iter().flatten().next() {
        return Err(v);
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
    if let Some((k, _)) = m0_range(&w.m0, lo, hi).next() {
        return Err(Violation::Output { k });
    }
    let mut fin = vec![0u64; (hi - lo) as usize];
    for (k, x) in output.into_iter().flatten() {
        fin[(k - lo) as usize] ^= x;
    }
    if let Some(i) = (0..fin.len()).find(|&i| fin[i] != p.output.expected[i]) {
        return Err(Violation::Output { k: lo + i as u64 });
    }
    Ok(())
}

/// Evaluate the protection and output identities from a trace. Both vanish for an honest witness.
pub fn identities(p: &RamPublic, w: &RamWitness, rho_z: &[K], g: (K, K), r_f: &[K], r_o: &[K]) -> (K, K) {
    let ez = eq_table(rho_z);
    let bit = |b: bool| if b { K::from_raw(1) } else { zero() };
    let fold = WordFold::at(r_o);
    let region = (0..w.addr.len()).fold(zero(), |acc, t| {
        let k = w.addr[t] as u64;
        acc + ez[t] * (g.0 * bit(p.masks.outside.contains(k)) + g.1 * fold.fold(w.inc[t]) * bit(p.masks.protected.contains(k)))
    });
    let point = p.output.point(r_f, p.window.l);
    let ra_inc = (0..w.addr.len()).fold(zero(), |acc, t| match w.inc[t] {
        _ if !(p.window.k_out..p.window.k_ioend).contains(&(w.addr[t] as u64)) => acc,
        0 => acc,
        x => acc + eq_at(&point, w.addr[t] as usize) * fold.fold(x),
    });
    (region, ra_inc + p.output.d_mle(r_f, r_o))
}
