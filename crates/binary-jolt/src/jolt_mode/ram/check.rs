//! The honest RAM witness's obligations (J6, J5.8's lemmas on the witness side): what an honest kind-1
//! run must satisfy for RAM Twist kind 1 to accept it. The stage's prover (`crate::jolt_mode::stage::ram::prove`) runs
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
use crate::eq::eq_table;
use crate::protocol::{zero, K};
use crate::twist::{eq_int, WordFold};
use std::collections::HashMap;

/// Why a witness fails RAM Twist kind 1 (the first failing obligation and its cycle or index).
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
        x => acc + eq_int(&point, w.addr[t] as u64) * fold.fold(x),
    });
    (region, ra_inc + p.output.d_mle(r_f, r_o))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::jolt_eei::layout::{Layout, MemConfig};
    use crate::protocol::TestRng;
    use crate::statement_jolt::JoltStatement;
    use crate::jolt_mode::RAM_START;

    /// A tiny layout (16 input bytes, 16 output bytes) at L = 17 and an honest run on it: loads of the inputs and the
    /// image, stores of the outputs and the termination word, stack traffic, idle cycles at index 0.
    fn setup(panic: bool) -> (RamPublic, RamWitness) {
        let c = MemConfig {
            max_input_size: 16,
            max_trusted_advice_size: 0,
            max_untrusted_advice_size: 0,
            max_output_size: 16,
            stack_size: 256,
            heap_size: 256,
            program_size: 64,
        };
        let layout = Layout::new(&c).unwrap();
        let inputs: Vec<u8> = (1..=13).collect();
        let outputs = vec![0xAB; 9];
        let s = JoltStatement { inputs: inputs.clone(), outputs: outputs.clone(), panic, trusted_advice: None, d_u: None };
        let p = RamPublic::new(&layout, (RAM_START, RAM_START + 48), 17, &s).unwrap();
        let wd = &p.window;
        let mut m0: Vec<(u64, u64)> = super::super::le_words(&inputs).into_iter().enumerate().map(|(j, x)| (wd.k_in + j as u64, x)).collect();
        m0.extend((0..8).map(|j| (wd.k_ram + j, 0x13 + j)));
        let mut rng = TestRng(3);
        let mut mem: HashMap<u64, u64> = m0.iter().copied().collect();
        let mut w = RamWitness { m0, ..RamWitness::default() };
        let mut push = |w: &mut RamWitness, k: u64, ld: bool, st: bool, new: u64| {
            let old = mem.get(&k).copied().unwrap_or(0);
            let next = if st { new } else { old };
            mem.insert(k, next);
            w.addr.push(k as u32);
            w.inc.push(old ^ next);
            w.acc_ld.push(ld);
            w.acc_st.push(st);
        };
        let out_words = super::super::le_words(&outputs);
        for t in 0..64u64 {
            match t % 5 {
                0 => push(&mut w, wd.k_in + t % 2, true, false, 0),
                1 => push(&mut w, wd.k_ram + t % 8, true, false, 0),
                2 => push(&mut w, wd.k_c1 + t % 7, rng.next_u64() % 2 == 0, true, rng.next_u64()),
                3 => push(&mut w, 0, false, false, 0),
                _ => push(&mut w, wd.k_out + (t / 5) % 2, false, true, out_words[((t / 5) % 2) as usize]),
            }
        }
        for _ in 64..127 {
            push(&mut w, 0, false, false, 0);
        }
        let (k, v) = if panic { (wd.k_pan, 1) } else { (wd.k_term, 1) };
        push(&mut w, k, false, true, v);
        (p, w)
    }

    #[test]
    fn honest_runs_pass_and_their_identities_vanish() {
        let mut rng = TestRng(17);
        for panic in [false, true] {
            let (p, w) = setup(panic);
            assert_eq!(check(&p, &w), Ok(()));
            let (rho_z, g, r_f, r_o) = (rng.ks(7), (rng.k(), rng.k()), rng.ks(p.output.v as usize), rng.ks(6));
            assert_eq!(identities(&p, &w, &rho_z, g, &r_f, &r_o), (zero(), zero()));
        }
    }

    /// Each obligation's violation is caught, by `check` and (for R and O) by the identity at a random point.
    #[test]
    fn violations_are_caught() {
        let mut rng = TestRng(18);
        let (p, w0) = setup(false);
        let wd = p.window;
        let (rho_z, g, r_f, r_o) = (rng.ks(7), (rng.k(), rng.k()), rng.ks(p.output.v as usize), rng.ks(6));
        let ids = |w: &RamWitness| identities(&p, w, &rho_z, g, &r_f, &r_o);
        // Lemma R: a load of the panic word, a store into the text and into an input word.
        for (t, k, ld, st, viol) in [
            (3usize, wd.k_pan, true, false, Violation::Load { t: 3, k: wd.k_pan }),
            (3, wd.k_t0, false, true, Violation::Store { t: 3, k: wd.k_t0 }),
            (3, wd.k_in, false, true, Violation::Store { t: 3, k: wd.k_in }),
        ] {
            let mut w = RamWitness { addr: w0.addr.clone(), inc: w0.inc.clone(), acc_ld: w0.acc_ld.clone(), acc_st: w0.acc_st.clone(), m0: w0.m0.clone() };
            (w.addr[t], w.acc_ld[t], w.acc_st[t], w.inc[t]) = (k as u32, ld, st, 0);
            assert_eq!(check(&p, &w), Err(viol));
            assert_ne!(ids(&w).0, zero());
        }
        // Lemma O: a wrong output word in the statement (the final RAM differs from E).
        let input = crate::jolt_mode::ram::m0::InputTerm { k_in: p.input.k_in, words: p.input.words.clone() };
        let mut q = RamPublic { window: p.window, masks: p.masks.clone(), output: p.output.clone(), input };
        q.output.expected[0] ^= 4;
        assert_eq!(check(&q, &w0), Err(Violation::Output { k: wd.k_out }));
        assert_ne!(identities(&q, &w0, &rho_z, g, &r_f, &r_o).1, zero());
        // M0: an input word that is not the statement's.
        let mut w = RamWitness { addr: w0.addr.clone(), inc: w0.inc.clone(), acc_ld: w0.acc_ld.clone(), acc_st: w0.acc_st.clone(), m0: w0.m0.clone() };
        w.m0[1].1 ^= 1;
        assert_eq!(check(&p, &w), Err(Violation::Input { j: 1 }));
        // A nonzero increment without a store; an address past 2^L.
        let mut w = RamWitness { addr: w0.addr.clone(), inc: w0.inc.clone(), acc_ld: w0.acc_ld.clone(), acc_st: w0.acc_st.clone(), m0: w0.m0.clone() };
        w.inc[3] = 1;
        assert_eq!(check(&p, &w), Err(Violation::Increment { t: 3 }));
        let mut w = RamWitness { addr: w0.addr.clone(), inc: w0.inc.clone(), acc_ld: w0.acc_ld.clone(), acc_st: w0.acc_st.clone(), m0: w0.m0.clone() };
        w.addr[3] = 1 << 17;
        assert_eq!(check(&p, &w), Err(Violation::Window { t: 3 }));
    }

}
