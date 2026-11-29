// SPDX-License-Identifier: MIT OR Apache-2.0
//! The batched grand-product GKR of BitZ (§2.3, Construction 6.2) on binary-jolt's sumcheck conventions: the
//! schedule both parties follow, and the verifier.
//!
//! **Tree.** Leaves L(b, c′) = (A_b^σ − 1)·bit(b, c) + 1 for rows b < 2^t and batch columns c′ = c + 2^s·σ
//! (σ < 2 under Method 2, σ = 0 under Round 1); level ℓ + 1 at in-tree index y is the product of level ℓ at 2y and
//! 2y + 1, so level ℓ at y is the product of the rows [y·2^ℓ, (y + 1)·2^ℓ). Level t is the batch of roots R(c′).
//!
//! **Layer ℓ** reduces a claim Ṽ_(ℓ+1)(z) = v, z = (z_y ‖ z_c′) with t − ℓ − 1 in-tree and s′ column
//! coordinates, by the degree-3 sumcheck of Σ_x eq(z, x)·Ṽ_ℓ(0, x)·Ṽ_ℓ(1, x) (the pair bit lowest). Each round
//! sends binary-jolt's compressed (c0, c2, c3) and grinds [`G_ROUND`] bits (loss 3: 3/2^128 by Schwartz–Zippel,
//! BitZ Lemma 6.3); the challenges bind the variables in [`layer_order`]. The prover then sends
//! (Ṽ_ℓ(0, r), Ṽ_ℓ(1, r)); the verifier checks eq(z, r)·L·R against the final claim, draws β (loss 1, a squeeze
//! run of its own since the next prover message follows it, so [`G_BETA`] = 0 bits) and continues with
//! Ṽ_ℓ(β ‖ r) = L + β(L + R).
//!
//! **Order.** The low-entropy prover binds, at layer ℓ ≤ 3, K = 3 − ℓ in-tree variables from the bit buckets and
//! J more from per-chunk lookup tables before it materializes anything; materialized tables keep the batch columns
//! low in memory, so their sumcheck binds the s′ column variables next and the remaining in-tree variables last.
//! The order is part of the protocol (both parties derive it from the shape); it changes no soundness term.

use crate::protocol::{eq1, one, verify_round, Result, VerifierTr, K};

/// Grinding bits of a layer round (loss 3 over K).
pub const G_ROUND: u32 = 2;
/// Grinding bits of the line challenge β (loss 1).
pub const G_BETA: u32 = 0;
/// Grinding bits of the last layer's β when the caller's batching coefficients λ follow it directly
/// ([`super::prove_batched`]): β and λ are one squeeze run of loss 1 + 1 = 2.
pub const G_BETA_BATCHED: u32 = 1;
/// Default log₂ of the largest table the lookup phase hands to the dense prover ([`layer_plan`]).
pub const MAT_LOG: usize = 21;

/// How layer ℓ is proved: k bit rounds, then j lookup rounds, then the dense rounds (columns, then the rest).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LayerPlan {
    /// In-tree variables (t − ℓ − 1).
    pub y_vars: usize,
    /// Column variables s′.
    pub c_vars: usize,
    /// Bit rounds (3 − ℓ for ℓ ≤ 2).
    pub k_bit: usize,
    /// Lookup rounds (ℓ ≤ 3).
    pub j_look: usize,
}

impl LayerPlan {
    /// In-tree variables bound before the columns.
    pub fn early(&self) -> usize {
        self.k_bit + self.j_look
    }

    /// Rounds of the layer.
    pub fn rounds(&self) -> usize {
        self.y_vars + self.c_vars
    }

    /// Variables of the dense part (the table positions handed to `ProductBatch`).
    pub fn dense_vars(&self) -> usize {
        self.rounds() - self.early()
    }
}

/// The plan of layer ℓ for 2^t rows and s′ column variables. Levels ℓ ≤ 3 bind their first 3 − ℓ in-tree
/// variables from bit buckets and then J = clamp((t − 4) + s′ − mat_log, 0, t − 4) more from lookup tables, so the
/// dense table they hand over has at most 2^mat_log positions when the in-tree variables allow it; levels 4 and 5
/// (products of level-3 table values) bind J = clamp(y + s′ − mat_log, 0, y) by lookup rounds. Levels ≥ 6 are
/// stored and dense.
pub fn layer_plan(t: usize, cvars: usize, level: usize, mat_log: usize) -> LayerPlan {
    assert!(t >= super::bits::MIN_T && level < t);
    let y_vars = t - level - 1;
    if level <= 3 {
        let chunk_bits = t - 4;
        let j_look = (chunk_bits + cvars).saturating_sub(mat_log).min(chunk_bits);
        LayerPlan { y_vars, c_vars: cvars, k_bit: 3 - level, j_look }
    } else if level <= 5 {
        // Levels 4 and 5 are products of level-3 table values (level 6 and up are stored): lookup rounds over
        // pre-scaled first factors.
        let j_look = (y_vars + cvars).saturating_sub(mat_log).min(y_vars);
        LayerPlan { y_vars, c_vars: cvars, k_bit: 0, j_look }
    } else {
        LayerPlan { y_vars, c_vars: cvars, k_bit: 0, j_look: 0 }
    }
}

/// The variable bound by each round of layer ℓ (canonical index: in-tree variable i ↦ i, column j ↦ y_vars + j).
pub fn layer_order(plan: &LayerPlan) -> Vec<usize> {
    let e = plan.early();
    (0..e).chain(plan.y_vars..plan.y_vars + plan.c_vars).chain(e..plan.y_vars).collect()
}

/// eq(z, r) = Π_i (1 + z_i + r_i).
pub fn eq_points(z: &[K], r: &[K]) -> K {
    assert_eq!(z.len(), r.len());
    z.iter().zip(r).fold(one(), |a, (&x, &y)| a * eq1(x, y))
}

/// A claim on a GKR level: Ṽ(point_y ‖ point_c) = value.
#[derive(Clone, Debug, PartialEq)]
pub struct LevelClaim {
    pub point_y: Vec<K>,
    pub point_c: Vec<K>,
    pub value: K,
}

/// Verifier of layers t − 1 .. 0 from a claim on the roots (point_y empty). Returns the claim on the leaves.
/// `last_beta` is the grinding of layer 0's β ([`G_BETA`], or [`G_BETA_BATCHED`] when λ follows it).
pub fn verify<V: VerifierTr + ?Sized>(tr: &mut V, t: usize, mat_log: usize, root: LevelClaim, last_beta: u32) -> Result<LevelClaim> {
    let cvars = root.point_c.len();
    assert!(root.point_y.is_empty());
    let mut claim = root;
    for level in (0..t).rev() {
        claim = verify_layer(tr, t, mat_log, level, claim, if level == 0 { last_beta } else { G_BETA })?;
    }
    Ok(claim).map(|c| {
        debug_assert_eq!(c.point_c.len(), cvars);
        c
    })
}

/// One layer of [`verify`].
pub fn verify_layer<V: VerifierTr + ?Sized>(tr: &mut V, t: usize, mat_log: usize, level: usize, c: LevelClaim, beta_grind: u32) -> Result<LevelClaim> {
    let plan = layer_plan(t, c.point_c.len(), level, mat_log);
    assert_eq!(c.point_y.len(), plan.y_vars);
    let z: Vec<K> = c.point_y.iter().chain(&c.point_c).copied().collect();
    let mut r = vec![K::from_raw(0); z.len()];
    let mut claim = c.value;
    for var in layer_order(&plan) {
        let (x, next) = verify_round(tr, claim, 3, G_ROUND)?;
        r[var] = x;
        claim = next;
    }
    let lr = tr.recv(2)?;
    if eq_points(&z, &r) * lr[0] * lr[1] != claim {
        return Err(crate::protocol::Error::Reject("bitz gkr: layer product"));
    }
    tr.check_grind(beta_grind)?;
    let beta = tr.challenge();
    let mut point_y = Vec::with_capacity(plan.y_vars + 1);
    point_y.push(beta);
    point_y.extend_from_slice(&r[..plan.y_vars]);
    Ok(LevelClaim { point_y, point_c: r[plan.y_vars..].to_vec(), value: lr[0] + beta * (lr[0] + lr[1]) })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn plans_cover_every_variable_once() {
        for t in 6..12 {
            for cv in 0..5 {
                for mat in [0usize, 3, 8, 22] {
                    for level in 0..t {
                        let p = layer_plan(t, cv, level, mat);
                        let mut o = layer_order(&p);
                        assert_eq!(o.len(), p.rounds());
                        o.sort_unstable();
                        assert_eq!(o, (0..p.rounds()).collect::<Vec<_>>());
                        assert!(p.early() <= p.y_vars);
                        if level <= 3 {
                            assert_eq!(p.k_bit, 3 - level);
                        }
                        assert!(p.dense_vars() >= cv);
                    }
                }
            }
        }
        // 2^30 bits at t = 17: five lookup rounds at levels 0..3, four at level 4, tables of 2^21 positions.
        let p = layer_plan(17, 13, 0, MAT_LOG);
        assert_eq!((p.k_bit, p.j_look, p.dense_vars()), (3, 5, 21));
        let p = layer_plan(17, 13, 4, MAT_LOG);
        assert_eq!((p.k_bit, p.j_look, p.dense_vars()), (0, 4, 21));
    }
}
