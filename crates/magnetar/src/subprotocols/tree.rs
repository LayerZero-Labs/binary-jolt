//! Product trees for bit-decomposed addresses (README 5.0).
//!
//! For bits a_0..a_{d-1} and rho in K^d, RA_rho(u) = prod_t eq(rho_t, a_t(u)), with leaves
//! f_t(u) = 1 + rho_t + a_t(u) (padded to D = 2^ceil(log2 d) with 1). Layer 0 holds the leaves
//! V_0(t, u); V_l(i, u) = V_{l-1}(2i, u) V_{l-1}(2i+1, u) with i in {0,1}^(log D - l).
//!
//! A claim V~_l(r_i, r_u) = c is reduced by a degree-3 sumcheck over (i, u) (i variables first,
//! (log D - l) + n rounds); the prover sends the children left/right at (r'_i, r'_u), the
//! verifier samples sigma and continues at (sigma || r'_i, r'_u). Layer 1 ends at (r_idx, rho'');
//! the prover sends a~_t(rho'') for t < d and the verifier checks the padded leaf sum. Trees sharing n cycle variables batch all active
//! layers at equal distance from the root. Each uses its own coefficient and child-folding challenge.

use crate::zkvm::columns::ColumnMap;
use crate::field::eq::{eq_eval, eq_table, eq_table_par};
use crate::protocol::*;
use crate::subprotocols::sumcheck::gruen_round;
use crate::zkvm::witness::Planes;
use rayon::prelude::*;

mod addr;
mod hist;
mod merge;
mod prove;
mod root;
mod sparse_cycles;
mod values;
mod verify;

pub(crate) use addr::addresses;
pub use merge::{merge_prove, merge_verify};
use addr::*;
use hist::*;
use prove::*;
use root::*;
use values::*;
use verify::*;

const G_ROUND: u32 = 2; // loss 3
/// σ_l and the next layer's γ are squeezed back to back with nothing absorbed between them, so
/// they form one oracle query of loss 2 (fiat-shamir.md, squeeze runs): 1 grinding bit. The last
/// layer's σ is followed by the leaf values; it keeps the same site for uniformity.
const G_SIGMA: u32 = 1; // σ loss 1; with the following γ, run loss 2

fn log_d(d: usize) -> usize {
    d.next_power_of_two().trailing_zeros() as usize
}

/// Prove trees with the same cycle dimension in non-increasing order of depth.
pub fn prove<P: ProverTr>(tr: &mut P, planes: &Planes, map: &ColumnMap, claims: &[EqAddrClaim]) -> Result<Vec<Claim>> {
    prove_with_leaves(tr, planes, map, claims, None, None)
}

/// A general row weight of a tree's root layer (R6): W(u) = Σ_k s_k eq(p_k, u) + c on u ∈ {0,1}^n,
/// `terms` = (p_k, s_k), all p_k of length n. Its multilinear extension is the same formula, which
/// the verifier evaluates at the root layer's end point.
#[derive(Clone, Debug, PartialEq)]
pub struct RootWeight {
    pub terms: Vec<(Vec<K>, K)>,
    pub constant: K,
}

impl RootWeight {
    /// W̃(r).
    pub fn eval(&self, r: &[K]) -> K {
        self.terms.iter().fold(self.constant, |a, (p, s)| a + *s * eq_eval(p, r))
    }

    /// γ W(u) for u < 2^n, each term as a split eq (its scale folded into the high factor).
    fn table(&self, n: usize, gamma: K) -> Vec<K> {
        let split = n / 2;
        let mask = (1usize << split) - 1;
        let parts: Vec<(Vec<K>, Vec<K>)> = self
            .terms
            .iter()
            .map(|(p, s)| {
                assert_eq!(p.len(), n, "root weight arity");
                let hi = eq_table(&p[split..]).into_iter().map(|h| gamma * *s * h).collect();
                (eq_table(&p[..split]), hi)
            })
            .collect();
        let c = gamma * self.constant;
        crate::runtime::pool::collect(1 << n, |u| parts.iter().fold(c, |a, (lo, hi)| a + lo[u & mask] * hi[u >> split]))
    }
}

/// An address claim whose root layer has a general row weight: Σ_u W(u) RA_rho(u) = value over
/// u ∈ {0,1}^n, RA_rho(u) = prod_t eq(rho_t, a_t(u)) (the M Router's address claim, R6).
#[derive(Clone, Debug, PartialEq)]
pub struct WeightedAddrClaim {
    pub bits: Vec<usize>,
    pub rho: Vec<K>,
    pub weight: RootWeight,
    /// Cycle (row) variables.
    pub n: usize,
    pub value: K,
}

impl WeightedAddrClaim {
    /// The tree claim with a placeholder cycle point (the root layer uses `weight` instead).
    fn as_tree_claim(&self) -> EqAddrClaim {
        EqAddrClaim { bits: self.bits.clone(), rho: self.rho.clone(), point: vec![zero(); self.n], value: self.value }
    }
}

/// Prove one tree whose root claim has a general row weight (R6). The root layer is a degree-3
/// sumcheck of Σ_u γ W(u) V(0, u) V(1, u) over the n row variables; the layers below are as in
/// [`prove`].
pub fn prove_weighted<P: ProverTr>(tr: &mut P, planes: &Planes, map: &ColumnMap, claim: &WeightedAddrClaim) -> Result<Vec<Claim>> {
    prove_with_leaves(tr, planes, map, &[claim.as_tree_claim()], None, Some(&claim.weight))
}

/// Verify [`prove_weighted`].
pub fn verify_weighted<V: VerifierTr>(tr: &mut V, map: &ColumnMap, claim: &WeightedAddrClaim) -> Result<Vec<Claim>> {
    if claim.weight.terms.iter().any(|(p, _)| p.len() != claim.n) {
        return Err(Error::Reject("product tree root weight arity"));
    }
    verify_steps(tr, map, &[claim.as_tree_claim()], Some(&claim.weight))
}

/// [`prove`] with the trees' per-cycle addresses already gathered by the caller: `addrs[i]` must be
/// `addresses(planes, &claims[i].bits)` (Shout's fetch pass gathers its tree's program counters).
pub fn prove_at<P: ProverTr>(tr: &mut P, planes: &Planes, map: &ColumnMap, claims: &[EqAddrClaim], addrs: Vec<Vec<u32>>) -> Result<Vec<Claim>> {
    assert_eq!(addrs.len(), claims.len(), "one address vector per tree");
    debug_assert!(addrs.iter().zip(claims).all(|(a, c)| *a == addresses(planes, &c.bits)), "addresses of the claims' bits");
    prove_with_leaves(tr, planes, map, claims, Some(addrs), None)
}

/// Trees finishing at the same layer share the cycle suffix of its round challenges.
/// Group identical ordered column lists so each such opening is sent and discharged once.
fn leaf_groups(claims: &[EqAddrClaim]) -> Vec<Vec<usize>> {
    let mut groups: Vec<Vec<usize>> = Vec::new();
    for (i, c) in claims.iter().enumerate() {
        if let Some(group) = groups.iter_mut().find(|g| claims[g[0]].bits == c.bits) {
            group.push(i);
        } else {
            groups.push(vec![i]);
        }
    }
    groups
}

/// The trees of a lockstep batch (depths `dds`, deepest first) that finished their last layer at step s - 1 and open
/// their leaves at step s; the trees before them (`start` of them) are still active at step s.
fn finished(dds: &[usize], s: usize) -> std::ops::Range<usize> {
    dds.iter().take_while(|&&d| d > s).count()..dds.iter().take_while(|&&d| d >= s).count()
}

/// A lockstep batch of trees: every claim on n cycle variables, depths (log2 D) non-increasing (deepest first).
fn check_lockstep(claims: &[EqAddrClaim]) -> Result<(Vec<usize>, usize)> {
    let first = claims.first().ok_or(Error::Reject("product tree group empty"))?;
    let n = first.point.len();
    let dds: Vec<usize> = claims.iter().map(|c| log_d(c.bits.len())).collect();
    if claims.iter().any(|c| c.bits.is_empty()) || dds.iter().any(|&d| d < 1) || dds.windows(2).any(|w| w[1] > w[0]) {
        return Err(Error::Reject("product tree group width"));
    }
    if claims.iter().any(|c| c.point.len() != n || c.rho.len() != c.bits.len()) {
        return Err(Error::Reject("product tree claim arity"));
    }
    Ok((dds, n))
}

/// An eq pass over `pairs` cycle pairs (no table output, `comps` components per instance) whose pairs `tail` all
/// hold the planes' tail row: `fill` at the tail's first pair gives their values, and their blocks are skipped.
fn tail_eq_pass<F>(rests: &[&[K]], comps: usize, pairs: usize, tail: &std::ops::Range<usize>, fill: F) -> Vec<K>
where
    F: Fn(usize, &mut [u128], &mut [K]) + Sync,
{
    let mut tv = Vec::new();
    if !tail.is_empty() {
        tv = vec![zero(); comps * rests.len()];
        fill(tail.start, &mut [], &mut tv);
    }
    let pt = (!tv.is_empty()).then(|| crate::subprotocols::sumcheck::PassTail { pairs: tail.clone(), vals: &tv });
    crate::subprotocols::sumcheck::eq_pass_tail(rests, comps, pairs, &mut [], 0, pt, fill).0
}

/// Verify a batch of trees; returns the Mosaic claims on the bits.
pub fn verify<V: VerifierTr>(tr: &mut V, map: &ColumnMap, claims: &[EqAddrClaim]) -> Result<Vec<Claim>> {
    verify_steps(tr, map, claims, None)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::zkvm::circuit::Circuit;
    use crate::zkvm::prover::testkit::{prove_verify, verify_narg};

    #[test]
    fn indexed_and_dense_trees_send_the_same_transcript() {
        let circuit = Circuit::jolt(24, 22).unwrap();
        let map = ColumnMap::new(&circuit);
        let base = circuit
            .blocks
            .iter()
            .find(|b| b.name == "direct.rest0")
            .unwrap()
            .base;
        let cols = 1 << circuit.z_bits;
        let words = 128;
        let n = 13;
        let mut rng = TestRng(831);
        let mut matrix = vec![0u64; cols * words];
        let patterns = [rng.next_u64(), rng.next_u64()];
        for (w, chunk) in matrix.chunks_exact_mut(cols).enumerate() {
            chunk[base] = patterns[w % 2];
            chunk[base + 1] = !patterns[w % 2];
            for v in &mut chunk[base + 2..base + 23] {
                *v = rng.next_u64();
            }
        }
        // Adjacent exceptions share a pair. The last exception survives all high folds.
        matrix[base] ^= 3;
        matrix[(words - 1) * cols + base + 1] ^= 1 << 63;
        let planes = Planes::dense(cols, words, matrix);
        let mut claims = Vec::new();
        // The indexed shallow tree finishes first. The next layer still needs a
        // pair-coded dense tree and a wide dense tree with per-cycle addresses.
        for (start, width) in [(base + 6, 17), (base + 2, 4), (base, 2)] {
            let bits: Vec<_> = (start..start + width).collect();
            let point = rng.ks(n);
            let rho = rng.ks(width);
            let values = eq_table(&rho);
            let value = eq_table(&point)
                .into_iter()
                .zip(addresses(&planes, &bits))
                .fold(zero(), |v, (w, a)| v + w * values[a as usize]);
            claims.push(EqAddrClaim {
                bits,
                rho,
                point,
                value,
            });
        }
        assert!(sparse_cycles::SparseCycles::from_planes(&planes, &claims[0].bits).is_none());
        assert!(sparse_cycles::SparseCycles::from_planes(&planes, &claims[1].bits).is_none());
        assert!(sparse_cycles::SparseCycles::from_planes(&planes, &claims[2].bits).is_some());
        let proof = |dense| {
            crate::zkvm::witness::inherit_dense_passes(dense, || {
                let (proved, verified, bytes) = prove_verify(
                    |tr| prove(tr, &planes, &map, &claims),
                    |tr| verify(tr, &map, &claims),
                );
                assert_eq!(proved.unwrap(), verified.unwrap());
                bytes
            })
        };
        assert_eq!(proof(false), proof(true));
    }

    #[test]
    fn mixed_depths_authenticate_both_roots_using_the_shared_offset_bits() {
        let circuit = Circuit::jolt(24, 22).unwrap();
        let map = ColumnMap::new(&circuit);
        let base = circuit.blocks.iter().find(|b| b.name == "direct.rest0").unwrap().base;
        let cols = 1 << circuit.z_bits;
        let n = 6;
        let mut rng = TestRng(53);
        let words: Vec<_> = (0..cols).map(|_| rng.next_u64()).collect();
        let mut roots = Vec::new();
        // RAM, shift, load and store. Load and store use different address challenges on the same bits.
        for (start, width) in [(8, 24), (2, 6), (0, 3), (0, 3)] {
            let bits: Vec<_> = (base + start..base + start + width).collect();
            let rho = rng.ks(width);
            let point = rng.ks(n);
            let mut value = zero();
            for (u, e) in eq_table(&point).into_iter().enumerate() {
                let address = bits.iter().map(|&z| K::from_raw(((words[z] >> u) & 1) as u128));
                value += e * rho.iter().zip(address).map(|(&r, bit)| eq1(r, bit)).fold(one(), |a, b| a * b);
            }
            roots.push(EqAddrClaim { bits, rho, point, value });
        }
        let planes = Planes::dense(cols, 1, words);
        let (proved, verified, proof) = prove_verify(
            |tr| prove(tr, &planes, &map, &roots),
            |tr| verify(tr, &map, &roots),
        );
        let leaves = verified.unwrap();
        assert_eq!(leaves, proved.unwrap());
        assert_eq!(leaves.len(), 24 + 6 + 3);
        for (i, root) in roots.iter().enumerate() {
            let mut changed = roots.clone();
            changed[i].value += one();
            assert!(verify_narg(&proof, |tr| verify(tr, &map, &changed)).is_err());
            changed[i].value = root.value;
            changed[i].rho[0] += one();
            assert_eq!(verify_narg(&proof, |tr| verify(tr, &map, &changed)),
                       Err(Error::Reject("product tree leaf opening")));
        }
    }
}
