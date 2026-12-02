//! Route M-extension rows to CPU cycles inside the operand definition layer (M7–M8, M16).

#[cfg(all(target_arch = "x86_64", target_feature = "avx512f", target_feature = "avx512bw", target_feature = "vpclmulqdq"))]
mod fold_x86;

pub(super) mod cycle_sumcheck;
use cycle_sumcheck::{pair_part, router_t_phase};
use crate::circuit::Circuit;
use crate::columns::{ColumnMap, Component};
use crate::eq::{eq_eval, eq_table};
use crate::protocol::*;
use crate::tree::{RootWeight, WeightedAddrClaim};
use crate::witness::Planes;

const G_T: u32 = 1; // degree 2: loss 2

/// The CPU source blocks of the M Router in ascending CPU z (M7 step 2): D.rest0, rv1, rv2, wv,
/// rom3; and the M block each one feeds.
const SOURCES: [(&str, Segment); 5] = [
    ("direct.rest0", Segment::MCc),
    ("virtual.rv1", Segment::MY),
    ("virtual.rv2", Segment::MX),
    ("virtual.wv", Segment::MW),
    ("virtual.rom3", Segment::MK),
];

/// The CPU blocks compact planes store besides the inputs and the direct blocks
/// ([`crate::witness::generate_compact`]): the M Router's source blocks (it reads them at the cycles
/// τ(j), in place) and the RAM address (every product tree pass over it would otherwise rebuild the
/// adder's operands).
pub fn stored_cpu_blocks() -> Vec<&'static str> {
    SOURCES.iter().map(|(name, _)| *name).chain(["virtual.ramaddr"]).collect()
}

/// The `SOURCES` index of the single table's block `seg` (compile-time).
const fn source_of(seg: Segment) -> usize {
    let mut i = 0;
    while i < SOURCES.len() {
        if SOURCES[i].1 as usize == seg as usize {
            return i;
        }
        i += 1;
    }
    panic!("not a Router block");
}

/// The pair table's Router blocks (bitz.md M16): each reads the source its single-table counterpart reads (PX as MX:
/// rv2, PY as MY: rv1, PW as MW: wv, PK as MK: rom3; no cc).
const PAIR_SOURCES: [(usize, Segment); 4] = [
    (source_of(Segment::MY), Segment::PY),
    (source_of(Segment::MX), Segment::PX),
    (source_of(Segment::MW), Segment::PW),
    (source_of(Segment::MK), Segment::PK),
];

pub const ROUTED: [Segment; 9] = [Segment::MX, Segment::MY, Segment::MW, Segment::MCc, Segment::MK, Segment::PX, Segment::PY, Segment::PW, Segment::PK];

/// The row variables of the Router's tables: [ℓ, ℓ′] (ℓ′ = `NO_TABLE` without a pair table).
pub type TableRowBits = [usize; 2];

/// The M tables the Router reads (prover): the single table's τ, the pair table's τ′ (empty without one),
/// and their row variables.
#[derive(Clone, Copy)]
pub struct RouterTables<'a> {
    pub tau: &'a [u32],
    pub ptau: &'a [u32],
    pub ls: TableRowBits,
}

impl<'a> RouterTables<'a> {
    fn taus(&self) -> [&'a [u32]; 2] {
        [self.tau, self.ptau]
    }
}

/// Whether the parameters have a pair table.
fn has_pairs(ls: TableRowBits) -> bool {
    ls[1] != crate::mtable::NO_TABLE
}

/// (z base, width) of each source block in the CPU circuit, in `SOURCES` order.
pub(super) fn source_blocks(c: &Circuit) -> Vec<(usize, usize)> {
    let v: Vec<(usize, usize)> = SOURCES
        .iter()
        .map(|(name, _)| {
            let b = c.blocks.iter().find(|b| b.name == *name).unwrap_or_else(|| panic!("block {name}"));
            (b.base, b.size)
        })
        .collect();
    assert!(v.windows(2).all(|p| p[0].0 < p[1].0), "sources in ascending z");
    v
}

/// The table (0: single, 1: pair) and source index of an M Router claim, with the claim's (ρ, r) split.
pub(super) fn parse_claim<'a>(c: &'a Claim, ls: TableRowBits, widths: &[usize]) -> Result<(usize, usize, &'a [K], &'a [K])> {
    let Poly::Virtual(seg) = c.poly else { return Err(Error::Reject("M Router claim")) };
    let (table, s) = match SOURCES.iter().position(|(_, m)| *m == seg) {
        Some(s) => (0, s),
        None => match PAIR_SOURCES.iter().find(|(_, m)| *m == seg) {
            Some(&(s, _)) if has_pairs(ls) => (1, s),
            _ => return Err(Error::Reject("M Router claim block")),
        },
    };
    let lw = widths[s].trailing_zeros() as usize;
    if c.point.len() != lw + ls[table] {
        return Err(Error::Reject("M Router claim arity"));
    }
    let (rho, r) = c.point.split_at(lw);
    Ok((table, s, rho, r))
}

/// Output of the M Router: the Mosaic claim on D.rest0, the pool claims (rv1, rv2, wv, rom3)
/// and the weighted address claim Σ_j E(j) RA_{r_t}(j) on the bits τ_0..τ_{n−1} of M.T,
/// which Trees M proves with E as its root layer's row weight (R6). With a pair table (bitz.md M16)
/// the t phase's final value e_t splits into the single table's part (`addr`) and the pair table's
/// (`pair_addr`, on the bits of P.T), which the prover sends; each table's tree proves its part.
#[must_use = "the weighted address claims must be proved (tree::prove_weighted / tree::verify_weighted)"]
pub struct MRouterOut {
    pub rest0: Claim,
    pub pool: Vec<Claim>,
    pub addr: WeightedAddrClaim,
    pub pair_addr: Option<WeightedAddrClaim>,
}

/// The pair table's τ′ columns in its circuit ([`Circuit::pair_table`]): bits 0..n of p.T.
pub fn pair_tau_bits(n: usize) -> Vec<usize> {
    let bits = &Circuit::pair_table().segments["p.T"];
    assert!(n <= bits.len(), "τ′ has {} bits", bits.len());
    bits[..n].to_vec()
}

/// The κ draws and outputs (M7 steps 4, 5), shared by prover and verifier. `e_t` is the t phase's final
/// value; with a pair table, `e_p` is the pair table's part of it (sent by the prover).
#[allow(clippy::too_many_arguments)]
fn router_outputs(kappa6: &[K], kappa4: &[K], zeta: &[K], widths: &[usize], r_t: &[K], (mc, n): (&Circuit, usize), [weight, pweight]: [RootWeight; 2], ls: TableRowBits, e_t: K, e_p: Option<K>) -> MRouterOut {
    let mut out = Vec::new();
    let mut at = 0;
    for (s, &w) in widths.iter().enumerate() {
        let kap = if w == 64 { kappa6 } else { kappa4 };
        let e = eq_table(kap);
        let value = (0..w).fold(zero(), |acc, f| acc + e[f] * zeta[at + f]);
        let mut point = kap.to_vec();
        point.extend_from_slice(r_t);
        let poly = match s {
            0 => Poly::Committed(Component::Rest0),
            1 => Poly::Virtual(Segment::Rv1),
            2 => Poly::Virtual(Segment::Rv2),
            3 => Poly::Virtual(Segment::Wv),
            _ => Poly::Virtual(Segment::Rom3),
        };
        out.push(Claim { poly, point, value });
        at += w;
    }
    let rest0 = out.remove(0);
    let e_s = e_t - e_p.unwrap_or(zero());
    let addr = WeightedAddrClaim { bits: tau_bits(mc, n), rho: r_t.to_vec(), weight, n: ls[0], value: e_s };
    let pair_addr = e_p.map(|value| WeightedAddrClaim { bits: pair_tau_bits(n), rho: r_t.to_vec(), weight: pweight, n: ls[1], value });
    MRouterOut { rest0, pool: out, addr, pair_addr }
}

/// z_M columns of τ_0..τ_{n−1}.
pub fn tau_bits(mc: &Circuit, n: usize) -> Vec<usize> {
    mc.segments["m.T"][..n].to_vec()
}

/// The row weights of the Router's address claims (M7 step 4, R6; bitz.md M16), one per table: after
/// the t phase, e_t = Σ_tables Σ_j RA(r_t, j) E(j) with E(j) = Σ_r C_r eq(r, j) + γ_c eq(r_u, r_t),
/// one term per distinct row point r of the table's claims (first-occurrence order),
/// C_r = Σ_{i: r_i = r} γ_i Σ_f eq(ρ_i, f) ζ_{S(B_i), f}; the constant is the coverage pair's (its row
/// weight is 1 on every row of both tables). Shared by prover and verifier: both compute it from ζ.
fn router_weight(claims: &[Claim], gamma: &[K], ls: TableRowBits, widths: &[usize], zeta: &[K], (gamma_c, r_u): (K, &[K]), r_t: &[K]) -> Result<[RootWeight; 2]> {
    let offs: Vec<usize> = widths.iter().scan(0, |a, &w| {
        let o = *a;
        *a += w;
        Some(o)
    }).collect();
    let mut terms: [Vec<(Vec<K>, K)>; 2] = [Vec::new(), Vec::new()];
    for (c, &g) in claims.iter().zip(gamma) {
        let (table, s, rho, r) = parse_claim(c, ls, widths)?;
        let e = eq_table(rho);
        let v = g * (0..widths[s]).fold(zero(), |a, f| a + e[f] * zeta[offs[s] + f]);
        match terms[table].iter_mut().find(|(p, _)| p == r) {
            Some(t) => t.1 += v,
            None => terms[table].push((r.to_vec(), v)),
        }
    }
    let constant = gamma_c * eq_eval(r_u, r_t);
    Ok(terms.map(|terms| RootWeight { terms, constant }))
}

/// The M Router's batched claim Σ_i γ_i v_i + γ_c v_c (M7 step 1; γ = (γ_1..γ_m, γ_c)).
fn router_claim(claims: &[Claim], mcov: &Claim, gamma_all: &[K]) -> K {
    let (gamma, gamma_c) = (&gamma_all[..claims.len()], gamma_all[claims.len()]);
    claims.iter().zip(gamma).fold(gamma_c * mcov.value, |a, (c, &g)| a + g * c.value)
}

/// Checks of the Router's inputs shared by prover and verifier; returns r_u.
fn router_inputs<'a>(c: &Circuit, n: usize, ls: TableRowBits, claims: &[Claim], mcov: &'a Claim) -> Result<&'a [K]> {
    let widths: Vec<usize> = source_blocks(c).iter().map(|b| b.1).collect();
    if claims.is_empty() {
        return Err(Error::Reject("M Router inputs"));
    }
    for cl in claims {
        parse_claim(cl, ls, &widths)?;
    }
    coverage_point(mcov, n)
}

/// Every source column of the Router (D.rest0, rv1, rv2, wv, rom3), ascending CPU z.
fn router_columns(c: &Circuit) -> Vec<usize> {
    source_blocks(c).iter().flat_map(|&(b, w)| b..b + w).collect()
}

/// The Router's columns DL-B does not send (R3): whole blocks, ascending.
pub(crate) fn router_extra(c: &Circuit, map: &ColumnMap, dlb: &[Segment]) -> Vec<usize> {
    let sent = crate::dl::broadcast_source_columns(c, map, dlb);
    let blocks = source_blocks(c);
    let mut extra = Vec::new();
    for &(b, w) in &blocks {
        // A block DL-B sends whole is shared; otherwise the Router sends all of it.
        if !(b..b + w).all(|z| sent.binary_search(&z).is_ok()) {
            extra.extend(b..b + w);
        }
    }
    extra
}

/// The Router's ζ (272 values, ascending CPU z) from a joint stage's sent values.
fn joint_zeta(c: &Circuit, cols: &[usize], vals: &[K], extra: &[usize], extra_vals: &[K]) -> Vec<K> {
    router_columns(c)
        .into_iter()
        .map(|z| match extra.binary_search(&z) {
            Ok(i) => extra_vals[i],
            Err(_) => vals[cols.binary_search(&z).expect("router column sent by DL-B")],
        })
        .collect()
}

/// The Router's outputs after a joint stage: κ_6 and κ_4 are the stage's; claims the stage itself
/// outputs (rv1, rv2 at (κ_6 ‖ r′_B), same point and value) are not repeated.
/// The Router's ζ and row weights after a joint stage (shared by prover and verifier).
fn joint_weights<R>(out: &crate::dl::JointOut<R>, c: &Circuit, n: usize, ls: TableRowBits, claims: &[Claim], mcov: &Claim, extra: &[usize]) -> Result<(Vec<K>, [RootWeight; 2])> {
    let widths: Vec<usize> = source_blocks(c).iter().map(|b| b.1).collect();
    let r_u = coverage_point(mcov, n)?;
    let zeta = joint_zeta(c, &out.cols, &out.vals, extra, &out.extra_vals);
    let weights = router_weight(claims, &out.gamma[..claims.len()], ls, &widths, &zeta, (out.gamma[claims.len()], r_u), &out.point)?;
    Ok((zeta, weights))
}

#[allow(clippy::too_many_arguments)]
fn joint_router_outputs<R>(out: &crate::dl::JointOut<R>, mc: &Circuit, c: &Circuit, n: usize, ls: TableRowBits, (zeta, weights): (Vec<K>, [RootWeight; 2]), extra: &[usize], e_t: K, e_p: Option<K>) -> Result<MRouterOut> {
    let widths: Vec<usize> = source_blocks(c).iter().map(|b| b.1).collect();
    let mut mr = router_outputs(out.kappa(6), out.kappa(4), &zeta, &widths, &out.point, (mc, n), weights, ls, e_t, e_p);
    // The Router's claims on the blocks DL-B sends whole (rv1, rv2) are DL-B's own claims there
    // (same point, κ_6, values): drop them by block, not by comparing claims. The pool holds the
    // source blocks 1.. in order (D.rest0, block 0, is the Mosaic claim).
    let shared: Vec<bool> = source_blocks(c).iter().map(|&(b, _)| extra.binary_search(&b).is_err()).collect();
    let mut s = 0;
    mr.pool.retain(|cl| {
        s += 1;
        debug_assert!(!shared[s] || out.claims.contains(cl), "a shared Router claim is one of DL-B's");
        !shared[s]
    });
    Ok(mr)
}

/// R3: DL-B (on `dlb`, its `dlb_claims`) and the M Router's t phase in one sumcheck over the
/// cycles: one γ site (DL-B's coefficients, then the Router's m + 1), n rounds of degree 3 whose
/// polynomial is the sum of both, then DL-B's source values, the Router's columns DL-B does not
/// send (D.rest0, wv, rom3), and the κ sites κ_7, κ_6 (DL-B's) and κ_4. Returns DL-B's claims and
/// the Router's outputs (D.rest0, wv, rom3 and the weighted address claim; rv1 and rv2 are DL-B's
/// own outputs at the same point).
#[allow(clippy::too_many_arguments)]
pub fn router_with_dlb_prove<P: ProverTr>(
    tr: &mut P,
    c: &Circuit,
    mc: &Circuit,
    map: &ColumnMap,
    planes: &Planes,
    tabs: RouterTables,
    n: usize,
    (dlb, dlb_claims): (&[Segment], &[Claim]),
    claims: &[Claim],
    mcov: &Claim,
) -> Result<(Vec<Claim>, MRouterOut)> {
    let _sp = crate::timing::span("m.router");
    router_inputs(c, n, tabs.ls, claims, mcov)?;
    let extra = router_extra(c, map, dlb);
    let out = crate::dl::prove_broadcast_joint(tr, c, map, planes, dlb, dlb_claims, &extra, claims.len() + 1, |gamma_all, ch| router_t_phase(ch, c, planes, tabs, n, claims, mcov, gamma_all))?;
    let (r_t, e_t) = &out.companion;
    debug_assert_eq!(*r_t, out.point);
    let w = joint_weights(&out, c, n, tabs.ls, claims, mcov, &extra)?;
    // bitz.md M16: the pair table's part of e_t, for its own tree (the single table's is the rest).
    let e_p = has_pairs(tabs.ls).then(|| {
        let e_p = pair_part(&w.1[1], r_t, tabs.ptau);
        tr.send(&[e_p]);
        e_p
    });
    let mr = joint_router_outputs(&out, mc, c, n, tabs.ls, w, &extra, *e_t, e_p)?;
    Ok((out.claims, mr))
}

/// Verify [`router_with_dlb_prove`]: the Router's t-phase final claim is the joint rounds' final
/// claim minus DL-B's own final value; Trees M's root checks it (R6).
#[allow(clippy::too_many_arguments)]
pub fn router_with_dlb_verify<V: VerifierTr>(
    tr: &mut V,
    c: &Circuit,
    mc: &Circuit,
    map: &ColumnMap,
    (n, ls): (usize, TableRowBits),
    (dlb, dlb_claims): (&[Segment], &[Claim]),
    claims: &[Claim],
    mcov: &Claim,
) -> Result<(Vec<Claim>, MRouterOut)> {
    router_inputs(c, n, ls, claims, mcov)?;
    let extra = router_extra(c, map, dlb);
    let out = crate::dl::verify_broadcast_joint(tr, c, map, dlb, dlb_claims, &extra, claims.len() + 1, |gamma_all| Ok(router_claim(claims, mcov, gamma_all)))?;
    let w = joint_weights(&out, c, n, ls, claims, mcov, &extra)?;
    let e_p = if has_pairs(ls) { Some(tr.recv(1)?[0]) } else { None };
    let mr = joint_router_outputs(&out, mc, c, n, ls, w, &extra, out.companion, e_p)?;
    Ok((out.claims, mr))
}

// ---------------------------------------------------------------------------------------------
// Coverage (M8), folded into the M Router
// ---------------------------------------------------------------------------------------------

/// The point r_u of the one claim on virtual.mcov (Spartan's Z_b, width 1): m̃cov(r_u) = v. The
/// claim is one more M Router input (M7, M8): since mcov(t) = Σ_j RA(t, j) on Boolean t (a parity,
/// in characteristic 2), v = Σ_{t,j} RA(t, j)·eq(r_u, t), a Router term with source eq(r_u, ·)
/// and row weight 1.
fn coverage_point(claim: &Claim, n: usize) -> Result<&[K]> {
    if claim.poly != Poly::Virtual(Segment::Mcov) || claim.point.len() != n {
        return Err(Error::Reject("coverage claim"));
    }
    Ok(&claim.point)
}
