//! The M block of Jolt (specs/binary-jolt/jolt/J13-fs.md J13.2 items 6-8): the RV64IMAC protocol's M stages
//! verbatim (rv64m.md M6-M10, bitz.md M9′ and M16, the RV64IMAC protocol's t rule), on the M circuit of the program key's operation set P and
//! the kind-1 CPU trace: M-Spartan, the product relation (BitZ), [C] the pair stage, DL-M1, DL-M2, [C] the single
//! table's row merge. The M Router's claims stay in the pool for DL-B (`stage::definition_layers`, the RV64IMAC protocol's R3). Without an M
//! table (ℓ = `NO_TABLE`: P = 0, or a run with no M cycle) there is no M block: the stage takes Spartan's mcov claim,
//! which the verifier checks is 0. Pool tag: `tag::MBLOCK`.

use crate::subprotocols::dl;
use crate::subprotocols::mtable::{product, row_merge};
use crate::subprotocols::mtable::{L_G_MIN, L_MIN, NO_TABLE};
use crate::protocol::{zero, Claim, Error, Result, Segment};
use crate::zkvm::rom::MOp;
use crate::zkvm::prover::types::{tag, Claims, Pool, PublicJ, WitnessJ};
use crate::zkvm::prover::{ProverJ, VerifierJ};

/// rv64m.md M10: DL-M1 owns p, pp, hi, yn; DL-M2 owns a, b, lo, E, sg.
const DL_M1: [Segment; 4] = [Segment::MP, Segment::MPp, Segment::MHi, Segment::MYn];
const DL_M2: [Segment; 5] = [Segment::MA, Segment::MB, Segment::MLo, Segment::ME, Segment::MSg];

/// The M block's parameters against the key (the RV64IMAC protocol's `frontend::Public::check`, with P from the program key, J4.2 item
/// 5): the M circuit is the one of P (z_bits 11); ℓ = `NO_TABLE` (no M table) for every P, the only choice for P = 0,
/// or `L_MIN` <= ℓ <= n for P ≠ 0 (J2.3: this frontend admits ℓ = 0 for every P, while the RV64IMAC protocol
/// keeps ℓ = 0 iff P = 0); a pair table only beside an M table and for an operation set with MUL and MULHU, with
/// `L_MIN` <= ℓ′ <= n; the general-row prefix (J2.3, J10.2) `L_G_MIN` <= ℓ_g <= ℓ with an M table and
/// ℓ_g = `NO_TABLE` without one; a specified BitZ profile.
pub fn check(pub_: &PublicJ) -> Result<()> {
    let (p, ops) = (pub_.params, pub_.key.ops);
    let m = &pub_.circuits.m;
    if m.m_ops != Some(ops) || m.z_bits != 11 {
        return Err(Error::Reject("M circuit of another op set"));
    }
    if m.m_table_n() != Some(p.n) {
        return Err(Error::Reject("M circuit of another n"));
    }
    let l_ok = p.l == NO_TABLE || (ops != 0 && p.l >= L_MIN && p.l <= p.n);
    if !l_ok {
        return Err(Error::Reject("parameters (n, l)"));
    }
    let both = (1u16 << MOp::Mul.mop_bit()) | (1u16 << MOp::Mulhu.mop_bit());
    if p.lp != NO_TABLE && (p.l == NO_TABLE || ops & both != both || !(L_MIN..=p.n).contains(&p.lp)) {
        return Err(Error::Reject("parameters (n, l, l')"));
    }
    let l_g_ok = if p.l == NO_TABLE { p.l_g == NO_TABLE } else { (L_G_MIN..=p.l).contains(&p.l_g) };
    if !l_g_ok {
        return Err(Error::Reject("parameters (l, l_g)"));
    }
    p.bitz.check()
}

fn claims_of(taken: Vec<(&'static str, Claim)>) -> Vec<Claim> {
    taken.into_iter().map(|(_, c)| c).collect()
}

fn push(pool: &mut Pool, claims: Vec<Claim>) {
    pool.push(tag::MBLOCK, Claims { claims, ..Claims::default() });
}

pub fn prove<P: ProverJ>(tr: &mut P, pub_: &PublicJ, wit: &WitnessJ, pool: &mut Pool) -> Result<()> {
    check(pub_).map_err(|e| match e {
        Error::Reject(what) => Error::Witness(what),
        e => e,
    })?;
    let p = pub_.params;
    if p.l == NO_TABLE {
        // Spartan's mcov claim (honestly 0) is checked by the verifier only.
        pool.take_one(Segment::Mcov)?;
        return Ok(());
    }
    let (c, mc, mmap) = (&pub_.circuits.cpu, &pub_.circuits.m, &pub_.circuits.mmap);
    let cpu = wit.cpu.planes();
    let (planes, m) = (&*cpu, &wit.m);
    let rows = 1usize << p.l;
    if m.mplanes.words * 64 != rows || m.tau.len() != rows {
        return Err(Error::Witness("M table size differs from 2^l"));
    }
    let pair_ok = match m.pair {
        None => p.lp == NO_TABLE,
        Some(pw) => p.lp != NO_TABLE && pw.tau.len() == 1 << p.lp && pw.planes.words * 64 == 1 << p.lp,
    };
    if !pair_ok {
        return Err(Error::Witness("pair table size differs from 2^l'"));
    }
    push(pool, crate::subprotocols::spartan::prove(tr, mc, m.mplanes, p.l)?.claims);
    let shape = product::table_bitz_params(&p.bitz, p.l, p.lp != NO_TABLE).map_err(|_| Error::Witness("BitZ profile"))?;
    push(pool, product::mul_prove(tr, mc, m.mplanes, &shape)?);
    if let Some(pw) = m.pair {
        push(pool, product::pair_prove(tr, c, planes, pw.tau, p.lp, &p.bitz)?);
    }
    let m1 = claims_of(pool.take(&DL_M1));
    push(pool, dl::prove_broadcast_with(tr, mc, mmap, m.mplanes, &DL_M1, &m1, true)?.claims);
    let m2 = claims_of(pool.take(&DL_M2));
    push(pool, dl::prove_broadcast_with(tr, mc, mmap, m.mplanes, &DL_M2, &m2, true)?.claims);
    if row_merge::should_merge(p.n, p.l, p.lp) {
        let single = claims_of(pool.take(&row_merge::ROUTED_SINGLE));
        push(pool, row_merge::merge_rows_prove(tr, c, planes, m.tau, p.l, &single)?);
    }
    Ok(())
}

pub fn verify<V: VerifierJ>(tr: &mut V, pub_: &PublicJ, pool: &mut Pool) -> Result<()> {
    check(pub_)?;
    let p = pub_.params;
    if p.l == NO_TABLE {
        // No M table: mcov is the public zero column, so CPU Spartan's m.cover row proves g_m = 0 on every cycle (no
        // guarded M cycle), whatever P is.
        if pool.take_one(Segment::Mcov)?.value != zero() {
            return Err(Error::Reject("mcov claim without an M table"));
        }
        return Ok(());
    }
    let (c, mc, mmap) = (&pub_.circuits.cpu, &pub_.circuits.m, &pub_.circuits.mmap);
    push(pool, crate::subprotocols::spartan::verify(tr, mc, p.l, 0)?.claims);
    push(pool, product::mul_verify(tr, p.l, &product::table_bitz_params(&p.bitz, p.l, p.lp != NO_TABLE)?)?);
    if p.lp != NO_TABLE {
        push(pool, product::pair_verify(tr, p.lp, &p.bitz)?);
    }
    let m1 = claims_of(pool.take(&DL_M1));
    push(pool, dl::verify_broadcast_with(tr, mc, mmap, &DL_M1, &m1, true)?.claims);
    let m2 = claims_of(pool.take(&DL_M2));
    push(pool, dl::verify_broadcast_with(tr, mc, mmap, &DL_M2, &m2, true)?.claims);
    if row_merge::should_merge(p.n, p.l, p.lp) {
        let single = claims_of(pool.take(&row_merge::ROUTED_SINGLE));
        push(pool, row_merge::merge_rows_verify(tr, c, p.l, &single)?);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::zkvm::prover::circuit::CircuitsJ;
    use crate::zkvm::prover::inputs::ProverInputs;

    /// §6.4(d) of the split-table design: with an M table, ℓ_g below L_G_MIN or above ℓ is refused and every ℓ_g between
    /// them is admitted; without one (P = 0, or P ≠ 0 on a run without M cycles), only ℓ_g = NO_TABLE.
    #[test]
    fn the_general_row_prefix_is_checked() {
        let mut parts = ProverInputs::stage_fixture(17);
        parts.key.ops = crate::zkvm::rom::MOP_ALL;
        parts.circuits = CircuitsJ::new(17, 20, 16, parts.key.ops, true).unwrap();
        parts.params.l = 12;
        for (l_g, admitted) in [(NO_TABLE, false), (L_G_MIN - 1, false), (L_G_MIN, true), (9, true), (12, true), (13, false)] {
            parts.params.l_g = l_g;
            match check(&parts.public()) {
                Ok(()) => assert!(admitted, "ℓ_g = {l_g} admitted"),
                Err(e) => assert!(!admitted && matches!(e, Error::Reject("parameters (l, l_g)")), "ℓ_g = {l_g}: {e:?}"),
            }
        }
        let mut none = ProverInputs::stage_fixture(17);
        assert_eq!((none.key.ops, none.params.l), (0, NO_TABLE));
        assert!(check(&none.public()).is_ok());
        none.params.l_g = L_G_MIN;
        assert!(matches!(check(&none.public()), Err(Error::Reject("parameters (l, l_g)"))));
        parts.params.l = NO_TABLE;
        parts.circuits = CircuitsJ::new(17, 20, 16, parts.key.ops, false).unwrap();
        for (l_g, admitted) in [(NO_TABLE, true), (L_G_MIN, false)] {
            parts.params.l_g = l_g;
            assert_eq!(check(&parts.public()).is_ok(), admitted, "P ≠ 0 without an M table, ℓ_g = {l_g}");
        }
    }

    /// rv64m.md M4: with an M table, L_MIN <= ℓ <= n (ℓ = n holds more than T/2 M cycles) and, with a pair table,
    /// L_MIN <= ℓ′ <= n; both are refused outside.
    #[test]
    fn the_m_table_is_at_most_the_trace() {
        let mut parts = ProverInputs::stage_fixture(17);
        parts.key.ops = crate::zkvm::rom::MOP_ALL;
        parts.circuits = CircuitsJ::new(17, 20, 16, parts.key.ops, true).unwrap();
        (parts.params.lp, parts.params.l_g) = (NO_TABLE, L_G_MIN);
        for (l, admitted) in [(L_MIN - 1, false), (L_MIN, true), (16, true), (17, true), (18, false)] {
            parts.params.l = l;
            match check(&parts.public()) {
                Ok(()) => assert!(admitted, "ℓ = {l} admitted at n = 17"),
                Err(e) => assert!(!admitted && matches!(e, Error::Reject("parameters (n, l)")), "ℓ = {l}: {e:?}"),
            }
        }
        parts.params.l = 17;
        for (lp, admitted) in [(L_MIN - 1, false), (L_MIN, true), (17, true), (18, false)] {
            parts.params.lp = lp;
            match check(&parts.public()) {
                Ok(()) => assert!(admitted, "ℓ′ = {lp} admitted at n = ℓ = 17"),
                Err(e) => assert!(!admitted && matches!(e, Error::Reject("parameters (n, l, l')")), "ℓ′ = {lp}: {e:?}"),
            }
        }
    }
}
