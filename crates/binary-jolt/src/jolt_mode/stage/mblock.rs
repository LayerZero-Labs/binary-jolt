//! The M block of kind 1 (specs/binary-jolt/jolt/J13-fs.md J13.2 items 6-8): the RV64IMAC protocol's M stages
//! verbatim (rv64m.md M6-M10, bitz.md M9′ and M16, the RV64IMAC protocol's t rule), on the M circuit of the program key's operation set P and
//! the kind-1 CPU trace: M-Spartan, the product relation (BitZ), [C] the pair stage, DL-M1, DL-M2, [C] the single
//! table's row merge. The M Router's claims stay in the pool for DL-B (`stage::dl`, the RV64IMAC protocol's R3). Without M operations
//! (P = 0) there is no M block: the stage takes Spartan's mcov claim, which the verifier checks is 0. Pool tag:
//! `tag::MBLOCK`.

use crate::dl;
use crate::mstages;
use crate::mtable::{L_MIN, NO_TABLE};
use crate::protocol::{zero, Claim, Error, Result, Segment};
use crate::rom::MOp;
use crate::jolt_mode::types::{tag, Claims, Pool, PublicJ, WitnessJ};
use crate::jolt_mode::{ProverJ, VerifierJ};

/// rv64m.md M10: DL-M1 owns p, pp, hi, yn; DL-M2 owns a, b, lo, E, sg.
const DL_M1: [Segment; 4] = [Segment::MP, Segment::MPp, Segment::MHi, Segment::MYn];
const DL_M2: [Segment; 5] = [Segment::MA, Segment::MB, Segment::MLo, Segment::ME, Segment::MSg];

/// The M block's parameters against the key (the RV64IMAC protocol's `frontend::Public::check`, with P from the program key, J4.2 item
/// 5): the M circuit is the one of P (z_bits 11); ℓ = `NO_TABLE` iff P = 0, else `L_MIN` <= ℓ <= n − 1; a pair table
/// only for an operation set with MUL and MULHU, with `L_MIN` <= ℓ′ <= n; a specified BitZ profile.
pub fn check(pub_: &PublicJ) -> Result<()> {
    let (p, ops) = (pub_.params, pub_.key.ops);
    let m = &pub_.circuits.m;
    if m.m_ops != Some(ops) || m.z_bits != 11 {
        return Err(Error::Reject("M circuit of another op set"));
    }
    if m.m_table_n() != Some(p.n) {
        return Err(Error::Reject("M circuit of another n"));
    }
    let l_ok = if ops == 0 { p.l == NO_TABLE } else { p.l >= L_MIN && p.l < p.n };
    if !l_ok {
        return Err(Error::Reject("parameters (n, l)"));
    }
    let both = (1u16 << MOp::Mul.mop_bit()) | (1u16 << MOp::Mulhu.mop_bit());
    if p.lp != NO_TABLE && (ops & both != both || !(L_MIN..=p.n).contains(&p.lp)) {
        return Err(Error::Reject("parameters (n, l, l')"));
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
    if pub_.key.ops == 0 {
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
    push(pool, crate::spartan::prove(tr, mc, m.mplanes, p.l)?.claims);
    let shape = mstages::table_bitz_params(&p.bitz, p.l, p.lp != NO_TABLE).map_err(|_| Error::Witness("BitZ profile"))?;
    push(pool, mstages::mul_prove_with(tr, mc, m.mplanes, &shape)?);
    if let Some(pw) = m.pair {
        push(pool, mstages::pair_prove(tr, c, planes, pw.tau, p.lp, &p.bitz)?);
    }
    let m1 = claims_of(pool.take(&DL_M1));
    push(pool, dl::prove_broadcast_with(tr, mc, mmap, m.mplanes, &DL_M1, &m1, true)?.claims);
    let m2 = claims_of(pool.take(&DL_M2));
    push(pool, dl::prove_broadcast_with(tr, mc, mmap, m.mplanes, &DL_M2, &m2, true)?.claims);
    if mstages::row_merge(p.n, p.l, p.lp) {
        let single = claims_of(pool.take(&mstages::ROUTED_SINGLE));
        push(pool, mstages::merge_rows_prove(tr, c, planes, m.tau, p.l, &single)?);
    }
    Ok(())
}

pub fn verify<V: VerifierJ>(tr: &mut V, pub_: &PublicJ, pool: &mut Pool) -> Result<()> {
    check(pub_)?;
    let p = pub_.params;
    if pub_.key.ops == 0 {
        // No M operation: g_m = 0 on every cycle, so mcov is the public zero column.
        if pool.take_one(Segment::Mcov)?.value != zero() {
            return Err(Error::Reject("mcov claim without M operations"));
        }
        return Ok(());
    }
    let (c, mc, mmap) = (&pub_.circuits.cpu, &pub_.circuits.m, &pub_.circuits.mmap);
    push(pool, crate::spartan::verify(tr, mc, p.l, 0)?.claims);
    push(pool, mstages::mul_verify_with(tr, p.l, &mstages::table_bitz_params(&p.bitz, p.l, p.lp != NO_TABLE)?)?);
    if p.lp != NO_TABLE {
        push(pool, mstages::pair_verify(tr, p.lp, &p.bitz)?);
    }
    let m1 = claims_of(pool.take(&DL_M1));
    push(pool, dl::verify_broadcast_with(tr, mc, mmap, &DL_M1, &m1, true)?.claims);
    let m2 = claims_of(pool.take(&DL_M2));
    push(pool, dl::verify_broadcast_with(tr, mc, mmap, &DL_M2, &m2, true)?.claims);
    if mstages::row_merge(p.n, p.l, p.lp) {
        let single = claims_of(pool.take(&mstages::ROUTED_SINGLE));
        push(pool, mstages::merge_rows_verify(tr, c, p.l, &single)?);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::columns::Component;
    use crate::protocol::{mle, Poly, K};
    use crate::jolt_mode::testkit::{flip, prove_verify, verify_narg, Parts};

    /// Every committed claim the M block leaves for Mosaic equals the MLE of its M-table component, evaluated from
    /// the M planes directly (independent of the stages).
    fn check_committed_claims(parts: &Parts, pool: &Pool) -> usize {
        let (mc, map, l) = (&parts.circuits.m, &parts.circuits.mmap, parts.params.l);
        let mut checked = 0;
        for (_, c) in pool.committed() {
            let Poly::Committed(comp) = c.poly else { unreachable!() };
            assert!(Component::M_ROW.contains(&comp), "{comp:?}");
            let lw = comp.log_width();
            let mut cols = vec![usize::MAX; 1 << lw];
            for z in 0..1usize << mc.z_bits {
                if let Some((Poly::Committed(x), off, _)) = map.locate(z) {
                    if x == comp {
                        cols[off] = z;
                    }
                }
            }
            let table: Vec<K> = (0..1usize << (lw + l))
                .map(|i| {
                    let (off, row) = (i & ((1 << lw) - 1), i >> lw);
                    let bit = cols[off] != usize::MAX && (parts.mplanes.word(cols[off], row >> 6) >> (row & 63)) & 1 == 1;
                    K::from_raw(bit as u128)
                })
                .collect();
            assert_eq!(mle(&table, &c.point), c.value, "{comp:?}");
            checked += 1;
        }
        checked
    }

    fn run(parts: &Parts, seed_pool: impl Fn() -> Pool) -> (Result<Pool>, Result<Pool>, Vec<u8>) {
        let (public, witness) = (parts.public(), parts.witness());
        let (p, v, narg) = prove_verify(
            |tr| {
                let mut pool = seed_pool();
                prove(tr, &public, &witness, &mut pool).map(|_| pool)
            },
            |tr| {
                let mut pool = seed_pool();
                verify(tr, &public, &mut pool).map(|_| pool)
            },
        );
        (p, v, narg)
    }

    #[test]
    fn the_m_block_proves_and_its_claims_are_true() {
        for (n, seed) in [(10, 3u64), (11, 5)] {
            let parts = Parts::from_rv64imac(crate::testkit::fixture_m(n, seed));
            assert_ne!(parts.key.ops, 0);
            let (p, v, narg) = run(&parts, Pool::default);
            let (p, v) = (p.unwrap(), v.unwrap());
            assert_eq!(format!("{p:?}"), format!("{v:?}"), "prover and verifier pools");
            assert!(check_committed_claims(&parts, &v) > 0);
            // The pool holds the M Router's claims for DL-B and nothing for DL-M1/M2.
            let mut rest = v.clone();
            assert!(!rest.take(&mstages::ROUTED).is_empty());
            assert!(rest.take(&DL_M1).is_empty() && rest.take(&DL_M2).is_empty());
            // A flipped proof byte is rejected (or changes the claims).
            let public = parts.public();
            let bad = verify_narg(&flip(&narg, narg.len() / 2, 3), |tr| {
                let mut pool = Pool::default();
                verify(tr, &public, &mut pool).map(|_| pool)
            });
            assert!(bad.map_or(true, |b| format!("{b:?}") != format!("{v:?}")));
        }
    }

    #[test]
    fn the_pair_table_and_row_merge_run_when_the_parameters_have_them() {
        // Design C (bitz.md M16): MUL/MULHU pairs in the body and a forced pair table of 2^10 slots, so the pair stage
        // runs; the single table's row merge is forced on and off (`mstages::MERGE_OVERRIDE`).
        let n = 12;
        let target = (1usize << n) - (1 << n) / 8 - 4;
        let words = crate::testkit::random_program_pairs(0xC0FFEE, target, 4, &MOp::ALL, 1);
        let f = crate::testkit::fixture_words_pairs(n, words, None, Some(10));
        assert_eq!(f.lp, 10, "a forced pair table");
        assert!(f.pt.m >= 2, "{} live pairs", f.pt.m);
        let parts = Parts::from_rv64imac(f);
        assert!(parts.pair.is_some());
        let mut routed = Vec::new();
        for merge in [true, false] {
            mstages::MERGE_OVERRIDE.with(|c| c.set(Some(merge)));
            let (p, v, _) = run(&parts, Pool::default);
            mstages::MERGE_OVERRIDE.with(|c| c.set(None));
            let (p, v) = (p.unwrap(), v.unwrap());
            assert_eq!(format!("{p:?}"), format!("{v:?}"), "merge = {merge}");
            assert!(check_committed_claims(&parts, &v) > 0);
            let mut rest = v.clone();
            assert!(!rest.take(&[Segment::PX, Segment::PY, Segment::PW, Segment::PK]).is_empty(), "the pair stage's claims");
            // The distinct row points (the last ℓ coordinates) of the single table's Router claims.
            let l = parts.params.l;
            let mut points: Vec<String> =
                rest.take(&mstages::ROUTED_SINGLE).into_iter().map(|(_, c)| format!("{:?}", &c.point[c.point.len() - l..])).collect();
            points.sort();
            points.dedup();
            routed.push(points.len());
        }
        // The merge puts the single table's Router claims at one row point; without it they sit at several.
        assert!(routed[0] == 1 && routed[1] > 1, "row points with and without the merge: {routed:?}");
    }

    fn mcov(value: u128) -> impl Fn() -> Pool {
        move || {
            let mut pool = Pool::default();
            let c = Claim { poly: Poly::Virtual(Segment::Mcov), point: vec![], value: K::from_raw(value) };
            pool.push(tag::SPARTAN, Claims { claims: vec![c], ..Claims::default() });
            pool
        }
    }

    #[test]
    fn without_m_operations_the_block_checks_mcov_only() {
        let parts = Parts::from_rv64imac(crate::testkit::fixture(10, 1));
        assert_eq!((parts.key.ops, parts.params.l), (0, NO_TABLE));
        let (p, v, narg) = run(&parts, mcov(0));
        assert!(p.is_ok() && v.is_ok() && narg.is_empty());
        // A nonzero mcov claim without M operations is rejected.
        let (_, v, _) = run(&parts, mcov(1));
        assert_eq!(v.unwrap_err(), Error::Reject("mcov claim without M operations"));
    }

    #[test]
    fn parameter_refusals() {
        let base = || Parts::from_rv64imac(crate::testkit::fixture_m(10, 3));
        let mut parts = base();
        parts.params.l = parts.params.n;
        assert_eq!(check(&parts.public()), Err(Error::Reject("parameters (n, l)")));
        let mut parts = base();
        parts.key.ops ^= 1u16 << MOp::Mulw.mop_bit();
        assert_eq!(check(&parts.public()), Err(Error::Reject("M circuit of another op set")));
        let mut parts = base();
        parts.params.lp = parts.params.n + 1;
        assert!(check(&parts.public()).is_err());
        // The prover reports the same failures as witness errors, before any message.
        let mut parts = base();
        parts.params.l = NO_TABLE;
        let (p, v, narg) = run(&parts, Pool::default);
        assert!(matches!(p, Err(Error::Witness(_))) && matches!(v, Err(Error::Reject(_))) && narg.is_empty());
    }
}
