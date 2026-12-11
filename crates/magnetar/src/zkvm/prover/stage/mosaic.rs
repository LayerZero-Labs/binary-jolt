//! Mosaic on G (README 7.2 with the Jolt G layout and claim list) and the per-slot Mosaics of the
//! program and trusted-advice slots over their logical sizes (J10.4), in layout order; each returns its slot's one
//! bit claim, raised by zero padding to the slot's committed size (J10.4, J10.5). Takes the pool after Shout, which
//! must hold no virtual or address claim (`Pool::into_mosaic`).
//!
//! Order (J10.4, J13.2): G's Mosaic first, then the per-slot Mosaics of the precommitted slots in layout order
//! (program, then trusted advice); each slot's α is drawn after the previous slot's value was absorbed. The claims
//! returned are in layout order (program, trusted advice, trace), as the seam opens them.
//!
//! - **Trusted advice** (J7.3): its claims are on T, the whole slot (no suffix), over its logical n_T variables.
//! - **Program** (J9.3-J9.5): its claims are on Prog's components, placed by `ProgramPublic::place`: a component's point, then the bits of its base above its size. The layout's logical n_P must be
//!   the program key's (`ProgramPublic::n_p`), checked before anything is sent.
//! - **General-row prefix** (J10.2, J10.4): the M stages claim MR, MC1..MC4 on the whole single table; G commits them on
//!   their first 2^ℓ_g rows, so each such claim is moved to that prefix ([`prefix_claims`]) before G's Mosaic.

use crate::subprotocols::mosaic::slot_mosaic::{self, SlotLift};
use crate::subprotocols::mosaic::{batch_prove, batch_verify};
use crate::pcs::{BitClaim, SlotId, TRACE};
use crate::protocol::{one, Claim, Error, Poly, Result, K};
use crate::zkvm::columns::GLayout;
use crate::zkvm::prover::slots::{raised_claim, PROGRAM, TRUSTED};
use crate::zkvm::prover::types::{Pool, PublicJ, SlotClaim, SlotClaims, SlotPoly, WitnessJ};
use crate::zkvm::prover::{ProverJ, Side, VerifierJ};

/// One bit claim per slot of the layout, in layout order. G is `wit.slots.words` ([`prove_with_g`] when the caller
/// moved it out: `ProverInputs::take_g`, `e2e::prove`).
pub fn prove<P: ProverJ>(tr: &mut P, pub_: &PublicJ, wit: &WitnessJ, pool: Pool) -> Result<Vec<BitClaim>> {
    if wit.slots.words.is_empty() {
        return Err(Error::Witness("G was moved out of the witness (ProverInputs::take_g): Mosaic takes it as an argument"));
    }
    prove_with_g(tr, pub_, wit, &wit.slots.words, pool)
}

/// [`prove`] on G given apart from the witness (the proof owns it, `e2e::prove`).
pub fn prove_with_g<P: ProverJ>(tr: &mut P, pub_: &PublicJ, wit: &WitnessJ, g_words: &[u128], pool: Pool) -> Result<Vec<BitClaim>> {
    // The last frontend stage: release the tables the stages pooled, on success or error, before Mosaic maps its own,
    // as the RV64IMAC protocol's Mosaic does (`frontend::prove_mosaic`); none of them is read again, and the PCS opening that follows
    // allocates its own (otherwise held through the opening on large traces).
    let _pool = crate::runtime::pool::Session;
    crate::runtime::pool::clear();
    let (committed, slots) = pool.into_mosaic()?;
    unclaimed(pub_, &slots, Side::Prover)?;
    program_size(pub_, Side::Prover)?;
    let mut claims: Vec<Claim> = committed.into_iter().map(|(_, c)| c).collect();
    prefix_claims(&mut claims, &pub_.slots.g, Side::Prover)?;
    let g = batch_prove(tr, g_words, &claims, &pub_.slots.g)?;
    let mut out = Vec::with_capacity(pub_.slots.pcs.slots().len());
    for (id, log_carriers) in precommitted(pub_) {
        let (words, list) = if id == PROGRAM {
            (wit.slots.program.as_deref(), &slots.program)
        } else {
            (wit.slots.trusted.as_deref(), &slots.trusted)
        };
        let n_s = logical(pub_, id)?;
        let lifts = lifts(pub_, id, n_s, list, Side::Prover)?;
        let words = words.ok_or(Error::Witness("a precommitted slot's bits"))?;
        let (r_s, v_s) = slot_mosaic::prove_words(tr, words, n_s as usize, &lifts)?;
        out.push(raised(id, &r_s, v_s, log_carriers, Side::Prover)?);
    }
    out.push(raised(TRACE, &g.r_g, g.v_g, trace_log(pub_)?, Side::Prover)?);
    Ok(out)
}

pub fn verify<V: VerifierJ>(tr: &mut V, pub_: &PublicJ, pool: Pool) -> Result<Vec<BitClaim>> {
    let (committed, slots) = pool.into_mosaic()?;
    unclaimed(pub_, &slots, Side::Verifier)?;
    program_size(pub_, Side::Verifier)?;
    let mut claims: Vec<Claim> = committed.into_iter().map(|(_, c)| c).collect();
    prefix_claims(&mut claims, &pub_.slots.g, Side::Verifier)?;
    let g = batch_verify(tr, &claims, &pub_.slots.g)?;
    let mut out = Vec::with_capacity(pub_.slots.pcs.slots().len());
    for (id, log_carriers) in precommitted(pub_) {
        let list = if id == PROGRAM { &slots.program } else { &slots.trusted };
        let n_s = logical(pub_, id)?;
        let lifts = lifts(pub_, id, n_s, list, Side::Verifier)?;
        let (r_s, v_s) = slot_mosaic::verify(tr, n_s as usize, &lifts)?;
        out.push(raised(id, &r_s, v_s, log_carriers, Side::Verifier)?);
    }
    out.push(raised(TRACE, &g.r_g, g.v_g, trace_log(pub_)?, Side::Verifier)?);
    Ok(out)
}

/// The claims on the general-row prefix (MR, MC1..MC4) moved to the 2^ℓ_g rows G commits (J10.4), before the lift.
/// The M stages claim them on the whole single table, at a point (r_col, r_lo, r_hi) of exactly 6 + ℓ coordinates (any
/// other arity is refused); the rows from 2^ℓ_g on are zero, so the claimed value is v = P(r_col, r_lo) · eq(r_hi, 0)
/// with eq(r_hi, 0) = Π (1 + r_hi,i), and the claim becomes (r_col, r_lo) with value v · eq(r_hi, 0)^(-1). A point with
/// eq(r_hi, 0) = 0 (some r_hi,i = 1) is refused (it would leave P on the prefix unconstrained). With ℓ_g = ℓ it is the
/// identity. The same function on both sides.
pub(crate) fn prefix_claims(claims: &mut [Claim], g: &GLayout, side: Side) -> Result<()> {
    for c in claims.iter_mut() {
        let Poly::Committed(comp) = c.poly else { continue };
        if !comp.is_m_general() {
            continue;
        }
        if c.point.len() != comp.log_width() + g.l {
            return Err(fail(side, "a claim on R or a carry chain whose point is not the single table's"));
        }
        let keep = comp.log_width() + g.l_g;
        let eq = c.point[keep..].iter().fold(one(), |a, &r| a * (one() + r));
        let inv = jolt_algebra::Field::inverse(&eq).ok_or_else(|| fail(side, "a claim on R or a carry chain at eq(r_hi, 0) = 0"))?;
        c.point.truncate(keep);
        c.value *= inv;
    }
    Ok(())
}

/// [`raised_claim`], refused when the layout commits the slot below its logical size.
fn raised(id: SlotId, r_s: &[K], v_s: K, log_carriers: u32, side: Side) -> Result<BitClaim> {
    raised_claim(id, r_s, v_s, log_carriers).ok_or_else(|| fail(side, "a slot above its committed carriers"))
}

fn fail(side: Side, why: &'static str) -> Error {
    match side {
        Side::Prover => Error::Witness(why),
        Side::Verifier => Error::Reject(why),
    }
}

/// The precommitted slots of the layout, in layout order, with their committed sizes.
fn precommitted(pub_: &PublicJ) -> Vec<(SlotId, u32)> {
    pub_.slots.pcs.slots().iter().filter(|s| s.id != TRACE).map(|s| (s.id, s.log_carriers)).collect()
}

fn trace_log(pub_: &PublicJ) -> Result<u32> {
    let last = pub_.slots.pcs.slots().last().filter(|s| s.id == TRACE);
    Ok(last.ok_or(Error::Reject("the layout ends with the trace"))?.log_carriers)
}

/// A slot's logical size n_S (J10.1): n_P of the key, n_T of the trusted string.
fn logical(pub_: &PublicJ, id: SlotId) -> Result<u32> {
    let n_s = match id {
        PROGRAM => pub_.slots.n_p,
        TRUSTED => pub_.slots.n_t,
        _ => None,
    };
    n_s.ok_or(Error::Reject("a precommitted slot without its logical size"))
}

/// Claims on a slot the layout does not hold are refused, before anything is sent.
fn unclaimed(pub_: &PublicJ, slots: &SlotClaims, side: Side) -> Result<()> {
    let has = |id| pub_.slots.pcs.slot(id).is_some();
    let stray = |list: &[SlotClaim], id| !list.is_empty() && !has(id);
    if stray(&slots.program, PROGRAM) || stray(&slots.trusted, TRUSTED) {
        return Err(fail(side, "claims on a slot the layout does not hold"));
    }
    Ok(())
}

/// The slot's claims lifted to its n_S variables: trusted advice's are on the whole slot; the program's are placed by
/// [`place`], the component's point then the bits of its base above its size.
fn lifts(pub_: &PublicJ, id: SlotId, n_s: u32, list: &[SlotClaim], side: Side) -> Result<Vec<SlotLift>> {
    let n_s = n_s as usize;
    list.iter()
        .map(|c| {
            let (base, log) = match (id, c.poly) {
                (TRUSTED, SlotPoly::TrustedAdvice) => (0, n_s),
                (PROGRAM, SlotPoly::Program(_) | SlotPoly::ProgramImage) => place(pub_, c.poly, side)?,
                _ => return Err(fail(side, "a slot claim on another slot's polynomial")),
            };
            if c.point.len() != log || log > n_s || base % (1 << log) != 0 || (base >> log) >> (n_s - log) != 0 {
                return Err(fail(side, "a slot claim outside its component"));
            }
            let suffix = (0..n_s - log).map(|i| (base >> (log + i)) & 1 == 1).collect();
            Ok(SlotLift { point: c.point.clone(), suffix, value: c.value })
        })
        .collect()
}

/// Prog's placement of a component (base bit, log2 size): `ProgramPublic::place`, the
/// verifier's own (J9.3), never the proof's; a component Prog lacks is refused.
fn place(pub_: &PublicJ, poly: SlotPoly, side: Side) -> Result<(usize, usize)> {
    pub_.program.place(poly).ok_or_else(|| fail(side, "a program claim on a component Prog lacks"))
}

/// The layout's program slot has the program key's logical size n_P (`ProgramPublic::n_p`), and there is a program
/// slot exactly when the key commits the program.
fn program_size(pub_: &PublicJ, side: Side) -> Result<()> {
    let in_layout = pub_.slots.pcs.slot(PROGRAM).map(|_| pub_.slots.n_p);
    if in_layout.flatten() != pub_.program.n_p() || in_layout.is_some() != pub_.program.n_p().is_some() {
        return Err(fail(side, "the program slot's logical size is not the program key's"));
    }
    Ok(())
}

/// The first 2^n_S bits of a slot's committed carriers, as field elements (n_S < 7: part of the first carrier).
#[cfg(test)]
fn logical_bits(words: &[u128], n_s: u32) -> Result<Vec<K>> {
    let len = 1usize << n_s;
    if words.len() * 128 < len {
        return Err(Error::Witness("a slot's carriers below its logical size"));
    }
    Ok((0..len).map(|i| K::from_raw((words[i / 128] >> (i % 128)) & 1)).collect())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::zkvm::columns::{Component, GLayout};
    use crate::subprotocols::mosaic::lift;
    use crate::subprotocols::mtable::NO_TABLE;
    use crate::pcs::conformance::bit_mle;
    use crate::pcs::{Layout, Lifetime, Role, SlotSpec};
    use crate::protocol::{zero, TestRng};
    use crate::zkvm::prover::slots::SlotLayout;
    use crate::zkvm::prover::testkit::{prove_verify, rng, verify_narg};
    use crate::zkvm::prover::inputs::ProverInputs;
    use crate::zkvm::prover::types::{tag, Claims, SlotClaims};

    fn random_words(len: usize, seed: u64) -> Vec<u128> {
        let mut r = rng(seed);
        (0..len).map(|_| r.k().to_raw()).collect()
    }

    fn spec(id: SlotId, role: Role, lifetime: Lifetime, log_carriers: u32) -> SlotSpec {
        SlotSpec { id, role, lifetime, log_carriers, live_carriers: None }
    }

    /// A RV64IMAC fixture's parts, with a small Jolt G (n = 10, 2^11 carriers) of random bits and, when `trusted`, a
    /// trusted-advice slot of 64 bytes (n_T = 9 on 2^2 carriers, a synthetic committed size: the stage reads sizes from the layout).
    fn parts(trusted: bool) -> ProverInputs {
        let mut p = ProverInputs::stage_fixture(crate::pcs::N_MIN);
        let g = GLayout::new(10, NO_TABLE, NO_TABLE, NO_TABLE, None, None, None);
        let trace = spec(TRACE, Role::Trace, Lifetime::Proof, g.n_g as u32 - 7);
        let slots = if trusted { vec![spec(TRUSTED, Role::TrustedAdvice, Lifetime::Trusted, 2), trace] } else { vec![trace] };
        p.slots_w.words = random_words(1 << (g.n_g - 7), 1);
        p.slots_w.trusted = trusted.then(|| random_words(4, 2));
        p.slots = SlotLayout { pcs: Layout::new(slots).unwrap(), g, n_p: None, n_t: trusted.then_some(9) };
        p
    }

    /// True claims: three on G's components, and (with trusted advice) J7.3's two on T, in production order.
    fn pool(p: &ProverInputs, seed: u64) -> Pool {
        let mut r = rng(seed);
        let g = &p.slots.g;
        let gclaim = |comp: Component, r: &mut TestRng| {
            let point = r.ks(comp.log_width() + g.row_vars(comp));
            let mut c = Claim { poly: Poly::Committed(comp), point, value: zero() };
            c.value = bit_mle(&p.slots_w.words, &lift(&c, g));
            c
        };
        let claims = vec![gclaim(Component::Rest0, &mut r), gclaim(Component::Pc, &mut r), gclaim(Component::Rest3, &mut r)];
        let mut pool = Pool::default();
        pool.push(tag::SPARTAN, Claims { claims, ..Claims::default() });
        if let Some(words) = &p.slots_w.trusted {
            let bits = logical_bits(words, 9).unwrap();
            let mut t = || {
                let point = r.ks(9);
                let value = crate::field::eq::eq_table(&point).iter().zip(&bits).fold(zero(), |a, (&e, &b)| a + e * b);
                SlotClaim { poly: SlotPoly::TrustedAdvice, point, value }
            };
            let trusted = vec![t(), t()];
            pool.push(tag::RAM, Claims { slots: SlotClaims { program: Vec::new(), trusted }, ..Claims::default() });
        }
        pool
    }

    /// A pool holding these Mosaic inputs again.
    fn rebuild(committed: Vec<(&'static str, Claim)>, slots: SlotClaims) -> Pool {
        let mut pool = Pool::default();
        for (stage, c) in committed {
            pool.push(stage, Claims { claims: vec![c], ..Claims::default() });
        }
        pool.push(tag::RAM, Claims { slots, ..Claims::default() });
        pool
    }

    /// Prog committed from a small table and an image (`ProgramSlot`, w_f = 8), and the parts with its slot.
    fn program_parts(n_p_in_layout: impl Fn(u32) -> u32) -> (ProverInputs, crate::zkvm::prover::program_slot::ProgramSlot) {
        use crate::zkvm::prover::program_slot::{ProgramPublic, ProgramSlot};
        let mut r = TestRng(97);
        let public = ProgramPublic::committed(100, 64, 11, 8).unwrap();
        let img: Vec<u64> = (0..1u64 << public.image.m).map(|_| r.next_u64()).collect();
        let slot = ProgramSlot::from_groups(8, |_, k| (k as u128) & 3, &img).unwrap();
        let mut q = parts(false);
        let trace = *q.slots.pcs.slots().last().unwrap();
        let program = spec(PROGRAM, Role::Program, Lifetime::Preprocessed, slot.n_p.saturating_sub(7));
        q.slots.pcs = Layout::new(vec![program, trace]).unwrap();
        q.slots.n_p = Some(n_p_in_layout(slot.n_p));
        q.slots_w.program = Some(slot.carriers.clone());
        q.program = public;
        (q, slot)
    }

    /// Interface 21 end to end (J9.3-J9.5, J10.4): true claims on every component of Prog, placed by the verifier's own
    /// `ProgramPublic::place`, are accepted, and the program slot's raised claim is true for Prog's carriers; a false
    /// claim, a permuted order, an n_P other than the key's and a claim on a polynomial Prog does not hold are rejected.
    #[test]
    fn the_program_slot_end_to_end() {
        let (q, slot) = program_parts(|n_p| n_p);
        let bits = logical_bits(&slot.carriers, slot.n_p).unwrap();
        let mut r = rng(11);
        let claims: Vec<SlotClaim> = slot
            .components
            .iter()
            .map(|c| {
                let point = r.ks(c.log_size as usize);
                let high = (0..slot.n_p - c.log_size).map(|i| K::from_raw(u128::from((c.base >> (c.log_size + i)) & 1)));
                let lifted: Vec<K> = point.iter().copied().chain(high).collect();
                let value = crate::field::eq::eq_table(&lifted).iter().zip(&bits).fold(zero(), |a, (&e, &b)| a + e * b);
                SlotClaim { poly: c.poly, point, value }
            })
            .collect();
        assert!(claims.len() >= 2, "Prog has several components");
        let with = |q: &ProverInputs, list: Vec<SlotClaim>| {
            let (c, mut s) = pool(q, 7).into_mosaic().unwrap();
            s.program = list;
            rebuild(c, s)
        };
        let (proved, verified, narg) =
            prove_verify(|tr| prove(tr, &q.public(), &q.witness(), with(&q, claims.clone())), |tr| verify(tr, &q.public(), with(&q, claims.clone())));
        let out = proved.unwrap();
        assert_eq!(out, verified.unwrap(), "prover and verifier agree");
        assert_eq!(out.iter().map(|c| c.slot).collect::<Vec<_>>(), [PROGRAM, TRACE]);
        assert_eq!(bit_mle(&slot.carriers, &out[0].point), out[0].value, "the program slot's raised claim is true");
        // A false claim, and a permuted order, on the verifier's side.
        let mut false_claim = claims.clone();
        false_claim[0].value += K::from_raw(1);
        assert!(verify_narg(&narg, |tr| verify(tr, &q.public(), with(&q, false_claim))).is_err(), "a false program claim");
        let mut permuted = claims.clone();
        permuted.swap(0, 1);
        assert!(verify_narg(&narg, |tr| verify(tr, &q.public(), with(&q, permuted))).is_err(), "permuted program claims");
        // An n_P that is not the key's: refused on both sides before anything is sent.
        let (wrong, _) = program_parts(|n_p| n_p + 1);
        let (proved, verified, narg) = prove_verify(
            |tr| prove(tr, &wrong.public(), &wrong.witness(), with(&wrong, claims.clone())),
            |tr| verify(tr, &wrong.public(), with(&wrong, claims.clone())),
        );
        assert!(matches!(proved, Err(Error::Witness(_))) && matches!(verified, Err(Error::Reject(_))) && narg.is_empty());
        // A claim on a polynomial Prog does not hold.
        let mut stray = claims.clone();
        stray[0].poly = SlotPoly::TrustedAdvice;
        assert!(verify_narg(&narg_of(&q, &claims), |tr| verify(tr, &q.public(), with(&q, stray))).is_err());
    }

    /// The honest NARG of the program-slot parts with these claims.
    fn narg_of(q: &ProverInputs, claims: &[SlotClaim]) -> Vec<u8> {
        let (c, mut s) = pool(q, 7).into_mosaic().unwrap();
        s.program = claims.to_vec();
        let (_, _, narg) = prove_verify(|tr| prove(tr, &q.public(), &q.witness(), rebuild(c, s)), |_| Ok(()));
        narg
    }

    /// eq(r_hi, 0) = Π (1 + r_i) (characteristic 2).
    fn eq_zero(r_hi: &[K]) -> K {
        r_hi.iter().fold(one(), |a, &r| a * (one() + r))
    }

    /// The parts with a small G holding an M table (n = 10, ℓ = 8) whose general-row prefix has 2^ℓ_g rows.
    fn parts_m(l_g: usize) -> ProverInputs {
        let mut p = parts(false);
        let g = GLayout::new(10, 8, NO_TABLE, l_g, None, None, None);
        let trace = spec(TRACE, Role::Trace, Lifetime::Proof, g.n_g as u32 - 7);
        p.slots_w.words = random_words(1 << (g.n_g - 7), 3);
        p.slots = SlotLayout { pcs: Layout::new(vec![trace]).unwrap(), g, n_p: None, n_t: None };
        p
    }

    /// A true claim as the M stages make it: on MR, MC1..MC4 over the whole single table (6 + ℓ coordinates, the value
    /// of the zero extension of the 2^ℓ_g committed rows: theirs at (r_col, r_lo) times eq(r_hi, 0)); on any other
    /// component at its own size.
    fn table_claim(p: &ProverInputs, comp: Component, r: &mut TestRng) -> Claim {
        let g = &p.slots.g;
        let mut c = Claim { poly: Poly::Committed(comp), point: r.ks(comp.log_width() + g.row_vars(comp)), value: zero() };
        c.value = bit_mle(&p.slots_w.words, &lift(&c, g));
        if comp.is_m_general() {
            let r_hi = r.ks(g.l - g.l_g);
            c.value *= eq_zero(&r_hi);
            c.point.extend(r_hi);
        }
        c
    }

    /// §6.2 of the split-table design: a component zero beyond its first 2^ℓ_g rows evaluates, at a random point of the
    /// whole table, as eq(r_hi, 0) times its prefix at (r_col, r_lo); the conversion turns the first claim into the
    /// second, and is the identity at ℓ_g = ℓ and on every other component.
    #[test]
    fn a_component_zero_beyond_its_prefix_is_its_prefix_times_eq() {
        let (l, l_g) = (9usize, 6usize);
        let mut r = rng(21);
        let prefix = random_words(1 << (6 + l_g - 7), 5);
        let mut table = prefix.clone();
        table.resize(1 << (6 + l - 7), 0);
        let split = GLayout::new(10, l, NO_TABLE, l_g, None, None, None);
        let full = GLayout::new(10, l, NO_TABLE, l, None, None, None);
        for comp in Component::M_GENERAL {
            for _ in 0..4 {
                let point = r.ks(6 + l);
                let value = bit_mle(&table, &point);
                let short = bit_mle(&prefix, &point[..6 + l_g]);
                assert_eq!(value, eq_zero(&point[6 + l_g..]) * short);
                let claim = Claim { poly: Poly::Committed(comp), point: point.clone(), value };
                let mut moved = vec![claim.clone()];
                prefix_claims(&mut moved, &split, Side::Verifier).unwrap();
                assert_eq!((&moved[0].point[..], moved[0].value), (&point[..6 + l_g], short));
                let mut same = vec![claim.clone()];
                prefix_claims(&mut same, &full, Side::Verifier).unwrap();
                assert_eq!(same, vec![claim], "the identity at ℓ_g = ℓ");
            }
        }
        for comp in [Component::MQ, Component::MT, Component::Rest0] {
            let claim = Claim { poly: Poly::Committed(comp), point: r.ks(comp.log_width() + split.row_vars(comp)), value: r.k() };
            let mut same = vec![claim.clone()];
            prefix_claims(&mut same, &split, Side::Verifier).unwrap();
            assert_eq!(same, vec![claim], "{comp:?} is not on the prefix");
        }
    }

    /// The stage end to end with a split layout (ℓ = 8, ℓ_g = 6): true claims on MR, MC3 over the whole table and on MQ
    /// are accepted. §6.4(b): the same MR claim given to Mosaic without the conversion (6 + ℓ coordinates) is refused by
    /// its point-length check, and an already-short claim (6 + ℓ_g) by the conversion's arity check. §6.4(e): a point
    /// with some r_hi,i = 1 (eq(r_hi, 0) = 0) is refused with v = 0 and with v ≠ 0.
    #[test]
    fn the_general_claims_reach_mosaic_on_their_prefix() {
        let p = parts_m(6);
        let g = &p.slots.g;
        assert_eq!((g.l, g.l_g), (8, 6));
        let mut r = rng(23);
        let claims: Vec<Claim> = [Component::MR, Component::MC3, Component::MQ].into_iter().map(|c| table_claim(&p, c, &mut r)).collect();
        let pool_of = |claims: Vec<Claim>| {
            let mut pool = Pool::default();
            pool.push(tag::MBLOCK, Claims { claims, ..Claims::default() });
            pool
        };
        let (proved, verified, narg) =
            prove_verify(|tr| prove(tr, &p.public(), &p.witness(), pool_of(claims.clone())), |tr| verify(tr, &p.public(), pool_of(claims.clone())));
        assert_eq!(proved.unwrap(), verified.unwrap(), "prover and verifier agree");
        // Without the conversion: Mosaic's own point-length check.
        assert!(matches!(verify_narg(&narg, |tr| batch_verify(tr, &claims, g)), Err(Error::Reject(_))));
        // Already short: the conversion's arity check, on both sides.
        let mut short = claims.clone();
        prefix_claims(&mut short[..1], g, Side::Verifier).unwrap();
        assert_eq!(short[0].point.len(), 6 + 6);
        let mut again = short.clone();
        assert!(matches!(prefix_claims(&mut again, g, Side::Verifier), Err(Error::Reject(_))));
        assert!(matches!(prefix_claims(&mut short.clone(), g, Side::Prover), Err(Error::Witness(_))));
        assert!(verify_narg(&narg, |tr| verify(tr, &p.public(), pool_of(short.clone()))).is_err());
        // eq(r_hi, 0) = 0, with v = 0 and v ≠ 0.
        for value in [zero(), r.k()] {
            let mut at_one = claims.clone();
            at_one[0].point[6 + 7] = one();
            at_one[0].value = value;
            assert!(matches!(prefix_claims(&mut at_one.clone(), g, Side::Verifier), Err(Error::Reject(_))), "v = {value:?}");
            assert!(verify_narg(&narg, |tr| verify(tr, &p.public(), pool_of(at_one.clone()))).is_err());
        }
    }
}
