//! The kind-1 frontend in J13.2's order, from the committed slots to one bit claim per slot: Spartan;
//! Next and the kind-1 boundary; the shift and load Routers; the M block; the store Router; RAM Twist with the region
//! and final-RAM terms; Trees A; DL-A; DL-B (with the M Router when P != 0); the register Twist (K = 128); Trees B;
//! DL-C; Shout with its tree; Mosaic on G and the per-slot Mosaics. The caller ([`super::e2e`]) absorbs the statement,
//! the precommitments and the trace commitment first, and runs the openings after.
//!
//! The stages exchange claims through the [`Pool`] (production order, tagged by stage); this file fixes the order
//! only. The pool must hold no virtual or address claim after Shout.

use super::stage;
use super::types::{Pool, PublicJ, WitnessJ};
use super::{ProverJ, VerifierJ};
use crate::pcs::BitClaim;
use crate::protocol::Result;

/// The kind-1 prover: every stage, then Mosaic and the per-slot Mosaics; one bit claim per slot, in layout order.
pub fn prove<P: ProverJ>(tr: &mut P, pub_: &PublicJ, wit: &WitnessJ) -> Result<Vec<BitClaim>> {
    let pool = prove_before_mosaic(tr, pub_, wit)?;
    let m = crate::measure::scope("frontend.mosaic", tr.narg_len());
    let claims = stage::mosaic::prove(tr, pub_, wit, pool)?;
    m.end(tr.narg_len());
    Ok(claims)
}

/// One stage under a measurement scope `frontend.<name>` (`crate::measure`, I1-20: time, peak memory, NARG bytes;
/// nothing when measurement is off).
fn measured<P: ProverJ>(name: &'static str, tr: &mut P, f: impl FnOnce(&mut P) -> Result<()>) -> Result<()> {
    let m = crate::measure::scope(format!("frontend.{name}"), tr.narg_len());
    f(tr)?;
    m.end(tr.narg_len());
    Ok(())
}

/// [`prove`] up to Mosaic (J13.2 items 3-17): every stage before it, and the pool Mosaic takes. The end-to-end prover
/// ([`super::e2e`]) runs Mosaic itself, alongside the PCS backends' preparations (`crate::pcs::Pcs::prepare_open`).
pub fn prove_before_mosaic<P: ProverJ>(tr: &mut P, pub_: &PublicJ, wit: &WitnessJ) -> Result<Pool> {
    let mut pool = Pool::default();
    let p = &mut pool;
    measured("spartan", tr, |tr| stage::spartan::prove(tr, pub_, wit, p))?;
    measured("next", tr, |tr| stage::next::prove(tr, pub_, wit, p))?;
    measured("routers_shift_load", tr, |tr| stage::routers::prove_shift_load(tr, pub_, wit, p))?;
    measured("mblock", tr, |tr| stage::mblock::prove(tr, pub_, wit, p))?;
    measured("routers_store", tr, |tr| stage::routers::prove_store(tr, pub_, wit, p))?;
    // G5 M2: fetch, ramrv, ramaddr and Inc_ram have no reader after the store Router (when the proof owns them).
    wit.cpu.trace.release_routers();
    measured("ram", tr, |tr| stage::ram::prove(tr, pub_, wit, p))?;
    measured("trees_a", tr, |tr| stage::trees_a::prove(tr, pub_, wit, p))?;
    measured("dl_a", tr, |tr| stage::dl::prove_a(tr, pub_, wit, p))?;
    measured("dl_b", tr, |tr| stage::dl::prove_b(tr, pub_, wit, p))?;
    measured("register", tr, |tr| stage::register::prove(tr, pub_, wit, p))?;
    wit.cpu.trace.release_registers();
    measured("trees_b", tr, |tr| stage::trees_b::prove(tr, pub_, wit, p))?;
    measured("dl_c", tr, |tr| stage::dl::prove_c(tr, pub_, wit, p))?;
    measured("shout", tr, |tr| stage::shout::prove(tr, pub_, wit, p))?;
    // The CPU planes have no reader after Shout: Mosaic and the openings take G and the slots' carriers.
    wit.cpu.release();
    Ok(pool)
}

/// The kind-1 verifier, the mirror of [`prove`].
pub fn verify<V: VerifierJ>(tr: &mut V, pub_: &PublicJ) -> Result<Vec<BitClaim>> {
    let mut pool = Pool::default();
    stage::spartan::verify(tr, pub_, &mut pool)?;
    stage::next::verify(tr, pub_, &mut pool)?;
    stage::routers::verify_shift_load(tr, pub_, &mut pool)?;
    stage::mblock::verify(tr, pub_, &mut pool)?;
    stage::routers::verify_store(tr, pub_, &mut pool)?;
    stage::ram::verify(tr, pub_, &mut pool)?;
    stage::trees_a::verify(tr, pub_, &mut pool)?;
    stage::dl::verify_a(tr, pub_, &mut pool)?;
    stage::dl::verify_b(tr, pub_, &mut pool)?;
    stage::register::verify(tr, pub_, &mut pool)?;
    stage::trees_b::verify(tr, pub_, &mut pool)?;
    stage::dl::verify_c(tr, pub_, &mut pool)?;
    stage::shout::verify(tr, pub_, &mut pool)?;
    stage::mosaic::verify(tr, pub_, pool)
}
