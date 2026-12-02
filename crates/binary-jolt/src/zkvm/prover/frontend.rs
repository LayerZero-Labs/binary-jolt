//! The Jolt frontend in J13.2's order, from the committed slots to one bit claim per slot. The caller
//! ([`super::e2e`]) absorbs the statement, the precommitments and the trace commitment first, and runs the openings
//! after.
//!
//! The stages exchange claims through the [`Pool`] (production order, tagged by stage). [`stages!`] fixes the order
//! once, for the prover and the verifier. The pool must hold no virtual or address claim after Shout.

use super::stage::{
    definition_layers, memory_address_trees, mosaic, multiplication, next, ram, register, register_address_trees, routers,
    shout, spartan,
};
use super::types::{Pool, PublicJ, WitnessJ};
use super::{ProverJ, VerifierJ};
use crate::pcs::BitClaim;
use crate::protocol::Result;

/// The stages before Mosaic, in transcript order: `$stage!(name, prover, verifier [, release witness.columns])`. The
/// prover measures each under `frontend.<name>` and then releases the named witness columns, which no later stage
/// reads.
macro_rules! stages {
    ($stage:ident) => {
        $stage!("spartan", spartan::prove, spartan::verify);
        $stage!("next", next::prove, next::verify);
        $stage!("routers_shift_load", routers::prove_shift_load, routers::verify_shift_load);
        $stage!("mblock", multiplication::prove, multiplication::verify);
        $stage!("routers_store", routers::prove_store, routers::verify_store, release cpu.trace.release_routers);
        $stage!("ram", ram::prove, ram::verify);
        $stage!("trees_a", memory_address_trees::prove, memory_address_trees::verify);
        $stage!("dl_a", definition_layers::prove_memory, definition_layers::verify_memory);
        $stage!("dl_b", definition_layers::prove_operands, definition_layers::verify_operands);
        $stage!("register", register::prove, register::verify, release cpu.trace.release_registers);
        $stage!("trees_b", register_address_trees::prove, register_address_trees::verify);
        $stage!(
            "dl_c",
            definition_layers::prove_registers_and_control,
            definition_layers::verify_registers_and_control
        );
        // Mosaic and the openings read G and the slots' carriers, not the CPU planes.
        $stage!("shout", shout::prove, shout::verify, release cpu.release);
    };
}

/// The Jolt prover: every stage, then Mosaic and the per-slot Mosaics; one bit claim per slot, in layout order.
pub fn prove<P: ProverJ>(tr: &mut P, pub_: &PublicJ, wit: &WitnessJ) -> Result<Vec<BitClaim>> {
    let pool = prove_before_mosaic(tr, pub_, wit)?;
    let m = crate::runtime::measure::scope("frontend.mosaic", tr.narg_len());
    let claims = mosaic::prove(tr, pub_, wit, pool)?;
    m.end(tr.narg_len());
    Ok(claims)
}

/// [`prove`] up to Mosaic: every stage before it, and the pool Mosaic takes. The end-to-end prover ([`super::e2e`])
/// runs Mosaic itself, alongside the PCS backends' preparations (`crate::pcs::Pcs::prepare_open`).
pub fn prove_before_mosaic<P: ProverJ>(tr: &mut P, pub_: &PublicJ, wit: &WitnessJ) -> Result<Pool> {
    let mut pool = Pool::default();
    macro_rules! prove_stage {
        ($name:literal, $prove:path, $verify:path $(, release $($column:ident).+)?) => {{
            let m = crate::runtime::measure::scope(concat!("frontend.", $name), tr.narg_len());
            $prove(tr, pub_, wit, &mut pool)?;
            m.end(tr.narg_len());
            $(wit.$($column).+();)?
        }};
    }
    stages!(prove_stage);
    Ok(pool)
}

/// The Jolt verifier, the mirror of [`prove`].
pub fn verify<V: VerifierJ>(tr: &mut V, pub_: &PublicJ) -> Result<Vec<BitClaim>> {
    let mut pool = Pool::default();
    macro_rules! verify_stage {
        ($name:literal, $prove:path, $verify:path $(, release $($column:ident).+)?) => {
            $verify(tr, pub_, &mut pool)?;
        };
    }
    stages!(verify_stage);
    mosaic::verify(tr, pub_, pool)
}
