//! The kind-1 Router wiring and tensors (README 5.3-5.5; J11.4): the shift and load Routers (taking Rx,
//! Ly), then, after the M block, the store Router with the fresh Inc_ram point. The selectors come from the table's
//! column groups q_kind, q_ld, q_st (J9.1) and the offsets from s′[0..3] (J6.1); the shift tensor has kinds 6 = ROTR
//! and 7 = ROTRW/REV8W (kind 0 keeps them zero).
//!
//! Pool tags: `tag::ROUTERS` for the shift and load Routers, `tag::STORE` for the store Router (J13.2 stage 9).
//!
//! The frozen stage functions read the columns from the kind-1 CPU circuit's roles (J4k: the RV64IMAC protocol's role names, so
//! `router::Columns::new` applies), the selectors from the code table (`TableJ`, J4b1), and pc_F, ramrv and Inc_ram
//! from J4x's `TraceJ`; each is a thin wrapper of a core generic over the table and the columns
//! (`router::kind1::FetchTable`, `router::RouterColumns`), which the tests run on real kind-1 witnesses. Outputs reach
//! the pool in plan §2.15 interface 18's layout ([`routers_claims`], [`store_claims`]).

use crate::protocol::{ProverTr, Result, Segment, VerifierTr};
use crate::router::kind1::{self, FetchTable};
use crate::router::{load, shift, store, Columns, LoadOut, RouterColumns, ShiftKinds, ShiftOut, StoreOut};
use crate::jolt_mode::trace::TraceJ;
use crate::jolt_mode::types::{tag, Claims, Pool, PublicJ, WitnessJ};
use crate::jolt_mode::{ProverJ, VerifierJ};
use crate::witness::Planes;

/// Stage 5, prover (the frozen signature): the shift and load Routers on the kind-1 trace, columns from the kind-1
/// CPU circuit's roles (J4k), selectors from the code table.
pub fn prove_shift_load<P: ProverJ>(tr: &mut P, pub_: &PublicJ, wit: &WitnessJ, pool: &mut Pool) -> Result<()> {
    let cols = Columns::new(&pub_.circuits.cpu);
    prove_shift_load_with(tr, &cols, wit.table, &wit.cpu.trace, &wit.cpu.planes(), pool)
}

/// Stage 5, verifier.
pub fn verify_shift_load<V: VerifierJ>(tr: &mut V, pub_: &PublicJ, pool: &mut Pool) -> Result<()> {
    let cols = Columns::new(&pub_.circuits.cpu);
    verify_shift_load_with(tr, &cols, pub_.params.n, pool)
}

/// Stage 9, prover: the store Router on the kind-1 trace (the fresh Inc_ram point).
pub fn prove_store<P: ProverJ>(tr: &mut P, pub_: &PublicJ, wit: &WitnessJ, pool: &mut Pool) -> Result<()> {
    let cols = Columns::new(&pub_.circuits.cpu);
    prove_store_with(tr, &cols, wit.table, &wit.cpu.trace, &wit.cpu.planes(), pool)
}

/// Stage 9, verifier.
pub fn verify_store<V: VerifierJ>(tr: &mut V, pub_: &PublicJ, pool: &mut Pool) -> Result<()> {
    let cols = Columns::new(&pub_.circuits.cpu);
    verify_store_with(tr, &cols, pub_.params.n, pool)
}

/// Stage 5's core over any code table ([`FetchTable`]) and columns ([`RouterColumns`]): takes Spartan's Rx and Ly
/// claims from the pool, proves the shift Router (kind 1's tensor: ROTR, ROTRW/REV8W) and the load Router on the rows
/// of `kind1::shift_load_rows`, and pushes [`routers_claims`] under `tag::ROUTERS`.
pub fn prove_shift_load_with<P: ProverTr + ?Sized, C: RouterColumns + ?Sized, T: FetchTable + ?Sized>(
    tr: &mut P,
    cols: &C,
    table: &T,
    trace: &TraceJ,
    planes: &Planes,
    pool: &mut Pool,
) -> Result<()> {
    let rx = pool.take_one(Segment::Rx)?;
    let ly = pool.take_one(Segment::Ly)?;
    let fetch = trace.fetch.read();
    let (sh, ld) = kind1::shift_load_rows(cols, table, |t| fetch[t] as u64, trace.ramrv.read(), planes);
    let so = shift::prove_k(tr, cols, sh, &rx, ShiftKinds::Jolt)?;
    let lo = load::prove(tr, cols, ld, &ly)?;
    pool.push(tag::ROUTERS, routers_claims(&so, &lo));
    Ok(())
}

/// Stage 5's verifier core: `n` is the trace's log2 length.
pub fn verify_shift_load_with<V: VerifierTr + ?Sized, C: RouterColumns + ?Sized>(tr: &mut V, cols: &C, n: usize, pool: &mut Pool) -> Result<()> {
    let rx = pool.take_one(Segment::Rx)?;
    let ly = pool.take_one(Segment::Ly)?;
    let so = shift::verify_k(tr, cols, n, &rx, ShiftKinds::Jolt)?;
    let lo = load::verify(tr, cols, n, &ly)?;
    pool.push(tag::ROUTERS, routers_claims(&so, &lo));
    Ok(())
}

/// Stage 9's core: proves the store Router on the rows of `kind1::store_rows` and pushes [`store_claims`] under
/// `tag::STORE`.
pub fn prove_store_with<P: ProverTr + ?Sized, C: RouterColumns + ?Sized, T: FetchTable + ?Sized>(
    tr: &mut P,
    cols: &C,
    table: &T,
    trace: &TraceJ,
    planes: &Planes,
    pool: &mut Pool,
) -> Result<()> {
    let fetch = trace.fetch.read();
    let inc_ram = trace.inc_ram.read();
    let st = kind1::store_rows(cols, table, |t| fetch[t] as u64, trace.ramrv.read(), &inc_ram, planes);
    let out = store::prove(tr, cols, st)?;
    pool.push(tag::STORE, store_claims(&out));
    Ok(())
}

/// Stage 9's verifier core.
pub fn verify_store_with<V: VerifierTr + ?Sized, C: RouterColumns + ?Sized>(tr: &mut V, cols: &C, n: usize, pool: &mut Pool) -> Result<()> {
    let out = store::verify(tr, cols, n)?;
    pool.push(tag::STORE, store_claims(&out));
    Ok(())
}

/// Stage 5's output for the pool (plan §2.15 interface 18), in the RV64IMAC protocol's order: to the virtual pool q_kind, xa, q_ld
/// (DL-B, Shout) and the load Router's ramrv at (ρ1_o ‖ ρ1_t) (`Segment::RamRv`, RAM Twist's input 0); to the address
/// pool (Trees A) the shift amount, then the load offset.
pub fn routers_claims(sh: &ShiftOut, ld: &LoadOut) -> Claims {
    Claims {
        claims: vec![sh.q_kind.clone(), sh.xa.clone(), ld.q_ld.clone(), ld.ramrv.clone()],
        addr: vec![sh.amount.clone(), ld.offset.clone()],
        slots: Default::default(),
    }
}

/// Stage 9's output for the pool (plan §2.15 interface 18): Inc_ram and memory_access (committed, Mosaic); q_st
/// (Shout), the store Router's ramrv at (ρ2_o ‖ ρ2_t) (RAM Twist's input 1) and rv2 (the register Twist) to the
/// virtual pool; the store offset to the address pool.
pub fn store_claims(st: &StoreOut) -> Claims {
    Claims {
        claims: vec![st.inc_ram.clone(), st.memory_access.clone(), st.q_st.clone(), st.ramrv.clone(), st.rv2.clone()],
        addr: vec![st.offset.clone()],
        slots: Default::default(),
    }
}
