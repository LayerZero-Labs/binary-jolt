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

#[cfg(test)]
mod tests {
    //! The frozen wrappers on a real kind-1 witness: the same proof and pool as their cores, columns from the circuit
    //! in the public input, the selectors from the witness's `TableJ`, n from the parameters.

    use super::*;
    use crate::circuit::Circuit;
    use crate::jolt_eei::machine::Device;
    use crate::protocol::{mle, one, zero, Claim, Poly, TestRng, K};
    use crate::jolt_mode::advice_source::HonestHost;
    use crate::jolt_mode::exec::{run, CycleJ, DeviceView, MachineJ};
    use crate::jolt_mode::testkit::honest::gen::*;
    use crate::jolt_mode::testkit::honest::ProgramFx;
    use crate::jolt_mode::testkit::{prove_verify, table_from_rows, verify_narg, Parts};
    use crate::jolt_mode::trace::{mcov_bits, planes, CpuWitness};
    use crate::jolt_mode::RAM_START;

    const N: usize = 12;

    /// MLE of per-cycle 64-bit words at `point` (bit variables first).
    fn word_mle(words: &[u64], point: &[K]) -> K {
        let mut tab = vec![zero(); words.len() << 6];
        for (t, &w) in words.iter().enumerate() {
            for o in 0..64 {
                tab[o + (t << 6)] = K::from_raw(((w >> o) & 1) as u128);
            }
        }
        mle(&tab, point)
    }

    /// An honest run of a mixed program with a SHA-256 call (xr and ROTR rows in the pool) as kind-1 parts: J4k's
    /// circuit, J4x's planes and `TraceJ`, the kit's rows as a `TableJ`, n = 12; RV64IMAC placeholders elsewhere. Also the
    /// kit's own table (for the cores) and the cycles.
    fn parts(seed: u64) -> (Parts, ProgramFx, Vec<CycleJ>) {
        let mut rng = TestRng(seed);
        let mut body = random_body_mixed(&mut rng, 160);
        for (k, rd) in [(0, 10), (1, 11), (2, 12)] {
            body.push(Ins::W(i(0x13, 0, rd, 6, 512 * k)));
        }
        body.push(Ins::W(0x0b | 12 << 7 | 10 << 15 | 11 << 20)); // SHA256_INLINE
        let provs = providers();
        let fx = ProgramFx::from_parcels(program_mixed(&body, false), config(), Device::default(), false, &provs);
        let mut host = HonestHost::new(RAM_START, fx.bytes(), vec![]);
        let mut m = MachineJ::new(0, fx.table.w_pc(), fx.ram());
        let out = run(&mut m, &fx.table, &fx.regions, &mut host, DeviceView::default(), 1 << N, |_, _, _| {}).expect("honest run");
        assert!(out.cycles.iter().any(|c| c.pc_f & 1 == 1), "pool rows");
        let circuit = Circuit::jolt(fx.l as usize, fx.table.w_pc() as usize).expect("kind-1 circuit");
        let cpu = CpuWitness::new(planes(&circuit, &out.cycles, &fx.table, Some(&mcov_bits(&out.cycles))), TraceJ::new(&out.cycles));
        let mut parts = Parts::from_rv64imac(crate::testkit::fixture(10, 1));
        parts.circuits.cpu = circuit;
        parts.cpu = cpu;
        parts.table = table_from_rows(fx.table.w_f, fx.table.rows.clone(), fx.table.j_g, fx.table.r_pool);
        parts.params.n = N;
        (parts, fx, out.cycles)
    }

    /// Spartan's Rx and Ly claims at random points: the run's values plus `delta`.
    fn spartan(cycles: &[CycleJ], seed: u64, delta: [K; 2]) -> Claims {
        let mut rng = TestRng(seed);
        let rx: Vec<u64> = cycles.iter().map(|c| c.rx).collect();
        let ly: Vec<u64> = cycles.iter().map(|c| c.ly).collect();
        let (p1, p2) = (rng.ks(6 + N), rng.ks(6 + N));
        Claims {
            claims: vec![
                Claim { poly: Poly::Virtual(Segment::Rx), value: word_mle(&rx, &p1) + delta[0], point: p1 },
                Claim { poly: Poly::Virtual(Segment::Ly), value: word_mle(&ly, &p2) + delta[1], point: p2 },
            ],
            ..Claims::default()
        }
    }

    fn seeded(c: &Claims) -> Pool {
        let mut pool = Pool::default();
        pool.push(tag::SPARTAN, c.clone());
        pool
    }

    #[test]
    fn the_frozen_wrappers_are_their_cores() {
        for seed in [1u64, 2] {
            let (parts, fx, cycles) = parts(0x4ab0 + seed);
            let claims = spartan(&cycles, seed, [zero(), zero()]);
            let (public, witness) = (parts.public(), parts.witness());
            let (p, v, narg) = prove_verify(
                |tr| {
                    let mut pool = seeded(&claims);
                    prove_shift_load(tr, &public, &witness, &mut pool)?;
                    prove_store(tr, &public, &witness, &mut pool)?;
                    Ok(pool)
                },
                |tr| {
                    let mut pool = seeded(&claims);
                    verify_shift_load(tr, &public, &mut pool)?;
                    verify_store(tr, &public, &mut pool)?;
                    Ok(pool)
                },
            );
            let (p, v) = (p.expect("prover"), v.expect("verifier"));
            assert_eq!(format!("{p:?}"), format!("{v:?}"), "prover and verifier pools");
            // The cores on the kit's own table and the circuit's columns: the same NARG and pools.
            let cols = Columns::new(&parts.circuits.cpu);
            let (cp, cv, cnarg) = prove_verify(
                |tr| {
                    let mut pool = seeded(&claims);
                    prove_shift_load_with(tr, &cols, &fx.table, &parts.cpu.trace, &parts.cpu.planes(), &mut pool)?;
                    prove_store_with(tr, &cols, &fx.table, &parts.cpu.trace, &parts.cpu.planes(), &mut pool)?;
                    Ok(pool)
                },
                |tr| {
                    let mut pool = seeded(&claims);
                    verify_shift_load_with(tr, &cols, N, &mut pool)?;
                    verify_store_with(tr, &cols, N, &mut pool)?;
                    Ok(pool)
                },
            );
            assert_eq!(cnarg, narg, "the wrappers' proof is the cores'");
            assert_eq!(format!("{:?}", cp.unwrap()), format!("{p:?}"));
            assert_eq!(format!("{:?}", cv.unwrap()), format!("{v:?}"));
        }
    }

    #[test]
    fn the_frozen_verifiers_reject_forged_inputs_and_another_n() {
        let (mut parts, _, cycles) = parts(0x4ab1);
        let honest = spartan(&cycles, 1, [zero(), zero()]);
        let prove = |parts: &Parts| {
            let (public, witness) = (parts.public(), parts.witness());
            let (p, v, narg) = prove_verify(
                |tr| {
                    let mut pool = seeded(&honest);
                    prove_shift_load(tr, &public, &witness, &mut pool)?;
                    prove_store(tr, &public, &witness, &mut pool)
                },
                |tr| {
                    let mut pool = seeded(&honest);
                    verify_shift_load(tr, &public, &mut pool)?;
                    verify_store(tr, &public, &mut pool)
                },
            );
            p.expect("prover");
            v.expect("the honest case verifies");
            narg
        };
        let narg = prove(&parts);
        // Rx or Ly off by one on the verifier's side.
        for delta in [[one(), zero()], [zero(), one()]] {
            let forged = spartan(&cycles, 1, delta);
            let public = parts.public();
            let r = verify_narg(&narg, |tr| {
                let mut pool = seeded(&forged);
                verify_shift_load(tr, &public, &mut pool)?;
                verify_store(tr, &public, &mut pool)
            });
            assert!(r.is_err(), "a forged Spartan claim {delta:?}");
        }
        // The verifier reads n from the parameters: the same proof under n - 1 is rejected.
        parts.params.n = N - 1;
        let public = parts.public();
        let r = verify_narg(&narg, |tr| {
            let mut pool = seeded(&honest);
            verify_shift_load(tr, &public, &mut pool)?;
            verify_store(tr, &public, &mut pool)
        });
        assert!(r.is_err(), "another n");
        parts.params.n = N;
        prove(&parts);
    }
}
