//! Register Twist kind 1 (J8.4): K = 128 cells, 7 address rounds, M0 = 0. Takes Rv1, Rv2, Wv (and the store
//! Router's rv2) in production order.
//!
//! The stage is `crate::twist::register`'s kind 1 (`prove_k1`, `verify_k1`) on the kind-1 CPU circuit's 7-bit address
//! columns. Its inputs keep the RV64IMAC protocol's order (`crate::frontend`'s `register_inputs`): the first claim on each of Rv1, Rv2
//! and Wv (Spartan's), then every other claim on these segments in production order (the store Router's rv2, then the
//! M Router's). It pushes the Twist's Mosaic claims (4, as the RV64IMAC protocol's; J13.3) and its address claims RA1, RA2, WA for
//! Trees B.
//!
//! The prover reads the run's register ports (ra1 | ra2 << 8 | wa << 16 per cycle, 7-bit cells: J3.1's 128) and
//! Inc_reg from J4x's `TraceJ` (`ports`, `inc_reg`), the same columns the RV64IMAC protocol's `TraceColumns` gives kind 0.

use crate::protocol::{Claim, Error, Poly, Result, Segment};
use crate::twist::register;
use crate::jolt_mode::types::{tag, Claims, Pool, PublicJ, WitnessJ};
use crate::jolt_mode::{ProverJ, Side, VerifierJ};

/// The register Twist's input claims, removed from the pool in the RV64IMAC protocol's order, with their producers checked (as
/// `Pool::take_exact` does for RAM Twist): Spartan's claims on Rv1, Rv2 and Wv, one each, first;
/// then the store Router's one claim on Rv2; then only DL-B's (its sources' claims, and the M Router's with P != 0).
/// Any other producer, count or order is refused.
pub fn inputs(pool: &mut Pool, side: Side) -> Result<Vec<Claim>> {
    let taken = pool.take(&[Segment::Rv1, Segment::Rv2, Segment::Wv]);
    let refuse = |why: &'static str| match side {
        Side::Prover => Error::Witness(why),
        Side::Verifier => Error::Reject(why),
    };
    let spartan: Vec<&Claim> = taken.iter().take(3).filter(|(by, _)| *by == tag::SPARTAN).map(|(_, c)| c).collect();
    let segs: Vec<Poly> = spartan.iter().map(|c| c.poly).collect();
    let three = [Segment::Rv1, Segment::Rv2, Segment::Wv].iter().all(|&s| segs.iter().filter(|&&p| p == Poly::Virtual(s)).count() == 1);
    if spartan.len() != 3 || !three {
        return Err(refuse("register Twist: not Spartan's three claims on Rv1, Rv2 and Wv first"));
    }
    match taken.get(3) {
        Some((by, c)) if *by == tag::STORE && c.poly == Poly::Virtual(Segment::Rv2) => {}
        _ => return Err(refuse("register Twist: not the store Router's claim on Rv2 after Spartan's")),
    }
    if taken[4..].iter().any(|(by, _)| *by != tag::DL_B) {
        return Err(refuse("register Twist: a claim on Rv1, Rv2 or Wv from a producer other than DL-B"));
    }
    let mut rest: Vec<Claim> = taken.into_iter().map(|(_, c)| c).collect();
    let mut out = Vec::with_capacity(rest.len());
    for seg in [Segment::Rv1, Segment::Rv2, Segment::Wv] {
        let k = rest.iter().position(|c| c.poly == Poly::Virtual(seg)).expect("checked above");
        out.push(rest.remove(k));
    }
    out.extend(rest);
    Ok(out)
}

fn push(pool: &mut Pool, out: register::RegOut) {
    pool.push(tag::REGISTER, Claims { claims: out.mosaic, addr: out.addr, ..Claims::default() });
}

pub fn prove<P: ProverJ>(tr: &mut P, pub_: &PublicJ, wit: &WitnessJ, pool: &mut Pool) -> Result<()> {
    let inputs = inputs(pool, Side::Prover)?;
    let t = &wit.cpu.trace;
    let (ports, inc_reg) = (t.ports.read(), t.inc_reg.read());
    let columns = register::RegisterColumns { ports: &ports, inc_reg: &inc_reg };
    push(pool, register::prove_k1_columns(tr, &pub_.circuits.cpu, columns, &inputs)?);
    Ok(())
}

pub fn verify<V: VerifierJ>(tr: &mut V, pub_: &PublicJ, pool: &mut Pool) -> Result<()> {
    let inputs = inputs(pool, Side::Verifier)?;
    push(pool, register::verify_k1(tr, &pub_.circuits.cpu, &inputs)?);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::protocol::K;

    /// The stage on a real kind-1 run (I1, plan §3.6 row 10): an honest run of a mixed program with a SHA-256 inline
    /// (its temporaries are cells 32..127) through J4x's executor, J4k's kind-1 circuit, J4x's planes and `TraceJ`
    /// (`ports`, `inc_reg`), n = 12. The input pool is Spartan's Rv1, Rv2, Wv and the store Router's rv2 at random
    /// points with their true values; the stage proves and verifies; every Mosaic claim (Inc_reg) is true on the
    /// trace, and every address claim for Trees B is true on the committed address bits of the planes. A false input
    /// claim is rejected.
    mod run {
        use super::super::{prove, verify};
        use crate::circuit::Circuit;
        use crate::eq::eq_eval;
        use crate::jolt_eei::machine::Device;
        use crate::protocol::{mle, one, zero, Claim, Poly, Segment, TestRng, K};
        use crate::jolt_mode::advice_source::HonestHost;
        use crate::jolt_mode::exec::{run, CycleJ, DeviceView, MachineJ};
        use crate::jolt_mode::testkit::honest::gen::*;
        use crate::jolt_mode::testkit::honest::ProgramFx;
        use crate::jolt_mode::testkit::{prove_verify, table_from_rows, Parts};
        use crate::jolt_mode::trace::{mcov_bits, planes, CpuWitness, TraceJ};
        use crate::jolt_mode::types::{tag, Claims, Pool};
        use crate::jolt_mode::RAM_START;

        const N: usize = 12;

        fn word_mle(words: &[u64], point: &[K]) -> K {
            let mut tab = vec![zero(); words.len() << 6];
            for (t, &w) in words.iter().enumerate() {
                for o in 0..64 {
                    tab[o + (t << 6)] = K::from_raw(((w >> o) & 1) as u128);
                }
            }
            mle(&tab, point)
        }

        fn parts(seed: u64) -> (Parts, Vec<CycleJ>) {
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
            assert!(out.cycles.iter().any(|c| c.ra1 >= 32 || c.ra2 >= 32 || c.wa >= 32), "template cells above 31");
            let circuit = Circuit::jolt(fx.l as usize, fx.table.w_pc() as usize).expect("kind-1 circuit");
            let cpu = CpuWitness::new(planes(&circuit, &out.cycles, &fx.table, Some(&mcov_bits(&out.cycles))), TraceJ::new(&out.cycles));
            let mut parts = Parts::from_rv64imac(crate::testkit::fixture(10, 1));
            parts.circuits.cpu = circuit;
            parts.cpu = cpu;
            parts.table = table_from_rows(fx.table.w_f, fx.table.rows.clone(), fx.table.j_g, fx.table.r_pool);
            parts.params.n = N;
            (parts, out.cycles)
        }

        /// Spartan's Rv1, Rv2, Wv and the store Router's rv2 at random points; `delta` added to Wv's value.
        fn pool(cycles: &[CycleJ], seed: u64, delta: K) -> Pool {
            let mut rng = TestRng(seed);
            let col = |f: fn(&CycleJ) -> u64| cycles.iter().map(f).collect::<Vec<u64>>();
            let (rv1, rv2, wv) = (col(|c| c.rv1), col(|c| c.rv2), col(|c| c.wv));
            let mut claim = |seg: Segment, words: &[u64], d: K| {
                let point = rng.ks(6 + N);
                Claim { poly: Poly::Virtual(seg), value: word_mle(words, &point) + d, point }
            };
            let spartan = vec![claim(Segment::Rv1, &rv1, zero()), claim(Segment::Rv2, &rv2, zero()), claim(Segment::Wv, &wv, delta)];
            let store = vec![claim(Segment::Rv2, &rv2, zero())];
            let mut pool = Pool::default();
            pool.push(tag::SPARTAN, Claims { claims: spartan, ..Claims::default() });
            pool.push(tag::STORE, Claims { claims: store, ..Claims::default() });
            pool
        }

        #[test]
        fn the_register_stage_proves_and_verifies_a_kind1_run() {
            let (parts, cycles) = parts(0x4e9);
            let (pub_, wit) = (parts.public(), parts.witness());
            let (mut pp, mut vp) = (pool(&cycles, 7, zero()), pool(&cycles, 7, zero()));
            let (p, v, _) = prove_verify(|tr| prove(tr, &pub_, &wit, &mut pp), |tr| verify(tr, &pub_, &mut vp));
            p.expect("prover");
            v.expect("verifier");
            let committed = pp.committed();
            let mosaic: Vec<&Claim> = committed.iter().filter(|(t, _)| *t == tag::REGISTER).map(|(_, c)| c).collect();
            // One Inc_reg claim per distinct write value point and one per distinct value point of the inputs (the
            // Twist's plan): here every input is at its own point, so 1 + 4.
            assert_eq!(mosaic.len(), 1 + 4, "the Twist's Inc_reg claims");
            let inc: Vec<u64> = cycles.iter().map(|c| c.inc_reg).collect();
            for c in &mosaic {
                assert_eq!(c.value, word_mle(&inc, &c.point), "an Inc_reg claim is true on the trace");
            }
            let addr = pp.take_addr();
            assert_eq!(addr.len(), 4, "RA1, RA2, WA at (r_k, r_t) and WA at (r_k, r_val)");
            let planes = wit.cpu.planes();
            for (by, a) in &addr {
                assert_eq!(*by, tag::REGISTER);
                assert_eq!(a.bits.len(), 7, "7-bit addresses (128 cells)");
                let tab: Vec<K> = (0..1usize << N)
                    .map(|t| {
                        let bits: Vec<K> = a.bits.iter().map(|&z| if (planes.word(z, t / 64) >> (t % 64)) & 1 == 1 { one() } else { zero() }).collect();
                        eq_eval(&a.rho, &bits)
                    })
                    .collect();
                assert_eq!(a.value, mle(&tab, &a.point), "an address claim is true on the planes' address bits");
            }
            // A false Wv claim: the verifier rejects.
            let (mut pp, mut vp) = (pool(&cycles, 7, one()), pool(&cycles, 7, one()));
            let (_, v, _) = prove_verify(|tr| prove(tr, &pub_, &wit, &mut pp), |tr| verify(tr, &pub_, &mut vp));
            assert!(v.is_err(), "a false Wv claim is rejected");
        }
    }

    fn claim(seg: Segment, tag: u64) -> Claim {
        Claim { poly: Poly::Virtual(seg), point: vec![K::from_raw(tag as u128)], value: K::from_raw(tag as u128) }
    }

    #[test]
    fn inputs_keep_rv64imac_order() {
        // Production order: Spartan's Wv, Rv1, Rv2 (any order), an unrelated claim, the store Router's rv2, the M
        // Router's Rv1.
        let mut pool = Pool::default();
        let spartan = [(Segment::Wv, 1), (Segment::Rv1, 2), (Segment::Rv2, 3), (Segment::Rx, 4)];
        let spartan = spartan.map(|(s, t)| claim(s, t));
        pool.push(tag::SPARTAN, Claims { claims: spartan.to_vec(), ..Claims::default() });
        pool.push(tag::STORE, Claims { claims: vec![claim(Segment::Rv2, 5)], ..Claims::default() });
        pool.push(tag::DL_B, Claims { claims: vec![claim(Segment::Rv1, 6)], ..Claims::default() });
        let got = inputs(&mut pool, Side::Verifier).unwrap();
        let tags: Vec<K> = got.iter().map(|c| c.value).collect();
        assert_eq!(tags, [2u128, 3, 1, 5, 6].map(K::from_raw));
        // The unrelated claim stays; a second take finds none.
        assert_eq!(pool.take(&[Segment::Rx]).len(), 1);
        assert_eq!(inputs(&mut pool, Side::Verifier), Err(Error::Reject("register Twist: not Spartan's three claims on Rv1, Rv2 and Wv first")));
    }

    /// Producers are checked: a claim of another stage, the store Router's claim missing, or a
    /// second Spartan claim on one segment is refused on both sides.
    #[test]
    fn inputs_refuse_other_producers() {
        let spartan = || [(Segment::Rv1, 1), (Segment::Rv2, 2), (Segment::Wv, 3)].map(|(s, t)| claim(s, t)).to_vec();
        let store = || (tag::STORE, claim(Segment::Rv2, 8));
        let cases: [(&str, Vec<(&'static str, Claim)>); 6] = [
            ("a RAM claim on Rv1", vec![(tag::RAM, claim(Segment::Rv1, 7))]),
            ("no store claim", vec![(tag::DL_B, claim(Segment::Rv1, 7))]),
            ("the store's claim on Wv", vec![(tag::STORE, claim(Segment::Wv, 7))]),
            ("two DL-B claims before the store's", vec![(tag::DL_B, claim(Segment::Rv1, 7)), (tag::STORE, claim(Segment::Rv2, 8))]),
            // Past Spartan's and the store's checks, only DL-B's claims are taken.
            ("a RAM claim after the store's", vec![store(), (tag::RAM, claim(Segment::Rv1, 9))]),
            ("a second store claim", vec![store(), (tag::STORE, claim(Segment::Rv1, 9))]),
        ];
        for (what, after) in cases {
            for side in [Side::Prover, Side::Verifier] {
                let mut pool = Pool::default();
                pool.push(tag::SPARTAN, Claims { claims: spartan(), ..Claims::default() });
                for (by, c) in after.iter().cloned() {
                    pool.push(by, Claims { claims: vec![c], ..Claims::default() });
                }
                assert!(inputs(&mut pool, side).is_err(), "{what}");
            }
        }
        let mut pool = Pool::default();
        let twice = [(Segment::Rv1, 1), (Segment::Rv1, 2), (Segment::Wv, 3)].map(|(s, t)| claim(s, t)).to_vec();
        pool.push(tag::SPARTAN, Claims { claims: twice, ..Claims::default() });
        pool.push(tag::STORE, Claims { claims: vec![claim(Segment::Rv2, 5)], ..Claims::default() });
        assert!(inputs(&mut pool, Side::Verifier).is_err(), "Spartan's Rv1 twice and no Rv2");
    }
}
