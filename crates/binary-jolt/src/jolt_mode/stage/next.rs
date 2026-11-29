//! Next and the kind-1 boundary (README 5.2
//! as amended; J13.3: μ = (pc, pc_hi, cause, halt); J5.7: pc(0) = the entry coordinate, halt(T − 1) = 0, and the
//! known-value claim rom.halt_ok(T − 1) = 1, pushed for Shout). Takes NextPc, NextPcHi, NextCause, NextHalt; pushes, under
//! [`tag::NEXT`], the Mosaic claims (D.pc, D.pc_hi, D.cause, D.halt at r′, then the boundary's) and rom0's halt_ok claim.
//!
//! The reduction is `crate::next::{prove_k1, verify_k1}`; this file reads its inputs from the parts: D's z columns from
//! the kind-1 CPU circuit (J4k), w_hi from the key's w_f (`table::w_hi`, J9.1), pc_F = e_entry − code_base (J5.7; the
//! key's P_entry holds) and halt_ok's rom0 column (`wvec::w_offset`, J9.1's W order).

use crate::columns::roles;
use crate::next::{self, BoundaryK1, NextOutK1, PartK1};
use crate::protocol::{Claim, Error, Result, Segment};
use crate::jolt_mode::table::{self, wvec, wvec::WFieldJ};
use crate::jolt_mode::types::{tag, Claims, Pool, PublicJ, WitnessJ};
use crate::jolt_mode::{ProverJ, VerifierJ, RAM_START};

/// D.pc_hi's z block in the kind-1 CPU circuit (J9.1 `direct.state.pc_hi`; the circuit's segment name, J4k's).
pub const PC_HI: &str = "c0.state.pc_hi";

/// The virtual segments Next takes, in μ's order.
const SEGMENTS: [Segment; 4] = [Segment::NextPc, Segment::NextPcHi, Segment::NextCause, Segment::NextHalt];


/// The parts and the boundary data of the stage, from the public parts.
fn setup(pub_: &PublicJ) -> Result<(Vec<PartK1>, BoundaryK1)> {
    let seg = |name: &str| pub_.circuits.cpu.segments.get(name).cloned().ok_or(Error::Reject("next: a D block is missing from the circuit"));
    let w_pc = pub_.key.w_f + 1;
    let w_hi = table::w_hi(w_pc) as usize;
    let pc_hi = if w_hi == 0 { Vec::new() } else { seg(PC_HI)? };
    if pc_hi.len() != w_hi {
        return Err(Error::Reject("next: D.pc_hi's width is not w_hi"));
    }
    let parts = next::parts_k1(seg(roles::PC)?, pc_hi, seg(roles::CAUSE)?, seg(roles::HALT)?);
    let entry = pub_.key.entry.checked_sub(RAM_START).ok_or(Error::Reject("next: entry below code_base"))?;
    let halt_ok_col = wvec::w_offset(WFieldJ::HaltOk, w_pc) as usize;
    Ok((parts, BoundaryK1 { entry, halt_ok_col }))
}

fn take(pool: &mut Pool) -> Vec<Claim> {
    pool.take(&SEGMENTS).into_iter().map(|(_, c)| c).collect()
}

fn push(pool: &mut Pool, out: NextOutK1) {
    let mut claims = out.claims;
    claims.push(out.halt_ok);
    pool.push(tag::NEXT, Claims { claims, ..Claims::default() });
}

pub fn prove<P: ProverJ>(tr: &mut P, pub_: &PublicJ, wit: &WitnessJ, pool: &mut Pool) -> Result<()> {
    let (parts, boundary) = setup(pub_)?;
    let inputs = take(pool);
    let out = next::prove_k1(tr, &wit.cpu.planes(), pub_.params.n, &parts, &inputs, &boundary)?;
    push(pool, out);
    Ok(())
}

pub fn verify<V: VerifierJ>(tr: &mut V, pub_: &PublicJ, pool: &mut Pool) -> Result<()> {
    let (parts, boundary) = setup(pub_)?;
    let shape: Vec<_> = parts.iter().map(|p| (p.seg, p.comp)).collect();
    let inputs = take(pool);
    let out = next::verify_k1(tr, pub_.params.n, &shape, &inputs, &boundary)?;
    push(pool, out);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::columns::Component;
    use crate::protocol::{bits_point, mle, one, zero, Poly, TestRng, K};
    use crate::jolt_mode::testkit::{prove_verify, Parts};

    /// The stage on the test kit's parts (an RV64IMAC fixture: w_f = 8, so w_hi = 0; entry = code_base, pc_F = 0): Spartan's
    /// next claims in the pool in, under tag "spartan"; out, under tag "next": Next's Mosaic claims (true), the boundary's
    /// and rom0's halt_ok claim at T − 1, which stays in the pool for Shout. Prover and verifier leave the same pool.
    #[test]
    fn the_stage_takes_spartans_claims_and_leaves_its_own() {
        let parts = Parts::from_rv64imac(crate::testkit::fixture(8, 91));
        let (public, witness) = (parts.public(), parts.witness());
        let n = parts.params.n;
        let t = 1usize << n;
        let mut rng = TestRng(91);
        let r_u = rng.ks(n);
        let cols = |name: &str| parts.circuits.cpu.segments[name].clone();
        let cpu = parts.cpu.planes();
        let bit = |z: usize, u: usize| (cpu.word(z, u >> 6) >> (u & 63)) & 1 == 1;
        let column_table = |cs: &[usize], shift: &dyn Fn(usize) -> usize| -> Vec<K> {
            (0..cs.len() * t).map(|i| K::from_raw(bit(cs[i % cs.len()], shift(i / cs.len())) as u128)).collect()
        };
        let spartan: Vec<Claim> = [(Segment::NextPc, roles::PC), (Segment::NextCause, roles::CAUSE), (Segment::NextHalt, roles::HALT)]
            .into_iter()
            .map(|(seg, name)| {
                let cs = cols(name);
                let point = [rng.ks(cs.len().trailing_zeros() as usize), r_u.clone()].concat();
                let value = mle(&column_table(&cs, &|u| if u + 1 < t { u + 1 } else { u }), &point);
                Claim { poly: Poly::Virtual(seg), point, value }
            })
            .collect();
        let seed = || {
            let mut pool = Pool::default();
            pool.push(tag::SPARTAN, Claims { claims: spartan.clone(), ..Claims::default() });
            pool
        };
        let (p, v, _) = prove_verify(
            |tr| {
                let mut pool = seed();
                prove(tr, &public, &witness, &mut pool).map(|()| pool)
            },
            |tr| {
                let mut pool = seed();
                verify(tr, &public, &mut pool).map(|()| pool)
            },
        );
        let (mut p, mut v) = (p.unwrap(), v.unwrap());
        assert_eq!(p.committed(), v.committed());
        let committed = v.committed();
        assert_eq!(committed.len(), 3 + 4, "Next's 3 claims (w_hi = 0), then the boundary's 4");
        assert!(committed.iter().all(|(stage, _)| *stage == tag::NEXT));
        for (_, c) in &committed[..3] {
            let Poly::Committed(comp) = c.poly else { unreachable!() };
            let name = match comp {
                Component::Pc => roles::PC,
                Component::Cause => roles::CAUSE,
                _ => roles::HALT,
            };
            assert_eq!(mle(&column_table(&cols(name), &|u| u), &c.point), c.value, "{comp:?}");
        }
        assert_eq!(committed[3].1.value, zero(), "D.pc(0) = pc_F = 0 bits");
        let (hp, hv) = (p.take(&[Segment::Rom0]), v.take(&[Segment::Rom0]));
        assert_eq!(hp, hv);
        let point = [bits_point(59, 7), vec![one(); n]].concat();
        assert_eq!(hv, vec![(tag::NEXT, Claim { poly: Poly::Virtual(Segment::Rom0), point, value: one() })]);
        assert!(v.take(&SEGMENTS).is_empty(), "Next took every next claim");
    }

}
