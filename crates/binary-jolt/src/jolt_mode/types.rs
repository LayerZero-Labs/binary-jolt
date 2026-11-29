//! The types every kind-1 stage shares (docs/j4-implementation-plan.md §2.15): the public
//! input and the witness, composed of one sub-struct per lane that each lane defines and extends in its own file, and
//! the claim pool the stages read and write. A lane never edits this file; a new shared field goes through J4.0.

use super::advice::{AdvicePublic, AdviceWitness};
use super::circuit::CircuitsJ;
use super::params::{ProgramKey, ProofParams};
use super::program_slot::{ProgramPublic, ProgramWitness};
use super::ram::{RamPublic, RamWitness};
use super::slots::{SlotLayout, SlotWitness};
use super::table::TableJ;
use super::trace::CpuWitness;
use crate::frontend::PairWitness;
use crate::protocol::{Claim, EqAddrClaim, Error, Poly, Result, Segment, K};
use crate::statement_jolt::JoltStatement;
use crate::witness::Planes;

/// A column group of the code table, as a component of the program slot's polynomial Prog (J9.3, J9.4).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ProgGroup {
    Rom0,
    Rom1,
    Rom3,
    QKind,
    QLd,
    QSt,
}

/// A component of a precommitted slot's polynomial (J10.4).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum SlotPoly {
    /// Prog.X for a column group X of the table (J9.4's V_i claims).
    Program(ProgGroup),
    /// Prog.img, the image component Img′ (J9.5's u_q claims).
    ProgramImage,
    /// T, the trusted-advice bits (J7.3).
    TrustedAdvice,
}

/// p~(point) = value on a component of a precommitted slot; the point lists the component's variables low first, as
/// [`Claim`]'s.
#[derive(Clone, Debug, PartialEq)]
pub struct SlotClaim {
    pub poly: SlotPoly,
    pub point: Vec<K>,
    pub value: K,
}

/// The claim lists of the precommitted slots, in production order (J10.4): the program slot's (RAM Twist's image
/// claims, then Shout's V_i) and the trusted-advice slot's (RAM Twist step 1's two claims).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct SlotClaims {
    pub program: Vec<SlotClaim>,
    pub trusted: Vec<SlotClaim>,
}

/// What a stage hands to the pool, or a term (`ram::m0::M0Term`) to its stage: claims on committed components and
/// on virtual segments, product-tree address claims, and claims on precommitted slots.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Claims {
    pub claims: Vec<Claim>,
    pub addr: Vec<EqAddrClaim>,
    pub slots: SlotClaims,
}

/// The pool tags of the kind-1 stages (J4.0, frozen): the `stage` a stage passes to [`Pool::push`] and the `by` of
/// J4k's claim manifest (`super::circuit::ClaimId`). One tag per stage call of J13.2, in production order, so a list's
/// tags never decrease along [`tag::ORDER`].
pub mod tag {
    /// CPU Spartan (stage 3).
    pub const SPARTAN: &str = "spartan";
    /// Next and the kind-1 boundary, `rom.halt_ok(T − 1)` included (stage 4).
    pub const NEXT: &str = "next";
    /// The shift and load Routers (stage 5).
    pub const ROUTERS: &str = "routers";
    /// The M block: M-Spartan, the product relation, the pair stage, DL-M1/M2, the row merge (stages 6-8).
    pub const MBLOCK: &str = "mblock";
    /// The fresh Inc_ram point and the store Router (stage 9).
    pub const STORE: &str = "store";
    /// RAM Twist with the region and final-RAM terms (stage 10).
    pub const RAM: &str = "ram";
    /// Trees A (stage 11).
    pub const TREES_A: &str = "trees_a";
    /// DL-A (stage 12).
    pub const DL_A: &str = "dl_a";
    /// DL-B with the M Router's t phase, Trees M and the pair table's tree (stage 13).
    pub const DL_B: &str = "dl_b";
    /// The register Twist (stage 14).
    pub const REGISTER: &str = "register";
    /// Trees B (stage 15).
    pub const TREES_B: &str = "trees_b";
    /// DL-C (stage 16).
    pub const DL_C: &str = "dl_c";
    /// Shout and the Shout tree (stage 17).
    pub const SHOUT: &str = "shout";
    /// Every tag in production order.
    pub const ORDER: [&str; 13] =
        [SPARTAN, NEXT, ROUTERS, MBLOCK, STORE, RAM, TREES_A, DL_A, DL_B, REGISTER, TREES_B, DL_C, SHOUT];
}

/// The claim pool between the kind-1 stages (README 5.0's pool rule; J13.3 as fixed in review: every list
/// is in **production order**). Each stage takes the claims of the segments it owns from the pool and pushes what it
/// produces, tagged with its name, so a stage's merge never edits the orchestrator, and the census can compare each
/// list with the kind-1 claim manifest (`super::circuit::ClaimManifest`).
#[derive(Clone, Debug, Default)]
pub struct Pool {
    /// Claims on G's committed components, for Mosaic, with their producing stage.
    committed: Vec<(&'static str, Claim)>,
    /// Claims on virtual segments waiting for their owner stage.
    virt: Vec<(&'static str, Claim)>,
    /// Address claims waiting for the next product-tree stage.
    addr: Vec<(&'static str, EqAddrClaim)>,
    /// Claims on the precommitted slots.
    slots: SlotClaims,
}

impl Pool {
    /// Adds a stage's output under its tag ([`tag`]), keeping production order.
    pub fn push(&mut self, stage: &'static str, out: Claims) {
        for c in out.claims {
            match c.poly {
                Poly::Committed(_) => self.committed.push((stage, c)),
                Poly::Virtual(_) => self.virt.push((stage, c)),
            }
        }
        self.addr.extend(out.addr.into_iter().map(|a| (stage, a)));
        self.slots.program.extend(out.slots.program);
        self.slots.trusted.extend(out.slots.trusted);
    }

    /// The waiting virtual claims as (producer, polynomial), in production order: the I1 harness prints them when a stage
    /// refuses its intake (`assemble::prove_stages`).
    pub fn producers(&self) -> Vec<(&'static str, String)> {
        self.virt.iter().map(|(by, c)| (*by, format!("{:?}", c.poly))).collect()
    }

    /// Removes and returns every virtual claim on one of `segs`, in production order, with its producer.
    pub fn take(&mut self, segs: &[Segment]) -> Vec<(&'static str, Claim)> {
        let owned = |(_, c): &(&'static str, Claim)| matches!(c.poly, Poly::Virtual(s) if segs.contains(&s));
        let (yes, no) = std::mem::take(&mut self.virt).into_iter().partition(owned);
        self.virt = no;
        yes
    }

    /// Removes the one virtual claim on `seg`; anything else is a rejection.
    pub fn take_one(&mut self, seg: Segment) -> Result<Claim> {
        let mut v = self.take(&[seg]);
        match (v.pop(), v.is_empty()) {
            (Some((_, c)), true) => Ok(c),
            _ => Err(Error::Reject("expected exactly one claim")),
        }
    }

    /// Removes the claims on `seg` and requires exactly the producers `tags`, in this order: a fixed hand-off between
    /// stages, such as RAM Twist's two ramrv claims (the load Router's, `tag::ROUTERS`, then the store Router's,
    /// `tag::STORE`: README 5.7's inputs 0 and 1). Any other count or producer is a rejection.
    pub fn take_exact(&mut self, seg: Segment, tags: &[&'static str]) -> Result<Vec<Claim>> {
        let got = self.take(&[seg]);
        if got.len() != tags.len() || got.iter().zip(tags).any(|((t, _), want)| t != want) {
            return Err(Error::Reject("claims of another count or producer"));
        }
        Ok(got.into_iter().map(|(_, c)| c).collect())
    }

    /// Removes every pending address claim (the next product-tree stage takes them all), in production order.
    pub fn take_addr(&mut self) -> Vec<(&'static str, EqAddrClaim)> {
        std::mem::take(&mut self.addr)
    }

    /// The committed claims so far, in production order.
    pub fn committed(&self) -> &[(&'static str, Claim)] {
        &self.committed
    }

    /// Mosaic's input: the committed claims and the slot claims; rejects if a virtual or an address claim is left.
    pub fn into_mosaic(self) -> Result<(Vec<(&'static str, Claim)>, SlotClaims)> {
        if !self.virt.is_empty() || !self.addr.is_empty() {
            return Err(Error::Reject("unrouted claims before Mosaic"));
        }
        Ok((self.committed, self.slots))
    }
}

/// Public inputs of the kind-1 frontend verifier, one part per owner. Every field is computed by the verifier from its
/// program key, its parameter set and the statement, never from the proof (J4).
pub struct PublicJ<'a> {
    /// The kind-1 CPU circuit for (L, w_pc), the M circuit for P, their maps and manifests (J4k).
    pub circuits: &'a CircuitsJ,
    /// The program key, the parameter set and the statement (J4s).
    pub key: &'a ProgramKey,
    pub params: &'a ProofParams,
    pub statement: &'a JoltStatement,
    /// The code table: the verifier's own in full-program mode (J9.3 mode 0), `None` in committed mode (J4b1).
    pub table: Option<&'a TableJ>,
    /// The window, masks, output block and input term (J4a).
    pub ram: &'a RamPublic,
    /// The advice regions and the declared d_U (J4c).
    pub advice: &'a AdvicePublic,
    /// The image term and the program slot's shape (J4b2).
    pub program: &'a ProgramPublic,
    /// The slots, the kind-1 G layout and each slot's committed size (J4m).
    pub slots: &'a SlotLayout,
}

/// The M table's witness, as the RV64IMAC protocol's `crate::frontend::StageWitness` holds it (J4.0: the M block is the RV64IMAC protocol's).
pub struct MWitness<'a> {
    pub mplanes: &'a Planes,
    pub tau: &'a [u32],
    pub pair: Option<PairWitness<'a>>,
}

/// The prover's kind-1 witness, one part per owner.
pub struct WitnessJ<'a> {
    /// The kind-1 z planes and trace columns (J4x).
    pub cpu: &'a CpuWitness,
    /// The code table (J4b1).
    pub table: &'a TableJ,
    /// The M and pair tables (J4.0).
    pub m: MWitness<'a>,
    /// RAM Twist's prover data (J4a).
    pub ram: &'a RamWitness,
    /// The advice strings and their polynomials (J4c).
    pub advice: &'a AdviceWitness,
    /// Prog and its prover data (J4b2).
    pub program: &'a ProgramWitness,
    /// G's packed bits and the precommitted slots' bits, as committed (J4m).
    pub slots: &'a SlotWitness,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tags_are_distinct_and_ordered() {
        for (i, a) in tag::ORDER.iter().enumerate() {
            assert!(tag::ORDER[..i].iter().all(|b| b != a), "{a}");
        }
        assert_eq!(tag::ORDER.iter().position(|&t| t == tag::STORE), Some(4));
    }

    #[test]
    fn the_pool_keeps_production_order() {
        let c = |seg: Segment, v: u128| Claim { poly: Poly::Virtual(seg), point: vec![], value: K::from_raw(v) };
        let mut pool = Pool::default();
        pool.push(tag::SPARTAN, Claims { claims: vec![c(Segment::Rom0, 1), c(Segment::Rx, 2)], ..Claims::default() });
        pool.push(tag::NEXT, Claims { claims: vec![c(Segment::Rom0, 3)], ..Claims::default() });
        let got = pool.take(&[Segment::Rom0]);
        assert_eq!(got.iter().map(|(t, cl)| (*t, cl.value)).collect::<Vec<_>>(), vec![(tag::SPARTAN, K::from_raw(1)), (tag::NEXT, K::from_raw(3))]);
        assert!(pool.take_one(Segment::Rom0).is_err());
        assert!(pool.clone().into_mosaic().is_err());
        pool.take_one(Segment::Rx).unwrap();
        assert!(pool.clone().into_mosaic().is_ok());
        // The ramrv hand-off: the load Router's claim, then the store Router's; another order or count is rejected.
        let ramrv = |pool: &mut Pool, tags: &[&'static str]| {
            for (i, t) in tags.iter().enumerate() {
                pool.push(t, Claims { claims: vec![c(Segment::RamRv, 10 + i as u128)], ..Claims::default() });
            }
        };
        let mut p = pool.clone();
        ramrv(&mut p, &[tag::ROUTERS, tag::STORE]);
        let got = p.take_exact(Segment::RamRv, &[tag::ROUTERS, tag::STORE]).unwrap();
        assert_eq!(got.iter().map(|c| c.value).collect::<Vec<_>>(), vec![K::from_raw(10), K::from_raw(11)]);
        for tags in [&[tag::STORE, tag::ROUTERS][..], &[tag::ROUTERS][..], &[tag::ROUTERS, tag::STORE, tag::STORE][..]] {
            let mut p = pool.clone();
            ramrv(&mut p, tags);
            assert!(p.take_exact(Segment::RamRv, &[tag::ROUTERS, tag::STORE]).is_err(), "{tags:?}");
        }
    }
}
