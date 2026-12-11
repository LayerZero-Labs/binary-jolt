//! Public inputs, witnesses, and the claim pool shared by the Jolt-compatible stages.

use super::advice::{AdvicePublic, AdviceWitness};
use super::circuit::CircuitsJ;
use super::params::{ProgramKey, ProofParams};
use super::program_slot::{ProgramPublic, ProgramWitness};
use super::ram::{RamPublic, RamWitness};
use super::slots::{SlotLayout, SlotWitness};
use super::table::TableJ;
use super::trace::CpuWitness;
/// Cycle indices and bit planes for the optional multiplication pair table.
#[derive(Clone, Copy)]
pub struct PairWitness<'a> {
    pub tau: &'a [u32],
    pub planes: &'a Planes,
}
use crate::protocol::{Claim, EqAddrClaim, Error, Poly, Result, Segment, K};
use crate::subprotocols::tree::WeightedAddrClaim;
use crate::zkvm::statement::JoltStatement;
use crate::zkvm::witness::Planes;

/// A column group of the code table. The program slot contains the physical groups in `program_slot::GROUPS`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ProgGroup {
    Rom0,
    Rom1,
    Rom3,
    QKind,
    QLd,
    QSt,
    /// Seven effective write-address bits in the preprocessed program.
    WriteAddress,
    /// Register-selector views. Shout authenticates these through the program address bits.
    Read1Selector,
    Read2Selector,
    WriteSelector,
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

/// The pool tags of the Jolt stages (J4.0, frozen): the `stage` a stage passes to [`Pool::push`] and the `by` of
/// claim manifest (`super::circuit::ClaimId`). One tag per stage call of J13.2, in production order, so a list's
/// tags never decrease along [`tag::ORDER`].
pub mod tag {
    /// CPU Spartan (stage 3).
    pub const SPARTAN: &str = "spartan";
    /// Next and the Jolt boundary, `rom.halt_ok(T − 1)` included (stage 4).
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
    /// DL-B with the M Router's t phase, Trees M and the pair table's tree (stage 13; the trees on the Trees M lane).
    pub const DL_B: &str = "dl_b";
    /// The register Twist (stage 14).
    pub const REGISTER: &str = "register";
    /// DL-C (stage 16).
    pub const DL_C: &str = "dl_c";
    /// Shout and the Shout tree (stage 17).
    pub const SHOUT: &str = "shout";
    /// The ML-DSA lane's join (specs/nullstar/mldsa.md V12): its claim on U and its slot claim on T.
    pub const MLDSA: &str = "mldsa";
    /// Every tag in production order.
    pub const ORDER: [&str; 13] =
        [SPARTAN, NEXT, ROUTERS, MBLOCK, STORE, RAM, TREES_A, DL_A, DL_B, REGISTER, DL_C, SHOUT, MLDSA];
}

/// The claim pool between the Jolt stages (README 5.0's pool rule; J13.3 as fixed in review: every list
/// is in **production order**). Each stage takes the claims of the segments it owns from the pool and pushes what it
/// produces, tagged with its name, so a stage's merge never edits the orchestrator, and the census can compare each
/// list with the Jolt claim manifest (`super::circuit::ClaimManifest`).
/// Trees M's input, left by DL-B with an M table for the Trees M lane's fork: the M Router's weighted address claim on
/// the single table and, with design C, the pair table's. Both are fixed on the main transcript before σ_TM.
#[derive(Clone, Debug, PartialEq)]
pub struct TreesMInput {
    pub addr: WeightedAddrClaim,
    pub pair_addr: Option<WeightedAddrClaim>,
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct Pool {
    /// Claims on G's committed components, for Mosaic, with their producing stage.
    committed: Vec<(&'static str, Claim)>,
    /// Claims on virtual segments waiting for their owner stage.
    virt: Vec<(&'static str, Claim)>,
    /// Address claims waiting for the next product-tree stage.
    addr: Vec<(&'static str, EqAddrClaim)>,
    /// Claims on the precommitted slots.
    slots: SlotClaims,
    /// Trees M's input from DL-B until the Trees M lane's fork takes it.
    trees_m: Option<TreesMInput>,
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

    /// Inserts a lane's pool (J13.2: the M block, or Trees M and the pair table's tree, on a transcript instance of
    /// its own, run beside the main chain) where the serial stage order puts its claims: the lane's committed and
    /// virtual claims, each list in its order, before the first entry of the same list whose producer comes after
    /// `stage` in [`tag::ORDER`]. The result is, entry for entry, the pool of the inline schedule, whose lane pushes
    /// straight into this pool: every list is in production order, [`Pool::take`] keeps the survivors in order, and no
    /// stage between the fork and the join takes a claim of the lane's segments. Rejects a lane with address or slot
    /// claims (neither lane makes any), with a pending Trees M input, or with a claim of another producer than `stage`.
    pub fn splice(&mut self, stage: &'static str, lane: Pool) -> Result<()> {
        let rank = |t: &str| tag::ORDER.iter().position(|&o| o == t);
        let at = rank(stage).ok_or(Error::Reject("a lane spliced at an unknown stage"))?;
        if !lane.addr.is_empty() || lane.slots != SlotClaims::default() {
            return Err(Error::Reject("a lane with address or slot claims"));
        }
        if lane.trees_m.is_some() {
            return Err(Error::Reject("a lane with a pending Trees M input"));
        }
        if lane.committed.iter().chain(&lane.virt).any(|(t, _)| *t != stage) {
            return Err(Error::Reject("a lane claim of another producer"));
        }
        let insert = |list: &mut Vec<(&'static str, Claim)>, from: Vec<(&'static str, Claim)>| {
            let pos = list.iter().position(|(t, _)| rank(t).is_some_and(|r| r > at)).unwrap_or(list.len());
            list.splice(pos..pos, from);
        };
        insert(&mut self.committed, lane.committed);
        insert(&mut self.virt, lane.virt);
        Ok(())
    }

    /// Leaves Trees M's input for the Trees M lane's fork (DL-B with an M table).
    pub fn set_trees_m(&mut self, input: TreesMInput) {
        self.trees_m = Some(input);
    }

    /// Takes Trees M's input at the Trees M lane's fork; a rejection when DL-B left none.
    pub fn take_trees_m(&mut self) -> Result<TreesMInput> {
        self.trees_m.take().ok_or(Error::Reject("no Trees M input at the Trees M lane's fork"))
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

    /// The virtual claims waiting for their owner stage, in production order (read by the WHIR-built frontend tests).
    #[cfg(all(test, feature = "pcs-whir"))]
    pub(crate) fn virtual_claims(&self) -> &[(&'static str, Claim)] {
        &self.virt
    }

    /// Mosaic's input: the committed claims and the slot claims; rejects if a virtual or an address claim, or Trees M's
    /// input, is left.
    pub fn into_mosaic(self) -> Result<(Vec<(&'static str, Claim)>, SlotClaims)> {
        if !self.virt.is_empty() || !self.addr.is_empty() {
            return Err(Error::Reject("unrouted claims before Mosaic"));
        }
        if self.trees_m.is_some() {
            return Err(Error::Reject("Trees M's input left before Mosaic"));
        }
        Ok((self.committed, self.slots))
    }
}

/// Public inputs of the Jolt frontend verifier, one part per owner. Every field is computed by the verifier from its
/// program key, its parameter set and the statement, never from the proof (J4).
pub struct PublicJ<'a> {
    /// Verifier-selected read-only module tables, placed inside G.U.
    pub modules: &'a [super::modules::Table],
    /// The Jolt CPU circuit for (L, w_pc), the M circuit for P, their maps and manifests.
    pub circuits: &'a CircuitsJ,
    /// The program key, the parameter set and the statement.
    pub key: &'a ProgramKey,
    pub params: &'a ProofParams,
    pub statement: &'a JoltStatement,
    /// The code table: the verifier's own in full-program mode (J9.3 mode 0), `None` in committed mode.
    pub table: Option<&'a TableJ>,
    /// The window, masks, output block and input term.
    pub ram: &'a RamPublic,
    /// The advice regions and the declared d_U.
    pub advice: &'a AdvicePublic,
    /// The image term and the program slot's shape.
    pub program: &'a ProgramPublic,
    /// The slots, the Jolt G layout and each slot's committed size.
    pub slots: &'a SlotLayout,
    /// Linked ML-DSA mode (specs/nullstar/mldsa.md V12): the lane (set and b), exactly when the statement and the parameter set
    /// have it. The circuit is always the set's canonical one (`circuit::canonical` of its instance).
    pub mldsa: Option<&'a crate::mldsa::lane::LanePublic>,
}

/// The M table's witness (J4.0: the M block is the RV64IMAC protocol's).
pub struct MWitness<'a> {
    pub mplanes: &'a Planes,
    pub tau: &'a [u32],
    pub pair: Option<PairWitness<'a>>,
}

/// The prover's Jolt witness, one part per owner.
pub struct WitnessJ<'a> {
    /// The Jolt z planes and trace columns.
    pub cpu: &'a CpuWitness,
    /// The code table.
    pub table: &'a TableJ,
    /// The M and pair tables (J4.0).
    pub m: MWitness<'a>,
    /// RAM Twist's prover data.
    pub ram: &'a RamWitness,
    /// The advice strings and their polynomials.
    pub advice: &'a AdviceWitness,
    /// Prog and its prover data.
    pub program: &'a ProgramWitness,
    /// G's packed bits and the precommitted slots' bits, as committed.
    pub slots: &'a SlotWitness,
    /// The ML-DSA lane's witness, exactly when the public input has the lane.
    pub mldsa: Option<&'a crate::mldsa::lane::LaneWitness>,
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::zkvm::columns::Component;

    fn claim(poly: Poly, x: u128) -> Claim {
        Claim { poly, point: vec![K::from_raw(x)], value: K::from_raw(x + 1) }
    }

    fn virt(seg: Segment, x: u128) -> Claim {
        claim(Poly::Virtual(seg), x)
    }

    fn committed(c: Component, x: u128) -> Claim {
        claim(Poly::Committed(c), x)
    }

    fn out(claims: Vec<Claim>) -> Claims {
        Claims { claims, ..Claims::default() }
    }

    /// The M block's output: committed and virtual claims, interleaved.
    fn m_block() -> Claims {
        out(vec![committed(Component::MQ, 40), virt(Segment::MX, 41), virt(Segment::MP, 42), committed(Component::MQ, 43), virt(Segment::MA, 44)])
    }

    /// The stages from Spartan to DL-B's intake on `pool`, with the takes of CPU segments between them: the M block at
    /// its serial place when `lane` is `None`, else into `lane`'s own pool, spliced in at the join. Returns what each
    /// take removed, then DL-B's take of every segment left.
    fn stages(pool: &mut Pool, lane: Option<Pool>) -> Vec<Vec<(&'static str, Claim)>> {
        let mut taken = Vec::new();
        pool.push(tag::SPARTAN, out(vec![committed(Component::Rest0, 1), virt(Segment::Rv1, 2), virt(Segment::Mcov, 3)]));
        pool.push(tag::NEXT, out(vec![virt(Segment::NextPc, 4), committed(Component::Pc, 5)]));
        pool.push(tag::ROUTERS, out(vec![virt(Segment::RamRv, 6), virt(Segment::Wv, 7)]));
        if lane.is_none() {
            pool.push(tag::MBLOCK, m_block());
        }
        pool.push(tag::STORE, out(vec![virt(Segment::RamRv, 8), committed(Component::IncRam, 9)]));
        taken.push(pool.take_exact(Segment::RamRv, &[tag::ROUTERS, tag::STORE]).unwrap().into_iter().map(|c| (tag::RAM, c)).collect());
        pool.push(tag::RAM, out(vec![committed(Component::IncRam, 10), virt(Segment::Rv1, 11)]));
        taken.push(vec![(tag::NEXT, pool.take_one(Segment::NextPc).unwrap())]);
        pool.push(tag::TREES_A, out(vec![virt(Segment::Xa, 12)]));
        taken.push(pool.take(&[Segment::Xa]));
        pool.push(tag::DL_A, out(vec![committed(Component::Rest1, 13), virt(Segment::Rv2, 14)]));
        if let Some(lane) = lane {
            pool.splice(tag::MBLOCK, lane).unwrap();
        }
        taken.push(pool.take(&[Segment::Rv1, Segment::Rv2, Segment::Wv, Segment::Mcov, Segment::MX, Segment::MP, Segment::MA]));
        taken
    }

    /// Spec test 1's unit part: the lane's pool spliced in at the join gives, entry for entry, the pool and the takes of
    /// the serial push sequence with interleaved takes of CPU segments.
    #[test]
    fn splice_equals_the_serial_pushes() {
        let mut serial = Pool::default();
        let serial_taken = stages(&mut serial, None);
        let mut lane = Pool::default();
        lane.push(tag::MBLOCK, m_block());
        let mut spliced = Pool::default();
        let spliced_taken = stages(&mut spliced, Some(lane));
        assert_eq!(spliced_taken, serial_taken);
        assert_eq!(spliced, serial);
        let producers: Vec<&str> = serial_taken.last().unwrap().iter().map(|(t, _)| *t).collect();
        assert_eq!(producers, [tag::SPARTAN, tag::SPARTAN, tag::ROUTERS, tag::MBLOCK, tag::MBLOCK, tag::MBLOCK, tag::RAM, tag::DL_A]);
        let committed: Vec<u128> = serial.committed().iter().map(|(_, c)| c.point[0].to_raw()).collect();
        assert_eq!(committed, [1, 5, 40, 43, 9, 10, 13]);
    }

    /// Trees M's input is taken once; a pool that still holds it reaches neither Mosaic nor a splice as a lane's.
    #[test]
    fn trees_m_input_is_taken_once() {
        let addr = WeightedAddrClaim {
            bits: vec![0, 1],
            rho: vec![K::from_raw(1)],
            weight: crate::subprotocols::tree::RootWeight { terms: vec![], constant: K::from_raw(3) },
            n: 2,
            value: K::from_raw(2),
        };
        let input = TreesMInput { addr, pair_addr: None };
        let mut pool = Pool::default();
        pool.push(tag::DL_B, out(vec![committed(Component::Rest0, 1)]));
        pool.set_trees_m(input.clone());
        assert_eq!(pool.clone().into_mosaic().err(), Some(Error::Reject("Trees M's input left before Mosaic")));
        assert_eq!(Pool::default().splice(tag::DL_B, pool.clone()).err(), Some(Error::Reject("a lane with a pending Trees M input")));
        assert_eq!(pool.take_trees_m(), Ok(input));
        assert!(pool.take_trees_m().is_err());
        assert!(pool.into_mosaic().is_ok());
    }

    /// A lane with an address or a slot claim, a claim of another producer, or an unknown stage is refused; a lane
    /// spliced after every entry's producer goes last.
    #[test]
    fn splice_refusals() {
        let lane_with = |f: &dyn Fn(&mut Pool)| {
            let mut lane = Pool::default();
            lane.push(tag::MBLOCK, m_block());
            f(&mut lane);
            lane
        };
        let addr = EqAddrClaim { bits: vec![0], rho: vec![K::from_raw(1)], point: vec![], value: K::from_raw(2) };
        let slot = SlotClaim { poly: SlotPoly::TrustedAdvice, point: vec![], value: K::from_raw(3) };
        let cases = [
            ("an address claim", lane_with(&|l| l.push(tag::MBLOCK, Claims { addr: vec![addr.clone()], ..Claims::default() })), tag::MBLOCK),
            ("a slot claim", lane_with(&|l| l.push(tag::MBLOCK, Claims { slots: SlotClaims { trusted: vec![slot.clone()], ..SlotClaims::default() }, ..Claims::default() })), tag::MBLOCK),
            ("another producer's claim", lane_with(&|l| l.push(tag::STORE, out(vec![virt(Segment::Wv, 50)]))), tag::MBLOCK),
            ("an unknown stage", lane_with(&|_| ()), "m lane"),
        ];
        for (what, lane, stage) in cases {
            let mut pool = Pool::default();
            assert!(pool.splice(stage, lane).is_err(), "{what} is spliced");
        }
        let mut pool = Pool::default();
        pool.push(tag::SPARTAN, out(vec![virt(Segment::Rv1, 1), committed(Component::Rest0, 2)]));
        let mut lane = Pool::default();
        lane.push(tag::MBLOCK, m_block());
        pool.splice(tag::MBLOCK, lane).unwrap();
        let mut serial = Pool::default();
        serial.push(tag::SPARTAN, out(vec![virt(Segment::Rv1, 1), committed(Component::Rest0, 2)]));
        serial.push(tag::MBLOCK, m_block());
        assert_eq!(pool, serial);
    }
}
