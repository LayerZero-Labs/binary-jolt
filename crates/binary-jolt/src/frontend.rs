//! The M-extension frontend in protocol order (README 5.9 with specs/binary-jolt/rv64m.md M11),
//! from the committed polynomial to the single PCS claim. The caller creates the transcript
//! (statement absorbed) and absorbs the PCS commitment before calling `prove`/`verify`; the PCS
//! opening runs on the same transcript afterwards against the returned claim.
//!
//! Stages: Spartan; Next/boundary; shift and load Routers; the M block (M-Spartan, the product
//! relation by fpcheck and BitZ (bitz.md M9′), DL-M1, DL-M2, M Router with coverage, Trees M) on the M
//! circuit specialized to the image's op set, or, for an image without M operations, no M block
//! (ℓ = `mtable::NO_TABLE`, mcov = 0: [`Public::m_block_skipped`]); the fresh Inc_ram point and
//! store Router; RAM
//! Twist; Trees A (merge, then product trees by ascending D); DL-A (bitwise layer on and, then the
//! broadcast layer on ramaddr); DL-B (xa, b); register Twist; Trees B; DL-C (ra1, ra2, wa,
//! mode_guard, static_cause); Shout and its product tree; Mosaic batching. Mosaic's claim
//! G~(r_G) = v_G on the n_G bit variables of G is the PCS claim (an Akita word claim of width 1,
//! README 7.3); there is no ring switch.
//!
//! Virtual claims go through one ordered pool (README 5.0): each stage takes every pool claim on
//! the blocks it owns; the Routers, coverage and the bitwise layer reject unless they get exactly
//! one claim where one is specified, and claims left in the pool after Shout are rejected.

use crate::circuit::Circuit;
use crate::columns::{ColumnMap, GLayout};
use crate::exec::TraceColumns;
use crate::bitz::ParGrind;
use crate::fpcheck::Labeled;
use crate::mosaic::{self, GClaim};
use crate::protocol::*;
use crate::rom::Rom;
use crate::router;
use crate::witness::Planes;
use crate::{mstages, next, shout, spartan, tree, twist};

/// Why the prover and verifier refuse a statement with more public memory than the EEI allows.
pub const PUBLIC_MEMORY_CAP: &str = "more than 2^13 public memory words outside the public input window";

/// Proof transcript schedule for raw RV64IMAC.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Schedule {
    #[default]
    Separate,
    /// The shared-cycle schedule (README 5.9.1): Jolt-style batched stages, for every operation set.
    SharedCycles,
}

impl Schedule {
    /// Every schedule admits every statement: the M block (and the pair table's stages) read no claim of Next or the
    /// Routers, so under [`Schedule::SharedCycles`] it runs unchanged after the shared cycle rounds, as it runs after
    /// the load Router otherwise; the store Router's outputs are used from the same point of the stage order.
    pub(crate) fn check(self, _public: &Public<'_>) -> Result<()> {
        Ok(())
    }
}

/// Public inputs of the frontend verifier.
pub struct Public<'a> {
    pub circuit: &'a Circuit,
    pub map: &'a ColumnMap,
    /// The M-extension M table circuit for this n, specialized to the image's op set
    /// (`Circuit::m_table_for(n, rom.m_ops())`), and its column map.
    pub mcircuit: &'a Circuit,
    pub mmap: &'a ColumnMap,
    pub rom: &'a Rom,
    pub n: usize,
    /// ℓ: the M table has 2^ℓ rows (a parameter, M12); `mtable::NO_TABLE` (0) iff the image has
    /// no M operation.
    pub l: usize,
    /// ℓ′: the pair table has 2^ℓ′ slots (design C, bitz.md M16), `mtable::NO_TABLE` without one; part of the
    /// parameter set (M12′, M16.1).
    pub lp: usize,
    /// BitZ's r₁ and method in the M product stage (bitz.md M9′), part of the parameter set (M12′):
    /// `bitz::Profile::SHIPPED` for the shipped profile.
    pub bitz: crate::bitz::Profile,
    pub public_output: u64,
    /// Public initial RAM words (index, value), excluding the private window.
    pub public_memory: &'a [(u64, u64)],
}

impl Public<'_> {
    /// The committed layout of G for (n, ℓ, ℓ′).
    pub fn layout(&self) -> GLayout {
        GLayout::with_pairs(self.n, self.l, self.lp)
    }

    /// Whether the M block has a pair table (design C).
    pub fn has_pairs(&self) -> bool {
        self.lp != crate::mtable::NO_TABLE
    }

    /// The table is admitted ([`Rom::admit`]: the image is in the domain of its A mode and the table
    /// is a halfword table) and the public memory has at most [`crate::exec::PUBLIC_MEMORY_WORDS`]
    /// words outside the public input window; the M circuit is the one of the image's op set (computed here from the public
    /// ROM, never from the proof), ℓ is `NO_TABLE` iff that set is empty, else `L_MIN` <= ℓ <= n − 1
    /// (R4/R7), and the BitZ profile is a specified one (r₁ in 12..=20, Round 1).
    fn check(&self) -> Result<()> {
        // The image domain of the table's A mode (rv64imac.md C1), then the admission (C8, C10), then the
        // EEI's public-memory cap.
        self.rom.admit().map_err(Error::Reject)?;
        if crate::exec::public_memory_words(self.public_memory) > crate::exec::PUBLIC_MEMORY_WORDS {
            return Err(Error::Reject(PUBLIC_MEMORY_CAP));
        }
        let ops = self.rom.m_ops();
        if self.mcircuit.m_ops != Some(ops) || self.mcircuit.z_bits != 11 {
            return Err(Error::Reject("M circuit of another op set"));
        }
        if self.mcircuit.m_table_n() != Some(self.n) {
            return Err(Error::Reject("M circuit of another n"));
        }
        let l_ok = if ops == 0 {
            self.l == crate::mtable::NO_TABLE
        } else {
            self.l >= crate::mtable::L_MIN && self.l < self.n
        };
        if !l_ok {
            return Err(Error::Reject("parameters (n, l)"));
        }
        // ℓ′ (bitz.md M16): a pair table only for an image with both MUL and MULHU, with
        // L_MIN <= ℓ′ <= n (at most one slot per cycle).
        let pairs_ok = !self.has_pairs() || {
            let both = (1u16 << crate::rom::MOp::Mul.mop_bit()) | (1u16 << crate::rom::MOp::Mulhu.mop_bit());
            ops & both == both && (crate::mtable::L_MIN..=self.n).contains(&self.lp)
        };
        if !pairs_ok {
            return Err(Error::Reject("parameters (n, l, l')"));
        }
        self.bitz.check()
    }

    /// Whether the image has no M operation, so the M block is not run.
    pub fn m_block_skipped(&self) -> bool {
        self.l == crate::mtable::NO_TABLE
    }
}

/// The witness parts the stages before Mosaic read.
#[derive(Clone, Copy)]
pub struct StageWitness<'a> {
    pub planes: &'a Planes,
    /// The trace values the planes do not hold.
    pub trace: &'a TraceColumns,
    /// The M-table planes (z_M) and τ(j) of every M row.
    pub mplanes: &'a Planes,
    pub tau: &'a [u32],
    /// The pair table (design C), if the parameters have one.
    pub pair: Option<PairWitness<'a>>,
    pub private: &'a [u64; 16],
}

/// The pair table's witness (bitz.md M16): τ′ of every slot and its planes (P.T).
#[derive(Clone, Copy)]
pub struct PairWitness<'a> {
    pub tau: &'a [u32],
    pub planes: &'a Planes,
}

/// Prover witness.
pub struct Witness<'a> {
    pub stages: StageWitness<'a>,
    /// Packed committed polynomial P (README 4.3), as committed.
    pub words: &'a [u128],
}

fn take(claims: &[Claim], seg: Segment) -> Vec<Claim> {
    claims.iter().filter(|c| c.poly == Poly::Virtual(seg)).cloned().collect()
}

fn one_claim(claims: &[Claim], seg: Segment) -> Result<Claim> {
    let v = take(claims, seg);
    if v.len() != 1 {
        return Err(Error::Reject("expected exactly one claim"));
    }
    Ok(v.into_iter().next().unwrap())
}

/// Grinding of DL-M2's coefficient β (README 5.9.1, fiat-shamir.md "Shared-cycle schedule"): nothing is absorbed
/// between DL-M1's last κ (κ_3, 2 bits), DL-M2's γ, β and RAM Twist's γ, so β heads the squeeze run {β, γ} of loss 2
/// (1 bit) and κ_3's run {κ_3, DL-M2's γ} keeps the separate schedule's loss 4.
const G_M2_BETA: u32 = 1;

/// Grinding of Trees A's RAM root coefficient (README 5.9.1): the lockstep's first γ follows it with no absorption
/// between, so it heads the squeeze run {root γ, step-0 γ} of loss 2 (1 bit).
const G_RAM_ROOT: u32 = 1;

/// Group product-tree claims by D = 2^ceil(log2 d), ascending.
/// README 5.9.1: RAM Twist's read-checking sumcheck (n + L rounds) with DL-M2 (ℓ rounds) as a zero-extended member,
/// padded by its first n + L − ℓ variables. DL-M2's γ draw, then the member's coefficient β, then RAM Twist's own γ
/// and rounds (the address rounds at degree 3); DL-M2's source values right after RAM Twist's terminal values, before
/// Val evaluation; DL-M2's κ draws after Val evaluation.
#[allow(clippy::too_many_arguments)]
fn ram_with_dl_m2_prove<P: ParGrind + Labeled>(
    tr: &mut P,
    c: &Circuit,
    mc: &Circuit,
    mmap: &ColumnMap,
    wit: &StageWitness,
    public_memory: &[(u64, u64)],
    inputs: &[Claim],
    m2: &[Claim],
) -> Result<(twist::ram::RamOut, crate::dl::StageOut)> {
    let bits = twist::ram::ramaddr_bits(c).ok_or(Error::Witness("RAM Twist address columns"))?;
    let total = inputs[0].point.len() - 6 + bits.len();
    let run = crate::dl::broadcast_prefix(tr, mc, mmap, wit.mplanes, &DL_M2, m2, true, 0)?;
    if run.vars() > total {
        return Err(Error::Witness("DL-M2 has more variables than RAM Twist's read checking"));
    }
    let offset = total - run.vars();
    tr.grind(G_M2_BETA);
    let beta = tr.challenges(1)[0];
    let (read, rr) = std::thread::scope(|scope| -> Result<_> {
        let (pipe, worker) = router::joint::spawn(scope, |w| crate::dl::broadcast_cycles(w, &run));
        let weights = [one(), beta];
        let peers = vec![router::joint::Peer { pipe, offset, claim: run.claim(), scale: one() }];
        let mut batch = router::joint::JointRounds::new(&mut *tr, &weights, peers, 3, total, grind_bits(3));
        let read = twist::ram::prove_read(&mut batch, bits, wit.trace, public_memory, wit.private, inputs);
        let rr = router::joint::join(worker);
        Ok((read?, rr?))
    })?;
    if rr[..] != read.point()[offset..] {
        return Err(Error::Witness("DL-M2 worker used other challenges"));
    }
    let vals = run.values(&rr);
    tr.send(&vals);
    let ram = twist::ram::prove_val(tr, wit.trace, read);
    let out = run.finish(tr, &rr, &vals);
    Ok((ram, out))
}

/// The verifier of [`ram_with_dl_m2_prove`]: one final identity for both members, DL-M2's term scaled by its
/// zero-extension factor.
fn ram_with_dl_m2_verify<V: VerifierTr + Labeled>(
    tr: &mut V,
    c: &Circuit,
    mc: &Circuit,
    mmap: &ColumnMap,
    public_memory: &[(u64, u64)],
    inputs: &[Claim],
    m2: &[Claim],
) -> Result<(twist::ram::RamOut, crate::dl::StageOut)> {
    let bits = twist::ram::ramaddr_bits(c).ok_or(Error::Reject("RAM Twist address columns"))?;
    let t_len = inputs.first().map_or(0, |c| c.point.len()).checked_sub(6).ok_or(Error::Reject("RAM Twist input claim shape"))?;
    let total = t_len + bits.len();
    let chk = crate::dl::verify_broadcast_prefix(tr, mc, mmap, &DL_M2, m2, true, 0)?;
    if chk.vars() > total {
        return Err(Error::Reject("DL-M2 has more variables than RAM Twist's read checking"));
    }
    let offset = total - chk.vars();
    tr.check_grind(G_M2_BETA)?;
    let beta = tr.challenges(1)[0];
    let mut vals = None;
    let read = twist::ram::verify_read(tr, bits, public_memory, inputs, 3, beta * chk.claim(), |tr, point| {
        let v = tr.recv(chk.values_len())?;
        let t = beta * router::joint::pad_factor(point, offset) * chk.terminal(&point[offset..], &v);
        vals = Some(v);
        Ok(t)
    })?;
    let point = read.point();
    let ram = twist::ram::verify_val(tr, public_memory, read)?;
    let out = chk.finish(tr, &point[offset..], vals.as_ref().expect("DL-M2 values"))?;
    Ok((ram, out))
}

/// RAM Twist's two RA claims (at r_t and r', same bits and ρ) as one weighted address claim (README 5.9.1):
/// Σ_u (eq(r_t, u) + γ eq(r', u)) RA_ρ(u) = v_t + γ v'. As the merge sumcheck's combination (γ_0 = 1): if only the
/// first claim is false the combination is false for every γ, else it is a nonzero affine function of γ (loss 1).
fn ram_root(addr: &[EqAddrClaim], gamma: K) -> Result<tree::WeightedAddrClaim> {
    let [a, b] = addr else { return Err(Error::Witness("RAM Twist gives two address claims")) };
    if a.bits != b.bits || a.rho != b.rho || a.point.len() != b.point.len() {
        return Err(Error::Witness("RAM address claims on one function"));
    }
    Ok(tree::WeightedAddrClaim {
        bits: a.bits.clone(),
        rho: a.rho.clone(),
        weight: tree::RootWeight { terms: vec![(a.point.clone(), one()), (b.point.clone(), gamma)], constant: zero() },
        n: a.point.len(),
        value: a.value + gamma * b.value,
    })
}

/// Trees A's lockstep list (README 5.9.1): the RAM tree and the Routers' address claims, deepest first (stable, so
/// equal depths keep list order); returns the list and the RAM tree's index.
fn trees_a_lockstep(ram: EqAddrClaim, routers: [EqAddrClaim; 3]) -> (Vec<EqAddrClaim>, usize) {
    let mut all: Vec<(bool, EqAddrClaim)> = std::iter::once((true, ram)).chain(routers.into_iter().map(|c| (false, c))).collect();
    all.sort_by_key(|(_, c)| std::cmp::Reverse(c.bits.len().next_power_of_two()));
    let at = all.iter().position(|(r, _)| *r).expect("the RAM tree");
    (all.into_iter().map(|(_, c)| c).collect(), at)
}

fn tree_groups(all: Vec<EqAddrClaim>) -> Vec<Vec<EqAddrClaim>> {
    let mut groups: Vec<(usize, Vec<EqAddrClaim>)> = Vec::new();
    for c in all {
        let d = c.bits.len().next_power_of_two();
        match groups.iter_mut().find(|(k, _)| *k == d) {
            Some((_, g)) => g.push(c),
            None => groups.push((d, vec![c])),
        }
    }
    groups.sort_by_key(|(d, _)| *d);
    groups.into_iter().map(|(_, g)| g).collect()
}

/// A lockstep list deepest first (README 5.9.1 paragraphs 3 and 7): stable, so equal depths keep list order.
fn deepest_first<T>(mut items: Vec<T>, bits: impl Fn(&T) -> usize) -> Vec<T> {
    items.sort_by_key(|it| std::cmp::Reverse(bits(it).next_power_of_two()));
    items
}

/// A weighted address claim as a tree claim (placeholder cycle point of its n variables; the root layer uses its weight).
fn tree_claim(w: &tree::WeightedAddrClaim) -> EqAddrClaim {
    EqAddrClaim { bits: w.bits.clone(), rho: w.rho.clone(), point: vec![zero(); w.n], value: w.value }
}

/// Route a list of claims: committed claims to `committed`, virtual ones by segment.
fn split(claims: Vec<Claim>, committed: &mut Vec<Claim>, virt: &mut Vec<Claim>) {
    for c in claims {
        match c.poly {
            Poly::Committed(_) => committed.push(c),
            Poly::Virtual(_) => virt.push(c),
        }
    }
}

/// Remove and return every pool claim on one of `segs`, in pool order.
fn pick(pool: &mut Vec<Claim>, segs: &[Segment]) -> Vec<Claim> {
    let (yes, no): (Vec<Claim>, Vec<Claim>) = std::mem::take(pool).into_iter().partition(|c| matches!(c.poly, Poly::Virtual(s) if segs.contains(&s)));
    *pool = no;
    yes
}

/// Remove every pool claim on `seg`; exactly one must exist.
fn pick_one(pool: &mut Vec<Claim>, seg: Segment) -> Result<Claim> {
    one_claim(&pick(pool, &[seg]), seg)
}

const DL_A: [Segment; 1] = [Segment::RamAddr];
const DL_B: [Segment; 2] = [Segment::Xa, Segment::B];
const DL_C: [Segment; 5] = [Segment::Ra1, Segment::Ra2, Segment::Wa, Segment::ModeGuard, Segment::StaticCause];
const ROM_SEGS: [Segment; 7] = [Segment::Rom0, Segment::Rom1, Segment::Rom2, Segment::Rom3, Segment::QKind, Segment::QLd, Segment::QSt];
/// rv64m.md M10: DL-M1 owns p, pp, hi, yn; DL-M2 owns a, b, lo, E, sg.
const DL_M1: [Segment; 4] = [Segment::MP, Segment::MPp, Segment::MHi, Segment::MYn];
const DL_M2: [Segment; 5] = [Segment::MA, Segment::MB, Segment::MLo, Segment::ME, Segment::MSg];

/// A tree's rejection names its tree: every product tree shares `tree`'s messages, and the adversarial tests pin
/// the stage that rejects a forgery.
fn named_tree<T>(r: Result<T>, name: &'static str) -> Result<T> {
    r.map_err(|e| match e {
        Error::Reject("product tree layer") => Error::Reject(name),
        e => e,
    })
}

/// Proves every stage in the order of the module documentation.
pub fn prove<P: ParGrind + Labeled>(tr: &mut P, pub_: &Public, wit: &Witness) -> Result<GClaim> {
    prove_with_schedule(tr, pub_, wit, Schedule::Separate)
}

/// Prove on a transcript whose statement binds `schedule`, then return the claim for the PCS.
pub fn prove_with_schedule<P: ParGrind + Labeled>(tr: &mut P, pub_: &Public, wit: &Witness, schedule: Schedule) -> Result<GClaim> {
    let committed = prove_stages_with_schedule(tr, pub_, &wit.stages, schedule)?;
    prove_mosaic(tr, pub_, wit.words, &committed)
}

/// Every stage before Mosaic (Spartan .. Shout); returns the committed claims Mosaic batches.
/// The stages read the planes, the trace columns and the M table only, not P.
pub fn prove_stages<P: ParGrind + Labeled>(tr: &mut P, pub_: &Public, wit: &StageWitness) -> Result<Vec<Claim>> {
    prove_stages_with_schedule(tr, pub_, wit, Schedule::Separate)
}

pub(crate) fn prove_stages_with_schedule<P: ParGrind + Labeled>(tr: &mut P, pub_: &Public, wit: &StageWitness, schedule: Schedule) -> Result<Vec<Claim>> {
    prove_stages_inner(tr, pub_, wit, schedule, &mut |_, _| {})
}

/// [`prove_stages`] calling `mark(stage, tr)` at the start of the M block ("m.begin"), after
/// DL-M2 ("m.end"), before DL-B with the M Router ("m.router") and after Trees M ("m.router.end")
/// (tests locate the M stages' proof bytes with them; R3 moved the Router and Trees M into DL-B).
pub fn prove_stages_marked<P: ParGrind + Labeled>(tr: &mut P, pub_: &Public, wit: &StageWitness, mark: &mut dyn FnMut(&'static str, &P)) -> Result<Vec<Claim>> {
    prove_stages_inner(tr, pub_, wit, Schedule::Separate, mark)
}

fn prove_stages_inner<P: ParGrind + Labeled>(
    tr: &mut P, pub_: &Public, wit: &StageWitness, schedule: Schedule, mark: &mut dyn FnMut(&'static str, &P),
) -> Result<Vec<Claim>> {
    schedule.check(pub_)?;
    // Empties the table pool if a stage fails; on success the pool is kept for Mosaic. Pooled
    // tables fill only headroom that the stages' own tables open.
    let pool_guard = crate::pool::Session;
    crate::pool::reset_mark();
    // Padding-aware passes: each planes' constant tail, found here (on the calling thread) and kept
    // by the planes for the stages (`Planes::tail_chunks`); printed with the timing, so that a run
    // that loses its tail shows it.
    for (name, planes) in [("cpu", Some(wit.planes)), ("m", Some(wit.mplanes)), ("pair", wit.pair.map(|p| p.planes))] {
        if let Some(planes) = planes {
            let tail = planes.tail_chunks();
            crate::timing::note(|| format!("tail planes={name} chunks={}..{} words={}", tail.start, tail.end, planes.words));
        }
    }
    // The prover's own inputs are wrong: report which check failed (parameters (n, l), op set, BitZ profile).
    pub_.check().map_err(|e| match e {
        Error::Reject(what) => Error::Witness(what),
        e => e,
    })?;
    let (c, n, l, map) = (pub_.circuit, pub_.n, pub_.l, pub_.map);
    let (mc, mmap) = (pub_.mcircuit, pub_.mmap);
    let rows = if pub_.m_block_skipped() { 0 } else { 1usize << l };
    if wit.mplanes.words * 64 != rows || wit.tau.len() != rows {
        return Err(Error::Witness("M table size differs from 2^l"));
    }
    let pair_ok = match wit.pair {
        None => !pub_.has_pairs(),
        Some(pw) => pub_.has_pairs() && pw.tau.len() == 1 << pub_.lp && pw.planes.words * 64 == 1 << pub_.lp,
    };
    if !pair_ok {
        return Err(Error::Witness("pair table size differs from 2^l'"));
    }
    let mut committed: Vec<Claim> = Vec::new();
    let mut pool: Vec<Claim> = Vec::new();
    // Under the shared schedule, Trees M's claims wait for Trees B (README 5.9.1 paragraph 7).
    let mut trees_m: Option<(tree::WeightedAddrClaim, Option<tree::WeightedAddrClaim>)> = None;
    let pmap = ColumnMap::new(&Circuit::pair_table());
    let mut _stage = crate::timing::span("stage.spartan");
    let shared_m = schedule == Schedule::SharedCycles && !pub_.m_block_skipped();
    // README 5.9.1 paragraph 6: under the shared schedule CPU Spartan and M-Spartan are one batched Spartan; the M
    // table's claims follow the CPU's in the pool and the Mosaic list, as when M-Spartan ran after CPU Spartan.
    let (sp, msp) = if shared_m {
        let [sp, msp] = crate::spartan_batch::prove(tr, (c, wit.planes, n), (mc, wit.mplanes, l))?;
        (sp, Some(msp))
    } else {
        (spartan::prove(tr, c, wit.planes, n)?, None)
    };
    split(sp.claims.clone(), &mut committed, &mut pool);
    let nexts = pick(&mut pool, &[Segment::NextPc, Segment::NextCause, Segment::NextHalt]);
    let rx = pick_one(&mut pool, Segment::Rx)?;
    let ly = pick_one(&mut pool, Segment::Ly)?;
    let cols = router::Columns::new(c);
    // README 5.9.1: under the shared schedule the input-free M stages (M-Spartan, the product relation, the pair table's
    // stage) run right after CPU Spartan, so that DL-M1 joins the shared cycle rounds.
    let mut m1_claims = None;
    let mut m2_claims: Option<Vec<Claim>> = None;
    if let Some(msp) = msp {
        mark("m.begin", tr);
        split(msp.claims, &mut committed, &mut pool);
        _stage = crate::timing::span("stage.mul");
        let shape = mstages::table_bitz_params(&pub_.bitz, l, pub_.has_pairs()).map_err(|_| Error::Witness("BitZ profile"))?;
        pool.extend(mstages::mul_prove_with(tr, mc, wit.mplanes, &shape)?);
        if let Some(pw) = wit.pair {
            _stage = crate::timing::span("stage.pair");
            pool.extend(mstages::pair_prove(tr, c, wit.planes, pw.tau, pub_.lp, &pub_.bitz)?);
        }
        m1_claims = Some(pick(&mut pool, &DL_M1));
    }
    let (sh, ld, shared_store, shared_bitwise, shared_m1) = if schedule == Schedule::SharedCycles {
        _stage = crate::timing::span("stage.shared_cycles");
        let and_claim = pick_one(&mut pool, Segment::And)?;
        let (sr, lr) = router::shift_load_rows(&cols, pub_.rom, wit.trace, wit.planes);
        let st = router::store_rows_pooled(&cols, pub_.rom, wit.trace, wit.planes);
        let m1 = m1_claims.map(|claims| router::joint::MLayer { circuit: mc, map: mmap, planes: wit.mplanes, segs: &DL_M1, claims });
        let out = router::joint::prove(tr, c, wit.planes, &cols, (sr, lr, st), &nexts, &rx, &ly, &and_claim, m1)?;
        committed.extend(out.next.claims);
        (out.shift, out.load, Some(out.store), Some(out.bitwise), out.dl_m1)
    } else {
        _stage = crate::timing::span("stage.next");
        committed.extend(next::prove(tr, c, wit.planes, n, &nexts)?.claims);
        _stage = crate::timing::span("stage.routers");
        // x86-64 (memory bandwidth bound): shift and load rows share one pass over the trace.
        #[cfg(target_arch = "x86_64")]
        let (sh, ld) = {
            let (sr, lr) = router::shift_load_rows(&cols, pub_.rom, wit.trace, wit.planes);
            (router::shift::prove(tr, &cols, sr, &rx)?, router::load::prove(tr, &cols, lr, &ly)?)
        };
        #[cfg(not(target_arch = "x86_64"))]
        let (sh, ld) = (
            router::shift::prove(tr, &cols, router::shift_rows(&cols, pub_.rom, wit.trace, wit.planes), &rx)?,
            router::load::prove(tr, &cols, router::load_rows(&cols, pub_.rom, wit.trace, wit.planes), &ly)?,
        );
        (sh, ld, None, None, None)
    };
    pool.extend([sh.q_kind.clone(), sh.xa.clone(), ld.q_ld.clone()]);
    // Shared schedule: the bitwise layer's claims on xa and b follow the Routers', then DL-M1's (README 5.9.1).
    let shared_bitwise = shared_bitwise.is_some_and(|bw| {
        split(bw.claims, &mut committed, &mut pool);
        true
    });
    if let Some(m1) = shared_m1 {
        split(m1.claims, &mut committed, &mut pool);
    }
    // 5a-5g: the M block (M11), unless the image has no M operation.
    if !shared_m {
        mark("m.begin", tr);
    }
    if pub_.m_block_skipped() {
        // Spartan's mcov claim (honestly 0) is checked by the verifier only.
        pick_one(&mut pool, Segment::Mcov)?;
    } else if shared_m {
        // README 5.9.1: DL-M2 joins RAM Twist's read-checking sumcheck; the row merge follows RAM Twist.
        m2_claims = Some(pick(&mut pool, &DL_M2));
    } else {
        _stage = crate::timing::span("stage.m_spartan");
        let msp = spartan::prove(tr, mc, wit.mplanes, l)?;
        split(msp.claims, &mut committed, &mut pool);
        _stage = crate::timing::span("stage.mul");
        let shape = mstages::table_bitz_params(&pub_.bitz, l, pub_.has_pairs()).map_err(|_| Error::Witness("BitZ profile"))?;
        pool.extend(mstages::mul_prove_with(tr, mc, wit.mplanes, &shape)?);
        if let Some(pw) = wit.pair {
            // Design C (bitz.md M16): the pair table's product, operand and kind claims.
            _stage = crate::timing::span("stage.pair");
            pool.extend(mstages::pair_prove(tr, c, wit.planes, pw.tau, pub_.lp, &pub_.bitz)?);
        }
        _stage = crate::timing::span("stage.dl_m");
        let m1 = pick(&mut pool, &DL_M1);
        split(crate::dl::prove_broadcast_with(tr, mc, mmap, wit.mplanes, &DL_M1, &m1, true)?.claims, &mut committed, &mut pool);
        let m2 = pick(&mut pool, &DL_M2);
        split(crate::dl::prove_broadcast_with(tr, mc, mmap, wit.mplanes, &DL_M2, &m2, true)?.claims, &mut committed, &mut pool);
        if mstages::row_merge(n, l, pub_.lp) {
            // Design C (bitz.md M16.3): the single table's Router claims at one row point.
            _stage = crate::timing::span("stage.m_merge");
            let single = pick(&mut pool, &mstages::ROUTED_SINGLE);
            pool.extend(mstages::merge_rows_prove(tr, c, wit.planes, wit.tau, l, &single)?);
        }
        // The Router's claims stay in the pool until DL-B (R3).
    }
    mark("m.end", tr);
    let st = if let Some(st) = shared_store {
        st
    } else {
        _stage = crate::timing::span("stage.store");
        #[cfg(target_arch = "x86_64")]
        let rows = router::store_rows_pooled(&cols, pub_.rom, wit.trace, wit.planes);
        #[cfg(not(target_arch = "x86_64"))]
        let rows = router::store_rows(&cols, pub_.rom, wit.trace, wit.planes);
        router::store::prove(tr, &cols, rows)?
    };
    pool.push(st.q_st.clone());
    committed.extend([st.inc_ram.clone(), st.memory_access.clone()]);
    _stage = crate::timing::span("stage.ram_twist");
    let ram = match m2_claims.take() {
        None => twist::ram::prove(tr, c, wit.trace, pub_.public_memory, wit.private, &[ld.ramrv.clone(), st.ramrv.clone()])?,
        Some(m2) => {
            let (ram, m2_out) = ram_with_dl_m2_prove(tr, c, mc, mmap, wit, pub_.public_memory, &[ld.ramrv.clone(), st.ramrv.clone()], &m2)?;
            split(m2_out.claims, &mut committed, &mut pool);
            if mstages::row_merge(n, l, pub_.lp) {
                _stage = crate::timing::span("stage.m_merge");
                let single = pick(&mut pool, &mstages::ROUTED_SINGLE);
                pool.extend(mstages::merge_rows_prove(tr, c, wit.planes, wit.tau, l, &single)?);
                _stage = crate::timing::span("stage.ram_twist");
            }
            ram
        }
    };
    committed.extend(ram.mosaic.clone());
    // fetch, ramrv and ramaddr have no reader after RAM Twist (when the proof owns the columns).
    wit.trace.release_ram();
    _stage = crate::timing::span("stage.trees_a");
    if schedule == Schedule::SharedCycles {
        // README 5.9.1: no merge sumcheck (RAM's two RA claims are one tree whose root weight is their combination),
        // and every tree of Trees A in one lockstep batch, deepest first.
        tr.grind(G_RAM_ROOT);
        let gamma = tr.challenges(1)[0];
        let w = ram_root(&ram.addr, gamma)?;
        let base = EqAddrClaim { bits: w.bits.clone(), rho: w.rho.clone(), point: ram.addr[0].point.clone(), value: ram.addr[0].value };
        let (claims, ram_at) = trees_a_lockstep(base, [sh.amount.clone(), ld.offset.clone(), st.offset.clone()]);
        let extra = [tree::ExtraRoot { tree: ram_at, point: ram.addr[1].point.clone(), scale: gamma, value: ram.addr[1].value }];
        split(tree::prove_lockstep(tr, wit.planes, map, &claims, &extra)?, &mut committed, &mut pool);
    } else {
        let mut ra_a = vec![sh.amount.clone(), ld.offset.clone(), st.offset.clone()];
        ra_a.extend(ram.addr.clone());
        let ra_a = tree::merge_prove(tr, wit.planes, &ra_a)?;
        for g in tree_groups(ra_a) {
            split(tree::prove(tr, wit.planes, map, &g)?, &mut committed, &mut pool);
        }
    }
    _stage = crate::timing::span("stage.dl_a");
    if !shared_bitwise {
        let and_claim = pick_one(&mut pool, Segment::And)?;
        split(crate::dl::prove_bitwise(tr, c, wit.planes, Segment::And, &and_claim)?.claims, &mut committed, &mut pool);
    }
    let a_claims = pick(&mut pool, &DL_A);
    split(crate::dl::prove_broadcast(tr, c, map, wit.planes, &DL_A, &a_claims)?.claims, &mut committed, &mut pool);
    _stage = crate::timing::span("stage.dl_b");
    let b_claims = pick(&mut pool, &DL_B);
    if pub_.m_block_skipped() {
        split(crate::dl::prove_broadcast(tr, c, map, wit.planes, &DL_B, &b_claims)?.claims, &mut committed, &mut pool);
    } else {
        // R3: the M Router's t phase runs inside DL-B's sumcheck; it also takes Spartan's mcov claim
        // (coverage, M8). Then Trees M on its weighted address claim (R6).
        mark("m.router", tr);
        let mr_in = pick(&mut pool, &mstages::ROUTED);
        let mcov = pick_one(&mut pool, Segment::Mcov)?;
        let tabs = mstages::MTabs { tau: wit.tau, ptau: wit.pair.map_or(&[][..], |p| p.tau), ls: [l, pub_.lp] };
        let (bc, mr) = mstages::router_with_dlb_prove(tr, c, mc, map, wit.planes, tabs, n, (&DL_B, &b_claims), &mr_in, &mcov)?;
        split(bc, &mut committed, &mut pool);
        committed.push(mr.rest0.clone());
        pool.extend(mr.pool.clone());
        if schedule == Schedule::SharedCycles {
            // README 5.9.1 paragraph 7: Trees M (and the pair table's tree) run in lockstep with Trees B.
            trees_m = Some((mr.addr.clone(), mr.pair_addr.clone()));
        } else {
            _stage = crate::timing::span("stage.trees_m");
            split(tree::prove_weighted(tr, wit.mplanes, mmap, &mr.addr)?, &mut committed, &mut pool);
            if let (Some(pa), Some(pw)) = (&mr.pair_addr, wit.pair) {
                // The pair table's tree, on the bits of P.T (bitz.md M16).
                split(tree::prove_weighted(tr, pw.planes, &pmap, pa)?, &mut committed, &mut pool);
            }
        }
        mark("m.router.end", tr);
    }
    _stage = crate::timing::span("stage.reg_twist");
    let reg_inputs = register_inputs(&mut pool, &st)?;
    let reg = twist::register::prove(tr, c, wit.trace, &reg_inputs)?;
    committed.extend(reg.mosaic.clone());
    _stage = crate::timing::span("stage.trees_b");
    // README 5.9.1: no merge sumcheck; the two WA claims are two trees of the D = 8 group.
    let ra_b = if schedule == Schedule::SharedCycles { reg.addr.clone() } else { tree::merge_prove(tr, wit.planes, &reg.addr)? };
    if let Some((m_addr, pair_addr)) = trees_m.take() {
        // README 5.9.1 paragraph 7: Trees M, the pair table's tree and Trees B's groups in one lockstep batch over their
        // own planes and cycle variables, deepest first.
        let mut members = vec![tree::LockMember::weighted(wit.mplanes, mmap, &m_addr)];
        if let (Some(pa), Some(pw)) = (&pair_addr, wit.pair) {
            members.push(tree::LockMember::weighted(pw.planes, &pmap, pa));
        }
        members.extend(tree_groups(ra_b).into_iter().map(|g| tree::LockMember { planes: wit.planes, map, claims: g, root: None }));
        let members = deepest_first(members, |m| m.claims[0].bits.len());
        split(tree::prove_lockstep_multi(tr, &members)?, &mut committed, &mut pool);
    } else {
        for g in tree_groups(ra_b) {
            split(tree::prove(tr, wit.planes, map, &g)?, &mut committed, &mut pool);
        }
    }
    _stage = crate::timing::span("stage.dl_c");
    let c_claims = pick(&mut pool, &DL_C);
    split(crate::dl::prove_broadcast(tr, c, map, wit.planes, &DL_C, &c_claims)?.claims, &mut committed, &mut pool);
    _stage = crate::timing::span("stage.shout");
    let shout_inputs = pick(&mut pool, &ROM_SEGS);
    // Shout's tree reuses the program counters Shout's fetch pass gathered.
    let (so, pcs) = shout::prove_keeping_addresses(tr, c, pub_.rom, wit.planes, n, &shout_inputs)?;
    committed.extend(tree::prove_at(tr, wit.planes, map, std::slice::from_ref(&so.ra), vec![pcs])?);
    if !pool.is_empty() {
        return Err(Error::Witness("unrouted virtual claims"));
    }
    drop(_stage);
    pool_guard.keep();
    Ok(committed)
}

/// Mosaic batching of the stages' committed claims on P (`words`, as committed): the last
/// frontend stage.
pub fn prove_mosaic<P: ProverTr>(tr: &mut P, pub_: &Public, words: &[u128], committed: &[Claim]) -> Result<GClaim> {
    let _stage = crate::timing::span("stage.mosaic");
    // The last frontend stage: release the tables the stages pooled, on success or error.
    let _pool = crate::pool::Session;
    // Mosaic reuses none of the stages' pooled tables: release them before it maps its own.
    crate::pool::clear();
    let g = mosaic::batch_prove(tr, words, committed, &pub_.layout())?;
    Ok(g)
}

/// Register Twist inputs: Spartan's rv1, rv2 and wv (the first pool claim of each), the store
/// Router's rv2, then every other pending rv1/rv2/wv claim in pool order (the M Router's rv1, rv2,
/// wv, then DL-B's rv1/rv2). The generalized register Twist verifies the whole list.
fn register_inputs(pool: &mut Vec<Claim>, st: &router::StoreOut) -> Result<Vec<Claim>> {
    let all = pick(pool, &[Segment::Rv1, Segment::Rv2, Segment::Wv]);
    let mut out = Vec::new();
    for seg in [Segment::Rv1, Segment::Rv2, Segment::Wv] {
        out.push(all.iter().find(|c| c.poly == Poly::Virtual(seg)).cloned().ok_or(Error::Reject("spartan register claim"))?);
    }
    out.push(st.rv2.clone());
    let extra: Vec<Claim> = all.into_iter().filter(|c| !out.contains(c)).collect();
    out.extend(extra);
    Ok(out)
}

pub fn verify<V: VerifierTr + Labeled>(tr: &mut V, pub_: &Public) -> Result<GClaim> {
    verify_with_schedule(tr, pub_, Schedule::Separate)
}

/// Replay the frontend on a transcript whose statement binds `schedule`. The caller opens the returned PCS claim.
pub fn verify_with_schedule<V: VerifierTr + Labeled>(tr: &mut V, pub_: &Public, schedule: Schedule) -> Result<GClaim> {
    schedule.check(pub_)?;
    pub_.check()?;
    let (c, n, l, map) = (pub_.circuit, pub_.n, pub_.l, pub_.map);
    let (mc, mmap) = (pub_.mcircuit, pub_.mmap);
    let mut committed: Vec<Claim> = Vec::new();
    let mut pool: Vec<Claim> = Vec::new();
    let mut trees_m: Option<(tree::WeightedAddrClaim, Option<tree::WeightedAddrClaim>)> = None;
    let pmap = ColumnMap::new(&Circuit::pair_table());
    let shared_m = schedule == Schedule::SharedCycles && !pub_.m_block_skipped();
    let (sp, msp) = if shared_m {
        let [sp, msp] = crate::spartan_batch::verify(tr, (c, n, pub_.public_output), (mc, l, 0))?;
        (sp, Some(msp))
    } else {
        (spartan::verify(tr, c, n, pub_.public_output)?, None)
    };
    split(sp.claims.clone(), &mut committed, &mut pool);
    let nexts = pick(&mut pool, &[Segment::NextPc, Segment::NextCause, Segment::NextHalt]);
    let cols = router::Columns::new(c);
    let rx = pick_one(&mut pool, Segment::Rx)?;
    let ly = pick_one(&mut pool, Segment::Ly)?;
    let mut m1_claims = None;
    let mut m2_claims: Option<Vec<Claim>> = None;
    if let Some(msp) = msp {
        split(msp.claims, &mut committed, &mut pool);
        pool.extend(mstages::mul_verify_with(tr, l, &mstages::table_bitz_params(&pub_.bitz, l, pub_.has_pairs())?)?);
        if pub_.has_pairs() {
            pool.extend(mstages::pair_verify(tr, pub_.lp, &pub_.bitz)?);
        }
        m1_claims = Some(pick(&mut pool, &DL_M1));
    }
    let (sh, ld, shared_store, shared_bitwise, shared_m1) = if schedule == Schedule::SharedCycles {
        let and_claim = pick_one(&mut pool, Segment::And)?;
        let m1 = m1_claims.as_ref().map(|claims| (mc, mmap, &DL_M1[..], &claims[..]));
        let out = router::joint::verify(tr, c, &cols, n, &nexts, &rx, &ly, &and_claim, m1)?;
        committed.extend(out.next.claims);
        (out.shift, out.load, Some(out.store), Some(out.bitwise), out.dl_m1)
    } else {
        committed.extend(next::verify(tr, n, &nexts)?.claims);
        (router::shift::verify(tr, &cols, n, &rx)?, router::load::verify(tr, &cols, n, &ly)?, None, None, None)
    };
    pool.extend([sh.q_kind.clone(), sh.xa.clone(), ld.q_ld.clone()]);
    let shared_bitwise = shared_bitwise.is_some_and(|bw| {
        split(bw.claims, &mut committed, &mut pool);
        true
    });
    if let Some(m1) = shared_m1 {
        split(m1.claims, &mut committed, &mut pool);
    }
    // The M block. Without M operations there is none: g_m = 0 on every cycle (the ROM has no
    // mop bit), so mcov is the public zero column and Spartan's claim on it must be 0.
    if pub_.m_block_skipped() {
        if pick_one(&mut pool, Segment::Mcov)?.value != zero() {
            return Err(Error::Reject("mcov claim without M operations"));
        }
    } else if shared_m {
        m2_claims = Some(pick(&mut pool, &DL_M2));
    } else {
        let msp = spartan::verify(tr, mc, l, 0)?;
        split(msp.claims, &mut committed, &mut pool);
        pool.extend(mstages::mul_verify_with(tr, l, &mstages::table_bitz_params(&pub_.bitz, l, pub_.has_pairs())?)?);
        if pub_.has_pairs() {
            pool.extend(mstages::pair_verify(tr, pub_.lp, &pub_.bitz)?);
        }
        let m1 = pick(&mut pool, &DL_M1);
        split(crate::dl::verify_broadcast_with(tr, mc, mmap, &DL_M1, &m1, true)?.claims, &mut committed, &mut pool);
        let m2 = pick(&mut pool, &DL_M2);
        split(crate::dl::verify_broadcast_with(tr, mc, mmap, &DL_M2, &m2, true)?.claims, &mut committed, &mut pool);
        if mstages::row_merge(n, l, pub_.lp) {
            let single = pick(&mut pool, &mstages::ROUTED_SINGLE);
            pool.extend(mstages::merge_rows_verify(tr, c, l, &single)?);
        }
    }
    let st = match shared_store {
        Some(st) => st,
        None => router::store::verify(tr, &cols, n)?,
    };
    pool.push(st.q_st.clone());
    committed.extend([st.inc_ram.clone(), st.memory_access.clone()]);
    let ram = match m2_claims.take() {
        None => twist::ram::verify(tr, c, pub_.public_memory, &[ld.ramrv.clone(), st.ramrv.clone()])?,
        Some(m2) => {
            let (ram, m2_out) = ram_with_dl_m2_verify(tr, c, mc, mmap, pub_.public_memory, &[ld.ramrv.clone(), st.ramrv.clone()], &m2)?;
            split(m2_out.claims, &mut committed, &mut pool);
            if mstages::row_merge(n, l, pub_.lp) {
                let single = pick(&mut pool, &mstages::ROUTED_SINGLE);
                pool.extend(mstages::merge_rows_verify(tr, c, l, &single)?);
            }
            ram
        }
    };
    committed.extend(ram.mosaic.clone());
    if schedule == Schedule::SharedCycles {
        tr.check_grind(G_RAM_ROOT)?;
        let w = ram_root(&ram.addr, tr.challenges(1)[0]).map_err(|_| Error::Reject("Trees A: RAM address claims"))?;
        let base = EqAddrClaim { bits: w.bits.clone(), rho: w.rho.clone(), point: vec![zero(); w.n], value: w.value };
        let (claims, ram_at) = trees_a_lockstep(base, [sh.amount.clone(), ld.offset.clone(), st.offset.clone()]);
        split(named_tree(tree::verify_lockstep(tr, map, &claims, &[(ram_at, &w.weight)]), "Trees A: product tree layer")?, &mut committed, &mut pool);
    } else {
        let mut ra_a = vec![sh.amount.clone(), ld.offset.clone(), st.offset.clone()];
        ra_a.extend(ram.addr.clone());
        let ra_a = tree::merge_verify(tr, &ra_a)?;
        for g in tree_groups(ra_a) {
            split(named_tree(tree::verify(tr, map, &g), "Trees A: product tree layer")?, &mut committed, &mut pool);
        }
    }
    if !shared_bitwise {
        let and_claim = pick_one(&mut pool, Segment::And)?;
        split(crate::dl::verify_bitwise(tr, c, Segment::And, &and_claim)?.claims, &mut committed, &mut pool);
    }
    let a_claims = pick(&mut pool, &DL_A);
    split(crate::dl::verify_broadcast(tr, c, map, &DL_A, &a_claims)?.claims, &mut committed, &mut pool);
    let b_claims = pick(&mut pool, &DL_B);
    if pub_.m_block_skipped() {
        split(crate::dl::verify_broadcast(tr, c, map, &DL_B, &b_claims)?.claims, &mut committed, &mut pool);
    } else {
        let mr_in = pick(&mut pool, &mstages::ROUTED);
        let mcov = pick_one(&mut pool, Segment::Mcov)?;
        let (bc, mr) = mstages::router_with_dlb_verify(tr, c, mc, map, (n, [l, pub_.lp]), (&DL_B, &b_claims), &mr_in, &mcov)?;
        split(bc, &mut committed, &mut pool);
        committed.push(mr.rest0.clone());
        pool.extend(mr.pool.clone());
        if schedule == Schedule::SharedCycles {
            trees_m = Some((mr.addr.clone(), mr.pair_addr.clone()));
        } else {
            split(named_tree(tree::verify_weighted(tr, mmap, &mr.addr), "Trees M: product tree layer")?, &mut committed, &mut pool);
            if let Some(pa) = &mr.pair_addr {
                split(named_tree(tree::verify_weighted(tr, &pmap, pa), "Trees M pair: product tree layer")?, &mut committed, &mut pool);
            }
        }
    }
    let reg_inputs = register_inputs(&mut pool, &st)?;
    let reg = twist::register::verify(tr, c, &reg_inputs)?;
    committed.extend(reg.mosaic.clone());
    let ra_b = if schedule == Schedule::SharedCycles { reg.addr.clone() } else { tree::merge_verify(tr, &reg.addr)? };
    if let Some((m_addr, pair_addr)) = trees_m.take() {
        // README 5.9.1 paragraph 7: (claims, map, root weight) per member, in the prover's member order.
        let mut members: Vec<(Vec<EqAddrClaim>, &ColumnMap, Option<&tree::RootWeight>)> = vec![(vec![tree_claim(&m_addr)], mmap, Some(&m_addr.weight))];
        if let Some(pa) = &pair_addr {
            members.push((vec![tree_claim(pa)], &pmap, Some(&pa.weight)));
        }
        members.extend(tree_groups(ra_b).into_iter().map(|g| (g, map, None)));
        let members = deepest_first(members, |m| m.0[0].bits.len());
        let (mut claims, mut maps, mut roots) = (Vec::new(), Vec::new(), Vec::new());
        for (cs, mp, w) in &members {
            // A weighted member is one tree; verify_steps checks its weight's arity.
            if let Some(w) = w {
                roots.push((claims.len(), *w));
            }
            for c in cs {
                claims.push(c.clone());
                maps.push(*mp);
            }
        }
        split(named_tree(tree::verify_lockstep_multi(tr, &maps, &claims, &roots), "Trees B and M: product tree layer")?, &mut committed, &mut pool);
    } else {
        for g in tree_groups(ra_b) {
            split(named_tree(tree::verify(tr, map, &g), "Trees B: product tree layer")?, &mut committed, &mut pool);
        }
    }
    let c_claims = pick(&mut pool, &DL_C);
    split(crate::dl::verify_broadcast(tr, c, map, &DL_C, &c_claims)?.claims, &mut committed, &mut pool);
    let shout_inputs = pick(&mut pool, &ROM_SEGS);
    let so = shout::verify(tr, c, pub_.rom, n, &shout_inputs)?;
    committed.extend(named_tree(tree::verify(tr, map, std::slice::from_ref(&so.ra)), "Shout tree: product tree layer")?);
    if !pool.is_empty() {
        return Err(Error::Reject("unrouted virtual claims"));
    }
    mosaic::batch_verify(tr, &committed, &pub_.layout())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testkit::{fixture, fixture_m, Fixture};

    fn run_f(f: &Fixture) -> (Vec<u8>, GClaim, Vec<u128>) {
        let private = [0u64; 16];
        let words = f.pack(&private);
        let pm = twist::ram::public_memory(&crate::exec::Init::eei(&[0; 128], &[0; 128], &[]).unwrap());
        let public = f.public(&pm);
        let wit = Witness { stages: f.stages(&private), words: &words };
        let mut p = jt::prover(b"frontend");
        let wp = prove(&mut p, &public, &wit).expect("prove");
        let narg = p.narg().to_vec();
        let mut v = jt::verifier(b"frontend", &narg);
        let wv = verify(&mut v, &public).expect("verify");
        v.finish().unwrap();
        assert_eq!(wp, wv);
        (narg, wv, words)
    }

    /// [`run_f`] under `schedule`: proves, verifies, and checks that the PCS claim is true (completeness).
    fn run_sched(f: &Fixture, schedule: Schedule) -> (Vec<u8>, GClaim, Public<'_>) {
        let private = [0u64; 16];
        let words = f.pack(&private);
        let pm = Box::leak(Box::new(twist::ram::public_memory(&crate::exec::Init::eei(&[0; 128], &[0; 128], &[]).unwrap())));
        let public = f.public(pm);
        let wit = Witness { stages: f.stages(&private), words: &words };
        let mut p = jt::prover(b"frontend");
        let wp = prove_with_schedule(&mut p, &public, &wit, schedule).expect("prove");
        let narg = p.narg().to_vec();
        let mut v = jt::verifier(b"frontend", &narg);
        let wv = verify_with_schedule(&mut v, &public, schedule).expect("verify");
        v.finish().unwrap();
        assert_eq!(wp, wv);
        assert_eq!(wv.v_g, mle(&mosaic::dense_g(&words), &wv.r_g), "the PCS claim is true");
        (narg, wv, public)
    }

    /// Completeness of the shared schedule on traces that halt early (padding tails, with and without M operations,
    /// and an M image with a tail before its last chunk): the proof verifies and ends in a true PCS claim, and the
    /// padding-aware passes give the dense passes' bytes (the shared stage's workers take the caller's switch).
    #[test]
    fn shared_cycles_complete_on_padded_traces() {
        let hole = (97u64..161)
            .map(|seed| crate::testkit::fixture_words(11, crate::testkit::random_program_m(seed, (1 << 11) * 3 / 8, 4)))
            .find(|f| f.planes.tail_chunks().end + 1 == f.planes.words)
            .expect("an M fixture with a tail before its last chunk");
        let fixtures = [
            crate::testkit::fixture_words(10, crate::testkit::random_program(95, (1 << 10) / 8)),
            crate::testkit::fixture_words(11, crate::testkit::random_program(96, (1 << 11) * 5 / 8)),
            crate::testkit::fixture_words(11, crate::testkit::random_program_m(97, (1 << 11) * 3 / 8, 4)),
            hole,
        ];
        for f in &fixtures {
            assert!(!f.planes.tail_chunks().is_empty(), "the trace has a tail");
            let (padded, gp, _) = run_sched(f, Schedule::SharedCycles);
            crate::witness::DENSE_PASSES.with(|d| d.set(true));
            let (dense, gd, _) = run_sched(f, Schedule::SharedCycles);
            crate::witness::DENSE_PASSES.with(|d| d.set(false));
            assert_eq!(gp, gd, "n={}: claim", f.n);
            assert!(padded == dense, "n={}: proof bytes", f.n);
        }
    }

    /// Two shared-schedule proofs at once in one process (as parallel tests or a proving service run them): each batch
    /// member runs on a pool of its own, so neither proof can block the other's members (a shared member pool could:
    /// a worker waiting in a join may steal another member's blocking body).
    #[test]
    fn shared_cycles_prove_concurrently() {
        let (a, b) = (fixture_m(10, 191), fixture(9, 94));
        std::thread::scope(|s| {
            let ha = s.spawn(|| run_sched(&a, Schedule::SharedCycles).1);
            let hb = s.spawn(|| run_sched(&b, Schedule::SharedCycles).1);
            let (ga, gb) = (ha.join().unwrap(), hb.join().unwrap());
            assert_eq!(ga, run_sched(&a, Schedule::SharedCycles).1, "deterministic under concurrency");
            assert_eq!(gb, run_sched(&b, Schedule::SharedCycles).1, "deterministic under concurrency");
        });
    }

    /// Soundness smoke test of the shared schedule, with and without M operations (the M fixture exercises the
    /// zero-extended DL-M1 member, the lockstep trees and the two-point root): every tampered byte is rejected or
    /// changes the final PCS claim (which the opening then has to match), and most are rejected outright.
    #[test]
    fn shared_cycles_reject_tampered_proofs() {
        for f in [fixture(9, 94), fixture_m(10, 191)] {
            let (narg, honest, public) = run_sched(&f, Schedule::SharedCycles);
            let mut rejected = 0usize;
            let positions: Vec<usize> = (0..narg.len()).step_by(5).collect();
            for &pos in &positions {
                let mut bad = narg.clone();
                bad[pos] ^= 0x40;
                let mut v = jt::verifier(b"frontend", &bad);
                match verify_with_schedule(&mut v, &public, Schedule::SharedCycles).and_then(|w| v.finish().map(|_| w)) {
                    Err(_) => rejected += 1,
                    Ok(w) => assert_ne!(w, honest, "n={}: silent tamper at byte {pos}", f.n),
                }
            }
            assert!(rejected * 10 >= positions.len() * 9, "n={}: most tampers rejected outright ({rejected}/{})", f.n, positions.len());
        }
    }

    /// Completeness of the shared schedule on every admissible shape with M operations: the smallest n (9, with ℓ = 8 =
    /// L_MIN = n − 1), ℓ = L_MIN well below n, ℓ = n − 1, a padding tail before the last chunk, and the pair table with the
    /// row merge forced on and off; each proof verifies, ends in a true PCS claim, and the dense passes and the definition
    /// layers' grid and depth overrides give the same bytes.
    #[test]
    fn shared_cycles_complete_on_every_shape() {
        use crate::testkit::{fixture_m_l, fixture_words_l, fixture_words_pairs, random_program_m, random_program_pairs};
        let few = |n: usize, seed| fixture_words_l(n, random_program_m(seed, (1 << n) / 16, 1), Some(crate::mtable::L_MIN));
        let hole = (97u64..161)
            .map(|seed| fixture_words_l(11, random_program_m(seed, (1 << 11) * 3 / 8, 4), None))
            .find(|f| f.planes.tail_chunks().end + 1 == f.planes.words)
            .expect("an M fixture with a tail before its last chunk");
        let pairs = fixture_words_pairs(12, random_program_pairs(0xC0FFEE, (1 << 12) - (1 << 12) / 8 - 4, 4, &crate::rom::MOp::ALL, 1), None, Some(10));
        let cases = [("n=9 l=8", few(9, 301)), ("l=L_MIN", few(11, 302)), ("l=n-1", fixture_m_l(11, 303, 10)), ("tail", hole), ("pairs", pairs)];
        for (what, f) in &cases {
            let merges: &[Option<bool>] = if f.lp != crate::mtable::NO_TABLE { &[Some(true), Some(false)] } else { &[None] };
            for &merge in merges {
                crate::mstages::MERGE_OVERRIDE.with(|c| c.set(merge));
                let (narg, claim, _) = run_sched(f, Schedule::SharedCycles);
                crate::witness::DENSE_PASSES.with(|d| d.set(true));
                let (dense, dclaim, _) = run_sched(f, Schedule::SharedCycles);
                crate::witness::DENSE_PASSES.with(|d| d.set(false));
                assert!(dense == narg && dclaim == claim, "{what} merge {merge:?}: dense passes");
                crate::dl::GRID_OVERRIDE.with(|c| c.set(Some(0)));
                crate::dl::DEPTH_OVERRIDE.with(|c| c.set(Some(1)));
                let (plain, _, _) = run_sched(f, Schedule::SharedCycles);
                crate::dl::GRID_OVERRIDE.with(|c| c.set(None));
                crate::dl::DEPTH_OVERRIDE.with(|c| c.set(None));
                assert!(plain == narg, "{what} merge {merge:?}: grid off, depth 1");
                crate::mstages::MERGE_OVERRIDE.with(|c| c.set(None));
            }
        }
    }

    fn run(n: usize, seed: u64) -> (Vec<u8>, GClaim, Vec<u128>) {
        run_f(&fixture(n, seed))
    }

    /// The M circuit's manifest digest does not cover n (its parametric row `m.tau_zero` is added for n after
    /// hashing), so the verifier checks the n of the M circuit it is handed against the bound n: an M table built for
    /// n + 1 has the same digest, so the same statement, and constrains other timestamp bits. Without the check the
    /// honest proof verified against it (an image without M operations reads nothing else of the M circuit).
    #[test]
    fn an_m_circuit_of_another_n_is_refused() {
        for n in [1usize, 10, 31, 32] {
            assert_eq!(Circuit::m_table_for(n, crate::rom::MOP_ALL).m_table_n(), Some(n));
            assert_eq!(Circuit::m_table_for(n, 0).m_table_n(), Some(n));
        }
        assert_eq!(Circuit::ram20().m_table_n(), None);
        assert_eq!(Circuit::pair_table().m_table_n(), None);
        let f = fixture(10, 3);
        let (narg, _, _) = run_f(&f);
        let pm = twist::ram::public_memory(&crate::exec::Init::eei(&[0; 128], &[0; 128], &[]).unwrap());
        let public = f.public(&pm);
        let other = Circuit::m_table_for(f.n + 1, f.rom.m_ops());
        assert_eq!(other.manifest_digest, f.mcircuit.manifest_digest, "the digest does not cover n");
        let mut v = jt::verifier(b"frontend", &narg);
        let got = verify(&mut v, &Public { mcircuit: &other, ..public }).map(|_| ());
        assert_eq!(got, Err(Error::Reject("M circuit of another n")));
    }

    /// The padding-aware passes against the dense ones (`witness::DENSE_PASSES`): the same proof on
    /// traces that halt at 1/8 .. 5/8 of T, with and without M operations.
    #[test]
    fn padding_aware_frontend_matches_dense() {
        // An M image whose unused M rows set mcov(T - 1) (an odd count): a tail before the last chunk.
        let hole = (97u64..161)
            .map(|seed| crate::testkit::fixture_words(11, crate::testkit::random_program_m(seed, (1 << 11) * 3 / 8, 4)))
            .find(|f| f.planes.tail_chunks().end + 1 == f.planes.words)
            .expect("an M fixture with a tail before its last chunk");
        let fixtures = [
            crate::testkit::fixture_words(10, crate::testkit::random_program(95, (1 << 10) / 8)),
            crate::testkit::fixture_words(11, crate::testkit::random_program(96, (1 << 11) * 5 / 8)),
            crate::testkit::fixture_words(11, crate::testkit::random_program_m(97, (1 << 11) * 3 / 8, 4)),
            hole,
        ];
        for f in &fixtures {
            assert!(!f.planes.tail_chunks().is_empty(), "the trace has a tail");
            let (padded, gp, _) = run_f(f);
            crate::witness::DENSE_PASSES.with(|d| d.set(true));
            let (dense, gd, _) = run_f(f);
            crate::witness::DENSE_PASSES.with(|d| d.set(false));
            assert_eq!(gp, gd, "n={}: claim", f.n);
            assert!(padded == dense, "n={}: proof bytes", f.n);
        }
    }

    /// Review fc-n1: the M Router's t phase runs on the joint stage's companion thread and takes the
    /// caller's switch: under DENSE_PASSES it uses no tail, without it the tail (an M image whose t
    /// phase can skip it).
    #[test]
    fn the_companion_takes_the_dense_switch() {
        use crate::mstages::t_phase_probe;
        let probe = |f: &Fixture, dense: bool| {
            t_phase_probe::arm(&f.planes);
            crate::witness::DENSE_PASSES.with(|d| d.set(dense));
            run_f(f);
            crate::witness::DENSE_PASSES.with(|d| d.set(false));
            t_phase_probe::take(&f.planes)
        };
        let f = (97u64..161)
            .map(|seed| crate::testkit::fixture_words(11, crate::testkit::random_program_m(seed, (1 << 11) * 3 / 8, 4)))
            .find(|f| {
                let (runs, tails) = probe(f, false);
                runs > 0 && tails > 0
            })
            .expect("an M image whose t phase uses the tail");
        let (runs, tails) = probe(&f, true);
        assert!(runs > 0, "the t phase ran");
        assert_eq!(tails, 0, "the companion's t phase used the tail under DENSE_PASSES");
    }

    /// Review p2-n1: an M image whose unused M rows come in an even count (the CPU tail runs to the
    /// end and holds them at T - 1): the M Router's t phase still uses the tail, without its last
    /// chunk, and the proof equals the dense one.
    #[test]
    fn the_t_phase_keeps_the_tail_with_an_even_pad_count() {
        use crate::mstages::t_phase_probe;
        let f = (97u64..200)
            .map(|seed| crate::testkit::fixture_words(11, crate::testkit::random_program_m(seed, (1 << 11) * 3 / 8, 4)))
            .find(|f| {
                let t = f.planes.clone().tail_chunks();
                t.len() > 2 && t.end == f.planes.words && f.mt.tau.iter().any(|&u| u as usize == 64 * f.planes.words - 1)
            })
            .expect("an M image whose tail runs to the end with M rows at T - 1");
        t_phase_probe::arm(&f.planes);
        let (padded, gp, _) = run_f(&f);
        let (runs, tails) = t_phase_probe::take(&f.planes);
        assert!(runs > 0 && tails == runs, "the t phase used the tail: {tails} of {runs}");
        crate::witness::DENSE_PASSES.with(|d| d.set(true));
        let (dense, gd, _) = run_f(&f);
        crate::witness::DENSE_PASSES.with(|d| d.set(false));
        assert_eq!(gp, gd);
        assert!(padded == dense, "proof bytes");
    }

    /// The test switch reaches every padding-aware pass. A fresh M
    /// image (no tail found yet) whose CPU tail stops one chunk early, proved under DENSE_PASSES:
    /// no planes may have found a tail meanwhile (a pass on another thread would have), and the
    /// padding-aware proof that follows has the same bytes.
    #[test]
    fn the_dense_switch_reaches_every_pass() {
        let seed = (97u64..161)
            .find(|&seed| {
                let f = crate::testkit::fixture_words(11, crate::testkit::random_program_m(seed, (1 << 11) * 3 / 8, 4));
                let p = f.planes.clone();
                let t = p.tail_chunks();
                !t.is_empty() && t.end + 1 == p.words
            })
            .expect("an M fixture with a tail before its last chunk");
        let f = crate::testkit::fixture_words(11, crate::testkit::random_program_m(seed, (1 << 11) * 3 / 8, 4));
        assert!(f.planes.tail_found().is_none() && f.mplanes.tail_found().is_none());
        crate::witness::DENSE_PASSES.with(|d| d.set(true));
        let (dense, _, _) = run_f(&f);
        crate::witness::DENSE_PASSES.with(|d| d.set(false));
        assert_eq!((f.planes.tail_found(), f.mplanes.tail_found()), (None, None), "a pass found a tail under DENSE_PASSES");
        let (padded, _, _) = run_f(&f);
        assert!(padded == dense, "proof bytes");
    }

    /// Review test (adopted as a self-checking test): whole-frontend proofs (prove
    /// only) of honest and forged witnesses, padding-aware against DENSE_PASSES. Forgeries: a
    /// nonzero constant program counter over the last quarter (the trees, Shout, Next), an M row
    /// moved into that region (the M Router's t phase falls back), a flipped M-planes column; on an
    /// M image whose tail stops one chunk early, another M image, and a plain one.
    #[test]
    fn forged_p2_tails_match_dense() {
        let prove_tau = |f: &Fixture, planes: &Planes, mplanes: &Planes, tau: &[u32], dense: bool| -> (String, Vec<u8>) {
            let private = [0u64; 16];
            let words = f.pack(&private);
            let pm = twist::ram::public_memory(&crate::exec::Init::eei(&[0; 128], &[0; 128], &[]).unwrap());
            let public = f.public(&pm);
            let pair = (f.lp != crate::mtable::NO_TABLE).then_some(PairWitness { tau: &f.pt.tau, planes: &f.pplanes });
            let stages = StageWitness { planes, trace: &f.columns, mplanes, tau, pair, private: &private };
            let wit = Witness { stages, words: &words };
            crate::witness::DENSE_PASSES.with(|d| d.set(dense));
            let out = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                let mut p = jt::prover(b"frontend");
                let r = prove(&mut p, &public, &wit);
                (r.is_ok(), p.narg().to_vec())
            }));
            crate::witness::DENSE_PASSES.with(|d| d.set(false));
            match out {
                Ok((ok, narg)) => (format!("ok={ok}"), narg),
                Err(_) => ("panic".to_string(), Vec::new()),
            }
        };
        let check = |what: &str, f: &Fixture, planes: &Planes, mplanes: &Planes, tau: &[u32]| {
            let (a, na) = prove_tau(f, planes, mplanes, tau, false);
            let (b, nb) = prove_tau(f, planes, mplanes, tau, true);
            assert_eq!(a, b, "{what}: outcome");
            assert!(na == nb, "{what}: proof bytes");
        };
        let hole = crate::testkit::fixture_words(11, crate::testkit::random_program_m(112, (1 << 11) * 3 / 8, 4));
        let even = crate::testkit::fixture_words(11, crate::testkit::random_program_m(1218, (1 << 11) / 2, 4));
        let plain = crate::testkit::fixture_words(11, crate::testkit::random_program(1219, (1 << 11) * 3 / 8));
        for (name, f) in [("hole", &hole), ("m", &even), ("plain", &plain)] {
            let words = f.planes.words;
            let pc: Vec<usize> = f.circuit.segments["c0.state.pc"].to_vec();
            check(&format!("{name} honest"), f, &f.planes, &f.mplanes, &f.mt.tau);
            let from = 3 * words / 4;
            let mut g = f.planes.clone();
            for w in from..words {
                for (k, &z) in pc.iter().enumerate() {
                    *g.dense_word_mut(z, w) = if k % 3 != 1 { !0 } else { 0 };
                }
            }
            check(&format!("{name} pc tail"), f, &g, &f.mplanes, &f.mt.tau);
            if !f.mt.tau.is_empty() {
                let mut tau = f.mt.tau.clone();
                tau[0] = (64 * (from + 1) + 5) as u32;
                check(&format!("{name} M row in the tail"), f, &f.planes, &f.mplanes, &tau);
                if f.mplanes.is_dense() {
                    let my = f.mcircuit.blocks.iter().find(|b| b.kind == "direct").map_or(0, |b| b.base);
                    let mut m = f.mplanes.clone();
                    let mw = m.words;
                    for w in mw / 2..mw {
                        let v = m.dense_word_mut(my, w);
                        *v = !*v;
                    }
                    check(&format!("{name} M planes flip"), f, &f.planes, &m, &f.mt.tau);
                }
            }
        }
    }

    /// Review test: prove only (no verify) with the padding-aware or the dense
    /// passes on the given planes; an error or a panic is an outcome too (forged witnesses).
    fn review_prove(f: &Fixture, planes: &Planes, mplanes: &Planes, dense: bool) -> (String, Vec<u8>) {
        let private = [0u64; 16];
        let words = f.pack(&private);
        let pm = twist::ram::public_memory(&crate::exec::Init::eei(&[0; 128], &[0; 128], &[]).unwrap());
        let public = f.public(&pm);
        let pair = (f.lp != crate::mtable::NO_TABLE).then_some(PairWitness { tau: &f.pt.tau, planes: &f.pplanes });
        let stages = StageWitness { planes, trace: &f.columns, mplanes, tau: &f.mt.tau, pair, private: &private };
        let wit = Witness { stages, words: &words };
        crate::witness::DENSE_PASSES.with(|d| d.set(dense));
        let out = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let mut p = jt::prover(b"frontend");
            let r = prove(&mut p, &public, &wit);
            (r.map(|g| format!("{g:?}")).map_err(|e| format!("{e:?}")), p.narg().to_vec())
        }));
        crate::witness::DENSE_PASSES.with(|d| d.set(false));
        match out {
            Ok((Ok(g), narg)) => (format!("ok {g}"), narg),
            Ok((Err(e), narg)) => (format!("err {e}"), narg),
            Err(p) => (format!("panic {}", p.downcast_ref::<String>().cloned().or_else(|| p.downcast_ref::<&str>().map(|s| s.to_string())).unwrap_or_default()), Vec::new()),
        }
    }

    /// Review test: the whole frontend, padding-aware against dense, on forged
    /// and unusual tails of the CPU and M planes, on compact planes, and padding-aware under 2, 3,
    /// 5 and 16 Rayon threads.
    #[test]
    fn review_w12_frontend_forged_tails() {
        let hole = (161u64..260)
            .map(|seed| crate::testkit::fixture_words(11, crate::testkit::random_program_m(seed, (1 << 11) * 5 / 8, 4)))
            .find(|f| f.planes.tail_chunks().end + 1 == f.planes.words)
            .expect("an M fixture with a tail before its last chunk");
        let plain = crate::testkit::fixture_words(11, crate::testkit::random_program(1214, (1 << 11) * 3 / 8));
        for (name, f) in [("hole", &hole), ("plain", &plain)] {
            let words = f.planes.words;
            let honest = f.planes.tail_chunks();
            let y = f.circuit.blocks.iter().find(|b| b.kind == "direct").map(|b| b.base).expect("a direct block");
            let mut cases: Vec<(&str, Planes, Planes)> = vec![("honest", f.planes.clone(), f.mplanes.clone())];
            let (cp, cm) = f.compact_planes();
            cases.push(("compact", cp, cm));
            let mut g = f.planes.clone();
            for w in honest.clone() {
                let v = g.dense_word_mut(y, w);
                *v = !*v;
            }
            cases.push(("dishonest flip", g, f.mplanes.clone()));
            let mut g = f.planes.clone();
            *g.dense_word_mut(y, honest.start + honest.len() / 2) ^= 1 << 9;
            cases.push(("break mid", g, f.mplanes.clone()));
            let mut g = f.planes.clone();
            let last = g.dense_words()[(words - 1) * g.z_cols..].to_vec();
            for w in 0..words {
                for (c, &v) in last.iter().enumerate() {
                    *g.dense_word_mut(c, w) = v;
                }
            }
            cases.push(("from chunk 0", g, f.mplanes.clone()));
            let mut g = f.planes.clone();
            *g.dense_word_mut(y, words - 1) ^= 1 << 63;
            cases.push(("hole bit 63", g, f.mplanes.clone()));
            let mut g = f.planes.clone();
            for w in [words - 2, words - 1] {
                *g.dense_word_mut(y, w) ^= 1;
            }
            cases.push(("no tail", g, f.mplanes.clone()));
            let mut g = f.planes.clone();
            for w in honest.clone() {
                *g.dense_word_mut(y, w) = 0x5555_5555_5555_5555;
            }
            cases.push(("equal non-uniform", g, f.mplanes.clone()));
            let mt = f.mplanes.tail_chunks();
            if f.mplanes.is_dense() && !mt.is_empty() {
                let mut m = f.mplanes.clone();
                let my = f.mcircuit.blocks.iter().find(|b| b.kind == "direct").map_or(0, |b| b.base);
                for w in mt.clone() {
                    let v = m.dense_word_mut(my, w);
                    *v = !*v;
                }
                cases.push(("mplanes flip", f.planes.clone(), m));
            }
            for (what, planes, mplanes) in &cases {
                let (a, na) = review_prove(f, planes, mplanes, false);
                let (b, nb) = review_prove(f, planes, mplanes, true);
                eprintln!(
                    "review_w12 {name} {what}: tail {:?} of {} (M {:?} of {}), {} / {}, {} bytes",
                    planes.tail_chunks(),
                    planes.words,
                    mplanes.tail_chunks(),
                    mplanes.words,
                    a.chars().take(40).collect::<String>(),
                    b.chars().take(40).collect::<String>(),
                    na.len()
                );
                assert_eq!(a, b, "{name} {what}: outcome");
                assert!(na == nb, "{name} {what}: proof bytes");
            }
        }
        // Thread-count independence of the padding-aware passes (the hole fixture).
        let (want, nw) = review_prove(&hole, &hole.planes, &hole.mplanes, false);
        assert!(want.starts_with("ok"));
        for threads in [2usize, 3, 5, 16] {
            let pool = rayon::ThreadPoolBuilder::new().num_threads(threads).build().unwrap();
            let (got, ng) = pool.install(|| review_prove(&hole, &hole.planes, &hole.mplanes, false));
            assert_eq!(got, want, "{threads} threads");
            assert!(ng == nw, "{threads} threads: proof bytes");
            eprintln!("review_w12 threads {threads}: same proof ({} bytes)", ng.len());
        }
    }

    #[test]
    fn frontend_end_to_end_ends_in_a_true_bit_claim() {
        for (n, seed) in [(9usize, 91u64), (10, 92), (11, 93)] {
            let f = fixture(n, seed);
            let (_, gv, words) = run_f(&f);
            // Test-only evaluation oracle for the PCS seam: G~(r_G) from the bits of the packed words.
            assert_eq!(gv.r_g.len(), f.layout().n_g);
            assert_eq!(gv.v_g, mle(&mosaic::dense_g(&words), &gv.r_g));
        }
    }

    #[test]
    fn shared_cycles_prove_the_same_execution() {
        // RV64I, RV64IM (single M table) and RV64IM with the pair table (design C).
        let n = 12;
        let pairs = crate::testkit::random_program_pairs(0xC0FFEE, (1 << n) - (1 << n) / 8 - 4, 4, &crate::rom::MOp::ALL, 1);
        let pm = twist::ram::public_memory(&crate::exec::Init::eei(&[0; 128], &[0; 128], &[]).unwrap());
        for (k, f) in [fixture(9, 94), fixture_m(10, 191), crate::testkit::fixture_words_pairs(n, pairs, None, Some(10))].iter().enumerate() {
            let public = f.public(&pm);
            assert_eq!((public.m_block_skipped(), public.has_pairs()), [(true, false), (false, false), (false, true)][k], "fixture {k}");
            shared_cycles_on(f);
        }
    }

    fn shared_cycles_on(f: &Fixture) {
        use crate::statement::{PcsIdentity, Statement};

        let private = [0; 16];
        let words = f.pack(&private);
        let dense = mosaic::dense_g(&words);
        let pm = twist::ram::public_memory(&crate::exec::Init::eei(&[0; 128], &[0; 128], &[]).unwrap());
        let public = f.public(&pm);
        let wit = Witness { stages: f.stages(&private), words: &words };
        let pcs = PcsIdentity { protocol: [0; 32], geometry: [0; 32], setup: [0; 32] };

        for (schedule, other) in [(Schedule::Separate, Schedule::SharedCycles), (Schedule::SharedCycles, Schedule::Separate)] {
            let statement = Statement::new_with_schedule(&public, pcs, schedule).unwrap();
            let mut p = statement.prover();
            let claim = prove_with_schedule(&mut p, &public, &wit, schedule).unwrap();
            let mut v = statement.verifier(p.narg());
            assert_eq!(claim, verify_with_schedule(&mut v, &public, schedule).unwrap());
            v.finish().unwrap();
            assert_eq!(claim.v_g, mle(&dense, &claim.r_g));

            let other_statement = Statement::new_with_schedule(&public, pcs, other).unwrap();
            assert_ne!(statement.parameter_set, other_statement.parameter_set);
            let mut v = other_statement.verifier(p.narg());
            assert!(verify_with_schedule(&mut v, &public, other).is_err());

            let wrong = Public { public_output: public.public_output ^ 1, ..f.public(&pm) };
            let wrong_statement = Statement::new_with_schedule(&wrong, pcs, schedule).unwrap();
            let mut v = wrong_statement.verifier(p.narg());
            assert!(verify_with_schedule(&mut v, &wrong, schedule).is_err());
        }
    }

    #[test]
    fn rv64im_frontend_end_to_end_ends_in_a_true_bit_claim() {
        for (n, seed) in [(10usize, 191u64), (11, 192)] {
            let f = fixture_m(n, seed);
            let m = crate::mtable::m_cycles(&f.trace, &f.rom).len();
            assert!(m > (1 << n) / 32, "n={n}: {m} M cycles");
            assert!(crate::mtable::violations(&f.mcircuit, &f.mplanes).is_empty());
            let (_, gv, words) = run_f(&f);
            assert_eq!(gv.v_g, mle(&mosaic::dense_g(&words), &gv.r_g));
        }
    }

    #[test]
    fn frontend_rejects_tampered_proofs_and_statements() {
        let n = 9;
        let f = fixture(n, 94);
        let (narg, honest, _) = run(n, 94);
        let pm = twist::ram::public_memory(&crate::exec::Init::eei(&[0; 128], &[0; 128], &[]).unwrap());
        let public = f.public(&pm);
        // Every tampered byte is rejected or changes the final claim (which the PCS opening then
        // has to match against the commitment).
        let mut rejected = 0usize;
        for pos in (0..narg.len()).step_by(3) {
            let mut bad = narg.clone();
            bad[pos] ^= 0x40;
            let mut v = jt::verifier(b"frontend", &bad);
            match verify(&mut v, &public).and_then(|w| v.finish().map(|_| w)) {
                Err(_) => rejected += 1,
                Ok(w) => assert_ne!(w, honest, "silent tamper at byte {pos}"),
            }
        }
        assert!(rejected * 10 >= (narg.len() / 3) * 9, "most tampers rejected outright");
        // Wrong public output and a different program are rejected.
        let bad_out = Public { public_output: f.trace.public_output ^ 1, ..f.public(&pm) };
        let mut v = jt::verifier(b"frontend", &narg);
        assert!(verify(&mut v, &bad_out).is_err());
        let mut words = f.words.clone();
        words[5] ^= 1 << 7;
        let rom2 = Rom::rv64imc(&words).unwrap();
        let bad_rom = Public { rom: &rom2, ..f.public(&pm) };
        let mut v = jt::verifier(b"frontend", &narg);
        assert!(verify(&mut v, &bad_rom).is_err());
    }
}
