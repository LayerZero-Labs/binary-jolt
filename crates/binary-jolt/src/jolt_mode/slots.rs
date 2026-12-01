//! The kind-1 slot layout (specs/binary-jolt/jolt/J10-slots.md J10.1, J10.2, J10.5): [program],
//! [trusted advice], trace, in absorption order; the kind-1 G layout (232 + w_hi bits per cycle, U, no PI); each
//! slot's logical size and its committed size c_S = max(n_S − 7, c_min(B)); `NotAdmitted` outside a backend's rows.

use super::params::{Backend, ProgramKey, ProgramMode, ProofParams, Refusal};
use crate::columns::GLayout;
use crate::pcs::{Carriers, KeyEnv, Layout, Lifetime, Pcs, PcsError, PcsResult, Precommitment, ReusablePrecommitment, Role, SlotId, SlotInput, SlotSpec, TRACE};
use crate::statement_jolt::JoltStatement;

/// J10.1's slot ids: the program slot and the trusted-advice slot (the trace is J1's [`TRACE`], id 0).
pub const PROGRAM: SlotId = SlotId(2);
pub const TRUSTED: SlotId = SlotId(1);

/// log2 of w_hi, D.pc_hi's width (J9.1): none when w_pc <= 16, else w_hi = 2^ceil(log2(w_pc - 16)), at most 16.
pub fn log_w_hi(w_pc: u32) -> Option<u8> {
    (w_pc > 16).then(|| (w_pc - 16).next_power_of_two().trailing_zeros() as u8)
}

/// The one-slot layout of a slot alone: what a backend's rows for that slot are certified on (J10.5), and what a
/// precommitment is made under (slot-local, J10.3).
fn alone(id: SlotId, role: Role, lifetime: Lifetime, log_carriers: u32) -> PcsResult<Layout> {
    Layout::new(vec![SlotSpec { id, role, lifetime, log_carriers, live_carriers: None }])
}

/// J10.5: the committed size of a slot of 2^n_s bits, c_S = max(n_S - 7, c_min(B)) log carriers, where c_min(B) is
/// the smallest row backend `B` admits for a slot of this role and lifetime alone; `NotAdmitted` when `B` has no
/// row for it (above c_max(B), or no row for such a slot at all).
pub fn committed_log<B: Pcs>(id: SlotId, role: Role, lifetime: Lifetime, n_s: u32) -> PcsResult<u32> {
    let admitted = |log: u32| alone(id, role, lifetime, log).and_then(|layout| B::params(&layout)).is_ok();
    let c_min = (0..=crate::pcs::MAX_LOG_CARRIERS)
        .find(|&log| admitted(log))
        .ok_or_else(|| PcsError::NotAdmitted(format!("no certified row for a {role:?} slot ({lifetime:?})")))?;
    let c = n_s.saturating_sub(7).max(c_min);
    if !admitted(c) {
        return Err(PcsError::NotAdmitted(format!("a {role:?} slot of 2^{n_s} bits needs 2^{c} carriers, not a certified row")));
    }
    Ok(c)
}

/// The slots of a kind-1 parameter set.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SlotLayout {
    /// The PCS layout (J1), with every slot's committed carrier count.
    pub pcs: crate::pcs::Layout,
    /// G's layout (the trace slot's logical size n_G).
    pub g: GLayout,
    /// The logical sizes of the program and trusted-advice slots, when present.
    pub n_p: Option<u32>,
    pub n_t: Option<u32>,
}

impl SlotLayout {
    /// J10.1's layout under backend `B`, in absorption order: the program slot (committed program mode, logical n_P
    /// of the key), the trusted-advice slot (when the statement carries C_T; 8·s_T bits, s_T the key's
    /// `max_trusted_advice_size`), then the trace (G of J10.2: w_hi from the key's w_pc = w_f + 1, U from the
    /// statement's d_U). Each slot's committed size is J10.5's [`committed_log`]. Refused before the transcript when
    /// the parameter set names another backend, or a slot has no certified row of `B` (S9, J10.5).
    pub fn kind1<B: Pcs>(key: &ProgramKey, params: &ProofParams, s: &JoltStatement) -> Result<SlotLayout, Refusal> {
        if Backend::of(B::ID) != Some(params.backend) {
            let why = format!("the parameter set's backend is {:?}, not {:?}", params.backend, B::ID);
            return Err(Refusal { row: "S9", why });
        }
        Self::of_backend::<B>(key, params, s)
    }

    /// The layout under `B`, the backend byte checked by the caller ([`SlotLayout::kind1`]).
    fn of_backend<B: Pcs>(key: &ProgramKey, params: &ProofParams, s: &JoltStatement) -> Result<SlotLayout, Refusal> {
        let refuse = |row: &'static str, why: String| Refusal { row, why };
        // J7.2, J14.2 S7: d_U is none or 3 <= d_U <= log2 s_U, s_U a power of two (J7.1), refused before the
        // transcript (and before G's layout, which places U at 2^(d_U + 3) bits).
        // The capacities are the 8-rounded maxima s_U, s_T of Jolt's layout (J5.3, J14.4 D1), not the raw maxima: a raw
        // maximum need not be a multiple of 8 (security review D, V3).
        let regions = crate::jolt_mode::params::RegionSizes::of(&key.config);
        if let Some(d) = s.d_u {
            let s_u = regions.s_u;
            if s_u == 0 || !s_u.is_power_of_two() || d < 3 || u32::from(d) > s_u.trailing_zeros() {
                return Err(refuse("S7", format!("d_U = {d} with s_U = {s_u} (J7.2: 3 <= d_U <= log2 s_U)")));
            }
        }
        let not_admitted = |e: PcsError| refuse("J14.4", e.to_string());
        let mut slots = Vec::with_capacity(3);
        let n_p = (key.mode == ProgramMode::Committed).then_some(key.n_p);
        if let Some(n_p) = n_p {
            let c = committed_log::<B>(PROGRAM, Role::Program, Lifetime::Preprocessed, n_p).map_err(not_admitted)?;
            slots.push(SlotSpec { id: PROGRAM, role: Role::Program, lifetime: Lifetime::Preprocessed, log_carriers: c, live_carriers: None });
        }
        let s_t = regions.s_t;
        let n_t = match s.trusted_advice {
            Some(_) if s_t == 0 || !s_t.is_power_of_two() => {
                return Err(refuse("J7.3", format!("C_T present with s_T = {s_t} (J7.3: s_T > 0, a power of two)")));
            }
            Some(_) => Some((8 * s_t).trailing_zeros()),
            None => None,
        };
        if let Some(n_t) = n_t {
            let c = committed_log::<B>(TRUSTED, Role::TrustedAdvice, Lifetime::Trusted, n_t).map_err(not_admitted)?;
            slots.push(SlotSpec { id: TRUSTED, role: Role::TrustedAdvice, lifetime: Lifetime::Trusted, log_carriers: c, live_carriers: None });
        }
        let g = GLayout::kind1(params.n, params.l, params.lp, log_w_hi(key.w_f + 1), s.d_u);
        let n_g = u32::try_from(g.n_g).map_err(|_| refuse("J14.4", format!("n_G = {}", g.n_g)))?;
        let c = committed_log::<B>(TRACE, Role::Trace, Lifetime::Proof, n_g).map_err(not_admitted)?;
        slots.push(SlotSpec { id: TRACE, role: Role::Trace, lifetime: Lifetime::Proof, log_carriers: c, live_carriers: None });
        let pcs = Layout::new(slots).map_err(not_admitted)?;
        // The whole layout too: a backend may admit each slot alone and not their combination.
        B::params(&pcs).map_err(not_admitted)?;
        Ok(SlotLayout { pcs, g, n_p, n_t })
    }
}

pub use crate::pcs::{lifetime_code, role_code};

/// J10.3's geometry digest of a layout under `backend` ([`crate::pcs::layout_geometry`] with its Jolt-mode byte): the
/// backend byte, the slot count, then per slot its id, role code, lifetime code, committed log carriers (after J10.5's
/// raise) and the backend's row digest (`rows[i]`, [`slot_row_digest`]).
pub fn layout_geometry(backend: Backend, layout: &Layout, rows: &[[u8; 32]]) -> [u8; 32] {
    crate::pcs::layout_geometry(backend as u8, layout, rows)
}

/// The backend's geometry digest of one slot's certified row (J10.3's per-slot part, [`Pcs::row_digest`]): Akita's
/// `geometry_identity(log, pin)`, WHIR's `Geometry::identity().geometry`.
pub fn slot_row_digest<B: Pcs>(spec: &SlotSpec) -> PcsResult<[u8; 32]> {
    B::row_digest(spec)
}

/// J10.4's PCS claim of a slot from its Mosaic's (r_S, v_S) over its logical n_S variables, raised to the committed
/// 2^log_carriers carriers by zero padding: the point is r_S, then zeros for the bit variables S lacks (n_S < 7: the
/// smallest trusted advice, 64 bits, has 6) and for the carrier variables above its logical size; the value is v_S
/// (S~′(r_S ‖ 0…0) = S~(r_S) exactly). The J1-owner request "the raised claim helper".
/// `None` when the slot's logical size is above its committed carriers (n_S > 7 + log_carriers: a layout that
/// [`committed_log`] did not make).
pub fn raised_claim(slot: SlotId, r_s: &[crate::protocol::K], v_s: crate::protocol::K, log_carriers: u32) -> Option<crate::pcs::BitClaim> {
    let committed_vars = 7 + log_carriers as usize;
    if r_s.len() > committed_vars {
        return None;
    }
    let mut point = r_s.to_vec();
    point.resize(committed_vars, crate::protocol::zero());
    Some(crate::pcs::BitClaim { slot, point, value: v_s })
}

/// How a parameter set's slots are opened under a backend that has a batched form (J1b's grouped Akita) and a per-slot
/// form (J4m's Akita, one opening per slot, J10.4).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Opening {
    /// One batched opening of every slot: the layout's class is certified for the batched backend.
    Batched,
    /// One opening per slot, the trace on its singleton row: the fallback for the classes the batched backend refuses.
    PerSlot,
}

impl SlotLayout {
    /// J1b's review M2-2: the layout and opening of a parameter set whose backend has a batched form `G` and a per-slot
    /// form `S` (J1b's `AkitaGrouped` and J4m's `Akita`, both the Jolt-mode backend byte of `params`). The batched form is
    /// used when it admits the whole layout (its class certified: `AkitaGrouped` refuses, with a reason, any class
    /// whose common witness exceeds Akita's 2^32-cell products, i.e. every layout with a 2^32-carrier trace); otherwise
    /// the per-slot form, each slot on its own certified row. Prover and verifier derive the choice from the same
    /// parameter set, and the two forms' protocol digests differ, so the statement binds it. Refused when neither
    /// admits the layout, with both reasons.
    pub fn kind1_with_fallback<G: Pcs, S: Pcs>(
        key: &ProgramKey,
        params: &ProofParams,
        s: &JoltStatement,
    ) -> Result<(SlotLayout, Opening), Refusal> {
        if Backend::of(G::ID) != Backend::of(S::ID) {
            return Err(Refusal { row: "S9", why: format!("the batched and per-slot forms name {:?} and {:?}", G::ID, S::ID) });
        }
        Self::with_fallback_under::<G, S>(key, params, s, |key, params, s, batched| {
            if batched {
                SlotLayout::kind1::<G>(key, params, s)
            } else {
                SlotLayout::kind1::<S>(key, params, s)
            }
        })
    }

    /// [`SlotLayout::kind1_with_fallback`] without the backend byte's checks, so that two backends of different the Jolt mode
    /// bytes can stand for the two forms in tests.
    #[cfg(test)]
    pub(crate) fn fallback_under<G: Pcs, S: Pcs>(
        key: &ProgramKey,
        params: &ProofParams,
        s: &JoltStatement,
    ) -> Result<(SlotLayout, Opening), Refusal> {
        Self::with_fallback_under::<G, S>(key, params, s, |key, params, s, batched| {
            if batched {
                SlotLayout::of_backend::<G>(key, params, s)
            } else {
                SlotLayout::of_backend::<S>(key, params, s)
            }
        })
    }

    fn with_fallback_under<G: Pcs, S: Pcs>(
        key: &ProgramKey,
        params: &ProofParams,
        s: &JoltStatement,
        layout: impl Fn(&ProgramKey, &ProofParams, &JoltStatement, bool) -> Result<SlotLayout, Refusal>,
    ) -> Result<(SlotLayout, Opening), Refusal> {
        let admitted = |l: SlotLayout| G::params(&l.pcs).map(|_| l).map_err(|e| Refusal { row: "J14.4", why: e.to_string() });
        // Only a refusal for want of a certified row (J14.4) falls back; any other row (S9, J7.3, ...) is the parameter
        // set's, and is returned as it is (review note on M2-2).
        match layout(key, params, s, true).and_then(admitted) {
            Ok(l) => Ok((l, Opening::Batched)),
            Err(refused) if refused.row != "J14.4" => Err(refused),
            Err(refused) => match layout(key, params, s, false) {
                Ok(l) => Ok((l, Opening::PerSlot)),
                Err(also) if also.row != "J14.4" => Err(also),
                Err(also) => Err(Refusal { row: "J14.4", why: format!("batched: {}; per slot: {}", refused.why, also.why) }),
            },
        }
    }
}

/// The slots part of [`crate::jolt_mode::types::WitnessJ`]: P (G's packed bits) and the precommitted slots' carriers, as
/// committed (J4m extends it).
pub struct SlotWitness {
    pub words: Vec<u128>,
    pub program: Option<Vec<u128>>,
    pub trusted: Option<Vec<u128>>,
}

impl SlotWitness {
    /// The trace slot's bits P for kind 1 (I1): G packed in `g`'s order (J10.2,
    /// [`crate::mosaic::pack_kind1`]) from the kind-1 CPU planes and increments, the M (and pair) tables, and the
    /// untrusted-advice words `u` when the statement declares d_U; the precommitted slots' carriers are their
    /// committers' (J4b2's Prog, J4c's trusted string), `None` here.
    pub fn kind1(
        g: &GLayout,
        circuits: &crate::jolt_mode::circuit::CircuitsJ,
        cpu: &crate::jolt_mode::trace::CpuWitness,
        m: &crate::jolt_mode::types::MWitness,
        u: Option<&[u64]>,
    ) -> SlotWitness {
        let pairs = m.pair.as_ref().map(|p| p.planes);
        let words = crate::mosaic::pack_kind1(
            g,
            &circuits.cpu,
            &cpu.planes(),
            &cpu.trace.inc_reg.read(),
            &cpu.trace.inc_ram.read(),
            &circuits.m,
            m.mplanes,
            pairs,
            u,
        );
        SlotWitness { words, program: None, trusted: None }
    }
}

/// Commits a precommitted slot (the program at key generation, trusted advice by its provider) and returns the
/// precommitment and its canonical encoding. The commitment depends only on slot-local data (J10.3 as fixed by the spec review
/// round 3 #5: the backend's protocol and profile, its setup, the slot's role and certified row), never on the
/// trace's row or the rest of the layout: it is made under the one-slot layout of `spec` alone, so one C_P serves
/// every n and every trusted-advice choice. `carriers` fill the slot's committed size (the logical bits, zero above
/// them: J10.4's padding). Frozen by the J4 skeleton.
pub fn precommit<B: Pcs>(
    spec: &SlotSpec,
    carriers: &[u128],
    env: &KeyEnv,
) -> PcsResult<(Precommitment<B>, Vec<u8>)> {
    // On the prover's rayon pool ([`crate::workers`]): the slot's key and commitment.
    crate::workers::install("jolt_mode::slots::precommit", || {
        if spec.lifetime == Lifetime::Proof {
            return Err(PcsError::NotAdmitted(format!("slot {} is committed in the proof, not before it", spec.id.0)));
        }
        // The spec first, as given (`Layout::new` bounds its log; the backend's `params` refuses what it does not
        // admit, a length-aware slot included), then the carriers against it.
        let layout = Layout::new(vec![*spec])?;
        if carriers.len() as u64 != 1u64 << spec.log_carriers {
            return Err(PcsError::Witness(format!("{} carriers for a slot of 2^{}", carriers.len(), spec.log_carriers)));
        }
        let params = B::params(&layout)?;
        let key = B::prover_key(&params, env)?;
        let (commitment, data) = B::commit(&key, SlotInput::new(spec.id, Carriers::Borrowed(carriers)))?;
        let encoding = B::encode(&commitment)?;
        Ok((Precommitment { slot: spec.id, commitment, data }, encoding))
    })
}

/// A precommitment made once and issued to many proofs. Each proof consumes the precommitment it is given (the
/// opening moves its data), so the cache keeps one and hands out copies ([`PrecommitmentCache::issue`]); with binary
/// WHIR a copy shares the codeword and the tree, so no proof encodes or hashes the slot again. The slot is kept
/// resident between proofs (the key's default residency).
///
/// Under WHIR's per-role set (`pcs::hash::PerRoleHash`, or the default WHIR set with the feature `whir-per-role`) the
/// precommitted slots are at rate 1/16, under the default rate-1/4 set at rate 1/4. At rate 1/16 their codewords are 4
/// times rate 1/4's, so a prover that runs [`precommit`] again for every proof pays that encode and hash each time; the
/// per-proof saving of the smaller openings comes with the cache: commit once, then [`PrecommitmentCache::issue`] per
/// proof.
pub struct PrecommitmentCache<B: ReusablePrecommitment>
where
    B::Commitment: Clone,
    B::ProverData: Clone,
{
    pre: Precommitment<B>,
    encoding: Vec<u8>,
}

impl<B: ReusablePrecommitment> PrecommitmentCache<B>
where
    B::Commitment: Clone,
    B::ProverData: Clone,
{
    /// Commits the slot once ([`precommit`]).
    pub fn new(spec: &SlotSpec, carriers: &[u128], env: &KeyEnv) -> PcsResult<Self> {
        let (pre, encoding) = precommit::<B>(spec, carriers, env)?;
        Self::kept(pre, encoding)
    }

    /// Keeps a precommitment already made (by [`precommit`], or a program key's), with its encoding. Refused when its
    /// prover data cannot be shared ([`ReusablePrecommitment::issuable`]: a released WHIR slot).
    pub fn keep(pre: Precommitment<B>) -> PcsResult<Self> {
        let encoding = B::encode(&pre.commitment)?;
        Self::kept(pre, encoding)
    }

    fn kept(pre: Precommitment<B>, encoding: Vec<u8>) -> PcsResult<Self> {
        if !B::issuable(&pre.data) {
            return Err(PcsError::Witness(format!("slot {}: this precommitment's data cannot be shared by several proofs", pre.slot.0)));
        }
        Ok(PrecommitmentCache { pre, encoding })
    }

    /// The precommitment's canonical encoding (what the statement or the program key carries).
    pub fn encoding(&self) -> &[u8] {
        &self.encoding
    }

    /// The commitment itself.
    pub fn commitment(&self) -> &B::Commitment {
        &self.pre.commitment
    }

    /// A precommitment for one more proof.
    pub fn issue(&self) -> Precommitment<B> {
        self.pre.clone()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::jolt_eei::layout::MemConfig;
    use crate::mtable::NO_TABLE;

    fn key(mode: ProgramMode, n_p: u32, w_f: u32, s_t: u64) -> ProgramKey {
        let config = MemConfig {
            max_input_size: 4096,
            max_trusted_advice_size: s_t,
            max_untrusted_advice_size: 4096,
            max_output_size: 4096,
            stack_size: 4096,
            heap_size: 4096,
            program_size: 4096,
        };
        ProgramKey {
            mode,
            image_digest: None,
            program_commitment: None,
            text_start: 0x8000_0000,
            text_end: 0x8000_1000,
            entry: 0x8000_0000,
            config,
            n_max: 20,
            w_f,
            j_g: 0,
            r_pool: 0,
            n_p,
            ops: 0,
        }
    }

    fn params(n: usize, backend: Backend) -> ProofParams {
        ProofParams { n, l_ram: 20, l: NO_TABLE, lp: NO_TABLE, bitz: crate::bitz::Profile::SHIPPED, a_mode: 1, backend }
    }

    fn statement(c_t: bool, d_u: Option<u8>) -> JoltStatement {
        JoltStatement { inputs: Vec::new(), outputs: Vec::new(), panic: false, trusted_advice: c_t.then_some([7; 32]), d_u }
    }

    /// Security review D, V3: the advice capacities are Jolt's 8-rounded s_U and s_T (J5.3, J14.4 D1), not the raw
    /// maxima. Before the fix, a raw untrusted maximum of 4 (s_U = 8) refused d_U = 3, and a raw trusted maximum of 9
    /// (s_T = 16) refused C_T.
    #[test]
    fn advice_capacities_are_rounded() {
        let mut k = key(ProgramMode::Full, 0, 9, 9);
        k.config.max_untrusted_advice_size = 4;
        let backend = Backend::of(<crate::pcs::DefaultPcs as Pcs>::ID).unwrap();
        let layout = SlotLayout::kind1::<crate::pcs::DefaultPcs>(&k, &params(20, backend), &statement(true, Some(3))).unwrap();
        assert_eq!(layout.n_t, Some(7), "s_T = 16 bytes: 2^7 bits");
        assert!(SlotLayout::kind1::<crate::pcs::DefaultPcs>(&k, &params(20, backend), &statement(false, Some(4))).is_err(), "d_U above log2 s_U = 3");
    }

    /// J9.1: w_hi = 0 up to w_pc = 16, else 2^ceil(log2(w_pc - 16)).
    #[test]
    fn w_hi_follows_j9_1() {
        let expect = |w_pc: u32| match w_pc {
            ..=16 => None,
            17 => Some(0),
            18 => Some(1),
            19..=20 => Some(2),
            21..=24 => Some(3),
            _ => Some(4),
        };
        for w_pc in 1..=30 {
            assert_eq!(log_w_hi(w_pc), expect(w_pc), "w_pc = {w_pc}");
        }
    }

    /// Each backend's certified rows (log2 carriers) for a slot of any role: what J10.5's c_min and c_max are
    /// checked against, from the backends' own tables (Akita's pins, binary WHIR's `CERTIFIED_LOGS`, flock's rows).
    fn rows(id: crate::pcs::BackendId) -> (u32, u32) {
        use crate::pcs::BackendId;
        match id {
            BackendId::Akita => (18, 32),
            BackendId::BinaryWhir => (15, 32),
            BackendId::Ligerito => (15, 31),
        }
    }

    /// Runs `job` with every backend of this build (Akita, binary WHIR, flock under the default features).
    fn every_backend<J: crate::pcs::WithBackend<Output = ()> + Copy>(job: J) {
        let ids = crate::pcs::registered();
        assert!(!ids.is_empty(), "no backend in this build");
        for id in ids {
            crate::pcs::dispatch(id, job).unwrap();
        }
    }

    /// The Jolt-mode parameter set of `n` for backend `B`.
    fn params_of<B: Pcs>(n: usize) -> ProofParams {
        params(n, Backend::of(B::ID).expect("a Jolt-mode backend"))
    }

    /// J10.5: c_S = max(n_S - 7, c_min(B)), NotAdmitted above c_max(B), for the trace and the program slot under every
    /// backend (a slot below its smallest row is raised to it: Akita's 2^18, WHIR's and flock's 2^15 carriers).
    #[test]
    fn committed_sizes_follow_j10_5() {
        #[derive(Clone, Copy)]
        struct Sizes;
        impl crate::pcs::WithBackend for Sizes {
            type Output = ();
            fn run<B: Pcs>(self) {
                let (lo, hi) = rows(B::ID);
                for (id, role, lifetime) in [(TRACE, Role::Trace, Lifetime::Proof), (PROGRAM, Role::Program, Lifetime::Preprocessed)] {
                    for n_s in 0..=hi + 9 {
                        let c = n_s.saturating_sub(7).max(lo);
                        match committed_log::<B>(id, role, lifetime, n_s) {
                            Ok(got) => assert!(c <= hi && got == c, "{} {role:?}: n_S = {n_s} gives {got}, not {c}", B::ID),
                            Err(e) => assert!(c > hi && matches!(e, PcsError::NotAdmitted(_)), "{} {role:?}: n_S = {n_s}: {e}", B::ID),
                        }
                    }
                }
            }
        }
        every_backend(Sizes);
        #[cfg(feature = "pcs-akita")]
        {
            use crate::pcs::Akita;
            let akita = |n_s| committed_log::<Akita>(TRACE, Role::Trace, Lifetime::Proof, n_s);
            assert_eq!(akita(20).unwrap(), 18, "raised to Akita's smallest row");
            assert_eq!(akita(30).unwrap(), 23);
            assert!(akita(40).is_err(), "2^33 carriers: above Akita's rows");
            assert_eq!(committed_log::<Akita>(PROGRAM, Role::Program, Lifetime::Preprocessed, 20).unwrap(), 18, "J4m's rows");
        }
    }

    /// J10.1's layout in absorption order (program, trusted advice, trace), each slot at its committed size, G from
    /// J10.2 (w_hi from w_f + 1, U from d_U); the refusals before the transcript (S9, J7.3, S7, J14.4). Every backend.
    #[test]
    fn the_layout_is_program_trusted_trace() {
        #[derive(Clone, Copy)]
        struct Layouts;
        impl crate::pcs::WithBackend for Layouts {
            type Output = ();
            fn run<B: Pcs>(self) {
                let (lo, _) = rows(B::ID);
                let c = |n_s: u32| n_s.saturating_sub(7).max(lo);
                let k = key(ProgramMode::Committed, 12, 16, 64);
                let p = params_of::<B>(12);
                let l = SlotLayout::kind1::<B>(&k, &p, &statement(true, Some(5))).unwrap();
                let ids: Vec<(SlotId, Lifetime, u32)> = l.pcs.slots().iter().map(|s| (s.id, s.lifetime, s.log_carriers)).collect();
                let g = GLayout::kind1(12, NO_TABLE, NO_TABLE, Some(0), Some(5));
                let n_g = g.n_g as u32;
                assert_eq!(
                    ids,
                    [(PROGRAM, Lifetime::Preprocessed, c(12)), (TRUSTED, Lifetime::Trusted, c(9)), (TRACE, Lifetime::Proof, c(n_g))],
                    "{}",
                    B::ID
                );
                assert_eq!((l.n_p, l.n_t, &l.g), (Some(12), Some(9), &g), "logical sizes: n_P, n_T = log2(8 s_T), G");
                // Full program mode, no C_T: the trace alone.
                let l = SlotLayout::kind1::<B>(&key(ProgramMode::Full, 0, 12, 64), &p, &statement(false, None)).unwrap();
                assert_eq!(l.pcs.slots().iter().map(|s| s.id).collect::<Vec<_>>(), [TRACE]);
                assert_eq!((l.n_p, l.n_t), (None, None));
                // C_T with s_T = 0 or not a power of two is refused; so is a parameter set of another backend.
                for s_t in [0, 48] {
                    let refusal = SlotLayout::kind1::<B>(&key(ProgramMode::Full, 0, 12, s_t), &p, &statement(true, None));
                    assert_eq!(refusal.unwrap_err().row, "J7.3");
                }
                for other in [Backend::Akita, Backend::Whir, Backend::Flock].into_iter().filter(|&b| Some(b) != Backend::of(B::ID)) {
                    assert_eq!(SlotLayout::kind1::<B>(&k, &params(12, other), &statement(false, None)).unwrap_err().row, "S9");
                }
                // S7 (J7.2): d_U is none or 3 <= d_U <= log2 s_U (s_U = 4096 here); refused, not a panic or a wrapped
                // shift, below one 64-bit row, above the region, at 70 and at 255 (D_U_NONE's byte); and with s_U = 0.
                for d_u in [3u8, 12] {
                    assert!(SlotLayout::kind1::<B>(&k, &p, &statement(false, Some(d_u))).is_ok(), "d_U = {d_u}");
                }
                for d_u in [0u8, 2, 13, 70, 255] {
                    assert_eq!(SlotLayout::kind1::<B>(&k, &p, &statement(false, Some(d_u))).unwrap_err().row, "S7", "d_U = {d_u}");
                }
                for s_u in [0u64, 48] {
                    let mut no_region = k.clone();
                    no_region.config.max_untrusted_advice_size = s_u;
                    assert_eq!(SlotLayout::kind1::<B>(&no_region, &p, &statement(false, Some(3))).unwrap_err().row, "S7", "s_U = {s_u}");
                    assert!(SlotLayout::kind1::<B>(&no_region, &p, &statement(false, None)).is_ok(), "s_U = {s_u}, no d_U");
                }
                // A trace above the backend's rows (n = 32: 2^33 carriers) is refused before the transcript.
                let refusal = SlotLayout::kind1::<B>(&k, &params_of::<B>(32), &statement(false, None));
                assert_eq!(refusal.unwrap_err().row, "J14.4");
            }
        }
        every_backend(Layouts);
    }

    /// J10.3's known-answer values (`specs/binary-jolt/kat/pcs_layout_kat.py`, independent of this code; placeholder
    /// row digests): one Akita trace slot of 2^25 carriers; three WHIR slots (program 2^22, trusted advice 2^15, the
    /// same trace).
    #[test]
    fn layout_geometry_matches_j10_3_kats() {
        let spec = |id, role, lifetime, log| SlotSpec { id, role, lifetime, log_carriers: log, live_carriers: None };
        let trace = spec(TRACE, Role::Trace, Lifetime::Proof, 25);
        let hex = |d: [u8; 32]| d.iter().map(|b| format!("{b:02x}")).collect::<String>();
        let one = layout_geometry(Backend::Akita, &Layout::new(vec![trace]).unwrap(), &[[0x33; 32]]);
        assert_eq!(hex(one), "6368b166fbc6ec60a914d0d952192bbcd564569604b646c73ee682b13dd61f57");
        let three = Layout::new(vec![
            spec(PROGRAM, Role::Program, Lifetime::Preprocessed, 22),
            spec(TRUSTED, Role::TrustedAdvice, Lifetime::Trusted, 15),
            trace,
        ])
        .unwrap();
        let digest = layout_geometry(Backend::Whir, &three, &[[0x44; 32], [0x55; 32], [0x33; 32]]);
        assert_eq!(hex(digest), "67386ba4f0f0c05b3960c56f9680713188120b77ac8c7c40cc44617d6f534c2d");
        // A slot row digest is the backend's identity of the slot alone: it moves with the row, every backend.
        #[derive(Clone, Copy)]
        struct Rows;
        impl crate::pcs::WithBackend for Rows {
            type Output = ();
            fn run<B: Pcs>(self) {
                let program = |log| SlotSpec { id: PROGRAM, role: Role::Program, lifetime: Lifetime::Preprocessed, log_carriers: log, live_carriers: None };
                assert_ne!(slot_row_digest::<B>(&program(19)).unwrap(), slot_row_digest::<B>(&program(20)).unwrap(), "{}", B::ID);
            }
        }
        every_backend(Rows);
    }

    /// J10.4: the per-slot Mosaic (`mosaic::slot_mosaic`) on the trusted-advice shape (two claims on the whole slot,
    /// n_T = 6, below one carrier) and the program shape (claims on components with suffixes), and a pass-through
    /// claim; v_S = S~(r_S) checked against an independent dense evaluation; the raised PCS claim is true for the
    /// committed carriers (zero above the logical bits); a false claim value or a changed v_S is rejected.
    #[test]
    fn the_per_slot_mosaic_reduces_a_slot_to_one_raised_claim() {
        use crate::mosaic::slot_mosaic::{self, SlotLift};
        use crate::protocol::{jt, zero, K};
        let mle = |bits: &[K], r: &[K]| crate::eq::eq_table(r).iter().zip(bits).fold(zero(), |a, (&e, &b)| a + e * b);
        let rand = |seed: u64, i: u64| K::from_raw(((seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ i.wrapping_mul(0xbf58_476d)) as u128) << 13 | i as u128);
        // A slot above its committed carriers (n_S > 7 + c_S, a layout `committed_log` does not make) has no raised claim.
        assert!(raised_claim(TRUSTED, &[zero(); 13], zero(), 5).is_none());
        assert_eq!(raised_claim(TRUSTED, &[zero(); 12], zero(), 5).map(|c| c.point.len()), Some(12));
        for (n_s, log_carriers) in [(6usize, 0u32), (12, 5), (12, 9)] {
            let bits: Vec<K> = (0..1u64 << n_s).map(|i| K::from_raw(u128::from((i * 0x5bd1e995 >> 7) & 1 == 1))).collect();
            let comp = |vars: usize, base: usize, seed: u64| {
                let point: Vec<K> = (0..vars as u64).map(|i| rand(seed, i)).collect();
                let suffix: Vec<bool> = (0..n_s - vars).map(|i| (base >> i) & 1 == 1).collect();
                let lifted: Vec<K> = point.iter().copied().chain(suffix.iter().map(|&b| K::from_raw(u128::from(b)))).collect();
                SlotLift { point, suffix, value: mle(&bits, &lifted) }
            };
            let lists = [
                vec![comp(n_s, 0, 1), comp(n_s, 0, 2)], // trusted advice: two claims on the whole slot
                vec![comp(n_s - 2, 3, 3), comp(n_s - 1, 0, 4), comp(n_s - 2, 2, 5)], // components with suffixes
                vec![comp(n_s - 2, 1, 7)], // one component with a suffix: reduced, not passed through (review M6)
                vec![comp(n_s, 0, 6)], // one claim on the whole slot: passes through
            ];
            for claims in lists {
                let mut p = jt::prover(b"slot mosaic");
                let (r_s, v_s) = slot_mosaic::prove(&mut p, &bits, &claims).unwrap();
                assert_eq!(v_s, mle(&bits, &r_s), "v_S = S~(r_S)");
                let narg = p.narg().to_vec();
                let mut v = jt::verifier(b"slot mosaic", &narg);
                assert_eq!(slot_mosaic::verify(&mut v, n_s, &claims).unwrap(), (r_s.clone(), v_s));
                assert!(v.finish().is_ok(), "exact EOF");
                assert_eq!(r_s.len(), n_s, "r_S is a point of the whole slot");
                if claims.len() == 1 && claims[0].suffix.is_empty() {
                    assert!(narg.is_empty(), "a pass-through sends nothing");
                } else {
                    assert!(!narg.is_empty(), "only one claim on the whole slot passes through");
                    // A false claim value, or a changed v_S, is rejected.
                    let mut lie = claims.clone();
                    lie[0].value += K::from_raw(1);
                    assert!(slot_mosaic::verify(&mut jt::verifier(b"slot mosaic", &narg), n_s, &lie).is_err());
                    let mut bad = narg.clone();
                    let at = bad.len() - 1;
                    bad[at] ^= 1;
                    assert!(slot_mosaic::verify(&mut jt::verifier(b"slot mosaic", &bad), n_s, &claims).is_err());
                }
                if claims.len() >= 2 {
                    // Two false values whose errors cancel under one α shared by the claims (both + 1, characteristic
                    // 2): rejected, each claim has its own α (J10.4; review M20).
                    let mut lie = claims.clone();
                    lie[0].value += K::from_raw(1);
                    lie[1].value += K::from_raw(1);
                    assert!(slot_mosaic::verify(&mut jt::verifier(b"slot mosaic", &narg), n_s, &lie).is_err(), "cancelling lies");
                }
                // The raised PCS claim is true for the committed carriers: the logical bits, zero above.
                let mut words = vec![0u128; 1 << log_carriers];
                for (i, b) in bits.iter().enumerate() {
                    words[i / 128] |= b.to_raw() << (i % 128);
                }
                let claim = raised_claim(TRUSTED, &r_s, v_s, log_carriers).unwrap();
                assert_eq!(claim.point.len(), 7 + log_carriers as usize);
                assert_eq!(&claim.point[..n_s], &r_s[..], "r_S, then zeros");
                assert!(claim.point[n_s..].iter().all(|&z| z == zero()));
                assert_eq!(crate::pcs::conformance::bit_mle(&words, &claim.point), v_s, "n_S = {n_s}, 2^{log_carriers} carriers");
            }
        }
    }

    /// J1b's review M2-2: a layout the batched form refuses falls back to one opening per slot. Two real backends stand
    /// for the two forms: flock (rows up to 2^31 carriers) for the batched form and Akita (up to 2^32) for the per-slot
    /// form. A small trace opens batched; a trace of 2^32 carriers, above flock's rows, opens per slot on Akita's
    /// singleton row; one above every row is refused with both reasons. With J1b merged, `AkitaGrouped` refuses the
    /// 2^32-carrier traces the same way.
    #[cfg(all(feature = "pcs-akita", feature = "pcs-flock"))]
    #[test]
    fn a_layout_the_batched_form_refuses_opens_per_slot() {
        use crate::pcs::flock::DefaultFlock;
        use crate::pcs::Akita;
        let k = key(ProgramMode::Committed, 12, 16, 64);
        let st = statement(true, None);
        let (small, opening) = SlotLayout::fallback_under::<DefaultFlock, Akita>(&k, &params(12, Backend::Flock), &st).unwrap();
        assert_eq!(opening, Opening::Batched);
        assert_eq!(small, SlotLayout::kind1::<DefaultFlock>(&k, &params(12, Backend::Flock), &st).unwrap());
        // n = 31: the trace needs 2^32 carriers, above flock's rows, on Akita's last row.
        let (large, opening) = SlotLayout::fallback_under::<DefaultFlock, Akita>(&k, &params(31, Backend::Akita), &st).unwrap();
        assert_eq!(opening, Opening::PerSlot);
        assert_eq!(large, SlotLayout::kind1::<Akita>(&k, &params(31, Backend::Akita), &st).unwrap());
        assert_eq!(large.pcs.slots().last().unwrap().log_carriers, 32, "the trace on its own row");
        assert!(Akita::params(&large.pcs).is_ok());
        // n = 32: the trace needs 2^33 carriers, above Akita's rows too.
        let refused = SlotLayout::fallback_under::<DefaultFlock, Akita>(&k, &params(32, Backend::Akita), &st).unwrap_err();
        assert!(refused.row == "J14.4" && refused.why.contains("batched") && refused.why.contains("per slot"), "{refused}");
        // A refusal that is not for want of a row keeps its row: C_T with s_T = 0 is J7.3, not J14.4.
        let no_trusted = key(ProgramMode::Committed, 12, 16, 0);
        assert_eq!(SlotLayout::fallback_under::<DefaultFlock, Akita>(&no_trusted, &params(12, Backend::Akita), &st).unwrap_err().row, "J7.3");
        // The two forms must be one Jolt-mode backend: flock and Akita are not.
        assert_eq!(SlotLayout::kind1_with_fallback::<DefaultFlock, Akita>(&k, &params(12, Backend::Akita), &st).unwrap_err().row, "S9");
    }

    /// J1b's review M2-2, the invalid-witness side: the per-slot form's layout of a class (program 2^19, trusted advice
    /// 2^19, trace 2^21 carriers, `kind1::<Akita>`, which the fallback above returns when the batched form refuses)
    /// rejects invalid witnesses: the suite's openings on it (a false claim value, a moved point, flipped bytes, another
    /// precommitment, a truncated or extended NARG). Slots at 2^19 carriers.
    #[cfg(feature = "pcs-akita")]
    #[test]
    fn the_per_slot_akita_layout_rejects_invalid_witnesses() {
        use crate::pcs::conformance::{self, Keys};
        use crate::pcs::Akita;
        let k = key(ProgramMode::Committed, 26, 16, 1 << 23);
        let layout = SlotLayout::kind1::<Akita>(&k, &params(20, Backend::Akita), &statement(true, None)).unwrap();
        let logs: Vec<(SlotId, u32)> = layout.pcs.slots().iter().map(|s| (s.id, s.log_carriers)).collect();
        assert_eq!(logs, [(PROGRAM, 19), (TRUSTED, 19), (TRACE, 21)]);
        let scratch = std::env::temp_dir().join(format!("binary-jolt-j4m-per-slot-{}", std::process::id()));
        let keys = Keys::<Akita>::new(layout.pcs.clone(), &scratch);
        conformance::openings(&keys);
        let _ = std::fs::remove_dir_all(&scratch);
    }

    /// Round 3 #5: a precommitment is slot-local, under every backend. It is made under its slot alone, so the same
    /// carriers give the same encoding whatever layout later uses it, and it decodes under every layout that holds the
    /// slot (with or without trusted advice, under two trace rows). A per-proof slot, carriers that do not fill the
    /// slot, or a spec above every layout are refused. Slots of 2^19 and 2^20 carriers (every backend's rows; not 2^18).
    #[test]
    fn a_precommitment_is_slot_local() {
        #[derive(Clone, Copy)]
        struct SlotLocal;
        impl crate::pcs::WithBackend for SlotLocal {
            type Output = ();
            fn run<B: Pcs>(self) {
                let spec = SlotSpec { id: PROGRAM, role: Role::Program, lifetime: Lifetime::Preprocessed, log_carriers: 19, live_carriers: None };
                let words: Vec<u128> = (0..1u128 << 19).map(|i| i.wrapping_mul(0x9e37_79b9) + 1).collect();
                let scratch = std::env::temp_dir().join(format!("binary-jolt-j4m-precommit-{}-{}", B::ID, std::process::id()));
                let env = KeyEnv { scratch: &scratch };
                let (_, encoding) = crate::workers::pins::on_the_pool(&["jolt_mode::slots::precommit"], || precommit::<B>(&spec, &words, &env).unwrap());
                assert_eq!(precommit::<B>(&spec, &words, &env).unwrap().1, encoding, "{}: deterministic", B::ID);
                let trusted = SlotSpec { id: TRUSTED, role: Role::TrustedAdvice, lifetime: Lifetime::Trusted, log_carriers: 19, live_carriers: None };
                for (with_trusted, trace_log) in [(false, 19), (false, 20), (true, 19), (true, 20)] {
                    let trace = SlotSpec { id: TRACE, role: Role::Trace, lifetime: Lifetime::Proof, log_carriers: trace_log, live_carriers: None };
                    let slots = if with_trusted { vec![spec, trusted, trace] } else { vec![spec, trace] };
                    let params = B::params(&Layout::new(slots).unwrap()).unwrap();
                    let vk = B::verifier_key(&params, &env).unwrap();
                    let decoded = B::decode(&vk, PROGRAM, &encoding).unwrap();
                    assert_eq!(B::encode(&decoded).unwrap(), encoding, "{}: trusted advice {with_trusted}, trace 2^{trace_log}", B::ID);
                }
                let per_proof = SlotSpec { lifetime: Lifetime::Proof, ..spec };
                assert!(precommit::<B>(&per_proof, &words, &env).is_err(), "a per-proof slot");
                assert!(precommit::<B>(&spec, &words[..words.len() - 1], &env).is_err(), "carriers that do not fill the slot");
                // A spec above every layout is refused before its size is computed (no overflowing shift).
                assert!(precommit::<B>(&SlotSpec { log_carriers: 64, ..spec }, &words, &env).is_err(), "2^64 carriers");
                let _ = std::fs::remove_dir_all(&scratch);
            }
        }
        every_backend(SlotLocal);
    }

    /// Round 3 #5 under Akita (J4m review m1): the precommitment is made under a key of the slot alone, dropped
    /// before the proof's key exists (Akita's handle belongs to the backend of the key that made it); the opening
    /// commits the kept carriers again under the proof's row and checks the bytes. The slot-local bytes decode under
    /// the layout, and the proof with them verifies. Slots of 2^19 carriers.
    /// Another 2^19 key alive in the test process keeps one backend for both keys; `pcs::akita`'s
    /// `a_precommitment_of_another_backend_instance_opens` pins the case with two instances.
    #[cfg(feature = "pcs-akita")]
    #[test]
    fn an_akita_precommitment_opens_after_its_key_is_dropped() {
        use crate::pcs::conformance::{self, Instance, Keys, Lie};
        use crate::pcs::Akita;
        let scratch = std::env::temp_dir().join(format!("binary-jolt-j4m-akita-precommit-{}", std::process::id()));
        let env = KeyEnv { scratch: &scratch };
        let program = SlotSpec { id: PROGRAM, role: Role::Program, lifetime: Lifetime::Preprocessed, log_carriers: 19, live_carriers: None };
        let trace = SlotSpec { id: TRACE, role: Role::Trace, lifetime: Lifetime::Proof, log_carriers: 19, live_carriers: None };
        let words = conformance::carriers(19, 0x4A1);
        let (pre, encoding) = precommit::<Akita>(&program, &words, &env).unwrap();
        let keys = Keys::<Akita>::new(Layout::new(vec![program, trace]).unwrap(), &scratch);
        let c_p = Akita::decode(&keys.vk, PROGRAM, &encoding).unwrap();
        let instance = Instance::<Akita> { words: vec![(PROGRAM, words), (TRACE, conformance::carriers(19, 0x4A2))], pre: vec![(PROGRAM, c_p)] };
        let narg = conformance::prove(&keys, &instance, vec![pre], Lie::None).expect("a proof with a precommitment whose key is gone");
        conformance::verify(&keys, &instance.pre, &narg).expect("verifies");
        let _ = std::fs::remove_dir_all(&scratch);
    }

    /// The precommitted slot's opening is checked against the precommitment the seam absorbed (J4m review m1):
    /// a precommitment C_P of carriers x handed with the prover data of other carriers y is refused by the prover,
    /// before any opening is written. (An earlier slot's opening error at the verifier, mutant M13 of the J4m review,
    /// is `pcs::akita`'s `an_earlier_slots_opening_error_is_returned`.)
    #[cfg(feature = "pcs-akita")]
    #[test]
    fn the_prover_refuses_a_precommitment_of_other_carriers() {
        use crate::pcs::conformance::{self, Instance, Keys, Lie};
        use crate::pcs::Akita;
        let scratch = std::env::temp_dir().join(format!("binary-jolt-j4m-akita-other-{}", std::process::id()));
        let program = SlotSpec { id: PROGRAM, role: Role::Program, lifetime: Lifetime::Preprocessed, log_carriers: 19, live_carriers: None };
        let trace = SlotSpec { id: TRACE, role: Role::Trace, lifetime: Lifetime::Proof, log_carriers: 19, live_carriers: None };
        let keys = Keys::<Akita>::new(Layout::new(vec![program, trace]).unwrap(), &scratch);
        let (x, y) = (conformance::carriers(19, 0x5A1), conformance::carriers(19, 0x5A2));
        let commit = |w: &[u128]| Akita::commit(&keys.pk, SlotInput::new(PROGRAM, Carriers::Borrowed(w))).unwrap();
        let (c_x, _) = commit(&x);
        let (c_y, data_y) = commit(&y);
        let instance = Instance::<Akita> { words: vec![(PROGRAM, y), (TRACE, conformance::carriers(19, 0x5A3))], pre: vec![(PROGRAM, c_y)] };
        let forged = Precommitment { slot: PROGRAM, commitment: c_x, data: data_y };
        let refused = conformance::prove(&keys, &instance, vec![forged], Lie::None).unwrap_err();
        assert!(refused.to_string().contains("do not give the precommitment"), "{refused}");
        let _ = std::fs::remove_dir_all(&scratch);
    }
}
