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
}
