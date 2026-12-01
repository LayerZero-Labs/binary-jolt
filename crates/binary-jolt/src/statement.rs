//! Statement binding (README 8 items 1–5; T79 F1/R2): what the transcript absorbs before the PCS
//! commitment and the first challenge. The definitions are in the binding map.
//!
//! The transcript starts from the jolt-transcript instance: the 32-byte session tag
//! `magnetar/rv64imac/1` (item 1; rv64m.md M12, bitz.md M12′, the RV64IMAC protocol), then the statement framed as a byte string. The statement is the
//! fixed-width [`Statement::encode`]: the parameter-set identity (item 2), the program image
//! digest (3), the public initial memory digest (4) and the public output as u64 LE (5). The PCS
//! commitment (item 6) follows as the first message; [`crate::pcs`] owns it.
//!
//! The verifier computes every field from its own [`Public`] and PCS identity, never from the
//! proof. Every digest is jolt-transcript's digest hash (SHA3-256 by default) of a domain tag
//! followed by byte strings, each framed as a u64 LE length and its bytes.

use crate::circuit::Circuit;
use crate::frontend::{Public, Schedule};
use crate::protocol::{jt, Error, Result};
use crate::rom::{AMode, Rom};
use sha3::Digest;

/// Spec version string of the parameter-set identity (README 2, rv64m.md M12; bitz.md M12′ changes stage 5b's transcript
/// and adds BitZ's profile; the RV64IMAC protocol gives the same image the RV64IMAC meaning: IALIGN = 16 and the halfword table).
pub const SPEC_VERSION: &[u8] = b"magnetar/rv64imac";
const SHARED_CYCLES_VERSION: &[u8] = b"magnetar/rv64imac/shared-cycles";

const PARAMETER_SET_TAG: &[u8] = b"magnetar/rv64imac/parameter-set";
// The digests below keep their M-extension tags: their inputs and encodings are unchanged, and the parameter-set identity
// (with SPEC_VERSION) and the session tag name the version. The program image digest is that of the 2^14 words for
// both tables; SPEC_VERSION gives it its RV64IMAC (halfword) meaning.
const PROGRAM_IMAGE_TAG: &[u8] = b"magnetar/rv64m/program-image";
const PUBLIC_MEMORY_TAG: &[u8] = b"magnetar/rv64m/public-memory";
const CIRCUITS_TAG: &[u8] = b"magnetar/rv64m/circuit-manifests";

/// The digest hash of `bytes`.
pub fn digest_bytes(bytes: &[u8]) -> [u8; 32] {
    jolt_transcript::DigestHasher::digest(bytes).into()
}

/// The digest of `tag` followed by `parts`, each framed as a u64 LE length and its bytes.
pub fn digest_framed(tag: &[u8], parts: &[&[u8]]) -> [u8; 32] {
    let mut hasher = jolt_transcript::DigestHasher::new();
    for part in std::iter::once(tag).chain(parts.iter().copied()) {
        hasher.update((part.len() as u64).to_le_bytes());
        hasher.update(part);
    }
    hasher.finalize().into()
}

/// The PCS part of the parameter-set identity. The PCS layer computes it ([`crate::pcs`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PcsIdentity {
    /// The PCS protocol: Akita's protocol name, proof-stream tag and root challenge mode.
    pub protocol: [u8; 32],
    /// The committed geometry: one binary group, its carriers, word width (the base protocol: 1), columns,
    /// geometry label (`wide-c-v1`) and pinned schedule row and grinding plan.
    pub geometry: [u8; 32],
    /// The public-matrix seed: Akita's own setup-seed digest of the registered seed.
    pub setup: [u8; 32],
}

/// The parameter set of README 2 as amended by rv64m.md M12, bitz.md M12′, M16 and rv64imac.md C8: (spec version, n, L, ℓ, ℓ′,
/// BitZ profile, A mode, circuit manifest digest (CPU and M circuits), PCS identity).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ParameterSet {
    pub n: usize,
    pub log_ram_words: usize,
    pub l: usize,
    /// ℓ′: the pair table's 2^ℓ′ slots (bitz.md M16), `mtable::NO_TABLE` (0) without one.
    pub lp: usize,
    /// BitZ's r₁ and method in the M product stage (bitz.md M9′).
    pub bitz: crate::bitz::Profile,
    /// The A mode of the code table (rv64imac.md C8): one byte after the BitZ profile.
    pub a_mode: AMode,
    pub circuit_manifest: [u8; 32],
    pub pcs: PcsIdentity,
}

/// The circuit manifest digest of the parameter set: both manifests (CPU, M table), framed.
pub fn circuits_digest(circuit: &Circuit, mcircuit: &Circuit) -> [u8; 32] {
    digest_framed(CIRCUITS_TAG, &[&circuit.manifest_digest, &mcircuit.manifest_digest])
}

impl ParameterSet {
    /// The parameter set of the circuits at T = 2^n with 2^l M rows, 2^lp pair-table slots (`lp` = 0: none),
    /// BitZ profile `bitz` (an error unless the profile is a specified one) and A mode `a_mode`. Like n and ℓ, ℓ′ is
    /// not range-checked here: every protocol path rejects an inadmissible one first (`pcs::log_carriers_with`,
    /// `Public::check`). Both A modes are admitted (`Rom::admit`).
    pub fn new(
        circuit: &Circuit,
        mcircuit: &Circuit,
        (n, l, lp): (usize, usize, usize),
        bitz: crate::bitz::Profile,
        a_mode: AMode,
        pcs: PcsIdentity,
    ) -> Result<Self> {
        let log_ram_words = circuit.log_ram_words().ok_or(Error::Reject("circuit has no RAM address segment"))?;
        bitz.check()?;
        Ok(ParameterSet { n, log_ram_words, l, lp, bitz, a_mode, circuit_manifest: circuits_digest(circuit, mcircuit), pcs })
    }

    /// The 32-byte parameter-set identity (README 8 item 2).
    pub fn identity(&self) -> [u8; 32] {
        self.identity_with_schedule(Schedule::Separate)
    }

    /// The parameter-set identity under the specified raw RV64IMAC proof schedule.
    pub fn identity_with_schedule(&self, schedule: Schedule) -> [u8; 32] {
        let version = match schedule {
            Schedule::Separate => SPEC_VERSION,
            Schedule::SharedCycles => SHARED_CYCLES_VERSION,
        };
        digest_framed(
            PARAMETER_SET_TAG,
            &[
                version,
                &(self.n as u64).to_le_bytes(),
                &(self.log_ram_words as u64).to_le_bytes(),
                &(self.l as u64).to_le_bytes(),
                &(self.lp as u64).to_le_bytes(),
                &self.bitz.encode(),
                &[self.a_mode as u8],
                &self.circuit_manifest,
                &self.pcs.protocol,
                &self.pcs.geometry,
                &self.pcs.setup,
            ],
        )
    }
}

/// The program image digest (README 8 item 3): the 2^14 code-image words, u32 LE, from which
/// `Rom::rv64imac` derives every ROM row.
pub fn program_image_digest(rom: &Rom) -> [u8; 32] {
    let bytes: Vec<u8> = rom.words().iter().flat_map(|w| w.to_le_bytes()).collect();
    digest_framed(PROGRAM_IMAGE_TAG, &[&bytes])
}

/// The public initial memory digest (README 8 item 4): the (word index, value) list the RAM
/// Twist verifier evaluates M0 from, in its order, each pair as two u64 LE words.
pub fn public_memory_digest(memory: &[(u64, u64)]) -> [u8; 32] {
    let bytes: Vec<u8> = memory.iter().flat_map(|&(k, v)| [k.to_le_bytes(), v.to_le_bytes()]).flatten().collect();
    digest_framed(PUBLIC_MEMORY_TAG, &[&bytes])
}

/// README 8 items 2–5, as the jolt-transcript instance statement.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Statement {
    pub parameter_set: [u8; 32],
    pub program_image: [u8; 32],
    pub public_memory: [u8; 32],
    pub public_output: u64,
}

impl Statement {
    pub const ENCODED_LEN: usize = 3 * 32 + 8;

    /// The statement of the frontend instance `public` under the PCS identity `pcs`, computed
    /// from exactly the values the frontend verifier checks.
    pub fn new(public: &Public, pcs: PcsIdentity) -> Result<Self> {
        Self::new_with_schedule(public, pcs, Schedule::Separate)
    }

    /// Bind the verifier-chosen proof schedule to the parameter-set identity.
    pub fn new_with_schedule(public: &Public, pcs: PcsIdentity, schedule: Schedule) -> Result<Self> {
        schedule.check(public)?;
        public.rom.admit().map_err(Error::Reject)?;
        if crate::exec::public_memory_words(public.public_memory) > crate::exec::PUBLIC_MEMORY_WORDS {
            return Err(Error::Reject(crate::frontend::PUBLIC_MEMORY_CAP));
        }
        let parameters =
            ParameterSet::new(public.circuit, public.mcircuit, (public.n, public.l, public.lp), public.bitz, public.rom.a_mode(), pcs)?;
        Ok(Statement {
            parameter_set: parameters.identity_with_schedule(schedule),
            program_image: program_image_digest(public.rom),
            public_memory: public_memory_digest(public.public_memory),
            public_output: public.public_output,
        })
    }

    /// Items 2–5 in order; every field has a fixed width.
    pub fn encode(&self) -> [u8; Self::ENCODED_LEN] {
        let mut out = [0u8; Self::ENCODED_LEN];
        out[..32].copy_from_slice(&self.parameter_set);
        out[32..64].copy_from_slice(&self.program_image);
        out[64..96].copy_from_slice(&self.public_memory);
        out[96..].copy_from_slice(&self.public_output.to_le_bytes());
        out
    }

    /// A prover transcript that has absorbed items 1–5.
    pub fn prover(&self) -> jt::P<jt::ProverState> {
        jt::prover(&self.encode())
    }

    /// A verifier transcript over `narg` that has absorbed items 1–5.
    pub fn verifier<'a>(&self, narg: &'a [u8]) -> jt::V<jt::VerifierState<'a>> {
        jt::verifier(&self.encode(), narg)
    }
}
