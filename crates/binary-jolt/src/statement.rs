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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bitz::{Method, Profile};

    #[test]
    fn framing_separates_parts_and_tags() {
        assert_ne!(digest_framed(b"t", &[b"ab", b"c"]), digest_framed(b"t", &[b"a", b"bc"]));
        assert_ne!(digest_framed(b"t", &[b"ab"]), digest_framed(b"u", &[b"ab"]));
        assert_ne!(digest_framed(b"t", &[]), digest_framed(b"t", &[b""]));
        // SHA3-256("") known answer: the default digest hash.
        assert_eq!(digest_bytes(b"")[..4], [0xa7, 0xff, 0xc6, 0xf8]);
    }

    #[test]
    fn every_parameter_changes_the_identity() {
        let c = Circuit::ram20();
        let pcs = PcsIdentity { protocol: [1; 32], geometry: [2; 32], setup: [3; 32] };
        let base = ParameterSet::new(&c, &Circuit::m_table(20), (20, 18, 0), Profile::SHIPPED, AMode::Illegal, pcs).unwrap();
        assert_eq!(base.log_ram_words, 20);
        let id = base.identity();
        let mut variants = vec![
            ParameterSet { n: 21, ..base },
            ParameterSet { log_ram_words: 21, ..base },
            ParameterSet { l: 17, ..base },
            ParameterSet { lp: 19, ..base },
            ParameterSet { bitz: Profile { r1: 16, ..Profile::SHIPPED }, ..base },
            ParameterSet { bitz: Profile { method: Method::Method2, ..Profile::SHIPPED }, ..base },
            ParameterSet { a_mode: AMode::Rv64a, ..base },
            ParameterSet { circuit_manifest: [0; 32], ..base },
        ];
        for i in 0..3 {
            let mut p = pcs;
            [&mut p.protocol, &mut p.geometry, &mut p.setup][i][0] ^= 1;
            variants.push(ParameterSet { pcs: p, ..base });
        }
        for v in variants {
            assert_ne!(v.identity(), id);
        }
    }

    /// A BitZ profile outside the specified ones is a parameter error, not a panic (review M1); the identity names
    /// the RV64IMAC protocol.
    #[test]
    fn unspecified_bitz_profiles_are_parameter_errors() {
        let c = Circuit::ram20();
        let pcs = PcsIdentity { protocol: [1; 32], geometry: [2; 32], setup: [3; 32] };
        let m = Circuit::m_table(20);
        let r1 = |r1: usize| Profile { r1, ..Profile::SHIPPED };
        for bitz in [r1(0), r1(8), r1(11), r1(21), r1(40), r1(usize::MAX), Profile { method: Method::Method2, ..Profile::SHIPPED }] {
            assert!(ParameterSet::new(&c, &m, (20, 18, 0), bitz, AMode::Illegal, pcs).is_err(), "{bitz:?}");
        }
        for r in [12, 15, 17, 20] {
            assert!(ParameterSet::new(&c, &m, (20, 18, 0), r1(r), AMode::Illegal, pcs).is_ok(), "r₁ = {r}");
        }
        assert_eq!(SPEC_VERSION, b"magnetar/rv64imac");
        assert_eq!(crate::protocol::jt::SESSION, jolt_transcript::protocol_tag(b"magnetar/rv64imac/1"));
    }

    /// ROM specialization: the M circuit digest binds the op set, so every op set (the full one,
    /// subsets, none with ℓ = 0) has its own parameter-set identity.
    #[test]
    fn the_op_set_changes_the_parameter_set_identity() {
        let c = Circuit::ram20();
        let pcs = PcsIdentity { protocol: [1; 32], geometry: [2; 32], setup: [3; 32] };
        let id = |ops: u16, l: usize| {
            ParameterSet::new(&c, &Circuit::m_table_for(20, ops), (20, l, 0), Profile::SHIPPED, AMode::Illegal, pcs).unwrap().identity()
        };
        let ids = [id(crate::rom::MOP_ALL, 18), id(0x0009, 18), id(0x0001, 18), id(0x1ff6, 18), id(0x1fff ^ 0x1000, 18), id(0, 18), id(0, 0)];
        for i in 0..ids.len() {
            for j in 0..i {
                assert_ne!(ids[i], ids[j], "{i} {j}");
            }
        }
        assert_eq!(Circuit::m_table(20).manifest_digest, Circuit::m_table_for(20, crate::rom::MOP_ALL).manifest_digest);
        assert_eq!(Circuit::m_table_for(20, 0x0009).m_ops, Some(0x0009));
    }

    #[test]
    fn circuit_manifest_pins_its_artifacts() {
        let dir = concat!(env!("CARGO_MANIFEST_DIR"), "/../../artifacts/protocol/cpu/ram20");
        let read = |n: &str| std::fs::read_to_string(format!("{dir}/{n}")).unwrap();
        let (m, mat, dag, lay) = (read("manifest.json"), read("matrices.json"), read("dag.json"), read("layout.json"));
        let c = Circuit::from_manifest(&m, &mat, &dag, &lay).unwrap();
        assert_eq!(c.manifest_digest, digest_bytes(m.as_bytes()));
        assert_eq!(c.manifest_digest, Circuit::ram20().manifest_digest);
        // A changed artifact, a changed L and an unmanifested parse are all distinct.
        assert!(Circuit::from_manifest(&m, &mat.replacen("\"f2\"", " \"f2\"", 1), &dag, &lay).is_err());
        assert!(Circuit::from_manifest(&m.replace("\"log_ram_words\": 20", "\"log_ram_words\": 21"), &mat, &dag, &lay).is_err());
        assert_ne!(Circuit::parse(&mat, &dag, &lay).manifest_digest, c.manifest_digest);
    }

    #[test]
    fn digests_are_injective_on_their_inputs() {
        let a = public_memory_digest(&[(512, 7)]);
        assert_ne!(a, public_memory_digest(&[(512, 7), (513, 0)]));
        assert_ne!(a, public_memory_digest(&[(512, 8)]));
        assert_ne!(a, public_memory_digest(&[(513, 7)]));
        let rom = Rom::rv64imc(&[0x13]).unwrap();
        let mut other = rom.words().to_vec();
        other[1] = 0x13;
        assert_ne!(program_image_digest(&rom), program_image_digest(&Rom::rv64imc(&other).unwrap()));
        let s = Statement { parameter_set: [1; 32], program_image: [2; 32], public_memory: [3; 32], public_output: 4 };
        assert_eq!(s.encode().len(), 104);
        assert_eq!(&s.encode()[96..], &4u64.to_le_bytes());
    }
}
