//! The Jolt statement binding (specs/nullstar/jolt.md J4, J13.1): the parameter-set identity
//! with the EEI identifier and backend bytes (J4.1), the Jolt program key digest (J4.2), the 32-byte Jolt statement
//! digest (J4.3) and the trusted-advice commitment digest (J4.3 item 7). Every digest is
//! [`digest_framed`] (the tag framed like every part).
//!
//! The verifier computes every field from its own program key, parameter set and statement values, never from the
//! proof, and refuses out-of-range values before the transcript starts (`crate::zkvm::prover::params`).

use crate::zkvm::prover::params::{ProgramKey, ProgramMode, ProofParams, Refusal};
use crate::zkvm::prover::{JOLT_EEI_ID, SPEC_VERSION};
use sha3::Digest;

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

/// Tags (J4.1-J4.3, J10.3).
pub const TAG_PARAMETER_SET: &[u8] = b"magnetar/jolt/parameter-set";
pub const TAG_PROGRAM_KEY: &[u8] = b"magnetar/jolt/program-key";
pub const TAG_PROGRAM_IMAGE: &[u8] = b"magnetar/jolt/program-image/v2";
pub const TAG_STATEMENT: &[u8] = b"magnetar/jolt/statement";
pub const TAG_TRUSTED_ADVICE: &[u8] = b"magnetar/jolt/trusted-advice";
pub const TAG_PCS_LAYOUT: &[u8] = b"magnetar/jolt/pcs-layout";
pub const TAG_CIRCUIT_MANIFEST: &[u8] = b"magnetar/jolt/circuit-manifest";
/// The parameter-set part of the ML-DSA lane (followed by its batch log b).
pub const TAG_MLDSA_LANE: &[u8] = b"magnetar/jolt/mldsa-lane";

/// d_U's encoding when the statement declares no untrusted advice (J4.3 item 8).
pub const D_U_NONE: u8 = 0xFF;

/// The Jolt parameter-set identity's inputs (J4.1, in order).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct JoltParameterSet {
    /// n, L, ℓ, ℓ′, ℓ_g and the BitZ profile, the A mode and the backend (items 3-5).
    pub params: ProofParams,
    /// The circuit manifest digest (item 6): `TAG_CIRCUIT_MANIFEST` over
    /// (kind, L, w_pc, A mode, the parametric description's digest, the instance's CPU manifest digest, the M
    /// circuit's manifest digest), computed by `CircuitsJ`.
    pub circuit_manifest: [u8; 32],
    /// The PCS identity of the layout (item 7; J10.3): protocol, geometry over every slot, setup.
    pub pcs: PcsIdentity,
}

impl JoltParameterSet {
    /// The 32-byte parameter-set identity (J4.1). Jolt admits only A mode 1 (item 4).
    pub fn identity(&self) -> Result<[u8; 32], Refusal> {
        let p = &self.params;
        if p.a_mode != 1 {
            return Err(Refusal { row: "J4.1", why: format!("the guest protocol admits only A mode 1, not {}", p.a_mode) });
        }
        p.bitz.check().map_err(|_| Refusal { row: "J4.1", why: "unspecified BitZ profile".into() })?;
        // The ML-DSA lane (specs/nullstar/mldsa.md V12.5): one more part, (TAG_MLDSA_LANE ‖ set ‖ b), only with the
        // lane, so the identity of a parameter set without it is unchanged.
        let mldsa: Vec<u8> = p.mldsa.map_or(Vec::new(), |l| [TAG_MLDSA_LANE, &l.digest_bytes()[..]].concat());
        let fixed: [&[u8]; 14] = [
            SPEC_VERSION,
            &[JOLT_EEI_ID],
            &(p.n as u64).to_le_bytes(),
            &(p.l_ram as u64).to_le_bytes(),
            &(p.l as u64).to_le_bytes(),
            &(p.lp as u64).to_le_bytes(),
            &(p.l_g as u64).to_le_bytes(),
            &p.bitz.encode(),
            &[p.a_mode],
            &[p.backend as u8],
            &self.circuit_manifest,
            &self.pcs.protocol,
            &self.pcs.geometry,
            &self.pcs.setup,
        ];
        let mut parts = fixed.to_vec();
        if p.mldsa.is_some() {
            parts.push(&mldsa);
        }
        Ok(digest_framed(TAG_PARAMETER_SET, &parts))
    }
}

/// The Jolt statement's public values (J4.3 items 3-8).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct JoltStatement {
    pub inputs: Vec<u8>,
    /// The output bytes; the digest trims trailing zero bytes (J4.3 item 4).
    pub outputs: Vec<u8>,
    /// The panic bit p.
    pub panic: bool,
    /// C_T's digest (J4.3 item 7) when the statement carries trusted advice.
    pub trusted_advice: Option<[u8; 32]>,
    /// d_U, log2 of the declared untrusted-advice length in bytes; `None` is [`D_U_NONE`].
    pub d_u: Option<u8>,
}

impl JoltStatement {
    /// The output bytes as the digest binds them: trailing zero bytes removed (Jolt's verifier normalizes them the
    /// same way).
    pub fn trimmed_outputs(&self) -> &[u8] {
        let end = self.outputs.iter().rposition(|&b| b != 0).map_or(0, |i| i + 1);
        &self.outputs[..end]
    }
}

/// The full-mode program image digest (J4.2 item 2): `TAG_PROGRAM_IMAGE` over the verifier image's loaded bytes of
/// [`RAM_START`, stack_end) (J5.3), text_start, text_end and `e_entry` (u64 LE each), and the 32-byte J9.2
/// instruction-start digest (`table::sweep::Starts::digest`) as the last part.
///
/// [`RAM_START`]: crate::zkvm::prover::RAM_START
pub fn program_image_digest(bytes: &[u8], text_start: u64, text_end: u64, entry: u64, starts: &[u8; 32]) -> [u8; 32] {
    digest_framed(
        TAG_PROGRAM_IMAGE,
        &[bytes, &text_start.to_le_bytes(), &text_end.to_le_bytes(), &entry.to_le_bytes(), starts],
    )
}

/// The Jolt program key digest (J4.2), `TAG_PROGRAM_KEY` over one framed part per field: (1) the mode byte;
/// (2) full mode: the program image digest ([`program_image_digest`], one part); committed mode: C_P's canonical
/// encoding (the backend's own, J10.3: no Jolt backend byte, which the parameter set binds), text_start, text_end,
/// `e_entry` (four parts); (3) program_size and the six raw `MemoryConfig` maxima in J14.1's order (Π3, Π4; seven
/// parts, u64 LE); (4) n_max, one byte; (5) w_f, J_G, R_pool, n_P (u64 LE) and the operation set P (u16 LE).
///
/// 15 parts in full mode, 18 in committed mode (the round-7 framing, spec f3e85b0d1; known answers at 44c6aefa2 from
/// the spec's independent known-answer computation, pinned by `program_key_known_answers`); (6) only for a program
/// that declares the ML-DSA lane (specs/nullstar/mldsa.md V12.5), one more part `TAG_MLDSA_LANE` ‖ set id ‖ b, so
/// every other key keeps its digest. Refuses a key that [`ProgramKey::check`] refuses.
pub fn program_key_digest(key: &ProgramKey) -> Result<[u8; 32], Refusal> {
    key.check()?;
    let (le, c) = (u64::to_le_bytes, &key.config);
    let (mode, ts, te, entry) = ([key.mode as u8], le(key.text_start), le(key.text_end), le(key.entry));
    let config = [
        c.program_size,
        c.max_input_size,
        c.max_output_size,
        c.max_trusted_advice_size,
        c.max_untrusted_advice_size,
        c.stack_size,
        c.heap_size,
    ]
    .map(le);
    let table = [u64::from(key.w_f), key.j_g, key.r_pool, u64::from(key.n_p)].map(le);
    let (n_max, ops) = ([key.n_max], key.ops.to_le_bytes());
    let mut parts: Vec<&[u8]> = vec![&mode];
    match (key.mode, &key.image_digest, &key.program_commitment) {
        (ProgramMode::Full, Some(d), None) => parts.push(d),
        (ProgramMode::Committed, None, Some(cp)) => parts.extend([cp.as_slice(), &ts, &te, &entry]),
        _ => unreachable!("ProgramKey::check admits one image binding per mode"),
    }
    parts.extend(config.iter().map(|x| x.as_slice()));
    parts.push(&n_max);
    parts.extend(table.iter().map(|x| x.as_slice()));
    parts.push(&ops);
    let mldsa: Vec<u8> = key.mldsa.map(|l| [TAG_MLDSA_LANE, &l.digest_bytes()[..]].concat()).unwrap_or_default();
    if key.mldsa.is_some() {
        parts.push(&mldsa);
    }
    Ok(digest_framed(TAG_PROGRAM_KEY, &parts))
}

/// C_T's digest: `TAG_TRUSTED_ADVICE` over (the backend byte, the backend's canonical encoding of C_T) (J4.3 item 7).
pub fn trusted_advice_digest(backend_byte: u8, encoding: &[u8]) -> [u8; 32] {
    digest_framed(TAG_TRUSTED_ADVICE, &[&[backend_byte], encoding])
}

/// The 32-byte Jolt statement digest the transcript's instance absorbs (J4.3, J13.1 item 1).
pub fn statement_digest(identity: &[u8; 32], key: &[u8; 32], s: &JoltStatement) -> [u8; 32] {
    let flag = s.trusted_advice.is_some() as u8;
    let ct: &[u8] = s.trusted_advice.as_ref().map_or(&[], |d| &d[..]);
    let d_u = [s.d_u.unwrap_or(D_U_NONE)];
    let fixed: [&[u8]; 8] = [identity, key, &s.inputs, s.trimmed_outputs(), &[s.panic as u8], &[flag], ct, &d_u];
    digest_framed(TAG_STATEMENT, &fixed)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::zkvm::prover::params::Backend;

    fn hex(b: &[u8]) -> String {
        b.iter().map(|x| format!("{x:02x}")).collect()
    }

    /// J4.1's known answer (`specs/nullstar/kat/identity_kat.json`): the parameter-set identity of (Jolt, n = 24,
    /// L = 24, ℓ = 20, ℓ′ = 0, ℓ_g = 6, r₁ = 17 Round1, A mode 1, Akita, the circuit manifest of P = 0x1FFF at
    /// (L, w_pc) = (24, 22)) with placeholder PCS digests 0x44/0x55/0x66 × 32; ℓ_g is its own part, so another ℓ_g
    /// (the full table, ℓ_g = ℓ) is another identity.
    #[test]
    fn the_parameter_set_identity_is_the_known_answer() {
        let manifest = "b986737233c340fa77b679354d20465bc7a73f1b5adb67684814432962c9142e";
        let mut circuit_manifest = [0u8; 32];
        for (i, out) in circuit_manifest.iter_mut().enumerate() {
            *out = u8::from_str_radix(&manifest[2 * i..2 * i + 2], 16).unwrap();
        }
        let params = ProofParams {
            n: 24,
            l_ram: 24,
            l: 20,
            lp: crate::subprotocols::mtable::NO_TABLE,
            l_g: 6,
            bitz: crate::subprotocols::bitz::Profile::SHIPPED,
            a_mode: 1,
            backend: Backend::Akita,
            mldsa: None,
        };
        let pcs = PcsIdentity { protocol: [0x44; 32], geometry: [0x55; 32], setup: [0x66; 32] };
        let set = JoltParameterSet { params, circuit_manifest, pcs };
        assert_eq!(hex(&set.identity().unwrap()), "2116fc5f4a33f60ad6df6a6d85155f1aacdaff3d6b47a593519a7844dcd35709");
        let full = JoltParameterSet { params: ProofParams { l_g: 20, ..params }, ..set.clone() };
        assert_ne!(full.identity().unwrap(), set.identity().unwrap(), "ℓ_g is bound");
    }
}
