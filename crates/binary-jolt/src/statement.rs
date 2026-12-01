//! Digest framing and PCS identity used by the Jolt statement.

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
