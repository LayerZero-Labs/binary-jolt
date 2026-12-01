//! The Jolt-mode statement binding (specs/binary-jolt/jolt.md J4, J13.1): the parameter-set identity
//! with the EEI kind and backend bytes (J4.1), the kind-1 program key digest (J4.2), the 32-byte kind-1 statement
//! digest (J4.3) and the trusted-advice commitment digest (J4.3 item 7). Every digest is
//! `crate::statement::digest_framed` (the tag framed like every part). The RV64IMAC protocol's `crate::statement` is unchanged; kind 0
//! under the Jolt mode is the RV64IMAC protocol's statement with [`JoltParameterSet::identity`] as its parameter-set identity.
//!
//! The verifier computes every field from its own program key, parameter set and statement values, never from the
//! proof, and refuses out-of-range values before the transcript starts (`crate::jolt_mode::params`).

use crate::statement::{digest_framed, PcsIdentity};
use crate::jolt_mode::params::{Backend, ProgramKey, ProgramMode, ProofParams, Refusal};
use crate::jolt_mode::{Kind, SPEC_VERSION};

/// Tags (J4.1-J4.3, J10.3).
pub const TAG_PARAMETER_SET: &[u8] = b"magnetar/jolt/parameter-set";
pub const TAG_PROGRAM_KEY: &[u8] = b"magnetar/jolt/program-key";
pub const TAG_PROGRAM_IMAGE: &[u8] = b"magnetar/jolt/program-image";
pub const TAG_STATEMENT: &[u8] = b"magnetar/jolt/statement";
pub const TAG_TRUSTED_ADVICE: &[u8] = b"magnetar/jolt/trusted-advice";
pub const TAG_PCS_LAYOUT: &[u8] = b"magnetar/jolt/pcs-layout";
pub const TAG_CIRCUIT_MANIFEST: &[u8] = b"magnetar/jolt/circuit-manifest";

/// d_U's encoding when the statement declares no untrusted advice (J4.3 item 8).
pub const D_U_NONE: u8 = 0xFF;

/// The Jolt-mode parameter-set identity's inputs (J4.1, in order).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct JoltParameterSet {
    pub kind: Kind,
    /// n, L, ℓ, ℓ′ and the BitZ profile, the A mode and the backend (items 3-5).
    pub params: ProofParams,
    /// The circuit manifest digest (item 6): kind 0, the RV64IMAC protocol's `circuits_digest`; kind 1, `TAG_CIRCUIT_MANIFEST` over
    /// (kind, L, w_pc, A mode, the parametric description's digest, the instance's CPU manifest digest, the M
    /// circuit's manifest digest), computed by J4k's `CircuitsJ`.
    pub circuit_manifest: [u8; 32],
    /// The PCS identity of the layout (item 7; J10.3): protocol, geometry over every slot, setup.
    pub pcs: PcsIdentity,
}

impl JoltParameterSet {
    /// The 32-byte parameter-set identity (J4.1). Kind 1 admits only A mode 1 (item 4).
    pub fn identity(&self) -> Result<[u8; 32], Refusal> {
        let p = &self.params;
        if self.kind == Kind::Jolt && p.a_mode != 1 {
            return Err(Refusal { row: "J4.1", why: format!("kind 1 admits only A mode 1, not {}", p.a_mode) });
        }
        p.bitz.check().map_err(|_| Refusal { row: "J4.1", why: "unspecified BitZ profile".into() })?;
        Ok(digest_framed(
            TAG_PARAMETER_SET,
            &[
                SPEC_VERSION,
                &[self.kind as u8],
                &(p.n as u64).to_le_bytes(),
                &(p.l_ram as u64).to_le_bytes(),
                &(p.l as u64).to_le_bytes(),
                &(p.lp as u64).to_le_bytes(),
                &p.bitz.encode(),
                &[p.a_mode],
                &[p.backend as u8],
                &self.circuit_manifest,
                &self.pcs.protocol,
                &self.pcs.geometry,
                &self.pcs.setup,
            ],
        ))
    }
}

/// The kind-1 statement's public values (J4.3 items 3-8).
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

/// The kind-0 Jolt-mode statement (J4.3 "Kind 0"): the RV64IMAC protocol's statement (`crate::statement::Statement`: parameter-set
/// identity, program image digest, public memory digest, public output) with the Jolt-mode parameter-set identity of J4.1
/// (EEI kind 0, the backend byte, the RV64IMAC protocol's circuit manifest digest), under the session tag `magnetar/jolt/1`
/// (`crate::protocol::jt::jolt_prover`). The checks are the RV64IMAC protocol's `Statement::new`'s.
///
/// The returned value is the RV64IMAC protocol's `Statement` type, whose own `prover` and `verifier` start the
/// RV64IMAC protocol's session (`magnetar/rv64imac/1`, the statement framed twice): a Jolt-mode kind-0 transcript is
/// `jt::jolt_prover(&statement.encode())` / `jt::jolt_verifier(&statement.encode(), narg)` (J13.1: `magnetar/jolt/1`,
/// framed once), then `pcs::seam::prove_on` / `verify_on`. `backend` must be the byte of the backend whose identity
/// `pcs` is (J10.3): this function cannot check it, the caller's key can.
pub fn kind0_statement(
    public: &crate::frontend::Public,
    pcs: PcsIdentity,
    backend: Backend,
) -> crate::protocol::Result<crate::statement::Statement> {
    use crate::protocol::Error;
    public.rom.admit().map_err(Error::Reject)?;
    if crate::exec::public_memory_words(public.public_memory) > crate::exec::PUBLIC_MEMORY_WORDS {
        return Err(Error::Reject(crate::frontend::PUBLIC_MEMORY_CAP));
    }
    let l_ram = public.circuit.log_ram_words().ok_or(Error::Reject("circuit has no RAM address segment"))?;
    let params = ProofParams {
        n: public.n,
        l_ram: l_ram as u32,
        l: public.l,
        lp: public.lp,
        bitz: public.bitz,
        a_mode: public.rom.a_mode() as u8,
        backend,
    };
    let identity = JoltParameterSet {
        kind: Kind::BinaryJolt,
        params,
        circuit_manifest: crate::statement::circuits_digest(public.circuit, public.mcircuit),
        pcs,
    }
    .identity()
    .map_err(|_| Error::Reject("Jolt-mode parameter-set identity"))?;
    Ok(crate::statement::Statement {
        parameter_set: identity,
        program_image: crate::statement::program_image_digest(public.rom),
        public_memory: crate::statement::public_memory_digest(public.public_memory),
        public_output: public.public_output,
    })
}

/// The full-mode program image digest (J4.2 item 2): `TAG_PROGRAM_IMAGE` over the runtime image's loaded bytes of
/// [`RAM_START`, stack_end) (J5.3), text_start, text_end and `e_entry` (u64 LE each), and the 32-byte J9.2
/// instruction-start digest (J4b1's `table::sweep::Starts::digest`) as the last part.
///
/// [`RAM_START`]: crate::jolt_mode::RAM_START
pub fn program_image_digest(bytes: &[u8], text_start: u64, text_end: u64, entry: u64, starts: &[u8; 32]) -> [u8; 32] {
    digest_framed(
        TAG_PROGRAM_IMAGE,
        &[bytes, &text_start.to_le_bytes(), &text_end.to_le_bytes(), &entry.to_le_bytes(), starts],
    )
}

/// The kind-1 program key digest (J4.2), `TAG_PROGRAM_KEY` over one framed part per field: (1) the mode byte;
/// (2) full mode: the program image digest ([`program_image_digest`], one part); committed mode: C_P's canonical
/// encoding (the backend's own, J10.3: no Jolt-mode backend byte, which the parameter set binds), text_start, text_end,
/// `e_entry` (four parts); (3) program_size and the six raw `MemoryConfig` maxima in J14.1's order (Π3, Π4; seven
/// parts, u64 LE); (4) n_max, one byte; (5) w_f, J_G, R_pool, n_P (u64 LE) and the operation set P (u16 LE).
///
/// 15 parts in full mode, 18 in committed mode (the round-7 framing, spec f3e85b0d1; known answers at 44c6aefa2 from
/// the spec's independent known-answer computation, pinned by `program_key_known_answers`). Refuses a key that
/// [`ProgramKey::check`] refuses.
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
    Ok(digest_framed(TAG_PROGRAM_KEY, &parts))
}

/// C_T's digest: `TAG_TRUSTED_ADVICE` over (the backend byte, the backend's canonical encoding of C_T) (J4.3 item 7).
pub fn trusted_advice_digest(backend: Backend, encoding: &[u8]) -> [u8; 32] {
    digest_framed(TAG_TRUSTED_ADVICE, &[&[backend as u8], encoding])
}

/// The 32-byte kind-1 statement digest the transcript's instance absorbs (J4.3, J13.1 item 1).
pub fn statement_digest(identity: &[u8; 32], key: &[u8; 32], s: &JoltStatement) -> [u8; 32] {
    let flag = s.trusted_advice.is_some() as u8;
    let ct: &[u8] = s.trusted_advice.as_ref().map_or(&[], |d| &d[..]);
    digest_framed(
        TAG_STATEMENT,
        &[identity, key, &s.inputs, s.trimmed_outputs(), &[s.panic as u8], &[flag], ct, &[s.d_u.unwrap_or(D_U_NONE)]],
    )
}
