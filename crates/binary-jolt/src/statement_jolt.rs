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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bitz::{Method, Profile};

    fn hex(d: &[u8]) -> String {
        d.iter().map(|b| format!("{b:02x}")).collect()
    }

    /// J4.3's known-answer values, from the independent script `specs/binary-jolt/kat/statement_kat.py`
    /// (`statement_kat.json`).
    #[test]
    fn statement_known_answers() {
        let ct = trusted_advice_digest(Backend::Akita, &[0xaa, 0xbb, 0xcc, 0xdd]);
        assert_eq!(hex(&ct), "554c1236f154195340a29aacdda14b5b29bc8369d85ed93d5c2f4d3b81dffaae");
        let (identity, key) = ([0x11; 32], [0x22; 32]);
        let mut s = JoltStatement {
            inputs: vec![1, 2, 3],
            outputs: vec![7, 0, 0],
            panic: false,
            trusted_advice: Some(ct),
            d_u: Some(3),
        };
        assert_eq!(hex(&statement_digest(&identity, &key, &s)), "89f3a4f8afd2dee1f013c18576adb746605688583f0f7c7cfe4058441a15b03d");
        s.panic = true;
        s.trusted_advice = None;
        s.d_u = None;
        assert_eq!(hex(&statement_digest(&identity, &key, &s)), "10b0095f95198aa55b997d1dfd04f4ee765d64d792b9f2e4d818040c0623cf1d");
    }

    #[test]
    fn every_statement_part_changes_the_digest() {
        let (identity, key) = ([0x11; 32], [0x22; 32]);
        let base = JoltStatement { inputs: vec![1, 2, 3], outputs: vec![7], panic: false, trusted_advice: Some([9; 32]), d_u: Some(3) };
        let d = statement_digest(&identity, &key, &base);
        assert_ne!(statement_digest(&[0x12; 32], &key, &base), d);
        assert_ne!(statement_digest(&identity, &[0x23; 32], &base), d);
        let variants = [
            JoltStatement { inputs: vec![1, 2], ..base.clone() },
            JoltStatement { inputs: vec![1, 2, 3, 0], ..base.clone() },
            JoltStatement { outputs: vec![8], ..base.clone() },
            JoltStatement { panic: true, ..base.clone() },
            JoltStatement { trusted_advice: Some([8; 32]), ..base.clone() },
            JoltStatement { trusted_advice: None, ..base.clone() },
            JoltStatement { d_u: Some(4), ..base.clone() },
            JoltStatement { d_u: None, ..base.clone() },
        ];
        for v in variants {
            assert_ne!(statement_digest(&identity, &key, &v), d, "{v:?}");
        }
        // Trailing zero output bytes carry nothing (J4.3 item 4); input bytes are not trimmed.
        assert_eq!(statement_digest(&identity, &key, &JoltStatement { outputs: vec![7, 0, 0, 0], ..base.clone() }), d);
        assert_eq!(JoltStatement { outputs: vec![0, 0], ..base }.trimmed_outputs(), &[] as &[u8]);
    }

    fn base_params() -> JoltParameterSet {
        JoltParameterSet {
            kind: Kind::Jolt,
            params: ProofParams { n: 24, l_ram: 24, l: 18, lp: 0, bitz: Profile::SHIPPED, a_mode: 1, backend: Backend::Akita },
            circuit_manifest: [5; 32],
            pcs: PcsIdentity { protocol: [1; 32], geometry: [2; 32], setup: [3; 32] },
        }
    }

    #[test]
    fn every_parameter_changes_the_identity() {
        let base = base_params();
        let id = base.identity().unwrap();
        let p = base.params;
        let mut variants = vec![
            JoltParameterSet { kind: Kind::BinaryJolt, ..base.clone() },
            JoltParameterSet { params: ProofParams { n: 25, ..p }, ..base.clone() },
            JoltParameterSet { params: ProofParams { l_ram: 25, ..p }, ..base.clone() },
            JoltParameterSet { params: ProofParams { l: 17, ..p }, ..base.clone() },
            JoltParameterSet { params: ProofParams { lp: 19, ..p }, ..base.clone() },
            JoltParameterSet { params: ProofParams { bitz: Profile { r1: 16, ..Profile::SHIPPED }, ..p }, ..base.clone() },
            JoltParameterSet { params: ProofParams { backend: Backend::Whir, ..p }, ..base.clone() },
            JoltParameterSet { params: ProofParams { backend: Backend::Flock, ..p }, ..base.clone() },
            JoltParameterSet { circuit_manifest: [6; 32], ..base.clone() },
        ];
        for i in 0..3 {
            let mut pcs = base.pcs;
            [&mut pcs.protocol, &mut pcs.geometry, &mut pcs.setup][i][0] ^= 1;
            variants.push(JoltParameterSet { pcs, ..base.clone() });
        }
        for v in variants {
            assert_ne!(v.identity().unwrap(), id, "{v:?}");
        }
        // Kind 0 admits A mode 0 (RV64IMC), and its identity differs from A mode 1's.
        let k0 = JoltParameterSet { kind: Kind::BinaryJolt, ..base.clone() };
        let k0a0 = JoltParameterSet { params: ProofParams { a_mode: 0, ..p }, ..k0.clone() };
        assert_ne!(k0a0.identity().unwrap(), k0.identity().unwrap());
    }

    #[test]
    fn identity_refusals() {
        let base = base_params();
        let p = base.params;
        assert!(JoltParameterSet { params: ProofParams { a_mode: 0, ..p }, ..base.clone() }.identity().is_err());
        let bad_bitz = Profile { method: Method::Method2, ..Profile::SHIPPED };
        assert!(JoltParameterSet { params: ProofParams { bitz: bad_bitz, ..p }, ..base }.identity().is_err());
    }

    /// C_T's digest (J4.3 item 7) for every backend byte and three encodings (empty, J4.3's aabbccdd, 512 bytes), the
    /// values computed independently (Python `hashlib.sha3_256` with J4's framing). J4c's
    /// `jolt_mode::advice::trusted_digest(backend as u8, ..)` is the same function and pins the
    /// aabbccdd value for byte 0; when J4s is rebased onto a main with J4c, `trusted_advice_digest` calls it (one
    /// definition) and `c_t_vectors` checks both.
    #[test]
    fn trusted_advice_digest_vectors() {
        c_t_vectors(|b, enc| trusted_advice_digest(Backend::from_byte(b).unwrap(), enc));
    }

    fn c_t_vectors(f: impl Fn(u8, &[u8]) -> [u8; 32]) {
        let long: Vec<u8> = (0..512).map(|i| i as u8).collect();
        let encodings: [&[u8]; 3] = [&[], &[0xaa, 0xbb, 0xcc, 0xdd], &long];
        let expected = [
            [
                "02aa70bf01d10d87392b0a10a00cd878e283b0423773ed847e7360648c338f4b",
                "554c1236f154195340a29aacdda14b5b29bc8369d85ed93d5c2f4d3b81dffaae",
                "c596cd6494dad34c80bcaee779cc610d68b3339a43f9f8a4e4a7054a42f232c9",
            ],
            [
                "9e800c1f845cd1c6bde47a68dd09e881c2d6bff0d9ecfc36c3647b65efd4ea22",
                "239596c8c7146a40a5d0d77d584a55f8091ecfa273e85e75c2eca22f0d01a617",
                "aef363cb1e2682880325763f0a638b70bb17a5cd00da7589b90a7fc0819460d6",
            ],
            [
                "1f4aa80b0d1ca87cb8bbd11993fef86ca01ea02494e0b4bd4aae560839d95735",
                "1ed249e68c8d9ca0943958999b09b189e48bc691031822a81d09a4086c6ce3f2",
                "cc091140af9d38ad1df11e55b640d244ab0b9c1523cdb8664237ec45a1cd87d2",
            ],
        ];
        for (b, row) in expected.iter().enumerate() {
            for (enc, want) in encodings.iter().zip(row) {
                assert_eq!(hex(&f(b as u8, enc)), *want, "backend {b}, {} bytes", enc.len());
            }
        }
    }

    /// J4.1's known answer (`identity_kat.json` at spec fcb4648ea, J4k 3c78c7464 after the store retag): kind 1,
    /// n = 24, L = 24, ℓ = 20, ℓ′ = 0, the shipped BitZ profile (r₁ = 17, Round1), A mode 1, Akita, the generator's circuit manifest for
    /// (L, w_pc) = (24, 22) with the full operation set, and the placeholder PCS digests 0x44/0x55/0x66 × 32.
    #[test]
    fn parameter_set_known_answer() {
        let mut cm = [0u8; 32];
        for (i, b) in cm.iter_mut().enumerate() {
            let h = "f170cff9b1093d4d20d768a388a250d4faace5101f34ca1f2a5d0994f225245b";
            *b = u8::from_str_radix(&h[2 * i..2 * i + 2], 16).unwrap();
        }
        let p = JoltParameterSet {
            kind: Kind::Jolt,
            params: ProofParams { n: 24, l_ram: 24, l: 20, lp: 0, bitz: Profile::SHIPPED, a_mode: 1, backend: Backend::Akita },
            circuit_manifest: cm,
            pcs: PcsIdentity { protocol: [0x44; 32], geometry: [0x55; 32], setup: [0x66; 32] },
        };
        assert_eq!(hex(&p.identity().unwrap()), "976ed27802ad0591cf6737f5dc36dc29be1870265f04e19e314461f80d28473a");
    }

    /// J4.2's known answers (`identity_kat.json` at spec 44c6aefa2): a 12-byte text at `RAM_START` with starts at
    /// guest slots 0, 2, 3, 5 (J_G = 6), loaded bytes 13000000 0100 13000000 0100 aabbccdd, MemoryConfig (100, 4, 0, 8, 4096, 2^20), n_max 26,
    /// w_f 8, R_pool 0; full mode (n_P 0, P 0) and committed mode (C_P aabbccdd, n_P 29, P 0x1fff).
    #[test]
    fn program_key_known_answers() {
        use crate::jolt_eei::layout::MemConfig;
        use crate::jolt_mode::RAM_START;
        let ranges: Vec<u8> = [1, RAM_START, RAM_START + 12].iter().flat_map(|x| x.to_le_bytes()).collect();
        let starts = digest_framed(b"magnetar/jolt/instruction-starts", &[&ranges, &[0b10_1101]]);
        assert_eq!(hex(&starts), "823661a5e268c5babca7743129bb7e4913ff7177ee1b0cfa0781aee1a5340946");
        // addi at offsets 0 and 6, c.nop at 4 and 10, then 4 non-text bytes (program_size 16).
        let bytes = [0x13, 0, 0, 0, 1, 0, 0x13, 0, 0, 0, 1, 0, 0xaa, 0xbb, 0xcc, 0xdd];
        let image = program_image_digest(&bytes, RAM_START, RAM_START + 12, RAM_START, &starts);
        assert_eq!(hex(&image), "c939020841bdd342739d7fb2031e55bcf3ea96a9f48624e241c580cbcca5a28d");
        let config = MemConfig {
            max_input_size: 100,
            max_output_size: 4,
            max_trusted_advice_size: 0,
            max_untrusted_advice_size: 8,
            stack_size: 4096,
            heap_size: 1 << 20,
            program_size: 16,
        };
        let full = ProgramKey {
            mode: ProgramMode::Full,
            image_digest: Some(image),
            program_commitment: None,
            text_start: RAM_START,
            text_end: RAM_START + 12,
            entry: RAM_START,
            config,
            n_max: 26,
            w_f: 8,
            j_g: 6,
            r_pool: 0,
            n_p: 0,
            ops: 0,
        };
        assert_eq!(hex(&program_key_digest(&full).unwrap()), "f2cf3ace77223820f8982d57b68e1bec1f90e37ab4afae066ecda3edeb231dd8");
        let committed = ProgramKey {
            mode: ProgramMode::Committed,
            image_digest: None,
            program_commitment: Some(vec![0xaa, 0xbb, 0xcc, 0xdd]),
            n_p: 29,
            ops: 0x1fff,
            ..full.clone()
        };
        assert_eq!(
            hex(&program_key_digest(&committed).unwrap()),
            "ad5570d7cfa28d8b97d28174e5643bdd6eba08e426bfd144c918e00d0983e9b8"
        );

        // Every field of either key changes its digest; in full mode the text addresses enter through the image
        // digest, whose every input changes it.
        let mut fulls = vec![
            ProgramKey { image_digest: Some([0; 32]), ..full.clone() },
            ProgramKey { n_max: 27, ..full.clone() },
            ProgramKey { w_f: 9, ..full.clone() },
            ProgramKey { j_g: 7, ..full.clone() },
            ProgramKey { r_pool: 1, ..full.clone() },
            ProgramKey { ops: 1, ..full.clone() },
        ];
        let mut committeds = vec![
            ProgramKey { program_commitment: Some(vec![0xaa, 0xbb, 0xcc]), ..committed.clone() },
            ProgramKey { text_start: RAM_START - 2, ..committed.clone() },
            ProgramKey { text_end: RAM_START + 14, ..committed.clone() },
            ProgramKey { entry: RAM_START + 4, ..committed.clone() },
            ProgramKey { n_p: 30, ..committed.clone() },
        ];
        for i in 0..7 {
            let mut c = config;
            let field = [
                &mut c.program_size,
                &mut c.max_input_size,
                &mut c.max_output_size,
                &mut c.max_trusted_advice_size,
                &mut c.max_untrusted_advice_size,
                &mut c.stack_size,
                &mut c.heap_size,
            ];
            *field[i] = if (3..5).contains(&i) { 16 } else { *field[i] + 8 };
            fulls.push(ProgramKey { config: c, ..full.clone() });
            committeds.push(ProgramKey { config: c, ..committed.clone() });
        }
        for (base, keys) in [(&full, fulls), (&committed, committeds)] {
            let d = program_key_digest(base).unwrap();
            for k in keys {
                assert_ne!(program_key_digest(&k).unwrap(), d, "{k:?}");
            }
        }
        let other = [1u8; 32];
        for d in [
            program_image_digest(&bytes[..15], RAM_START, RAM_START + 12, RAM_START, &starts),
            program_image_digest(&bytes, RAM_START + 2, RAM_START + 12, RAM_START, &starts),
            program_image_digest(&bytes, RAM_START, RAM_START + 14, RAM_START, &starts),
            program_image_digest(&bytes, RAM_START, RAM_START + 12, RAM_START + 2, &starts),
            program_image_digest(&bytes, RAM_START, RAM_START + 12, RAM_START, &other),
        ] {
            assert_ne!(d, image);
        }
        // The mode byte separates the two encodings, and a key the range checks refuse has no digest.
        assert!(program_key_digest(&ProgramKey { program_commitment: Some(vec![1]), ..full.clone() }).is_err());
        assert!(program_key_digest(&ProgramKey { entry: RAM_START + 1, ..committed }).is_err());
    }

    /// J16's transcript vector through the first challenge (kind 1): the instance is `magnetar/jolt/1` and the
    /// 32-byte statement digest of the first J4.3 known answer, framed once (J13.1 item 1); prover and verifier draw
    /// the same first challenge. The value is independent: a Python model of J13.1 (Keccak-f[1600] duplex,
    /// rate 136, the jolt-transcript session id; its double-framed variant gives this code's former 0036b314…).
    #[test]
    fn transcript_vector_through_the_first_challenge() {
        use crate::protocol::{jt, ProverTr, VerifierTr};
        let ct = trusted_advice_digest(Backend::Akita, &[0xaa, 0xbb, 0xcc, 0xdd]);
        let s = JoltStatement { inputs: vec![1, 2, 3], outputs: vec![7, 0, 0], panic: false, trusted_advice: Some(ct), d_u: Some(3) };
        let digest = statement_digest(&[0x11; 32], &[0x22; 32], &s);
        let mut p = jt::jolt_prover(&digest);
        let c = p.challenge();
        let mut v = jt::jolt_verifier(&digest, &[]);
        assert_eq!(VerifierTr::challenge(&mut v), c);
        assert_eq!(format!("{:032x}", c.to_raw()), TRANSCRIPT_VECTOR);
        // The RV64IMAC session gives another challenge for the same bytes.
        assert_ne!(jt::prover(&digest).challenge(), c);
    }

    /// The first challenge, pinned by `transcript_vector_through_the_first_challenge`.
    const TRANSCRIPT_VECTOR: &str = "2213a5643afa2c93d034b91060338a0c";

    /// A review finding at the instance level: every public part of a kind-1 statement and every field of
    /// the parameter set (the backend byte, the kind, n, L, ℓ, ℓ′, the BitZ profile, the A mode, the circuit manifest
    /// and each PCS digest) changes the transcript's first challenge.
    #[test]
    fn the_instance_binds_the_backend_and_every_public() {
        use crate::protocol::{jt, ProverTr};
        let base_p = base_params();
        let base_s = JoltStatement { inputs: vec![1, 2, 3], outputs: vec![7], panic: false, trusted_advice: Some([9; 32]), d_u: Some(3) };
        let first = |p: &JoltParameterSet, s: &JoltStatement, key: [u8; 32]| {
            jt::jolt_prover(&statement_digest(&p.identity().unwrap(), &key, s)).challenge()
        };
        let c0 = first(&base_p, &base_s, [0x22; 32]);
        let pp = base_p.params;
        let with = |q: ProofParams| JoltParameterSet { params: q, ..base_p.clone() };
        let mut params = vec![
            with(ProofParams { backend: Backend::Whir, ..pp }),
            with(ProofParams { backend: Backend::Flock, ..pp }),
            JoltParameterSet { kind: Kind::BinaryJolt, ..base_p.clone() },
            with(ProofParams { n: pp.n + 1, ..pp }),
            with(ProofParams { l_ram: pp.l_ram + 1, ..pp }),
            with(ProofParams { l: pp.l + 1, ..pp }),
            with(ProofParams { lp: pp.lp + 9, ..pp }),
            with(ProofParams { bitz: Profile { r1: 18, ..pp.bitz }, ..pp }),
            JoltParameterSet { circuit_manifest: [6; 32], ..base_p.clone() },
        ];
        for i in 0..3 {
            let mut pcs = base_p.pcs;
            [&mut pcs.protocol, &mut pcs.geometry, &mut pcs.setup][i][31] ^= 0x80;
            params.push(JoltParameterSet { pcs, ..base_p.clone() });
        }
        for p in params {
            assert_ne!(first(&p, &base_s, [0x22; 32]), c0, "{p:?}");
        }
        // The A mode (kind 1 admits only mode 1, so under kind 0).
        let k0 = JoltParameterSet { kind: Kind::BinaryJolt, ..base_p.clone() };
        let k0_mode0 = JoltParameterSet { params: ProofParams { a_mode: 0, ..pp }, ..k0.clone() };
        assert_ne!(first(&k0_mode0, &base_s, [0x22; 32]), first(&k0, &base_s, [0x22; 32]), "A mode");
        let statements = [
            JoltStatement { inputs: vec![1, 2, 4], ..base_s.clone() },
            JoltStatement { outputs: vec![8], ..base_s.clone() },
            JoltStatement { panic: true, ..base_s.clone() },
            JoltStatement { trusted_advice: Some([8; 32]), ..base_s.clone() },
            JoltStatement { trusted_advice: None, ..base_s.clone() },
            JoltStatement { d_u: Some(4), ..base_s.clone() },
        ];
        for s in statements {
            assert_ne!(first(&base_p, &s, [0x22; 32]), c0, "{s:?}");
        }
        assert_ne!(first(&base_p, &base_s, [0x23; 32]), c0, "program key");
    }

    /// Kind 0 under the Jolt mode: the RV64IMAC protocol's statement with the Jolt-mode identity; it differs from the RV64IMAC protocol's statement only in the
    /// parameter-set identity, and the backend byte changes that identity.
    #[test]
    fn kind0_statement_is_rv64imac_with_the_jolt_mode_identity() {
        let f = crate::testkit::fixture(10, 1);
        let pm = crate::twist::ram::public_memory(&crate::exec::Init::eei(&[0; 128], &[0; 128], &[]).unwrap());
        let public = f.public(&pm);
        let pcs = PcsIdentity { protocol: [1; 32], geometry: [2; 32], setup: [3; 32] };
        let rv64imac = crate::statement::Statement::new(&public, pcs).unwrap();
        let k0 = kind0_statement(&public, pcs, Backend::Akita).unwrap();
        assert_ne!(k0.parameter_set, rv64imac.parameter_set);
        assert_eq!((k0.program_image, k0.public_memory, k0.public_output), (rv64imac.program_image, rv64imac.public_memory, rv64imac.public_output));
        assert_eq!(k0.encode().len(), crate::statement::Statement::ENCODED_LEN);
        assert_ne!(kind0_statement(&public, pcs, Backend::Whir).unwrap().parameter_set, k0.parameter_set);
    }

    /// The Jolt mode's identity is not the RV64IMAC protocol's: the version string and the tag differ, and the RV64IMAC protocol's statement keeps its own.
    #[test]
    fn jolt_mode_is_a_new_version() {
        assert_eq!(SPEC_VERSION, b"magnetar/jolt");
        assert_eq!(crate::statement::SPEC_VERSION, b"magnetar/rv64imac");
        assert_eq!(crate::protocol::jt::JOLT_SESSION, jolt_transcript::protocol_tag(crate::jolt_mode::SEPARATOR));
        assert_ne!(crate::protocol::jt::JOLT_SESSION, crate::protocol::jt::SESSION);
    }
}
