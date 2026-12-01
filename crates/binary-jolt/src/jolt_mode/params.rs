//! The per-program record Π, the program key and the per-proof parameters of kind 1, with their ranges
//! and the refusals before the transcript (specs/binary-jolt/jolt/J14-generality.md; J4.2; J10.3).
//!
//! The checks here are the ones a verifier makes from its own key, parameter set and statement before the transcript
//! starts; window bounds (L_lo, L_hi) are J4a's (`ram::window`) and certified rows J4m's (`slots`).

use crate::bitz::Profile;
use crate::jolt_eei::image::Image;
use crate::jolt_eei::layout::{Layout, MemConfig};
use crate::pcs::BackendId;

/// A typed refusal before the transcript (J14): the J14 row and why. Prover and verifier return it from their own
/// copies of the key and the statement; neither panics.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Refusal {
    /// The J14 row, e.g. "Π4", "S7", or a premise name of J9.2, e.g. "P_entry".
    pub row: &'static str,
    pub why: String,
}

impl std::fmt::Display for Refusal {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "refused ({}): {}", self.row, self.why)
    }
}

impl std::error::Error for Refusal {}

/// The program mode (J9.3; a field of the program key).
#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ProgramMode {
    /// The verifier rebuilds the table (w_f <= 15, image <= 2^13 doublewords).
    Full = 0,
    /// The program slot (O7).
    Committed = 1,
}

/// The Jolt-mode backend byte (J10.3). A mapping from J1's [`BackendId`], not its `repr` (which since J7w equals the byte
/// for the three backends).
#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Backend {
    Akita = 0,
    Whir = 1,
    Flock = 2,
}

impl Backend {
    /// The Jolt-mode byte of a J1 backend: Akita (singleton or grouped, told apart by the protocol digest) 0, binary WHIR
    /// 1, flock (binary Ligerito) 2. Every J1 backend has one; `None` is kept for an id J1 registers before the Jolt mode
    /// admits it.
    pub fn of(id: BackendId) -> Option<Backend> {
        match id {
            BackendId::Akita => Some(Backend::Akita),
            BackendId::BinaryWhir => Some(Backend::Whir),
            BackendId::Ligerito => Some(Backend::Flock),
        }
    }

    /// A byte of the parameter set, refused unless it is 0, 1 or 2 (J14.5).
    pub fn from_byte(b: u8) -> Result<Backend, Refusal> {
        match b {
            0 => Ok(Backend::Akita),
            1 => Ok(Backend::Whir),
            2 => Ok(Backend::Flock),
            _ => Err(Refusal { row: "S9", why: format!("backend byte {b}") }),
        }
    }
}

/// The ELF file a program was read from, shared (not copied) by clones; its `Debug` shows only its length.
#[derive(Clone, PartialEq, Eq)]
pub struct ElfBytes(std::sync::Arc<[u8]>);

impl ElfBytes {
    pub fn new(bytes: Vec<u8>) -> ElfBytes {
        ElfBytes(bytes.into())
    }

    pub fn bytes(&self) -> &[u8] {
        &self.0
    }
}

impl std::fmt::Debug for ElfBytes {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "ElfBytes({} bytes)", self.0.len())
    }
}

/// Π (J14.1): the program as preprocessing sees it.
#[derive(Clone, Debug)]
pub struct ProgramRecord {
    /// The runtime image (J5.3), with e_entry and the text range.
    pub image: Image,
    /// The ELF `image` was parsed from: J9.2's admission source. The instruction-start map sweeps the admission image
    /// (every section at or above `RAM_START`, a later header winning: `decode_elf`'s view), which the runtime image
    /// does not determine (a review fix), and the full-mode key binds that map
    /// (J4.2 item 2). Key generation always sets it (`keygen::program_record`); `None` only for a synthetic test image
    /// whose admission image is its runtime image, and the table builder refuses `None` outside tests (J4b1).
    pub elf: Option<ElfBytes>,
    /// `MemoryConfig` with program_size (Π3, Π4).
    pub config: MemConfig,
    /// Jolt's memory layout derived from it (J5.3).
    pub layout: Layout,
    pub mode: ProgramMode,
    /// n_max(Π) (Π5).
    pub n_max: u8,
}

/// The kind-1 program key (J4.2), the verifier's copy of Π and of the table builder's outputs.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ProgramKey {
    pub mode: ProgramMode,
    /// Full mode: the program image digest (`TAG_PROGRAM_IMAGE`).
    pub image_digest: Option<[u8; 32]>,
    /// Committed mode: the canonical encoding of the program slot's commitment C_P.
    pub program_commitment: Option<Vec<u8>>,
    pub text_start: u64,
    pub text_end: u64,
    pub entry: u64,
    /// program_size and the six `MemoryConfig` fields (J14.1's order).
    pub config: MemConfig,
    pub n_max: u8,
    /// The table builder's outputs (J9.3): w_f, J_G, R_pool, the logical n_P (0 in full mode), the operation set P.
    pub w_f: u32,
    pub j_g: u64,
    pub r_pool: u64,
    pub n_p: u32,
    pub ops: u16,
}

/// The per-proof parameters of the parameter set (J4.1 item 3-5; J14.2 S1, S2, S9).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ProofParams {
    /// T = 2^n cycles.
    pub n: usize,
    /// L: the RAM window has 2^L doublewords.
    pub l_ram: u32,
    /// ℓ and ℓ′ of the M and pair tables (`mtable::NO_TABLE` without one).
    pub l: usize,
    pub lp: usize,
    pub bitz: Profile,
    /// The A mode byte; kind 1 admits only 1 (J4.1 item 4).
    pub a_mode: u8,
    pub backend: Backend,
}

/// ⌈x⌉₈ (J5.3). A maximum within 7 of u64::MAX has no 8-byte rounding in a u64: it gives u64::MAX & !7, which is not a
/// power of two (Π4 refuses it as an advice region) and which Jolt's layout refuses as any region (`Layout::new`), instead
/// of wrapping to 0 (no region: the checks then admitted the key) or panicking in a build with overflow checks.
fn round8(x: u64) -> u64 {
    x.div_ceil(8).checked_mul(8).unwrap_or(u64::MAX & !7)
}

/// The region sizes of J5.3 from a `MemoryConfig`: s_in, s_out, s_T, s_U.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RegionSizes {
    pub s_in: u64,
    pub s_out: u64,
    pub s_t: u64,
    pub s_u: u64,
}

impl RegionSizes {
    pub fn of(c: &MemConfig) -> RegionSizes {
        RegionSizes {
            s_in: round8(c.max_input_size),
            s_out: round8(c.max_output_size),
            s_t: round8(c.max_trusted_advice_size),
            s_u: round8(c.max_untrusted_advice_size),
        }
    }
}

fn refuse(row: &'static str, why: String) -> Refusal {
    Refusal { row, why }
}

impl ProgramKey {
    /// The key's own ranges (J14.1, J14.5): w_f in [W_F_MIN, W_F_MAX]; full mode only up to w_f = 15, with an image
    /// digest, no program commitment and n_P = 0; committed mode with a commitment and n_P; each advice maximum's
    /// 8-rounding s_X = ⌈max⌉₈ is 0 or a power of two (Π4, Jolt's own check; the raw maximum need not be a multiple
    /// of 8: D1, J14.4); n_max >= N_MIN (Π5; its upper bound is the backend's rows, J4m); e_entry even and in the text
    /// (Π1; that it starts a live guest row is the table builder's P_entry).
    pub fn check(&self) -> Result<(), Refusal> {
        use crate::jolt_mode::{FULL_MODE_MAX_W_F, W_F_MAX, W_F_MIN};
        if !(W_F_MIN..=W_F_MAX).contains(&self.w_f) {
            return Err(refuse("Π2", format!("w_f = {} outside [{W_F_MIN}, {W_F_MAX}]", self.w_f)));
        }
        match self.mode {
            ProgramMode::Full => {
                if self.w_f > FULL_MODE_MAX_W_F {
                    return Err(refuse("Π7", format!("full-program mode with w_f = {} > {FULL_MODE_MAX_W_F}", self.w_f)));
                }
                if self.image_digest.is_none() || self.program_commitment.is_some() || self.n_p != 0 {
                    return Err(refuse("Π7", "full-program key with a program commitment or without an image digest".into()));
                }
            }
            ProgramMode::Committed => {
                if self.program_commitment.is_none() || self.image_digest.is_some() || self.n_p == 0 {
                    return Err(refuse("Π7", "committed-program key without its commitment or n_P".into()));
                }
            }
        }
        let r = RegionSizes::of(&self.config);
        for (name, raw, s_x) in [
            ("trusted", self.config.max_trusted_advice_size, r.s_t),
            ("untrusted", self.config.max_untrusted_advice_size, r.s_u),
        ] {
            if s_x != 0 && !s_x.is_power_of_two() {
                return Err(refuse("Π4", format!("max {name} advice size {raw}: ⌈{raw}⌉₈ = {s_x} is not 0 or a power of two")));
            }
        }
        if (self.n_max as usize) < crate::pcs::N_MIN {
            return Err(refuse("Π5", format!("n_max = {} below N_MIN = {}", self.n_max, crate::pcs::N_MIN)));
        }
        if !(self.text_start..self.text_end).contains(&self.entry) || self.entry % 2 != 0 {
            return Err(refuse("Π1", format!("e_entry {:#x} odd or outside the text", self.entry)));
        }
        Ok(())
    }

    /// The per-proof ranges against this key (J14.2 S1-S7): N_MIN <= n <= n_max, L in [L_MIN, L_MAX], A mode 1, the
    /// inputs within s_in = ⌈max_input_size⌉₈ (D1, J14.4), the trimmed outputs within s_out, C_T only with s_T > 0,
    /// d_U none or in [3, log2 s_U].
    pub fn check_proof(&self, p: &ProofParams, s: &crate::statement_jolt::JoltStatement) -> Result<(), Refusal> {
        use crate::jolt_mode::{L_MAX, L_MIN};
        if p.n < crate::pcs::N_MIN || p.n > self.n_max as usize {
            return Err(refuse("S1", format!("n = {} outside [{}, n_max = {}]", p.n, crate::pcs::N_MIN, self.n_max)));
        }
        if !(L_MIN..=L_MAX).contains(&p.l_ram) {
            return Err(refuse("S2", format!("L = {} outside [{L_MIN}, {L_MAX}]", p.l_ram)));
        }
        if p.a_mode != 1 {
            return Err(refuse("J4.1", format!("kind 1 admits only A mode 1, not {}", p.a_mode)));
        }
        let r = RegionSizes::of(&self.config);
        if s.inputs.len() as u64 > r.s_in {
            return Err(refuse("S3", format!("{} input bytes, s_in = ⌈{}⌉₈ = {}", s.inputs.len(), self.config.max_input_size, r.s_in)));
        }
        if s.trimmed_outputs().len() as u64 > r.s_out {
            return Err(refuse("S4", format!("{} output bytes, s_out = {}", s.trimmed_outputs().len(), r.s_out)));
        }
        if s.trusted_advice.is_some() && r.s_t == 0 {
            return Err(refuse("S6", "trusted advice with s_T = 0".into()));
        }
        if let Some(d) = s.d_u {
            let max = if r.s_u == 0 { 0 } else { r.s_u.ilog2() };
            if r.s_u == 0 || !(3..=max).contains(&(d as u32)) {
                return Err(refuse("S7", format!("d_U = {d} outside [3, log2 s_U = {max}]")));
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bitz::Profile;
    use crate::statement_jolt::JoltStatement;

    fn config() -> MemConfig {
        MemConfig {
            max_input_size: 112,
            max_trusted_advice_size: 512 << 10,
            max_untrusted_advice_size: 16 << 20,
            max_output_size: 1,
            stack_size: 8 << 20,
            heap_size: 81 << 20,
            program_size: 2_600_000,
        }
    }

    /// A maximum near u64::MAX: ⌈x⌉₈ wrapped to 0 (a release build: the trusted region vanished and the key passed
    /// Π4) or panicked (overflow checks). Now it is refused as Π4, and `check_proof` returns, with no panic.
    #[test]
    fn maxima_near_u64_max_are_refused_not_wrapped() {
        assert_eq!(round8(u64::MAX), u64::MAX & !7);
        assert_eq!(round8(u64::MAX - 7), u64::MAX & !7);
        assert_eq!(round8(9), 16);
        for field in 0..2 {
            let mut k = key();
            match field {
                0 => k.config.max_trusted_advice_size = u64::MAX,
                _ => k.config.max_untrusted_advice_size = u64::MAX - 3,
            }
            assert_eq!(k.check().unwrap_err().row, "Π4", "field {field}");
        }
        let mut k = key();
        k.config.max_input_size = u64::MAX;
        let p = ProofParams { n: 20, l_ram: 20, l: crate::mtable::NO_TABLE, lp: crate::mtable::NO_TABLE, bitz: Profile::SHIPPED, a_mode: 1, backend: Backend::Akita };
        let s = JoltStatement { inputs: vec![1; 64], outputs: Vec::new(), panic: false, trusted_advice: None, d_u: None };
        let _ = k.check_proof(&p, &s);
        assert!(crate::jolt_eei::layout::Layout::new(&k.config).is_err(), "Jolt's layout refuses the region");
    }

    fn key() -> ProgramKey {
        ProgramKey {
            mode: ProgramMode::Committed,
            image_digest: None,
            program_commitment: Some(vec![1, 2, 3]),
            text_start: RAM_START_FOR_TESTS,
            text_end: RAM_START_FOR_TESTS + 0x26_0000,
            entry: RAM_START_FOR_TESTS + 0x100,
            config: config(),
            n_max: 30,
            w_f: 21,
            j_g: 1_244_008,
            r_pool: 284_916,
            n_p: 29,
            ops: 0x1fff,
        }
    }

    const RAM_START_FOR_TESTS: u64 = crate::jolt_mode::RAM_START;

    fn params() -> ProofParams {
        ProofParams { n: 24, l_ram: 24, l: 18, lp: 0, bitz: Profile::SHIPPED, a_mode: 1, backend: Backend::Akita }
    }

    fn statement() -> JoltStatement {
        JoltStatement { inputs: vec![0; 112], outputs: vec![], panic: false, trusted_advice: Some([1; 32]), d_u: Some(22) }
    }

    #[test]
    fn elf_bytes_are_shared_and_print_short() {
        let e = ElfBytes::new(vec![0x7f, b'E', b'L', b'F', 0, 0]);
        let c = e.clone();
        assert_eq!(c.bytes().as_ptr(), e.bytes().as_ptr(), "a clone shares the bytes");
        assert_eq!(format!("{e:?}"), "ElfBytes(6 bytes)");
    }

    #[test]
    fn backend_bytes() {
        assert_eq!(Backend::of(BackendId::Akita), Some(Backend::Akita));
        assert_eq!(Backend::of(BackendId::BinaryWhir), Some(Backend::Whir));
        assert_eq!(Backend::of(BackendId::Ligerito), Some(Backend::Flock));
        for b in 0..=255u8 {
            match Backend::from_byte(b) {
                Ok(be) => assert_eq!(be as u8, b),
                Err(r) => assert!(b > 2 && r.row == "S9"),
            }
        }
    }

    #[test]
    fn honest_key_and_proof_pass() {
        let k = key();
        k.check().unwrap();
        k.check_proof(&params(), &statement()).unwrap();
        // Outputs within s_out = 8 (max_output_size 1 rounds up, J14 S4), trailing zeros free.
        let s = JoltStatement { outputs: vec![9; 8], ..statement() };
        k.check_proof(&params(), &s).unwrap();
        k.check_proof(&params(), &JoltStatement { outputs: vec![9, 0, 0, 0, 0, 0, 0, 0, 0, 0], ..statement() }).unwrap();
    }

    #[test]
    fn key_refusals() {
        let refused = |k: ProgramKey, row: &str| assert_eq!(k.check().unwrap_err().row, row, "{k:?}");
        refused(ProgramKey { w_f: 7, ..key() }, "Π2");
        refused(ProgramKey { w_f: 30, ..key() }, "Π2");
        refused(ProgramKey { mode: ProgramMode::Full, ..key() }, "Π7");
        refused(ProgramKey { mode: ProgramMode::Full, w_f: 15, program_commitment: None, image_digest: Some([0; 32]), n_p: 1, ..key() }, "Π7");
        refused(ProgramKey { program_commitment: None, ..key() }, "Π7");
        refused(ProgramKey { n_p: 0, ..key() }, "Π7");
        refused(ProgramKey { config: MemConfig { max_untrusted_advice_size: 17, ..config() }, ..key() }, "Π4");
        refused(ProgramKey { config: MemConfig { max_trusted_advice_size: 24, ..config() }, ..key() }, "Π4");
        refused(ProgramKey { config: MemConfig { max_trusted_advice_size: 23, ..config() }, ..key() }, "Π4");
        refused(ProgramKey { n_max: 16, ..key() }, "Π5");
        refused(ProgramKey { entry: key().entry + 1, ..key() }, "Π1");
        refused(ProgramKey { entry: key().text_end, ..key() }, "Π1");
        let full = ProgramKey { mode: ProgramMode::Full, w_f: 15, program_commitment: None, image_digest: Some([0; 32]), n_p: 0, ..key() };
        full.check().unwrap();
    }

    /// D1 (J14.4's rounded maxima): the bounds are the 8-roundings s_X = ⌈max⌉₈, not the raw maxima. At
    /// max_input_size = 10 (s_in = 16) inputs of 9, 10 and 16 bytes are accepted and 17 refused; an advice maximum of 4
    /// bytes (s_X = 8) is admitted, as are 1 and 8 (s_X = 8), and 9 (s_X = 16), with d_U up to log2 s_U.
    #[test]
    fn d1_rounded_maxima() {
        let (p, s) = (params(), statement());
        let k = ProgramKey { config: MemConfig { max_input_size: 10, ..config() }, ..key() };
        for len in [9, 10, 16] {
            k.check_proof(&p, &JoltStatement { inputs: vec![1; len], ..s.clone() }).unwrap();
        }
        assert_eq!(k.check_proof(&p, &JoltStatement { inputs: vec![1; 17], ..s.clone() }).unwrap_err().row, "S3");
        for raw in [1, 4, 8, 9, 16] {
            for c in [
                MemConfig { max_untrusted_advice_size: raw, ..config() },
                MemConfig { max_trusted_advice_size: raw, ..config() },
            ] {
                ProgramKey { config: c, ..key() }.check().unwrap();
            }
        }
        let four = ProgramKey { config: MemConfig { max_untrusted_advice_size: 4, ..config() }, ..key() };
        assert_eq!(RegionSizes::of(&four.config).s_u, 8);
        four.check_proof(&p, &JoltStatement { d_u: Some(3), ..s.clone() }).unwrap();
        assert_eq!(four.check_proof(&p, &JoltStatement { d_u: Some(4), ..s }).unwrap_err().row, "S7");
    }

    #[test]
    fn proof_refusals() {
        let (k, p, s) = (key(), params(), statement());
        let refused = |p: ProofParams, s: JoltStatement, row: &str| assert_eq!(k.check_proof(&p, &s).unwrap_err().row, row);
        refused(ProofParams { n: 16, ..p }, s.clone(), "S1");
        refused(ProofParams { n: 31, ..p }, s.clone(), "S1");
        refused(ProofParams { l_ram: 16, ..p }, s.clone(), "S2");
        refused(ProofParams { l_ram: 33, ..p }, s.clone(), "S2");
        refused(ProofParams { a_mode: 0, ..p }, s.clone(), "J4.1");
        refused(p, JoltStatement { inputs: vec![0; 113], ..s.clone() }, "S3");
        refused(p, JoltStatement { outputs: vec![9; 9], ..s.clone() }, "S4");
        refused(p, JoltStatement { d_u: Some(2), ..s.clone() }, "S7");
        refused(p, JoltStatement { d_u: Some(25), ..s.clone() }, "S7");
        let no_advice = ProgramKey { config: MemConfig { max_trusted_advice_size: 0, max_untrusted_advice_size: 0, ..config() }, ..k.clone() };
        assert_eq!(no_advice.check_proof(&p, &s).unwrap_err().row, "S6");
        let s_no_t = JoltStatement { trusted_advice: None, ..s.clone() };
        assert_eq!(no_advice.check_proof(&p, &s_no_t).unwrap_err().row, "S7");
        no_advice.check_proof(&p, &JoltStatement { d_u: None, ..s_no_t }).unwrap();
        // d_U at both ends of its range (s_U = 16 MiB: log2 = 24).
        k.check_proof(&p, &JoltStatement { d_u: Some(3), ..s.clone() }).unwrap();
        k.check_proof(&p, &JoltStatement { d_u: Some(24), ..s }).unwrap();
    }
}
