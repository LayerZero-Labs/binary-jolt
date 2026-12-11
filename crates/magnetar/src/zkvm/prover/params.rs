//! The per-program record Π, the program key and the per-proof parameters of Jolt, with their ranges
//! and the refusals before the transcript (specs/nullstar/jolt/J14-generality.md; J4.2; J10.3).
//!
//! The checks here are the ones a verifier makes from its own key, parameter set and statement before the transcript
//! starts; window bounds (L_lo, L_hi) come from `ram::window` and certified rows from `slots`.

use crate::subprotocols::bitz::Profile;
use crate::zkvm::jolt_eei::image::Image;
use crate::zkvm::jolt_eei::layout::{Layout, MemConfig};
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

/// The Jolt backend byte (J10.3). A mapping from J1's [`BackendId`], not its `repr` (which since J7w equals the byte
/// for the three backends).
#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Backend {
    Akita = 0,
    Whir = 1,
    Flock = 2,
}

impl Backend {
    /// The Jolt byte of a J1 backend: Akita (singleton or grouped, told apart by the protocol digest) 0, binary WHIR
    /// 1, flock (binary Ligerito) 2.
    pub fn of(id: BackendId) -> Backend {
        match id {
            BackendId::Akita => Backend::Akita,
            BackendId::BinaryWhir => Backend::Whir,
            BackendId::Ligerito => Backend::Flock,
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
    /// The verifier image (J5.3), with e_entry and the text range.
    pub image: Image,
    /// Original ELF used to derive initial RAM and the decoded instruction starts.
    /// Key generation requires it. Synthetic fixtures can omit it.
    pub elf: Option<ElfBytes>,
    /// `MemoryConfig` with program_size (Π3, Π4).
    pub config: MemConfig,
    /// Jolt's memory layout derived from it (J5.3).
    pub layout: Layout,
    pub mode: ProgramMode,
    /// n_max(Π) (Π5).
    pub n_max: u8,
    /// The ML-DSA lane the program declares for linked mode (specs/nullstar/mldsa.md V12.5), if any: its parameter set
    /// and b; then every proof of the program verifies the 2^b records at the start of its trusted advice.
    pub mldsa: Option<crate::mldsa::lane::Lane>,
}

/// The Jolt program key (J4.2), the verifier's copy of Π and of the table builder's outputs.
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
    /// The ML-DSA lane the program declares (V12.5): its set and b. The program, hence its verifier, requires the lane
    /// on the 2^b records at the start of trusted advice; the rest of T (the messages, V15) is the guest's.
    pub mldsa: Option<crate::mldsa::lane::Lane>,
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
    /// ℓ_g: the single table's general-row prefix, 2^ℓ_g rows of R and C1..C4 (`mtable::L_G_MIN` <= ℓ_g <= ℓ;
    /// `mtable::NO_TABLE` without an M table).
    pub l_g: usize,
    pub bitz: Profile,
    /// The A mode byte; Jolt admits only 1 (J4.1 item 4).
    pub a_mode: u8,
    pub backend: Backend,
    /// The ML-DSA lane (specs/nullstar/mldsa.md V12, V13): its parameter set and batch log b; the proof verifies 2^b
    /// signatures from trusted advice records, or none without the lane. Part of the parameter-set identity, so the
    /// program's verifier fixes it.
    pub mldsa: Option<crate::mldsa::lane::Lane>,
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
    /// of 8: D1, J14.4); n_max >= N_MIN (Π5; its upper bound is the backend's rows); e_entry even and in the text
    /// (Π1; that it starts a live guest row is the table builder's P_entry).
    pub fn check(&self) -> Result<(), Refusal> {
        use crate::zkvm::prover::{FULL_MODE_MAX_W_F, W_F_MAX, W_F_MIN};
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
        if !(self.text_start..self.text_end).contains(&self.entry) || !self.entry.is_multiple_of(2) {
            return Err(refuse("Π1", format!("e_entry {:#x} odd or outside the text", self.entry)));
        }
        if let Some(crate::mldsa::lane::Lane { set, b }) = self.mldsa {
            // V12.5: the lane covers the 2^b records at the start of T (2^b · record size <= s_T), b <= B_MAX, and U
            // holds the 2^b verdict words.
            let b = b as usize;
            let rec = set.record_bytes() as u64;
            if b > set.b_max() {
                return Err(refuse("V12", format!("{set} lane of 2^{b} records above B_MAX = {}", set.b_max())));
            }
            if r.s_t < rec << b {
                return Err(refuse("V12", format!("{set} lane of 2^{b} records of {rec} bytes with s_T = {}", r.s_t)));
            }
            if r.s_u < 8 << b {
                return Err(refuse("V12", format!("{set} lane of 2^{b} records with s_U = {} below 8 · 2^{b} verdict bytes", r.s_u)));
            }
        }
        Ok(())
    }

    /// The ML-DSA lane the program requires (V12.5), `None` without one.
    pub fn mldsa_lane(&self) -> Option<crate::mldsa::lane::Lane> {
        self.mldsa
    }

    /// The per-proof ranges against this key (J14.2 S1-S7): N_MIN <= n <= n_max, L in [L_MIN, L_MAX], A mode 1, the
    /// inputs within s_in = ⌈max_input_size⌉₈ (D1, J14.4), the supplied output bytes within s_out, C_T only with s_T > 0,
    /// d_U none or in [3, log2 s_U].
    pub fn check_proof(&self, p: &ProofParams, s: &crate::zkvm::statement::JoltStatement) -> Result<(), Refusal> {
        use crate::zkvm::prover::{L_MAX, L_MIN};
        if p.n < crate::pcs::N_MIN || p.n > self.n_max as usize {
            return Err(refuse("S1", format!("n = {} outside [{}, n_max = {}]", p.n, crate::pcs::N_MIN, self.n_max)));
        }
        if !(L_MIN..=L_MAX).contains(&p.l_ram) {
            return Err(refuse("S2", format!("L = {} outside [{L_MIN}, {L_MAX}]", p.l_ram)));
        }
        if p.a_mode != 1 {
            return Err(refuse("J4.1", format!("the guest protocol admits only A mode 1, not {}", p.a_mode)));
        }
        let r = RegionSizes::of(&self.config);
        if s.inputs.len() as u64 > r.s_in {
            return Err(refuse("S3", format!("{} input bytes, s_in = ⌈{}⌉₈ = {}", s.inputs.len(), self.config.max_input_size, r.s_in)));
        }
        if s.outputs.len() as u64 > r.s_out {
            return Err(refuse("S4", format!("{} output bytes, s_out = {}", s.outputs.len(), r.s_out)));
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
        let lane = self.mldsa_lane();
        if p.mldsa != lane {
            // V12.5: the program key says whether the lane is required, under which set and for which b (all of T's
            // records); the proof cannot choose.
            return Err(refuse("V12", format!("ML-DSA lane {:?} in the proof, {:?} required by the program", p.mldsa, lane)));
        }
        if let Some(lane) = lane {
            // V12.5: the records come from C_T, and the 2^b verdict words lie within U's 2^d_U bytes.
            let b = lane.b as usize;
            if s.trusted_advice.is_none() {
                return Err(refuse("V12", format!("{} lane without trusted advice in the statement", lane.set)));
            }
            if s.d_u.is_none_or(|d| (d as usize) < b + 3) {
                return Err(refuse("V12", format!("ML-DSA lane of 2^{b} verdicts with d_U = {:?} below b + 3", s.d_u)));
            }
        }
        Ok(())
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    use crate::zkvm::statement::JoltStatement;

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

    fn key() -> ProgramKey {
        ProgramKey {
            mode: ProgramMode::Committed,
            image_digest: None,
            program_commitment: Some(vec![1, 2, 3]),
            text_start: super::super::RAM_START,
            text_end: super::super::RAM_START + 0x26_0000,
            entry: super::super::RAM_START + 0x100,
            config: config(),
            n_max: 30,
            w_f: 21,
            j_g: 1_244_008,
            r_pool: 284_916,
            n_p: 29,
            ops: 0x1fff,
            mldsa: None,
        }
    }

    /// V12.5: the program key carries the declared ML-DSA lane (set, b) (one more framed part of its digest, so a key
    /// without it keeps its digest), and the key refuses a declaration its regions cannot hold.
    #[test]
    fn the_program_key_binds_the_mldsa_lane() {
        use crate::mldsa::lane::{Lane, Set};
        use crate::subprotocols::mtable::NO_TABLE;
        use crate::zkvm::statement::program_key_digest;
        let plain = key();
        let k44 = ProgramKey { mldsa: Some(Lane::new(Set::Mldsa44, 7)), ..key() };
        let k87 = ProgramKey { mldsa: Some(Lane::new(Set::Mldsa87, 6)), ..key() };
        let k87b = ProgramKey { mldsa: Some(Lane::new(Set::Mldsa87, 5)), ..key() };
        let ds = [&plain, &k44, &k87, &k87b].map(|k| program_key_digest(k).unwrap());
        assert!((0..4).all(|i| (0..i).all(|j| ds[i] != ds[j])), "set and b are both bound");
        // s_T = 512 KiB holds 128 ML-DSA-44 records (b = 7) or 64 ML-DSA-87 records (b = 6); fewer leave room for
        // the guest's data (V15).
        assert_eq!(plain.mldsa_lane(), None);
        assert!(k87b.check().is_ok());
        // Regions that cannot hold the declaration: T short of 2^b records, or U short of the 2^b verdict words.
        let big_b = ProgramKey { mldsa: Some(Lane::new(Set::Mldsa87, 7)), ..key() };
        assert_eq!(big_b.check().unwrap_err().row, "V12");
        let small_t = ProgramKey { config: MemConfig { max_trusted_advice_size: 4096, ..config() }, ..k87.clone() };
        assert_eq!(small_t.check().unwrap_err().row, "V12");
        let small_u = ProgramKey { config: MemConfig { max_untrusted_advice_size: 256, ..config() }, ..k44.clone() };
        assert_eq!(small_u.check().unwrap_err().row, "V12");
        // A proof must carry exactly the key's lane.
        let s = JoltStatement { inputs: vec![], outputs: vec![0; 1], panic: false, trusted_advice: Some([1; 32]), d_u: Some(24) };
        let p = |l: Option<Lane>| ProofParams { n: 20, l_ram: 20, l: NO_TABLE, lp: NO_TABLE, l_g: NO_TABLE, bitz: Profile::SHIPPED, a_mode: 1, backend: Backend::Akita, mldsa: l };
        assert!(k87.check_proof(&p(Some(Lane::new(Set::Mldsa87, 6))), &s).is_ok());
        for wrong in [None, Some(Lane::new(Set::Mldsa87, 5)), Some(Lane::new(Set::Mldsa44, 6))] {
            assert_eq!(k87.check_proof(&p(wrong), &s).unwrap_err().row, "V12", "{wrong:?}");
        }
        assert_eq!(plain.check_proof(&p(Some(Lane::new(Set::Mldsa87, 6))), &s).unwrap_err().row, "V12");
        assert_eq!(k87.check_proof(&p(Some(Lane::new(Set::Mldsa87, 6))), &JoltStatement { trusted_advice: None, ..s.clone() }).unwrap_err().row, "V12");
    }

    #[test]
    fn upstream_device_uses_rounded_input_and_advice_capacities() {
        use jolt_common::jolt_device::JoltDevice;
        let mut config = config();
        config.max_input_size = 10;
        config.max_trusted_advice_size = 10;
        config.max_untrusted_advice_size = 10;
        let sizes = RegionSizes::of(&config);
        assert_eq!((sizes.s_in, sizes.s_t, sizes.s_u), (16, 16, 16));
        let upstream = (&config).into();
        let bytes = [0; 17];
        let boundary = &bytes[..16];
        assert!(JoltDevice::try_with_io(&upstream, boundary, boundary, boundary).is_ok());
        for region in 0..3 {
            let mut strings = [boundary; 3];
            strings[region] = &bytes;
            assert!(JoltDevice::try_with_io(&upstream, strings[0], strings[1], strings[2]).is_err());
        }
    }

    #[test]
    fn output_length_is_checked_before_zero_trimming() {
        let key = key(); // One declared byte gives an eight-byte output region.
        let no = crate::subprotocols::mtable::NO_TABLE;
        let params = ProofParams { n: 20, l_ram: 20, l: no, lp: no, l_g: no, bitz: Profile::SHIPPED, a_mode: 1, backend: Backend::Akita, mldsa: None };
        let mut statement = JoltStatement { inputs: vec![], outputs: vec![0; 8], panic: false, trusted_advice: None, d_u: None };
        key.check_proof(&params, &statement).unwrap();
        statement.outputs.push(0);
        assert_eq!(key.check_proof(&params, &statement).unwrap_err().row, "S4");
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
        let no = crate::subprotocols::mtable::NO_TABLE;
        let p = ProofParams { n: 20, l_ram: 20, l: no, lp: no, l_g: no, bitz: Profile::SHIPPED, a_mode: 1, backend: Backend::Akita, mldsa: None };
        let s = JoltStatement { inputs: vec![1; 64], outputs: Vec::new(), panic: false, trusted_advice: None, d_u: None };
        let _ = k.check_proof(&p, &s);
        assert!(crate::zkvm::jolt_eei::layout::Layout::new(&k.config).is_err(), "Jolt's layout refuses the region");
    }
}
