//! Advice in M0 (specs/binary-jolt/jolt/J7-advice.md; J4.3 items 6-8; J10.1, J10.4; J14 S6, S7, Π4):
//! the untrusted string as G's component U at the declared length 2^d_U bytes (J7.2), the trusted string in its own
//! slot (J7.3), their M0 terms and claims, and the refusals of J7.4.
//!
//! Jolt's two advice regions (J5.3, J7.1) are aligned blocks of the RAM window: region X holds s_X = 8·2^α_X bytes at
//! the window indices k with k[α_X..L) = pre_X, the larger region first (trusted first on a tie). Their initial words
//! enter RAM Twist's M0 (J6.2) as two [`M0Term`]s:
//!
//! - [`UntrustedTerm`], AdU (J7.2): the component U of G at the prover's declared length D = 2^d_U bytes,
//!   AdU_ν(r_k) = eq(r_k[α_U..L), pre_U) · Π_{i = d_U − 3}^{α_U − 1} (1 + r_{k,i}) · Ũ(ν ‖ r_k[0..d_U − 3)),
//!   zero at the region's words from D/8 on (the product), as Jolt's device reads 0 past a shorter string; its value
//!   at each value point is a Mosaic claim on [`Component::U`];
//! - [`TrustedTerm`], AdT (J7.3): the trusted slot (slot 1, lifetime Trusted, committed ahead by the advice provider),
//!   AdT_ν(r_k) = eq(r_k[α_T..L), pre_T) · T̃(ν ‖ r_k[0..α_T)) over the slot's logical n_T = α_T + 6 variables; its
//!   value at each value point is a claim on [`SlotPoly::TrustedAdvice`], which the slot's Mosaic reduces to the slot's
//!   PCS claim at [`raised_point`] (J10.4).
//!
//! Absent advice adds nothing: d_U = none (byte 0xFF, J4.3 item 8) or no C_T (J4.3 items 6-7) means no term, no value
//! and no claim, and the region reads 0.
//!
//! The advice maxima are rounded up to a multiple of 8, as Jolt's SDK and verifier round them:
//! a region holds s_X = ⌈max_X⌉₈ bytes and a string may fill it.
//!
//! Refusals before the transcript (J7.4, J14), each a typed [`AdviceError`] (a [`Refusal`] with its J14 row): a
//! configuration Jolt's `MemoryLayout` refuses (Π4); d_U outside {none} ∪ [3, log2 s_U] (S7); C_T with s_T = 0, a C_T
//! the statement does not name, or one that does not decode as the parameter set's trusted slot (S6, [`accept_trusted`]);
//! a string longer than its region. The honest prover's own errors: an untrusted string longer than the declared D, a
//! trusted string without C_T.
//!
//! Bit order (J7.1): advice bytes are little-endian within a doubleword, and bit o ∈ {0,1}^6 of word j is bit
//! 8·byte + bit of the doubleword; a polynomial's variables are o first, then j, low first. In the trusted slot, bit o
//! of word j is the slot's bit o + 64 j: bit (o + 64 j) mod 128 of carrier ⌊j/2⌋ (J1's carrier order).

use super::params::Refusal;
use super::ram::m0::M0Term;
use super::types::{Claims, SlotClaim, SlotClaims, SlotPoly};
use crate::columns::Component;
use crate::eq::eq_table;
use crate::jolt_eei::layout::{Layout, MemConfig};
use crate::pcs::{Lifetime, Pcs, PcsKey, Role, SlotId, SlotSpec};
use crate::protocol::{one, zero, Claim, Error, Poly, Result, K};
use crate::statement::digest_framed;
use crate::twist::{eq_int, WordFold};
use rayon::prelude::*;
use std::fmt;

/// The trusted-advice slot's id (J10.1: program 2, trusted advice 1, trace 0): J4m's `slots::TRUSTED`.
pub const TRUSTED_SLOT: SlotId = super::slots::TRUSTED;
/// d_U's byte when there is no untrusted string (J4.3 item 8).
pub const NO_UNTRUSTED: u8 = 0xFF;
/// The tag of C_T's digest in the statement (J4.3 item 7; `crate::statement_jolt::TAG_TRUSTED_ADVICE`).
pub const TRUSTED_ADVICE_TAG: &[u8] = b"magnetar/jolt/trusted-advice";
/// The smallest declared length: one doubleword (J7.2).
pub const MIN_D_U: u8 = 3;
/// Bit variables of a doubleword.
const WORD_VARS: usize = 6;
/// Bit variables of a 128-bit carrier.
const CARRIER_VARS: usize = 7;

/// Which advice string.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AdviceKind {
    Trusted,
    Untrusted,
}

/// Every advice refusal (prover and verifier, before the transcript) and the prover's typed errors.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum AdviceError {
    /// Π4: Jolt's own `MemoryLayout` refusal, or a region that is not an aligned block of the I/O region.
    Layout(String),
    /// S2: a region outside the window of 2^L doublewords (or L above 63).
    Window { l: u32 },
    /// S7: d_U is neither none nor in [3, log2 s_U].
    DeclaredLength { byte: u8, s_u: u64 },
    /// J7.4: a string longer than its region, refused before the transcript (Jolt's `create_emulator` refuses it).
    TooLong { kind: AdviceKind, len: u64, capacity: u64 },
    /// J7.4: the untrusted string is longer than the declared D = 2^d_U bytes (the prover's typed error).
    LongerThanDeclared { len: u64, declared: u64 },
    /// S6: trusted advice (a C_T, a trusted slot or a trusted string) with s_T = 0.
    TrustedWithoutRegion,
    /// S6: the statement's C_T and the caller's disagree in presence, or the prover has a trusted string without C_T.
    TrustedPresence,
    /// S6: C_T's digest differs from the statement's (J4.3 item 7, J13.1 item 2).
    TrustedDigest,
    /// J10.1: the layout's trusted slot is missing, extra, or cannot hold the logical slice.
    TrustedSlot(String),
    /// J10.3: C_T does not decode under the parameter set's backend and slot.
    Backend(String),
}

impl AdviceError {
    /// The J14 row of the refusal: Π4 (the layout), S2 (the window), S6 (C_T and the trusted string, whose bound is
    /// the trusted region), S7 (d_U and the untrusted string, whose bound is the untrusted region or D), J14.5's n_T row
    /// (the layout's trusted slot).
    pub fn row(&self) -> &'static str {
        match self {
            AdviceError::Layout(_) => "Π4",
            AdviceError::Window { .. } => "S2",
            AdviceError::DeclaredLength { .. } | AdviceError::LongerThanDeclared { .. } => "S7",
            AdviceError::TooLong { kind: AdviceKind::Untrusted, .. } => "S7",
            AdviceError::TooLong { kind: AdviceKind::Trusted, .. } => "S6",
            AdviceError::TrustedWithoutRegion | AdviceError::TrustedPresence | AdviceError::TrustedDigest => "S6",
            AdviceError::Backend(_) => "S6",
            AdviceError::TrustedSlot(_) => "J14.5 n_T",
        }
    }
}

impl fmt::Display for AdviceError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            AdviceError::Layout(e) => write!(f, "advice layout: {e}"),
            AdviceError::Window { l } => write!(f, "an advice region outside the window of 2^{l} doublewords"),
            AdviceError::DeclaredLength { byte, s_u } => write!(f, "d_U = {byte} is neither none nor in [3, log2 {s_u}]"),
            AdviceError::TooLong { kind, len, capacity } => write!(f, "{kind:?} advice of {len} bytes, capacity {capacity}"),
            AdviceError::LongerThanDeclared { len, declared } => {
                write!(f, "untrusted advice of {len} bytes, declared length {declared}")
            }
            AdviceError::TrustedWithoutRegion => f.write_str("trusted advice with s_T = 0"),
            AdviceError::TrustedPresence => f.write_str("C_T's presence disagrees between the statement and its caller"),
            AdviceError::TrustedDigest => f.write_str("C_T's digest differs from the statement's"),
            AdviceError::TrustedSlot(e) => write!(f, "trusted-advice slot: {e}"),
            AdviceError::Backend(e) => write!(f, "trusted-advice commitment: {e}"),
        }
    }
}

impl std::error::Error for AdviceError {}

impl From<AdviceError> for Refusal {
    fn from(e: AdviceError) -> Refusal {
        Refusal { row: e.row(), why: e.to_string() }
    }
}

type AResult<T> = std::result::Result<T, AdviceError>;

/// One advice region in window indices (J7.1): the 2^α words k with k[α..L) = pre.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Region {
    pub alpha: u32,
    pub pre: u64,
}

impl Region {
    /// Capacity in bytes, s_X = 8·2^α.
    pub fn bytes(&self) -> u64 {
        8 << self.alpha
    }

    /// The window index of the region's first word, pre·2^α.
    pub fn first_word(&self) -> u64 {
        self.pre << self.alpha
    }

    /// eq(r_k[α..L), pre): the region's indicator in the high window coordinates.
    fn selector(&self, r_k: &[K]) -> K {
        eq_int(&r_k[self.alpha as usize..], self.pre)
    }
}

/// The advice regions of a program's layout in a window of 2^L doublewords (J5.3, J7.1).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct AdviceLayout {
    pub l: u32,
    pub trusted: Option<Region>,
    pub untrusted: Option<Region>,
}

impl AdviceLayout {
    /// The regions of Jolt's layout (`jolt_eei::layout::Layout`, J5.3) in window indices k = (a − io_start)/8. A region
    /// of size 0 is absent; every other region is an aligned block of 2^α words inside [0, 2^L).
    pub fn new(layout: &Layout, l: u32) -> AResult<Self> {
        let io_start = layout.io_start();
        let region = |start: u64, end: u64| -> AResult<Option<Region>> {
            let bytes = end.checked_sub(start).ok_or_else(|| AdviceError::Layout("a region ends before it starts".into()))?;
            if bytes == 0 {
                return Ok(None);
            }
            let offset = start.checked_sub(io_start).ok_or_else(|| AdviceError::Layout("a region below io_start".into()))?;
            if bytes < 8 || !bytes.is_power_of_two() || offset % bytes != 0 {
                return Err(AdviceError::Layout(format!("a region of {bytes} bytes at io_start + {offset} is not an aligned block")));
            }
            let alpha = (bytes / 8).trailing_zeros();
            let pre = offset / bytes;
            if l > 63 || alpha > l || pre >> (l - alpha) != 0 {
                return Err(AdviceError::Window { l });
            }
            Ok(Some(Region { alpha, pre }))
        };
        Ok(AdviceLayout {
            l,
            trusted: region(layout.trusted_advice_start, layout.trusted_advice_end)?,
            untrusted: region(layout.untrusted_advice_start, layout.untrusted_advice_end)?,
        })
    }

    /// Π4 (J14.1: Jolt's `MemoryLayout::try_new`, the maxima rounded up to 8, D1), then the regions in the window 2^L.
    pub fn from_config(c: &MemConfig, l: u32) -> AResult<Self> {
        let layout = Layout::new(c).map_err(AdviceError::Layout)?;
        Self::new(&layout, l)
    }

    /// s_T in bytes (0 without a trusted region).
    pub fn s_t(&self) -> u64 {
        self.trusted.map_or(0, |r| r.bytes())
    }

    /// s_U in bytes (0 without an untrusted region).
    pub fn s_u(&self) -> u64 {
        self.untrusted.map_or(0, |r| r.bytes())
    }

    /// n_T = ⌈log2(8·s_T)⌉ = α_T + 6, the trusted slot's logical variables (J10.1, J14.5), if there is a region.
    pub fn n_t(&self) -> Option<u32> {
        self.trusted.map(|r| r.alpha + WORD_VARS as u32)
    }
}

/// S7: d_U from the statement's byte (0xFF = none), refused unless 3 <= d_U <= log2 s_U (so none when s_U = 0).
pub fn declared_length(byte: u8, s_u: u64) -> AResult<Option<u8>> {
    if byte == NO_UNTRUSTED {
        return Ok(None);
    }
    let max = if s_u >= 8 && s_u.is_power_of_two() { s_u.trailing_zeros() as u8 } else { 0 };
    if (MIN_D_U..=max).contains(&byte) {
        Ok(Some(byte))
    } else {
        Err(AdviceError::DeclaredLength { byte, s_u })
    }
}

/// d_U's statement byte (J4.3 item 8).
pub fn d_u_byte(d_u: Option<u8>) -> u8 {
    d_u.unwrap_or(NO_UNTRUSTED)
}

/// The honest declaration (J7.2): none for an empty string, else D = max(8, the least power of two >= its length).
pub fn honest_d_u(untrusted: &[u8], s_u: u64) -> AResult<Option<u8>> {
    let len = untrusted.len() as u64;
    if len > s_u {
        return Err(AdviceError::TooLong { kind: AdviceKind::Untrusted, len, capacity: s_u });
    }
    if len == 0 {
        return Ok(None);
    }
    declared_length(len.max(8).next_power_of_two().trailing_zeros() as u8, s_u)
}

/// `bytes` as little-endian doublewords, zero-padded to `n` words (`bytes` fits).
fn words_of(bytes: &[u8], n: usize) -> Vec<u64> {
    debug_assert!(bytes.len() <= 8 * n);
    let mut words = vec![0u64; n];
    for (w, chunk) in words.iter_mut().zip(bytes.chunks(8)) {
        let mut b = [0u8; 8];
        b[..chunk.len()].copy_from_slice(chunk);
        *w = u64::from_le_bytes(b);
    }
    words
}

/// S̃(ν ‖ r) where S(o ‖ j) = bit o of `words[j]` and r ∈ K^log2(len): Σ_j eq(r, j)·fold_ν(word j).
fn word_mle(words: &[u64], nu: &[K], r: &[K]) -> K {
    assert_eq!(words.len(), 1 << r.len(), "a point of log2(words) coordinates");
    let fold = WordFold::at(nu);
    let eq_r = eq_table(r);
    words.par_iter().zip(eq_r.par_iter()).filter(|(&w, _)| w != 0).map(|(&w, &e)| e * fold.fold(w)).reduce(zero, |a, b| a + b)
}

/// The untrusted string as G's component U at the declared length (J7.2): 2^(d_U − 3) words, zero-padded.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct UntrustedAdvice {
    d_u: u8,
    words: Vec<u64>,
}

impl UntrustedAdvice {
    /// U for `string` at d_U (3 <= d_U); a string longer than D is the prover's typed error.
    pub fn new(string: &[u8], d_u: u8) -> AResult<Self> {
        assert!(d_u >= MIN_D_U, "a declared length of at least 8 bytes");
        let len = string.len() as u64;
        if len > 1u64 << d_u {
            return Err(AdviceError::LongerThanDeclared { len, declared: 1 << d_u });
        }
        Ok(UntrustedAdvice { d_u, words: words_of(string, 1 << (d_u - MIN_D_U)) })
    }

    pub fn d_u(&self) -> u8 {
        self.d_u
    }

    /// U's words: bit o of word j is U(o ‖ j). J4x packs them into G at U's base (J10.2).
    pub fn words(&self) -> &[u64] {
        &self.words
    }

    /// log2 of U's size in G, d_U + 3 bits (J10.2).
    pub fn log_bits(&self) -> usize {
        self.d_u as usize + 3
    }
}

/// The trusted string as its slot's logical slice T (J7.3): 2^α_T words, zero-padded to s_T bytes; n_T = α_T + 6.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TrustedAdvice {
    alpha: u32,
    words: Vec<u64>,
}

impl TrustedAdvice {
    /// T for `string` in a region of s_T bytes (0 or a power of two >= 8). A longer string is refused (J7.4).
    pub fn new(string: &[u8], s_t: u64) -> AResult<Self> {
        if s_t == 0 {
            return Err(AdviceError::TrustedWithoutRegion);
        }
        if s_t < 8 || !s_t.is_power_of_two() {
            return Err(AdviceError::Layout(format!("a trusted region of {s_t} bytes")));
        }
        let len = string.len() as u64;
        if len > s_t {
            return Err(AdviceError::TooLong { kind: AdviceKind::Trusted, len, capacity: s_t });
        }
        let alpha = (s_t / 8).trailing_zeros();
        Ok(TrustedAdvice { alpha, words: words_of(string, 1 << alpha) })
    }

    /// The slot's logical variables n_T = α_T + 6 (6 for the smallest slot, s_T = 8; J7.3, J10.4).
    pub fn n_t(&self) -> u32 {
        self.alpha + WORD_VARS as u32
    }

    pub fn words(&self) -> &[u64] {
        &self.words
    }

    /// The slot's committed carriers at 2^log_carriers (J10.4, J10.5): the logical slice's bits, bit o + 64 j at
    /// carrier ⌊j/2⌋, bit 64·(j mod 2) + o, and zeros above it (the canonical padding). Fails if the slice does not fit.
    pub fn carriers(&self, log_carriers: u32) -> AResult<Vec<u128>> {
        if log_carriers > 40 || self.n_t() > CARRIER_VARS as u32 + log_carriers {
            return Err(AdviceError::TrustedSlot(format!("2^{log_carriers} carriers for n_T = {}", self.n_t())));
        }
        let mut out = vec![0u128; 1 << log_carriers];
        for (c, pair) in out.iter_mut().zip(self.words.chunks(2)) {
            *c = (pair[0] as u128) | ((pair.get(1).copied().unwrap_or(0) as u128) << 64);
        }
        Ok(out)
    }
}

/// The smallest committed size of a slot of n_S logical variables on a backend whose smallest certified row is
/// 2^c_min carriers: max(n_S − 7, c_min) (J10.5; a slot below one carrier is one carrier, raised).
pub fn committed_log_carriers(n_s: u32, c_min: u32) -> u32 {
    n_s.saturating_sub(CARRIER_VARS as u32).max(c_min)
}

/// The trusted slot's layout entry at 2^log_carriers carriers (J10.1: id 1, role trusted advice, lifetime Trusted, the
/// whole slot committed).
pub fn trusted_slot_spec(log_carriers: u32) -> SlotSpec {
    SlotSpec { id: TRUSTED_SLOT, role: Role::TrustedAdvice, lifetime: Lifetime::Trusted, log_carriers, live_carriers: None }
}

/// The layout's trusted slot, checked against J10.1 and against n_T (it must hold the logical slice).
fn trusted_slot(layout: &crate::pcs::Layout, n_t: u32) -> AResult<SlotSpec> {
    let spec = *layout.slot(TRUSTED_SLOT).ok_or_else(|| AdviceError::TrustedSlot("the layout has no trusted slot".into()))?;
    if spec.role != Role::TrustedAdvice || spec.lifetime != Lifetime::Trusted || spec.live_carriers.is_some() {
        return Err(AdviceError::TrustedSlot("slot 1 is not a whole trusted-advice slot".into()));
    }
    if n_t > CARRIER_VARS as u32 + spec.log_carriers {
        return Err(AdviceError::TrustedSlot(format!("2^{} carriers cannot hold n_T = {n_t}", spec.log_carriers)));
    }
    Ok(spec)
}

/// The PCS claim point of a slot whose Mosaic ran over its logical n_S = |r_S| variables, committed at 2^log_carriers
/// carriers (J10.4): (r_S ‖ 0^(7 + log_carriers − n_S)). The zeros fix the bit coordinates n_S..6 of a slot below one
/// carrier (n_T = 6: the seventh) and every raised carrier coordinate, so nothing above the logical slice is read.
pub fn raised_point(r_s: &[K], log_carriers: u32) -> Option<Vec<K>> {
    let vars = CARRIER_VARS + log_carriers as usize;
    let pad = vars.checked_sub(r_s.len())?;
    let mut point = r_s.to_vec();
    point.resize(r_s.len() + pad, zero());
    Some(point)
}

/// C_T's digest in the statement (J4.3 item 7): digest_framed(`magnetar/jolt/trusted-advice`, [the backend byte, the
/// backend's canonical encoding of C_T]). Pinned by J4.3's known answer; `statement_jolt::trusted_advice_digest` (J4s)
/// is the same function.
pub fn trusted_digest(backend_byte: u8, encoding: &[u8]) -> [u8; 32] {
    digest_framed(TRUSTED_ADVICE_TAG, &[&[backend_byte], encoding])
}

/// J4.3's parts 6, 7 and 8 of the kind-1 statement digest, in order: the presence flag (one byte), C_T's digest or
/// the empty part, d_U's byte.
pub fn statement_parts(trusted: Option<&[u8; 32]>, d_u: Option<u8>) -> [Vec<u8>; 3] {
    match trusted {
        None => [vec![0], Vec::new(), vec![d_u_byte(d_u)]],
        Some(digest) => [vec![1], digest.to_vec(), vec![d_u_byte(d_u)]],
    }
}

/// The verifier's checks of the trusted-advice field before the transcript (J13.1 item 2, J14 S6): C_T present only
/// with s_T > 0, given exactly when the statement carries its digest, with that digest under the parameter set's
/// backend byte, and decoding as the layout's trusted slot (absent from the layout without C_T). Returns the commitment
/// the seam absorbs as slot 1's precommitment.
pub fn accept_trusted<B: Pcs>(
    vk: &B::VerifierKey,
    layout: &AdviceLayout,
    backend_byte: u8,
    statement: Option<&[u8; 32]>,
    encoding: Option<&[u8]>,
) -> AResult<Option<B::Commitment>> {
    let pcs_layout = vk.layout();
    match (statement, encoding) {
        (None, None) => {
            if pcs_layout.slot(TRUSTED_SLOT).is_some() {
                return Err(AdviceError::TrustedSlot("a trusted slot without C_T".into()));
            }
            Ok(None)
        }
        (Some(digest), Some(bytes)) => {
            let n_t = layout.n_t().ok_or(AdviceError::TrustedWithoutRegion)?;
            if trusted_digest(backend_byte, bytes) != *digest {
                return Err(AdviceError::TrustedDigest);
            }
            trusted_slot(&pcs_layout, n_t)?;
            B::decode(vk, TRUSTED_SLOT, bytes).map(Some).map_err(|e| AdviceError::Backend(e.to_string()))
        }
        (Some(_), None) if layout.trusted.is_none() => Err(AdviceError::TrustedWithoutRegion),
        _ => Err(AdviceError::TrustedPresence),
    }
}

/// Checks a term's opening arity: L window coordinates, a value point of 6, `want` values sent.
fn arity(l: u32, nu: &[K], r_k: &[K], sent: &[K], want: usize) -> Result<()> {
    if r_k.len() != l as usize || nu.len() != WORD_VARS || sent.len() != want {
        return Err(Error::Reject("advice term arity"));
    }
    Ok(())
}

/// AdU (J7.2): Mosaic claims on U at (ν_q ‖ r_k[0..d_U − 3)). The prover's term carries U's words.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct UntrustedTerm {
    pub d_u: u8,
    /// α_U and pre_U of the region (J7.1).
    pub alpha: u32,
    pub prefix: u64,
    /// L of the window.
    pub l: u32,
    /// U's words, on the prover's side only.
    words: Option<Vec<u64>>,
}

impl UntrustedTerm {
    /// d_U − 3: U's word coordinates of r_k.
    fn vars(&self) -> usize {
        (self.d_u - MIN_D_U) as usize
    }

    /// AdU's factor in r_k: eq(r_k[α_U..L), pre_U)·Π_{i = d_U − 3}^{α_U − 1} (1 + r_{k,i}). The product is zero at
    /// every word of the region from D/8 on, so a load there reads 0 whatever U holds (J7.2).
    pub fn selector(&self, r_k: &[K]) -> K {
        let region = Region { alpha: self.alpha, pre: self.prefix };
        let zero_part = r_k[self.vars()..self.alpha as usize].iter().fold(one(), |acc, &r| acc * (one() + r));
        region.selector(r_k) * zero_part
    }
}

impl M0Term for UntrustedTerm {
    fn sent_per_point(&self) -> usize {
        1
    }

    /// Ũ(ν ‖ r_k[0..d_U − 3)).
    fn prover_values(&self, nu: &[K], r_k: &[K]) -> Vec<K> {
        let words = self.words.as_ref().expect("the prover's untrusted term (AdviceWitness::public)");
        vec![word_mle(words, nu, &r_k[..self.vars()])]
    }

    fn term(&self, nu: &[K], r_k: &[K], sent: &[K]) -> Result<(K, Claims)> {
        arity(self.l, nu, r_k, sent, 1)?;
        let claim = Claim { poly: Poly::Committed(Component::U), point: [nu, &r_k[..self.vars()]].concat(), value: sent[0] };
        Ok((self.selector(r_k) * sent[0], Claims { claims: vec![claim], ..Claims::default() }))
    }
}

/// AdT (J7.3): claims on the trusted-advice slot at (ν_q ‖ r_k[0..α_T)). The prover's term carries T's words.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TrustedTerm {
    pub alpha: u32,
    pub prefix: u64,
    /// L of the window.
    pub l: u32,
    /// T's words (the logical slice), on the prover's side only.
    words: Option<Vec<u64>>,
}

impl TrustedTerm {
    /// AdT's factor in r_k: eq(r_k[α_T..L), pre_T).
    pub fn selector(&self, r_k: &[K]) -> K {
        Region { alpha: self.alpha, pre: self.prefix }.selector(r_k)
    }
}

impl M0Term for TrustedTerm {
    fn sent_per_point(&self) -> usize {
        1
    }

    /// T̃(ν ‖ r_k[0..α_T)).
    fn prover_values(&self, nu: &[K], r_k: &[K]) -> Vec<K> {
        let words = self.words.as_ref().expect("the prover's trusted term (AdviceWitness::public)");
        vec![word_mle(words, nu, &r_k[..self.alpha as usize])]
    }

    fn term(&self, nu: &[K], r_k: &[K], sent: &[K]) -> Result<(K, Claims)> {
        arity(self.l, nu, r_k, sent, 1)?;
        let claim = SlotClaim { poly: SlotPoly::TrustedAdvice, point: [nu, &r_k[..self.alpha as usize]].concat(), value: sent[0] };
        let slots = SlotClaims { program: Vec::new(), trusted: vec![claim] };
        Ok((self.selector(r_k) * sent[0], Claims { slots, ..Claims::default() }))
    }
}

/// The advice part of [`crate::jolt_mode::types::PublicJ`]: the declared d_U and the terms present (each with its region,
/// J7.1). Without advice: `AdvicePublic { d_u: None, untrusted: None, trusted: None }`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AdvicePublic {
    pub d_u: Option<u8>,
    pub untrusted: Option<UntrustedTerm>,
    pub trusted: Option<TrustedTerm>,
}

impl AdvicePublic {
    /// The verifier's part, from the program's `MemoryConfig`, the window's L and the statement's d_U byte and C_T
    /// presence; refuses Π4 (Jolt's layout), S7 and C_T with s_T = 0 (S6) before the transcript.
    pub fn new(config: &MemConfig, l: u32, d_u_byte: u8, trusted: bool) -> AResult<Self> {
        Self::of_layout(AdviceLayout::from_config(config, l)?, d_u_byte, trusted)
    }

    /// The same from the regions.
    pub fn of_layout(layout: AdviceLayout, d_u_byte: u8, trusted: bool) -> AResult<Self> {
        let d_u = declared_length(d_u_byte, layout.s_u())?;
        if trusted && layout.trusted.is_none() {
            return Err(AdviceError::TrustedWithoutRegion);
        }
        let l = layout.l;
        let untrusted = layout.untrusted.zip(d_u).map(|(r, d_u)| UntrustedTerm { d_u, alpha: r.alpha, prefix: r.pre, l, words: None });
        let trusted = layout.trusted.filter(|_| trusted).map(|r| TrustedTerm { alpha: r.alpha, prefix: r.pre, l, words: None });
        Ok(AdvicePublic { d_u, untrusted, trusted })
    }

    /// Interface 20: the verifier's AdU and AdT, in J6.5's order, those present (J7.2, J7.3). They hold no witness
    /// data: `prover_values` is the prover's ([`AdviceWitness::prover_terms`]).
    pub fn verifier_terms(&self) -> Vec<Box<dyn M0Term + '_>> {
        let mut terms: Vec<Box<dyn M0Term + '_>> = Vec::new();
        if let Some(u) = &self.untrusted {
            terms.push(Box::new(u));
        }
        if let Some(t) = &self.trusted {
            terms.push(Box::new(t));
        }
        terms
    }
}

/// The prover's advice strings (the device's, J5.3).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct AdviceWitness {
    pub untrusted: Vec<u8>,
    pub trusted: Vec<u8>,
}

impl AdviceWitness {
    /// The prover's checked builder of the public part: exactly the verifier's [`AdvicePublic`] ([`AdvicePublic::new`],
    /// no words in its terms), after the prover's own refusals. Words exist only in the prover's terms
    /// ([`Self::prover_terms`], interface 20) and in [`Self::initial_words`]. Refuses what the verifier refuses, and a
    /// string longer than its region or than D, and a nonempty trusted string without C_T (the region then reads 0,
    /// which is not this run).
    pub fn public(&self, config: &MemConfig, l: u32, d_u: Option<u8>, trusted: bool) -> AResult<AdvicePublic> {
        self.public_of_layout(AdviceLayout::from_config(config, l)?, d_u, trusted)
    }

    /// [`Self::public`] from the regions (Π4 already checked by [`AdviceLayout::from_config`]).
    pub fn public_of_layout(&self, layout: AdviceLayout, d_u: Option<u8>, trusted: bool) -> AResult<AdvicePublic> {
        let (s_u, len) = (layout.s_u(), self.untrusted.len() as u64);
        if len > s_u {
            return Err(AdviceError::TooLong { kind: AdviceKind::Untrusted, len, capacity: s_u });
        }
        if !trusted && !self.trusted.is_empty() {
            return Err(AdviceError::TrustedPresence);
        }
        let public = AdvicePublic::of_layout(layout, d_u_byte(d_u), trusted)?;
        match (&public.untrusted, public.d_u) {
            (Some(_), Some(d_u)) => {
                UntrustedAdvice::new(&self.untrusted, d_u)?;
            }
            _ if len > 0 => return Err(AdviceError::LongerThanDeclared { len, declared: 0 }),
            _ => {}
        }
        if public.trusted.is_some() {
            TrustedAdvice::new(&self.trusted, layout.s_t())?;
        }
        Ok(public)
    }

    /// Interface 20: the prover's AdU and AdT for `public`'s terms, in J6.5's order, each carrying its string's words
    /// (U at the declared length, T the trusted region's logical slice). Matches [`AdvicePublic::verifier_terms`] term
    /// by term. A string the terms cannot carry is the prover's fail-closed error (`Error::Witness`), never a panic: an
    /// untrusted string without d_U or longer than D, a trusted string without C_T or longer than s_T.
    pub fn prover_terms<'a>(&'a self, public: &'a AdvicePublic) -> crate::protocol::Result<Vec<Box<dyn M0Term + 'a>>> {
        let mut terms: Vec<Box<dyn M0Term + 'a>> = Vec::new();
        match &public.untrusted {
            Some(t) => {
                let u = UntrustedAdvice::new(&self.untrusted, t.d_u).map_err(|_| Error::Witness("the untrusted string is longer than D"))?;
                terms.push(Box::new(UntrustedTerm { words: Some(u.words), ..t.clone() }));
            }
            None if !self.untrusted.is_empty() => return Err(Error::Witness("an untrusted string without d_U")),
            None => {}
        }
        match &public.trusted {
            Some(t) => {
                let slice = TrustedAdvice::new(&self.trusted, 8 << t.alpha).map_err(|_| Error::Witness("the trusted string is longer than s_T"))?;
                terms.push(Box::new(TrustedTerm { words: Some(slice.words), ..t.clone() }));
            }
            None if !self.trusted.is_empty() => return Err(Error::Witness("a trusted string without C_T")),
            None => {}
        }
        Ok(terms)
    }

    /// The trusted slot's logical slice (for the provider's commitment, the slot's Mosaic and its opening).
    pub fn trusted_slice(&self, layout: &AdviceLayout) -> AResult<TrustedAdvice> {
        TrustedAdvice::new(&self.trusted, layout.s_t())
    }

    /// U at d_U (for G's packing, J4x).
    pub fn untrusted_component(&self, d_u: u8) -> AResult<UntrustedAdvice> {
        UntrustedAdvice::new(&self.untrusted, d_u)
    }
}

impl AdviceWitness {
    /// M0's advice words (J6.2) for `public`'s terms: (window index, word) for every nonzero initial word of the two
    /// regions, ascending; the sparse input of RAM Twist's replay (no 2^L allocation). The untrusted region's words from
    /// D/8 on, and the trusted region without C_T, are 0. A string the terms cannot carry fails closed, as in
    /// [`Self::prover_terms`].
    pub fn initial_words(&self, public: &AdvicePublic) -> crate::protocol::Result<Vec<(u64, u64)>> {
        let mut out = Vec::new();
        let mut put = |alpha: u32, pre: u64, words: Vec<u64>| {
            let first = Region { alpha, pre }.first_word();
            out.extend(words.into_iter().enumerate().filter(|&(_, w)| w != 0).map(|(j, w)| (first + j as u64, w)));
        };
        match &public.untrusted {
            Some(t) => put(t.alpha, t.prefix, UntrustedAdvice::new(&self.untrusted, t.d_u).map_err(|_| Error::Witness("the untrusted string is longer than D"))?.words),
            None if !self.untrusted.is_empty() => return Err(Error::Witness("an untrusted string without d_U")),
            None => {}
        }
        match &public.trusted {
            Some(t) => put(t.alpha, t.prefix, TrustedAdvice::new(&self.trusted, 8 << t.alpha).map_err(|_| Error::Witness("the trusted string is longer than s_T"))?.words),
            None if !self.trusted.is_empty() => return Err(Error::Witness("a trusted string without C_T")),
            None => {}
        }
        out.sort_unstable();
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pcs::conformance::bit_mle;
    use crate::protocol::{mle, TestRng};

    fn config(trusted: u64, untrusted: u64) -> MemConfig {
        MemConfig {
            max_input_size: 112,
            max_trusted_advice_size: trusted,
            max_untrusted_advice_size: untrusted,
            max_output_size: 0,
            stack_size: 4096,
            heap_size: 65536,
            program_size: 4096,
        }
    }

    /// The bits of the advice part of M0 as a dense table over (o ‖ k), o first (J7.1's order), for a brute-force MLE.
    fn dense_m0(l: u32, words: &[(u64, u64)]) -> Vec<K> {
        let mut t = vec![zero(); 64 << l];
        for &(k, w) in words {
            for o in 0..64 {
                if (w >> o) & 1 == 1 {
                    t[o + 64 * k as usize] = one();
                }
            }
        }
        t
    }

    /// RAM Twist's use of the terms (J6.5, the M0Term contract): per value point, every term's values in order; the
    /// advice part of M̃0 at each point and the claims.
    fn open(terms: &[Box<dyn M0Term + '_>], nus: [&[K]; 2], r_k: &[K], prover: bool, sent: &mut Vec<K>) -> ([K; 2], Claims) {
        let (mut m0, mut claims, mut at) = ([zero(); 2], Claims::default(), 0);
        for (q, nu) in nus.into_iter().enumerate() {
            for term in terms {
                if prover {
                    sent.extend(term.prover_values(nu, r_k));
                }
                let n = term.sent_per_point();
                let (v, c) = term.term(nu, r_k, &sent[at..at + n]).unwrap();
                at += n;
                m0[q] += v;
                claims.claims.extend(c.claims);
                claims.slots.trusted.extend(c.slots.trusted);
            }
        }
        (m0, claims)
    }

    /// The regions of two large-advice layouts (J5.3's table): untrusted first in both, pre_T = s_U/s_T.
    #[test]
    fn regions_of_the_fixture_layouts() {
        let small = AdviceLayout::from_config(&MemConfig { max_trusted_advice_size: 512 << 10, max_untrusted_advice_size: 16 << 20, ..config(0, 0) }, 24).unwrap();
        assert_eq!(small.untrusted, Some(Region { alpha: 21, pre: 0 }));
        assert_eq!(small.trusted, Some(Region { alpha: 16, pre: 32 }));
        assert_eq!((small.n_t(), small.s_t(), small.s_u()), (Some(22), 512 << 10, 16 << 20));
        let large = AdviceLayout::from_config(&MemConfig { max_trusted_advice_size: 8 << 20, max_untrusted_advice_size: 32 << 20, ..config(0, 0) }, 28).unwrap();
        assert_eq!((large.untrusted, large.trusted), (Some(Region { alpha: 22, pre: 0 }), Some(Region { alpha: 20, pre: 4 })));
        assert_eq!(large.n_t(), Some(26));
        // A tie: trusted first (J7.1); and the smallest trusted region, 8 bytes, n_T = 6.
        let tie = AdviceLayout::from_config(&config(64, 64), 17).unwrap();
        assert_eq!((tie.trusted, tie.untrusted), (Some(Region { alpha: 3, pre: 0 }), Some(Region { alpha: 3, pre: 1 })));
        let small = AdviceLayout::from_config(&config(8, 32), 17).unwrap();
        assert_eq!((small.untrusted, small.trusted, small.n_t()), (Some(Region { alpha: 2, pre: 0 }), Some(Region { alpha: 0, pre: 4 }), Some(6)));
        let none = AdviceLayout::from_config(&config(0, 0), 17).unwrap();
        assert_eq!((none.trusted, none.untrusted, none.n_t()), (None, None, None));
    }

    /// J7.1's formula: pre_U = s_T/s_U when s_T >= s_U, else pre_T = s_U/s_T, the other 0; regions at their bytes.
    #[test]
    fn regions_follow_the_spec_formula() {
        for t in [0u64, 8, 16, 64, 1 << 12] {
            for u in [0u64, 8, 32, 64, 1 << 14] {
                let layout = Layout::new(&config(t, u)).unwrap();
                let a = AdviceLayout::new(&layout, 17).unwrap();
                let io = layout.io_start();
                if t > 0 {
                    let r = a.trusted.unwrap();
                    assert_eq!(r.pre, if t >= u { 0 } else { u / t });
                    assert_eq!(io + 8 * r.first_word(), layout.trusted_advice_start);
                }
                if u > 0 {
                    let r = a.untrusted.unwrap();
                    assert_eq!(r.pre, if t >= u { t / u } else { 0 });
                    assert_eq!(io + 8 * r.first_word(), layout.untrusted_advice_start);
                }
            }
        }
        assert_eq!(AdviceLayout::from_config(&config(1 << 12, 1 << 14), 11), Err(AdviceError::Window { l: 11 }));
    }

    /// Π4 with D1: the advice maxima are rounded up to 8, as Jolt's SDK and verifier round them; a configuration
    /// Jolt's layout refuses (not 0 or a power of two after rounding) is refused.
    #[test]
    fn raw_advice_maxima_are_rounded_up_to_8() {
        for (t, u, s_t, s_u) in [(0, 1, 0, 8), (1, 0, 8, 0), (8, 9, 8, 16), (12, 0, 16, 0), (0, 4095, 0, 4096), (3, 7, 8, 8)] {
            let layout = AdviceLayout::from_config(&config(t, u), 17).unwrap();
            assert_eq!((layout.s_t(), layout.s_u()), (s_t, s_u), "({t}, {u})");
        }
        for (t, u) in [(24, 0), (0, 4097), (17, 8)] {
            let err = AdviceLayout::from_config(&config(t, u), 22).unwrap_err();
            assert!(matches!(err, AdviceError::Layout(_)), "({t}, {u}): {err:?}");
            assert_eq!(Refusal::from(err).row, "Π4");
            assert_eq!(Refusal::from(AdviceError::TooLong { kind: AdviceKind::Trusted, len: 9, capacity: 8 }).row, "S6");
        }
    }

    /// S7: d_U is 0xFF or in [3, log2 s_U]; s_U = 0 forces none. The honest declaration (J7.2).
    #[test]
    fn declared_length_range() {
        for s_u in [0u64, 8, 64, 1 << 24] {
            let max = if s_u == 0 { 0 } else { s_u.trailing_zeros() as u8 };
            for byte in 0..=255u8 {
                let ok = byte == NO_UNTRUSTED || (3..=max).contains(&byte);
                assert_eq!(declared_length(byte, s_u).is_ok(), ok, "s_U = {s_u}, byte {byte}");
            }
        }
        assert_eq!(Refusal::from(declared_length(2, 64).unwrap_err()).row, "S7");
        assert_eq!(honest_d_u(&[], 64), Ok(None));
        assert_eq!(honest_d_u(&[1], 64), Ok(Some(3)));
        assert_eq!(honest_d_u(&[1; 9], 64), Ok(Some(4)));
        assert_eq!(honest_d_u(&[1; 64], 64), Ok(Some(6)));
        assert!(matches!(honest_d_u(&[1; 65], 64), Err(AdviceError::TooLong { .. })));
        assert_eq!(UntrustedAdvice::new(&[1; 17], 4), Err(AdviceError::LongerThanDeclared { len: 17, declared: 16 }));
    }

    /// J4.3's known answers (`specs/binary-jolt/kat/statement_kat.json`): C_T's digest, and the statement digests
    /// whose parts 6-8 are [`statement_parts`].
    #[test]
    fn statement_known_answers() {
        let hex = |d: [u8; 32]| d.iter().map(|b| format!("{b:02x}")).collect::<String>();
        let ct = trusted_digest(0, &[0xaa, 0xbb, 0xcc, 0xdd]);
        assert_eq!(hex(ct), "554c1236f154195340a29aacdda14b5b29bc8369d85ed93d5c2f4d3b81dffaae");
        assert_eq!(TRUSTED_ADVICE_TAG, crate::statement_jolt::TAG_TRUSTED_ADVICE);
        let statement = |trusted: Option<&[u8; 32]>, p: u8, d_u: Option<u8>| {
            let [flag, digest, d] = statement_parts(trusted, d_u);
            let parts: [&[u8]; 8] = [&[0x11; 32], &[0x22; 32], &[1, 2, 3], &[7], &[p], &flag, &digest, &d];
            hex(digest_framed(crate::statement_jolt::TAG_STATEMENT, &parts))
        };
        assert_eq!(statement(Some(&ct), 0, Some(3)), "89f3a4f8afd2dee1f013c18576adb746605688583f0f7c7cfe4058441a15b03d");
        assert_eq!(statement(None, 1, None), "10b0095f95198aa55b997d1dfd04f4ee765d64d792b9f2e4d818040c0623cf1d");
    }

    /// AdU and AdT are exactly the multilinear extension of the advice part of M0 (J7.2, J7.3): brute force over the
    /// window at L = 9 for every region shape and declared length, at random points; the verifier's terms (without the
    /// words) give the same values and claims as the prover's.
    #[test]
    fn terms_are_the_mle_of_the_regions() {
        let mut rng = TestRng(0xAD);
        let l = 9;
        for (t, u) in [(8u64, 64u64), (64, 8), (64, 64), (0, 128), (128, 0), (32, 256), (512, 16)] {
            let cfg = config(t, u);
            let d_us: Vec<Option<u8>> =
                std::iter::once(None).chain((3..=u.max(1).trailing_zeros() as u8).filter(|_| u > 0).map(Some)).collect();
            for d_u in d_us {
                let len = d_u.map_or(0, |d| (1usize << d) - (rng.next_u64() % 8) as usize);
                let ustr: Vec<u8> = (0..len).map(|_| rng.next_u64() as u8 | 1).collect();
                for with_t in [false, true].into_iter().filter(|&w| !w || t > 0) {
                    let tstr: Vec<u8> = if with_t { (0..(t as usize).saturating_sub(3)).map(|_| rng.next_u64() as u8).collect() } else { Vec::new() };
                    let w = AdviceWitness { untrusted: ustr.clone(), trusted: tstr };
                    let prover = w.public(&cfg, l, d_u, with_t).unwrap();
                    let verifier = AdvicePublic::new(&cfg, l, d_u_byte(d_u), with_t).unwrap();
                    assert_eq!(prover, verifier, "the prover's public part is the verifier's: no words (review d-n1)");
                    let dense = dense_m0(l, &w.initial_words(&verifier).unwrap());
                    let (r_k, n1, n2) = (rng.ks(l as usize), rng.ks(6), rng.ks(6));
                    let mut sent = Vec::new();
                    // Interface 20: the prover's terms from the verifier's public part and the witness.
                    let (m0, claims) = open(&w.prover_terms(&verifier).unwrap(), [&n1, &n2], &r_k, true, &mut sent);
                    for (q, nu) in [&n1, &n2].into_iter().enumerate() {
                        assert_eq!(m0[q], mle(&dense, &[nu.as_slice(), &r_k].concat()), "t {t} u {u} {d_u:?} trusted {with_t}");
                    }
                    assert_eq!(sent.len(), 2 * verifier.verifier_terms().len());
                    assert_eq!(open(&verifier.verifier_terms(), [&n1, &n2], &r_k, false, &mut sent), (m0, claims.clone()));
                    let u_claims = d_u.map_or(0, |_| 2);
                    assert_eq!(claims.claims.len(), u_claims);
                    assert!(claims.claims.iter().all(|c| c.poly == Poly::Committed(Component::U) && c.point.len() == 6 + d_u.unwrap() as usize - 3));
                    assert_eq!(claims.slots.trusted.len(), if with_t { 2 } else { 0 });
                    assert!(claims.slots.trusted.iter().all(|c| c.poly == SlotPoly::TrustedAdvice && Some(c.point.len() as u32) == AdviceLayout::from_config(&cfg, l).unwrap().n_t()));
                }
            }
        }
    }

    /// A term refuses a malformed opening without a panic.
    #[test]
    fn terms_reject_a_wrong_arity() {
        let public = AdvicePublic::new(&config(64, 64), 17, 6, true).unwrap();
        let (nu, r_k) = (vec![one(); 6], vec![one(); 17]);
        for term in public.verifier_terms() {
            assert!(term.term(&nu, &r_k, &[one()]).is_ok());
            assert_eq!(term.term(&nu, &r_k, &[]).unwrap_err(), Error::Reject("advice term arity"));
            assert_eq!(term.term(&nu, &r_k, &[one(), one()]).unwrap_err(), Error::Reject("advice term arity"));
            assert_eq!(term.term(&nu[..5], &r_k, &[one()]).unwrap_err(), Error::Reject("advice term arity"));
            assert_eq!(term.term(&nu, &r_k[..16], &[one()]).unwrap_err(), Error::Reject("advice term arity"));
        }
    }

    /// Words beyond the declared length read 0 in AdU, and a trusted string shorter than s_T is zero-filled: the
    /// regions as Jolt's device reads them (J7.1, J7.4).
    #[test]
    fn initial_words_are_the_device_bytes() {
        let ustr: Vec<u8> = (1..=10).collect();
        let w = AdviceWitness { untrusted: ustr.clone(), trusted: vec![0xA0, 0xA1, 0xA2] };
        let cfg = config(32, 64);
        let d_u = honest_d_u(&ustr, 64).unwrap();
        assert_eq!(d_u, Some(4));
        let public = w.public(&cfg, 17, d_u, true).unwrap();
        let u0 = u64::from_le_bytes([1, 2, 3, 4, 5, 6, 7, 8]);
        let u1 = u64::from_le_bytes([9, 10, 0, 0, 0, 0, 0, 0]);
        let t0 = u64::from_le_bytes([0xA0, 0xA1, 0xA2, 0, 0, 0, 0, 0]);
        // Untrusted first (64 > 32): words 0..8; trusted at 8..12.
        assert_eq!(w.initial_words(&public).unwrap(), vec![(0, u0), (1, u1), (8, t0)]);
    }

    /// Review d-n1: the prover's public part is exactly the verifier's (no words in its terms); words exist only in the
    /// prover's terms (interface 20) and in the replay's initial words.
    #[test]
    fn the_prover_builds_only_the_public_form() {
        let cfg = config(32, 64);
        let w = AdviceWitness { untrusted: vec![5; 20], trusted: vec![6; 9] };
        let public = w.public(&cfg, 17, Some(5), true).unwrap();
        assert_eq!(public, AdvicePublic::new(&cfg, 17, 5, true).unwrap());
        assert!(public.untrusted.as_ref().unwrap().words.is_none() && public.trusted.as_ref().unwrap().words.is_none());
        assert_eq!(w.prover_terms(&public).unwrap().len(), 2);
        assert_eq!(w.initial_words(&public).unwrap().len(), 3 + 2, "U's 3 nonzero words, T's 2");
    }

    /// Interface 20's prover terms fail closed (`Error::Witness`, no panic) on a string the terms cannot carry, and are
    /// empty without advice.
    #[test]
    fn prover_terms_fail_closed() {
        let cfg = config(32, 64);
        let none = AdvicePublic::new(&cfg, 17, NO_UNTRUSTED, false).unwrap();
        assert!(AdviceWitness::default().prover_terms(&none).unwrap().is_empty());
        let w = |u: usize, t: usize| AdviceWitness { untrusted: vec![1; u], trusted: vec![2; t] };
        let witness_err = |r: crate::protocol::Result<Vec<Box<dyn M0Term + '_>>>| matches!(r, Err(Error::Witness(_)));
        assert!(witness_err(w(1, 0).prover_terms(&none)), "an untrusted string without d_U");
        assert!(witness_err(w(0, 1).prover_terms(&none)), "a trusted string without C_T");
        let both = AdvicePublic::new(&cfg, 17, 4, true).unwrap();
        assert!(witness_err(w(17, 0).prover_terms(&both)), "longer than D = 16");
        assert!(witness_err(w(0, 33).prover_terms(&both)), "longer than s_T = 32");
        let full = w(16, 32);
        let terms = full.prover_terms(&both).unwrap();
        assert_eq!(terms.iter().map(|t| t.sent_per_point()).collect::<Vec<_>>(), [1, 1]);
    }

    /// The prover's refusals: a string longer than its region or than D, an untrusted string with d_U = none, and a
    /// trusted string without C_T (J7.3: the region then reads 0).
    #[test]
    fn the_prover_refuses_what_it_cannot_prove() {
        let cfg = config(32, 64);
        let w = |u: usize, t: usize| AdviceWitness { untrusted: vec![1; u], trusted: vec![2; t] };
        assert_eq!(w(65, 0).public(&cfg, 17, Some(6), false), Err(AdviceError::TooLong { kind: AdviceKind::Untrusted, len: 65, capacity: 64 }));
        assert_eq!(w(0, 33).public(&cfg, 17, None, true), Err(AdviceError::TooLong { kind: AdviceKind::Trusted, len: 33, capacity: 32 }));
        assert_eq!(w(64, 0).public(&cfg, 17, Some(5), false), Err(AdviceError::LongerThanDeclared { len: 64, declared: 32 }));
        assert_eq!(w(1, 0).public(&cfg, 17, None, false), Err(AdviceError::LongerThanDeclared { len: 1, declared: 0 }));
        assert_eq!(w(0, 1).public(&cfg, 17, None, false), Err(AdviceError::TrustedPresence));
        assert_eq!(w(0, 0).public(&config(0, 64), 17, None, true), Err(AdviceError::TrustedWithoutRegion));
        assert_eq!(AdvicePublic::new(&config(0, 64), 17, NO_UNTRUSTED, true), Err(AdviceError::TrustedWithoutRegion));
        assert!(w(0, 0).public(&cfg, 17, None, true).is_ok(), "C_T of the zero string");
    }

    /// accept_trusted checks the layout's trusted slot (J10.1, J14.5) before decoding: absent without C_T, and with C_T
    /// present as slot 1 of role trusted advice, lifetime Trusted, whole, and large enough for n_T (review n4). Every
    /// backend: s_T = 16 MiB (n_T = 27) fills a slot of 2^20 carriers exactly; 2^19 cannot hold it.
    #[test]
    fn accept_trusted_checks_the_slot() {
        #[derive(Clone, Copy)]
        struct Check;
        impl crate::pcs::WithBackend for Check {
            type Output = ();
            fn run<B: Pcs>(self) {
                use crate::pcs::conformance::Keys;
                use crate::pcs::{Layout as PcsLayout, TRACE};
                let layout = AdviceLayout::from_config(&config(1 << 24, 64), 28).unwrap();
                assert_eq!(layout.n_t(), Some(27));
                let trace = SlotSpec { id: TRACE, role: Role::Trace, lifetime: Lifetime::Proof, log_carriers: 19, live_carriers: None };
                let scratch = std::env::temp_dir().join(format!("binary-jolt-advice-slot-{}-{}", B::ID, std::process::id()));
                let keys = |slots: Vec<SlotSpec>| Keys::<B>::new(PcsLayout::new(slots).unwrap(), &scratch);
                let bytes = [1u8; 37];
                let digest = trusted_digest(7, &bytes);
                let present = |k: &Keys<B>| accept_trusted::<B>(&k.vk, &layout, 7, Some(&digest), Some(&bytes)).err();
                let bad = |spec: SlotSpec| present(&keys(vec![spec, trace]));
                // A slot 1 of another role or lifetime: refused by the slot check, or by the backend, which then has
                // no key with that layout.
                let refused = |spec: SlotSpec| {
                    B::params(&PcsLayout::new(vec![spec, trace]).unwrap()).is_err() || matches!(bad(spec), Some(AdviceError::TrustedSlot(_)))
                };
                let good = trusted_slot_spec(20);
                assert!(refused(SlotSpec { role: Role::Program, ..good }), "{}: slot 1 of role program", B::ID);
                assert!(refused(SlotSpec { lifetime: Lifetime::Proof, ..good }), "{}: slot 1 committed in the proof", B::ID);
                assert!(matches!(bad(trusted_slot_spec(19)), Some(AdviceError::TrustedSlot(_))), "2^19 carriers cannot hold n_T = 27");
                assert!(matches!(present(&keys(vec![trace])), Some(AdviceError::TrustedSlot(_))), "no trusted slot");
                // The right slot passes the slot check and reaches the decoder (these bytes are no commitment of slot 1).
                assert!(matches!(bad(good), Some(AdviceError::Backend(_))));
                // Without C_T the layout may not have a trusted slot.
                let with_slot = keys(vec![good, trace]);
                assert!(matches!(accept_trusted::<B>(&with_slot.vk, &layout, 7, None, None), Err(AdviceError::TrustedSlot(_))));
                assert_eq!(accept_trusted::<B>(&keys(vec![trace]).vk, &layout, 7, None, None).map(|c| c.is_none()), Ok(true));
                let _ = std::fs::remove_dir_all(&scratch);
            }
        }
        let ids = crate::pcs::registered();
        assert!(!ids.is_empty(), "no backend in this build");
        for id in ids {
            crate::pcs::dispatch(id, Check).unwrap();
        }
    }

    /// The trusted slot's carriers: bit o + 64 j of the slot is bit o of word j; the slot's bit MLE at the raised point
    /// equals T̃ at the logical point, also for n_T = 6 (one carrier, high half zero) and with junk above the slice.
    #[test]
    fn trusted_carriers_and_raised_points() {
        let mut rng = TestRng(0x7A);
        for s_t in [8u64, 16, 64, 1024] {
            let tstr: Vec<u8> = (0..s_t).map(|_| rng.next_u64() as u8).collect();
            let t = TrustedAdvice::new(&tstr, s_t).unwrap();
            for c_min in [0u32, 2, 5] {
                let log = committed_log_carriers(t.n_t(), c_min);
                assert_eq!(log, t.n_t().saturating_sub(7).max(c_min));
                let mut words = t.carriers(log).unwrap();
                let (nu, r) = (rng.ks(6), rng.ks(t.n_t() as usize - 6));
                let r_s = [nu.as_slice(), &r].concat();
                let raised = raised_point(&r_s, log).unwrap();
                assert_eq!(raised.len(), 7 + log as usize);
                assert!(raised[r_s.len()..].iter().all(|&x| x == zero()));
                let v = word_mle(t.words(), &nu, &r);
                assert_eq!(bit_mle(&words, &raised), v, "s_T = {s_t}, c_min = {c_min}");
                // Junk above the logical slice changes nothing at the raised point (J10.4).
                let slice_bits = 1usize << t.n_t();
                for (i, c) in words.iter_mut().enumerate() {
                    let junk = ((rng.next_u64() as u128) << 64) | rng.next_u64() as u128;
                    let kept = slice_bits.saturating_sub(128 * i).min(128) as u32;
                    let keep = if kept == 128 { u128::MAX } else { (1u128 << kept) - 1 };
                    *c = (*c & keep) | (junk & !keep);
                }
                assert_eq!(bit_mle(&words, &raised), v, "junk padding, s_T = {s_t}");
            }
        }
        assert!(raised_point(&[zero(); 8], 0).is_none(), "a slot above its committed size");
        assert!(TrustedAdvice::new(&[0; 8], 8).unwrap().carriers(0).is_ok());
        assert!(TrustedAdvice::new(&[0; 512], 512).unwrap().carriers(1).is_err());
        assert_eq!(TrustedAdvice::new(&[1; 9], 8), Err(AdviceError::TooLong { kind: AdviceKind::Trusted, len: 9, capacity: 8 }));
        assert_eq!(TrustedAdvice::new(&[], 0), Err(AdviceError::TrustedWithoutRegion));
    }
}
