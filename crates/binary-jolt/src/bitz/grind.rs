// SPDX-License-Identifier: MIT OR Apache-2.0
//! A fast proof-of-work search for `jolt-transcript`'s Keccak transcript: multi-way Keccak-f[1600] on all threads,
//! returning exactly the nonce of the sequential scan.
//!
//! **The step.** `grind(bits)` absorbs a candidate nonce as one u64 word, squeezes eight check bytes and accepts
//! when their low `bits` bits are zero; the prover sends the least accepting nonce in 0 ..= 2^(bits + 7) − 1. On
//! spongefish's overwrite-mode Keccak duplex sponge (rate 136) the absorb overwrites state word p = absorb_pos/8
//! (after one permutation when the rate is full, p = 0) and the squeeze permutes, so the check word of nonce n is
//! word 0 of Keccak-f(S with word p := n) for a fixed S ([`KeccakPow`]): one permutation per candidate and no copy
//! of the sponge.
//!
//! **The search.** [`least`] scans blocks of nonces in increasing order across rayon's threads, eight candidates
//! per permutation with AVX-512F (detected at run time), two with NEON, one otherwise. A worker claims the next
//! block from a shared counter, scans it until its first hit and lowers a shared minimum; workers skip blocks that
//! start above the minimum, and every block below it is scanned, so the result is the least accepting nonce,
//! independent of timing (tested against the sequential scan, including hits at nonce 0, at block boundaries and at
//! the range end).
//!
//! **Hooking it in.** [`install`] registers [`search_hook`] with `jolt_transcript::set_pow_search`, so every
//! prover-side `grind`/`public_grind` on a Keccak transcript uses it (binary-jolt's own sites, Akita's opening and
//! BitZ's Round 1). `jolt-transcript` forbids `unsafe` and spongefish keeps the sponge state private, so the hook
//! reads the state here: [`sponge_state`] locates spongefish's state bytes and absorb position once, by probing a
//! sponge built with known contents, and every search first checks its model against one evaluation of the real
//! oracle (`PowProbe`); `jolt-transcript` then checks the returned nonce against the real oracle again. Any
//! mismatch falls back to the sequential scan, so a proof is valid whatever the hook does. That the bytes equal
//! the sequential scan's rests on the hook returning the least accepting nonce: [`least`] guarantees it by
//! construction and the tests check it against the sequential scan, but no run-time check enforces it.

use super::keccak;
use crate::protocol::{jt, ProverTr};
use jolt_transcript::{PowProbe, ProverTranscript};
use rayon::prelude::*;
use std::sync::atomic::{AtomicU64, Ordering};

/// The largest supported difficulty (`jolt_transcript::MAX_POW_BITS`).
pub const MAX_BITS: u32 = 57;
const _: () = assert!(MAX_BITS == jolt_transcript::MAX_POW_BITS, "the search covers exactly jolt-transcript's range");
/// The sponge's rate in bytes (spongefish's `Keccak` = `DuplexSponge<KeccakF1600, 200, 136>`).
const RATE: usize = 136;
/// Nonces per block of the parallel search (a multiple of eight).
const BLOCK: u64 = 1 << 12;
/// Difficulties below this search on the calling thread (an expected 2^13 candidates take about 0.2 ms).
const PARALLEL_FROM_BITS: u32 = 14;

/// The largest nonce of a `bits`-bit search: 2^(bits + 7) − 1.
pub fn last_nonce(bits: u32) -> u64 {
    u64::MAX >> (MAX_BITS - bits)
}

/// The proof-of-work check on a Keccak duplex sponge: nonce n is accepted when word 0 of Keccak-f(base with word
/// `word` := n) has its low `bits` bits clear.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct KeccakPow {
    base: [u64; 25],
    word: usize,
    mask: u64,
}

impl KeccakPow {
    /// The step from the sponge's state bytes and absorb position (`None` unless the position is a word
    /// boundary of the rate; `jolt-transcript` absorbs whole words only).
    pub fn new(state: &[u8; 200], absorb_pos: usize, bits: u32) -> Option<Self> {
        if absorb_pos % 8 != 0 || absorb_pos > RATE || !(1..=MAX_BITS).contains(&bits) {
            return None;
        }
        let mut base = keccak::words(state);
        let word = if absorb_pos == RATE {
            // The rate is full: the absorb permutes first and writes at word 0.
            keccak::f1600(&mut base);
            0
        } else {
            absorb_pos / 8
        };
        Some(KeccakPow { base, word, mask: (1u64 << bits) - 1 })
    }

    /// The check word the oracle squeezes after absorbing `nonce` (scalar).
    pub fn check_word(&self, nonce: u64) -> u64 {
        let mut s = self.base;
        s[self.word] = nonce;
        keccak::f1600(&mut s);
        s[0]
    }

    /// The scalar reference the kernels are tested against.
    #[cfg(test)]
    fn accepts(&self, nonce: u64) -> bool {
        self.check_word(nonce) & self.mask == 0
    }
}

/// Evaluates `$call` with the const `$w` set to `$word` (0 ..= 16, the absorb word): the kernels are compiled once
/// per word, so the state is indexed by constants only and stays in registers.
macro_rules! at_word {
    ($word:expr, |$w:ident| $call:expr) => {
        at_word!(@arms $word, $w, $call, 0 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16)
    };
    (@arms $word:expr, $w:ident, $call:expr, $($k:literal)*) => {
        match $word {
            $($k => {
                const $w: usize = $k;
                $call
            })*
            w => unreachable!("absorb word {w} is outside the rate"),
        }
    };
}

/// The kernels, by what the host supports.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kernel {
    /// Eight candidates per permutation (x86-64 with AVX-512F).
    Avx512,
    /// Two candidates per permutation (AArch64 NEON).
    Neon,
    /// One candidate per permutation.
    Portable,
}

impl Kernel {
    /// The fastest kernel of this host (AVX-512F detected at run time).
    pub fn detect() -> Kernel {
        #[cfg(target_arch = "x86_64")]
        if std::is_x86_feature_detected!("avx512f") {
            return Kernel::Avx512;
        }
        #[cfg(target_arch = "aarch64")]
        return Kernel::Neon;
        #[allow(unreachable_code)]
        Kernel::Portable
    }

    /// The least accepted nonce in start ..= end.
    pub fn scan(self, m: &KeccakPow, start: u64, end: u64) -> Option<u64> {
        match self {
            #[cfg(target_arch = "x86_64")]
            Kernel::Avx512 => {
                assert!(std::is_x86_feature_detected!("avx512f"));
                // SAFETY: AVX-512F is present (checked above).
                at_word!(m.word, |W| unsafe { scan_avx512::<W>(m, start, end) })
            }
            #[cfg(target_arch = "aarch64")]
            Kernel::Neon => at_word!(m.word, |W| scan_lanes::<std::arch::aarch64::uint64x2_t, W>(m, start, end)),
            _ => at_word!(m.word, |W| scan_lanes::<u64, W>(m, start, end)),
        }
    }
}

/// A Keccak lane type holding [`Self::N`] candidates, lane l carrying nonce n0 + l.
trait Candidates: keccak::Lane {
    const N: u64;
    /// The lanes n0, n0 + 1, … (wrapping).
    fn nonces(n0: u64) -> Self;
    /// Bit l set when lane l has every bit of `mask` clear.
    fn clear(self, mask: u64) -> u32;
}

impl Candidates for u64 {
    const N: u64 = 1;
    #[inline(always)]
    fn nonces(n0: u64) -> u64 {
        n0
    }
    #[inline(always)]
    fn clear(self, mask: u64) -> u32 {
        (self & mask == 0) as u32
    }
}

#[cfg(target_arch = "x86_64")]
impl Candidates for std::arch::x86_64::__m512i {
    const N: u64 = 8;
    #[inline(always)]
    fn nonces(n0: u64) -> Self {
        use std::arch::x86_64::*;
        // SAFETY: used only inside `scan_avx512`, which runs with AVX-512F enabled.
        unsafe { _mm512_add_epi64(_mm512_set1_epi64(n0 as i64), _mm512_set_epi64(7, 6, 5, 4, 3, 2, 1, 0)) }
    }
    #[inline(always)]
    fn clear(self, mask: u64) -> u32 {
        use std::arch::x86_64::*;
        // SAFETY: as for `nonces`.
        unsafe { _mm512_testn_epi64_mask(self, _mm512_set1_epi64(mask as i64)) as u32 }
    }
}

#[cfg(target_arch = "aarch64")]
impl Candidates for std::arch::aarch64::uint64x2_t {
    const N: u64 = 2;
    #[inline(always)]
    fn nonces(n0: u64) -> Self {
        // SAFETY: NEON is baseline on AArch64; the load reads a two-element array.
        unsafe { std::arch::aarch64::vld1q_u64([n0, n0.wrapping_add(1)].as_ptr()) }
    }
    #[inline(always)]
    fn clear(self, mask: u64) -> u32 {
        use std::arch::aarch64::*;
        // SAFETY: NEON is baseline on AArch64.
        let (l0, l1) = unsafe { (vgetq_lane_u64::<0>(self), vgetq_lane_u64::<1>(self)) };
        (l0 & mask == 0) as u32 | ((l1 & mask == 0) as u32) << 1
    }
}

/// [`Kernel::scan`] with absorb word `W`, [`Candidates::N`] candidates per permutation.
#[inline(always)]
fn scan_lanes<L: Candidates, const W: usize>(m: &KeccakPow, start: u64, end: u64) -> Option<u64> {
    debug_assert_eq!(m.word, W);
    let base: [L; 25] = std::array::from_fn(|i| L::splat(m.base[i]));
    let mut n0 = start;
    loop {
        let mut s = base;
        s[W] = L::nonces(n0);
        keccak::permute(&mut s);
        // The lanes whose check word has the masked bits clear, limited to n0 ..= end.
        let left = end - n0;
        let mut hits = s[0].clear(m.mask);
        if left < L::N - 1 {
            hits &= (1u32 << (left + 1)) - 1;
        }
        if hits != 0 {
            return Some(n0 + hits.trailing_zeros() as u64);
        }
        if left < L::N {
            return None;
        }
        n0 += L::N;
    }
}

/// [`scan_lanes`] on eight candidates per permutation.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn scan_avx512<const W: usize>(m: &KeccakPow, start: u64, end: u64) -> Option<u64> {
    scan_lanes::<std::arch::x86_64::__m512i, W>(m, start, end)
}

/// The least nonce in 0 ..= last that `scan` accepts, scanning blocks of `block` nonces on `threads` workers (one:
/// on the calling thread). `scan(start, end)` returns the least accepted nonce of start ..= end.
pub fn least_by(last: u64, block: u64, threads: usize, scan: impl Fn(u64, u64) -> Option<u64> + Sync) -> Option<u64> {
    assert!(block > 0);
    if threads <= 1 || last < block {
        return scan(0, last);
    }
    let next = AtomicU64::new(0);
    let best = AtomicU64::new(u64::MAX);
    let found = AtomicU64::new(0);
    (0..threads).into_par_iter().for_each(|_| loop {
        let b = next.fetch_add(1, Ordering::Relaxed);
        let Some(start) = b.checked_mul(block) else { break };
        // Blocks are claimed in increasing order, so every block below the minimum found so far is scanned.
        if start > last || (found.load(Ordering::Acquire) == 1 && start > best.load(Ordering::Acquire)) {
            break;
        }
        let end = start.saturating_add(block - 1).min(last);
        if let Some(n) = scan(start, end) {
            best.fetch_min(n, Ordering::AcqRel);
            found.store(1, Ordering::Release);
            break;
        }
    });
    (found.load(Ordering::Acquire) == 1).then(|| best.load(Ordering::Acquire))
}

/// The least accepted nonce of a `bits`-bit search on `m` with the host's kernel and threads.
pub fn least(m: &KeccakPow, bits: u32) -> Option<u64> {
    let kernel = kernel();
    let threads = if bits >= PARALLEL_FROM_BITS { rayon::current_num_threads() } else { 1 };
    least_by(last_nonce(bits), BLOCK, threads, |a, b| kernel.scan(m, a, b))
}

fn kernel() -> Kernel {
    static K: std::sync::OnceLock<Kernel> = std::sync::OnceLock::new();
    *K.get_or_init(Kernel::detect)
}

/// Reading spongefish's Keccak sponge state.
///
/// `jolt_transcript::Keccak` is spongefish's `DuplexSponge<KeccakF1600, 200, 136>`: a zero-sized permutation, a
/// `[u8; 200]` state and two `usize` positions (absorb, squeeze), with private fields. This holds for spongefish
/// 0.8.0, which the workspace pins exactly (`spongefish = "=0.8.0"`; `the_sponge_layout_is_the_pinned_one` checks
/// the size and that the probe finds the fields). At 216 bytes that value has no padding, so its bytes can be read;
/// where the state and the absorb position sit is found once by probing a transcript whose state is known (session
/// id ‖ a distinctive 32-byte tag ‖ a short statement frame, absorbed without a permutation, squeeze position 136).
/// Any surprise (another size, a tag not found exactly once, positions not found or ambiguous) disables the reader,
/// and callers fall back; every search also checks its model against the real oracle before it is used. The
/// soundness of the raw read itself rests on the exact pin, not on these checks.
pub mod sponge_state {
    use super::RATE;
    use jolt_transcript::{BytesMsg, Keccak};

    const SIZE: usize = 216;

    #[derive(Clone, Copy, Debug)]
    struct Layout {
        state: usize,
        absorb: usize,
    }

    fn raw(s: &Keccak) -> Option<&[u8]> {
        if std::mem::size_of::<Keccak>() != SIZE {
            return None;
        }
        // SAFETY: this rests on the exact pin `spongefish = "=0.8.0"` (workspace Cargo.toml). In 0.8.0 a `Keccak` is
        // its 200 state bytes and two usizes, the permutation being zero-sized: 216 bytes with no padding in any
        // field order, so every byte is initialized. The size check alone would not do (another 216-byte layout
        // could hold padding); the layout probe then locates the fields within these initialized bytes. The slice
        // borrows `s` and is read only.
        Some(unsafe { std::slice::from_raw_parts(s as *const Keccak as *const u8, SIZE) })
    }

    fn probe() -> Option<Layout> {
        let tag: [u8; 32] = std::array::from_fn(|i| 0xa5 ^ (i as u8).wrapping_mul(29));
        let t = jolt_transcript::prover_transcript::<Keccak>(&tag, &BytesMsg(Vec::<u8>::new()));
        let r = raw(&t.duplex_sponge_state)?;
        let mut at = (0..=SIZE - 32).filter(|&i| r[i..i + 32] == tag);
        let pos = at.next()?;
        if at.next().is_some() {
            return None;
        }
        // The tag is state bytes 32..64, the statement frame follows it, and nothing has been permuted: the absorb
        // position is the only usize field v in 64 < v < 136 with state bytes v..200 still zero, and the squeeze
        // position is the only one equal to the rate.
        let state = pos.checked_sub(32)?;
        if state + 200 > SIZE {
            return None;
        }
        let word = |o: usize| u64::from_le_bytes(r[o..o + 8].try_into().unwrap());
        let outside: Vec<usize> =
            (0..SIZE / 8).map(|i| 8 * i).filter(|&o| o + 8 <= state || o >= state + 200).collect();
        let absorb: Vec<usize> = outside
            .iter()
            .copied()
            .filter(|&o| {
                let v = word(o) as usize;
                v > 64 && v < RATE && v % 8 == 0 && r[state + v..state + 200].iter().all(|&b| b == 0)
            })
            .collect();
        let squeeze: Vec<usize> = outside.iter().copied().filter(|&o| word(o) == RATE as u64).collect();
        (absorb.len() == 1 && squeeze.len() == 1).then(|| Layout { state, absorb: absorb[0] })
    }

    fn layout() -> Option<Layout> {
        static L: std::sync::OnceLock<Option<Layout>> = std::sync::OnceLock::new();
        *L.get_or_init(probe)
    }

    /// The sponge's state bytes and absorb position, or `None` where the layout is not the probed one.
    pub fn read(s: &Keccak) -> Option<([u8; 200], usize)> {
        let l = layout()?;
        let r = raw(s)?;
        let state: [u8; 200] = r[l.state..l.state + 200].try_into().ok()?;
        let absorb = usize::try_from(u64::from_le_bytes(r[l.absorb..l.absorb + 8].try_into().ok()?)).ok()?;
        (absorb <= RATE).then_some((state, absorb))
    }
}

/// The `jolt_transcript::PowSearch` of [`install`]: the least nonce on a Keccak transcript, or `None` (sequential
/// scan) for another sponge, an unreadable state, or a model that disagrees with the real oracle's `probe`.
pub fn search_hook(sponge: &dyn std::any::Any, bits: u32, probe: PowProbe) -> Option<u64> {
    let k = sponge.downcast_ref::<jolt_transcript::Keccak>()?;
    let (state, absorb) = sponge_state::read(k)?;
    let m = KeccakPow::new(&state, absorb, bits)?;
    if m.check_word(probe.nonce) != probe.check {
        return None;
    }
    let nonce = least(&m, bits);
    #[cfg(test)]
    if nonce.is_some() {
        HOOK_ANSWERS.with(|c| c.set(c.get() + 1));
    }
    nonce
}

#[cfg(test)]
thread_local! {
    /// Tests: how many times [`search_hook`] answered on this thread (it runs on the prover's thread), so a test can
    /// tell the hook engaged rather than declined (review m3).
    pub(crate) static HOOK_ANSWERS: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}

/// Install [`search_hook`] for every prover-side proof of work of this process (idempotent).
pub fn install() {
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| {
        let installed = jolt_transcript::set_pow_search(search_hook);
        debug_assert!(installed, "another proof-of-work search was installed first");
    });
}

/// A prover transcript with the fast proof-of-work search.
///
/// `jt::prover` installs the hook for the whole process, so on binary-jolt's transcripts `grind_par` is `grind`. The
/// trait stays because BitZ's Round 1 (25 bits at r₁ = 17) must not fall back to the sequential scan silently: its
/// bound names the requirement, and its implementation installs the hook itself for transcripts made without
/// `jt::prover` (tests, benchmarks, wrappers that forward to it).
pub trait ParGrind: ProverTr {
    /// Exactly `ProverTr::grind(bits)` (same nonce, same bytes), searched with [`search_hook`].
    fn grind_par(&mut self, bits: u32);

    /// The NARG string's length so far, for the measurement hooks (`crate::measure`, I1-20); `None` for a transcript
    /// that cannot tell (test doubles).
    fn narg_len(&self) -> Option<usize> {
        None
    }
}

impl ParGrind for jt::P<jt::ProverState> {
    fn grind_par(&mut self, bits: u32) {
        install();
        self.grind(bits);
    }

    fn narg_len(&self) -> Option<usize> {
        Some(self.narg().len())
    }
}

/// The least nonce of a `bits`-bit proof of work at the transcript's current state, through the fast search
/// (`None` where it does not apply).
pub fn search_nonce(tr: &jt::P<jt::ProverState>, bits: u32) -> Option<u64> {
    let (state, absorb) = sponge_state::read(&tr.0.duplex_sponge_state)?;
    least(&KeccakPow::new(&state, absorb, bits)?, bits)
}

/// The same least nonce through the transcript's own oracle (a copy of the sponge per candidate), on all threads:
/// the reference of the tests and of the calibration.
pub fn search_nonce_oracle(tr: &jt::P<jt::ProverState>, bits: u32) -> u64 {
    let oracle = tr.0.verifier_message_oracle();
    let mask = (1u64 << bits) - 1;
    least_by(last_nonce(bits), 1 << 16, rayon::current_num_threads(), |a, b| {
        (a..=b).find(|&n| {
            let mut check = [0u8; 8];
            oracle(&n.to_le_bytes(), &mut check);
            u64::from_le_bytes(check) & mask == 0
        })
    })
    .expect("a proof-of-work nonce")
}

/// Searches on `samples` distinct transcripts: (least nonce, seconds) each, with the fast search (`oracle` false)
/// or the oracle scan. The expected search time at `bits` is 2^bits·(Σ seconds / Σ (nonce + 1)) (the least nonce
/// is geometric with mean 2^bits − 1).
pub fn calibrate(bits: u32, samples: usize, oracle: bool) -> Vec<(u64, f64)> {
    (0..samples)
        .map(|i| {
            let tr = jt::prover(format!("bitz-grind-calibration {bits} {i}").as_bytes());
            let t0 = std::time::Instant::now();
            let n = if oracle {
                search_nonce_oracle(&tr, bits)
            } else {
                search_nonce(&tr, bits).expect("Keccak transcript")
            };
            (n, t0.elapsed().as_secs_f64())
        })
        .collect()
}

/// A transcript of `statement` with `pre` K elements sent (tests and calibration helpers).
#[doc(hidden)]
pub fn transcript(statement: &[u8], pre: usize) -> jt::P<jt::ProverState> {
    let mut t = jt::prover(statement);
    for i in 0..pre {
        t.send(&[crate::protocol::K::from_raw(0x9e37_79b9 * (i as u128 + 1))]);
    }
    t
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::protocol::{TestRng, VerifierTr};
    use jolt_algebra::F64;
    use jolt_transcript::{Encoding, FieldTranscript, NargMessage};

    /// The pre-hook implementation of the step: the oracle's least nonce, sent as a LEB128 nonce and checked by
    /// one F64 squeeze (the bytes of `grind` before any hook).
    struct PowNonce(u64);
    impl Encoding for PowNonce {
        fn encode(&self) -> impl AsRef<[u8]> {
            self.0.to_le_bytes()
        }
    }
    impl NargMessage for PowNonce {
        fn write_narg(&self, narg: &mut Vec<u8>) {
            let mut v = self.0;
            while v >= 0x80 {
                narg.push((v as u8) | 0x80);
                v >>= 7;
            }
            narg.push(v as u8);
        }
    }

    fn reference_grind(t: &mut jt::P<jt::ProverState>, bits: u32) {
        if bits == 0 {
            return;
        }
        let n = search_nonce_oracle(t, bits);
        t.0.send(&PowNonce(n));
        let check: F64 = FieldTranscript::<F64>::challenge(&mut t.0).unwrap();
        assert_eq!(check.to_raw() & ((1 << bits) - 1), 0);
    }

    /// Transcripts at every absorb position class: fresh (72), mid-rate (sent K elements) and full rate (136).
    fn states(rng: &mut TestRng, n: usize) -> Vec<jt::P<jt::ProverState>> {
        let mut out = Vec::new();
        for i in 0..n {
            let len = (rng.next_u64() % 40) as usize;
            let st: Vec<u8> = (0..len).map(|_| rng.next_u64() as u8).collect();
            out.push(transcript(&st, i % 9));
        }
        // An instance that fills the rate exactly: session id 32 + tag 32 + frame length 8 + statement frame
        // (8 + 56) = 136 absorbed.
        out.push(transcript(&[7u8; 56], 0));
        out
    }

    #[test]
    fn the_model_is_the_real_oracle() {
        let mut rng = TestRng(0x90e1);
        for t in states(&mut rng, 40) {
            let (state, absorb) = sponge_state::read(&t.0.duplex_sponge_state).expect("readable Keccak state");
            let m = KeccakPow::new(&state, absorb, 8).expect("word-aligned position");
            let oracle = t.0.verifier_message_oracle();
            for n in [0u64, 1, 255, rng.next_u64(), u64::MAX] {
                let mut check = [0u8; 8];
                oracle(&n.to_le_bytes(), &mut check);
                assert_eq!(m.check_word(n), u64::from_le_bytes(check), "absorb {absorb} nonce {n}");
            }
        }
    }

    /// The reader's premise (review n1): spongefish's Keccak sponge has the 216-byte layout of the pinned 0.8.0,
    /// and the probe finds it. Another layout fails here (the prover would otherwise fall back without notice).
    #[test]
    #[cfg(target_pointer_width = "64")]
    fn the_sponge_layout_is_the_pinned_one() {
        assert_eq!(std::mem::size_of::<jolt_transcript::Keccak>(), 216);
        let t = transcript(b"layout", 1);
        assert!(sponge_state::read(&t.0.duplex_sponge_state).is_some(), "the layout probe finds the state");
    }

    #[test]
    fn the_hook_declines_what_it_cannot_model() {
        let t = transcript(b"decline", 2);
        let oracle = t.0.verifier_message_oracle();
        let mut check = [0u8; 8];
        oracle(&7u64.to_le_bytes(), &mut check);
        let probe = PowProbe { nonce: 7, check: u64::from_le_bytes(check) };
        let want = search_nonce_oracle(&t, 10);
        assert_eq!(search_hook(&t.0.duplex_sponge_state, 10, probe), Some(want));
        // A probe the model does not reproduce, and a sponge of another type.
        let wrong = PowProbe { nonce: 7, check: probe.check ^ 1 };
        assert_eq!(search_hook(&t.0.duplex_sponge_state, 10, wrong), None);
        assert_eq!(search_hook(&5u32, 10, probe), None);
    }

    #[test]
    fn kernels_agree_with_the_scalar_check() {
        let mut rng = TestRng(0x90e2);
        let t = transcript(b"kernels", 3);
        // A transcript's state, and random states at every absorb position (the kernels are compiled per word;
        // position 136 is the full rate).
        let mut cases = vec![sponge_state::read(&t.0.duplex_sponge_state).unwrap()];
        for pos in (0..=RATE).step_by(8) {
            cases.push((std::array::from_fn(|_| rng.next_u64() as u8), pos));
        }
        for (state, absorb) in cases {
            for bits in [1u32, 2, 3, 5, 8] {
                let m = KeccakPow::new(&state, absorb, bits).unwrap();
                for _ in 0..12 {
                    let start = rng.next_u64() % 1000;
                    let end = start + rng.next_u64() % 40;
                    let want = (start..=end).find(|&n| m.accepts(n));
                    assert_eq!(
                        Kernel::detect().scan(&m, start, end),
                        want,
                        "absorb {absorb} bits {bits} {start}..={end}"
                    );
                    assert_eq!(Kernel::Portable.scan(&m, start, end), want);
                }
                // The range end: a scan that ends on the last nonce, and one that ends at u64::MAX.
                let last = last_nonce(bits);
                let want = ((last - 20)..=last).find(|&n| m.accepts(n));
                assert_eq!(Kernel::detect().scan(&m, last - 20, last), want);
                let want = ((u64::MAX - 9)..=u64::MAX).find(|&n| m.accepts(n));
                assert_eq!(Kernel::detect().scan(&m, u64::MAX - 9, u64::MAX), want);
                assert_eq!(Kernel::Portable.scan(&m, u64::MAX - 9, u64::MAX), want);
            }
        }
    }

    #[test]
    fn the_block_search_returns_the_least_hit() {
        // Synthetic predicates: hits at 0, at block and lane boundaries, at the end, none.
        let cases: Vec<(u64, Vec<u64>)> = vec![
            (1000, vec![0]),
            (1000, vec![7, 8]),
            (1000, vec![15, 16, 900]),
            (1000, vec![16]),
            (1000, vec![999, 1000]),
            (1000, vec![1000]),
            (1000, vec![]),
            (5, vec![5]),
            (u64::MAX, vec![1 << 40, 3 << 40]),
        ];
        for (last, hits) in cases {
            let want = hits.iter().copied().filter(|&h| h <= last).min();
            for block in [8u64, 16, 24, 1 << 12] {
                for threads in [1usize, 2, 7, 16] {
                    let scan = |a: u64, b: u64| hits.iter().copied().filter(|&h| h >= a && h <= b).min();
                    // A predicate with a hit far beyond the range must not be scanned to the end for huge `last`.
                    if last == u64::MAX && block < 1 << 12 {
                        continue;
                    }
                    assert_eq!(
                        least_by(last, block, threads, scan),
                        want,
                        "last {last} hits {hits:?} block {block} threads {threads}"
                    );
                }
            }
        }
    }

    #[test]
    fn the_fast_search_is_the_sequential_search() {
        let mut rng = TestRng(0x90e3);
        let ts = states(&mut rng, 24);
        for (i, t) in ts.iter().enumerate() {
            for bits in [1u32, 2, 3, 4, 6, 9, 12, 14, 16, 18] {
                if (i + bits as usize) % 3 != 0 && bits > 12 {
                    continue;
                }
                assert_eq!(search_nonce(t, bits), Some(search_nonce_oracle(t, bits)), "state {i} bits {bits}");
            }
            // Small blocks and many workers on the real model: hits land on block and lane boundaries.
            let (state, absorb) = sponge_state::read(&t.0.duplex_sponge_state).unwrap();
            for bits in [3u32, 5, 7] {
                let m = KeccakPow::new(&state, absorb, bits).unwrap();
                let want = (0..).find(|&n| m.accepts(n));
                for block in [8u64, 16, 24] {
                    assert_eq!(least_by(last_nonce(bits), block, 7, |a, b| Kernel::detect().scan(&m, a, b)), want);
                }
            }
        }
    }

    #[test]
    fn large_difficulties_match_the_oracle() {
        // One transcript per difficulty from 19 to 28 bits (the oracle reference runs on every thread).
        for bits in 19u32..=28 {
            let t = transcript(format!("large {bits}").as_bytes(), bits as usize % 5);
            assert_eq!(search_nonce(&t, bits), Some(search_nonce_oracle(&t, bits)), "bits {bits}");
        }
    }

    #[test]
    fn hooked_grinding_is_byte_identical_to_grind() {
        install();
        let rounds = [0u32, 1, 4, 5, 11, 15, 17];
        for i in 0..12usize {
            let statement = vec![i as u8; i % 4];
            let mut a = transcript(&statement, i % 5);
            let mut b = transcript(&statement, i % 5);
            for bits in rounds {
                a.grind(bits);
                reference_grind(&mut b, bits);
                assert_eq!(a.narg(), b.narg(), "state {i} bits {bits}");
                assert_eq!(a.challenge(), b.challenge());
            }
            // The ordinary verifier accepts the hooked proof.
            let narg = a.narg().to_vec();
            let mut v = jt::verifier(&statement, &narg);
            v.recv(i % 5).unwrap();
            for bits in rounds {
                v.check_grind(bits).unwrap();
                v.challenge();
            }
            v.finish().unwrap();
        }
    }
}
