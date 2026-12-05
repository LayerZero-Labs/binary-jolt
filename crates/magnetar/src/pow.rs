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
//! per permutation with AVX-512F (detected at run time), three per step with the AArch64 SHA3 extension (one
//! two-state NEON permutation in EOR3/RAX1/XAR/BCAX beside a scalar one, [`Kernel::Hybrid`]), two with plain NEON,
//! one otherwise; each computes only the check word in the last round. A worker claims the next
//! block from a shared counter, scans it until its first hit and lowers a shared minimum; workers skip blocks that
//! start above the minimum, and every block below it is scanned, so the result is the least accepting nonce,
//! independent of timing (tested against the sequential scan, including hits at nonce 0, at block boundaries and at
//! the range end).
//!
//! **Hooking it in.** [`install`] registers [`search_hook`] with `jolt_transcript::set_pow_search`, so every
//! prover-side `grind`/`public_grind` on a Keccak transcript uses it (magnetar's own sites, Akita's opening and
//! BitZ's Round 1). `jolt-transcript` forbids `unsafe` and spongefish keeps the sponge state private, so the hook
//! reads the state here: [`sponge_state`] locates spongefish's state bytes and absorb position once, by probing a
//! sponge built with known contents, and every search first checks its model against one evaluation of the real
//! oracle (`PowProbe`); `jolt-transcript` then checks the returned nonce against the real oracle again. Any
//! mismatch falls back to the sequential scan, so a proof is valid whatever the hook does. That the bytes equal
//! the sequential scan's rests on the hook returning the least accepting nonce: [`least`] guarantees it by
//! construction and the tests check it against the sequential scan, but no run-time check enforces it.

pub mod keccak;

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
/// Searches of at least this difficulty print a timing note (`MAGNETAR_TIMING`): nonce, luck and throughput.
const NOTE_FROM_BITS: u32 = 20;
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
        if !absorb_pos.is_multiple_of(8) || absorb_pos > RATE || !(1..=MAX_BITS).contains(&bits) {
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
    /// Two candidates per NEON permutation with the SHA3 extension (AArch64 with FEAT_SHA3: EOR3, RAX1, XAR, BCAX).
    NeonSha3,
    /// Three candidates per step: a NEON SHA3 permutation (two states) beside a scalar one, which runs on the integer
    /// pipes meanwhile (AArch64 with FEAT_SHA3; the fastest on Apple M4: 54 ns per candidate and core against 60 for
    /// [`Self::NeonSha3`] and 112 for [`Self::Neon`], thread CPU time).
    Hybrid,
    /// Two candidates per permutation (AArch64 NEON).
    Neon,
    /// One candidate per permutation.
    Portable,
}

impl Kernel {
    /// The fastest kernel of this host (AVX-512F and FEAT_SHA3 detected at run time).
    pub fn detect() -> Kernel {
        #[cfg(target_arch = "x86_64")]
        if std::is_x86_feature_detected!("avx512f") {
            return Kernel::Avx512;
        }
        #[cfg(target_arch = "aarch64")]
        if std::arch::is_aarch64_feature_detected!("sha3") {
            return Kernel::Hybrid;
        } else {
            return Kernel::Neon;
        }
        #[allow(unreachable_code)]
        Kernel::Portable
    }

    /// Every kernel this host runs (benchmarks and tests).
    pub fn available() -> Vec<Kernel> {
        let mut out = Vec::new();
        #[cfg(target_arch = "x86_64")]
        if std::is_x86_feature_detected!("avx512f") {
            out.push(Kernel::Avx512);
        }
        #[cfg(target_arch = "aarch64")]
        {
            if std::arch::is_aarch64_feature_detected!("sha3") {
                out.extend([Kernel::Hybrid, Kernel::NeonSha3]);
            }
            out.push(Kernel::Neon);
        }
        out.push(Kernel::Portable);
        out
    }

    /// Candidates per step.
    pub fn width(self) -> u64 {
        match self {
            Kernel::Avx512 => 8,
            Kernel::NeonSha3 | Kernel::Neon => 2,
            Kernel::Hybrid => 3,
            Kernel::Portable => 1,
        }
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
            Kernel::NeonSha3 | Kernel::Hybrid => {
                use keccak::{Mix, Sha3x2};
                assert!(std::arch::is_aarch64_feature_detected!("sha3"));
                // SAFETY (each arm): FEAT_SHA3 is present (checked above).
                if self == Kernel::Hybrid {
                    at_word!(m.word, |W| unsafe { scan_sha3::<Mix<Sha3x2, u64>, W>(m, start, end) })
                } else {
                    at_word!(m.word, |W| unsafe { scan_sha3::<Sha3x2, W>(m, start, end) })
                }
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

#[cfg(target_arch = "aarch64")]
impl Candidates for keccak::Sha3x2 {
    const N: u64 = 2;
    #[inline(always)]
    fn nonces(n0: u64) -> Self {
        keccak::Sha3x2(std::arch::aarch64::uint64x2_t::nonces(n0))
    }
    #[inline(always)]
    fn clear(self, mask: u64) -> u32 {
        self.0.clear(mask)
    }
}

/// Lanes 0 .. A::N from the first type, the next B::N from the second.
impl<A: Candidates, B: Candidates> Candidates for keccak::Mix<A, B> {
    const N: u64 = A::N + B::N;
    #[inline(always)]
    fn nonces(n0: u64) -> Self {
        keccak::Mix(A::nonces(n0), B::nonces(n0.wrapping_add(A::N)))
    }
    #[inline(always)]
    fn clear(self, mask: u64) -> u32 {
        self.0.clear(mask) | self.1.clear(mask) << A::N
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
        // The lanes whose check word has the masked bits clear, limited to n0 ..= end.
        let left = end - n0;
        let mut hits = keccak::permute_word0(&s).clear(m.mask);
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

/// [`scan_lanes`] with the SHA3 extension's instructions ([`keccak::Sha3x2`] lanes).
///
/// # Safety
/// The CPU has FEAT_SHA3 (`is_aarch64_feature_detected!("sha3")`).
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "sha3")]
unsafe fn scan_sha3<L: Candidates, const W: usize>(m: &KeccakPow, start: u64, end: u64) -> Option<u64> {
    scan_lanes::<L, W>(m, start, end)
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

/// The process's CPU time so far (user + system), for the search note.
fn process_cpu_secs() -> f64 {
    // SAFETY: getrusage fills the zeroed struct.
    let mut ru: libc::rusage = unsafe { std::mem::zeroed() };
    unsafe { libc::getrusage(libc::RUSAGE_SELF, &mut ru) };
    let tv = |t: libc::timeval| t.tv_sec as f64 + t.tv_usec as f64 * 1e-6;
    tv(ru.ru_utime) + tv(ru.ru_stime)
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
                v > 64 && v < RATE && v.is_multiple_of(8) && r[state + v..state + 200].iter().all(|&b| b == 0)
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
    let note = bits >= NOTE_FROM_BITS;
    let cpu0 = if note { process_cpu_secs() } else { 0.0 };
    let t0 = std::time::Instant::now();
    let nonce = least(&m, bits);
    if note {
        // The least nonce n is the search's luck (n + 1 is geometric with mean 2^bits) and (n + 1)/secs its throughput
        // in situ, about the candidates scanned per second. cpu_util is the process's CPU time over the search's wall
        // time × threads: well below 1 means the workers were not running (other processes' load, a busy pool).
        let secs = t0.elapsed().as_secs_f64();
        let cpu = process_cpu_secs() - cpu0;
        let threads = rayon::current_num_threads();
        let mut load = [0f64; 3];
        // SAFETY: getloadavg writes at most 3 values into the array.
        unsafe { libc::getloadavg(load.as_mut_ptr(), 3) };
        let n = nonce.unwrap_or(u64::MAX);
        crate::runtime::measure::note(|| {
            format!(
                "note=pow bits={bits} nonce={n} luck={:.3} secs={secs:.4} mhash_per_s={:.1} kernel={:?} threads={threads} cpu_s={cpu:.3} cpu_util={:.2} load1={:.1}",
                (n as f64 + 1.0) / (1u64 << bits) as f64,
                (n as f64 + 1.0) / secs / 1e6,
                kernel(),
                cpu / (secs * threads as f64),
                load[0]
            )
        });
    }
    #[cfg(test)]
    if nonce.is_some() {
        HOOK_ANSWERS.with(|c| c.set(c.get() + 1));
    }
    nonce
}

#[cfg(test)]
thread_local! {
    /// Tests: how many times [`search_hook`] answered on this thread (it runs on the prover's thread), so a test can
    /// tell the hook engaged rather than declined.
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
/// `jt::prover` installs the hook for the whole process, so on magnetar's transcripts `grind_par` is `grind`. The
/// trait stays because BitZ's Round 1 (25 bits at r₁ = 17) must not fall back to the sequential scan silently: its
/// bound names the requirement, and its implementation installs the hook itself for transcripts made without
/// `jt::prover` (tests, benchmarks, wrappers that forward to it).
pub trait ParGrind: ProverTr {
    /// Exactly `ProverTr::grind(bits)` (same nonce, same bytes), searched with [`search_hook`].
    fn grind_par(&mut self, bits: u32);

    /// The NARG string's length so far, for the measurement hooks (`crate::runtime::measure`); `None` for a transcript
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

/// The least nonce in start ..= end of a `bits`-bit search at the transcript's state, scanned by `kernel` on the
/// calling thread (benchmarks).
pub fn scan_range(tr: &jt::P<jt::ProverState>, kernel: Kernel, bits: u32, start: u64, end: u64) -> Option<u64> {
    let (state, absorb) = sponge_state::read(&tr.0.duplex_sponge_state)?;
    kernel.scan(&KeccakPow::new(&state, absorb, bits)?, start, end)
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
mod kernel_tests {
    use super::*;
    use crate::protocol::TestRng;

    /// Every kernel of this host (the SHA3 ones on AArch64 with FEAT_SHA3, three and two candidates per step) finds the
    /// least accepted nonce of the scalar check: random states at every absorb position (the kernels are compiled per
    /// word; position 136 is the full rate), random ranges, every short range at a lane boundary, and the ranges that
    /// end on the last nonce and at u64::MAX.
    #[test]
    fn kernels_agree_with_the_scalar_check() {
        let mut rng = TestRng(0x90e2);
        let kernels = Kernel::available();
        assert!(kernels.contains(&Kernel::detect()) && kernels.contains(&Kernel::Portable));
        for pos in (0..=RATE).step_by(8) {
            let state: [u8; 200] = std::array::from_fn(|_| rng.next_u64() as u8);
            for bits in [1u32, 2, 3, 5, 8] {
                let m = KeccakPow::new(&state, pos, bits).unwrap();
                let accepts = |n: u64| m.check_word(n) & m.mask == 0;
                for k in &kernels {
                    for _ in 0..6 {
                        let start = rng.next_u64() % 1000;
                        let end = start + rng.next_u64() % 40;
                        assert_eq!(k.scan(&m, start, end), (start..=end).find(|&n| accepts(n)), "{k:?} absorb {pos} bits {bits} {start}..={end}");
                    }
                    for len in 0..9u64 {
                        assert_eq!(k.scan(&m, 24, 24 + len), (24..=24 + len).find(|&n| accepts(n)), "{k:?} len {len}");
                    }
                    let last = last_nonce(bits);
                    assert_eq!(k.scan(&m, last - 20, last), ((last - 20)..=last).find(|&n| accepts(n)), "{k:?}");
                    assert_eq!(k.scan(&m, u64::MAX - 9, u64::MAX), ((u64::MAX - 9)..=u64::MAX).find(|&n| accepts(n)), "{k:?}");
                }
            }
        }
    }

    /// The parallel search returns the oracle's least nonce (the transcript's own sponge, one copy per candidate).
    #[test]
    fn the_search_is_the_oracle_scan() {
        for i in 0..6usize {
            let t = transcript(format!("pow kernels {i}").as_bytes(), i % 4);
            for bits in [6u32, 10, 15] {
                assert_eq!(search_nonce(&t, bits), Some(search_nonce_oracle(&t, bits)), "transcript {i} bits {bits}");
            }
        }
    }
}
