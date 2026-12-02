//! The pair table of design C (specs/binary-jolt/bitz.md M16): MUL/MULHU pairs on equal operands, each proved by one
//! unsigned product, and the honest Magnetar prover's choice of (ℓ, ℓ′).
//!
//! **Slots.** 2^ℓ′ slots in two halves of 2^(ℓ′−1): slot j of the low half is the MUL of pair j and slot j + 2^(ℓ′−1)
//! its MULHU (the pair bit is the top row bit). Slot j points at its cycle τ′(j); τ′ is the only committed data (P.T,
//! 32 bits per slot). The Router reads x, y, w and k at τ′(j).
//!
//! **Honest pairing** ([`find_pairs`]). A MUL and a MULHU with the same (rv1, rv2) values are paired: in cycle order,
//! each operation takes the earliest unmatched partner of the other kind with its operands. The live pairs are made
//! even (the one with the largest MUL cycle is dropped back to the single table), and the remaining rows of each half
//! are copies of pair 0. Their number is even, so every cycle keeps the coverage parity of its one real slot. The
//! single table holds every other M cycle.
//!
//! **Choice** ([`choose`]). A run without M cycles takes no M table at all (ℓ = ℓ′ = [`NO_TABLE`], whatever the
//! image's operation set). Otherwise the prover takes a pair table only where it pays: enough pairs ([`MIN_PAIRS`], a
//! quarter of the M cycles) and fewer committed M bits than the single table alone. The verifier admits any (ℓ, ℓ′)
//! its M block accepts (`stage::multiplication::check`); this is the honest prover's policy, not a rule of the
//! protocol. The choice needs only the number of M cycles and of pairs, which [`count_pairs`] takes without matching;
//! the pairs themselves are matched once, by [`split`], for a run that takes the table.
//!
//! **Benchmark switch.** `MAGNETAR_NO_PAIRS` (any value) turns pairing off: the prover then proves every run without a
//! pair table, as before design C. It is read once per process. It changes only the prover's choice of (ℓ, ℓ′), which
//! the parameter set carries; the verifier is unaffected.

use super::{choose_l, L_MIN, NO_TABLE};
use crate::zkvm::columns::Component;
use crate::zkvm::prover::exec::{CycleJ, RunJ};
use crate::zkvm::rom::MOp;
use crate::zkvm::witness::{transpose64, Planes};
use rayon::prelude::*;
use std::sync::OnceLock;

/// Fewest live pairs worth a pair table: below this, the table's fixed costs (its Router row point over every cycle,
/// its tree, BitZ at 2^(L_MIN+7) bits) exceed what it saves.
pub const MIN_PAIRS: usize = 64;

/// One M cycle of the run, in cycle order: its index t, its `mop` and its operands (rv1, rv2) as in `CycleJ`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct MRecord {
    pub t: u32,
    pub mop: u16,
    pub rv1: u64,
    pub rv2: u64,
}

/// The M cycles of a run (`mop != 0`), in cycle order.
pub fn records(run: &RunJ) -> Vec<MRecord> {
    records_of(&run.cycles)
}

/// [`records`] of a run's cycles.
pub fn records_of(cycles: &[CycleJ]) -> Vec<MRecord> {
    cycles
        .iter()
        .enumerate()
        .filter(|(_, c)| c.mop != 0)
        .map(|(t, c)| MRecord { t: t as u32, mop: c.mop, rv1: c.rv1, rv2: c.rv2 })
        .collect()
}

fn mul() -> u16 {
    1 << MOp::Mul.mop_bit()
}

fn mulhu() -> u16 {
    1 << MOp::Mulhu.mop_bit()
}

/// A MUL or MULHU as the matcher keeps it: its operands, its record's index in the M records, whether it is the MULHU.
type Op = (u64, u64, u32, bool);

/// The sequential rule on one operand key's operations in cycle order: the unmatched operations wait in a FIFO (all of
/// one kind); an operation of the other kind takes the FIFO's front, else it joins the FIFO. Pairs (MUL, MULHU) of
/// record indices.
fn match_key(group: &[Op]) -> impl Iterator<Item = (u32, u32)> {
    let pair = |a: &Op, b: &Op| if a.3 { (b.2, a.2) } else { (a.2, b.2) };
    // Almost every key holds one MUL and one MULHU (the lo/hi halves of one product): no queue for those.
    let (two, more) = match group {
        [a, b] => ((a.3 != b.3).then(|| pair(a, b)), None),
        [_] => (None, None),
        _ => {
            let (mut out, mut queue, mut head) = (Vec::new(), Vec::<&Op>::new(), 0);
            for o in group {
                if head < queue.len() && queue[head].3 != o.3 {
                    out.push(pair(queue[head], o));
                    head += 1;
                } else {
                    if head == queue.len() {
                        queue.clear();
                        head = 0;
                    }
                    queue.push(o);
                }
            }
            (None, Some(out))
        }
    };
    two.into_iter().chain(more.into_iter().flatten())
}

/// The MULs and MULHUs of the M records, partitioned by a hash of their operand key, so that each of the 2^`bits`
/// buckets holds whole keys. The records are cut into consecutive chunks, and each chunk places its operations bucket
/// by bucket in record order (a counting sort): reading a bucket chunk by chunk gives its operations in cycle order.
///
/// Precondition: fewer than 2^32 records. Record indices and bucket offsets are `u32`, and `u32::MAX` is the
/// no-partner sentinel of the matching; admission bounds a run's M records at 2^31.
struct Buckets {
    bits: u32,
    /// Per chunk: its operations by bucket, and the 2^`bits` + 1 offsets of the buckets in them.
    chunks: Vec<(Vec<Op>, Vec<u32>)>,
}

impl Buckets {
    /// About a thousand operations per bucket (at most 2^12 buckets), a chunk per thread (at least 2^14 records).
    fn new(recs: &[MRecord]) -> Self {
        let chunk = recs.len().div_ceil(rayon::current_num_threads()).max(1 << 14);
        Self::with(recs, chunk, (recs.len() >> 10).max(1).ilog2().min(12))
    }

    fn with(recs: &[MRecord], chunk: usize, bits: u32) -> Self {
        let (mul, mulhu) = (mul(), mulhu());
        let nb = 1usize << bits;
        // The top bits of a multiplicative hash; the load balance, not the result, depends on it.
        let bucket = |r: &MRecord| {
            let h = (r.rv1.wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ r.rv2).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            h.checked_shr(64 - bits).unwrap_or(0) as usize
        };
        let chunks = recs
            .par_chunks(chunk)
            .enumerate()
            .map(|(c, part)| {
                let ops_of = || part.iter().enumerate().filter(|(_, r)| r.mop == mul || r.mop == mulhu);
                let mut off = vec![0u32; nb + 1];
                for (_, r) in ops_of() {
                    off[bucket(r) + 1] += 1;
                }
                let mut sum = 0;
                for o in off.iter_mut() {
                    sum += *o;
                    *o = sum;
                }
                let mut at = off.clone();
                let mut ops = vec![(0, 0, 0, false); off[nb] as usize];
                for (i, r) in ops_of() {
                    let b = bucket(r);
                    ops[at[b] as usize] = (r.rv1, r.rv2, (c * chunk + i) as u32, r.mop == mulhu);
                    at[b] += 1;
                }
                (ops, off)
            })
            .collect();
        Buckets { bits, chunks }
    }

    /// Sums `f` over every operand key's operations (in cycle order), the buckets in parallel.
    fn per_key(&self, f: impl Fn(&[Op]) -> usize + Sync) -> usize {
        (0..1usize << self.bits)
            .into_par_iter()
            .map_init(Vec::new, |ops: &mut Vec<Op>, b| {
                ops.clear();
                for (part, off) in &self.chunks {
                    ops.extend_from_slice(&part[off[b] as usize..off[b + 1] as usize]);
                }
                // Record indices are distinct, so this groups each key's operations and keeps them in cycle order.
                ops.sort_unstable();
                ops.chunk_by(|a, b| (a.0, a.1) == (b.0, b.1)).map(&f).sum::<usize>()
            })
            .sum()
    }
}

/// The honest pairs (deterministic) of the M cycles `recs` (in cycle order): MUL = `mop == 1 << MOp::Mul.mop_bit()`,
/// MULHU likewise; every other operation is a single. Rule: walk the records in cycle order; per operand key (rv1, rv2)
/// keep a FIFO of unmatched operations (they are all of one kind); an operation whose key's FIFO holds the other kind
/// matches the FIFO's front (the earliest unmatched), else it is appended. Pairs are returned as (MUL cycle, MULHU
/// cycle) sorted by the MUL cycle; if their number is odd, the pair with the largest MUL cycle is dropped (both its
/// cycles become singles).
///
/// Matching only happens inside a key, so the rule runs per key, in parallel: the operations are partitioned by key
/// ([`Buckets`]), each key's operations go through [`match_key`] in cycle order, and each MUL found records its MULHU;
/// the pairs are then read off in record order, which is the order of the MUL cycles.
///
/// Precondition: fewer than 2^32 records. Record indices and bucket offsets are `u32`, and `u32::MAX` is the
/// no-partner sentinel of the matching; admission bounds a run's M records at 2^31.
pub fn find_pairs(recs: &[MRecord]) -> Vec<(u32, u32)> {
    let _s = crate::runtime::measure::span("m.pairs.find");
    pairs_in(recs, &Buckets::new(recs))
}

fn pairs_in(recs: &[MRecord], buckets: &Buckets) -> Vec<(u32, u32)> {
    use std::sync::atomic::{AtomicU32, Ordering::Relaxed};
    debug_assert!(recs.windows(2).all(|w| w[0].t < w[1].t), "M records in cycle order");
    const NONE: u32 = u32::MAX;
    // The MULHU record of each paired MUL record.
    let partner: Vec<AtomicU32> = (0..recs.len()).into_par_iter().map(|_| AtomicU32::new(NONE)).collect();
    let found = buckets.per_key(|key| match_key(key).map(|(m, h)| partner[m as usize].store(h, Relaxed)).count());
    let mut pairs: Vec<(u32, u32)> = partner
        .par_iter()
        .zip(recs.par_iter())
        .filter_map(|(h, r)| {
            let h = h.load(Relaxed);
            (h != NONE).then(|| (r.t, recs[h as usize].t))
        })
        .collect();
    debug_assert_eq!(pairs.len(), found);
    if pairs.len() % 2 == 1 {
        pairs.pop();
    }
    pairs
}

/// The number of [`find_pairs`]'s pairs, without matching them. Per operand key the FIFO rule pairs min(#MUL, #MULHU)
/// operations of each kind (its FIFO only ever holds the surplus of one kind), so the count is that sum over the keys,
/// made even.
///
/// Precondition: fewer than 2^32 records. Record indices and bucket offsets are `u32`, and `u32::MAX` is the
/// no-partner sentinel of the matching; admission bounds a run's M records at 2^31.
pub fn count_pairs(recs: &[MRecord]) -> usize {
    let _s = crate::runtime::measure::span("m.pairs.count");
    let raw = Buckets::new(recs).per_key(|key| {
        let mulhus = key.iter().filter(|o| o.3).count();
        mulhus.min(key.len() - mulhus)
    });
    raw & !1
}

/// The honest (ℓ, ℓ′) of a run and its live pairs p ([`NO_TABLE`] and 0 without a pair table).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Choice {
    pub l: usize,
    pub lp: usize,
    pub p: usize,
}

/// Whether the honest prover pairs: `false` iff the environment variable `MAGNETAR_NO_PAIRS` is set (the benchmark
/// switch of the module doc), read once per process, so both passes of one proof see the same decision.
pub fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("MAGNETAR_NO_PAIRS").is_none())
}

/// The committed M bits that pairing changes (the G components' widths): the single table's 2^ℓ rows of Q and T (96
/// bits each) and, with ℓ′, 2^ℓ′ pair slots (32 bits each). The general-row prefix (R, C1..C4 on 2^ℓ_g rows,
/// `prefix`) is the same with or without pairs, since pairs take only MUL and MULHU, so it cancels from the comparison.
fn committed_bits(l: usize, lp: usize) -> usize {
    let row: usize = Component::M_ROW.iter().filter(|c| !c.is_m_general()).map(|c| 1usize << c.log_width()).sum();
    let slot = 1usize << Component::PT.log_width();
    (row << l) + if lp == NO_TABLE { 0 } else { slot << lp }
}

/// The honest (ℓ, ℓ′) and pair count for a run with T = 2^n cycles, operation set `ops` and these M cycles
/// ([`choose_with`] with [`enabled`]).
pub fn choose(n: usize, ops: u16, recs: &[MRecord]) -> Choice {
    choose_with(enabled(), n, ops, recs)
}

/// [`choose`] with pairing on or off. A run without M cycles has no M table: (ℓ, ℓ′) = ([`NO_TABLE`], [`NO_TABLE`]) for
/// every `ops` (the empty-run rule, on the run's M cycles only). Otherwise `choose_n` admitted the M cycles in one
/// table of ℓ0 = `choose_l(n, ops, count)` rows. Unpaired (ℓ0, no pair table) if pairing is off, `ops` lacks MUL or
/// MULHU, the pairs p ([`count_pairs`]) are fewer than [`MIN_PAIRS`] or than a quarter of the M cycles (M16.1's
/// heuristic), or ℓ′ = max(L_MIN, 1 + ⌈log2 p⌉) exceeds n. Else the single table takes the singles at
/// ℓ = `choose_l(n, ops, max(1, singles))` (L_MIN on a fully paired run), and the pair table is taken iff the committed
/// M bits strictly decrease, 32·2^ℓ′ + 96·2^ℓ < 96·2^ℓ0 (G's components are powers of two placed largest first, so
/// fewer bits never raise n_G; the general-row prefix cancels, see [`committed_bits`]).
pub fn choose_with(enabled: bool, n: usize, ops: u16, recs: &[MRecord]) -> Choice {
    if recs.is_empty() {
        return Choice { l: NO_TABLE, lp: NO_TABLE, p: 0 };
    }
    let l0 = choose_l(n, ops, recs.len()).expect("choose_n admits the M table");
    let unpaired = || Choice { l: l0, lp: NO_TABLE, p: 0 };
    let both = mul() | mulhu();
    if !enabled || ops & both != both {
        return unpaired();
    }
    // p <= min(#MUL, #MULHU): the thresholds cannot hold below that bound, and the count is not needed.
    let (muls, mulhus) = recs.par_iter().map(|r| ((r.mop == mul()) as usize, (r.mop == mulhu()) as usize)).reduce(|| (0, 0), |a, b| (a.0 + b.0, a.1 + b.1));
    let most = muls.min(mulhus);
    if most < MIN_PAIRS || 4 * most < recs.len() {
        return unpaired();
    }
    let p = count_pairs(recs);
    if p < MIN_PAIRS || 4 * p < recs.len() {
        return unpaired();
    }
    let lp = L_MIN.max(1 + p.next_power_of_two().trailing_zeros() as usize);
    if lp > n {
        return unpaired();
    }
    // The empty-run rule applies to the run's M cycles only, never to the singles: a fully paired run keeps a single
    // table of L_MIN padding rows (a pair table needs an M table).
    let l = choose_l(n, ops, (recs.len() - 2 * p).max(1)).expect("fewer singles than M cycles fit");
    if committed_bits(l, lp) >= committed_bits(l0, NO_TABLE) {
        return unpaired();
    }
    Choice { l, lp, p }
}

/// The single table's M cycles and the pair table, from the M cycles `recs` and their `cycles` (in cycle order,
/// together) of a run of `t_len` = T = 2^n cycles. With `lp == NO_TABLE` every M cycle is a single and there is no pair
/// table. Otherwise the pairs are [`find_pairs`]'s, which must number `MIN_PAIRS..=2^(lp−1)` with at most 2^l singles;
/// returns the singles' τ and their own cycles (records and cycles filtered with the same index set) and
/// [`PairTable::honest`] over the T cycles.
#[allow(clippy::type_complexity)]
pub fn split<C: Copy + Send + Sync>(
    recs: &[MRecord],
    cycles: &[C],
    lp: usize,
    l: usize,
    t_len: usize,
) -> Result<(Vec<u32>, Vec<C>, Option<PairTable>), String> {
    if recs.len() != cycles.len() {
        return Err(format!("{} M records for {} M cycles", recs.len(), cycles.len()));
    }
    if recs.last().is_some_and(|r| r.t as usize >= t_len) {
        return Err(format!("an M cycle beyond the run's {t_len} cycles"));
    }
    if lp == NO_TABLE {
        return Ok((recs.iter().map(|r| r.t).collect(), cycles.to_vec(), None));
    }
    let _s = crate::runtime::measure::span("m.pairs.split");
    let pairs = find_pairs(recs);
    let p = pairs.len();
    if p < MIN_PAIRS || p > 1 << (lp - 1) {
        return Err(format!("{p} pairs for a pair table of 2^{lp} slots"));
    }
    let singles = recs.len() - 2 * p;
    if singles > 1 << l {
        return Err(format!("{singles} single M cycles for 2^{l} M rows"));
    }
    let table = PairTable::honest(&pairs, lp, t_len);
    // The table's mcov is the set of the paired cycles (each live pair's two cycles once, pair 0's copies even).
    let paired = &table.mcov;
    let (tau, kept): (Vec<u32>, Vec<C>) = recs
        .par_iter()
        .zip(cycles.par_iter())
        .filter(|(r, _)| (paired[r.t as usize / 64] >> (r.t % 64)) & 1 == 0)
        .map(|(r, c)| (r.t, *c))
        .unzip();
    debug_assert_eq!(tau.len(), singles);
    Ok((tau, kept, Some(table)))
}

/// The pair table: τ′ of every slot, the number of live pairs and the table's coverage of the run's cycles.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PairTable {
    /// log2 of the slots.
    pub lp: usize,
    /// Live pairs (the rest of each half is copies of pair 0).
    pub m: usize,
    /// τ′(j) for every slot: the MULs of the pairs, then their MULHUs.
    pub tau: Vec<u32>,
    /// mcov of this table alone over the run's T cycles: the parity of #{j : τ′(j) = t}, i.e. every live pair's two
    /// cycles once (the copies of pair 0 come in an even number).
    pub mcov: Vec<u64>,
}

impl PairTable {
    /// The honest pair table of `pairs` (an even number, at most 2^(lp−1), cycles below `t_len`) with 2^lp slots, and
    /// its mcov over `t_len` = T cycles.
    pub fn honest(pairs: &[(u32, u32)], lp: usize, t_len: usize) -> Self {
        assert!(lp != NO_TABLE, "a pair table of 2^lp slots");
        let half = 1usize << (lp - 1);
        let m = pairs.len();
        assert!(m >= 2 && m.is_multiple_of(2) && m <= half, "pair table: {m} pairs for {half} rows");
        let mut tau = vec![0u32; 2 * half];
        let (lo, hi) = tau.split_at_mut(half);
        lo.par_iter_mut().zip(hi.par_iter_mut()).enumerate().for_each(|(j, (a, b))| {
            let p = if j < m { pairs[j] } else { pairs[0] };
            (*a, *b) = p;
        });
        // Only the live pairs: pair 0's copies (an even number per half) cancel in the parity.
        use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
        let bits: Vec<AtomicU64> = (0..t_len.div_ceil(64)).map(|_| AtomicU64::new(0)).collect();
        pairs.par_iter().with_min_len(1 << 12).for_each(|&(a, b)| {
            for t in [a, b] {
                assert!((t as usize) < t_len, "a paired cycle beyond the run's {t_len} cycles");
                bits[t as usize / 64].fetch_xor(1 << (t % 64), Relaxed);
            }
        });
        let mcov = bits.into_iter().map(AtomicU64::into_inner).collect();
        PairTable { lp, m, tau, mcov }
    }

    /// The pair circuit's planes (`Circuit::pair_table`): bit f of τ′(j) in column f.
    pub fn planes(&self) -> Planes {
        planes_of(&self.tau)
    }
}

/// The pair circuit's planes of any τ′ (2^ℓ′ >= 64 slots): bit f of τ′(j) in column f.
pub fn planes_of(tau: &[u32]) -> Planes {
    let words = tau.len() / 64;
    let mut chunk = vec![0u64; words * 32];
    chunk.par_chunks_mut(32).enumerate().for_each(|(w, out)| {
        let mut m = [0u64; 64];
        for (i, mi) in m.iter_mut().enumerate() {
            *mi = tau[64 * w + i] as u64;
        }
        transpose64(&mut m);
        out.copy_from_slice(&m[..32]);
    });
    Planes::dense(32, words, chunk)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::protocol::TestRng;
    use crate::subprotocols::mtable::mcov_of;

    fn op(o: MOp) -> u16 {
        1 << o.mop_bit()
    }

    fn rec(t: u32, o: MOp, rv1: u64, rv2: u64) -> MRecord {
        MRecord { t, mop: op(o), rv1, rv2 }
    }

    /// The sequential rule, written directly: one FIFO per key in a map, walked once in cycle order.
    fn naive(recs: &[MRecord]) -> Vec<(u32, u32)> {
        let mut fifo: std::collections::HashMap<(u64, u64), std::collections::VecDeque<(u32, bool)>> = Default::default();
        let mut pairs = Vec::new();
        for r in recs {
            let hu = if r.mop == op(MOp::Mul) {
                false
            } else if r.mop == op(MOp::Mulhu) {
                true
            } else {
                continue;
            };
            let q = fifo.entry((r.rv1, r.rv2)).or_default();
            match q.front() {
                Some(&(u, k)) if k != hu => {
                    q.pop_front();
                    pairs.push(if hu { (u, r.t) } else { (r.t, u) });
                }
                _ => q.push_back((r.t, hu)),
            }
        }
        pairs.sort_unstable();
        if pairs.len() % 2 == 1 {
            pairs.pop();
        }
        pairs
    }

    fn next(rng: &mut TestRng, k: u64) -> u64 {
        rng.next_u64() % k
    }

    /// `len` random M records (mostly MUL and MULHU) on `keys` operand keys, in cycle order.
    fn random_recs(rng: &mut TestRng, len: usize, keys: u64) -> Vec<MRecord> {
        let kinds = [MOp::Mul, MOp::Mulhu, MOp::Mulh, MOp::Divu, MOp::Mulw];
        let mut t = 0u32;
        (0..len)
            .map(|_| {
                t += 1 + next(rng, 3) as u32;
                let o = kinds[if next(rng, 8) == 0 { 2 + next(rng, 3) as usize } else { next(rng, 2) as usize }];
                let k = next(rng, keys);
                rec(t, o, k % 7, k / 7)
            })
            .collect()
    }

    #[test]
    fn find_pairs_is_the_sequential_rule() {
        for seed in 0..64u64 {
            let mut rng = TestRng(0x9a17 + seed);
            let len = 1 + next(&mut rng, 3000) as usize;
            let keys = 1 + next(&mut rng, 40);
            let recs = random_recs(&mut rng, len, keys);
            let want = naive(&recs);
            assert_eq!(find_pairs(&recs), want, "seed {seed}");
            assert_eq!(count_pairs(&recs), want.len(), "seed {seed}: the count is the matcher's");
            // Any partition: a key's operations straddle chunks, a bucket holds one key or many.
            for (chunk, bits) in [(1, 0), (7, 3), (64, 1), (500, 6), (len, 12)] {
                assert_eq!(pairs_in(&recs, &Buckets::with(&recs, chunk, bits)), want, "seed {seed}, chunk {chunk}, bits {bits}");
            }
        }
    }

    #[test]
    fn find_pairs_at_scale() {
        // 300,000 records on 60,000 keys (a few operations per key): the default partition and one of 19 chunks
        // into 256 buckets.
        let mut rng = TestRng(0x5ca1e);
        let recs = random_recs(&mut rng, 300_000, 60_000);
        let want = naive(&recs);
        assert!(want.len() > 80_000, "{} pairs", want.len());
        assert_eq!(find_pairs(&recs), want);
        assert_eq!(pairs_in(&recs, &Buckets::with(&recs, 1 << 14, 8)), want);
        assert_eq!(count_pairs(&recs), want.len());
    }

    #[test]
    fn find_pairs_hand_cases() {
        use MOp::{Mul, Mulhu};
        // More MULs than MULHUs on one key: the earliest MULs pair, in order; 2 pairs (even) stay.
        let r = [rec(0, Mul, 1, 2), rec(1, Mul, 1, 2), rec(2, Mul, 1, 2), rec(3, Mulhu, 1, 2), rec(4, Mulhu, 1, 2)];
        assert_eq!(find_pairs(&r), vec![(0, 3), (1, 4)]);
        // Swapped operands are another key.
        let r = [rec(0, Mul, 1, 2), rec(1, Mulhu, 2, 1), rec(2, Mul, 3, 4), rec(3, Mulhu, 4, 3)];
        assert!(find_pairs(&r).is_empty());
        // Two MULs, then two MULHUs on one key, straddling t = 2^16 (where a chunked pass would split them): the
        // first MUL takes the first MULHU and the second MUL the second, in cycle order across the boundary.
        let t0 = (1u32 << 16) - 1;
        let r = [rec(t0, Mul, 9, 9), rec(t0 + 1, Mul, 9, 9), rec(t0 + 2, Mulhu, 9, 9), rec(t0 + 3, Mulhu, 9, 9)];
        assert_eq!(find_pairs(&r), vec![(t0, t0 + 2), (t0 + 1, t0 + 3)]);
        // A MULHU before its MUL pairs too (each takes the earliest unmatched partner of the other kind).
        let r = [rec(0, Mulhu, 5, 6), rec(1, Mul, 5, 6), rec(2, Mul, 7, 7), rec(3, Mulhu, 7, 7)];
        assert_eq!(find_pairs(&r), vec![(1, 0), (2, 3)]);
        // An odd count drops the pair with the largest MUL cycle (both its cycles become singles).
        let r = [rec(0, Mul, 1, 1), rec(1, Mulhu, 1, 1), rec(2, Mulhu, 2, 2), rec(5, Mul, 2, 2), rec(3, Mul, 3, 3), rec(4, Mulhu, 3, 3)];
        let mut sorted = r;
        sorted.sort_by_key(|r| r.t);
        assert_eq!(find_pairs(&sorted), vec![(0, 1), (3, 4)]);
        // Other M operations never pair.
        let r = [rec(0, MOp::Mulh, 1, 1), rec(1, Mulhu, 1, 1), rec(2, Mul, 1, 1)];
        assert!(find_pairs(&r).is_empty(), "one pair, dropped as odd");
    }

    /// `pairs` MUL/MULHU pairs on distinct operands (cycles 0, 1, 2, ...), then `singles` lone MULs.
    fn shaped(pairs: usize, singles: usize) -> Vec<MRecord> {
        let mut recs = Vec::with_capacity(2 * pairs + singles);
        for i in 0..pairs as u64 {
            recs.push(rec(recs.len() as u32, MOp::Mul, i, 3));
            recs.push(rec(recs.len() as u32, MOp::Mulhu, i, 3));
        }
        for i in 0..singles as u64 {
            recs.push(rec(recs.len() as u32, MOp::Mul, i, 5));
        }
        recs
    }

    const P_MUL: u16 = 0x0009;

    fn ch(n: usize, recs: &[MRecord]) -> (usize, usize) {
        let c = choose_with(true, n, P_MUL, recs);
        assert_eq!(c.p, if c.lp == NO_TABLE { 0 } else { find_pairs(recs).len() });
        (c.l, c.lp)
    }

    #[test]
    fn choose_thresholds_and_the_cost_rule() {
        let n = 20;
        // MIN_PAIRS: 63 raw pairs (62 live) do not pair.
        assert_eq!(find_pairs(&shaped(63, 0)).len(), 62);
        assert_eq!(ch(n, &shaped(63, 0)), (8, NO_TABLE));
        // 64 pairs of 128 M cycles (fully paired) stay unpaired by the cost rule: 24,576 < 32,768 bits (96 bits per
        // single row, 32 per pair slot). (With 64 pairs, 4p >= count keeps the run at ℓ0 = L_MIN, so the cost rule, not
        // MIN_PAIRS, decides at 64.)
        assert_eq!(ch(n, &shaped(64, 0)), (8, NO_TABLE));
        assert_eq!((committed_bits(8, NO_TABLE), committed_bits(8, 8)), (24_576, 32_768));
        // The least pairing run: 66 pairs and 130 singles (262 M cycles, 4p = 264): ℓ0 = 9 -> (ℓ, ℓ′) = (8, 8).
        assert_eq!(ch(n, &shaped(66, 130)), (8, 8));
        // 4p < count by one cycle.
        assert_eq!(ch(n, &shaped(66, 133)), (9, NO_TABLE));
        // 130 pairs of 512 pair: 49,152 -> 40,960 bits, (ℓ, ℓ′) = (8, 9); one more single and 4p < count.
        assert_eq!(ch(n, &shaped(130, 252)), (8, 9));
        assert_eq!((committed_bits(9, NO_TABLE), committed_bits(8, 9)), (49_152, 40_960));
        assert_eq!(ch(n, &shaped(130, 261)), (10, NO_TABLE));
        // A large fully paired run (p256's shape): 29,746 pairs, no single: ℓ′ = 16, ℓ = L_MIN.
        assert_eq!(ch(19, &shaped(29_746, 0)), (L_MIN, 16));
        // secp256k1's shape: 11,940 pairs and one single among 23,881 M cycles.
        assert_eq!(ch(18, &shaped(11_940, 1)), (8, 15));
        // An empty run: no M table for any operation set (the empty-run rule), pairing on or off; `choose_l` alone
        // still gives L_MIN for ops != 0 (`choose_n`'s admission).
        let empty = Choice { l: NO_TABLE, lp: NO_TABLE, p: 0 };
        assert_eq!(ch(n, &[]), (NO_TABLE, NO_TABLE));
        for (on, ops) in [(true, 0), (true, P_MUL), (false, P_MUL), (true, crate::zkvm::rom::MOP_ALL)] {
            assert_eq!(choose_with(on, n, ops, &[]), empty, "ops {ops:#x}, pairing {on}");
        }
        assert_eq!(choose(n, P_MUL, &[]), empty);
        assert_eq!(choose_l(n, P_MUL, 0), Some(L_MIN));
        // A fully paired run keeps its single table of padding rows (p256's shape above: (L_MIN, 16)), and 64 pairs of
        // 128 M cycles stay in one table: the empty-run rule reads the run's M cycles, never the singles'.
        assert_eq!(ch(n, &shaped(64, 0)), (L_MIN, NO_TABLE));
        // ops without MULHU (or MUL): no pair table.
        assert_eq!(choose_with(true, n, 0x0001 | 0x0002, &shaped(1000, 0)).lp, NO_TABLE);
        // Pairing off (MAGNETAR_NO_PAIRS): the unpaired ℓ.
        let c = choose_with(false, 19, P_MUL, &shaped(29_746, 0));
        assert_eq!((c.l, c.lp, c.p), (16, NO_TABLE, 0));
    }

    /// The honest (ℓ, ℓ′, ℓ_g) across the stack: a fully paired run (p256's shape: no single) keeps a single table of
    /// L_MIN padding rows and the least prefix, (8, 16, 6); a run without M cycles has none of the three, (0, 0, 0);
    /// unpaired runs take ℓ_g from their general singles, 64 or 65 of them at the boundary of L_G_MIN (ℓ_g = 6 / 7).
    #[test]
    fn the_prefix_follows_the_general_singles() {
        use crate::subprotocols::mtable::prefix::choose_l_g;
        let lll = |n: usize, ops: u16, recs: &[MRecord]| {
            let c = choose_with(true, n, ops, recs);
            (c.l, c.lp, choose_l_g(c.l, recs))
        };
        assert_eq!(lll(19, P_MUL, &shaped(29_746, 0)), (L_MIN, 16, 6));
        for ops in [0, P_MUL, crate::zkvm::rom::MOP_ALL] {
            assert_eq!(lll(19, ops, &[]), (NO_TABLE, NO_TABLE, NO_TABLE), "an empty run, ops {ops:#x}");
        }
        let divs = |count: usize, muls: usize| -> Vec<MRecord> {
            let mut recs: Vec<MRecord> = (0..count as u32).map(|t| rec(t, MOp::Divu, t as u64, 3)).collect();
            recs.extend((0..muls as u32).map(|i| rec(count as u32 + i, MOp::Mul, i as u64, 5)));
            recs
        };
        let full = crate::zkvm::rom::MOP_ALL;
        assert_eq!(lll(20, full, &divs(64, 900)), (10, NO_TABLE, 6));
        assert_eq!(lll(20, full, &divs(65, 1000)), (11, NO_TABLE, 7));
        // recover-ecdsa's shape: 572 MULH singles among paired MUL/MULHU: ℓ_g = 10.
        let mut recs = shaped(25_000, 1_000);
        let at = recs.len() as u32;
        recs.extend((0..572u32).map(|i| rec(at + i, MOp::Mulh, i as u64, 9)));
        let (l, lp, l_g) = lll(20, full, &recs);
        assert_eq!((lp, l_g), (16, 10));
        assert!(l >= l_g, "ℓ_g <= ℓ");
    }

    #[test]
    fn split_covers_each_m_cycle_once() {
        let t_len = 1usize << 12;
        let check = |recs: &[MRecord], l: usize, lp: usize| {
            let (mut tau, kept, table) = split(recs, recs, lp, l, t_len).unwrap();
            let table = table.unwrap();
            assert!(tau.iter().zip(&kept).all(|(&t, r)| r.t == t), "records and cycles stay together");
            assert!(tau.windows(2).all(|w| w[0] < w[1]));
            assert_eq!(table.tau.len(), 1 << lp);
            assert_eq!(table.mcov, mcov_of(&table.tau, t_len));
            tau.resize(1 << l, (t_len - 1) as u32);
            let both: Vec<u64> = mcov_of(&tau, t_len).iter().zip(&table.mcov).map(|(a, b)| a ^ b).collect();
            // The unpaired coverage: every M cycle once, and T − 1 with the parity of the unpaired padding.
            let mut all: Vec<u32> = recs.iter().map(|r| r.t).collect();
            let l0 = L_MIN.max(all.len().next_power_of_two().trailing_zeros() as usize);
            all.resize(1 << l0, (t_len - 1) as u32);
            assert_eq!(both, mcov_of(&all, t_len));
            // Planes: bit f of τ′(j) at column f.
            let planes = table.planes();
            assert_eq!((planes.z_cols, planes.words * 64), (32, 1 << lp));
            for j in [0, 1, (1 << lp) - 1] {
                let got = (0..32).fold(0u32, |a, f| a | (((planes.word(f, j / 64) >> (j % 64)) & 1) as u32) << f);
                assert_eq!(got, table.tau[j]);
            }
        };
        // 127 raw pairs and 5 other M cycles (odd count: one pair dropped), then fully paired (zero singles).
        let mut recs = shaped(127, 0);
        for i in 0..5u64 {
            recs.push(rec(recs.len() as u32, MOp::Divu, i, 1));
        }
        assert_eq!(find_pairs(&recs).len(), 126);
        check(&recs, 8, 8);
        check(&shaped(128, 0), 8, 8);
        check(&shaped(129, 1), 8, 9);
        // Refusals: too few pairs for the threshold or too many for the slots, too many singles.
        assert!(split(&shaped(60, 0), &shaped(60, 0), 8, 8, t_len).is_err());
        assert!(split(&shaped(200, 0), &shaped(200, 0), 8, 8, t_len).is_err());
        assert!(split(&shaped(100, 300), &shaped(100, 300), 8, 8, t_len).is_err());
        // An M cycle beyond the run's T cycles.
        let recs = shaped(128, 0);
        assert!(split(&recs, &recs, 8, 8, recs.last().unwrap().t as usize).is_err());
        // No pair table: every M cycle is a single.
        let recs = shaped(100, 3);
        let (tau, kept, table) = split(&recs, &recs, NO_TABLE, 8, t_len).unwrap();
        assert_eq!((tau.len(), kept.len(), table), (203, 203, None));
    }
}
