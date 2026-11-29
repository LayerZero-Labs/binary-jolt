//! Bounded pool of large prover tables.
//!
//! Stages build tables of hundreds of MB and drop them a few rounds later. Above a size the
//! system allocator maps every block afresh (and unmaps it when freed), so every stage paid the
//! kernel's zero fill of its pages on first touch: on macOS above 128 MiB, one fault per 16 KiB
//! (about half a million per 2^24 proof, most of them in the DL, tree and Twist tables); with
//! glibc from 32 MiB on (a request of 32 MiB plus the allocator's header exceeds the largest mmap
//! threshold), which covers the 2^21 .. 2^23-entry tables of a 2^24 proof. Tables given back here
//! keep their pages for later requests, up to one byte budget over all element types. A large
//! request the pool cannot serve first releases at least its own size of pooled tables
//! ([`make_room`]), so the pool does not add to the memory peak those tables set. The frontend's
//! last stage empties the pool (`clear`; a [`Session`] guard does it on every exit).
//!
//! **Under [`RoomAllocator`].** A binary that installs it as its global allocator (the benchmark
//! binaries do) gets a stronger rule: the allocator counts the live bytes of every large
//! allocation, pooled tables included, and their high-water mark, and before any large
//! allocation (in the pool or not) that would raise the mark it releases pooled tables until the
//! allocation fits under it. Pooled tables then only fill the headroom below the peak that live
//! tables reached, never raise it, so the budget can be large ([`MAX_BYTES_UNDER_MARK`]) and
//! `make_room` steps aside.
//!
//! **Invariant.** A table handed out may hold stale values, so a taker writes every entry before
//! reading it; and every table given back has `[0, len)` initialized (a `set_len` claims only
//! entries that were written), because `take` exposes that prefix to its next user.
//!
//! | request | length | contents |
//! |---|---|---|
//! | [`take`] | `len` | a pooled table's stale values (a short one's tail zero-filled), or fresh zeros |
//! | [`collect`] | `len` | `f(0), .., f(len - 1)`, written in place |
//! | [`storage`] | 0 (capacity >= `len`) | unwritten capacity, filled through `spare_capacity_mut` |
//! | [`fit`] | `len` | the caller's own storage when large enough (stale), else as `take` |
//!
//! **Test mode.** Unit tests, and any build with `--cfg binary_jolt_pool_poison` in RUSTFLAGS, pool
//! every size and fill every table handed out with garbage (by `take`, fresh tables included, by
//! `storage` and by `fit`), so a reader that relies on zeros, stale contents or unwritten capacity
//! changes the proof.
//!
//! Field tables (`K`) and raw tables (`u128`) share storage: both are 16-byte, 16-aligned plain
//! values, and every u128 is a valid `K`.
// `binary_jolt_pool_poison` is set through RUSTFLAGS only (no manifest feature declares it).
#![allow(unexpected_cfgs)]

use crate::protocol::K;
use rayon::prelude::*;
use std::mem::MaybeUninit;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::Mutex;

/// Whether the poisoning test mode is on (module doc).
const POISON: bool = cfg!(any(test, binary_jolt_pool_poison));

/// Smaller tables bypass the pool: the system allocator caches freed blocks of that size itself,
/// and pooling them would only take them from its other users. glibc serves every block of 32 MiB
/// and more with a fresh mapping (`DEFAULT_MMAP_THRESHOLD_MAX` is 32 MiB on 64-bit, and the request
/// adds a header); the macOS bound is the measured one of the original pool.
#[cfg(all(not(any(test, binary_jolt_pool_poison)), target_os = "linux", target_env = "gnu"))]
const MIN_BYTES: usize = 32 << 20;
#[cfg(all(not(any(test, binary_jolt_pool_poison)), not(all(target_os = "linux", target_env = "gnu"))))]
const MIN_BYTES: usize = (128 << 20) + 1;
#[cfg(any(test, binary_jolt_pool_poison))]
const MIN_BYTES: usize = 1;
/// Bytes the pool may hold between uses, over all element types.
const MAX_BYTES: usize = 6 << 30;
/// The budget under a [`RoomAllocator`], which keeps pooled tables under the large allocations'
/// high-water mark: the budget then only bounds reuse.
const MAX_BYTES_UNDER_MARK: usize = 64 << 30;
/// Tables the pool may hold in the test mode (every size is pooled there; this keeps scans short).
const MAX_TABLES_POISON: usize = 64;
/// Fresh allocations from this size on first release as many pooled bytes ([`make_room`]): the
/// large tables are the ones that set a proof's memory peak (DL-B's batch: 2.4 GiB at 2^24 cycles,
/// 608 MiB at 2^22). Measured: 1 GiB left bignum-mul at 2^22 above the base's peak RSS,
/// 512 MiB keeps all four reference workloads at or below it at no measurable time cost.
#[cfg(not(any(test, binary_jolt_pool_poison)))]
const ROOM_MIN: usize = 512 << 20;
#[cfg(any(test, binary_jolt_pool_poison))]
const ROOM_MIN: usize = 1;
/// A request takes a pooled table at most this many times its own size.
const MAX_SLACK: usize = 4;

/// One pooled table, by element width.
pub enum Table {
    W16(Vec<u128>),
    W8(Vec<u64>),
    W4(Vec<u32>),
}

impl Table {
    fn bytes(&self) -> usize {
        match self {
            Table::W16(v) => bytes(v),
            Table::W8(v) => bytes(v),
            Table::W4(v) => bytes(v),
        }
    }
}

/// The store element types: plain integers, for which every bit pattern is valid.
pub trait Raw: Copy + Default + Send + Sync + 'static {
    fn wrap(v: Vec<Self>) -> Table;
    fn view(t: &Table) -> Option<&Vec<Self>>;
    fn unwrap(t: Table) -> Vec<Self>;
}

macro_rules! raw {
    ($t:ty, $w:ident) => {
        impl Raw for $t {
            fn wrap(v: Vec<$t>) -> Table {
                Table::$w(v)
            }
            fn view(t: &Table) -> Option<&Vec<$t>> {
                match t {
                    Table::$w(v) => Some(v),
                    _ => None,
                }
            }
            fn unwrap(t: Table) -> Vec<$t> {
                match t {
                    Table::$w(v) => v,
                    _ => unreachable!("pooled table of another width"),
                }
            }
        }
    };
}
raw!(u128, W16);
raw!(u64, W8);
raw!(u32, W4);

/// Every pooled table, oldest first: one store and one budget for all element types.
static STORE: Mutex<Vec<Table>> = Mutex::new(Vec::new());

thread_local! {
    /// Whether this thread holds, or is taking, a pool lock (so the [`RoomAllocator`] never waits
    /// for one here). It is set before the lock is taken: taking a lock may allocate (std's
    /// pthread mutex on macOS is boxed on first use), and that allocation must not wait for the
    /// same lock.
    static HOLDING: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// This thread marked as a pool lock's holder until the value drops (which restores the previous
/// mark).
struct Holding {
    prev: bool,
}

impl Holding {
    /// None when the thread-local is gone (thread teardown).
    fn mark() -> Option<Holding> {
        HOLDING.try_with(|h| h.replace(true)).ok().map(|prev| Holding { prev })
    }
}

impl Drop for Holding {
    fn drop(&mut self) {
        let _ = HOLDING.try_with(|h| h.set(self.prev));
    }
}

/// A pool store, locked, with this thread marked as its holder (the lock is released first).
struct Store {
    guard: std::sync::MutexGuard<'static, Vec<Table>>,
    _holding: Option<Holding>,
}

impl std::ops::Deref for Store {
    type Target = Vec<Table>;
    fn deref(&self) -> &Vec<Table> {
        &self.guard
    }
}

impl std::ops::DerefMut for Store {
    fn deref_mut(&mut self) -> &mut Vec<Table> {
        &mut self.guard
    }
}

fn store() -> Store {
    let holding = Holding::mark();
    Store { guard: STORE.lock().unwrap(), _holding: holding }
}

/// Storage of one pooled table.
pub trait Pooled: Copy + Default + Send + Sync + 'static {
    /// The store element type (same size and alignment as Self).
    type Raw: Raw;
    fn into_raw(v: Vec<Self>) -> Vec<Self::Raw>;
    fn from_raw(v: Vec<Self::Raw>) -> Vec<Self>;
    /// A fresh zero table: zeroed pages from the allocator for integers, written in parallel
    /// otherwise.
    fn fresh(len: usize) -> Vec<Self> {
        let mut v = Vec::with_capacity(len);
        v.par_extend(rayon::iter::repeat_n(Self::default(), len));
        v
    }
}

macro_rules! own_store {
    ($t:ty) => {
        impl Pooled for $t {
            type Raw = $t;
            fn into_raw(v: Vec<$t>) -> Vec<$t> {
                v
            }
            fn from_raw(v: Vec<$t>) -> Vec<$t> {
                v
            }
            fn fresh(len: usize) -> Vec<$t> {
                vec![0; len]
            }
        }
    };
}
own_store!(u128);
own_store!(u64);
own_store!(u32);

const _: () = assert!(std::mem::size_of::<K>() == 16 && std::mem::align_of::<K>() == std::mem::align_of::<u128>());

impl Pooled for K {
    type Raw = u128;
    fn into_raw(v: Vec<K>) -> Vec<u128> {
        let mut v = std::mem::ManuallyDrop::new(v);
        // SAFETY: K is 16 bytes with u128's alignment (asserted above), so the allocation layout
        // is unchanged, and K's single u128 field makes every element a valid u128.
        unsafe { Vec::from_raw_parts(v.as_mut_ptr() as *mut u128, v.len(), v.capacity()) }
    }
    fn from_raw(v: Vec<u128>) -> Vec<K> {
        let mut v = std::mem::ManuallyDrop::new(v);
        // SAFETY: as above; every u128 is a valid K (K wraps one u128 with no invariant).
        unsafe { Vec::from_raw_parts(v.as_mut_ptr() as *mut K, v.len(), v.capacity()) }
    }
    /// Zeroed pages from the allocator (zero is the raw word 0), first touched by the writer: no
    /// pass of zero stores before it, which costs memory bandwidth the x86 prover is bound by.
    #[cfg(target_arch = "x86_64")]
    fn fresh(len: usize) -> Vec<K> {
        <K as Pooled>::from_raw(vec![0u128; len])
    }
}

fn bytes<T>(v: &Vec<T>) -> usize {
    v.capacity() * std::mem::size_of::<T>()
}

/// Test mode: overwrite the whole capacity of `v` with pseudo-random bytes and make it the length.
fn poison<R: Raw>(v: &mut Vec<R>) {
    use std::sync::atomic::{AtomicU64, Ordering};
    static SEED: AtomicU64 = AtomicU64::new(0x9E37_79B9_7F4A_7C15);
    let seed = SEED.fetch_add(0x9E37_79B9_7F4A_7C15, Ordering::Relaxed);
    v.clear();
    let cap = v.capacity();
    let spare = v.spare_capacity_mut();
    let n = std::mem::size_of_val(spare);
    // SAFETY: the spare capacity viewed as bytes; MaybeUninit<u8> needs no initialization.
    let raw = unsafe { std::slice::from_raw_parts_mut(spare.as_mut_ptr() as *mut MaybeUninit<u8>, n) };
    raw.par_chunks_mut(1 << 16).enumerate().for_each(|(c, chunk)| {
        let mut s = (seed ^ (c as u64).wrapping_mul(0xD1B5_4A32_D192_ED03)) | 1;
        for word in chunk.chunks_mut(8) {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            for (b, x) in word.iter_mut().zip(s.to_le_bytes()) {
                b.write(x);
            }
        }
    });
    // SAFETY: every byte of the capacity was written above, and every bit pattern is a valid R.
    unsafe { v.set_len(cap) };
}

/// A pooled table with capacity for `len` entries, if one fits: the smallest that fits, and with
/// `filled` the smallest already `len` long if there is one (a shorter one costs `take` a zero
/// pass over the missing entries). Its length is whatever it was given back with (stale contents,
/// possibly shorter than `len`); in the test mode its whole capacity is garbage.
fn pooled<T: Pooled>(len: usize, filled: bool) -> Option<Vec<T>> {
    let size = len * std::mem::size_of::<T>();
    if size < MIN_BYTES {
        return None;
    }
    let mut pool = store();
    let fits = |v: &Vec<T::Raw>| v.capacity() >= len && bytes(v) <= MAX_SLACK * size;
    let smallest = |long: bool| {
        pool.iter()
            .enumerate()
            .filter_map(|(i, t)| T::Raw::view(t).map(|v| (i, v)))
            .filter(|(_, v)| fits(v) && (!long || v.len() >= len))
            .min_by_key(|(_, v)| v.capacity())
            .map(|(i, _)| i)
    };
    let fit = if filled { smallest(true).or_else(|| smallest(false)) } else { smallest(false) }?;
    let mut v = T::Raw::unwrap(pool.remove(fit));
    drop(pool);
    if POISON {
        poison(&mut v);
    }
    Some(T::from_raw(v))
}

/// A table of `len` entries: a pooled one (stale contents) or fresh zeros (garbage in the test
/// mode).
pub fn take<T: Pooled>(len: usize) -> Vec<T> {
    match pooled(len, true) {
        Some(mut v) => {
            resize(&mut v, len);
            v
        }
        None => {
            make_room(len * std::mem::size_of::<T>());
            if POISON {
                let mut raw: Vec<T::Raw> = Vec::with_capacity(len);
                poison(&mut raw);
                raw.truncate(len);
                T::from_raw(raw)
            } else if len < 1 << 14 {
                vec![T::default(); len]
            } else {
                T::fresh(len)
            }
        }
    }
}

/// The table [f(0), .., f(len - 1)], written in parallel into pooled storage when some fits
/// and into fresh storage (no zero pass) otherwise.
pub fn collect<T: Pooled>(len: usize, f: impl Fn(usize) -> T + Sync + Send) -> Vec<T> {
    match pooled(len, false) {
        Some(mut v) if v.len() >= len => {
            v.truncate(len);
            v.par_iter_mut().enumerate().with_min_len(1 << 10).for_each(|(i, x)| *x = f(i));
            v
        }
        Some(mut v) => {
            // Written into the capacity (no zero pass over the missing entries).
            v.clear();
            v.par_extend((0..len).into_par_iter().with_min_len(1 << 10).map(f));
            v
        }
        None => {
            make_room(len * std::mem::size_of::<T>());
            (0..len).into_par_iter().with_min_len(1 << 10).map(f).collect()
        }
    }
}

/// Empty storage for at least `len` entries, to be written through `spare_capacity_mut`: a
/// pooled table's pages when one fits, fresh (unwritten) capacity otherwise (garbage in the test
/// mode).
pub fn storage<T: Pooled>(len: usize) -> Vec<T> {
    match pooled(len, false) {
        Some(mut v) => {
            v.clear();
            v
        }
        None => {
            make_room(len * std::mem::size_of::<T>());
            if POISON {
                let mut raw: Vec<T::Raw> = Vec::with_capacity(len);
                poison(&mut raw);
                raw.clear();
                T::from_raw(raw)
            } else {
                Vec::with_capacity(len)
            }
        }
    }
}

/// Set a table's length; new entries are zero, written in parallel.
fn resize<T: Pooled>(v: &mut Vec<T>, len: usize) {
    if v.len() >= len {
        v.truncate(len);
    } else {
        let extra = len - v.len();
        v.par_extend(rayon::iter::repeat_n(T::default(), extra));
    }
}

/// Make `v` a table of `len` entries, keeping its storage when it is large enough (stale
/// contents, garbage in the test mode) and returning it to the pool otherwise.
pub fn fit<T: Pooled>(v: &mut Vec<T>, len: usize) {
    if v.capacity() >= len {
        if POISON {
            let mut raw = T::into_raw(std::mem::take(v));
            poison(&mut raw);
            *v = T::from_raw(raw);
        }
        resize(v, len);
    } else {
        give(std::mem::replace(v, take(len)));
    }
}

/// Release pooled tables before a large allocation that does not go through the pool (`make_room`).
pub fn reserve(bytes: usize) {
    make_room(bytes);
}

/// Before a fresh allocation of `size` >= [`ROOM_MIN`] bytes that the pool could not serve, release
/// at least that many pooled bytes (oldest first) on this thread, so their pages are gone before the
/// new table is touched: across such an allocation, pooled plus live memory grows only while the
/// pool is empty.
fn make_room(size: usize) {
    if size < MIN_BYTES.max(ROOM_MIN) || room_allocator() {
        return;
    }
    let mut pool = store();
    let out = release_oldest(&mut pool, size);
    drop(pool);
    drop(out);
}

/// The global allocator of the prover binaries. It counts the live bytes of large allocations
/// (at least `MIN_BYTES`, pooled tables included) and their high-water mark; before a large
/// allocation that would raise the mark, it releases pooled tables, oldest first, until the
/// allocation fits under it (or the pool is empty). Pooled tables then never raise a proof's
/// memory peak: they only fill the headroom below the mark that live tables already reached, so
/// the pool's budget bounds reuse, not memory. With this allocator the pool's own [`make_room`]
/// steps aside. A thread that holds (or is taking) the pool's lock skips the release, so an
/// allocation never waits for a lock its own thread holds.
///
/// The library cannot install a global allocator; a binary does, in one line (the benchmark
/// binaries do, and their measurements include it):
///
/// ```ignore
/// #[global_allocator]
/// static ALLOCATOR: binary_jolt::pool::RoomAllocator = binary_jolt::pool::RoomAllocator;
/// ```
///
/// Without it a prover gets the same tables, but the pool keeps the [`make_room`] rule and the
/// [`MAX_BYTES`] budget, which bound pooled memory less tightly and reuse less.
pub struct RoomAllocator;

/// The [`RoomAllocator`]'s bookkeeping: live bytes of large allocations, their high-water mark,
/// and whether the allocator has served a large allocation.
struct Marks {
    live: AtomicUsize,
    mark: AtomicUsize,
    on: AtomicBool,
    /// The measurement hooks' own high-water mark of the live large bytes (`crate::measure`, I1-20), reset by
    /// [`take_live_peak`] at every measured boundary; the pool's `mark` is left alone (its headroom rule reads it).
    measured: AtomicUsize,
}

impl Marks {
    const fn new() -> Self {
        Marks { live: AtomicUsize::new(0), mark: AtomicUsize::new(0), on: AtomicBool::new(false), measured: AtomicUsize::new(0) }
    }

    /// Large bytes `old` replaced by `new`: update the live count and raise the mark. Wrapping
    /// and saturating arithmetic: the allocator never panics, whatever the build profile.
    fn count(&self, old: usize, new: usize) {
        if new >= old {
            let live = self.live.fetch_add(new - old, Ordering::Relaxed).wrapping_add(new - old);
            self.mark.fetch_max(live, Ordering::Relaxed);
            self.measured.fetch_max(live, Ordering::Relaxed);
        } else {
            self.live.fetch_sub(old - new, Ordering::Relaxed);
        }
    }

    /// Bytes by which `more` large bytes on top of the live ones would exceed the mark.
    fn over(&self, more: usize) -> usize {
        over_mark(self.live.load(Ordering::Relaxed), self.mark.load(Ordering::Relaxed), more)
    }
}

/// The global allocator's marks and the pool it releases from.
static MARKS: Marks = Marks::new();

/// Whether a [`RoomAllocator`] serves this process.
fn room_allocator() -> bool {
    MARKS.on.load(Ordering::Relaxed)
}

// SAFETY: every request goes to the system allocator unchanged; releasing pooled tables first only
// frees memory the pool owns, and the counters are bookkeeping.
unsafe impl std::alloc::GlobalAlloc for RoomAllocator {
    unsafe fn alloc(&self, layout: std::alloc::Layout) -> *mut u8 {
        headroom(&MARKS, &STORE, large(layout.size()));
        let p = unsafe { std::alloc::System.alloc(layout) };
        if !p.is_null() {
            MARKS.count(0, large(layout.size()));
        }
        p
    }

    unsafe fn alloc_zeroed(&self, layout: std::alloc::Layout) -> *mut u8 {
        headroom(&MARKS, &STORE, large(layout.size()));
        let p = unsafe { std::alloc::System.alloc_zeroed(layout) };
        if !p.is_null() {
            MARKS.count(0, large(layout.size()));
        }
        p
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: std::alloc::Layout) {
        unsafe { std::alloc::System.dealloc(ptr, layout) };
        MARKS.count(large(layout.size()), 0);
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: std::alloc::Layout, new_size: usize) -> *mut u8 {
        let (old, new) = (large(layout.size()), large(new_size));
        headroom(&MARKS, &STORE, new.saturating_sub(old));
        let p = unsafe { std::alloc::System.realloc(ptr, layout, new_size) };
        if !p.is_null() {
            MARKS.count(old, new);
        }
        p
    }
}

/// The bytes of an allocation of `size` that the counters track: large ones only.
fn large(size: usize) -> usize {
    if size >= MIN_BYTES {
        size
    } else {
        0
    }
}

/// Before `more` large bytes are allocated: release tables of `store` until they fit under the
/// mark. A thread that holds (or is taking) a pool lock skips, so an allocation never waits for a
/// lock its own thread holds; any other thread waits, so concurrent stages cannot slip a large
/// allocation past the mark.
fn headroom(marks: &Marks, store: &'static Mutex<Vec<Table>>, more: usize) {
    if more == 0 {
        return;
    }
    marks.on.store(true, Ordering::Relaxed);
    if marks.over(more) == 0 {
        return;
    }
    let Some(holding) = Holding::mark() else { return };
    if holding.prev {
        return;
    }
    // Never panic in the allocator: a poisoned pool is left alone.
    let Ok(guard) = store.lock() else { return };
    let mut pool = Store { guard, _holding: Some(holding) };
    // Another thread may have released or allocated meanwhile.
    let out = release_oldest(&mut pool, marks.over(more));
    drop(pool);
    drop(out);
}

/// Bytes by which `more` large bytes on top of `live` would exceed the mark.
fn over_mark(live: usize, mark: usize, more: usize) -> usize {
    live.saturating_add(more).saturating_sub(mark)
}

/// Remove the oldest tables until at least `bytes` are removed (or the store is empty).
fn release_oldest(pool: &mut Vec<Table>, bytes: usize) -> Vec<Table> {
    let (mut freed, mut out) = (0usize, Vec::new());
    while freed < bytes && !pool.is_empty() {
        let t = pool.remove(0);
        freed = freed.saturating_add(t.bytes());
        out.push(t);
    }
    out
}

/// Remove the oldest tables until the store holds at most `max_bytes` (and, in the test mode, at
/// most [`MAX_TABLES_POISON`] tables); returns them.
fn evict(pool: &mut Vec<Table>, max_bytes: usize) -> Vec<Table> {
    let mut total: usize = pool.iter().map(Table::bytes).sum();
    let mut out = Vec::new();
    while total > max_bytes || (POISON && pool.len() > MAX_TABLES_POISON) {
        let t = pool.remove(0);
        total -= t.bytes();
        out.push(t);
    }
    out
}

/// Return a table for reuse (small tables are simply dropped). Beyond the budget the oldest
/// tables, of any element type, are released on a helper thread.
pub fn give<T: Pooled>(v: Vec<T>) {
    if bytes(&v) < MIN_BYTES {
        return;
    }
    let mut pool = store();
    pool.push(T::Raw::wrap(T::into_raw(v)));
    let budget = if room_allocator() { MAX_BYTES_UNDER_MARK } else { MAX_BYTES };
    let evicted = evict(&mut pool, budget);
    drop(pool);
    if !evicted.is_empty() {
        crate::eq::drop_in_background(evicted);
    }
}

/// Bytes the pool holds now (diagnostics: `BINARY_JOLT_RSS` span lines).
pub fn held_bytes() -> usize {
    store().iter().map(Table::bytes).sum()
}

/// Under a [`RoomAllocator`]: the peak of the live large bytes since the last call (pooled tables are not live), and
/// a restart of that peak at the live bytes now. For the measurement hooks (`crate::measure`, I1-20): a stage's own
/// working set, which the resident size overstates while the pool holds tables in headroom.
pub fn take_live_peak() -> Option<usize> {
    room_allocator().then(|| {
        let live = MARKS.live.load(Ordering::Relaxed);
        MARKS.measured.swap(live, Ordering::Relaxed).max(live)
    })
}

/// Restart the [`RoomAllocator`]'s high-water mark at the live large bytes: the frontend calls it
/// on entry, so pooled tables fill only headroom that its own stages' live tables open (not the
/// trace, planes and commitment transients before it). One proof at a time per process: the mark
/// is global, and only the pool's performance depends on it.
pub fn reset_mark() {
    MARKS.mark.store(MARKS.live.load(Ordering::Relaxed), Ordering::Relaxed);
}

/// The [`RoomAllocator`]'s live large bytes and their high-water mark, if it is installed
/// (diagnostics).
pub fn allocator_marks() -> Option<(usize, usize)> {
    room_allocator().then(|| (MARKS.live.load(Ordering::Relaxed), MARKS.mark.load(Ordering::Relaxed)))
}

/// Release every pooled table (on a helper thread).
pub fn clear() {
    #[cfg(test)]
    CLEARS.with(|count| count.set(count.get() + 1));
    let all = std::mem::take(&mut *store());
    if !all.is_empty() {
        crate::eq::drop_in_background(all);
    }
}

#[cfg(test)]
thread_local! {
    static CLEARS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// Test-only: the calls to [`clear`] on this thread (a stage that must release the pooled tables is checked by it,
/// the pool itself being shared by every thread).
#[cfg(test)]
pub(crate) fn clears() -> usize {
    CLEARS.with(|count| count.get())
}

/// Empties the pool when dropped: a proof that holds one for its whole run leaves the pool empty
/// on every exit, an error included. [`Session::keep`] leaves the pool to a later stage instead
/// (the stages before Mosaic keep it on success; Mosaic's own `Session` empties it).
pub struct Session;

impl Session {
    /// Drop the guard without emptying the pool.
    pub fn keep(self) {
        std::mem::forget(self);
    }
}

impl Drop for Session {
    fn drop(&mut self) {
        clear();
    }
}

/// Rows of a plain type in storage from the pool (16-byte units), read as a slice and given back to
/// the pool when dropped (the Router rows: 1 GiB at 2^24 cycles, which fresh allocations would
/// page-fault in and unmap again).
pub struct PooledRows<R> {
    /// Rows live in the capacity; the length stays 0, so the pool never sees the rows' padding
    /// bytes as u128 values (the next `take` zero-extends; `storage` and `collect` clear).
    buf: Vec<u128>,
    len: usize,
    _rows: std::marker::PhantomData<R>,
}

impl<R: Copy> PooledRows<R> {
    const UNITS: usize = {
        assert!(std::mem::size_of::<R>().is_multiple_of(16) && std::mem::align_of::<R>() <= std::mem::align_of::<u128>());
        std::mem::size_of::<R>() / 16
    };

    /// Storage for t rows.
    pub fn with_capacity(t: usize) -> Self {
        PooledRows { buf: storage(t * Self::UNITS), len: 0, _rows: std::marker::PhantomData }
    }

    /// The first t row slots (unfilled).
    pub fn spare(&mut self, t: usize) -> &mut [MaybeUninit<R>] {
        assert!(t * Self::UNITS <= self.buf.capacity());
        // SAFETY: the capacity holds t rows (asserted), aligned for u128 (at least R's alignment,
        // asserted in UNITS), and MaybeUninit<R> needs no initialization.
        unsafe { std::slice::from_raw_parts_mut(self.buf.as_mut_ptr() as *mut MaybeUninit<R>, t) }
    }

    /// # Safety
    /// The first t row slots are initialized.
    pub unsafe fn set_len(&mut self, t: usize) {
        self.len = t;
    }
}

impl<R> std::ops::Deref for PooledRows<R> {
    type Target = [R];
    fn deref(&self) -> &[R] {
        // SAFETY: the first `len` rows were written (`set_len`), and the storage is aligned for R.
        unsafe { std::slice::from_raw_parts(self.buf.as_ptr() as *const R, self.len) }
    }
}

impl<R> AsRef<[R]> for PooledRows<R> {
    fn as_ref(&self) -> &[R] {
        self
    }
}

impl<R> Drop for PooledRows<R> {
    fn drop(&mut self) {
        give(std::mem::take(&mut self.buf));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pooled_tables_are_sized_and_poisoned() {
        // The unit tests run in the test mode: every size is pooled and every table handed out is
        // garbage. Other tests share the store, so which table comes back is not asserted.
        const { assert!(POISON && MIN_BYTES == 1) };
        let len = 1000;
        let a: Vec<u32> = take(len);
        assert_eq!(a.len(), len);
        assert!(a.iter().any(|&x| x != 0), "a fresh table is garbage in the test mode");
        give(a);
        let b: Vec<u32> = take(len - 5);
        assert_eq!(b.len(), len - 5);
        let mut c = b;
        fit(&mut c, len + 3);
        assert_eq!(c.len(), len + 3);
        give(c);
        let s: Vec<u64> = storage(77);
        assert!(s.is_empty() && s.capacity() >= 77);
        let k: Vec<K> = take(33);
        give(k);
        let r: Vec<u128> = take(33);
        assert_eq!(r.len(), 33);
        let v: Vec<u64> = collect(50, |i| i as u64);
        assert!(v.iter().enumerate().all(|(i, &x)| x == i as u64));
        let mut rows: PooledRows<[u64; 2]> = PooledRows::with_capacity(5);
        for (i, slot) in rows.spare(5).iter_mut().enumerate() {
            slot.write([i as u64, 7]);
        }
        // SAFETY: the 5 slots were written above.
        unsafe { rows.set_len(5) };
        assert_eq!((rows.len(), rows[4]), (5, [4, 7]));
    }

    /// The allocator's rule on its own state (a local `Marks` and store, so the process's pool and
    /// allocator flag are untouched): the counters through alloc/realloc/dealloc-like updates, the
    /// release of only what a large allocation would add above the mark (oldest tables first,
    /// through the store's lock), and the skip on a thread already marked as a lock holder.
    #[test]
    fn room_allocator_keeps_pooled_tables_under_the_mark() {
        static LOCAL: Mutex<Vec<Table>> = Mutex::new(Vec::new());
        assert_eq!((over_mark(10, 15, 4), over_mark(10, 12, 4), over_mark(0, 0, 0), over_mark(usize::MAX, 0, 1)), (0, 2, 0, usize::MAX));
        let marks = Marks::new();
        marks.count(0, 100);
        marks.count(100, 160);
        marks.count(60, 0);
        assert_eq!((marks.live.load(Ordering::Relaxed), marks.mark.load(Ordering::Relaxed)), (100, 160));
        // Pooled: 64 + 32 + 16 bytes of the 100 live ones. 60 more fit under the mark; 100 more
        // need 40 released: the oldest table (64 bytes) is enough.
        *LOCAL.lock().unwrap() = vec![Table::W16(Vec::with_capacity(4)), Table::W8(Vec::with_capacity(4)), Table::W4(Vec::with_capacity(4))];
        headroom(&marks, &LOCAL, 60);
        assert_eq!(LOCAL.lock().unwrap().len(), 3);
        {
            // A thread that holds a pool lock skips (its allocation must not wait for itself).
            let _held = Holding::mark().unwrap();
            headroom(&marks, &LOCAL, 100);
            assert_eq!(LOCAL.lock().unwrap().len(), 3);
        }
        assert!(!HOLDING.with(|h| h.get()), "the holder mark is restored");
        // `release_oldest` returns the tables; the counters are the caller's (the allocator's
        // dealloc), so they stay at 100 here and a second request releases more.
        headroom(&marks, &LOCAL, 100);
        assert!(matches!(LOCAL.lock().unwrap()[..], [Table::W8(_), Table::W4(_)]));
        assert!(marks.on.load(Ordering::Relaxed));
        assert!(!HOLDING.with(|h| h.get()));
        let mut pool = vec![Table::W16(Vec::with_capacity(4)), Table::W8(Vec::with_capacity(4)), Table::W4(Vec::with_capacity(4))];
        let out = release_oldest(&mut pool, 70);
        assert!(matches!(out[..], [Table::W16(_), Table::W8(_)]) && matches!(pool[..], [Table::W4(_)]));
        assert_eq!(release_oldest(&mut pool, 0).len(), 0);
    }

    #[test]
    fn one_budget_spans_every_element_type() {
        // Oldest first, whatever the element type, until the bytes fit.
        let mut pool = vec![Table::W16(Vec::with_capacity(4)), Table::W8(Vec::with_capacity(4)), Table::W4(Vec::with_capacity(4))];
        assert_eq!(pool.iter().map(Table::bytes).sum::<usize>(), 64 + 32 + 16);
        let out = evict(&mut pool, 40);
        assert_eq!(out.len(), 2);
        assert!(matches!(out[0], Table::W16(_)) && matches!(out[1], Table::W8(_)) && matches!(pool[..], [Table::W4(_)]));
        assert!(evict(&mut pool, 16).is_empty());
    }
}
