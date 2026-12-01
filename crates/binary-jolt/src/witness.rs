//! Bit-sliced witness generation: 64 cycles per u64 lane, z stored as bit planes.

use crate::circuit::{Circuit, Def};
use rayon::prelude::*;
use std::sync::Arc;

/// z as bit planes: word w of column y holds column y for cycles 64w..64w+63.
///
/// Dense planes store every column. Compact planes ([`generate_compact`]) store only the columns
/// that cannot be rebuilt from the others within a chunk (the executor's inputs other than the ROM
/// fields and the public output, plus the committed direct blocks and any block kept on request)
/// and rebuild the rest whenever a chunk is read ([`Planes::chunk_into`]): the ROM fields from the
/// fetch index (the stored pc), the public output and the constant, and the defined columns from
/// their definitions; unused columns read as zero. Readers see the same words either way.
#[derive(Clone)]
pub struct Planes {
    /// Logical columns (2^z_bits).
    pub z_cols: usize,
    pub words: usize,
    /// Stored words, chunk-major: chunk[w * stride + s] for stored slot s (contiguous per 64-cycle
    /// chunk; every column, slot = column, when dense).
    chunk: Vec<u64>,
    stride: usize,
    map: Option<Arc<ColumnMap>>,
    /// [`Planes::tail_chunks`], found on first use and kept with the words it describes: the
    /// only way to change the words ([`Planes::dense_word_mut`]) forgets it.
    tail: std::sync::OnceLock<std::ops::Range<usize>>,
}

#[cfg(test)]
thread_local! {
    /// Tests: the padding-aware passes find no constant tail on this thread ([`dense_passes`]), so
    /// they read every chunk and row (their dense reference). The stages find their tails on the
    /// calling thread, at entry.
    pub static DENSE_PASSES: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Tests: the tail these planes have found so far, if any (a test helper).
#[cfg(test)]
impl Planes {
    pub fn tail_found(&self) -> Option<std::ops::Range<usize>> {
        self.tail.get().cloned()
    }
}

/// Run `f` with the test switch [`DENSE_PASSES`] set to `dense` on this thread (a thread the prover
/// spawns, such as the M Router's companion, takes its caller's [`dense_passes`]); without tests
/// the switch is the process-wide `BINARY_JOLT_DENSE_PASSES` and this only runs `f`.
pub fn inherit_dense_passes<R>(dense: bool, f: impl FnOnce() -> R) -> R {
    #[cfg(test)]
    {
        let before = DENSE_PASSES.with(|d| d.replace(dense));
        let out = f();
        DENSE_PASSES.with(|d| d.set(before));
        out
    }
    #[cfg(not(test))]
    {
        let _ = dense;
        f()
    }
}

/// Whether the padding-aware passes are off: `BINARY_JOLT_DENSE_PASSES` set (any value; read once), or
/// in tests [`DENSE_PASSES`] on this thread. Then every tail check reports no tail and every pass is
/// the dense pass (the same proof bytes, the padding's time back).
pub fn dense_passes() -> bool {
    #[cfg(test)]
    if DENSE_PASSES.with(|d| d.get()) {
        return true;
    }
    static ENV: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENV.get_or_init(|| std::env::var_os("BINARY_JOLT_DENSE_PASSES").is_some())
}

/// How compact planes rebuild the columns they do not store.
struct ColumnMap {
    /// This map's identity: its plans and chunk buffers carry it, and the planes refuse a plan or a
    /// buffer of any other map (whose columns or fixed words differ).
    id: u64,
    /// Logical column of each stored slot.
    stored: Vec<u32>,
    /// Stored slot of each logical column (`NOT_STORED`: rebuilt or unused).
    slot: Vec<u32>,
    /// Columns that are the same word in every chunk (the constant, the public output).
    fixed: Vec<(u32, u64)>,
    rom: Option<RomLanes>,
    /// The definitions of the defined columns that are not stored, in definition order.
    defs: Vec<Def>,
    /// The plan that rebuilds every column.
    full: Plan,
}

/// What rebuilding some columns of a chunk takes: the stored words to copy, the ROM lanes to fill
/// and the definitions to evaluate (the needed columns and everything they are defined from).
#[derive(Clone)]
pub struct Plan {
    /// The [`ColumnMap`] that made it.
    map: u64,
    /// (stored slot, column).
    copy: Vec<(u32, u32)>,
    /// ROM lanes to fill.
    lanes: Vec<usize>,
    defs: Program,
}

/// Definitions as one flat array of z indices, evaluated in order: a product is
/// `col, |a|, a.., |b|, b.., |offset|, offset..` (z[col] = (^a)(^b) ^ (^offset)) and a selector
/// `col | SELECT, cases, (|g|, g.., |s|, s..) per case` (z[col] = sum of (^g)(^s)).
#[derive(Clone)]
struct Program {
    ops: Vec<u32>,
    /// One more than the largest column index in `ops`.
    width: usize,
}

const SELECT: u32 = 1 << 31;

impl Program {
    fn new(defs: &[Def]) -> Self {
        let mut p = Vec::new();
        // A column index must stay clear of the selector flag.
        let z = |i: usize| -> u32 {
            assert!(i < SELECT as usize, "column {i} below the selector flag");
            i as u32
        };
        let list = |p: &mut Vec<u32>, v: &[usize]| {
            p.push(v.len() as u32);
            p.extend(v.iter().map(|&i| z(i)));
        };
        for d in defs {
            match d {
                Def::Product { col, a, b, offset } => {
                    p.push(z(*col));
                    list(&mut p, a);
                    list(&mut p, b);
                    list(&mut p, offset);
                }
                Def::Select { col, cases } => {
                    p.push(z(*col) | SELECT);
                    p.push(cases.len() as u32);
                    for (g, s) in cases {
                        list(&mut p, g);
                        list(&mut p, s);
                    }
                }
            }
        }
        let width = Self::width(&p);
        Program { ops: p, width }
    }

    /// One more than the largest column the program reads or writes (0 when empty).
    fn width(p: &[u32]) -> usize {
        let (mut i, mut top) = (0, 0usize);
        let list = |i: usize, top: &mut usize| -> usize {
            let n = p[i] as usize;
            for &y in &p[i + 1..i + 1 + n] {
                *top = (*top).max(y as usize + 1);
            }
            i + 1 + n
        };
        while i < p.len() {
            let head = p[i];
            top = top.max((head & !SELECT) as usize + 1);
            if head & SELECT == 0 {
                let j = list(i + 1, &mut top);
                let j = list(j, &mut top);
                i = list(j, &mut top);
            } else {
                let mut j = i + 2;
                for _ in 0..p[i + 1] {
                    j = list(j, &mut top);
                    j = list(j, &mut top);
                }
                i = j;
            }
        }
        top
    }

    /// The definitions on one chunk's words, in order.
    #[inline]
    fn eval(&self, z: &mut [u64]) {
        let p = &self.ops[..];
        assert!(self.width <= z.len(), "program columns inside the chunk");
        // XOR of the list at i; returns it and the index after the list. Short lists (most) take
        // the fast arms.
        #[inline(always)]
        fn fold(p: &[u32], z: &[u64], i: usize) -> (u64, usize) {
            // SAFETY: `eval` checked every column index against z's length (`width`), and the
            // list lengths come from `Program::new`, so every index read is inside p.
            unsafe {
                let at = |k: usize| *z.get_unchecked(*p.get_unchecked(k) as usize);
                match *p.get_unchecked(i) {
                    0 => (0, i + 1),
                    1 => (at(i + 1), i + 2),
                    2 => (at(i + 1) ^ at(i + 2), i + 3),
                    n => {
                        let n = n as usize;
                        ((i + 1..i + 1 + n).fold(0u64, |acc, k| acc ^ at(k)), i + 1 + n)
                    }
                }
            }
        }
        let mut i = 0;
        while i < p.len() {
            let head = p[i];
            if head & SELECT == 0 {
                let (a, j) = fold(p, z, i + 1);
                let (b, j) = fold(p, z, j);
                let (o, j) = fold(p, z, j);
                z[head as usize] = (a & b) ^ o;
                i = j;
            } else {
                let (cases, mut j) = (p[i + 1], i + 2);
                let mut v = 0u64;
                for _ in 0..cases {
                    let (g, k) = fold(p, z, j);
                    let (s, k) = fold(p, z, k);
                    v ^= g & s;
                    j = k;
                }
                z[(head & !SELECT) as usize] = v;
                i = j;
            }
        }
    }
}

const NOT_STORED: u32 = u32::MAX;

/// The ROM fields of z as lanes of one ROM-row lookup (as the executor's witness pass fills them).
#[derive(Clone)]
pub struct RomLanes {
    /// z of the pc bits, low first (stored columns).
    pub pc: Vec<usize>,
    /// The ROM row read at a cycle: pc >> shift.
    pub shift: u32,
    /// Lane words per ROM row: table[row * lanes + l].
    pub table: Vec<u64>,
    pub lanes: usize,
    /// z of every lane bit (`usize::MAX`: unused).
    pub z: Vec<[usize; 64]>,
}

/// Input columns a source can rebuild per chunk: fixed words and ROM lanes.
pub struct Derived {
    /// (z, word) of the columns that hold one value on every cycle (the public output).
    pub fixed: Vec<(usize, u64)>,
    pub rom: Option<RomLanes>,
}

/// A reader's buffer for [`Planes::chunk_into`] (empty for dense planes), made by [`Planes::buf`]:
/// it holds the fixed words of the planes that made it, which accept no other buffer.
pub struct ChunkBuf {
    /// The [`ColumnMap`] that made it (`DENSE` for dense planes).
    map: u64,
    z: Vec<u64>,
}

/// The map identity of dense planes' (empty) buffers: column maps count from 1.
const DENSE: u64 = 0;

impl ChunkBuf {
    fn empty() -> Self {
        ChunkBuf { map: DENSE, z: Vec::new() }
    }
}

impl Planes {
    /// Dense planes of `words` chunks of `z_cols` columns (`chunk[w * z_cols + y]`).
    pub fn dense(z_cols: usize, words: usize, chunk: Vec<u64>) -> Self {
        assert_eq!(chunk.len(), z_cols * words, "dense planes size");
        Planes { z_cols, words, chunk, stride: z_cols, map: None, tail: Default::default() }
    }

    /// Whether every column is stored.
    pub fn is_dense(&self) -> bool {
        self.map.is_none()
    }

    /// Every word of dense planes, chunk-major (`[w * z_cols + y]`; panics on compact planes).
    pub fn dense_words(&self) -> &[u64] {
        assert!(self.is_dense(), "dense planes");
        &self.chunk
    }

    /// Word w of column y of dense planes, to edit (forged witnesses; panics on compact planes).
    /// Forgets the tail found so far.
    pub fn dense_word_mut(&mut self, y: usize, w: usize) -> &mut u64 {
        assert!(self.is_dense() && y < self.z_cols, "a column of dense planes");
        self.tail.take();
        &mut self.chunk[w * self.z_cols + y]
    }

    /// Stored columns per chunk.
    pub fn stride(&self) -> usize {
        self.stride
    }

    /// A buffer for [`Planes::chunk_into`]: the fixed columns are written once, and columns that
    /// nothing writes stay zero.
    pub fn buf(&self) -> ChunkBuf {
        match &self.map {
            None => ChunkBuf::empty(),
            Some(m) => {
                let mut z = vec![0u64; self.z_cols];
                for &(y, w) in &m.fixed {
                    z[y as usize] = w;
                }
                ChunkBuf { map: m.id, z }
            }
        }
    }

    /// Every column word of 64-cycle chunk w: the stored words when dense, else the chunk rebuilt
    /// into `buf` (from [`Planes::buf`] of these planes).
    #[inline]
    pub fn chunk_into<'a>(&'a self, w: usize, buf: &'a mut ChunkBuf) -> &'a [u64] {
        match &self.map {
            None => &self.chunk[w * self.z_cols..(w + 1) * self.z_cols],
            Some(m) => {
                assert_eq!(buf.map, m.id, "a buffer of these planes");
                m.rebuild(&m.full, &self.chunk[w * self.stride..(w + 1) * self.stride], &mut buf.z);
                &buf.z
            }
        }
    }

    /// The plan [`Planes::chunk_plan`] uses to rebuild columns `cols` (`None` when dense).
    pub fn plan(&self, cols: &[usize]) -> Option<Plan> {
        self.map.as_ref().map(|m| m.plan(cols.iter().copied()))
    }

    /// Chunk w by column index with `plan`'s columns right: the plan and the buffer must come from
    /// [`Planes::plan`] and [`Planes::buf`] of these planes (or of a clone), else it panics.
    #[inline]
    pub fn chunk_plan<'b>(&'b self, w: usize, plan: Option<&Plan>, buf: &'b mut ChunkBuf) -> &'b [u64] {
        match (&self.map, plan) {
            (Some(m), Some(plan)) => {
                assert!(plan.map == m.id && buf.map == m.id, "a plan and a buffer of these planes");
                m.rebuild(plan, &self.chunk[w * self.stride..(w + 1) * self.stride], &mut buf.z);
                &buf.z
            }
            (None, None) => &self.chunk[w * self.z_cols..(w + 1) * self.z_cols],
            _ => panic!("a plan of these planes"),
        }
    }

    /// The stored slot of column y, if y is stored.
    #[inline]
    pub fn slot(&self, y: usize) -> Option<usize> {
        match &self.map {
            None => Some(y),
            Some(m) => (m.slot[y] != NOT_STORED).then_some(m.slot[y] as usize),
        }
    }

    /// The stored slots of columns `cols` (panics on a column that is not stored): for readers of
    /// stored columns only, which then read [`Planes::stored_chunk`] without rebuilding.
    pub fn slots(&self, cols: &[usize]) -> Vec<usize> {
        cols.iter().map(|&y| self.slot(y).unwrap_or_else(|| panic!("column {y} is not stored"))).collect()
    }

    /// The stored slot of column `base`, with columns base .. base + len stored in consecutive
    /// slots (panics otherwise).
    pub fn stored_range(&self, base: usize, len: usize) -> usize {
        let s = self.slots(&(base..base + len).collect::<Vec<_>>());
        assert!(s.windows(2).all(|p| p[1] == p[0] + 1), "columns {base}..{} in consecutive slots", base + len);
        s[0]
    }

    /// The stored words of chunk w (slot order, see [`Planes::slot`]).
    #[inline]
    pub fn stored_chunk(&self, w: usize) -> &[u64] {
        &self.chunk[w * self.stride..(w + 1) * self.stride]
    }

    /// Word w of column y (cycles 64w .. 64w + 63). A column that compact planes do not store is
    /// rebuilt with its whole chunk: for tests and single reads, not for passes.
    #[inline]
    pub fn word(&self, y: usize, w: usize) -> u64 {
        match self.slot(y) {
            Some(s) => self.chunk[w * self.stride + s],
            None => self.chunk_into(w, &mut self.buf())[y],
        }
    }

    /// A reader of the columns in `groups`, which it rewrites into indices of the words
    /// [`Reader::chunk`] returns: the stored words when every column is stored (no rebuild), else
    /// the rebuilt chunk.
    pub fn reader(&self, groups: &mut [&mut Vec<usize>]) -> Reader<'_> {
        let in_place = groups.iter().all(|g| g.iter().all(|&y| self.slot(y).is_some()));
        if in_place {
            for g in groups.iter_mut() {
                for y in g.iter_mut() {
                    *y = self.slot(*y).expect("stored");
                }
            }
        }
        let plan = match (&self.map, in_place) {
            (Some(m), false) => Some(m.plan(groups.iter().flat_map(|g| g.iter().copied()))),
            _ => None,
        };
        Reader { part: Partial { planes: self, plan }, in_place }
    }

    /// The dense planes with the same words (tests).
    pub fn to_dense(&self) -> Planes {
        if self.map.is_none() {
            return self.clone();
        }
        let mut chunk = vec![0u64; self.z_cols * self.words];
        chunk.par_chunks_mut(self.z_cols).enumerate().for_each_init(|| self.buf(), |buf, (w, out)| out.copy_from_slice(self.chunk_into(w, buf)));
        Planes::dense(self.z_cols, self.words, chunk)
    }

    /// The constant tail: chunks `live .. end` that all store the same words, each word of every
    /// (rebuilt) column 0 or all ones, so every cycle from 64 live to 64 end holds the same z; the
    /// chunks from `end` on are live again. A halted trace repeats the halted state up to 2^n
    /// cycles (`exec`), which makes the chunks from its first whole halted chunk such a tail, to
    /// the end, or to the last chunk when that one differs (the M table's unused rows point at
    /// cycle T - 1, so `mcov(T - 1)` is the parity of their count). Empty (`words .. words`)
    /// without one. The padding-aware passes sum over the other chunks and weigh the tail's one
    /// row by the eq mass of its cycles: the same field elements as the dense sums for every
    /// witness with such a tail (only this data property is relied on, not the trace semantics).
    ///
    /// Found once per planes (the first call scans, later calls read it back) and forgotten when a
    /// word changes; empty when the padding-aware passes are off ([`dense_passes`]).
    pub fn tail_chunks(&self) -> std::ops::Range<usize> {
        if dense_passes() {
            return self.words..self.words;
        }
        self.tail.get_or_init(|| self.scan_tail()).clone()
    }

    fn scan_tail(&self) -> std::ops::Range<usize> {
        let none = self.words..self.words;
        let uniform = |w: usize| self.chunk_into(w, &mut self.buf()).iter().all(|&x| x == 0 || x == u64::MAX);
        // The run ends at the last chunk, or at the one before it.
        let Some(last) = (self.words.saturating_sub(2)..self.words).rev().find(|&w| uniform(w)) else { return none };
        let tail = self.stored_chunk(last);
        // Blocks of chunks from the end, each checked in parallel: the work follows the tail.
        const BLOCK: usize = 1 << 12;
        let mut end = last;
        while end > 0 {
            let start = end.saturating_sub(BLOCK);
            if let Some(w) = (start..end).into_par_iter().filter(|&w| self.stored_chunk(w) != tail).max() {
                return w + 1..last + 1;
            }
            end = start;
        }
        0..last + 1
    }

    /// The z words (every column, rebuilt) of a tail chunk; each is 0 or all ones.
    pub fn tail_chunk(&self, tail: &std::ops::Range<usize>) -> Vec<u64> {
        assert!(!tail.is_empty(), "a tail chunk");
        self.chunk_into(tail.end - 1, &mut self.buf()).to_vec()
    }
}

/// See [`Planes::reader`].
#[derive(Clone)]
pub struct Reader<'a> {
    part: Partial<'a>,
    in_place: bool,
}

impl<'a> Reader<'a> {
    /// The buffer [`Reader::chunk`] needs (empty when it reads in place).
    pub fn buf(&self) -> ChunkBuf {
        if self.in_place {
            ChunkBuf::empty()
        } else {
            self.part.buf()
        }
    }

    /// The words of chunk w the reader's indices refer to.
    #[inline]
    pub fn chunk<'b>(&'b self, w: usize, buf: &'b mut ChunkBuf) -> &'b [u64] {
        if self.in_place {
            self.part.planes.stored_chunk(w)
        } else {
            self.part.chunk(w, buf)
        }
    }
}

/// The planes with a plan of their own (a [`Reader`] that rebuilds).
#[derive(Clone)]
struct Partial<'a> {
    planes: &'a Planes,
    plan: Option<Plan>,
}

impl<'a> Partial<'a> {
    fn buf(&self) -> ChunkBuf {
        self.planes.buf()
    }

    /// Chunk w by column index: the needed columns are right (others may be stale).
    #[inline]
    fn chunk<'b>(&'b self, w: usize, buf: &'b mut ChunkBuf) -> &'b [u64] {
        self.planes.chunk_plan(w, self.plan.as_ref(), buf)
    }
}

impl ColumnMap {
    /// The map for circuit `c`: store the inputs `derived` does not rebuild, the direct blocks and
    /// the blocks named in `keep`; rebuild the derived inputs, the constant and the other defined
    /// columns.
    fn new(c: &Circuit, derived: Option<Derived>, keep: &[&str]) -> Self {
        let z_cols = 1usize << c.z_bits;
        let Derived { fixed, rom } = derived.unwrap_or(Derived { fixed: Vec::new(), rom: None });
        let mut rebuilt = vec![false; z_cols];
        for &(z, _) in &fixed {
            rebuilt[z] = true;
        }
        if let Some(r) = &rom {
            for &z in r.z.iter().flatten().filter(|&&z| z != usize::MAX) {
                rebuilt[z] = true;
            }
        }
        let mut store = vec![false; z_cols];
        for seg in &c.inputs {
            for &z in seg.z.iter().filter(|&&z| z != usize::MAX) {
                store[z] = !rebuilt[z];
            }
        }
        // The used columns of the direct and the kept blocks.
        let mut used = vec![false; z_cols];
        for &z in c.segments.values().flatten() {
            used[z] = true;
        }
        for b in c.blocks.iter().filter(|b| b.kind == "direct" || keep.contains(&b.name.as_str())) {
            for z in (b.base..b.base + b.size).filter(|&z| used[z]) {
                store[z] = true;
            }
        }
        if let Some(r) = &rom {
            assert!(r.pc.iter().all(|&z| store[z]), "the fetch index is stored");
        }
        let stored: Vec<u32> = (0..z_cols).filter(|&z| store[z]).map(|z| z as u32).collect();
        let mut slot = vec![NOT_STORED; z_cols];
        for (s, &z) in stored.iter().enumerate() {
            slot[z as usize] = s as u32;
        }
        let defs: Vec<Def> = c.defs.iter().filter(|d| !store[def_col(d)]).cloned().collect();
        let mut fixed: Vec<(u32, u64)> = fixed.into_iter().map(|(z, w)| (z as u32, w)).collect();
        fixed.push((c.const_z as u32, u64::MAX));
        static NEXT_ID: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(DENSE + 1);
        let id = NEXT_ID.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let empty = Plan { map: id, copy: Vec::new(), lanes: Vec::new(), defs: Program::new(&[]) };
        let mut m = ColumnMap { id, stored, slot, fixed, rom, defs, full: empty };
        m.full = m.plan(0..z_cols);
        m
    }

    /// The plan that rebuilds the columns `cols` of a chunk.
    fn plan(&self, cols: impl IntoIterator<Item = usize>) -> Plan {
        let mut need = vec![false; self.slot.len()];
        for y in cols {
            need[y] = true;
        }
        // Last definition first: a needed rebuilt column needs its operands.
        for d in self.defs.iter().rev() {
            if need[def_col(d)] {
                match d {
                    Def::Product { a, b, offset, .. } => a.iter().chain(b).chain(offset).for_each(|&y| need[y] = true),
                    Def::Select { cases, .. } => cases.iter().flat_map(|(g, s)| g.iter().chain(s)).for_each(|&y| need[y] = true),
                }
            }
        }
        let lanes: Vec<usize> = match &self.rom {
            Some(r) => (0..r.lanes).filter(|&l| r.z[l].iter().any(|&y| y != usize::MAX && need[y])).collect(),
            None => Vec::new(),
        };
        if let (Some(r), false) = (&self.rom, lanes.is_empty()) {
            r.pc.iter().for_each(|&y| need[y] = true);
        }
        let copy = self.stored.iter().enumerate().filter(|(_, &y)| need[y as usize]).map(|(s, &y)| (s as u32, y)).collect();
        let defs: Vec<Def> = self.defs.iter().filter(|d| need[def_col(d)]).cloned().collect();
        Plan { map: self.id, copy, lanes, defs: Program::new(&defs) }
    }

    /// The plan's columns of a chunk from the stored `src` into `z` (z's fixed columns already
    /// written).
    #[inline]
    fn rebuild(&self, plan: &Plan, src: &[u64], z: &mut [u64]) {
        for &(s, y) in &plan.copy {
            z[y as usize] = src[s as usize];
        }
        if let (Some(r), false) = (&self.rom, plan.lanes.is_empty()) {
            let mut pc = [0u64; 64];
            for (m, &y) in pc.iter_mut().zip(&r.pc) {
                *m = z[y];
            }
            transpose64(&mut pc);
            let mut lane = [0u64; 64];
            for &l in &plan.lanes {
                for (o, &p) in lane.iter_mut().zip(&pc) {
                    *o = r.table[(p >> r.shift) as usize * r.lanes + l];
                }
                transpose64(&mut lane);
                for (&w, &y) in lane.iter().zip(&r.z[l]) {
                    if y != usize::MAX {
                        z[y] = w;
                    }
                }
            }
        }
        plan.defs.eval(z);
    }
}

fn def_col(d: &Def) -> usize {
    match d {
        Def::Product { col, .. } | Def::Select { col, .. } => *col,
    }
}

/// Transpose a 64x64 bit matrix in place (row i bit j -> row j bit i). Each stage swaps the
/// off-diagonal j x j blocks.
#[inline]
pub fn transpose64(a: &mut [u64; 64]) {
    #[cfg(target_arch = "aarch64")]
    transpose64_neon(a);
    #[cfg(all(target_arch = "x86_64", target_feature = "avx512f", target_feature = "avx512bw", target_feature = "avx512vbmi", target_feature = "gfni"))]
    transpose64_avx512(a);
    #[cfg(not(any(target_arch = "aarch64", all(target_arch = "x86_64", target_feature = "avx512f", target_feature = "avx512bw", target_feature = "avx512vbmi", target_feature = "gfni"))))]
    transpose64_portable(a);
}

/// The 64 x 64 bit matrix as an 8 x 8 grid of 8 x 8 bit blocks, row i and bit j of block (R, C)
/// being bit 8C + j of row 8R + i; transposing swaps the blocks and transposes each. Register R
/// holds rows 8R .. 8R + 7 (block row R, one row per 64-bit lane):
/// 1. a byte permutation per register puts block (R, C) into lane C, row i in byte 7 - i;
/// 2. GF2P8AFFINEQB with that lane as the matrix maps unit byte 1 << j to the bits j of its rows,
///    byte 7 - i giving bit i: lane C becomes the transposed block (byte j, bit i);
/// 3. an 8 x 8 transpose of the 64-bit lanes across the registers moves block (R, C) to lane R
///    of register C;
/// 4. a byte permutation per register puts byte j of lane R at byte R of lane j, i.e. row 8C + j.
#[cfg(all(target_arch = "x86_64", target_feature = "avx512f", target_feature = "avx512bw", target_feature = "avx512vbmi", target_feature = "gfni"))]
#[inline]
fn transpose64_avx512(a: &mut [u64; 64]) {
    use std::arch::x86_64::*;
    /// Output byte o of step 1 (lane C = o / 8, byte 7 - i) from input byte 8i + C, of step 4
    /// (lane j = o / 8, byte R) from input byte 8R + j.
    const fn bytes(step1: bool) -> [u8; 64] {
        let mut t = [0u8; 64];
        let mut o = 0;
        while o < 64 {
            let row = if step1 { 7 - o % 8 } else { o % 8 };
            t[o] = (8 * row + o / 8) as u8;
            o += 1;
        }
        t
    }
    const STEP1: [u8; 64] = bytes(true);
    const STEP4: [u8; 64] = bytes(false);
    // SAFETY: the cfg guarantees AVX-512F/BW/VBMI and GFNI; the eight loads and stores of 64
    // bytes stay inside `a`.
    unsafe {
        let p = a.as_mut_ptr() as *mut __m512i;
        let (i1, i4) = (_mm512_loadu_si512(STEP1.as_ptr() as *const _), _mm512_loadu_si512(STEP4.as_ptr() as *const _));
        // Byte j of every lane is 1 << j.
        let unit = _mm512_set1_epi64(0x8040_2010_0804_0201u64 as i64);
        let v: [__m512i; 8] = std::array::from_fn(|r| _mm512_gf2p8affine_epi64_epi8::<0>(unit, _mm512_permutexvar_epi8(i1, _mm512_loadu_si512(p.add(r) as *const _))));
        // 64-bit lane transpose: lane pairs, then 128-bit pairs, then 256-bit halves.
        let t: [__m512i; 8] = std::array::from_fn(|k| if k % 2 == 0 { _mm512_unpacklo_epi64(v[k], v[k + 1]) } else { _mm512_unpackhi_epi64(v[k - 1], v[k]) });
        let (lo, hi) = (_mm512_set_epi64(13, 12, 5, 4, 9, 8, 1, 0), _mm512_set_epi64(15, 14, 7, 6, 11, 10, 3, 2));
        // u[4h + q]: lanes q and q + 4 (q < 2) or q - 2 and q + 2 (q >= 2) of rows 4h .. 4h + 3.
        let u: [__m512i; 8] = std::array::from_fn(|k| {
            let (h, q) = (k / 4, k % 4);
            let (x, y) = (t[4 * h + q % 2], t[4 * h + 2 + q % 2]);
            _mm512_permutex2var_epi64(x, if q < 2 { lo } else { hi }, y)
        });
        for c in 0..8 {
            let q = c % 4;
            let w = if c < 4 { _mm512_shuffle_i64x2::<0x44>(u[q], u[4 + q]) } else { _mm512_shuffle_i64x2::<0xee>(u[q], u[4 + q]) };
            _mm512_storeu_si512(p.add(c) as *mut _, _mm512_permutexvar_epi8(i4, w));
        }
    }
}

/// The stages on pairs of rows per NEON register; the last stage swaps within a register, so it
/// works on even and odd rows separated by TRN1/TRN2. The 32-, 16- and 8-bit stages exchange
/// whole lanes: for rows x, y the stage leaves x = (x_0, y_0, x_2, y_2, ..) and y = (x_1, y_1, x_3,
/// y_3, ..) in lanes of j bits, which is TRN1/TRN2 on j-bit lanes.
#[cfg(target_arch = "aarch64")]
#[inline]
fn transpose64_neon(a: &mut [u64; 64]) {
    use std::arch::aarch64::*;
    // SAFETY: NEON is baseline on AArch64, and the 32 loads and stores of two u64 stay inside `a`.
    unsafe {
        let p = a.as_mut_ptr();
        let mut v: [uint64x2_t; 32] = std::array::from_fn(|i| vld1q_u64(p.add(2 * i)));
        macro_rules! lanes {
            ($j:literal, $to:ident, $from:ident, $trn1:ident, $trn2:ident) => {{
                let h = $j / 2;
                for s in (0..32).step_by(2 * h) {
                    for i in s..s + h {
                        let (x, y) = ($to(v[i]), $to(v[i + h]));
                        v[i] = $from($trn1(x, y));
                        v[i + h] = $from($trn2(x, y));
                    }
                }
            }};
        }
        macro_rules! stage {
            ($j:literal, $m:expr) => {{
                let m = vdupq_n_u64($m);
                let h = $j / 2;
                for s in (0..32).step_by(2 * h) {
                    for i in s..s + h {
                        let t = vandq_u64(veorq_u64(vshrq_n_u64::<$j>(v[i]), v[i + h]), m);
                        v[i + h] = veorq_u64(v[i + h], t);
                        v[i] = veorq_u64(v[i], vshlq_n_u64::<$j>(t));
                    }
                }
            }};
        }
        lanes!(32, vreinterpretq_u32_u64, vreinterpretq_u64_u32, vtrn1q_u32, vtrn2q_u32);
        lanes!(16, vreinterpretq_u16_u64, vreinterpretq_u64_u16, vtrn1q_u16, vtrn2q_u16);
        lanes!(8, vreinterpretq_u8_u64, vreinterpretq_u64_u8, vtrn1q_u8, vtrn2q_u8);
        stage!(4, 0x0F0F_0F0F_0F0F_0F0F);
        stage!(2, 0x3333_3333_3333_3333);
        let m = vdupq_n_u64(0x5555_5555_5555_5555);
        for i in (0..32).step_by(2) {
            let (e, o) = (vtrn1q_u64(v[i], v[i + 1]), vtrn2q_u64(v[i], v[i + 1]));
            let t = vandq_u64(veorq_u64(vshrq_n_u64::<1>(e), o), m);
            let (o, e) = (veorq_u64(o, t), veorq_u64(e, vshlq_n_u64::<1>(t)));
            v[i] = vtrn1q_u64(e, o);
            v[i + 1] = vtrn2q_u64(e, o);
        }
        for (i, x) in v.iter().enumerate() {
            vst1q_u64(p.add(2 * i), *x);
        }
    }
}

#[cfg_attr(any(target_arch = "aarch64", all(target_arch = "x86_64", target_feature = "avx512f", target_feature = "avx512bw", target_feature = "avx512vbmi", target_feature = "gfni")), allow(dead_code))]
#[inline]
fn transpose64_portable(a: &mut [u64; 64]) {
    macro_rules! stage {
        ($j:expr, $m:expr) => {
            for s in (0..64).step_by(2 * $j) {
                for k in s..s + $j {
                    let t = ((a[k] >> $j) ^ a[k + $j]) & $m;
                    a[k + $j] ^= t;
                    a[k] ^= t << $j;
                }
            }
        };
    }
    stage!(32, 0x0000_0000_FFFF_FFFFu64);
    stage!(16, 0x0000_FFFF_0000_FFFFu64);
    stage!(8, 0x00FF_00FF_00FF_00FFu64);
    stage!(4, 0x0F0F_0F0F_0F0F_0F0Fu64);
    stage!(2, 0x3333_3333_3333_3333u64);
    stage!(1, 0x5555_5555_5555_5555u64);
}

/// Per-cycle inputs for one 64-cycle chunk: for every input segment, 64 cycle values (<= 64 bits).
pub trait InputSource: Sync {
    /// Fill `out[s][i]` = value of input segment s at cycle 64*chunk + i.
    fn chunk(&self, chunk: usize, out: &mut [[u64; 64]]);

    /// The input columns this source can rebuild per chunk from the others (for
    /// [`generate_compact`]); none by default. Not a pure query: [`generate_compact`] calls it once,
    /// before any [`InputSource::fill_z`], and a source may switch on the checks that its later
    /// `fill_z` calls need for the rebuilt columns to equal the ones it writes (`TraceInputs`: the
    /// fetch index is pc >> shift on every cycle).
    fn derived(&self, _c: &Circuit) -> Option<Derived> {
        None
    }

    /// Write the input columns of z for 64-cycle chunk `chunk` (bit i of `z[y]` is column y at
    /// cycle 64 chunk + i), leaving every other column untouched. The default transposes each
    /// segment of [`InputSource::chunk`]; sources may pack segments into fewer transposes.
    fn fill_z(&self, c: &Circuit, chunk: usize, z: &mut [u64]) {
        let mut vals = vec![[0u64; 64]; c.inputs.len()];
        self.chunk(chunk, &mut vals);
        for (seg, v) in c.inputs.iter().zip(vals.iter_mut()) {
            transpose64(v);
            for (bit, &zi) in seg.z.iter().enumerate() {
                if zi != usize::MAX {
                    z[zi] = v[bit];
                }
            }
        }
    }
}

/// The defined columns of one chunk, in definition order.
#[inline]
fn eval_defs(c: &Circuit, z: &mut [u64]) {
    let fold = |z: &[u64], v: &[usize]| v.iter().fold(0u64, |acc, &i| acc ^ z[i]);
    for d in &c.defs {
        match d {
            Def::Product { col, a, b, offset } => {
                z[*col] = (fold(z, a) & fold(z, b)) ^ fold(z, offset);
            }
            Def::Select { col, cases } => {
                z[*col] = cases.iter().fold(0, |v, (g, s)| v ^ (fold(z, g) & fold(z, s)));
            }
        }
    }
}

/// Chunks per parallel task of `generate`.
const GEN_CHUNKS: usize = 16;

/// The defined columns of one chunk into a scratch z ([`generate_compact`]), unless its input words
/// equal those of the last chunk this scratch evaluated: z then already holds them (the definitions
/// are a function of the inputs and the constant). Padding-aware: a halted tail repeats one chunk,
/// so its definitions are evaluated once per task; a data check, so the same words for any trace.
struct Defs {
    /// The input columns of z.
    inputs: Vec<usize>,
    /// Their words at the last evaluation in this scratch.
    last: Option<Vec<u64>>,
}

impl Defs {
    fn new(c: &Circuit) -> Self {
        let inputs = c.inputs.iter().flat_map(|seg| seg.z.iter().copied().filter(|&z| z != usize::MAX)).collect();
        Defs { inputs, last: None }
    }

    fn eval(&mut self, c: &Circuit, z: &mut [u64]) {
        if !dense_passes() {
            if let Some(last) = &self.last {
                if self.inputs.iter().zip(last).all(|(&i, &w)| z[i] == w) {
                    return;
                }
            }
        }
        eval_defs(c, z);
        let words = self.inputs.iter().map(|&i| z[i]);
        match &mut self.last {
            Some(last) => last.iter_mut().zip(words).for_each(|(l, w)| *l = w),
            None => self.last = Some(words.collect()),
        }
    }
}

pub fn generate(c: &Circuit, cycles: usize, src: &dyn InputSource) -> Planes {
    let mut planes = DenseBuilder::new(c, cycles);
    planes.push(c, src, cycles / 64);
    planes.finish()
}

/// [`generate`] as the cycles arrive (G5's M4: the planes are built while the run streams, without the run stored):
/// the dense planes of `cycles` cycles, filled a run of 64-cycle chunks at a time in order, each chunk exactly as
/// [`generate`] fills it (its inputs, then the definitions), so the words are [`generate`]'s.
pub struct DenseBuilder {
    z_cols: usize,
    words: usize,
    chunk: Vec<u64>,
    filled: usize,
}

impl DenseBuilder {
    pub fn new(c: &Circuit, cycles: usize) -> DenseBuilder {
        assert!(cycles % 64 == 0);
        let z_cols = 1usize << c.z_bits;
        let words = cycles / 64;
        // Fresh zeroed pages: columns no input or definition writes stay zero, and the first touch happens in
        // parallel in `push`.
        DenseBuilder { z_cols, words, chunk: vec![0u64; z_cols * words], filled: 0 }
    }

    /// Fills the next `chunks` chunks from `src`, whose chunk 0 is the first of them.
    pub fn push(&mut self, c: &Circuit, src: &dyn InputSource, chunks: usize) {
        assert!(self.filled + chunks <= self.words, "chunks beyond the planes");
        let z_cols = self.z_cols;
        fill_chunks(c, z_cols, &mut self.chunk[self.filled * z_cols..(self.filled + chunks) * z_cols], src);
        self.filled += chunks;
    }

    /// Every chunk's storage at once, chunk-major (chunk w at [w·z_cols, (w + 1)·z_cols)), with z_cols: for a caller
    /// that fills disjoint ranges of chunks in parallel with [`fill_chunks`] (the tracer path's stage 2). The planes then count
    /// as filled; the caller fills every chunk.
    pub fn all_chunks_mut(&mut self) -> (usize, &mut [u64]) {
        self.filled = self.words;
        (self.z_cols, &mut self.chunk)
    }

    /// The planes, once every chunk is filled.
    pub fn finish(self) -> Planes {
        assert_eq!(self.filled, self.words, "every chunk filled");
        Planes::dense(self.z_cols, self.words, self.chunk)
    }
}

/// Fills `out`, whole chunks of `z_cols` words, from `src` (its chunk 0 is `out`'s first), as [`DenseBuilder::push`]
/// does: each chunk's constant, `src`'s inputs, then the definitions.
pub fn fill_chunks(c: &Circuit, z_cols: usize, out: &mut [u64], src: &dyn InputSource) {
    debug_assert!(out.len() % z_cols == 0, "whole chunks");
    out.par_chunks_mut(GEN_CHUNKS * z_cols).enumerate().for_each(|(b, blk)| {
        let w0 = b * GEN_CHUNKS;
        for (k, z) in blk.chunks_exact_mut(z_cols).enumerate() {
            z[c.const_z] = u64::MAX;
            src.fill_z(c, w0 + k, z);
            eval_defs(c, z);
        }
    });
}

/// [`generate`] into compact planes ([`Planes`]): only the stored columns are kept (the inputs
/// `src` cannot rebuild, the direct blocks and the blocks named in `keep`).
pub fn generate_compact(c: &Circuit, cycles: usize, src: &dyn InputSource, keep: &[&str]) -> Planes {
    assert!(cycles.is_multiple_of(64));
    let words = cycles / 64;
    let z_cols = 1usize << c.z_bits;
    let map = ColumnMap::new(c, src.derived(c), keep);
    let stride = map.stored.len();
    let mut chunk = vec![0u64; stride * words];
    chunk.par_chunks_mut(GEN_CHUNKS * stride).enumerate().for_each_init(
        || (vec![0u64; z_cols], Defs::new(c)),
        |(z, defs), (b, blk)| {
            let w0 = b * GEN_CHUNKS;
            for (k, out) in blk.chunks_exact_mut(stride).enumerate() {
                // Every stored column is an input or a defined column: written for each chunk.
                z[c.const_z] = u64::MAX;
                src.fill_z(c, w0 + k, z);
                defs.eval(c, z);
                for (o, &y) in out.iter_mut().zip(&map.stored) {
                    *o = z[y as usize];
                }
            }
        },
    );
    Planes { z_cols, words, chunk, stride, map: Some(Arc::new(map)), tail: Default::default() }
}

/// Check every F2 row on every cycle; returns the number of violated (row, cycle) pairs.
pub fn check_f2(c: &Circuit, p: &Planes) -> usize {
    (0..p.words)
        .into_par_iter()
        .map(|w| {
            let mut bad = 0;
            let mut buf = p.buf();
            let cw = p.chunk_into(w, &mut buf);
            for [a, b, cc] in &c.f2 {
                let ev = |v: &Vec<usize>| v.iter().fold(0u64, |acc, &i| acc ^ cw[i]);
                bad += ((ev(a) & ev(b)) ^ ev(cc)).count_ones() as usize;
            }
            bad
        })
        .sum()
}

#[cfg(test)]
mod tests {
    /// Review m1: the tail is kept by its planes. A clone keeps the same tail, an edit of one
    /// planes changes only its own (each answer equals a fresh scan), planes made after others
    /// were dropped find their own tail, and the dense switch turns every tail off.
    #[test]
    fn tail_is_kept_by_its_planes() {
        let n = 12;
        let f = crate::testkit::fixture_words(n, crate::testkit::random_program(1216, (1 << n) * 3 / 8));
        let a = f.planes.clone();
        let tail = a.tail_chunks();
        assert!(tail.len() > 4 && tail.end == a.words, "{tail:?}");
        let mut b = a.clone();
        assert_eq!(b.tail_chunks(), tail);
        let y = f.circuit.blocks.iter().find(|b| b.kind == "direct").map(|b| b.base).expect("a direct block");
        let mid = tail.start + tail.len() / 2;
        *b.dense_word_mut(y, mid) ^= 1 << 40;
        assert_eq!(b.tail_chunks(), mid + 1..b.words);
        assert_eq!(b.tail_chunks(), b.scan_tail());
        assert_eq!(a.tail_chunks(), tail, "the other planes keep their tail");
        // New planes in the storage of dropped ones: their own words decide.
        drop(b);
        let mut c = f.planes.clone();
        for w in 0..c.words {
            *c.dense_word_mut(y, w) ^= 1 << (w % 64);
        }
        assert_eq!(c.tail_chunks(), c.scan_tail());
        assert!(c.tail_chunks().is_empty(), "the last two chunks are not uniform");
        super::DENSE_PASSES.with(|d| d.set(true));
        let off = a.tail_chunks();
        super::DENSE_PASSES.with(|d| d.set(false));
        assert!(off.is_empty() && off.start == a.words);
        assert_eq!(a.tail_chunks(), tail);
    }

    #[test]
    fn transpose64_matches_naive() {
        let mut s = 0x2545_F491_4F6C_DD1Du64;
        let mut a = [0u64; 64];
        for x in a.iter_mut() {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            *x = s;
        }
        let mut t = a;
        super::transpose64(&mut t);
        for i in 0..64 {
            for j in 0..64 {
                assert_eq!((t[j] >> i) & 1, (a[i] >> j) & 1);
            }
        }
        let mut p = a;
        super::transpose64_portable(&mut p);
        assert_eq!(p, t);
    }

    /// The transpose is F2-linear, so agreeing on every single-bit matrix proves it correct.
    #[test]
    fn transpose64_is_correct_on_the_unit_basis() {
        for i in 0..64 {
            for j in 0..64 {
                let mut a = [0u64; 64];
                a[i] = 1 << j;
                let mut p = a;
                super::transpose64(&mut a);
                super::transpose64_portable(&mut p);
                let mut want = [0u64; 64];
                want[j] = 1 << i;
                assert_eq!(a, want, "fast transpose, bit ({i}, {j})");
                assert_eq!(p, want, "portable transpose, bit ({i}, {j})");
            }
        }
    }
}
