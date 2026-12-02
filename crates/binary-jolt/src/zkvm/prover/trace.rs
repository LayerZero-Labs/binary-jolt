//! Trace columns and their bit planes for the guest circuit (J4k's `layout.json`), with the
//! committed components G needs (D.pc_hi, U; no PI).
//!
//! [`TraceJ`] holds the per-cycle values the Jolt stages read beside the planes: the fetch coordinate (Shout's address and the Routers' selectors, J9.1),
//! the RAM read value, window index and Inc_ram (the Routers and RAM Twist, J6.1), the register ports and Inc_reg (the
//! register Twist, J8.4: 7-bit cells). The planes come with J4k's Jolt circuit.

use super::exec::CycleJ;
use super::table::wvec::RowJ;
use crate::zkvm::circuit::Circuit;
use crate::subprotocols::router::rows::FetchTable;
use crate::zkvm::witness::{InputSource, Planes};

/// The Jolt trace of T = 2^n cycles: the columns the stages read beside the planes. Each column is a [`Col`]: the
/// stages read it under its guard, and a proof that owns the witness frees it after its last reader
/// ([`TraceJ::release_routers`], [`TraceJ::release_registers`]).
#[derive(Clone, Debug, Default)]
pub struct TraceJ {
    pub n: usize,
    /// The fetch coordinate pc_F of each cycle (w_pc <= 30 bits): the table row it reads is pc_F[1..w_f+1].
    pub fetch: Col<u32>,
    /// The RAM read value at `ramaddr` (the window index 0 on cycles without an access): the load and store Routers.
    pub ramrv: Col<u64>,
    /// The RAM window index of the access (0 without one; L <= 32 bits): RAM Twist.
    pub ramaddr: Col<u32>,
    /// The committed Inc_ram word: the store Router (G packs it at assembly).
    pub inc_ram: Col<u64>,
    /// The committed Inc_reg word: the register Twist (G packs it at assembly).
    pub inc_reg: Col<u64>,
    /// The register ports ra1 | ra2 << 8 | wa << 16 (7-bit cells, J8.4): the register Twist.
    pub ports: Col<u32>,
    /// Set by an owner that proves once ([`TraceJ::allow_release`]).
    releasable: std::sync::OnceLock<()>,
}

impl PartialEq for TraceJ {
    fn eq(&self, other: &Self) -> bool {
        let TraceJ { n, fetch, ramrv, ramaddr, inc_ram, inc_reg, ports, releasable: _ } = self;
        *n == other.n
            && *fetch == other.fetch
            && *ramrv == other.ramrv
            && *ramaddr == other.ramaddr
            && *inc_ram == other.inc_ram
            && *inc_reg == other.inc_reg
            && *ports == other.ports
    }
}

impl Eq for TraceJ {}

impl TraceJ {
    /// The columns of a padded run (T = 2^n cycles).
    pub fn new(cycles: &[CycleJ]) -> TraceJ {
        let t = cycles.len();
        assert!(t.is_power_of_two(), "a trace of 2^n cycles");
        TraceJ::from_columns(
            t.trailing_zeros() as usize,
            cycles.iter().map(|c| u32::try_from(c.pc_f).expect("pc_F below 2^30")).collect(),
            cycles.iter().map(|c| c.ramrv).collect(),
            cycles.iter().map(|c| u32::try_from(c.ramaddr).expect("a window index below 2^32")).collect(),
            cycles.iter().map(|c| c.inc_ram).collect(),
            cycles.iter().map(|c| c.inc_reg).collect(),
            cycles.iter().map(|c| c.ra1 as u32 | (c.ra2 as u32) << 8 | (c.wa as u32) << 16).collect(),
        )
    }

    /// The trace from its columns, 2^n each (a builder that streams the run): fetch (pc_F), ramrv, ramaddr,
    /// Inc_ram, Inc_reg and the ports, as [`TraceJ::new`] computes them per cycle.
    pub fn from_columns(n: usize, fetch: Vec<u32>, ramrv: Vec<u64>, ramaddr: Vec<u32>, inc_ram: Vec<u64>, inc_reg: Vec<u64>, ports: Vec<u32>) -> TraceJ {
        let t = 1usize << n;
        assert!([fetch.len(), ramrv.len(), ramaddr.len(), inc_ram.len(), inc_reg.len(), ports.len()] == [t; 6], "2^n entries per column");
        TraceJ {
            n,
            fetch: Col::new(fetch),
            ramrv: Col::new(ramrv),
            ramaddr: Col::new(ramaddr),
            inc_ram: Col::new(inc_ram),
            inc_reg: Col::new(inc_reg),
            ports: Col::new(ports),
            releasable: std::sync::OnceLock::new(),
        }
    }

    /// A trace of 2^n cycles without columns (a test kit's placeholder).
    pub fn empty(n: usize) -> TraceJ {
        TraceJ { n, ..TraceJ::default() }
    }

    /// T = 2^n (also once the columns are released).
    pub fn len(&self) -> usize {
        1 << self.n
    }

    pub fn is_empty(&self) -> bool {
        false
    }

    /// Let the release methods free the columns: the proof owns the witness and proves once.
    pub fn allow_release(&self) {
        let _ = self.releasable.set(());
    }

    fn releasable(&self) -> bool {
        self.releasable.get().is_some()
    }

    /// Free the columns only the Routers read (fetch, ramrv, ramaddr, Inc_ram), if the owner allowed it: the frontend
    /// calls it after the store Router. Panics if a reader still holds one. The memory is returned off the prover's
    /// path ([`drop_off_path`]).
    pub fn release_routers(&self) {
        if self.releasable() {
            drop_off_path((self.fetch.take(), self.ramrv.take(), self.ramaddr.take(), self.inc_ram.take()));
        }
    }

    /// Free the register Twist's columns (ports, Inc_reg), if the owner allowed it: the frontend calls it after the
    /// register Twist.
    pub fn release_registers(&self) {
        if self.releasable() {
            drop_off_path((self.ports.take(), self.inc_reg.take()));
        }
    }
}

/// A Jolt circuit input segment's value source (J4k's Jolt CPU circuit: the RV64IMAC protocol's ports with the wide PC).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum SourceJ {
    Pc,
    PcHi,
    Halt,
    Cause,
    NextPc,
    NextPcHi,
    NextHalt,
    NextCause,
    Rom(RomField),
    Rv1,
    Rv2,
    Wv,
    Ra1,
    Ra2,
    Wa,
    RamAddr,
    Rx,
    Ly,
    Mcov,
}

/// The Jolt W fields (J9.1's order).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum RomField {
    Flag(u32),
    Scause,
    Ra1,
    Ra2,
    Wd,
    Mode,
    Imm,
    Pc4,
    Target,
    Mop,
}

fn rom_field(name: &str) -> Option<RomField> {
    use super::table::wvec::kflag::*;
    use RomField::*;
    Some(match name {
        "live" => Flag(LIVE),
        "strap" => Flag(STRAP),
        "scause" => Scause,
        "ebreak" => Flag(EBREAK),
        "last" => Flag(LAST),
        "ra1" => Ra1,
        "ra2" => Ra2,
        "wd" => Wd,
        "use_imm" => Flag(USE_IMM),
        "sub" => Flag(SUB),
        "sgn" => Flag(SGN),
        "jump" => Flag(JUMP),
        "jalr" => Flag(JALR),
        "br_eq" => Flag(BR_EQ),
        "br_lt" => Flag(BR_LT),
        "br_inv" => Flag(BR_INV),
        "mem" => Flag(MEM),
        "store" => Flag(STORE),
        "ld" => Flag(LD),
        "m1" => Flag(M1),
        "m2" => Flag(M2),
        "m3" => Flag(M3),
        "mode" => Mode,
        "xr" => Flag(XR),
        "odd" => Flag(ODD),
        "halt_ok" => Flag(HALT_OK),
        "imm" => Imm,
        "pc4" => Pc4,
        "target" => Target,
        "mop" => Mop,
        _ => return None,
    })
}

fn rom_value(r: &RowJ, f: RomField) -> u64 {
    match f {
        RomField::Flag(b) => (r.flags & b != 0) as u64,
        RomField::Scause => r.scause as u64,
        RomField::Ra1 => r.ra1 as u64,
        RomField::Ra2 => r.ra2 as u64,
        RomField::Wd => r.wd as u64,
        RomField::Mode => r.mode as u64,
        RomField::Imm => r.imm,
        RomField::Pc4 => r.pc4 as u64,
        RomField::Target => r.target as u64,
        RomField::Mop => r.mop as u64,
    }
}

fn source_j(name: &str) -> Option<SourceJ> {
    use SourceJ::*;
    Some(match name {
        "c0.state.pc" => Pc,
        "c0.state.pc_hi" => PcHi,
        "c0.state.halt" => Halt,
        "c0.state.cause" => Cause,
        "next.pc" => NextPc,
        "next.pc_hi" => NextPcHi,
        "next.halt" => NextHalt,
        "next.cause" => NextCause,
        "c0.rv1" => Rv1,
        "c0.rv2" => Rv2,
        "c0.wv" => Wv,
        "c0.ra1" => Ra1,
        "c0.ra2" => Ra2,
        "c0.wa" => Wa,
        "c0.ramaddr" => RamAddr,
        "c0.rx" => Rx,
        "c0.ly" => Ly,
        "c0.mcov" => Mcov,
        _ => Rom(rom_field(name.strip_prefix("c0.rom.")?)?),
    })
}

/// The Jolt circuit's inputs over an executed Jolt run (as the RV64IMAC protocol's `exec::TraceInputs`): the committed PC as
/// D.pc = pc_F[0..16] and D.pc_hi = pc_F[16..] (J9.1; halt and cause are 0 on every Jolt cycle, J5.7), the fetched
/// row's W fields, the register ports and values, the Routers' outputs, and the M table's coverage bit.
pub struct TraceInputsJ<'a, T: FetchTable + ?Sized> {
    cycles: &'a [CycleJ],
    table: &'a T,
    /// The circuit's input segments' sources and how [`InputSource::fill_z`] fills them.
    plan: std::borrow::Cow<'a, InputPlan>,
    /// mcov per cycle as a bit set (bit t % 64 of word t / 64); `None`: zero.
    mcov: Option<&'a [u64]>,
}

/// The 64-bit lanes [`TraceInputsJ::fill_z`] transposes per 64-cycle chunk, each packing input values of one cycle:
/// - `ROM_A`: the row's flags (kflag bits), scause, ra1, ra2 and wd at bits 0, 32, 40, 48 and 56;
/// - `ROM_B`: the row's mode, mop and pc4 at bits 0, 16 and 32;
/// - `PC`: pc_F[0..32] and next pc_F[0..32] at bits 0 and 32 (pc_F < 2^w_pc <= 2^30);
/// - `TARGET`, `IMM`: the row's target and immediate;
/// - `RV1` .. `LY`: the cycle's 64-bit values.
const LANE_ROM_A: usize = 0;
const LANE_ROM_B: usize = 1;
const LANE_PC: usize = 2;
const LANE_TARGET: usize = 3;
const LANE_IMM: usize = 4;
const LANE_RV1: usize = 5;
const LANE_RV2: usize = 6;
const LANE_WV: usize = 7;
const LANE_RX: usize = 8;
const LANE_LY: usize = 9;
const LANES: usize = 10;

/// The sources of a circuit's input segments, and the lanes that carry them ([`InputLanes`]).
#[derive(Clone, Debug)]
struct InputPlan {
    sources: Vec<SourceJ>,
    lanes: InputLanes,
}

/// Where each input bit of the circuit comes from in [`TraceInputsJ::fill_z`]: a lane bit, zero, the mcov word, or (any
/// other segment) [`TraceInputsJ::value`] per cycle. The same words as the default `fill_z` from `chunk`.
#[derive(Clone, Debug, Default)]
struct InputLanes {
    /// Per lane, the (lane bit, z) of the input bits it carries; a lane without any is not transposed.
    bits: [Vec<(u8, u32)>; LANES],
    /// Input columns that are zero on every cycle (halt and cause, and bits above a value's width).
    zero: Vec<u32>,
    /// The z of mcov's bit.
    mcov: Vec<u32>,
    /// Segments filled value by value (indices into the circuit's inputs).
    other: Vec<usize>,
}

impl InputLanes {
    fn new(circuit: &Circuit, sources: &[SourceJ]) -> Self {
        let mut l = InputLanes::default();
        for (i, (seg, &s)) in circuit.inputs.iter().zip(sources).enumerate() {
            // (lane, first lane bit, value width) of the segment's bits, low first.
            let at = match s {
                SourceJ::Rom(RomField::Flag(b)) => Some((LANE_ROM_A, b.trailing_zeros(), 1)),
                SourceJ::Rom(RomField::Scause) => Some((LANE_ROM_A, 32, 8)),
                SourceJ::Rom(RomField::Ra1) => Some((LANE_ROM_A, 40, 8)),
                SourceJ::Rom(RomField::Ra2) => Some((LANE_ROM_A, 48, 8)),
                SourceJ::Rom(RomField::Wd) => Some((LANE_ROM_A, 56, 8)),
                SourceJ::Rom(RomField::Mode) => Some((LANE_ROM_B, 0, 16)),
                SourceJ::Rom(RomField::Mop) => Some((LANE_ROM_B, 16, 16)),
                SourceJ::Rom(RomField::Pc4) => Some((LANE_ROM_B, 32, 32)),
                SourceJ::Rom(RomField::Target) => Some((LANE_TARGET, 0, 32)),
                SourceJ::Rom(RomField::Imm) => Some((LANE_IMM, 0, 64)),
                SourceJ::Pc => Some((LANE_PC, 0, 16)),
                SourceJ::PcHi => Some((LANE_PC, 16, 16)),
                SourceJ::NextPc => Some((LANE_PC, 32, 16)),
                SourceJ::NextPcHi => Some((LANE_PC, 48, 16)),
                SourceJ::Halt | SourceJ::Cause | SourceJ::NextHalt | SourceJ::NextCause => {
                    Some((0, 0, 0))
                }
                SourceJ::Rv1 => Some((LANE_RV1, 0, 64)),
                SourceJ::Rv2 => Some((LANE_RV2, 0, 64)),
                SourceJ::Wv => Some((LANE_WV, 0, 64)),
                SourceJ::Rx => Some((LANE_RX, 0, 64)),
                SourceJ::Ly => Some((LANE_LY, 0, 64)),
                SourceJ::Mcov => {
                    for (j, &z) in seg.z.iter().enumerate().filter(|(_, &z)| z != usize::MAX) {
                        let to = if j == 0 { &mut l.mcov } else { &mut l.zero };
                        to.push(z as u32);
                    }
                    None
                }
                SourceJ::Ra1 | SourceJ::Ra2 | SourceJ::Wa | SourceJ::RamAddr => {
                    l.other.push(i);
                    None
                }
            };
            if let Some((lane, first, width)) = at {
                for (j, &z) in seg.z.iter().enumerate().filter(|(_, &z)| z != usize::MAX) {
                    match (j as u32) < width {
                        true => l.bits[lane].push(((first + j as u32) as u8, z as u32)),
                        false => l.zero.push(z as u32),
                    }
                }
            }
        }
        l
    }
}

impl<'a, T: FetchTable + ?Sized> TraceInputsJ<'a, T> {
    /// Panics on a circuit input segment it cannot fill.
    pub fn new(circuit: &Circuit, cycles: &'a [CycleJ], table: &'a T) -> Self {
        let sources: Vec<SourceJ> = circuit
            .inputs
            .iter()
            .map(|seg| {
                source_j(&seg.name)
                    .unwrap_or_else(|| panic!("unknown kind-1 circuit input {}", seg.name))
            })
            .collect();
        let lanes = InputLanes::new(circuit, &sources);
        TraceInputsJ {
            cycles,
            table,
            plan: std::borrow::Cow::Owned(InputPlan { sources, lanes }),
            mcov: None,
        }
    }

    /// The same circuit's inputs over other cycles and mcov bits (`mcov` covering them), sharing this one's plan.
    pub fn over<'b>(&'b self, cycles: &'b [CycleJ], mcov: &'b [u64]) -> TraceInputsJ<'b, T> {
        assert!(mcov.len() * 64 >= cycles.len());
        TraceInputsJ {
            cycles,
            table: self.table,
            plan: std::borrow::Cow::Borrowed(&*self.plan),
            mcov: Some(mcov),
        }
    }

    /// The coverage column mcov (the M extension), one bit per cycle.
    pub fn with_mcov(mut self, mcov: &'a [u64]) -> Self {
        assert!(mcov.len() * 64 >= self.cycles.len());
        self.mcov = Some(mcov);
        self
    }

    fn value(&self, t: usize, s: SourceJ) -> u64 {
        let c = &self.cycles[t];
        match s {
            SourceJ::Pc => c.pc_f & 0xffff,
            SourceJ::PcHi => c.pc_f >> 16,
            SourceJ::Halt | SourceJ::Cause | SourceJ::NextHalt | SourceJ::NextCause => 0,
            SourceJ::NextPc => c.next_pc_f & 0xffff,
            SourceJ::NextPcHi => c.next_pc_f >> 16,
            SourceJ::Rom(f) => rom_value(self.table.row_at(c.pc_f), f),
            SourceJ::Rv1 => c.rv1,
            SourceJ::Rv2 => c.rv2,
            SourceJ::Wv => c.wv,
            SourceJ::Ra1 => c.ra1 as u64,
            SourceJ::Ra2 => c.ra2 as u64,
            SourceJ::Wa => c.wa as u64,
            SourceJ::RamAddr => c.ramaddr,
            SourceJ::Rx => c.rx,
            SourceJ::Ly => c.ly,
            SourceJ::Mcov => self.mcov.map_or(0, |m| (m[t / 64] >> (t % 64)) & 1),
        }
    }
}

impl<T: FetchTable + ?Sized> InputSource for TraceInputsJ<'_, T> {
    fn chunk(&self, chunk: usize, out: &mut [[u64; 64]]) {
        let base = 64 * chunk;
        assert!(base + 64 <= self.cycles.len(), "chunk beyond the trace");
        for (o, &s) in out.iter_mut().zip(&self.plan.sources) {
            for (i, v) in o.iter_mut().enumerate() {
                *v = self.value(base + i, s);
            }
        }
    }

    /// The default `fill_z`'s words with one row fetch per cycle and one transpose per lane ([`InputLanes`]) instead of
    /// a value and a transpose per segment.
    fn fill_z(&self, c: &Circuit, chunk: usize, z: &mut [u64]) {
        let base = 64 * chunk;
        let cycles = &self.cycles[base..base + 64];
        let InputPlan { sources, lanes: l } = &*self.plan;
        let mut v = [[0u64; 64]; LANES];
        for (i, c) in cycles.iter().enumerate() {
            let r = self.table.row_at(c.pc_f);
            v[LANE_ROM_A][i] = r.flags as u64
                | (r.scause as u64) << 32
                | (r.ra1 as u64) << 40
                | (r.ra2 as u64) << 48
                | (r.wd as u64) << 56;
            v[LANE_ROM_B][i] = r.mode as u64 | (r.mop as u64) << 16 | (r.pc4 as u64) << 32;
            v[LANE_PC][i] = c.pc_f as u32 as u64 | (c.next_pc_f as u32 as u64) << 32;
            v[LANE_TARGET][i] = r.target as u64;
            v[LANE_IMM][i] = r.imm;
            v[LANE_RV1][i] = c.rv1;
            v[LANE_RV2][i] = c.rv2;
            v[LANE_WV][i] = c.wv;
            v[LANE_RX][i] = c.rx;
            v[LANE_LY][i] = c.ly;
        }
        for (lane, bits) in v.iter_mut().zip(&l.bits) {
            if !bits.is_empty() {
                crate::zkvm::witness::transpose64(lane);
                for &(b, y) in bits {
                    z[y as usize] = lane[b as usize];
                }
            }
        }
        for &y in &l.zero {
            z[y as usize] = 0;
        }
        let mcov = self.mcov.map_or(0, |m| m[chunk]);
        for &y in &l.mcov {
            z[y as usize] = mcov;
        }
        for &i in &l.other {
            let mut w = [0u64; 64];
            for (k, x) in w.iter_mut().enumerate() {
                *x = self.value(base + k, sources[i]);
            }
            crate::zkvm::witness::transpose64(&mut w);
            for (&y, &x) in c.inputs[i].z.iter().zip(&w) {
                if y != usize::MAX {
                    z[y] = x;
                }
            }
        }
    }
}

/// The honest coverage column mcov (rv64m.md M3 item 5) when the run has an M table: 1 exactly on the cycles of M rows
/// (every Jolt cycle is normal), as a bit set (bit t % 64 of word t / 64).
pub fn mcov_bits(cycles: &[CycleJ]) -> Vec<u64> {
    let mut m = vec![0u64; cycles.len().div_ceil(64)];
    for (t, c) in cycles.iter().enumerate() {
        if c.mop != 0 {
            m[t / 64] |= 1 << (t % 64);
        }
    }
    m
}

/// The dense Jolt planes of a padded run (T = 2^n >= 64 cycles) under the Jolt CPU circuit.
pub fn planes<T: FetchTable + ?Sized>(circuit: &Circuit, cycles: &[CycleJ], table: &T, mcov: Option<&[u64]>) -> Planes {
    let mut src = TraceInputsJ::new(circuit, cycles, table);
    if let Some(m) = mcov {
        src = src.with_mcov(m);
    }
    crate::zkvm::witness::generate(circuit, cycles.len(), &src)
}

/// The violated (F128 row, cycle) pairs of a witness: the packed rows A·B = C over GF(2^128) with A = Σ k·z_y
/// (`witness::check_f2` checks the F2 rows). For tests.
pub fn check_f128(c: &Circuit, p: &Planes) -> usize {
    use crate::protocol::K;
    use rayon::prelude::*;
    (0..p.words)
        .into_par_iter()
        .map(|w| {
            let mut buf = p.buf();
            let cw = p.chunk_into(w, &mut buf);
            let form = |terms: &[(usize, u128)]| {
                let mut v = [0u128; 64];
                for &(y, k) in terms {
                    let mut bits = cw[y];
                    while bits != 0 {
                        v[bits.trailing_zeros() as usize] ^= k;
                        bits &= bits - 1;
                    }
                }
                v
            };
            let mut bad = 0;
            for [a, b, cc] in &c.f128 {
                let (a, b, cc) = (form(a), form(b), form(cc));
                bad += (0..64).filter(|&i| K::from_raw(a[i]) * K::from_raw(b[i]) != K::from_raw(cc[i])).count();
            }
            bad
        })
        .sum()
}

/// G's component U (J7.2): the untrusted advice string zero-padded to D = 2^d_U bytes, as D/8 little-endian
/// doublewords (U(o ‖ j) = bit o of word j). Panics if the string is longer than D or d_U < 3.
pub fn untrusted_words(s: &[u8], d_u: u32) -> Vec<u64> {
    assert!(d_u >= 3, "d_U >= 3 (J7.2)");
    let d = 1usize << d_u;
    assert!(s.len() <= d, "the untrusted string fits D = 2^d_U bytes");
    let mut w = vec![0u64; d / 8];
    for (i, &b) in s.iter().enumerate() {
        w[i / 8] |= (b as u64) << (8 * (i % 8));
    }
    w
}

/// Drops released witness memory on a detached thread, so that returning tens of GB to the system (munmap) runs beside
/// the next stages instead of on the prover's path (m2-m1: +6 % WHIR prove time when freed inline before
/// Mosaic). The values are plain owned buffers (`Vec`s, [`Planes`]): dropping them touches no shared state but the
/// allocator and the planes' `Arc<ColumnMap>` count (atomic); nothing waits for the thread (a process exit ends it).
pub(super) fn drop_off_path<V: Send + 'static>(v: V) {
    std::thread::Builder::new()
        .name("binary-jolt-drop".into())
        .spawn(move || drop(v))
        .map(|_| ())
        .unwrap_or_else(|_| ()); // no thread: the closure (and the value) was dropped here, inline
}

/// The CPU part of [`crate::zkvm::prover::types::WitnessJ`] (J4x extends it): the Jolt z planes and the trace columns. The
/// stages read the planes under [`CpuWitness::planes`]'s guard; a proof that owns the witness
/// ([`CpuWitness::allow_release`]) frees them after the last stage that reads them (Shout), before Mosaic and the
/// openings.
pub struct CpuWitness {
    planes: std::sync::RwLock<Option<Planes>>,
    pub trace: TraceJ,
}

/// The CPU planes, borrowed while the guard lives.
pub struct PlanesRef<'a>(std::sync::RwLockReadGuard<'a, Option<Planes>>);

impl std::ops::Deref for PlanesRef<'_> {
    type Target = Planes;
    fn deref(&self) -> &Planes {
        self.0.as_ref().expect("the CPU planes were released")
    }
}

impl CpuWitness {
    pub fn new(planes: Planes, trace: TraceJ) -> CpuWitness {
        CpuWitness { planes: std::sync::RwLock::new(Some(planes)), trace }
    }

    /// The z planes. Take one guard per thread at a time (a recursive read may panic) and pass `&*guard` on.
    pub fn planes(&self) -> PlanesRef<'_> {
        PlanesRef(self.planes.read().expect("CPU planes lock"))
    }

    /// The z planes, for the owner.
    pub fn planes_mut(&mut self) -> &mut Planes {
        self.planes.get_mut().expect("CPU planes lock").as_mut().expect("the CPU planes were released")
    }

    /// Let the release methods free the planes and the trace columns: the proof owns the witness and proves once.
    pub fn allow_release(&self) {
        self.trace.allow_release();
    }

    /// Free the planes and every trace column, if the owner allowed it: the frontend calls it after Shout. Panics if a
    /// reader still holds the planes.
    pub fn release(&self) {
        if self.trace.releasable() {
            let planes = self.planes.try_write().expect("released CPU planes have no reader").take();
            drop_off_path(planes);
            self.trace.release_routers();
            self.trace.release_registers();
        }
    }
    /// The CPU witness of an honest run (plan §3.6 item 4): the Jolt z planes of `circuits.cpu` over the padded run
    /// (the fetched rows from `table`, the coverage column mcov when the run has an M table) and its trace columns.
    /// `circuits` must be [`CircuitsJ::new`](super::circuit::CircuitsJ::new) at the run's n, L, the table's w_pc, P
    /// and the run's ℓ.
    pub fn from_run<T: FetchTable + ?Sized>(h: &super::honest::HonestJ, circuits: &super::circuit::CircuitsJ, table: &T) -> CpuWitness {
        let cycles = &h.run.cycles;
        assert_eq!(cycles.len(), 1 << h.n, "a run padded to 2^n cycles");
        let mcov = (h.l != crate::subprotocols::mtable::NO_TABLE).then(|| mcov_bits(cycles));
        CpuWitness::new(planes(&circuits.cpu, cycles, table, mcov.as_deref()), TraceJ::new(cycles))
    }
}

/// A trace column the prover frees once its last stage is done:
/// readers hold [`Col::read`] while they use it, and the release fails loudly if one still does.
#[derive(Debug, Default)]
pub struct Col<T>(std::sync::RwLock<Vec<T>>);

impl<T> Col<T> {
    pub fn new(v: Vec<T>) -> Self {
        Col(std::sync::RwLock::new(v))
    }

    /// The column, borrowed while the guard lives (empty once released: an index then panics).
    /// Take one guard per column per thread at a time: `RwLock::read` may panic on a recursive read.
    pub fn read(&self) -> std::sync::RwLockReadGuard<'_, Vec<T>> {
        self.0.read().expect("trace column lock")
    }

    /// The column, for its owner.
    pub fn get_mut(&mut self) -> &mut Vec<T> {
        self.0.get_mut().expect("trace column lock")
    }

    /// The column's data, leaving it empty (the caller frees it, e.g. off the prover's path); panics if a reader still
    /// holds it.
    pub(crate) fn take(&self) -> Vec<T> {
        let mut v = self.0.try_write().expect("a released trace column has no reader");
        std::mem::take(&mut *v)
    }
}

impl<T: Clone> Clone for Col<T> {
    fn clone(&self) -> Self {
        Col::new(self.read().clone())
    }
}

impl<T: PartialEq> PartialEq for Col<T> {
    fn eq(&self, other: &Self) -> bool {
        std::ptr::eq(self, other) || *self.read() == *other.read()
    }
}

impl<T: Eq> Eq for Col<T> {}
