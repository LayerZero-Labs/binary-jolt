//! Fast binary-jolt execution machine (`datapath_rv64imac.micro_step` over the T72 one-cycle machine).
//!
//! One micro-cycle per instruction; halted cycles repeat the halted state and read x10. Every
//! cycle, active or not, reads the ROM row at its fetch index (change D). The binary-jolt bounds make an
//! execution unsatisfiable (a typed error, not a trap): a successor PC needing bit 16 or above, and
//! a memory access whose word index is at least 2^L.
//!
//! M-extension (specs/binary-jolt/rv64m.md M1, M2): an M word compiles to the M row (ra1 = rs2,
//! ra2 = rs1, use_imm = 1, imm = 2^64 - 1, mop = e_op), which the micro-step executes like any
//! row: rv1 = y = reg[rs2], rv2 = x = reg[rs1], the adder computes y - 1, and wv = op(x, y) when
//! rd != x0.
//!
//! RV64IMAC (RV64IMAC, IALIGN = 16 for every image; [`Isa::Rv64imac`], the default): the micro-step on
//! the halfword table ([`Rom::rv64imac`]). Every cycle reads row pc[0:16]; no PC or control target
//! is misaligned, so there is no cause-0 trap and no target fault (JALR clears bit 0, and premise P3
//! makes every other target even); every running cycle is active (active = 1 + halt); register
//! fields are 6 bits (x32..x63 are the A sequences' virtual registers, zero initially). An image
//! without C or A words runs the same instructions as under the BitZ word table, except that a jump
//! to 2 mod 4 executes the parcel there. The word table ([`Isa::Rv64i`], [`Isa::Rv64im`]: fetch
//! pc[2:16], cause-0 and target faults, 5-bit registers) stays as a test oracle; the RV64IMAC protocol does not
//! prove it.

use crate::rom::{flag, mode, ImageError, Layout, Rom, RomRow, HALFWORD_ROWS, ROM_WORDS};

/// ELF images for execute-only RV64IMAC runs (M2's ACT4 S2 harness).
pub mod elf;

pub const PC_BITS: u32 = 16;
pub const DEFAULT_LOG_RAM_WORDS: u32 = 20;
/// Dense RAM is allocated lazily (zeroed pages), so L is capped to keep the reservation sane.
pub const MAX_LOG_RAM_WORDS: u32 = 30;
/// Register cells: x0..x31 are the guest registers (the word table's 5-bit fields; halted rows read
/// x10), x32..x63 the virtual registers of RV64IMAC sequences (6-bit fields, halfword table only).
pub const REGS: usize = 64;
/// EEI input windows (byte addresses).
pub const PUBLIC_INPUT: u64 = 4096;
pub const PRIVATE_INPUT: u64 = 4224;
pub const INPUT_BYTES: usize = 128;
/// The EEI's cap on the sparse public memory: at most 2^13 nonzero 8-byte words outside the two
/// input windows (the RV64IMAC protocol; BitZ allowed 1024). A statement constant: `Init::eei` refuses a longer list
/// and the prover and verifier refuse a statement whose public memory has more such words
/// ([`public_memory_words`]). The RAM Twist verifier evaluates M0 in O(words · L).
pub const PUBLIC_MEMORY_WORDS: usize = 1 << 13;

/// The sparse public memory words of a statement's public RAM list (word index, value): the words
/// outside the public input window, which the list also carries. The EEI caps it at
/// [`PUBLIC_MEMORY_WORDS`].
pub fn public_memory_words(public: &[(u64, u64)]) -> usize {
    let window = PUBLIC_INPUT >> 3..(PUBLIC_INPUT + INPUT_BYTES as u64) >> 3;
    public.iter().filter(|(k, _)| !window.contains(k)).count()
}

/// The instruction set the executor implements. `Rv64imac` (the default) executes RV64IMAC on the
/// halfword table, the RV64IMAC EEI. `Rv64i` and `Rv64im` both execute RV64IM on the BitZ word table
/// (the ROM compiles M words to M rows), the test oracle.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum Isa {
    Rv64i,
    Rv64im,
    #[default]
    Rv64imac,
}

impl Isa {
    /// The table layout the ISA runs on.
    pub fn layout(self) -> Layout {
        match self {
            Isa::Rv64i | Isa::Rv64im => Layout::Word,
            Isa::Rv64imac => Layout::Halfword,
        }
    }

    /// The table of `words` for this ISA: the word table, or for `Rv64imac` the halfword table under
    /// A mode 1 ([`Rom::rv64imac`]: A instructions execute; [`Rom::rv64imc`] is A mode 0).
    pub fn rom(self, words: &[u32]) -> Result<Rom, ImageError> {
        match self {
            Isa::Rv64i | Isa::Rv64im if words.len() > ROM_WORDS => Err(ImageError::TooLong { words: words.len() }),
            Isa::Rv64i | Isa::Rv64im => Ok(Rom::new(words)),
            Isa::Rv64imac => Rom::rv64imac(words),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Config {
    pub log_ram_words: u32,
    pub isa: Isa,
}

impl Default for Config {
    /// L = 20 and the RV64IMAC EEI (RV64IMAC on the halfword table).
    fn default() -> Self {
        Config { log_ram_words: DEFAULT_LOG_RAM_WORDS, isa: Isa::Rv64imac }
    }
}

/// Why an execution leaves the binary-jolt EEI (the reference raises `datapath_rv64imac.Unsatisfiable`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Unsat {
    /// "RAM word index outside the bounded layout"
    RamOutsideLayout,
    /// "control transfer outside the code image"
    TransferOutsideImage,
}

impl Unsat {
    pub fn reference_message(self) -> &'static str {
        match self {
            Unsat::RamOutsideLayout => "RAM word index outside the bounded layout",
            Unsat::TransferOutsideImage => "control transfer outside the code image",
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ExecError {
    /// Cycle `cycle` has no satisfying witness; cycles before it are valid.
    Unsatisfiable { cycle: usize, reason: Unsat },
    /// Bad initial state (register file, memory word outside 2^L, input window collision).
    Init(String),
}

impl std::fmt::Display for ExecError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            ExecError::Unsatisfiable { cycle, reason } => {
                write!(f, "unsatisfiable at cycle {cycle}: {}", reason.reference_message())
            }
            ExecError::Init(s) => write!(f, "initial state: {s}"),
        }
    }
}

impl std::error::Error for ExecError {}

/// Initial architectural state: guest registers and nonzero RAM words (word index, value).
#[derive(Clone, Debug)]
pub struct Init {
    pub registers: [u64; 32],
    pub memory: Vec<(u64, u64)>,
}

impl Default for Init {
    fn default() -> Self {
        Init::with_memory(Vec::new())
    }
}

impl Init {
    /// `datapath.initial_machine(memory, None)`: sp = 8192, a0 = 4096, given RAM words.
    pub fn with_memory(memory: Vec<(u64, u64)>) -> Init {
        let mut registers = [0u64; 32];
        registers[2] = 8192;
        registers[10] = 4096;
        Init { registers, memory }
    }

    /// `oracle.initial(public_input, private_input, public_memory)`: sparse public memory (at most
    /// [`PUBLIC_MEMORY_WORDS`] aligned ascending byte addresses, nonzero values, outside the input
    /// windows) plus the two 128-byte input windows at 4096 and 4224.
    pub fn eei(
        public_input: &[u8; INPUT_BYTES],
        private_input: &[u8; INPUT_BYTES],
        public_memory: &[(u64, u64)],
    ) -> Result<Init, ExecError> {
        if public_memory.len() > PUBLIC_MEMORY_WORDS {
            return Err(ExecError::Init(format!("more than {PUBLIC_MEMORY_WORDS} public memory words")));
        }
        let mut memory = Vec::new();
        let mut previous: Option<u64> = None;
        for &(address, value) in public_memory {
            if address & 7 != 0
                || previous.is_some_and(|p| address <= p)
                || value == 0
                || (PUBLIC_INPUT..PRIVATE_INPUT + INPUT_BYTES as u64).contains(&address)
            {
                return Err(ExecError::Init("non-canonical public memory or input-window collision".into()));
            }
            previous = Some(address);
            memory.push((address >> 3, value));
        }
        for (base, data) in [(PUBLIC_INPUT, public_input), (PRIVATE_INPUT, private_input)] {
            for (index, chunk) in data.chunks_exact(8).enumerate() {
                let value = u64::from_le_bytes(chunk.try_into().unwrap());
                if value != 0 {
                    memory.push(((base >> 3) + index as u64, value));
                }
            }
        }
        Ok(Init::with_memory(memory))
    }
}

/// One executed micro-cycle: state, next state, ports and side values (80 bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Cycle {
    pub rv1: u64,
    pub rv2: u64,
    pub wv: u64,
    /// Universal shift Router output Y(q_kind, b, xa).
    pub rx: u64,
    /// Load Router output from the ungated RAM read value (binary-jolt change E).
    pub ly: u64,
    /// RAM read value at `ramaddr` (word 0 on cycles without an access).
    pub ramrv: u64,
    /// wv XOR register value at `wa` before the write.
    pub inc_reg: u64,
    /// new XOR old RAM word at `ramaddr` (the store Router output; zero without a normal access).
    pub inc_ram: u64,
    /// RAM word index (zero without an access).
    pub ramaddr: u32,
    pub pc: u16,
    pub next_pc: u16,
    /// ROM row read this cycle, on every cycle: pc[2:16] (word table) or pc[0:16] (halfword table).
    pub fetch: u16,
    pub ra1: u8,
    pub ra2: u8,
    pub wa: u8,
    /// The committed `offset` column: low three bits of the circuit's adder sum (on BEQ/BNE rows
    /// the circuit adds 0 and -(rv1 ^ rv2)).
    pub offset: u8,
    /// cause in bits 0..4, next cause in bits 4..8.
    pub causes: u8,
    /// See the `F_*` constants.
    pub flags: u8,
}

pub const F_HALT: u8 = 1;
pub const F_NEXT_HALT: u8 = 2;
pub const F_MEMORY_ACCESS: u8 = 4;
pub const F_ACTIVE: u8 = 8;
pub const F_NORMAL: u8 = 16;

impl Cycle {
    #[inline]
    pub fn halt(&self) -> bool {
        self.flags & F_HALT != 0
    }
    #[inline]
    pub fn next_halt(&self) -> bool {
        self.flags & F_NEXT_HALT != 0
    }
    #[inline]
    pub fn cause(&self) -> u8 {
        self.causes & 15
    }
    #[inline]
    pub fn next_cause(&self) -> u8 {
        self.causes >> 4
    }
    #[inline]
    pub fn memory_access(&self) -> bool {
        self.flags & F_MEMORY_ACCESS != 0
    }
    #[inline]
    pub fn active(&self) -> bool {
        self.flags & F_ACTIVE != 0
    }
    #[inline]
    pub fn normal(&self) -> bool {
        self.flags & F_NORMAL != 0
    }
}

/// The per-cycle trace values the prover reads once the witness planes exist and the planes do not
/// hold, one column each (34 bytes per cycle against a [`Cycle`]'s 80): the frontend reads the
/// rest of a cycle (ports, register and RAM values, addresses, program counters) from the planes,
/// so the trace itself can be dropped after witness generation. Equality compares the columns'
/// data only, not whether an owner allowed the release.
#[derive(Clone, Debug, Default)]
pub struct TraceColumns {
    /// The ROM row read ([`Cycle::fetch`]): the Routers' kind flags.
    pub fetch: Col<u16>,
    /// The RAM read value: the load and store Routers.
    pub ramrv: Col<u64>,
    /// The committed Inc_ram word: the store Router, RAM Twist and Mosaic.
    pub inc_ram: Vec<u64>,
    /// The RAM word index: RAM Twist.
    pub ramaddr: Col<u32>,
    /// The committed Inc_reg word: register Twist and Mosaic.
    pub inc_reg: Vec<u64>,
    /// The register ports ra1 | ra2 << 8 | wa << 16: register Twist.
    pub ports: Vec<u32>,
    /// Set by an owner that lets the stages free the RAM-phase columns
    /// ([`TraceColumns::allow_release`]).
    releasable: std::sync::OnceLock<()>,
}

/// A trace column the prover frees once its last stage is done ([`TraceColumns::release_ram`]):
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

    /// Free the column; panics if a reader still holds it.
    pub(crate) fn free(&self) {
        drop(self.take());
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

impl PartialEq for TraceColumns {
    fn eq(&self, other: &Self) -> bool {
        let TraceColumns { fetch, ramrv, inc_ram, ramaddr, inc_reg, ports, releasable: _ } = self;
        *fetch == other.fetch && *ramrv == other.ramrv && *inc_ram == other.inc_ram && *ramaddr == other.ramaddr && *inc_reg == other.inc_reg && *ports == other.ports
    }
}

impl Eq for TraceColumns {}

impl TraceColumns {
    /// Let [`TraceColumns::release_ram`] free the RAM-phase columns (the proof owns them and
    /// proves once).
    pub fn allow_release(&self) {
        let _ = self.releasable.set(());
    }

    /// Free the columns only the Routers and RAM Twist read (fetch, ramrv, ramaddr), if the owner
    /// allowed it: the frontend calls it after RAM Twist.
    pub fn release_ram(&self) {
        if self.releasable.get().is_some() {
            self.fetch.free();
            self.ramrv.free();
            self.ramaddr.free();
        }
    }

    /// The columns of `cycles`, in parallel.
    pub fn new(cycles: &[Cycle]) -> Self {
        use rayon::prelude::*;
        let t = cycles.len();
        let (mut fetch, mut ramrv, mut ramaddr) = (Vec::<u16>::with_capacity(t), Vec::<u64>::with_capacity(t), Vec::<u32>::with_capacity(t));
        let mut c = TraceColumns {
            fetch: Col::default(),
            ramrv: Col::default(),
            inc_ram: Vec::with_capacity(t),
            ramaddr: Col::default(),
            inc_reg: Vec::with_capacity(t),
            ports: Vec::with_capacity(t),
            releasable: Default::default(),
        };
        const CHUNK: usize = 1 << 12;
        cycles
            .par_chunks(CHUNK)
            .zip(fetch.spare_capacity_mut()[..t].par_chunks_mut(CHUNK))
            .zip(ramrv.spare_capacity_mut()[..t].par_chunks_mut(CHUNK))
            .zip(c.inc_ram.spare_capacity_mut()[..t].par_chunks_mut(CHUNK))
            .zip(ramaddr.spare_capacity_mut()[..t].par_chunks_mut(CHUNK))
            .zip(c.inc_reg.spare_capacity_mut()[..t].par_chunks_mut(CHUNK))
            .zip(c.ports.spare_capacity_mut()[..t].par_chunks_mut(CHUNK))
            .for_each(|((((((cs, fe), rv), ir), ad), ig), po)| {
                for (k, x) in cs.iter().enumerate() {
                    fe[k].write(x.fetch);
                    rv[k].write(x.ramrv);
                    ir[k].write(x.inc_ram);
                    ad[k].write(x.ramaddr);
                    ig[k].write(x.inc_reg);
                    po[k].write(x.ra1 as u32 | (x.ra2 as u32) << 8 | (x.wa as u32) << 16);
                }
            });
        // SAFETY: the chunks of the six columns partition their first t slots alongside the
        // cycles, and every slot was written above.
        unsafe {
            fetch.set_len(t);
            ramrv.set_len(t);
            c.inc_ram.set_len(t);
            ramaddr.set_len(t);
            c.inc_reg.set_len(t);
            c.ports.set_len(t);
        }
        (c.fetch, c.ramrv, c.ramaddr) = (Col::new(fetch), Col::new(ramrv), Col::new(ramaddr));
        c
    }

    /// Cycles in the trace.
    pub fn len(&self) -> usize {
        self.inc_reg.len()
    }

    pub fn is_empty(&self) -> bool {
        self.inc_reg.is_empty()
    }

    /// (ra1, ra2, wa) of cycle u.
    #[inline]
    pub fn ports_of(&self, u: usize) -> (u8, u8, u8) {
        let p = self.ports[u];
        (p as u8, (p >> 8) as u8, (p >> 16) as u8)
    }

    /// Zeroed columns for `t` cycles, to be written through [`TraceColumns::sink`] (fresh zero pages,
    /// first touched by the writers).
    pub fn zeroed(t: usize) -> Self {
        TraceColumns { fetch: Col::new(vec![0; t]), ramrv: Col::new(vec![0; t]), inc_ram: vec![0; t], ramaddr: Col::new(vec![0; t]), inc_reg: vec![0; t], ports: vec![0; t], releasable: Default::default() }
    }

    /// A view through which threads write disjoint cycles of the columns
    /// ([`inputs::TraceInputs::with_columns`]: the witness pass writes them as it reads the cycles).
    pub fn sink(&mut self) -> ColumnsSink<'_> {
        use std::sync::atomic::{AtomicU16, AtomicU32, AtomicU64};
        /// An integer column viewed as its atomic type.
        ///
        /// # Safety
        /// `A` is the atomic type of the integer `T` (same size, alignment and bit validity).
        unsafe fn view<T, A>(v: &mut [T]) -> &[A] {
            assert!(std::mem::size_of::<T>() == std::mem::size_of::<A>() && std::mem::align_of::<T>() == std::mem::align_of::<A>());
            // SAFETY: same layout (asserted, and the caller's contract), and the view borrows the
            // column mutably for its life, so no other access aliases it.
            unsafe { &*(v as *mut [T] as *const [A]) }
        }
        // SAFETY: each pair is an integer and its atomic type.
        unsafe {
            ColumnsSink {
                fetch: view::<u16, AtomicU16>(self.fetch.get_mut()),
                ramrv: view::<u64, AtomicU64>(self.ramrv.get_mut()),
                inc_ram: view::<u64, AtomicU64>(&mut self.inc_ram),
                ramaddr: view::<u32, AtomicU32>(self.ramaddr.get_mut()),
                inc_reg: view::<u64, AtomicU64>(&mut self.inc_reg),
                ports: view::<u32, AtomicU32>(&mut self.ports),
            }
        }
    }
}

/// Shared write access to [`TraceColumns`] (relaxed stores, which are plain stores on the targets).
pub struct ColumnsSink<'a> {
    fetch: &'a [std::sync::atomic::AtomicU16],
    ramrv: &'a [std::sync::atomic::AtomicU64],
    inc_ram: &'a [std::sync::atomic::AtomicU64],
    ramaddr: &'a [std::sync::atomic::AtomicU32],
    inc_reg: &'a [std::sync::atomic::AtomicU64],
    ports: &'a [std::sync::atomic::AtomicU32],
}

impl ColumnsSink<'_> {
    /// The columns of `cycles`, which are cycles base .. base + cycles.len().
    pub fn write(&self, base: usize, cycles: &[Cycle]) {
        use std::sync::atomic::Ordering::Relaxed;
        for (k, x) in cycles.iter().enumerate() {
            let t = base + k;
            self.fetch[t].store(x.fetch, Relaxed);
            self.ramrv[t].store(x.ramrv, Relaxed);
            self.inc_ram[t].store(x.inc_ram, Relaxed);
            self.ramaddr[t].store(x.ramaddr, Relaxed);
            self.inc_reg[t].store(x.inc_reg, Relaxed);
            self.ports[t].store(x.ra1 as u32 | (x.ra2 as u32) << 8 | (x.wa as u32) << 16, Relaxed);
        }
    }
}

/// Architectural machine: 64 register cells (x32..x63 used by RV64IMAC sequences only), 16-bit
/// PC, halt/cause and a dense 2^L-word RAM.
#[derive(Clone)]
pub struct Machine {
    pub pc: u16,
    pub halt: bool,
    pub cause: u8,
    pub regs: [u64; REGS],
    pub ram: Vec<u64>,
    pub log_ram_words: u32,
}

impl Machine {
    pub fn new(init: &Init, log_ram_words: u32) -> Result<Machine, ExecError> {
        if !(1..=MAX_LOG_RAM_WORDS).contains(&log_ram_words) {
            return Err(ExecError::Init(format!("log_ram_words {log_ram_words} outside 1..={MAX_LOG_RAM_WORDS}")));
        }
        if init.registers[0] != 0 {
            return Err(ExecError::Init("x0 must be zero".into()));
        }
        let mut regs = [0u64; REGS];
        regs[..32].copy_from_slice(&init.registers);
        let mut ram = vec![0u64; 1usize << log_ram_words];
        for &(index, value) in &init.memory {
            if index >> log_ram_words != 0 {
                return Err(ExecError::Init(format!("initial RAM word {index} outside 2^{log_ram_words}")));
            }
            ram[index as usize] = value;
        }
        Ok(Machine { pc: 0, halt: false, cause: 0, regs, ram, log_ram_words })
    }

    /// Nonzero RAM words (index, value), ascending.
    pub fn memory(&self) -> Vec<(u64, u64)> {
        self.ram.iter().enumerate().filter(|(_, &v)| v != 0).map(|(k, &v)| (k as u64, v)).collect()
    }

    /// Execute one micro-cycle of the BitZ EEI (RV64IM) on the word table (`rows` of [`Rom::new`],
    /// the test oracle; panics on a table of the other layout). On error the machine is left
    /// unchanged.
    #[inline(always)]
    pub fn step(&mut self, rows: &[RomRow]) -> Result<Cycle, Unsat> {
        self.micro_step::<false>(rows)
    }

    /// Execute one micro-cycle of the RV64IMAC EEI (RV64IMAC) on the halfword table (`rows` of
    /// [`Rom::rv64imac`]; panics on a table of the other layout).
    #[inline(always)]
    pub fn step_rv64imac(&mut self, rows: &[RomRow]) -> Result<Cycle, Unsat> {
        self.micro_step::<true>(rows)
    }

    /// One micro-cycle on the word table (`HALFWORD = false`: IALIGN = 32, fetch pc[2:16], cause-0
    /// and target faults, 5-bit registers; the legacy branch) or the halfword table (IALIGN = 16,
    /// fetch pc[0:16], no alignment faults, 6-bit registers).
    #[inline(always)]
    fn micro_step<const HALFWORD: bool>(&mut self, rows: &[RomRow]) -> Result<Cycle, Unsat> {
        let pc = self.pc as u64;
        let halt = self.halt;
        // Every 16-bit PC is inside the image, so active = running * aligned (always aligned with
        // IALIGN = 16).
        let aligned = HALFWORD || pc & 3 == 0;
        let active = !halt && aligned;
        // The table must be of this layout (it also lets the compiler drop the fetch bound check).
        assert_eq!(rows.len(), if HALFWORD { HALFWORD_ROWS } else { ROM_WORDS }, "ROM table of the other layout");
        let fetch = if HALFWORD { pc as usize } else { (pc >> 2) as usize };
        let regs = if HALFWORD { 63 } else { 31 };
        let f = &rows[fetch];
        let fl = f.flags;
        let has = |b: u32| fl & b != 0;
        let ra1 = if halt { 10 } else if active { f.ra1 } else { 0 };
        let ra2 = if active { f.ra2 } else { 0 };
        let rv1 = self.regs[ra1 as usize & regs];
        let rv2 = self.regs[ra2 as usize & regs];

        // The circuit's shared adder: XA = (1 + br_eq) rv1, B = rv1 ^ rv2 on EQ rows, else imm or
        // rv2, sub' = sub + br_eq. On non-EQ rows this is exactly datapath.micro_step's scalar sum;
        // on EQ rows (BEQ/BNE: no memory, mode, JALR or alignment masks) only `offset` reads it.
        let br_eq = has(flag::BR_EQ);
        let b_dp = if has(flag::USE_IMM) { f.imm } else { rv2 };
        let xa = if br_eq { 0 } else { rv1 };
        let b = if br_eq { rv1 ^ rv2 } else { b_dp };
        let sub = has(flag::SUB) ^ br_eq;
        let s = xa.wrapping_add(if sub { !b } else { b }).wrapping_add(sub as u64);
        let x = active && !has(flag::STRAP);
        let misaligned = (has(flag::M1) && s & 1 != 0) || (has(flag::M2) && s & 2 != 0) || (has(flag::M3) && s & 4 != 0);
        let f_mem = x && misaligned;
        let lt = if has(flag::SGN) { (rv1 as i64) < (b_dp as i64) } else { rv1 < b_dp };
        let cond = ((br_eq && rv1 == b_dp) || (has(flag::BR_LT) && lt)) ^ has(flag::BR_INV);
        let ctl = has(flag::JUMP) || cond;
        let target = if has(flag::JALR) { s & !1 } else { f.target };
        let f_tgt = !HALFWORD && x && ctl && target & 3 != 0;
        let normal = x && !f_mem && !f_tgt;

        let (next_pc, next_halt, next_cause) = if halt {
            (pc, true, self.cause)
        } else if !normal {
            let cause = if !aligned || (f_tgt && !f_mem) {
                0
            } else if has(flag::STRAP) {
                f.scause
            } else if has(flag::STORE) {
                6
            } else {
                4
            };
            (pc, true, cause)
        } else {
            // Every live one-cycle row is a final phase (an odd zero row is reached only by a
            // forged transfer, which the circuit rejects: live = 0).
            debug_assert!(has(flag::LAST) || !has(flag::LIVE));
            (if ctl { target } else { f.pc4 as u64 }, false, 0)
        };

        // Universal shift Router Y(q_kind, B, XA).
        let rx = shift_route(f.q_kind, b, xa);

        let g_mem = normal && has(flag::MEM);
        let ramaddr = if g_mem { s >> 3 } else { 0 };
        // Same check order as datapath_rv64imac.micro_step: RAM bound, then the successor PC bound (a
        // halted next PC is the current PC, so only a running successor can leave the image).
        if ramaddr >> self.log_ram_words != 0 {
            return Err(Unsat::RamOutsideLayout);
        }
        if next_pc >> PC_BITS != 0 {
            return Err(Unsat::TransferOutsideImage);
        }
        let ramrv = self.ram[ramaddr as usize];
        let offset = (s & 7) as u32;
        let ly = load_route(ramrv, f.q_ld, offset);
        let inc_ram = if g_mem { store_route(ramrv, rv2, f.q_st, offset) } else { 0 };

        let we = normal && (f.mode != 0 || f.mop != 0);
        let wv = if !we {
            0
        } else if f.mop != 0 {
            // M row: rv2 = x = reg[rs1], rv1 = y = reg[rs2] (ports swapped, M2).
            m_eval(f.mop, rv2, rv1)
        } else {
            match f.mode.trailing_zeros() {
                mode::ADD => s,
                mode::ADDW => sx32(s),
                mode::LT => lt as u64,
                mode::AND => rv1 & b_dp,
                mode::OR => rv1 | b_dp,
                mode::XOR => rv1 ^ b_dp,
                mode::IMM => f.imm,
                mode::TARGET => f.target,
                mode::LINK => f.pc4 as u64,
                // The universal Y is fully sign-extended for W kinds (= sx32 of the static route).
                mode::SHIFT | mode::SHIFTW => rx,
                _ => ly,
            }
        };
        let wa = if we { f.wd } else { 0 };
        let inc_reg = wv ^ self.regs[wa as usize & regs];
        self.regs[wa as usize & regs] = wv;
        if inc_ram != 0 {
            self.ram[ramaddr as usize] = ramrv ^ inc_ram;
        }

        let cycle = Cycle {
            rv1,
            rv2,
            wv,
            rx,
            ly,
            ramrv,
            inc_reg,
            inc_ram,
            ramaddr: ramaddr as u32,
            pc: pc as u16,
            next_pc: next_pc as u16,
            fetch: fetch as u16,
            ra1,
            ra2,
            wa,
            offset: offset as u8,
            causes: self.cause | (next_cause << 4),
            flags: (halt as u8)
                | ((next_halt as u8) << 1)
                | ((g_mem as u8) << 2)
                | ((active as u8) << 3)
                | ((normal as u8) << 4),
        };
        self.pc = next_pc as u16;
        self.halt = next_halt;
        self.cause = next_cause;
        Ok(cycle)
    }

    /// the M extension: the same as [`Machine::step`] (M rows are ordinary ROM rows).
    #[inline(always)]
    pub fn step_rv64im(&mut self, rows: &[RomRow]) -> Result<Cycle, Unsat> {
        self.step(rows)
    }

    /// One micro-cycle under `isa` (`rows` is the table of `isa.layout()`).
    #[inline(always)]
    pub fn step_isa(&mut self, rows: &[RomRow], isa: Isa) -> Result<Cycle, Unsat> {
        match isa {
            Isa::Rv64i | Isa::Rv64im => self.step(rows),
            Isa::Rv64imac => self.step_rv64imac(rows),
        }
    }
}

/// The result of the M row with one-hot `mop` on x = reg[rs1], y = reg[rs2].
#[inline(never)]
fn m_eval(mop: u16, x: u64, y: u64) -> u64 {
    crate::rom::MOp::from_mop(mop).expect("one-hot mop (P2)").eval(x, y)
}

#[inline(always)]
fn sx32(v: u64) -> u64 {
    v as u32 as i32 as i64 as u64
}

/// Universal shift Router (onecycle_router.apply): XOR over set kind bits of the route of kind h
/// by amount b & 63 (W kinds: b & 31, low word in, sign-extended out).
#[inline(always)]
pub fn shift_route(q_kind: u8, b: u64, x: u64) -> u64 {
    let mut y = 0;
    let mut q = q_kind;
    let s = (b & 63) as u32;
    let a = s & 31;
    while q != 0 {
        y ^= match q.trailing_zeros() {
            0 => x << s,
            1 => x >> s,
            2 => ((x as i64) >> s) as u64,
            3 => sx32(((x as u32) << a) as u64),
            4 => sx32(((x as u32) >> a) as u64),
            5 => ((x as u32 as i32) >> a) as i64 as u64,
            _ => 0, // padded kinds 6, 7
        };
        q &= q - 1;
    }
    y
}

/// Load Router (datapath.apply_load_router): kinds LB, LH, LW, LD, LBU, LHU, LWU at byte offset a.
/// Bit o < w reads source 8a + o; LB/LH/LW fill o >= w from 8a + w - 1; sources >= 64 are absent.
#[inline(always)]
pub fn load_route(xm: u64, q_ld: u8, a: u32) -> u64 {
    const WIDTH: [u32; 7] = [8, 16, 32, 64, 8, 16, 32];
    let base = 8 * a;
    let mut y = 0;
    let mut q = q_ld & 0x7f;
    while q != 0 {
        let h = q.trailing_zeros() as usize;
        let w = WIDTH[h];
        let mask = if w == 64 { u64::MAX } else { (1u64 << w) - 1 };
        let mut v = (xm >> base) & mask;
        if h < 3 && base + w - 1 < 64 && (xm >> (base + w - 1)) & 1 == 1 {
            v |= !mask;
        }
        y ^= v;
        q &= q - 1;
    }
    y
}

/// Store Router (datapath.apply_store_router): kinds SB, SH, SW, SD at byte offset a. Output bit
/// o in [8a, min(8a + w, 64)) is old[o] ^ src[o - 8a]; every other bit is zero.
#[inline(always)]
pub fn store_route(xm: u64, xs: u64, q_st: u8, a: u32) -> u64 {
    const WIDTH: [u32; 4] = [8, 16, 32, 64];
    let lo = 8 * a;
    let mut y = 0;
    let mut q = q_st & 0xf;
    while q != 0 {
        let w = WIDTH[q.trailing_zeros() as usize].min(64 - lo);
        let window = if w == 64 { u64::MAX } else { ((1u64 << w) - 1) << lo };
        y ^= (xm ^ (xs << lo)) & window;
        q &= q - 1;
    }
    y
}

/// An executed trace of exactly `cycles` micro-cycles.
pub struct Trace {
    pub cycles: Vec<Cycle>,
    pub config: Config,
    /// datapath._public_output: rv1 of the first halted or active-EBREAK cycle, else 0.
    pub public_output: u64,
    /// Machine after the last cycle.
    pub machine: Machine,
}

impl Trace {
    pub fn len(&self) -> usize {
        self.cycles.len()
    }
    pub fn is_empty(&self) -> bool {
        self.cycles.is_empty()
    }
}

/// Run `cycles` micro-cycles from `init` with the default configuration (L = 20, the RV64IMAC EEI under
/// the default A mode 0: the halfword table of `words`, [`Rom::rv64imc`]). An image of more than
/// 2^14 words is an [`ExecError::Init`].
pub fn run(words: &[u32], cycles: usize, init: &Init) -> Result<Trace, ExecError> {
    let rom = Rom::rv64imc(words).map_err(|e| ExecError::Init(format!("{e}")))?;
    run_with(&rom, cycles, init, Config::default())
}

pub fn run_with(rom: &Rom, cycles: usize, init: &Init, config: Config) -> Result<Trace, ExecError> {
    let mut out = Vec::with_capacity(cycles);
    let (public_output, machine) = run_into(rom, cycles, init, config, &mut out)?;
    Ok(Trace { cycles: out, config, public_output, machine })
}

/// Run into a caller-owned buffer (cleared first; reuse avoids re-faulting fresh pages).
pub fn run_into(
    rom: &Rom,
    cycles: usize,
    init: &Init,
    config: Config,
    out: &mut Vec<Cycle>,
) -> Result<(u64, Machine), ExecError> {
    if config.isa.layout() != rom.layout() {
        return Err(ExecError::Init(format!("{:?} runs on the {:?} table, not the {:?} one", config.isa, config.isa.layout(), rom.layout())));
    }
    let mut m = Machine::new(init, config.log_ram_words)?;
    out.clear();
    out.reserve(cycles);
    // One monomorphized loop per ISA: the RV64I loop is exactly `Machine::step`.
    let public_output = match config.isa {
        Isa::Rv64i => run_cycles(&mut m, rom.rows(), cycles, out, Machine::step)?,
        Isa::Rv64im => run_cycles(&mut m, rom.rows(), cycles, out, Machine::step_rv64im)?,
        Isa::Rv64imac => run_cycles(&mut m, rom.rows(), cycles, out, Machine::step_rv64imac)?,
    };
    Ok((public_output, m))
}

#[inline(always)]
fn run_cycles(
    m: &mut Machine,
    rows: &[RomRow],
    cycles: usize,
    out: &mut Vec<Cycle>,
    step: impl Fn(&mut Machine, &[RomRow]) -> Result<Cycle, Unsat>,
) -> Result<u64, ExecError> {
    let mut public_output = None;
    for j in 0..cycles {
        let c = step(m, rows).map_err(|reason| ExecError::Unsatisfiable { cycle: j, reason })?;
        if public_output.is_none() && (c.halt() || (c.active() && rows[c.fetch as usize].has(flag::EBREAK))) {
            public_output = Some(c.rv1);
        }
        out.push(c);
    }
    Ok(public_output.unwrap_or(0))
}

/// Circuit input segments filled from a trace exactly as `datapath_rv64imac.instance_inputs`.
pub mod inputs {
    use super::{Cycle, Trace};
    use crate::circuit::Circuit;
    use crate::rom::{Rom, WField};
    use crate::witness::{transpose64, Derived, InputSource, RomLanes};

    #[derive(Clone, Copy, Debug)]
    enum Source {
        PublicOutput,
        Pc,
        Halt,
        Cause,
        NextPc,
        NextHalt,
        NextCause,
        Rom(WField),
        Rv1,
        Rv2,
        Wv,
        Ra1,
        Ra2,
        Wa,
        RamAddr,
        Rx,
        Ly,
        /// M-extension coverage port: parity of the M-table rows pointing at the cycle (M3 item 5).
        Mcov,
    }

    fn source(name: &str) -> Option<Source> {
        use Source::*;
        Some(match name {
            "public.output" => PublicOutput,
            "c0.state.pc" => Pc,
            "c0.state.halt" => Halt,
            "c0.state.cause" => Cause,
            "next.pc" => NextPc,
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
            _ => Rom(WField::by_name(name.strip_prefix("c0.rom.")?)?),
        })
    }

    /// `InputSource` over an executed trace and its ROM.
    pub struct TraceInputs<'a> {
        trace: &'a Trace,
        rom: &'a Rom,
        /// mcov per cycle as a bit set (bit t % 64 of word t / 64); `None`: zero.
        mcov: Option<&'a [u64]>,
        public_output: u64,
        sources: Vec<Source>,
        lanes: Lanes,
        /// Where `fill_z` also writes the chunk's trace columns, if anywhere.
        columns: Option<&'a super::ColumnsSink<'a>>,
        /// The ROM row read at a cycle is pc >> fetch_shift (halfword table 0, word table 2).
        fetch_shift: u32,
        /// Set once compact planes rebuild the ROM lanes from the pc ([`InputSource::derived`]):
        /// `fill_z` then checks the fetch index of every cycle.
        rom_from_pc: std::sync::atomic::AtomicBool,
    }

    /// The input segments packed first fit into 64-bit lanes, so that a chunk takes one transpose
    /// per lane: trace lanes are filled per cycle from the trace, ROM lanes are precomputed per ROM
    /// row (they depend on the fetched row only).
    struct Lanes {
        /// Per trace lane: (source, bit offset, value mask) of each segment in it.
        trace: Vec<Vec<(Source, u32, u64)>>,
        /// ROM lane words, `rom[row * nrom + l]`.
        rom: Vec<u64>,
        nrom: usize,
        /// z index of every lane bit, trace lanes then ROM lanes (`usize::MAX`: unused).
        z: Vec<[usize; 64]>,
    }

    /// Lanes per chunk handled on the stack.
    const MAX_LANES: usize = 16;

    impl Lanes {
        fn new(circuit: &Circuit, sources: &[Source], rom: &Rom) -> Self {
            // (lane, offset) per segment, first fit by decreasing width, ROM and trace apart.
            let mut order: Vec<usize> = (0..sources.len()).collect();
            order.sort_by_key(|&s| std::cmp::Reverse(circuit.inputs[s].z.len()));
            let mut used: [Vec<u32>; 2] = [Vec::new(), Vec::new()];
            let mut slot = vec![(0usize, 0u32); sources.len()];
            for &s in &order {
                let width = circuit.inputs[s].z.len() as u32;
                assert!((1..=64).contains(&width), "input segment width");
                let kind = matches!(sources[s], Source::Rom(_)) as usize;
                let u = &mut used[kind];
                let l = u.iter().position(|&x| x + width <= 64).unwrap_or_else(|| {
                    u.push(0);
                    u.len() - 1
                });
                slot[s] = (l, u[l]);
                u[l] += width;
            }
            let (nt, nrom) = (used[0].len(), used[1].len());
            assert!(nt + nrom <= MAX_LANES);
            let mask = |s: usize| match circuit.inputs[s].z.len() {
                64 => u64::MAX,
                w => (1u64 << w) - 1,
            };
            let mut trace = vec![Vec::new(); nt];
            let mut z = vec![[usize::MAX; 64]; nt + nrom];
            let mut rom_fields: Vec<(usize, WField, u32, u64)> = Vec::new();
            for (s, &src) in sources.iter().enumerate() {
                let (l, off) = slot[s];
                match src {
                    Source::Rom(f) => {
                        rom_fields.push((l, f, off, mask(s)));
                        z[nt + l][off as usize..][..circuit.inputs[s].z.len()].copy_from_slice(&circuit.inputs[s].z);
                    }
                    _ => {
                        trace[l].push((src, off, mask(s)));
                        z[l][off as usize..][..circuit.inputs[s].z.len()].copy_from_slice(&circuit.inputs[s].z);
                    }
                }
            }
            let mut zs: Vec<usize> = z.iter().flatten().copied().filter(|&x| x != usize::MAX).collect();
            zs.sort_unstable();
            assert!(zs.windows(2).all(|p| p[0] != p[1]), "input segments share a z column");
            let mut words = vec![0u64; rom.rows().len() * nrom];
            for (row, out) in rom.rows().iter().zip(words.chunks_exact_mut(nrom.max(1))) {
                for &(l, f, off, m) in &rom_fields {
                    out[l] |= (row.get(f) & m) << off;
                }
            }
            Lanes { trace, rom: words, nrom, z }
        }
    }

    /// lane[i] |= (f(cycle i) & mask) << off over the chunk's cycles.
    #[inline(always)]
    fn put(lane: &mut [u64; 64], cycles: &[Cycle], off: u32, mask: u64, f: impl Fn(&Cycle) -> u64) {
        for (o, c) in lane.iter_mut().zip(cycles) {
            *o |= (f(c) & mask) << off;
        }
    }

    impl<'a> TraceInputs<'a> {
        /// Panics on any circuit input segment it cannot fill, or a RAM width mismatch.
        pub fn new(circuit: &Circuit, trace: &'a Trace, rom: &'a Rom) -> Self {
            let sources: Vec<Source> = circuit
                .inputs
                .iter()
                .map(|seg| {
                    let s = source(&seg.name).unwrap_or_else(|| panic!("unknown circuit input segment {}", seg.name));
                    if let Source::RamAddr = s {
                        assert_eq!(seg.z.len() as u32, trace.config.log_ram_words, "RAM word-index width");
                    }
                    s
                })
                .collect();
            let lanes = Lanes::new(circuit, &sources, rom);
            let fetch_shift = match rom.rows().len() {
                crate::rom::HALFWORD_ROWS => 0,
                crate::rom::ROM_WORDS => 2,
                rows => panic!("ROM of {rows} rows"),
            };
            TraceInputs { trace, rom, mcov: None, public_output: trace.public_output, sources, lanes, columns: None, fetch_shift, rom_from_pc: Default::default() }
        }

        /// The coverage column mcov (the M extension), one bit per cycle.
        pub fn with_mcov(mut self, mcov: &'a [u64]) -> Self {
            assert!(mcov.len() * 64 >= self.trace.cycles.len());
            self.mcov = Some(mcov);
            self
        }

        /// `fill_z` also writes each chunk's [`super::TraceColumns`] through `sink` (one pass over the
        /// cycles for the planes and the columns).
        pub fn with_columns(mut self, sink: &'a super::ColumnsSink<'a>) -> Self {
            assert!(sink.fetch.len() == self.trace.cycles.len(), "trace columns of the trace's length");
            self.columns = Some(sink);
            self
        }

        fn mcov_word(&self, chunk: usize) -> u64 {
            self.mcov.map_or(0, |m| m[chunk])
        }

        /// Value of every input segment at one cycle (circuit `inputs` order).
        pub fn values(&self, j: usize, out: &mut [u64]) {
            let c: &Cycle = &self.trace.cycles[j];
            let row = self.rom.row(c.fetch as usize);
            for (o, s) in out.iter_mut().zip(&self.sources) {
                *o = match *s {
                    Source::PublicOutput => self.public_output,
                    Source::Pc => c.pc as u64,
                    Source::Halt => c.halt() as u64,
                    Source::Cause => c.cause() as u64,
                    Source::NextPc => c.next_pc as u64,
                    Source::NextHalt => c.next_halt() as u64,
                    Source::NextCause => c.next_cause() as u64,
                    Source::Rom(f) => row.get(f),
                    Source::Rv1 => c.rv1,
                    Source::Rv2 => c.rv2,
                    Source::Wv => c.wv,
                    Source::Ra1 => c.ra1 as u64,
                    Source::Ra2 => c.ra2 as u64,
                    Source::Wa => c.wa as u64,
                    Source::RamAddr => c.ramaddr as u64,
                    Source::Rx => c.rx,
                    Source::Ly => c.ly,
                    Source::Mcov => (self.mcov_word(j / 64) >> (j % 64)) & 1,
                };
            }
        }
    }

    impl InputSource for TraceInputs<'_> {
        /// The ROM lanes from the fetch index pc >> shift and the public output's fixed words.
        /// When it returns ROM lanes it also switches on, for every later `fill_z` of this source,
        /// the check that each cycle's fetch index is pc >> shift: compact planes rebuild the lanes
        /// from the pc, so a trace that read another row fails there instead of proving a
        /// different witness.
        fn derived(&self, circuit: &Circuit) -> Option<Derived> {
            let ln = &self.lanes;
            let nt = ln.trace.len();
            let pc = self.sources.iter().position(|s| matches!(s, Source::Pc)).map(|s| circuit.inputs[s].z.clone());
            let rom = match pc {
                Some(pc) if ln.nrom > 0 => {
                    self.rom_from_pc.store(true, std::sync::atomic::Ordering::Relaxed);
                    assert!(pc.iter().all(|&z| z != usize::MAX), "pc columns");
                    Some(RomLanes { pc, shift: self.fetch_shift, table: ln.rom.clone(), lanes: ln.nrom, z: ln.z[nt..].to_vec() })
                }
                _ => None,
            };
            let mut fixed = Vec::new();
            for (s, seg) in self.sources.iter().zip(&circuit.inputs) {
                if let Source::PublicOutput = s {
                    for (b, &z) in seg.z.iter().enumerate().filter(|(_, &z)| z != usize::MAX) {
                        fixed.push((z, if (self.public_output >> b) & 1 == 1 { u64::MAX } else { 0 }));
                    }
                }
            }
            Some(Derived { fixed, rom })
        }

        /// Lane words per cycle, one transpose per lane, then the lane bits into z.
        fn fill_z(&self, _: &Circuit, chunk: usize, z: &mut [u64]) {
            let base = 64 * chunk;
            assert!(base + 64 <= self.trace.cycles.len(), "chunk beyond the executed trace");
            let cycles = &self.trace.cycles[base..base + 64];
            // Compact planes rebuild the ROM lanes from the pc ([`InputSource::derived`]).
            if self.rom_from_pc.load(std::sync::atomic::Ordering::Relaxed) {
                assert!(cycles.iter().all(|c| c.fetch as u32 == c.pc as u32 >> self.fetch_shift), "fetch index = pc >> shift");
            }
            if let Some(sink) = self.columns {
                sink.write(base, cycles);
            }
            let ln = &self.lanes;
            let nt = ln.trace.len();
            let mut m = [[0u64; 64]; MAX_LANES];
            for (lane, segs) in m.iter_mut().zip(&ln.trace) {
                for &(src, off, mask) in segs {
                    match src {
                        Source::PublicOutput => lane.iter_mut().for_each(|o| *o |= (self.public_output & mask) << off),
                        Source::Pc => put(lane, cycles, off, mask, |c| c.pc as u64),
                        Source::Halt => put(lane, cycles, off, mask, |c| c.halt() as u64),
                        Source::Cause => put(lane, cycles, off, mask, |c| c.cause() as u64),
                        Source::NextPc => put(lane, cycles, off, mask, |c| c.next_pc as u64),
                        Source::NextHalt => put(lane, cycles, off, mask, |c| c.next_halt() as u64),
                        Source::NextCause => put(lane, cycles, off, mask, |c| c.next_cause() as u64),
                        Source::Rv1 => put(lane, cycles, off, mask, |c| c.rv1),
                        Source::Rv2 => put(lane, cycles, off, mask, |c| c.rv2),
                        Source::Wv => put(lane, cycles, off, mask, |c| c.wv),
                        Source::Ra1 => put(lane, cycles, off, mask, |c| c.ra1 as u64),
                        Source::Ra2 => put(lane, cycles, off, mask, |c| c.ra2 as u64),
                        Source::Wa => put(lane, cycles, off, mask, |c| c.wa as u64),
                        Source::RamAddr => put(lane, cycles, off, mask, |c| c.ramaddr as u64),
                        Source::Rx => put(lane, cycles, off, mask, |c| c.rx),
                        Source::Ly => put(lane, cycles, off, mask, |c| c.ly),
                        Source::Mcov => {
                            let word = self.mcov_word(chunk);
                            for (i, o) in lane.iter_mut().enumerate() {
                                *o |= ((word >> i) & 1) << off;
                            }
                        }
                        Source::Rom(_) => unreachable!("ROM segments use ROM lanes"),
                    }
                }
            }
            if ln.nrom > 0 {
                for (i, c) in cycles.iter().enumerate() {
                    let row = &ln.rom[c.fetch as usize * ln.nrom..][..ln.nrom];
                    for (l, &w) in row.iter().enumerate() {
                        m[nt + l][i] = w;
                    }
                }
            }
            for (lane, zs) in m.iter_mut().zip(&ln.z) {
                transpose64(lane);
                for (&w, &zi) in lane.iter().zip(zs) {
                    if zi != usize::MAX {
                        z[zi] = w;
                    }
                }
            }
        }

        fn chunk(&self, chunk: usize, out: &mut [[u64; 64]]) {
            let base = 64 * chunk;
            assert!(base + 64 <= self.trace.cycles.len(), "chunk beyond the executed trace");
            let mut v = vec![0u64; self.sources.len()];
            for i in 0..64 {
                self.values(base + i, &mut v);
                for (seg, &x) in out.iter_mut().zip(&v) {
                    seg[i] = x;
                }
            }
        }
    }
}

#[cfg(test)]
mod columns_tests {
    use super::*;

    /// The columns the witness pass writes through a sink equal `TraceColumns::new`, and the
    /// planes do not depend on the sink.
    #[test]
    fn witness_pass_columns_equal_the_direct_columns() {
        for (n, seed) in [(8usize, 3u64), (12, 5)] {
            let f = crate::testkit::fixture_m(n, seed);
            let mut cols = TraceColumns::zeroed(f.trace.cycles.len());
            let planes = {
                let sink = cols.sink();
                crate::witness::generate(&f.circuit, 1 << n, &inputs::TraceInputs::new(&f.circuit, &f.trace, &f.rom).with_columns(&sink))
            };
            assert_eq!(cols, TraceColumns::new(&f.trace.cycles), "n={n}");
            assert_eq!(planes.dense_words(), crate::witness::generate(&f.circuit, 1 << n, &inputs::TraceInputs::new(&f.circuit, &f.trace, &f.rom)).dense_words());
            assert_eq!((cols.len(), cols.ports_of(1).2), (1 << n, f.trace.cycles[1].wa));
        }
    }
}
