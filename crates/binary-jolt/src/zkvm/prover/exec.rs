//! The row-level Jolt executor over the code table (J5.2, J9.2): 128 cells, a P_W-bit PC with pool
//! rows at odd fetch coordinates, biased addresses s′ (J6.1), every mode (ADVICE, ANDN, ROTR/ROTRW and `xr`
//! included), Jolt's memory as a window memory; it stops at the tracer's halt (J5.7) and pads with the stall. Its
//! state at every instruction boundary equals Jolt's tracer (`jolt_eei::reference`), the differential of plan §4.3.
//!
//! One step executes the row at the fetch coordinate pc_F, as the Jolt CPU circuit relates the row to the cycle:
//! The RV64IMAC protocol's datapath (the shared adder with `br_eq`, the comparator, the shift, load and store Routers, the M
//! evaluator) with Jolt's changes:
//! - **fetch** (J9.1, J9.2): the row at index pc_F[1..w_f+1]; a row that is not live (`fetch.live_slot`) or whose
//!   `odd` bit is not pc_F[0] (`fetch.parity`) is unsatisfiable;
//! - **no trap** (J5.7: no Jolt cycle traps): a `strap` row or a misaligned access is unsatisfiable;
//! - **xa** (J11.4 item 3): xa = (1 ⊕ br_eq)·rv1 ⊕ xr·rv2; the shift Router has kinds 6 (ROTR) and 7 (ROTRW/REV8W);
//! - **modes** (J11.4, J12.1): ANDN gives xa ∧ ¬b; ADVICE gives the prover's value (a [`HonestHost`]); LINK gives
//!   code_base | pc4 (J9.1); TARGET is never set (P_T);
//! - **successor** (J9.1): pc4, the static target, or the JALR target (s − code_base)[0..w_pc] with bit 0 cleared;
//!   a successor at the marker 2^w_pc (a taken SINK branch included) and a JALR target outside the window are
//!   unsatisfiable;
//! - **memory** (J6.1, J6.3): the row's immediate carries c_ram, so the adder gives s′ = a − io_start; an access with
//!   s′[3+L..64] ≠ 0 is outside the window, and a load (`ld`) or store (`store`) at a window index of F_ld or F_st
//!   ([`Regions`]) is unsatisfiable. RAM is the window's 2^L doublewords.
//!
//! On an unsatisfiable step the machine is left unchanged and the step returns [`Unsat`]: an honest run of a program
//! whose execution leaves Jolt's EEI (a tracer panic) or reaches one of J5.6's normalizations stops there.

use super::advice_source::{AdviceError, HonestHost};
use super::table::wvec::{kflag, kmode, RowJ};
use super::RAM_START;
use crate::subprotocols::router::route::{load_route, store_route};
use crate::zkvm::rom::MOp;
use crate::subprotocols::router::rows::FetchTable;
use crate::subprotocols::router::tensor;

/// code_base (J9.1): pc_F = pc_A − code_base.
pub const CODE_BASE: u64 = RAM_START;

/// The doublewords of the window a load or a store may not touch (J6.3's F_ld and F_st), by window index.
pub trait Regions: Sync {
    fn load_forbidden(&self, k: u64) -> bool;
    fn store_forbidden(&self, k: u64) -> bool;
}

const PAGE_BITS: u32 = 12;
const PAGE: usize = 1 << PAGE_BITS;

/// The window W_L = [io_start, io_start + 2^(L+3)) as 2^L doublewords (L <= 32), allocated by 2^12-doubleword page
/// on first nonzero write. The pages are a flat table indexed by k >> 12 (2^(L-12) entries: 8 MiB at L = 32), so a
/// read is one index and no hash (the executor reads RAM on every cycle). A clone shares the pages, and a write copies
/// a shared page first: the witness pass's checkpoints keep the RAM of their cycle for the price of its page table.
#[derive(Clone, Debug)]
pub struct WindowRam {
    io_start: u64,
    l: u32,
    pages: Vec<Option<std::sync::Arc<[u64; PAGE]>>>,
    /// Shared pages this RAM has copied on a write.
    copied: u64,
    /// Pages this RAM has allocated on a write: the copies and the first pages of their index.
    made: u64,
}

impl WindowRam {
    pub fn new(io_start: u64, l: u32) -> WindowRam {
        assert!((1..=32).contains(&l), "L in 1..=32");
        assert_eq!(io_start % 8, 0, "io_start is a multiple of 8");
        let pages = 1usize << l.saturating_sub(PAGE_BITS);
        WindowRam {
            io_start,
            l,
            pages: (0..pages).map(|_| None).collect(),
            copied: 0,
            made: 0,
        }
    }

    pub fn l(&self) -> u32 {
        self.l
    }

    pub fn io_start(&self) -> u64 {
        self.io_start
    }

    /// The doubleword at window index k (< 2^L).
    #[inline]
    pub fn get(&self, k: u64) -> u64 {
        debug_assert!(k >> self.l == 0);
        self.pages.get((k >> PAGE_BITS) as usize).and_then(|p| p.as_ref()).map_or(0, |p| p[(k as usize) & (PAGE - 1)])
    }

    #[inline]
    pub fn set(&mut self, k: u64, v: u64) {
        assert!(k >> self.l == 0, "window index {k} outside 2^{}", self.l);
        let page = &mut self.pages[(k >> PAGE_BITS) as usize];
        if v == 0 && page.is_none() {
            return;
        }
        let page = page.get_or_insert_with(|| {
            self.made += 1;
            std::sync::Arc::new([0; PAGE])
        });
        if std::sync::Arc::strong_count(page) > 1 {
            self.copied += 1;
            self.made += 1;
        }
        std::sync::Arc::make_mut(page)[(k as usize) & (PAGE - 1)] = v;
    }

    /// The pages this RAM (and the RAM it was cloned from) copied on a write because a clone shared them.
    pub fn copied_pages(&self) -> u64 {
        self.copied
    }

    /// The pages this RAM (and the RAM it was cloned from) allocated on a write: [`Self::copied_pages`] and the first
    /// page of each index written.
    pub fn made_pages(&self) -> u64 {
        self.made
    }

    /// The pages the RAMs `others` hold that this RAM does not hold at the same index, each counted once: what clones
    /// of this RAM's earlier states keep beyond it.
    pub fn pages_beyond<'r>(&self, others: impl IntoIterator<Item = &'r WindowRam>) -> usize {
        let mut seen = std::collections::HashSet::new();
        for other in others {
            for (mine, theirs) in self.pages.iter().zip(&other.pages) {
                if let Some(p) = theirs
                    .as_ref()
                    .filter(|p| !mine.as_ref().is_some_and(|q| std::sync::Arc::ptr_eq(p, q)))
                {
                    seen.insert(std::sync::Arc::as_ptr(p));
                }
            }
        }
        seen.len()
    }

    /// Bytes of the page table (what a clone copies).
    pub fn table_bytes(&self) -> usize {
        std::mem::size_of_val(self.pages.as_slice())
    }

    /// Bytes per page.
    pub const PAGE_BYTES: usize = PAGE * 8;

    /// The window index of the doubleword at byte address `a` (a multiple of 8 inside the window).
    pub fn index(&self, a: u64) -> Option<u64> {
        let k = a.checked_sub(self.io_start)? / 8;
        (a.is_multiple_of(8) && k >> self.l == 0).then_some(k)
    }

    /// Nonzero doublewords (window index, value), ascending.
    pub fn nonzero(&self) -> Vec<(u64, u64)> {
        self.pages
            .iter()
            .enumerate()
            .filter_map(|(p, w)| Some((p as u64, w.as_ref()?)))
            .flat_map(|(p, w)| w.iter().enumerate().filter(|(_, v)| **v != 0).map(move |(i, v)| ((p << PAGE_BITS) | i as u64, *v)))
            .collect()
    }
}

/// Why a step is unsatisfiable: a constraint of the Jolt circuit no assignment meets there.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Unsat {
    /// The recorded instruction boundary disagrees with the program table.
    GuestTrace { pc_f: u64 },
    /// The fetched row is not live (`fetch.live_slot`: a zero row, a non-live slot of J9.2).
    NonLive { pc_f: u64 },
    /// The row's `odd` bit differs from pc_F[0] (`fetch.parity`).
    Parity { pc_f: u64 },
    /// A `strap` or `ebreak` row (P_noTrap: no Jolt cycle traps, J5.7).
    Trap { pc_f: u64 },
    /// A misaligned access (a trap in the RV64IMAC protocol; none is satisfiable in Jolt).
    Misaligned { pc_f: u64, s: u64 },
    /// An access outside the window (`ram.address_bound`, Lemma W).
    Window { pc_f: u64, s: u64 },
    /// A load at a window index of F_ld, a store at one of F_st (J6.3).
    LoadForbidden { pc_f: u64, k: u64 },
    StoreForbidden { pc_f: u64, k: u64 },
    /// A taken static target at the marker 2^w_pc: a SINK branch taken (J12.2) or a target outside the window.
    StaticTarget { pc_f: u64 },
    /// A sequential successor at the marker.
    Successor { pc_f: u64 },
    /// A JALR target outside the code window (`next.pc.jalr_target_bound`).
    JalrTarget { pc_f: u64, s: u64 },
    /// A row selecting mode TARGET (P_T), a mode outside Jolt's, or a malformed `mop`.
    Mode { pc_f: u64 },
    /// A row that writes (a mode or `mop` set) with wd = x0: J8.1 "every row with rd = x0 writes nothing" (the RV64IMAC protocol: mode
    /// 0), a table premise. The register Twist would write Inc_reg = wv into cell 0, which the tracer's x0 never
    /// holds, so the executor refuses the row rather than diverge from the circuit.
    WriteX0 { pc_f: u64 },
    /// The advice source had no value.
    Advice(AdviceError),
    /// J5.6 N5: the tracer halts on a multi-row instruction or on a JALR with rd = rs1 ≠ x0.
    HaltNotOk { pc_a: u64 },
    /// No halt within the trace: the halting step is not before cycle T (J5.5 `Steps`).
    NoHalt { cycles: usize },
}

/// One cycle of the Jolt trace: the values the stages read (J4x's trace columns are built from them).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CycleJ {
    pub pc_f: u64,
    pub next_pc_f: u64,
    pub rv1: u64,
    pub rv2: u64,
    pub wv: u64,
    /// The shared adder's sum (s′ on memory rows).
    pub s: u64,
    pub xa: u64,
    pub b: u64,
    pub rx: u64,
    pub ly: u64,
    /// RAM read value at `ramaddr` (window index 0 on cycles without an access).
    pub ramrv: u64,
    pub inc_reg: u64,
    pub inc_ram: u64,
    /// Window index of the access (0 without one).
    pub ramaddr: u64,
    pub ra1: u8,
    pub ra2: u8,
    pub wa: u8,
    pub offset: u8,
    pub memory_access: bool,
    /// The row's `store` bit (a store access when `memory_access`).
    pub store: bool,
    /// The row's `ld` bit (J6.3 P_mem: every load, rd = x0 included, and the reading row of a swap, LR/SC or AMO):
    /// RAM Twist's acc_ld = memory_access · ld (J4a).
    pub ld: bool,
    /// The row's `mop` (one-hot RV64M operation of an M cycle, else 0): the M table's cycles (the M extension).
    pub mop: u16,
    /// Whether the cycle fetches a guest row (an instruction starts here).
    pub guest: bool,
}

/// The Jolt machine: pc_F, the 128 cells and the window RAM.
#[derive(Clone, Debug)]
pub struct MachineJ {
    pub pc_f: u64,
    pub x: [u64; 128],
    pub ram: WindowRam,
    /// w_pc: fetch coordinates have w_pc bits (2^w_pc is the marker).
    pub w_pc: u32,
    /// The current instruction: its guest coordinate and the index of the next row in its template.
    inst_pc_f: u64,
    inst_row: usize,
}

#[inline(always)]
fn sx32(v: u64) -> u64 {
    v as u32 as i32 as i64 as u64
}

impl MachineJ {
    /// A machine at the entry coordinate with zero cells (J8.4: register M0 = 0) and the given window RAM.
    pub fn new(entry_pc_f: u64, w_pc: u32, ram: WindowRam) -> MachineJ {
        assert!((9..=30).contains(&w_pc), "w_pc in 9..=30 (W_F_MIN + 1..=W_F_MAX + 1)");
        MachineJ { pc_f: entry_pc_f, x: [0; 128], ram, w_pc, inst_pc_f: entry_pc_f, inst_row: 0 }
    }

    /// The guest coordinate of the instruction the machine is in (the last guest row fetched).
    pub fn instruction_pc_f(&self) -> u64 {
        self.inst_pc_f
    }

    /// Whether two machines are at the same point of a run: the same pc_F, cells and instruction row (RAM is not
    /// compared).
    pub(super) fn same_point(&self, other: &MachineJ) -> bool {
        (self.pc_f, self.x, self.inst_pc_f, self.inst_row)
            == (other.pc_f, other.x, other.inst_pc_f, other.inst_row)
    }

    /// One cycle: the row at pc_F. On `Err` the machine is unchanged.
    pub fn step<T: FetchTable + ?Sized, R: Regions + ?Sized>(&mut self, table: &T, regions: &R, advice: &mut HonestHost) -> Result<CycleJ, Unsat> {
        self.row(table, regions, advice, None)
    }

    fn row<T: FetchTable + ?Sized, R: Regions + ?Sized>(&mut self, table: &T, regions: &R, advice: &mut HonestHost, trace: Option<&super::guest_trace::TraceReader<'_>>) -> Result<CycleJ, Unsat> {
        let traced = trace.map(|t| &t.step);
        let pc_f = self.pc_f;
        let f: &RowJ = table.row_at(pc_f);
        let has = |b: u32| f.flags & b != 0;
        if !has(kflag::LIVE) {
            return Err(Unsat::NonLive { pc_f });
        }
        if has(kflag::ODD) != (pc_f & 1 == 1) {
            return Err(Unsat::Parity { pc_f });
        }
        if has(kflag::STRAP) || has(kflag::EBREAK) {
            return Err(Unsat::Trap { pc_f });
        }
        let guest = pc_f & 1 == 0;
        if guest {
            match trace {
                Some(t) => advice.begin(self, pc_f, Some((t.step.advice, t.appended))),
                None => advice.begin(self, pc_f, None),
            }.map_err(Unsat::Advice)?;
        }
        let (inst_pc_f, inst_row) = if guest { (pc_f, 0) } else { (self.inst_pc_f, self.inst_row) };
        let (ra1, ra2) = (f.ra1 & 127, f.ra2 & 127);
        // Single-row architectural instructions take their operands and writeback from Jolt.
        // Expanded instructions use Magnetar's own temporary cells and intermediate writes.
        let direct = traced.filter(|_| guest && super::guest_trace::direct_guest_row(f));
        let [rv1, rv2] = direct.map(|s| s.reads).unwrap_or_else(|| [self.x[ra1 as usize], self.x[ra2 as usize]]);

        // The shared adder (the RV64IMAC protocol) with Jolt's xa select.
        let br_eq = has(kflag::BR_EQ);
        let b_dp = if has(kflag::USE_IMM) { f.imm } else { rv2 };
        let xa = (if br_eq { 0 } else { rv1 }) ^ (if has(kflag::XR) { rv2 } else { 0 });
        let b = if br_eq { rv1 ^ rv2 } else { b_dp };
        let sub = has(kflag::SUB) ^ br_eq;
        let s = xa.wrapping_add(if sub { !b } else { b }).wrapping_add(sub as u64);
        let misaligned = (has(kflag::M1) && s & 1 != 0) || (has(kflag::M2) && s & 2 != 0) || (has(kflag::M3) && s & 4 != 0);
        if misaligned {
            return Err(Unsat::Misaligned { pc_f, s });
        }
        let lt = if has(kflag::SGN) { (rv1 as i64) < (b_dp as i64) } else { rv1 < b_dp };
        let cond = ((br_eq && rv1 == b_dp) || (has(kflag::BR_LT) && lt)) ^ has(kflag::BR_INV);
        let ctl = has(kflag::JUMP) || cond;
        let marker = 1u64 << self.w_pc;
        let next_pc_f = if ctl && has(kflag::JALR) {
            let t = s & !1;
            if t >> self.w_pc != CODE_BASE >> self.w_pc {
                return Err(Unsat::JalrTarget { pc_f, s });
            }
            (t - CODE_BASE) & (marker - 1)
        } else if ctl {
            if f.target as u64 >= marker {
                return Err(Unsat::StaticTarget { pc_f });
            }
            f.target as u64
        } else {
            if f.pc4 as u64 >= marker {
                return Err(Unsat::Successor { pc_f });
            }
            f.pc4 as u64
        };

        if next_pc_f & 1 == 0 && traced.is_some_and(|s| s.next != next_pc_f) {
            return Err(Unsat::GuestTrace { pc_f });
        }

        // Memory (J6.1, J6.3).
        let g_mem = has(kflag::MEM);
        let ramaddr = if g_mem {
            if s >> (3 + self.ram.l()) != 0 {
                return Err(Unsat::Window { pc_f, s });
            }
            s >> 3
        } else {
            0
        };
        if g_mem && has(kflag::LD) && regions.load_forbidden(ramaddr) {
            return Err(Unsat::LoadForbidden { pc_f, k: ramaddr });
        }
        if g_mem && has(kflag::STORE) && regions.store_forbidden(ramaddr) {
            return Err(Unsat::StoreForbidden { pc_f, k: ramaddr });
        }
        let ramrv = self.ram.get(ramaddr);
        let offset = (s & 7) as u32;
        let ly = load_route(ramrv, f.q_ld, offset);
        let traced_store = traced.and_then(|s| s.stores.binary_search_by_key(&inst_row, |e| e.0).ok().map(|i| s.stores[i]));
        let inc_ram = if let Some((_, address, after)) = traced_store {
            if !has(kflag::STORE) || self.ram.index(address) != Some(ramaddr) {
                return Err(Unsat::GuestTrace { pc_f });
            }
            ramrv ^ after
        } else if g_mem {
            store_route(ramrv, rv2, f.q_st, offset)
        } else {
            0
        };
        let rx = tensor::shift_apply(f.q_kind, b, xa);

        let we = f.mode != 0 || f.mop != 0;
        let traced_write = direct.map(|step| step.write).or_else(|| {
            let step = traced?;
            let i = step.writes.binary_search_by_key(&inst_row, |e| e.0).ok()?;
            Some(step.writes[i].1)
        });
        let wv = if !we {
            0
        } else if let Some(value) = traced_write.filter(|_| f.mode != 1 << kmode::ADVICE) {
            value
        } else if f.mop != 0 {
            // M row: rv2 = x = reg[rs1], rv1 = y = reg[rs2] (ports swapped, rv64m.md M2).
            MOp::from_mop(f.mop).ok_or(Unsat::Mode { pc_f })?.eval(rv2, rv1)
        } else {
            match f.mode.trailing_zeros() {
                kmode::ADD => s,
                kmode::ADDW => sx32(s),
                kmode::LT => lt as u64,
                kmode::AND => rv1 & b_dp,
                kmode::OR => rv1 | b_dp,
                kmode::XOR => rv1 ^ b_dp,
                kmode::IMM => f.imm,
                kmode::LINK => CODE_BASE | f.pc4 as u64,
                kmode::SHIFT | kmode::SHIFTW => rx,
                kmode::LOAD => ly,
                kmode::ANDN => xa & !b,
                kmode::ADVICE => advice.next(CODE_BASE + inst_pc_f, inst_row).map_err(Unsat::Advice)?,
                _ => return Err(Unsat::Mode { pc_f }),
            }
        };
        if we && f.wd & 127 == 0 {
            return Err(Unsat::WriteX0 { pc_f });
        }
        let wa = if we { f.wd & 127 } else { 0 };
        let inc_reg = wv ^ self.x[wa as usize];

        // Commit (wa = 0 only without a write: wv = 0, Inc_reg = 0).
        self.x[wa as usize] = wv;
        if inc_ram != 0 {
            self.ram.set(ramaddr, ramrv ^ inc_ram);
        }
        self.pc_f = next_pc_f;
        self.inst_pc_f = inst_pc_f;
        self.inst_row = inst_row + 1;
        Ok(CycleJ {
            pc_f,
            next_pc_f,
            rv1,
            rv2,
            wv,
            s,
            xa,
            b,
            rx,
            ly,
            ramrv,
            inc_reg,
            inc_ram,
            ramaddr,
            ra1,
            ra2,
            wa,
            offset: offset as u8,
            memory_access: g_mem,
            store: has(kflag::STORE),
            ld: has(kflag::LD),
            mop: f.mop,
            guest,
        })
    }

    /// Jolt's registers x1..x39 (x32, x33 the reservations; x34..x39 the CSRs), as `jolt_eei::reference` reads them.
    pub fn registers(&self) -> [u64; 39] {
        std::array::from_fn(|i| self.x[i + 1])
    }
}

/// An instruction boundary: the machine just completed the instruction at guest coordinate `pc_f` in `rows`
/// cycles, starting at cycle `first`; the host's advice tape had then been read up to byte `tape_at`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Boundary {
    pub pc_f: u64,
    pub first: usize,
    pub rows: usize,
    pub tape_at: usize,
}

/// Where and why a run stops: the unsatisfiable constraint, the instruction's PC (pc_A of its guest row) and the
/// cycle.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Stop {
    pub unsat: Unsat,
    pub pc_a: u64,
    pub cycle: usize,
}

/// An honest run to the tracer's halt, padded with the stall to T cycles (J5.7).
#[derive(Clone, Debug)]
pub struct RunJ {
    pub cycles: Vec<CycleJ>,
    /// The cycle that executes the halting instruction X for the first time (s*'s step).
    pub halt_cycle: usize,
    /// Guest instructions executed to the halt (Jolt's steps), the halting one included.
    pub steps: u64,
}

/// Runs the machine from its state to the tracer's halt and pads with the stall to `t` cycles. `on_boundary` sees
/// the machine after each completed instruction (the tracer differential steps Jolt's tracer there and compares).
/// `panic_k` is the window index of the panic doubleword: a store there sets the device's panic flag
/// ([`HonestHost::panic_stored`]).
///
/// The halt is the tracer's (J5.2): the first instruction that lands on its own PC and would again. A single-row
/// instruction with `halt_ok` halts at once and is repeated to cycle T − 1; a JALR with rd = rs1 ≠ x0 (no
/// `halt_ok`) halts if its repetition lands again; a multi-row instruction that lands on its own PC halts. A halt
/// on a row without `halt_ok` is J5.6's N5, and a halt at or after cycle T has no trace: both unsatisfiable.
pub fn run<T: FetchTable + ?Sized, R: Regions + ?Sized>(
    m: &mut MachineJ,
    table: &T,
    regions: &R,
    host: &mut HonestHost,
    panic_k: Option<u64>,
    t: usize,
    on_boundary: impl FnMut(&MachineJ, &Boundary),
) -> Result<RunJ, Stop> {
    let mut out = run_to_halt(m, table, regions, host, panic_k, t, on_boundary)?;
    pad(m, table, regions, host, &mut out, t)?;
    Ok(out)
}

/// [`run`] to the halt only: the returned cycles end at `halt_cycle` (the machine is in the state after it). The
/// halting step must come before cycle `t_max` (`NoHalt` otherwise). [`pad`] then repeats the stall.
pub fn run_to_halt<T: FetchTable + ?Sized, R: Regions + ?Sized>(
    m: &mut MachineJ,
    table: &T,
    regions: &R,
    host: &mut HonestHost,
    panic_k: Option<u64>,
    t_max: usize,
    on_boundary: impl FnMut(&MachineJ, &Boundary),
) -> Result<RunJ, Stop> {
    let mut cycles: Vec<CycleJ> = Vec::new();
    let end = stream_to_halt(m, table, regions, host, panic_k, t_max, on_boundary, |c| cycles.push(c))?;
    Ok(RunJ { cycles, halt_cycle: end.halt_cycle, steps: end.steps })
}

/// The end of a streamed run: [`RunJ`] without the cycles.
#[derive(Clone, Debug)]
pub struct StreamEnd {
    pub halt_cycle: usize,
    pub steps: u64,
}

/// [`run_to_halt`] without storing the cycles: each cycle goes to `sink` as it is executed, so runs of any length
/// (J14 S1: up to 2^n_max cycles) need memory for the machine only. Same verdicts and boundaries.
#[allow(clippy::too_many_arguments)]
pub fn stream_to_halt<T: FetchTable + ?Sized, R: Regions + ?Sized>(
    m: &mut MachineJ,
    table: &T,
    regions: &R,
    host: &mut HonestHost,
    panic_k: Option<u64>,
    t_max: usize,
    on_boundary: impl FnMut(&MachineJ, &Boundary),
    sink: impl FnMut(CycleJ),
) -> Result<StreamEnd, Stop> {
    stream_rows(
        m,
        table,
        regions,
        host,
        panic_k,
        t_max,
        None,
        on_boundary,
        |_, _, _, _| {},
        sink,
    )
}

/// One cycle of a run: at a guest row the trace's next instruction (when traced), the row, and the device's panic flag
/// on a store into the panic doubleword ([`HonestHost::panic_stored`]). On `Err` the machine is unchanged.
#[inline]
pub(super) fn run_cycle<'a, T: FetchTable + ?Sized, R: Regions + ?Sized>(
    m: &mut MachineJ,
    table: &T,
    regions: &R,
    host: &mut HonestHost,
    panic_k: Option<u64>,
    trace: Option<&mut super::guest_trace::TraceReader<'a>>,
) -> Result<CycleJ, Unsat> {
    let mut trace = trace;
    if m.pc_f & 1 == 0 {
        if let Some(input) = trace.as_mut() {
            input.advance(m.pc_f)?;
        }
    }
    let c = m.row(table, regions, host, trace.as_deref())?;
    if c.memory_access && c.store && Some(c.ramaddr) == panic_k {
        host.panic_stored();
    }
    Ok(c)
}

/// [`stream_to_halt`] over a recorded guest trace (`trace`), with `at_cycle(n, machine, host, trace)` before each cycle
/// n (the witness pass's checkpoints).
#[allow(clippy::too_many_arguments)]
pub(super) fn stream_rows<'a, T: FetchTable + ?Sized, R: Regions + ?Sized>(
    m: &mut MachineJ,
    table: &T,
    regions: &R,
    host: &mut HonestHost,
    panic_k: Option<u64>,
    t_max: usize,
    mut trace: Option<&mut super::guest_trace::TraceReader<'a>>,
    mut on_boundary: impl FnMut(&MachineJ, &Boundary),
    mut at_cycle: impl FnMut(
        usize,
        &MachineJ,
        &HonestHost,
        Option<&super::guest_trace::TraceReader<'a>>,
    ),
    mut sink: impl FnMut(CycleJ),
) -> Result<StreamEnd, Stop> {
    let t = t_max;
    let mut n = 0usize;
    let mut first = 0usize;
    let mut steps = 0u64;
    let mut pending_self_jump: Option<u64> = None;
    let stop = |m: &MachineJ, unsat: Unsat, cycle: usize| {
        // The instruction of the refused cycle: a guest row starts its own.
        let pc_f = if m.pc_f & 1 == 0 { m.pc_f } else { m.instruction_pc_f() };
        Stop { unsat, pc_a: CODE_BASE + pc_f, cycle }
    };
    loop {
        if n == t {
            return Err(Stop { unsat: Unsat::NoHalt { cycles: t }, pc_a: CODE_BASE + m.pc_f, cycle: t });
        }
        at_cycle(n, m, host, trace.as_deref());
        let c = run_cycle(m, table, regions, host, panic_k, trace.as_deref_mut())
            .map_err(|u| stop(m, u, n))?;
        let inst = m.instruction_pc_f();
        sink(c);
        n += 1;
        if c.next_pc_f & 1 == 1 {
            continue; // inside a sequence
        }
        // An instruction boundary: the instruction at `inst` took cycles first..n.
        let rows = n - first;
        steps += 1;
        on_boundary(m, &Boundary { pc_f: inst, first, rows, tape_at: host.tape_at });
        if c.next_pc_f == inst {
            if rows > 1 {
                return Err(Stop { unsat: Unsat::HaltNotOk { pc_a: CODE_BASE + inst }, pc_a: CODE_BASE + inst, cycle: n - 1 });
            }
            if table.row_at(inst).flags & kflag::HALT_OK != 0 {
                return Ok(StreamEnd { halt_cycle: n - 1, steps });
            }
            // A JALR with rd = rs1 ≠ x0 that lands on itself: the tracer halts if the repetition lands again.
            if pending_self_jump == Some(inst) {
                return Err(Stop { unsat: Unsat::HaltNotOk { pc_a: CODE_BASE + inst }, pc_a: CODE_BASE + inst, cycle: n - 1 });
            }
            pending_self_jump = Some(inst);
        } else {
            pending_self_jump = None;
        }
        first = n;
    }
}

/// Repeats the halting instruction X (a single `halt_ok` row landing on itself) until the run has `t` cycles (J5.7's
/// honest trace: X again and again, as Jolt pads with the stall). Every repetition after the first is the same cycle.
pub fn pad<T: FetchTable + ?Sized, R: Regions + ?Sized>(m: &mut MachineJ, table: &T, regions: &R, host: &mut HonestHost, run: &mut RunJ, t: usize) -> Result<(), Stop> {
    let inst = run.cycles[run.halt_cycle].pc_f;
    let from = run.cycles.len();
    if from < t {
        run.cycles.reserve(t - from);
    }
    pad_stream(m, table, regions, host, inst, from, t, |c| run.cycles.push(c))
}

/// [`pad`] without storing the cycles: the repetitions of the halting instruction at `inst` that take a run of `from`
/// cycles to `t`, each to `sink` in order (the planes and columns are built while the run streams).
#[allow(clippy::too_many_arguments)]
pub fn pad_stream<T: FetchTable + ?Sized, R: Regions + ?Sized>(
    m: &mut MachineJ,
    table: &T,
    regions: &R,
    host: &mut HonestHost,
    inst: u64,
    from: usize,
    t: usize,
    mut sink: impl FnMut(CycleJ),
) -> Result<(), Stop> {
    // The first repetition (it may differ from the halting step, e.g. a JAL writing its link once), then copies.
    let mut repeat = None;
    for len in from..t {
        let c = match repeat {
            Some(c) => c,
            None => {
                let c = m.step(table, regions, host).map_err(|u| Stop { unsat: u, pc_a: CODE_BASE + inst, cycle: len })?;
                debug_assert_eq!(c.next_pc_f, inst, "the stall repeats");
                let again = m.clone().step(table, regions, host).map_err(|u| Stop { unsat: u, pc_a: CODE_BASE + inst, cycle: len })?;
                assert_eq!(again, c, "the stall's repetitions are one cycle");
                repeat = Some(c);
                c
            }
        };
        sink(c);
    }
    Ok(())
}
