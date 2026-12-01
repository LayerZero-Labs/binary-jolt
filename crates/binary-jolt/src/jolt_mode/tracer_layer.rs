//! The tracer path's per-group translation layer. One guest instruction's
//! tracer rows (one tick of the in-repo Jolt tracer) to kind 1's rows for it, run by kind 1's own step on a strict
//! seeded RAM, cross-checked against the tracer's records (fail closed).
//!
//! The interface the orchestration (`tracer_orchestrate`) calls: [`ChunkStart`], [`GroupRef`],
//! [`chunk_machine`], [`run_group`], [`halt_rule`], [`TracerHost`] and [`GroupOut`]. The layer itself is
//! `tracer_group` (the run and the cross-check, on decoded [`GroupRecords`]) and `tracer_host` (the tracer-fed advice host);
//! this module decodes the tracer's rows.

pub use super::tracer_group::{halt_rule, GroupOut, GroupRecords, TracerMemory, DIVERGENCE};
pub use super::tracer_host::TracerHost;
use super::tracer_group::run_records;
use super::exec::{CycleJ, MachineJ, Regions, WindowRam};
use super::params::Refusal;
use crate::router::kind1::FetchTable;
use jolt_riscv::RamAccess;
use tracer::instruction::Cycle;

/// Kind 1's state where a chunk starts, at an instruction boundary: pc_F, the 128 cells (40..127 are 0: the
/// orchestration repairs the temps' carried values afterwards), window word 0, the advice tape's read
/// position and length (the tracer's, at the chunk start), the chunk's first kind-1 cycle and J5.2's pending JALR
/// self-landing (by pc_A, as [`halt_rule`] keeps it).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ChunkStart {
    pub pc_f: u64,
    pub cells: [u64; 128],
    pub word0: u64,
    pub tape_at: usize,
    pub tape_len: usize,
    pub cycle: u64,
    pub pending_self_jump: Option<u64>,
}

/// One guest instruction: its guest PC, the rows the tracer's tick for it emitted, in order, and for a VirtualHostIO
/// tick the aligned doublewords covering [x11, x11 + x12) as (address, value) before the tick (empty otherwise).
#[derive(Clone, Copy)]
pub struct GroupRef<'a> {
    pub pc_a: u64,
    pub rows: &'a [Cycle],
    pub host_io: &'a [(u64, u64)],
}

/// The tracer's records of one group: its RAM accesses (each doubleword's value before and after the group), its
/// register writes and its VirtualAdvice values, and the doublewords a VirtualHostIO advice write reads.
pub fn records(g: GroupRef<'_>) -> GroupRecords {
    let mut r = GroupRecords::default();
    records_into(g, &mut r);
    r
}

/// [`records`] into `r` (emptied first, its buffers kept).
pub fn records_into(g: GroupRef<'_>, r: &mut GroupRecords) {
    r.clear(g.pc_a);
    for row in g.rows {
        match row.ram_access() {
            RamAccess::Read(a) => r.access(a.address, a.value, a.value),
            RamAccess::Write(a) => r.access(a.address, a.pre_value, a.post_value),
            RamAccess::NoOp => {}
        }
        if let Some((rd, _, post)) = row.rd_write() {
            if matches!(row, Cycle::VirtualAdvice(_)) {
                r.advice.push(post);
            }
            r.write(rd, post);
        }
    }
    for &(addr, v) in g.host_io {
        r.access(addr, v, v);
    }
}

/// The machine a chunk's layer runs: at `start` (pc_F, cells, window word 0), with the window RAM over 2^`l`
/// doublewords from `io_start`, the rest of which each group seeds from its records.
pub fn chunk_machine(start: &ChunkStart, w_pc: u32, io_start: u64, l: u32) -> Result<MachineJ, Refusal> {
    if !(1..=32).contains(&l) || io_start % 8 != 0 {
        return Err(Refusal { row: DIVERGENCE, why: format!("chunk start at pc_F {:#x}: L or io_start out of range", start.pc_f) });
    }
    chunk_machine_reusing(start, w_pc, WindowRam::new(io_start, l))
}

/// [`chunk_machine`] on a window RAM kept from an earlier chunk of the same run (one per worker thread; [`take_ram`]
/// takes it back): its pages stay allocated, so a chunk neither allocates nor faults them in again. It is not zeroed,
/// and its stale contents are never read: every row's access and every host read of a group is to a doubleword the
/// group seeded from its records or the tracer's memory (strict RAM, `tracer_group`), window word 0 is set here, and the
/// panic and termination doublewords are seeded from the records until the chunk holds them. The RAM must be the run's
/// window (`io_start` and L of the layout's, as [`chunk_machine`]'s).
pub fn chunk_machine_reusing(start: &ChunkStart, w_pc: u32, ram: WindowRam) -> Result<MachineJ, Refusal> {
    let refuse = |why: &str| Err(Refusal { row: DIVERGENCE, why: format!("chunk start at pc_F {:#x}: {why}", start.pc_f) });
    if !(9..=30).contains(&w_pc) {
        return refuse("w_pc out of range");
    }
    if start.pc_f & 1 != 0 || start.pc_f >> w_pc != 0 {
        return refuse("not a guest row");
    }
    if start.cells[0] != 0 {
        return refuse("x0 is not 0");
    }
    let mut m = MachineJ::new(start.pc_f, w_pc, ram);
    m.x = start.cells;
    m.ram.set(0, start.word0);
    Ok(m)
}

/// The window RAM of a chunk's machine, for the worker's next chunk ([`chunk_machine_reusing`]); the machine keeps an
/// empty one-doubleword window.
pub fn take_ram(m: &mut MachineJ) -> WindowRam {
    let empty = WindowRam::new(m.ram.io_start(), 1);
    std::mem::replace(&mut m.ram, empty)
}

/// Kind 1's rows for one guest instruction: seeds the strict RAM with the group's doublewords, queues its advice,
/// runs kind 1's step over the template at the group's pc into `sink`, and cross-checks the effects with the tracer's
/// records (cells 1..39 and doublewords either side wrote, `next_pc_a`; the advice writes' appends in the host).
pub fn run_group<T: FetchTable + ?Sized, R: Regions + ?Sized>(
    m: &mut MachineJ,
    host: &mut TracerHost,
    table: &T,
    regions: &R,
    g: GroupRef<'_>,
    next_pc_a: Option<u64>,
    sink: impl FnMut(CycleJ),
) -> Result<GroupOut, Refusal> {
    run_decoded(m, host, table, regions, g, None, next_pc_a, sink)
}

/// [`run_group`] with the tracer's memory for the doublewords kind 1 reads that the group's rows did not access (the
/// GLV pinning check's scalar, J11.6): `memory(a)` is the doubleword at the aligned byte address `a` before the tick
/// (after it, too: the tick did not access it). Without it such a read refuses.
#[allow(clippy::too_many_arguments)]
pub fn run_group_with<T: FetchTable + ?Sized, R: Regions + ?Sized>(
    m: &mut MachineJ,
    host: &mut TracerHost,
    table: &T,
    regions: &R,
    g: GroupRef<'_>,
    memory: TracerMemory<'_>,
    next_pc_a: Option<u64>,
    sink: impl FnMut(CycleJ),
) -> Result<GroupOut, Refusal> {
    run_decoded(m, host, table, regions, g, Some(memory), next_pc_a, sink)
}

/// The group's records decoded into the host's buffer, then [`run_records`].
#[allow(clippy::too_many_arguments)]
fn run_decoded<T: FetchTable + ?Sized, R: Regions + ?Sized>(
    m: &mut MachineJ,
    host: &mut TracerHost,
    table: &T,
    regions: &R,
    g: GroupRef<'_>,
    memory: Option<TracerMemory<'_>>,
    next_pc_a: Option<u64>,
    sink: impl FnMut(CycleJ),
) -> Result<GroupOut, Refusal> {
    let mut rec = std::mem::take(&mut host.records);
    records_into(g, &mut rec);
    let r = run_records(m, host, table, regions, &rec, memory, next_pc_a, sink);
    host.records = rec;
    r
}
