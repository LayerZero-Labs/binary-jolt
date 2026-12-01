//! The tracer path's per-group layer core: kind 1's
//! rows for one guest instruction, run by kind 1's own step (`MachineJ::step`, unchanged) from the state Jolt's
//! tracer recorded for that instruction (one tick, its group of rows), then checked against the tracer. `tracer_layer`
//! decodes the tracer's rows into [`GroupRecords`]; this module does not depend on the tracer's types.
//!
//! The tracer supplies only the inputs kind 1 cannot compute: the doublewords the group accesses (their values
//! before the group), the inline advice words, and (through the chunk start) cells 1..39, window word 0 and the tape
//! position and length. Every value of kind 1's rows is computed by kind 1's step. Fail closed:
//! - strict RAM: a row whose RAM access is not one of the group's doublewords (or window word 0 on a row without an
//!   access), or a host read outside them, is refused, so no unsupplied value enters a row;
//! - P5J at run time: a row that reads a cell in 40..127 not yet written by the same instruction is refused (the
//!   orchestration's temps fix-up relies on it: only Inc_reg of a temp's first write sees the carried value);
//! - the cross-check after the group, as state equality over what either side touched: every cell
//!   in 1..39 that kind 1 or the tracer wrote holds the tracer's value, every doubleword of the group holds the
//!   tracer's value after it, and kind 1 continues at the tracer's next instruction.
//!
//! Window word 0 lives in the machine's RAM from the chunk start (`tracer_layer::chunk_machine`): only a store can change
//! it, and a store's doubleword is among its group's records, seeded and cross-checked.

use super::tracer_host::TracerHost;
use super::exec::{CycleJ, MachineJ, Regions, CODE_BASE};
use super::params::Refusal;
use super::table::wvec::kflag;
use crate::router::kind1::FetchTable;

/// The refusal row of a divergence between kind 1 and the tracer (a record the layer cannot reproduce).
pub const DIVERGENCE: &str = "tracer divergence";

/// A bound on one instruction's rows (the longest template is far below it); a group that runs past it is refused.
const MAX_GROUP_ROWS: usize = 1 << 16;

/// One doubleword a group accesses: its aligned byte address, its value before the group (the first access's: a
/// read's value or a write's pre value) and after it (the last write's post value, or the value before).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Word {
    pub addr: u64,
    pub before: u64,
    pub after: u64,
}

/// What the tracer recorded for one guest instruction (one tick), decoded from its rows.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct GroupRecords {
    /// The instruction's address (the orchestration checks it against the rows' unexpanded_pc).
    pub pc_a: u64,
    /// The doublewords the rows access (and, for VirtualHostIO, the ones its advice write reads), each once.
    pub words: Vec<Word>,
    /// The VirtualAdvice rows' values, in order.
    pub advice: Vec<u64>,
    /// The last value the rows write into each cell in 1..39 (cells 40..127 are Jolt's temporaries, not kind 1's).
    pub cells: Vec<(u8, u64)>,
}

impl GroupRecords {
    /// Empties the records, keeping their buffers.
    pub fn clear(&mut self, pc_a: u64) {
        self.pc_a = pc_a;
        self.words.clear();
        self.advice.clear();
        self.cells.clear();
    }

    /// Adds one RAM access (`pre` = `post` for a read).
    pub fn access(&mut self, addr: u64, pre: u64, post: u64) {
        match self.words.iter_mut().find(|w| w.addr == addr) {
            Some(w) => w.after = post,
            None => self.words.push(Word { addr, before: pre, after: post }),
        }
    }

    /// Adds one register write.
    pub fn write(&mut self, cell: u8, post: u64) {
        if !(1..40).contains(&cell) {
            return;
        }
        match self.cells.iter_mut().find(|(c, _)| *c == cell) {
            Some(e) => e.1 = post,
            None => self.cells.push((cell, post)),
        }
    }
}

/// A group's share of the run's statistics, which the orchestration reduces, and the facts of the halt rule.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct GroupOut {
    /// Kind-1 rows the group emitted (its template's length).
    pub rows: usize,
    /// M rows among them.
    pub m_rows: usize,
    /// The largest window index a memory row accessed.
    pub max_k: Option<u64>,
    /// Whether a row stored into the panic doubleword.
    pub panic_store: bool,
    /// Whether the instruction lands on itself (its next pc_F is its own).
    pub lands_on_itself: bool,
    /// Whether its guest row has `halt_ok` (J5.7).
    pub halt_ok: bool,
}

fn divergence(pc_a: u64, why: String) -> Refusal {
    Refusal { row: DIVERGENCE, why: format!("at {pc_a:#x}: {why}") }
}

/// The tracer's memory, for the doublewords kind 1 reads in a group whose rows the tracer's group did not access (the
/// GLV pinning check's scalar, J11.6, read by R4's appended rows and the host; R5's guard loads): the doubleword at an
/// aligned byte address. Its values are inputs like the records' (each is a RAM Twist access, so a wrong one fails
/// the proof; it cannot change the statement).
///
/// Invariant: a fetched doubleword is one no row of the group writes, so the callback may read the
/// tracer's memory before or after the tick alike. The tracer's rows do not access it (else it would be in the
/// records and never fetched), and a kind-1 store row to a fetched doubleword is refused.
pub type TracerMemory<'a> = &'a dyn Fn(u64) -> Option<u64>;

/// At most this many doublewords per group come from [`TracerMemory`] (each one reruns the group once).
const MAX_FETCHED: usize = 64;

/// The panic and termination doublewords (the termination word is the next one, J5.3): Jolt's tracer records them
/// as the device reads them (the panic flag in every byte; 0), not as stored, while kind 1's RAM holds the stored
/// doublewords (`exec::DeviceView`). The layer keeps kind 1's values for them: a record of one seeds it only where the
/// chunk does not hold it yet (its first access in the chunk, where both read 0 unless an earlier chunk stored it:
/// the orchestration's chunk start then has to supply the stored value), and its value after the group is not
/// compared (the panic flag and the termination are the facts' and the halt's).
fn is_device(host: &TracerHost, k: u64) -> bool {
    host.panic_k.is_some_and(|p| k == p || k == p + 1)
}

/// mstatus's cell holds MIE and MPIE only (J8.1: v39 = mstatus & 0x88), and reads OR in MPP = M (0x1800); the
/// tracer's register may hold the read-ones. The cross-check compares the reads.
fn read_view(cell: usize, v: u64) -> u64 {
    if cell == super::cells::MSTATUS as usize {
        v | 0x1800
    } else {
        v
    }
}

/// The layer's per-group buffers, kept in the host so a group allocates nothing once they have grown (the group's
/// cycles until it passes, the seeded and fetched window indices, the indices an attempt adds to the chunk's known set,
/// and the doublewords an attempt can change as they were before it).
#[derive(Default)]
pub(crate) struct Scratch {
    rows: Vec<CycleJ>,
    seeded: Vec<u64>,
    fetched: Vec<u64>,
    inserted: Vec<u64>,
    ram0: Vec<(u64, u64)>,
    reads: Vec<u64>,
}

/// Why an attempt at a group stopped.
enum Stop {
    /// A row accessed this window index, which no record holds.
    Missing(u64),
    Refused(Refusal),
}

/// Runs kind 1's rows for the instruction the tracer recorded in `g` from `m`'s state (the chunk start, then each
/// group's effects), passing each cycle to `sink`, and checks the result against the tracer (and `next_pc_a`, the
/// next group's address, when there is one). A doubleword kind 1 reads that the records lack comes from `memory` when
/// given (the group is then run again from its start; nothing reaches `sink` before the group passes), else refuses.
#[allow(clippy::too_many_arguments)]
pub fn run_records<T: FetchTable + ?Sized, R: Regions + ?Sized>(
    m: &mut MachineJ,
    host: &mut TracerHost,
    table: &T,
    regions: &R,
    g: &GroupRecords,
    memory: Option<TracerMemory<'_>>,
    next_pc_a: Option<u64>,
    sink: impl FnMut(CycleJ),
) -> Result<GroupOut, Refusal> {
    let mut s = std::mem::take(&mut host.scratch);
    let r = run_in(m, host, table, regions, g, memory, next_pc_a, sink, &mut s);
    host.scratch = s;
    r
}

#[allow(clippy::too_many_arguments)]
fn run_in<T: FetchTable + ?Sized, R: Regions + ?Sized>(
    m: &mut MachineJ,
    host: &mut TracerHost,
    table: &T,
    regions: &R,
    g: &GroupRecords,
    memory: Option<TracerMemory<'_>>,
    next_pc_a: Option<u64>,
    mut sink: impl FnMut(CycleJ),
    s: &mut Scratch,
) -> Result<GroupOut, Refusal> {
    let pc_a = g.pc_a;
    let pc_f = m.pc_f;
    if pc_f & 1 != 0 || CODE_BASE.checked_add(pc_f) != Some(pc_a) {
        return Err(divergence(pc_a, format!("kind 1 is at pc_F {pc_f:#x}, not at the instruction's start")));
    }
    let x0 = m.x;
    let (tape_at0, tape_len0) = (host.tape_at, host.tape_len);
    let mut words = std::borrow::Cow::Borrowed(g.words.as_slice());
    let fetch = |words: &mut std::borrow::Cow<'_, [Word]>, addr: u64| -> Result<(), Refusal> {
        let v = memory
            .and_then(|f| f(addr))
            .ok_or_else(|| divergence(pc_a, format!("kind 1 reads {addr:#x}, which the tracer's records do not hold")))?;
        if words.len() >= g.words.len() + MAX_FETCHED {
            return Err(divergence(pc_a, format!("more than {MAX_FETCHED} doublewords outside the tracer's records")));
        }
        words.to_mut().push(Word { addr, before: v, after: v });
        Ok(())
    };
    // The host's own reads (the GLV scalar, an advice write's range) are known before the group runs.
    host.reads_into(pc_a, &m.x, &mut s.reads);
    for i in 0..s.reads.len() {
        let a = s.reads[i];
        if m.ram.index(a).is_some() && !words.iter().any(|w| w.addr == a) {
            fetch(&mut words, a)?;
        }
    }
    // The group's cycles wait in the scratch until it passes.
    s.rows.clear();
    loop {
        s.inserted.clear();
        // The doublewords an attempt can change (its seeded ones, window word 0), as they are now (restored on a rerun).
        s.ram0.clear();
        s.ram0.extend(words.iter().filter_map(|w| m.ram.index(w.addr)).chain([0]).map(|k| (k, m.ram.get(k))));
        match attempt(m, host, table, regions, g, &words, s) {
            Ok((out, low_written)) => {
                check(m, host, g, &words, low_written, &x0, next_pc_a)?;
                s.rows.drain(..).for_each(&mut sink);
                return Ok(out);
            }
            Err(Stop::Refused(r)) => return Err(r),
            Err(Stop::Missing(k)) => {
                fetch(&mut words, m.ram.io_start() + 8 * k)?;
                debug_assert!(words.len() > g.words.len());
                // Back to the group's start: the cells, pc_F, the doublewords the attempt could change (the missing one
                // is seeded from the fetch), the host's tape state and the chunk's known set.
                m.x = x0;
                m.pc_f = pc_f;
                for &(k, v) in &s.ram0 {
                    m.ram.set(k, v);
                }
                (host.tape_at, host.tape_len) = (tape_at0, tape_len0);
                for k in &s.inserted {
                    host.known.remove(k);
                }
                s.rows.clear();
            }
        }
    }
}

/// One run of the group's rows from its seeded doublewords `words` into `s.rows`; `s.inserted` collects the window
/// indices this attempt added to the chunk's known set.
fn attempt<T: FetchTable + ?Sized, R: Regions + ?Sized>(
    m: &mut MachineJ,
    host: &mut TracerHost,
    table: &T,
    regions: &R,
    g: &GroupRecords,
    words: &[Word],
    s: &mut Scratch,
) -> Result<(GroupOut, u64), Stop> {
    let pc_a = g.pc_a;
    let pc_f = m.pc_f;
    let refuse = |why: String| Stop::Refused(divergence(pc_a, why));
    // The group's inputs: the doublewords as they were before it. Window word 0 is the machine's for the rows without
    // an access; a memory row's access to it, like any other, must be among the group's doublewords. A doubleword the
    // chunk already holds (window word 0, or seeded by an earlier group, which then checked its value after) must have
    // the value the record says it had (within a chunk; across chunks it is not checked: a wrong value fails the proof).
    let (seeded, fetched, inserted, rows) = (&mut s.seeded, &mut s.fetched, &mut s.inserted, &mut s.rows);
    seeded.clear();
    fetched.clear();
    for (i, w) in words.iter().enumerate() {
        // An address outside the window has no index; kind 1's step refuses any access to it.
        if let Some(k) = m.ram.index(w.addr) {
            if i >= g.words.len() {
                fetched.push(k);
            }
            if is_device(host, k) && host.known.contains(&k) {
                seeded.push(k);
                continue;
            }
            if host.known.insert(k) {
                inserted.push(k);
            } else if m.ram.get(k) != w.before {
                return Err(refuse(format!("the tracer's doubleword at {:#x} was {:#x}, the chunk holds {:#x}", w.addr, w.before, m.ram.get(k))));
            }
            m.ram.set(k, w.before);
            seeded.push(k);
        }
    }
    host.begin_group(&g.advice);

    let mut out = GroupOut { halt_ok: table.row_at(pc_f).flags & kflag::HALT_OK != 0, ..GroupOut::default() };
    let mut temps_written = 0u128;
    let mut low_written = 0u64;
    loop {
        // Kind 1's own refusals are S1 (as the honest run's); the host's disagreements with the tracer are divergences.
        let c = match m.step(table, regions, host) {
            Ok(c) => c,
            Err(u) => {
                return Err(Stop::Refused(match host.divergence.take() {
                    Some(why) => divergence(pc_a, why),
                    None => Refusal { row: "S1", why: format!("the run is unsatisfiable at {pc_a:#x}: {u:?}") },
                }))
            }
        };
        if c.memory_access {
            if !seeded.contains(&c.ramaddr) {
                return Err(Stop::Missing(c.ramaddr));
            }
            if c.store && fetched.contains(&c.ramaddr) {
                return Err(refuse(format!("a row stores into window index {:#x}, which the tracer's rows did not access", c.ramaddr)));
            }
            out.max_k = Some(out.max_k.map_or(c.ramaddr, |k| k.max(c.ramaddr)));
            out.panic_store |= c.store && Some(c.ramaddr) == host.panic_k;
        } else if c.ramaddr != 0 {
            return Err(refuse(format!("a row without an access reads window index {:#x}", c.ramaddr)));
        }
        for ra in [c.ra1, c.ra2] {
            if ra >= 40 && (temps_written >> ra) & 1 == 0 {
                return Err(refuse(format!("a row reads x{ra} before the instruction wrote it (P5J)")));
            }
        }
        match c.wa {
            0 => {}
            wa @ 1..=39 => low_written |= 1 << wa,
            wa => temps_written |= 1 << wa,
        }
        out.rows += 1;
        out.m_rows += usize::from(c.mop != 0);
        rows.push(c);
        if c.next_pc_f & 1 == 0 {
            out.lands_on_itself = c.next_pc_f == pc_f;
            break;
        }
        if out.rows >= MAX_GROUP_ROWS {
            return Err(refuse(format!("the instruction runs past {MAX_GROUP_ROWS} rows")));
        }
    }
    host.end_group(pc_a).map_err(|e| Stop::Refused(divergence(pc_a, e.0)))?;
    Ok((out, low_written))
}

/// The cross-check after a group: the cells either side wrote, the group's doublewords, the next instruction.
fn check(m: &MachineJ, host: &TracerHost, g: &GroupRecords, words: &[Word], low_written: u64, x0: &[u64; 128], next_pc_a: Option<u64>) -> Result<(), Refusal> {
    let pc_a = g.pc_a;
    let mut expected: [u64; 40] = x0[..40].try_into().expect("40 cells");
    let mut tracer_written = 0u64;
    for &(c, v) in &g.cells {
        expected[c as usize] = v;
        tracer_written |= 1 << c;
    }
    let touched = low_written | tracer_written;
    for c in (1..40).filter(|c| (touched >> c) & 1 == 1) {
        if read_view(c, m.x[c]) != read_view(c, expected[c]) {
            return Err(divergence(pc_a, format!("kind 1's x{c} = {:#x}, the tracer's {:#x}", m.x[c], expected[c])));
        }
    }
    for w in words {
        if let Some(k) = m.ram.index(w.addr).filter(|&k| !is_device(host, k)) {
            let v = m.ram.get(k);
            if v != w.after {
                return Err(divergence(pc_a, format!("kind 1's doubleword at {:#x} = {v:#x}, the tracer's {:#x}", w.addr, w.after)));
            }
        }
    }
    if let Some(n) = next_pc_a {
        if CODE_BASE + m.pc_f != n {
            return Err(divergence(pc_a, format!("kind 1 continues at {:#x}, the tracer at {n:#x}", CODE_BASE + m.pc_f)));
        }
    }
    Ok(())
}

/// The halt rule on consecutive groups (as `exec::stream_to_halt`; J5.6 N5, J5.7): an instruction that lands on
/// itself halts if it is one `halt_ok` row; one with more rows is refused; a JALR with rd = rs1 ≠ x0 that lands on
/// itself (not `halt_ok`) halts the tracer only if it lands again, which kind 1 refuses. `pending_self_jump` carries
/// the previous group's self-landing across groups (and chunks). Returns whether the run halts at this group.
pub fn halt_rule(out: &GroupOut, pc_a: u64, pending_self_jump: &mut Option<u64>) -> Result<bool, Refusal> {
    let refuse = || Refusal { row: "S1", why: format!("the run is unsatisfiable at {pc_a:#x}: HaltNotOk") };
    if !out.lands_on_itself {
        *pending_self_jump = None;
        return Ok(false);
    }
    if out.rows > 1 {
        return Err(refuse());
    }
    if out.halt_ok {
        return Ok(true);
    }
    if *pending_self_jump == Some(pc_a) {
        return Err(refuse());
    }
    *pending_self_jump = Some(pc_a);
    Ok(false)
}
