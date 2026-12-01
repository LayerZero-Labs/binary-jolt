//! The Jolt EEI machine: guest registers x0..x31, Jolt's six CSRs and two LR/SC reservation registers, a 64-bit
//! PC, RAM from `RAM_START` to the heap end, Jolt's I/O device below it and the advice tape.
//!
//! Each step executes one guest instruction (one tick of Jolt's tracer). A parcel whose row in the Jolt table
//! ([`crate::rom::Rom::jolt`]) is an RV64IMAC row runs that row through the RV64IMAC datapath (the shared adder, the
//! branch comparator, the shift, load and store Routers, the M evaluator), with Jolt's memory behind the Routers;
//! a `strap` row runs Jolt's semantics of the parcel ([`super::ext`]). The machine stops where Jolt's tracer
//! does: after a step that leaves the PC unchanged and would leave it unchanged again (`self_jump_repeats`: only
//! a JALR whose rd = rs1 != x0 can escape). Every condition under which the tracer panics is a [`Fault`], and
//! there is no other fault.
//!
//! Fetch, as the tracer's (tracer/src/emulator/cpu.rs `decode_and_cache`, mmu.rs `fetch_word`): the instruction
//! at the PC is decoded from memory as it is at that step, wherever the PC is, so stores into code (self-modifying
//! code) and code outside the text execute as Jolt executes them (the tracer's decode cache is invalidated by every
//! store into the text). The Jolt table is the fast path for the text as loaded: a store that changes a doubleword
//! of the text marks the rows of the parcels it holds (and of the instruction starting 2 bytes before it) dirty, and
//! a dirty row, a PC outside the table, an instruction Jolt's execution decode rejects ([`super::decode`]) or a
//! FENCE (for the census) takes the fetch path.
//!
//! Memory, exactly as Jolt's MMU and `JoltDevice` at the pin (tracer/src/emulator/mmu.rs, common/src/jolt_device.rs):
//! - every access is to the aligned doubleword containing the address; LH/LHU/SH need 2-byte, LW/LWU/SW 4-byte,
//!   LD/SD 8-byte alignment (Jolt's floor-addressed rows panic otherwise); a narrow store reads, merges and
//!   writes back the whole doubleword;
//! - RAM: `div_ceil(heap_end - RAM_START, 8)` doublewords (the last one reaches past an unaligned heap end); loads
//!   fault past them, stores at or above the heap end and on the doubleword at the stack canary
//!   `[stack_end, stack_end + 128)` (checked at the doubleword's address, as Jolt does);
//! - below `RAM_START`: loads read the device (advice, inputs, outputs as written so far, the panic word as
//!   `panic` in every byte, the termination word as 0, anything else 0) and fault above `io_end`, on an unmapped
//!   device byte or in an emulator peripheral range; stores fault outside `[output_start, io_end)`, a byte stored
//!   at `panic` sets the panic flag (whatever its value), the other panic and termination bytes are ignored, output
//!   bytes extend the outputs.
//!
//! Jolt's instruction temporary vr40 ([`super::temps`]): the tracer leaves the values of its expansions'
//! temporaries in its register file, and an inline whose rs3 field is x0 reads vr40 as its third pointer (J3 spec
//! J5.6 N8). The machine keeps vr40 as the tracer does ([`Machine::vr40`]) and runs such a call with that pointer;
//! it counts the calls the Jolt-mode prover cannot prove ([`Unprovable`]: N8, and N9's inline words that are not
//! instruction starts of Jolt's linear sweep).
//!
//! Differential state: [`Machine::state_hash`] (every 2^20 steps, and per step in dumps) commits to the PC, every
//! register (x1..x31, the CSRs, the reservation registers, vr40), the advice tape's length and read position, and
//! [`TraceDigest`], a running digest of every step's effect, so a divergence at any step changes every later hash.

use super::decode::{self, When};
use super::ext::{self, Ext, MCAUSE, MEPC, MSTATUS, MTVAL, MTVEC};
use super::image::Image;
use super::inline::{self, InlineBackend, InlineError, InlineMemory};
use super::layout::{Layout, MemError, RAM_START};
use super::temps::{self, TempOp};
use crate::exec::{load_route, shift_route, store_route};
use crate::rom::atomic::{AInst, AKind};
use crate::rom::{self, flag, mode, rvc, MOp, RomRow, JOLT_BASE};
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;

/// Steps between state checkpoints.
pub const CHECKPOINT_LOG2: u32 = 20;
/// `JOLT_ADVICE_WRITE_CALL_ID` (jolt-platform/src/advice.rs).
pub const ADVICE_WRITE_CALL_ID: u32 = 0xADBABE;
/// mstatus reads OR in MPP = M (Jolt's `MSTATUS_READ_ONLY_ONES`); the register holds MIE | MPIE only.
const MSTATUS_READ_ONES: u64 = 0b11 << 11;
const MSTATUS_WRITABLE: u64 = (1 << 3) | (1 << 7);

/// Why an execution leaves Jolt's EEI (where Jolt's tracer panics), at the step whose PC is `pc`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Fault {
    /// An instruction Jolt does not decode (unknown opcode, unsupported CSR, reserved compressed parcel, ...).
    Decode { pc: u64, word: u32, why: &'static str },
    /// The fetch at `pc` reads the byte at `address`, outside Jolt's layout.
    Fetch { pc: u64, address: u64, error: MemError },
    /// A memory access not aligned to its width class.
    Misaligned { pc: u64, address: u64 },
    /// An access outside Jolt's memory layout.
    Memory { pc: u64, address: u64, error: MemError },
    /// VirtualAssertEQ with imm = 0 on unequal registers (`check_advice`).
    AssertEq { pc: u64 },
    /// An advice load past the end of the advice tape.
    AdviceTape { pc: u64 },
    /// LR or SC below `RAM_START` (Jolt's `VirtualAssertLTE`).
    ReservationOutsideRam { pc: u64, address: u64 },
    /// The inline `word` aborted.
    Inline { pc: u64, word: u32, error: InlineError },
    /// The step budget ran out before the guest halted.
    Steps { limit: u64 },
}

impl Fault {
    /// The fault's kind, for reports.
    pub fn class(&self) -> &'static str {
        match self {
            Fault::Decode { .. } => "decode",
            Fault::Fetch { .. } => "fetch",
            Fault::Misaligned { .. } => "misaligned",
            Fault::Memory { .. } => "memory",
            Fault::AssertEq { .. } => "assert-eq",
            Fault::AdviceTape { .. } => "advice-tape",
            Fault::ReservationOutsideRam { .. } => "reservation-outside-ram",
            Fault::Inline { .. } => "inline",
            Fault::Steps { .. } => "steps",
        }
    }
}

impl std::fmt::Display for Fault {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{self:?}")
    }
}

/// `JoltDevice`: the guest's inputs and advice (read-only), its outputs and the panic flag.
#[derive(Clone, Debug, Default)]
pub struct Device {
    pub inputs: Vec<u8>,
    pub trusted_advice: Vec<u8>,
    pub untrusted_advice: Vec<u8>,
    pub outputs: Vec<u8>,
    pub panic: bool,
}

impl Device {
    /// `JoltDevice::load` of one byte below `RAM_START`.
    fn byte(&self, l: &Layout, b: u64) -> u8 {
        let at = |v: &Vec<u8>, lo: u64| v.get((b - lo) as usize).copied().unwrap_or(0);
        if (l.panic..l.termination).contains(&b) {
            self.panic as u8
        } else if (l.termination..l.io_end).contains(&b) {
            0
        } else if (l.input_start..l.input_end).contains(&b) {
            at(&self.inputs, l.input_start)
        } else if (l.trusted_advice_start..l.trusted_advice_end).contains(&b) {
            at(&self.trusted_advice, l.trusted_advice_start)
        } else if (l.untrusted_advice_start..l.untrusted_advice_end).contains(&b) {
            at(&self.untrusted_advice, l.untrusted_advice_start)
        } else if (l.output_start..l.termination).contains(&b) {
            at(&self.outputs, l.output_start)
        } else {
            0
        }
    }
}

/// The guest bytes a VirtualHostIO advice write (`x10 = ADVICE_WRITE_CALL_ID`, J12.3) appends to the advice tape, or
/// `None` where Jolt ignores the call: `handle_advice_write` (cpu.rs; host_io.rs `read_host_bytes`) appends
/// `[ptr, ptr + len)` if the range is nonempty, does not wrap and is host-readable (`identity_loads_succeed`: every byte
/// below `RAM_START` device-readable, outside the peripherals and in a device-readable doubleword; in RAM, the last byte
/// within the heap). The byte at `io_end` is readable (it reads 0): Jolt's check is `ea > io_end`. J2 (`Machine`) and
/// the honest prover's host (J4x, `jolt_mode::advice_source::HonestHost`) share it.
pub fn advice_write_range(layout: &Layout, ptr: u64, len: u64) -> Option<std::ops::Range<u64>> {
    let end = ptr.checked_add(len)?;
    // A host read of byte `ea` below `RAM_START` succeeds (mmu.rs `device_load_succeeds`): `ea` passes the load checks
    // and every byte of its doubleword is device-readable.
    let host_device_byte = |ea: u64| {
        let dw = ea & !7;
        ea <= layout.io_end && layout.device_readable(ea) && !peripheral(ea) && (dw..dw + 8).all(|b| layout.device_readable(b))
    };
    if len == 0 || !(ptr..end.min(RAM_START)).all(host_device_byte) {
        return None;
    }
    if end > RAM_START && (end > layout.heap_end || ((end - 1 - RAM_START) >> 3) >= layout.ram_doublewords()) {
        return None;
    }
    Some(ptr..end)
}

/// The emulator peripherals Jolt's MMU panics on (`unsupported_peripheral`).
fn peripheral(a: u64) -> bool {
    matches!(a, 0x1020..=0x1fff | 0x0200_0000..=0x0200_ffff | 0x0C00_0000..=0x0fff_ffff | 0x1000_0000..=0x1000_00ff | 0x1000_1000..=0x1000_1fff)
}

/// Accesses to one region of the layout.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Region {
    pub name: &'static str,
    pub lo: u64,
    pub hi: u64,
    pub reads: u64,
    pub writes: u64,
    pub distinct_words: u64,
    pub min_address: Option<u64>,
    pub max_address: Option<u64>,
}

/// Memory census: accesses per region and the distinct doublewords touched (loads, stores, inline accesses).
#[derive(Clone, Debug)]
pub struct Census {
    pub regions: Vec<Region>,
    /// One bit per doubleword from `io_start` to the end of the emulator's RAM.
    touched: Vec<u64>,
    base: u64,
    pub panic_writes: u64,
    pub termination_writes: u64,
}

const R_TRUSTED: usize = 0;
const R_UNTRUSTED: usize = 1;
const R_INPUT: usize = 2;
const R_OUTPUT: usize = 3;
const R_PANIC: usize = 4;
const R_TERMINATION: usize = 5;
const R_IO_OTHER: usize = 6;
const R_CODE: usize = 7;
const R_DATA: usize = 8;
const R_CANARY: usize = 9;
const R_STACK: usize = 10;
const R_HEAP: usize = 11;

impl Census {
    fn new(l: &Layout, text_end: u64) -> Census {
        let r = |name, lo, hi| Region { name, lo, hi, reads: 0, writes: 0, distinct_words: 0, min_address: None, max_address: None };
        let regions = vec![
            r("trusted_advice", l.trusted_advice_start, l.trusted_advice_end),
            r("untrusted_advice", l.untrusted_advice_start, l.untrusted_advice_end),
            r("input", l.input_start, l.input_end),
            r("output", l.output_start, l.output_end),
            r("panic", l.panic, l.termination),
            r("termination", l.termination, l.io_end),
            r("io_other", 0, RAM_START),
            r("code", RAM_START, text_end),
            r("data", text_end, l.stack_end),
            r("stack_canary", l.stack_end, l.stack_start()),
            r("stack", l.stack_start(), l.heap_start()),
            r("heap", l.heap_start(), l.heap_end),
        ];
        let words = ((RAM_START - l.io_start()) / 8 + l.ram_doublewords()) as usize;
        Census { regions, touched: vec![0; words.div_ceil(64)], base: l.io_start(), panic_writes: 0, termination_writes: 0 }
    }

    #[inline]
    fn region(&self, l: &Layout, a: u64) -> usize {
        if a >= RAM_START {
            match a {
                _ if a < self.regions[R_CODE].hi => R_CODE,
                _ if a < l.stack_end => R_DATA,
                _ if a < l.stack_start() => R_CANARY,
                _ if a < l.heap_start() => R_STACK,
                _ => R_HEAP,
            }
        } else {
            [R_TRUSTED, R_UNTRUSTED, R_INPUT, R_OUTPUT, R_PANIC, R_TERMINATION]
                .into_iter()
                .find(|&r| (self.regions[r].lo..self.regions[r].hi).contains(&a))
                .unwrap_or(R_IO_OTHER)
        }
    }

    #[inline]
    fn access(&mut self, l: &Layout, a: u64, write: bool) {
        let r = self.region(l, a);
        let reg = &mut self.regions[r];
        if write {
            reg.writes += 1;
        } else {
            reg.reads += 1;
        }
        reg.min_address = Some(reg.min_address.map_or(a, |m| m.min(a)));
        reg.max_address = Some(reg.max_address.map_or(a, |m| m.max(a)));
        if a >= self.base {
            let w = ((a - self.base) >> 3) as usize;
            if let Some(slot) = self.touched.get_mut(w >> 6) {
                if *slot & (1 << (w & 63)) == 0 {
                    *slot |= 1 << (w & 63);
                    reg.distinct_words += 1;
                }
            }
        }
    }

    /// Whether the doubleword at `a` (>= `io_start`) was accessed.
    fn was_touched(&self, a: u64) -> bool {
        let w = ((a - self.base) >> 3) as usize;
        self.touched.get(w >> 6).is_some_and(|s| s & (1 << (w & 63)) != 0)
    }

    /// Distinct doublewords touched in all regions.
    pub fn distinct_words(&self) -> u64 {
        self.regions.iter().map(|r| r.distinct_words).sum()
    }
}

/// A running digest of every step's effect, absorbed after each step in this order: the new PC; every register
/// whose value changed, by Jolt's index (x1..x31, x32/x33 the reservations, x34..x39 the CSRs, x40 the instruction
/// temporary vr40: [`TraceDigest::REGISTER`] | index, the value); every doubleword whose value as a load sees it changed, ascending
/// ([`TraceDigest::MEMORY`], the address, the value); the bytes appended to the advice tape ([`TraceDigest::TAPE`] |
/// count, then the bytes 8 at a time, little-endian, zero-padded); the advice tape's read position if it moved
/// ([`TraceDigest::READ`], the position). Each 64-bit word goes into two lanes through `fmix64` (MurmurHash3's
/// finalizer, a bijection), so a difference in one step's effect stays in the digest. An external reference
/// harness computes the same digest from Jolt's tracer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TraceDigest(pub [u64; 2]);

impl Default for TraceDigest {
    fn default() -> TraceDigest {
        TraceDigest([0x6a09_e667_f3bc_c908, 0xbb67_ae85_84ca_a73b])
    }
}

#[inline(always)]
fn fmix64(mut x: u64) -> u64 {
    x ^= x >> 33;
    x = x.wrapping_mul(0xff51_afd7_ed55_8ccd);
    x ^= x >> 33;
    x = x.wrapping_mul(0xc4ce_b9fe_1a85_ec53);
    x ^ (x >> 33)
}

impl TraceDigest {
    pub const REGISTER: u64 = 0x5245_4700_0000_0000;
    pub const MEMORY: u64 = 0x4d45_4d00_0000_0000;
    pub const TAPE: u64 = 0x5441_5045_0000_0000;
    pub const READ: u64 = 0x5245_4144_0000_0000;

    #[inline(always)]
    pub fn absorb(&mut self, v: u64) {
        let a = fmix64(self.0[0] ^ v);
        self.0[1] = fmix64(self.0[1].wrapping_add(v) ^ 0x9e37_79b9_7f4a_7c15).wrapping_add(a);
        self.0[0] = a;
    }

    /// Bytes appended to the advice tape.
    pub fn absorb_tape(&mut self, bytes: &[u8]) {
        self.absorb(Self::TAPE | bytes.len() as u64);
        for c in bytes.chunks(8) {
            let mut w = [0u8; 8];
            w[..c.len()].copy_from_slice(c);
            self.absorb(u64::from_le_bytes(w));
        }
    }

    pub fn hex(&self) -> String {
        format!("{:016x}{:016x}", self.0[0], self.0[1])
    }
}

/// One decoded `strap` parcel: its Jolt semantics, its word (the census class), its RV64IMAC row cost and its
/// execution count.
#[derive(Clone, Debug)]
struct ExtSlot {
    ext: Ext,
    word: u32,
    len: u64,
    rows: u64,
    count: u64,
}

impl ExtSlot {
    /// The parcel `p` (followed by `next`) whose RV64IMAC row is `strap`.
    fn decode(p: u16, next: u16) -> ExtSlot {
        let compressed = rvc::is_compressed(p);
        let (ext, word) = match ext::instruction(p, next) {
            Some(w) => (ext::decode(w), if compressed { p as u32 } else { w }),
            None => (Ext::Illegal { word: p as u32, why: "illegal compressed parcel" }, p as u32),
        };
        let rows = match ext {
            Ext::Amo(a) => a.sequence().len() as u64,
            _ => 1,
        };
        ExtSlot { ext, word, len: if compressed { 2 } else { 4 }, rows, count: 0 }
    }
}

/// The registers the trace digest tracks, in Jolt's order: x1..x31, the reservations x32/x33, the CSRs x34..x39,
/// the instruction temporary x40.
type Registers = [u64; 40];

/// Executions the tracer runs and the Jolt-mode prover makes unsatisfiable by design (J3 spec J5.6).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Unprovable {
    /// Inline calls with rs3 = x0 (every kind; the tracer runs them with rs3 = vr40).
    pub rs3_x0_calls: u64,
    /// N8: those of a kind whose sequence reads rs3 (it uses vr40's leftover value as a pointer).
    pub n8_calls: u64,
    pub n8_first_pc: Option<u64>,
    /// N9: inline calls at a PC that is not an instruction start of Jolt's linear sweep (a jump into an
    /// instruction, or code outside the text).
    pub n9_calls: u64,
    pub n9_first_pc: Option<u64>,
}

/// The machine. `rows`/`words` are the Jolt table ([`crate::rom::Rom::jolt`]) of the guest's code image.
pub struct Machine<'a> {
    pub pc: u64,
    pub x: [u64; 32],
    /// Jolt's CSR virtual registers x34..x39 ([`ext::CSRS`] order); mstatus holds MIE | MPIE only.
    pub csr: [u64; 6],
    /// Jolt's LR/SC reservation virtual registers x32 (word) and x33 (doubleword).
    pub reservation: [u64; 2],
    /// `div_ceil(heap_end - RAM_START, 8)` doublewords from `RAM_START`.
    pub ram: Vec<u64>,
    pub device: Device,
    pub layout: Layout,
    pub text: (u64, u64),
    /// Jolt's instruction temporary vr40 ([`super::temps`]).
    pub vr40: u64,
    /// The ELF image (for the instruction starts of Jolt's sweep, N9); `None` counts no N9 call.
    pub image: Option<&'a Image>,
    pub unprovable: Unprovable,
    rows: &'a [RomRow],
    words: &'a [u32],
    /// Per row: what its instruction leaves in vr40.
    temps: Vec<TempOp>,
    /// The doubleword the last memory row read (a load) or wrote (a store), and the value the load returned.
    mem_dw: u64,
    mem_value: u64,
    /// One bit per row: set when the row does not take the table's fast path (its parcel or the next one is
    /// outside the text, Jolt rejects it, it is a FENCE, or a store changed it).
    dirty: Vec<u64>,
    ext_index: Vec<u32>,
    ext: Vec<ExtSlot>,
    /// Executions of the census-class instructions decoded at fetch, by census word.
    fetched_classes: BTreeMap<u32, u64>,
    /// Instructions executed on the fetch path.
    pub fetched_steps: u64,
    /// The advice tape: bytes (pre-filled from the fixture, appended by advice writes) and the read position.
    pub advice_tape: Vec<u8>,
    pub tape_at: usize,
    pub census: Census,
    /// Guest instructions executed (Jolt's ticks).
    pub steps: u64,
    /// binary-jolt cycles: RV64IMAC rows (one per RV64IC/M parcel, the A micro-sequence length per A instruction) plus
    /// one per Jolt extension instruction.
    pub magnetar_cycles: u64,
    pub stalled: bool,
    /// A VirtualAssertEQ with imm != 0 (`spoil_proof`) saw unequal registers: Jolt warns, the proof is unsatisfiable.
    pub spoiled: bool,
    pub checkpoints: Vec<String>,
    pub digest: TraceDigest,
    /// The doublewords the last [`Machine::step`] changed, ascending: (address, value before, value after), as a load
    /// sees them. These are exactly the digest's memory terms of that step, so a caller can rebuild the digest without
    /// diffing RAM (J4x leaves out the vr40 term: kind 1 has no instruction temporary). Emptied at every step.
    pub stores: Vec<(u64, u64, u64)>,
    /// Doublewords stored in the current step, with their value before it (as a load sees it).
    journal: Vec<(u64, u64)>,
}

#[inline(always)]
fn sx32(v: u64) -> u64 {
    v as u32 as i32 as i64 as u64
}

/// `VirtualRev8W`: the bytes of each 32-bit half reversed.
pub fn rev8w(v: u64) -> u64 {
    ((v as u32).swap_bytes() as u64) | (((v >> 32) as u32).swap_bytes() as u64) << 32
}

impl<'a> Machine<'a> {
    /// A machine at `entry` with zero registers, RAM holding the image bytes and the device holding the fixture.
    /// `text` is the code image `[text_start, text_end)`, covered by the rows.
    pub fn new(
        layout: Layout,
        text: (u64, u64),
        rows: &'a [RomRow],
        words: &'a [u32],
        image: &[(u64, Vec<u8>)],
        entry: u64,
        device: Device,
    ) -> Result<Machine<'a>, String> {
        if text.0 < JOLT_BASE || text.0 > text.1 || text.1 > JOLT_BASE + 2 * rows.len() as u64 {
            return Err("the code image is not covered by the Jolt table".into());
        }
        let mut ram = vec![0u64; layout.ram_doublewords() as usize];
        for (a, d) in image {
            for (i, &b) in d.iter().enumerate() {
                let at = a + i as u64;
                if at < RAM_START || at >= layout.stack_end {
                    return Err(format!("image byte at {at:#x} outside [RAM_START, stack_end)"));
                }
                let k = (at - RAM_START) as usize;
                ram[k / 8] = ram[k / 8] & !(0xff << (8 * (k % 8))) | (b as u64) << (8 * (k % 8));
            }
        }
        // The fast path: parcels whose four fetched bytes lie in the text (the table's words are the loaded bytes
        // there), which Jolt decodes at execution, and that are not a FENCE (an RV64IMAC row the census counts).
        let parcel = |j: usize| words.get(j / 2).map_or(0, |&w| (w >> (16 * (j & 1))) as u16);
        let mut dirty = vec![0u64; rows.len().div_ceil(64)];
        let mut temps = vec![TempOp::default(); rows.len()];
        for (k, row) in rows.iter().enumerate() {
            let pc = JOLT_BASE + 2 * k as u64;
            let (p, next) = (parcel(k), parcel(k + 1));
            if row.flags & flag::STRAP == 0 {
                temps[k] = temp_op(p, next);
            }
            let fence = row.flags & flag::STRAP == 0 && !rvc::is_compressed(p) && ext::class(p as u32 | (next as u32) << 16).is_some();
            if pc < text.0 || pc + 4 > text.1 || fence || decode::instruction(p, next, When::Execute).is_err() {
                dirty[k >> 6] |= 1 << (k & 63);
            }
        }
        Ok(Machine {
            pc: entry,
            x: [0; 32],
            csr: [0; 6],
            reservation: [0; 2],
            ram,
            device,
            census: Census::new(&layout, text.1),
            layout,
            text,
            vr40: 0,
            image: None,
            unprovable: Unprovable::default(),
            rows,
            words,
            temps,
            mem_dw: 0,
            mem_value: 0,
            dirty,
            ext_index: vec![0; rows.len()],
            ext: Vec::new(),
            fetched_classes: BTreeMap::new(),
            fetched_steps: 0,
            advice_tape: Vec::new(),
            tape_at: 0,
            steps: 0,
            magnetar_cycles: 0,
            stalled: false,
            spoiled: false,
            checkpoints: Vec::new(),
            digest: TraceDigest::default(),
            stores: Vec::new(),
            journal: Vec::new(),
        })
    }

    // ---- memory ------------------------------------------------------------------------------------------

    /// The doubleword at aligned `a`, as a guest load sees it.
    #[inline]
    fn load(&mut self, a: u64) -> Result<u64, MemError> {
        let v = self.peek(a)?;
        self.census.access(&self.layout, a, false);
        Ok(v)
    }

    /// [`Machine::load`] without the census: Jolt's floor load of the doubleword (`Mmu::load_doubleword`, which
    /// reads the doubleword for the trace before it checks the address).
    #[inline]
    fn peek(&self, a: u64) -> Result<u64, MemError> {
        if a >= RAM_START {
            return self.ram.get(((a - RAM_START) >> 3) as usize).copied().ok_or(MemError::OutOfBounds);
        }
        self.device_doubleword(a)
    }

    /// A doubleword load below `RAM_START`: the trace's read of the eight device bytes (`JoltDevice::load` asserts
    /// on an unmapped byte above `RAM_START - 8`), then `load_raw`'s check of each byte.
    #[cold]
    fn device_doubleword(&self, a: u64) -> Result<u64, MemError> {
        let l = &self.layout;
        if (a..a + 8).any(|b| !l.device_readable(b)) {
            return Err(MemError::UnmappedDevice);
        }
        for b in a..a + 8 {
            if b > l.io_end {
                return Err(MemError::IoOverflow);
            }
            if peripheral(b) {
                return Err(MemError::Peripheral);
            }
        }
        Ok((0..8).fold(0u64, |v, i| v | (self.device.byte(l, a + i) as u64) << (8 * i)))
    }

    /// Writes the doubleword `v` at aligned `a` (`Mmu::store_doubleword`).
    #[inline]
    fn store(&mut self, a: u64, v: u64) -> Result<(), MemError> {
        if a >= RAM_START {
            let l = &self.layout;
            if a >= l.stack_end && a < l.stack_start() {
                return Err(MemError::StackCanary);
            }
            if a >= l.heap_end {
                return Err(MemError::HeapOverflow);
            }
            let k = ((a - RAM_START) >> 3) as usize;
            let old = self.ram[k];
            if !self.journal.iter().any(|&(x, _)| x == a) {
                self.journal.push((a, old));
            }
            if old != v && a < self.text.1 && a + 8 > self.text.0 {
                self.code_store(a);
            }
            self.ram[k] = v;
        } else {
            let l = &self.layout;
            if a > l.io_end {
                return Err(MemError::IoOverflow);
            }
            if !(l.output_start..l.io_end).contains(&a) {
                return Err(MemError::UnmappedDevice);
            }
            if !self.journal.iter().any(|&(x, _)| x == a) {
                let old = self.peek(a)?;
                self.journal.push((a, old));
            }
            let l = &self.layout;
            for i in 0..8 {
                let (b, byte) = (a + i, (v >> (8 * i)) as u8);
                if b == l.panic {
                    self.device.panic = true;
                } else if b < l.output_end {
                    let at = (b - l.output_start) as usize;
                    if self.device.outputs.len() <= at {
                        self.device.outputs.resize(at + 1, 0);
                    }
                    self.device.outputs[at] = byte;
                }
            }
            if a == l.panic & !7 {
                self.census.panic_writes += 1;
            }
            if a == l.termination & !7 {
                self.census.termination_writes += 1;
            }
        }
        self.census.access(&self.layout, a, true);
        Ok(())
    }

    /// A store changed the doubleword at `a` in the text: the parcels it holds, and a 4-byte instruction starting 2
    /// bytes before it, leave the fast path (the tracer's decode cache drops the same slots).
    #[cold]
    fn code_store(&mut self, a: u64) {
        let lo = a.saturating_sub(2).max(JOLT_BASE);
        for pc in (lo..a + 8).step_by(2) {
            let k = ((pc - JOLT_BASE) >> 1) as usize;
            if k < self.rows.len() {
                self.dirty[k >> 6] |= 1 << (k & 63);
            }
        }
    }

    /// One byte of a fetch, as `Mmu::load_raw` reads it.
    fn fetch_byte(&self, a: u64) -> Result<u8, MemError> {
        let l = &self.layout;
        if a >= RAM_START {
            if a >= l.heap_end {
                return Err(MemError::BeyondHeap);
            }
            let d = self.ram.get(((a - RAM_START) >> 3) as usize).ok_or(MemError::OutOfBounds)?;
            return Ok((d >> (8 * (a & 7))) as u8);
        }
        if a > l.io_end {
            return Err(MemError::IoOverflow);
        }
        if !l.device_readable(a) {
            return Err(MemError::UnmappedDevice);
        }
        if peripheral(a) {
            return Err(MemError::Peripheral);
        }
        Ok(self.device.byte(l, a))
    }

    /// The four bytes the tracer fetches at `pc` (`Mmu::fetch_word`, four bytes for a compressed parcel too): within
    /// a page and in RAM, `load_word_raw` checks the first byte against the heap end and reads RAM; otherwise every
    /// byte goes through `load_raw`. On a fault, the address of the byte.
    fn fetch_word(&self, pc: u64) -> Result<u32, (u64, MemError)> {
        let in_page = (pc & 0xfff) <= 0xffc;
        let mut w = 0u32;
        if in_page && pc >= RAM_START && pc.checked_add(3).is_some() {
            if pc >= self.layout.heap_end {
                return Err((pc, MemError::BeyondHeap));
            }
            for i in 0..4 {
                let a = pc + i;
                let d = self.ram.get(((a - RAM_START) >> 3) as usize).ok_or((a, MemError::OutOfBounds))?;
                w |= ((d >> (8 * (a & 7))) as u8 as u32) << (8 * i);
            }
            return Ok(w);
        }
        for i in 0..4 {
            let a = pc.wrapping_add(i);
            w |= (self.fetch_byte(a).map_err(|e| (a, e))? as u32) << (8 * i);
        }
        Ok(w)
    }

    /// The instruction word at `pc` as the reference harness prints it (a compressed parcel alone), read from the
    /// current memory without faulting (a byte the fetch would fault on reads 0).
    pub fn parcel_word(&self, pc: u64) -> u32 {
        let byte = |i: u64| self.fetch_byte(pc.wrapping_add(i)).unwrap_or(0) as u32;
        let p = byte(0) | byte(1) << 8;
        if p & 3 != 3 {
            p
        } else {
            p | byte(2) << 16 | byte(3) << 24
        }
    }

    // ---- execution ---------------------------------------------------------------------------------------

    /// One RV64IMAC row at `pc`: the micro-step's datapath (exec.rs `micro_step`, a non-halted active cycle) with a
    /// 64-bit PC and Jolt's memory behind the Routers. The row was compiled at `pc - delta`: its successor, target
    /// and link move by `delta`. Returns the next PC.
    #[inline(always)]
    fn row(&mut self, pc: u64, f: &RomRow, delta: u64) -> Result<u64, Fault> {
        let fl = f.flags;
        let rv1 = self.x[(f.ra1 & 31) as usize];
        let rv2 = self.x[(f.ra2 & 31) as usize];
        let b = if fl & flag::USE_IMM != 0 { f.imm } else { rv2 };
        let s = if fl & flag::SUB != 0 { rv1.wrapping_sub(b) } else { rv1.wrapping_add(b) };
        let lt = if fl & flag::SGN != 0 { (rv1 as i64) < (b as i64) } else { rv1 < b };
        let cond = ((fl & flag::BR_EQ != 0 && rv1 == b) || (fl & flag::BR_LT != 0 && lt)) ^ (fl & flag::BR_INV != 0);
        let ctl = fl & flag::JUMP != 0 || cond;
        let mut ly = 0;
        if fl & flag::MEM != 0 {
            if (fl & flag::M1 != 0 && s & 1 != 0) || (fl & flag::M2 != 0 && s & 2 != 0) || (fl & flag::M3 != 0 && s & 4 != 0) {
                return Err(Fault::Misaligned { pc, address: s });
            }
            let (a, off) = (s & !7, (s & 7) as u32);
            let fault = |error| Fault::Memory { pc, address: s, error };
            if fl & flag::STORE != 0 {
                // SD stores its doubleword; a narrower store is Jolt's load, merge and store of the doubleword.
                let old = if fl & flag::M3 != 0 { 0 } else { self.peek(a).map_err(fault)? };
                let new = old ^ store_route(old, rv2, f.q_st, off);
                self.mem_dw = new;
                self.store(a, new).map_err(fault)?;
            } else {
                let dw = self.load(a).map_err(fault)?;
                ly = load_route(dw, f.q_ld, off);
                (self.mem_dw, self.mem_value) = (dw, ly);
            }
        }
        if f.wd != 0 {
            let wv = if f.mop != 0 {
                MOp::from_mop(f.mop).expect("one-hot mop").eval(rv2, rv1)
            } else {
                match f.mode.trailing_zeros() {
                    mode::ADD => s,
                    mode::ADDW => sx32(s),
                    mode::LT => lt as u64,
                    mode::AND => rv1 & b,
                    mode::OR => rv1 | b,
                    mode::XOR => rv1 ^ b,
                    mode::IMM => f.imm,
                    mode::TARGET => f.target.wrapping_add(delta),
                    mode::LINK => (f.pc4 as u64).wrapping_add(delta),
                    mode::SHIFT | mode::SHIFTW => shift_route(f.q_kind, b, rv1),
                    _ => ly,
                }
            };
            self.x[(f.wd & 31) as usize] = wv;
        }
        Ok(if !ctl {
            (f.pc4 as u64).wrapping_add(delta)
        } else if fl & flag::JALR != 0 {
            s & !1
        } else {
            f.target.wrapping_add(delta)
        })
    }

    /// Jolt's `self_jump_repeats` for an RV64IMAC row: a JALR with rd = rs1 != x0 re-runs to (link + imm) & !1.
    #[inline(always)]
    fn repeats(pc: u64, f: &RomRow, delta: u64) -> bool {
        f.flags & flag::JALR == 0
            || f.wd == 0
            || f.wd != f.ra1
            || ((f.pc4 as u64).wrapping_add(delta).wrapping_add(f.imm) & !1) == pc
    }

    /// The decoded extension slot of row `k` (decoded on first execution).
    fn ext_slot(&mut self, k: usize) -> usize {
        let i = self.ext_index[k];
        if i != 0 {
            return i as usize - 1;
        }
        let parcel = |j: usize| self.words.get(j / 2).map_or(0, |&w| (w >> (16 * (j & 1))) as u16);
        self.ext.push(ExtSlot::decode(parcel(k), parcel(k + 1)));
        self.ext_index[k] = self.ext.len() as u32;
        self.ext.len() - 1
    }

    #[inline]
    fn set(&mut self, rd: u8, v: u64) {
        if rd != 0 {
            self.x[rd as usize & 31] = v;
        }
    }

    /// The registers the trace digest tracks.
    fn registers(&self) -> Registers {
        let mut r = [0; 40];
        r[..31].copy_from_slice(&self.x[1..]);
        r[31..33].copy_from_slice(&self.reservation);
        r[33..39].copy_from_slice(&self.csr);
        r[39] = self.vr40;
        r
    }

    /// One Jolt extension instruction at `pc` (`ext`, census `word`, `len` bytes, `rows` RV64IMAC rows). Returns the
    /// next PC and its binary-jolt cycles.
    fn ext_exec(&mut self, pc: u64, slot: &ExtSlot, inlines: &mut dyn InlineBackend) -> Result<(u64, u64), Fault> {
        let (rows, word) = (slot.rows, slot.word);
        let next = pc.wrapping_add(slot.len);
        match slot.ext {
            // ECALL, MRET and EBREAK end with a jump whose link goes to the temporary vr40 (expand_ecall,
            // expand_mret, expand_ebreak): pc + 4, or pc + 2 for C.EBREAK.
            Ext::Ecall => {
                self.csr[MEPC] = pc;
                self.csr[MCAUSE] = 11;
                self.csr[MTVAL] = 0;
                self.csr[MSTATUS] = (self.csr[MSTATUS] & (1 << 3)) << 4;
                self.vr40 = next;
                return Ok((self.csr[MTVEC] & !1, rows));
            }
            Ext::Ebreak => {
                self.vr40 = next;
                return Ok((pc, rows));
            }
            Ext::Mret => {
                self.csr[MSTATUS] = (self.csr[MSTATUS] >> 4) | (1 << 7);
                self.vr40 = next;
                return Ok((self.csr[MEPC] & !1, rows));
            }
            Ext::Csr { set, csr, rd, rs1 } => self.csr_op(set, csr, rd, rs1),
            Ext::Amo(a) => self.amo(pc, a)?,
            Ext::AdviceLoad { rd, bytes } => {
                let n = bytes as usize;
                let chunk = self.advice_tape.get(self.tape_at..self.tape_at + n).ok_or(Fault::AdviceTape { pc })?;
                let v = chunk.iter().rev().fold(0u64, |v, &b| v << 8 | b as u64);
                self.tape_at += n;
                let shift = 64 - 8 * n as u32;
                let v = (((v << shift) as i64) >> shift) as u64;
                // rd = x0: the advice load has side effects, so Jolt loads into the temporary vr40 instead.
                if rd == 0 {
                    self.vr40 = v;
                }
                self.set(rd, v);
            }
            Ext::Rev8W { rd, rs1 } => self.set(rd, rev8w(self.x[rs1 as usize])),
            Ext::AssertEq { rs1, rs2, imm } => {
                if self.x[rs1 as usize] != self.x[rs2 as usize] {
                    if imm == 0 {
                        return Err(Fault::AssertEq { pc });
                    }
                    self.spoiled = true;
                }
            }
            Ext::HostIo => {
                if self.x[10] as u32 == ADVICE_WRITE_CALL_ID {
                    self.advice_write(self.x[11], self.x[12]);
                }
            }
            Ext::Inline { word, rs1, rs2, rs3 } => {
                // rs3 = x0: Jolt's materializer renames the rd slot (rs3) to the temporary vr40, so the sequence
                // reads vr40's leftover value as its third pointer (N8). The advice builders read only rs1 and rs2.
                let p3 = if rs3 == 0 { self.vr40 } else { self.x[rs3 as usize] };
                if rs3 == 0 {
                    self.unprovable.rs3_x0_calls += 1;
                    if inline::reads_rs3(word) {
                        self.unprovable.n8_calls += 1;
                        self.unprovable.n8_first_pc.get_or_insert(pc);
                    }
                }
                if self.image.is_some_and(|image| !image.is_sweep_start(pc)) {
                    self.unprovable.n9_calls += 1;
                    self.unprovable.n9_first_pc.get_or_insert(pc);
                }
                let ops = [self.x[rs1 as usize], self.x[rs2 as usize], p3];
                let tick = self.steps;
                let mut temp = self.vr40;
                let mut view = View { m: self };
                let result = inlines.call(tick, pc, word, ops, &mut temp, &mut view);
                self.vr40 = temp;
                result.map_err(|error| Fault::Inline { pc, word, error })?;
            }
            Ext::Illegal { why, .. } => return Err(Fault::Decode { pc, word, why }),
        }
        Ok((next, rows))
    }

    /// CSRRW / CSRRS on Jolt's M-mode CSRs (crates/jolt-program/src/expand/control_flow/csr.rs): reads return the
    /// register (mstatus with MPP = M); writes keep mstatus.MIE/MPIE only, clear mepc bit 0, and keep mtvec's old
    /// MODE when the written value has a reserved MODE (bit 1).
    fn csr_op(&mut self, set: bool, c: usize, rd: u8, rs1: u8) {
        let old = self.csr[c];
        let read = if c == MSTATUS { old | MSTATUS_READ_ONES } else { old };
        let src = self.x[rs1 as usize];
        let mtvec_mask = |v: u64| if v & 2 != 0 { !3 } else { !0 };
        let legal = |v: u64| match c {
            MSTATUS => v & MSTATUS_WRITABLE,
            MEPC => v & !1,
            MTVEC => v & mtvec_mask(v),
            _ => v,
        };
        // The recipes' temporaries (emit_csr_swap, emit_csr_set): mtvec's masked difference or masked bits, the
        // legalized bits of mstatus and mepc, or a copy of rs1 when rd = rs1.
        if !set {
            if c == MTVEC && rs1 != 0 {
                self.vr40 = (src ^ old) & mtvec_mask(src);
            } else if rd != 0 && rs1 == rd {
                self.vr40 = src;
            }
            self.csr[c] = if c == MTVEC { old ^ ((src ^ old) & mtvec_mask(src)) } else { legal(src) };
        } else if rs1 != 0 {
            if matches!(c, MSTATUS | MEPC | MTVEC) {
                self.vr40 = legal(src);
            } else if rd != 0 && rs1 == rd {
                self.vr40 = src;
            }
            self.csr[c] = old | legal(src);
        }
        self.set(rd, read);
    }

    /// RV64A as Jolt lowers it (crates/jolt-program/src/expand/memory): AMOs read, combine and write the aligned
    /// word or doubleword; LR.W sets the word reservation (clearing the doubleword one), LR.D sets both; SC
    /// succeeds iff its width's reservation equals the address, always writes (the old value on failure),
    /// returns 0 on success and clears both. LR and SC below `RAM_START` fault.
    fn amo(&mut self, pc: u64, a: AInst) -> Result<(), Fault> {
        let (addr, src) = (self.x[a.rs1 as usize], self.x[a.rs2 as usize]);
        let wide = a.op.wide();
        // LR and SC assert RAM_START <= addr before their memory row (the pin's `expand_lrw`, `expand_sc_success`), so an
        // address below RAM_START faults there even when it is also misaligned (security review D, V7).
        if matches!(a.op.kind(), AKind::Lr | AKind::Sc) && addr < RAM_START {
            return Err(Fault::ReservationOutsideRam { pc, address: addr });
        }
        if addr & (if wide { 7 } else { 3 }) != 0 {
            return Err(Fault::Misaligned { pc, address: addr });
        }
        let (dw, off) = (addr & !7, (addr & 7) as u32 * 8);
        let lane = if wide { u64::MAX } else { 0xffff_ffffu64 << off };
        let fault = |error| Fault::Memory { pc, address: addr, error };
        let read = |m: &mut Self| -> Result<u64, Fault> { m.load(dw).map_err(fault) };
        let write = |m: &mut Self, old: u64, v: u64| -> Result<u64, Fault> {
            let new = (old & !lane) | ((v << off) & lane);
            m.store(dw, new).map_err(fault).map(|()| new)
        };
        let value = |old: u64| if wide { old } else { sx32(old >> off) };
        // vr40 (crates/jolt-program/src/expand/memory): with rd = x0 the recipe writes its result to vr40; otherwise
        // its first temporary: LR.W's nested LW loads the doubleword there, LR.D's holds RAM_START, SC.W's nested SW
        // merges the stored doubleword there, SC.D's is the success bit, a word AMO's is the merged doubleword, a
        // doubleword AMO's the old value (swap, min, max) or the new one (add, and, or, xor).
        match a.op.kind() {
            AKind::Lr => {
                if addr < RAM_START {
                    return Err(Fault::ReservationOutsideRam { pc, address: addr });
                }
                self.reservation = if wide { [addr, addr] } else { [addr, 0] };
                let old = read(self)?;
                self.vr40 = if a.rd == 0 { value(old) } else if wide { RAM_START } else { old };
                self.set(a.rd, value(old));
            }
            AKind::Sc => {
                if addr < RAM_START {
                    return Err(Fault::ReservationOutsideRam { pc, address: addr });
                }
                let ok = self.reservation[wide as usize] == addr;
                let old = read(self)?;
                let stored = write(self, old, if ok { src } else { old >> off })?;
                self.vr40 = if a.rd == 0 { !ok as u64 } else if wide { ok as u64 } else { stored };
                self.set(a.rd, !ok as u64);
                self.reservation = [0, 0];
            }
            kind => {
                let old = read(self)?;
                let (o, s) = (value(old), if wide { src } else { sx32(src) });
                let new = match kind {
                    AKind::Swap => s,
                    AKind::Add => o.wrapping_add(s),
                    AKind::Xor => o ^ s,
                    AKind::And => o & s,
                    AKind::Or => o | s,
                    AKind::Min => if (o as i64) <= (s as i64) { o } else { s },
                    AKind::Max => if (o as i64) >= (s as i64) { o } else { s },
                    AKind::Minu => o.min(s),
                    AKind::Maxu => o.max(s),
                    AKind::Lr | AKind::Sc => unreachable!(),
                };
                let stored = write(self, old, new)?;
                self.vr40 = match kind {
                    _ if a.rd == 0 => o,
                    _ if !wide => stored,
                    AKind::Add | AKind::Xor | AKind::And | AKind::Or => new,
                    _ => o,
                };
                self.set(a.rd, o);
            }
        }
        Ok(())
    }

    /// `handle_advice_write` (cpu.rs; host_io.rs `read_host_bytes`): appends guest bytes `[ptr, ptr + len)` to the
    /// advice tape if Jolt accepts the range ([`advice_write_range`]); else Jolt ignores the call.
    fn advice_write(&mut self, ptr: u64, len: u64) {
        let Some(range) = advice_write_range(&self.layout, ptr, len) else { return };
        debug_assert_eq!(self.ram.len() as u64, self.layout.ram_doublewords());
        let Ok(n) = usize::try_from(len) else { return };
        if self.advice_tape.try_reserve(n).is_err() {
            return;
        }
        for a in range {
            let byte = if a >= RAM_START {
                (self.ram[((a - RAM_START) >> 3) as usize] >> (8 * (a & 7))) as u8
            } else {
                self.device.byte(&self.layout, a)
            };
            self.advice_tape.push(byte);
        }
    }

    /// One instruction fetched and decoded from memory (outside the table's fast path): Jolt's fetch, its
    /// execution decode, then the instruction's RV64IMAC row (compiled at `JOLT_BASE`, moved to `pc`) or its
    /// extension semantics. Returns the next PC, its binary-jolt cycles and whether a repeat would stall.
    #[cold]
    #[inline(never)]
    fn fetched_step(&mut self, pc: u64, inlines: &mut dyn InlineBackend) -> Result<(u64, u64, bool), Fault> {
        let w = self.fetch_word(pc).map_err(|(address, error)| Fault::Fetch { pc, address, error })?;
        let (p, next) = (w as u16, (w >> 16) as u16);
        let word = if rvc::is_compressed(p) { p as u32 } else { w };
        if let Err(why) = decode::instruction(p, next, When::Execute) {
            return Err(Fault::Decode { pc, word, why });
        }
        self.fetched_steps += 1;
        if ext::class(word).is_some() {
            *self.fetched_classes.entry(word).or_default() += 1;
        }
        let f = rom::jolt_row(p, next, JOLT_BASE as u32);
        let delta = pc.wrapping_sub(JOLT_BASE);
        if f.flags & flag::STRAP == 0 {
            let t = temp_op(p, next);
            let (a, b) = (self.x[t.rs1 as usize], self.x[t.rs2 as usize]);
            let next_pc = self.row(pc, &f, delta)?;
            self.vr40 = t.value(self.vr40, pc, a, b, self.mem_dw, self.mem_value);
            return Ok((next_pc, 1, Self::repeats(pc, &f, delta)));
        }
        let (next_pc, cost) = self.ext_exec(pc, &ExtSlot::decode(p, next), inlines)?;
        Ok((next_pc, cost, true))
    }

    /// One guest instruction.
    #[inline(always)]
    pub fn step(&mut self, inlines: &mut dyn InlineBackend) -> Result<(), Fault> {
        if !self.stores.is_empty() {
            self.stores.clear();
        }
        let pc = self.pc;
        let rows = self.rows;
        let off = pc.wrapping_sub(JOLT_BASE);
        let k = (off >> 1) as usize;
        let fast = off & 1 == 0 && k < rows.len() && self.dirty[k >> 6] & (1 << (k & 63)) == 0;
        let (next, cost, repeats) = if fast && rows[k].flags & flag::STRAP == 0 {
            // A RV64IMAC row of the loaded text: only x[wd], vr40 and the stored doubleword can change.
            let f = &rows[k];
            let wd = (f.wd & 31) as usize;
            let old = self.x[wd];
            let t = self.temps[k];
            let (a, b) = (self.x[t.rs1 as usize], self.x[t.rs2 as usize]);
            let next = self.row(pc, f, 0)?;
            self.digest.absorb(next);
            if self.x[wd] != old {
                self.digest.absorb(TraceDigest::REGISTER | wd as u64);
                self.digest.absorb(self.x[wd]);
            }
            if t.class != temps::Class::None {
                let v = t.value(self.vr40, pc, a, b, self.mem_dw, self.mem_value);
                if v != self.vr40 {
                    self.vr40 = v;
                    self.digest.absorb(TraceDigest::REGISTER | 40);
                    self.digest.absorb(v);
                }
            }
            if !self.journal.is_empty() {
                self.absorb_memory();
            }
            (next, 1, Self::repeats(pc, f, 0))
        } else {
            let before = self.registers();
            let tape = (self.advice_tape.len(), self.tape_at);
            let (next, cost, repeats) = if fast {
                let i = self.ext_slot(k);
                self.ext[i].count += 1;
                let slot = self.ext[i].clone();
                let (next, cost) = self.ext_exec(pc, &slot, inlines)?;
                (next, cost, true)
            } else {
                self.fetched_step(pc, inlines)?
            };
            self.digest.absorb(next);
            let after = self.registers();
            for (r, (&a, &b)) in before.iter().zip(&after).enumerate() {
                if a != b {
                    // Index r + 1: x1..x31, x32/x33, x34..x39, x40 (vr40).
                    self.digest.absorb(TraceDigest::REGISTER | (r + 1) as u64);
                    self.digest.absorb(b);
                }
            }
            if !self.journal.is_empty() {
                self.absorb_memory();
            }
            if self.advice_tape.len() > tape.0 {
                self.digest.absorb_tape(&self.advice_tape[tape.0..]);
            }
            if self.tape_at != tape.1 {
                self.digest.absorb(TraceDigest::READ);
                self.digest.absorb(self.tape_at as u64);
            }
            (next, cost, repeats)
        };
        self.stalled = next == pc && repeats;
        self.pc = next;
        self.steps += 1;
        self.magnetar_cycles += cost;
        Ok(())
    }

    /// The doublewords the step changed, ascending, into the trace digest and [`Machine::stores`].
    #[cold]
    fn absorb_memory(&mut self) {
        let mut journal = std::mem::take(&mut self.journal);
        journal.sort_unstable();
        for &(a, old) in &journal {
            let new = self.peek(a).expect("a stored doubleword is readable");
            if new != old {
                self.digest.absorb(TraceDigest::MEMORY);
                self.digest.absorb(a);
                self.digest.absorb(new);
                self.stores.push((a, old, new));
            }
        }
        journal.clear();
        self.journal = journal;
    }

    /// Runs until the guest halts (or faults, or `max_steps` run out), recording a state hash every 2^20 steps.
    /// `dump` (first step, end step, sink) writes `step pc word hash` per step in the window.
    pub fn run(
        &mut self,
        inlines: &mut dyn InlineBackend,
        max_steps: u64,
        mut dump: Option<(u64, u64, &mut dyn std::io::Write)>,
    ) -> Result<(), Fault> {
        while !self.stalled {
            if self.steps >= max_steps {
                return Err(Fault::Steps { limit: max_steps });
            }
            let word = match dump.as_ref() {
                Some((first, end, _)) if (*first..*end).contains(&self.steps) => self.parcel_word(self.pc),
                _ => 0,
            };
            self.step(inlines)?;
            if let Some((first, end, sink)) = dump.as_mut() {
                if (*first..*end).contains(&(self.steps - 1)) {
                    writeln!(sink, "{} {:#x} {:08x} {}", self.steps - 1, self.pc, word, self.state_hash()).expect("dump");
                }
            }
            if self.steps & ((1 << CHECKPOINT_LOG2) - 1) == 0 {
                let h = self.state_hash();
                self.checkpoints.push(h);
            }
        }
        Ok(())
    }

    /// The J2 state hash: SHA-256("jolt-exec/state/v3" || steps || pc || x1..x31 || the six CSRs || x32 || x33 ||
    /// vr40 || advice tape length || read position || both trace digest lanes), little-endian u64s, first 8 bytes in
    /// hex (the reference harness's `state_hash`).
    pub fn state_hash(&self) -> String {
        let mut h = Sha256::new();
        h.update(b"jolt-exec/state/v3");
        h.update(self.steps.to_le_bytes());
        h.update(self.pc.to_le_bytes());
        for r in 1..32 {
            h.update(self.x[r].to_le_bytes());
        }
        for c in self.csr {
            h.update(c.to_le_bytes());
        }
        for r in self.reservation {
            h.update(r.to_le_bytes());
        }
        h.update(self.vr40.to_le_bytes());
        h.update((self.advice_tape.len() as u64).to_le_bytes());
        h.update((self.tape_at as u64).to_le_bytes());
        for l in self.digest.0 {
            h.update(l.to_le_bytes());
        }
        hex(&h.finalize()[..8])
    }

    /// SHA-256 over (address, value) of every nonzero RAM doubleword, ascending, and their count. Only the image
    /// and touched words can be nonzero, so untouched pages are not read.
    pub fn ram_digest(&self) -> (String, u64) {
        let mut h = Sha256::new();
        h.update(b"jolt-exec/ram/v1");
        let mut n = 0u64;
        let mut k = 0;
        while k < self.ram.len() {
            let a = RAM_START + 8 * k as u64;
            if a >= self.layout.stack_end && !self.census.was_touched(a) {
                // Skip the rest of an untouched 64-word bitmap block without reading RAM.
                let w = ((a - self.census.base) >> 3) as usize;
                k += if self.census.touched.get(w >> 6) == Some(&0) { 64 - (w & 63) } else { 1 };
                continue;
            }
            let v = self.ram[k];
            if v != 0 {
                n += 1;
                h.update(a.to_le_bytes());
                h.update(v.to_le_bytes());
            }
            k += 1;
        }
        (hex(&h.finalize()), n)
    }

    /// SHA-256 over (address, value) of every nonzero doubleword of `[io_start, io_end)` as a load sees it.
    pub fn io_digest(&self) -> (String, u64) {
        let mut h = Sha256::new();
        h.update(b"jolt-exec/io/v1");
        let mut n = 0u64;
        let mut a = self.layout.io_start();
        while a < self.layout.io_end {
            let v = self.peek(a).expect("the I/O region is readable");
            if v != 0 {
                n += 1;
                h.update(a.to_le_bytes());
                h.update(v.to_le_bytes());
            }
            a += 8;
        }
        (hex(&h.finalize()), n)
    }

    /// Executions per census class ([`ext::class`]) of the instructions beyond RV64IMC.
    pub fn classes(&self) -> BTreeMap<String, u64> {
        let mut out = BTreeMap::new();
        let slots = self.ext.iter().map(|s| (s.word, s.count));
        for (word, count) in slots.chain(self.fetched_classes.iter().map(|(&w, &n)| (w, n))).filter(|&(_, n)| n > 0) {
            // The raw parcel's class, as the reference harness counts it (compressed parcels are RV64IC).
            if let Some(c) = ext::class(word) {
                *out.entry(c).or_default() += count;
            }
        }
        out
    }
}

/// The vr40 rule of the parcel `p` followed by `next` ([`temps::op`] of its Jolt instruction).
fn temp_op(p: u16, next: u16) -> TempOp {
    let compressed = rvc::is_compressed(p);
    match ext::instruction(p, next) {
        Some(w) => temps::op(w, if compressed { 2 } else { 4 }),
        None => TempOp::default(),
    }
}

pub fn hex(b: &[u8]) -> String {
    b.iter().map(|x| format!("{x:02x}")).collect()
}

/// The machine's memory as an inline sees it.
struct View<'m, 'a> {
    m: &'m mut Machine<'a>,
}

impl InlineMemory for View<'_, '_> {
    fn load(&mut self, address: u64) -> Result<u64, MemError> {
        if address & 7 != 0 {
            return Err(MemError::Misaligned);
        }
        self.m.load(address)
    }

    fn store(&mut self, address: u64, value: u64) -> Result<(), MemError> {
        if address & 7 != 0 {
            return Err(MemError::Misaligned);
        }
        self.m.store(address, value)
    }
}
