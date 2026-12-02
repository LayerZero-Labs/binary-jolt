//! The Jolt executor against Jolt's tracer, one guest instruction at a time. At every instruction boundary the two
//! machines must agree on the PC, the registers, the set of RAM doublewords the instruction stored (at or above
//! `RAM_START`) and their values, and how far the runtime advice tape has been read. Comparing the store sets in both
//! directions catches an extra store on either side; comparing the tape cursor catches a read whose value is
//! discarded (an advice load into x0).

use std::cell::RefCell;
use std::collections::BTreeSet;

use crate::zkvm::jolt_eei::layout::RAM_START;
use crate::zkvm::jolt_eei::reference::{Fault, Reference};
use crate::zkvm::prover::exec::{Boundary, CycleJ, MachineJ, CODE_BASE};

/// The first disagreement: the instruction's PC, the field, and the tracer's and the executor's values.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Divergence {
    pub instruction_pc: u64,
    pub field: &'static str,
    pub tracer: String,
    pub executor: String,
}

/// Why a lockstep boundary failed.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Mismatch {
    /// The tracer faulted on the instruction the executor completed.
    Fault(Fault),
    Divergence(Divergence),
}

/// Shared by the run's cycle sink ([`Lockstep::record`]) and its boundary callback ([`Lockstep::boundary`]); both take
/// `&self`, so one checker serves the two closures of `exec::stream_to_halt`.
pub struct Lockstep {
    tracer: RefCell<Reference>,
    /// The executor's stores of the current instruction (byte addresses at or above `RAM_START`).
    stores: RefCell<BTreeSet<u64>>,
    io_start: u64,
}

impl Lockstep {
    /// `io_start` is the executor's RAM window base (`WindowRam::io_start`): window index k is byte `io_start + 8k`.
    pub fn new(tracer: Reference, io_start: u64) -> Lockstep {
        Lockstep { tracer: RefCell::new(tracer), stores: RefCell::new(BTreeSet::new()), io_start }
    }

    /// Records an executor cycle (call it from the run's sink, which sees an instruction's cycles before its
    /// boundary).
    pub fn record(&self, c: &CycleJ) {
        if c.memory_access && c.store {
            let address = self.io_start + 8 * c.ramaddr;
            if address >= RAM_START {
                self.stores.borrow_mut().insert(address);
            }
        }
    }

    /// Steps the tracer over the instruction the executor just completed and compares the two machines.
    pub fn boundary(&self, mj: &MachineJ, bd: &Boundary) -> Result<(), Mismatch> {
        let ours = std::mem::take(&mut *self.stores.borrow_mut());
        let mut tracer = self.tracer.borrow_mut();
        let theirs = tracer.step().map_err(Mismatch::Fault)?;
        let instruction_pc = CODE_BASE + bd.pc_f;
        let diverge = |field, tracer: String, executor: String| {
            Err(Mismatch::Divergence(Divergence { instruction_pc, field, tracer, executor }))
        };
        if tracer.pc() != CODE_BASE + mj.pc_f {
            return diverge("pc", format!("{:#x}", tracer.pc()), format!("{:#x}", CODE_BASE + mj.pc_f));
        }
        let (x, y) = (tracer.registers(), mj.registers());
        if let Some(r) = (0..39).find(|&r| x[r] != y[r]) {
            return diverge("register", format!("x{} = {:#x}", r + 1, x[r]), format!("x{} = {:#x}", r + 1, y[r]));
        }
        let stored: BTreeSet<u64> = theirs.keys().copied().collect();
        if stored != ours {
            return diverge("stored addresses", format!("{stored:x?}"), format!("{ours:x?}"));
        }
        if let Some((a, v)) = theirs.into_iter().find(|&(a, v)| mj.ram.index(a).map(|k| mj.ram.get(k)) != Some(v)) {
            return diverge("memory", format!("{a:#x} = {v:#x}"), format!("{:?}", mj.ram.index(a).map(|k| mj.ram.get(k))));
        }
        if tracer.tape_read != bd.tape_at {
            return diverge("advice tape cursor", tracer.tape_read.to_string(), bd.tape_at.to_string());
        }
        Ok(())
    }

    /// The tracer, after the run.
    pub fn into_tracer(self) -> Reference {
        self.tracer.into_inner()
    }
}
