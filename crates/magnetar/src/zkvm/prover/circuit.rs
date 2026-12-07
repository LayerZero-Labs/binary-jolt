//! The Jolt circuits of a parameter set and the normative Jolt data (specs/nullstar/jolt.md
//! J4.1 item 6, J4.4, pinned at the spec @ 03251a405): the CPU circuit instantiated from the parametric
//! description for (L, w_pc), the M circuit for the operation set P, their column maps, the circuit manifest digest,
//! and the claim manifest (with the instance's `layout.json`, the **block manifest** the census checks).

use std::sync::{Arc, Mutex};

use crate::zkvm::circuit::Circuit;
use crate::zkvm::columns::ColumnMap;
use crate::zkvm::prover::params::Refusal;

/// One claim of a list: the polynomial it is on (a z block, segment or slot component, by its manifest name) and the
/// stage that produced it (the pool's tag, `super::types::Pool`).
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct ClaimId {
    pub on: String,
    pub by: String,
}

/// The ordered claim lists of Jolt (J4.4: normative, with `ledger-jolt.json`): per consumer (`mosaic`, `shout`,
/// `dl_a`, `dl_b`, `dl_c`, `register`, `slot.program`, `slot.trusted`, ...), its claims in production order.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ClaimManifest {
    pub lists: Vec<(String, Vec<ClaimId>)>,
}

/// The circuits of a Jolt parameter set.
#[derive(Clone)]
pub struct CircuitsJ {
    pub cpu: Circuit,
    pub map: ColumnMap,
    /// The RV64IMAC protocol's M circuit specialized to P (`Circuit::m_table_for`), and its map.
    pub m: Circuit,
    pub mmap: ColumnMap,
    /// J4.1 item 6's Jolt digest.
    pub manifest: [u8; 32],
    pub claims: ClaimManifest,
}

/// The consumers of the claim manifest, in this order, named as ledger-jolt.json's "claim_lists" keys (the Shout and
/// program-slot lists without or with an M table: `_P0` for ℓ = 0, whose lists are P = 0's, `_Pfull` otherwise).
pub const CONSUMERS: [&str; 7] =
    ["mosaic_cpu_without_U", "mosaic_cpu_with_U", "dl_a", "dl_c", "shout", "program_slot", "trusted_advice_slot"];

impl ClaimManifest {
    /// J13.3's lists for the CPU instance (L, w_pc) without or with an M table (ℓ = 0 or not: the M Router's rom3 claim
    /// on Shout and the program slot), from the generator's block manifest
    /// (`crate::zkvm::circuit::jolt::claim_lists`, equal to ledger-jolt.json's lists at the fixture shapes). Each
    /// claim's `on` is the ledger's identifier and `by` the pool tag of the stage that pushes it.
    pub fn for_program(l_ram: usize, w_pc: usize, m_table: bool) -> ClaimManifest {
        let mut all = crate::zkvm::circuit::jolt::claim_lists(l_ram, w_pc);
        let tag = if m_table { "Pfull" } else { "P0" };
        let lists = CONSUMERS
            .iter()
            .map(|&name| {
                let key = match name {
                    "shout" | "program_slot" => format!("{name}_{tag}"),
                    _ => name.to_string(),
                };
                let list = all.remove(&key).expect("claim list");
                (name.to_string(), list.into_iter().map(|(on, by)| ClaimId { on, by: by.to_string() }).collect())
            })
            .collect();
        ClaimManifest { lists }
    }

    /// The list of a consumer.
    pub fn list(&self, consumer: &str) -> Option<&[ClaimId]> {
        self.lists.iter().find(|(c, _)| c == consumer).map(|(_, v)| v.as_slice())
    }
}

impl CircuitsJ {
    /// The circuits for (n, L, w_pc, P), the CPU circuit instantiated from the parametric description (and checked
    /// against the generator's record, `Circuit::jolt`), the M circuit for P at T = 2^n, and J4.1 item 6's digest; the
    /// claim manifest of the parameter set, with or without an M table (`m_table`: ℓ ≠ 0). The M circuit and the
    /// digests depend on P, not on ℓ.
    pub fn new(n: usize, l_ram: u32, w_pc: u32, ops: u16, m_table: bool) -> Result<CircuitsJ, Refusal> {
        Ok(Self::canonical(n, l_ram, w_pc, ops, m_table)?.as_ref().clone())
    }

    /// Canonical circuits shared by public-input preparation and validation.
    /// Only generated circuits enter this single-entry cache. The public constructor
    /// returns an independent copy, and verification still checks caller-supplied rows.
    pub(super) fn canonical(n: usize, l_ram: u32, w_pc: u32, ops: u16, m_table: bool) -> Result<Arc<Self>, Refusal> {
        type Shape = (usize, u32, u32, u16, bool);
        static LAST: Mutex<Option<(Shape, Arc<CircuitsJ>)>> = Mutex::new(None);
        let shape = (n, l_ram, w_pc, ops, m_table);
        {
            let last = LAST.lock().unwrap_or_else(|e| e.into_inner());
            if let Some((_, circuits)) = last.as_ref().filter(|(key, _)| *key == shape) {
                return Ok(Arc::clone(circuits));
            }
        }
        let refuse = |row: &'static str, why: String| Refusal { row, why };
        if !(1..=32).contains(&n) {
            return Err(refuse("J14.3", format!("n = {n}")));
        }
        if ops & !crate::zkvm::rom::MOP_ALL != 0 {
            return Err(refuse("J4.1", format!("operation set {ops:#06x} outside the 13 M operations")));
        }
        let (l, w) = (l_ram as usize, w_pc as usize);
        let cpu = Circuit::jolt(l, w).map_err(|why| refuse("J4.1", why))?;
        let map = ColumnMap::new(&cpu);
        let m = Circuit::m_table_for(n, ops);
        let mmap = ColumnMap::new(&m);
        let manifest = crate::zkvm::circuit::jolt::circuit_manifest_digest(l, w, &cpu.manifest_digest, &m.manifest_digest);
        let circuits = Arc::new(CircuitsJ { cpu, map, m, mmap, manifest, claims: ClaimManifest::for_program(l, w, m_table) });
        let old = LAST.lock().unwrap_or_else(|e| e.into_inner()).replace((shape, Arc::clone(&circuits)));
        drop(old);
        Ok(circuits)
    }
}
