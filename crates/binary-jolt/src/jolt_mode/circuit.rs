//! The kind-1 circuits of a parameter set and the normative kind-1 data (specs/binary-jolt/jolt.md
//! J4.1 item 6, J4.4, pinned at the spec @ 03251a405): the CPU circuit instantiated from the parametric
//! description for (L, w_pc), the M circuit for the operation set P, their column maps, the circuit manifest digest,
//! and the claim manifest (with the instance's `layout.json`, the **block manifest** the census checks).

use crate::circuit::Circuit;
use crate::columns::ColumnMap;
use crate::jolt_mode::params::Refusal;

/// One claim of a list: the polynomial it is on (a z block, segment or slot component, by its manifest name) and the
/// stage that produced it (the pool's tag, `super::types::Pool`).
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct ClaimId {
    pub on: String,
    pub by: String,
}

/// The ordered claim lists of kind 1 (J4.4: normative, with `ledger-jolt.json`): per consumer (`mosaic`, `shout`,
/// `dl_a`, `dl_b`, `dl_c`, `register`, `slot.program`, `slot.trusted`, ...), its claims in production order.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ClaimManifest {
    pub lists: Vec<(String, Vec<ClaimId>)>,
}

/// The circuits of a kind-1 parameter set.
pub struct CircuitsJ {
    pub cpu: Circuit,
    pub map: ColumnMap,
    /// The RV64IMAC protocol's M circuit specialized to P (`Circuit::m_table_for`), and its map.
    pub m: Circuit,
    pub mmap: ColumnMap,
    /// J4.1 item 6's kind-1 digest.
    pub manifest: [u8; 32],
    pub claims: ClaimManifest,
}

/// The consumers of the claim manifest, in this order, named as ledger-jolt.json's "claim_lists" keys (the Shout and
/// program-slot lists of the parameter set's operation set: `_P0` for P = 0, `_Pfull` otherwise).
pub const CONSUMERS: [&str; 7] =
    ["mosaic_cpu_without_U", "mosaic_cpu_with_U", "dl_a", "dl_c", "shout", "program_slot", "trusted_advice_slot"];

impl ClaimManifest {
    /// J13.3's lists for the CPU instance (L, w_pc) and an operation set (P = 0 or not), from the generator's block
    /// manifest (`crate::circuit::jolt::claim_lists`, equal to ledger-jolt.json's lists at the fixture shapes). Each
    /// claim's `on` is the ledger's identifier and `by` the pool tag of the stage that pushes it.
    pub fn kind1(l_ram: usize, w_pc: usize, p_nonzero: bool) -> ClaimManifest {
        let mut all = crate::circuit::jolt::claim_lists(l_ram, w_pc);
        let tag = if p_nonzero { "Pfull" } else { "P0" };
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
    /// against the generator's record, `Circuit::jolt`), the M circuit for P at T = 2^n, and J4.1 item 6's digest.
    pub fn new(n: usize, l_ram: u32, w_pc: u32, ops: u16) -> Result<CircuitsJ, Refusal> {
        let refuse = |row: &'static str, why: String| Refusal { row, why };
        if !(1..=32).contains(&n) {
            return Err(refuse("J14.3", format!("n = {n}")));
        }
        if ops & !crate::rom::MOP_ALL != 0 {
            return Err(refuse("J4.1", format!("operation set {ops:#06x} outside the 13 M operations")));
        }
        let (l, w) = (l_ram as usize, w_pc as usize);
        let cpu = Circuit::jolt(l, w).map_err(|why| refuse("J4.1", why))?;
        let map = ColumnMap::new(&cpu);
        let m = Circuit::m_table_for(n, ops);
        let mmap = ColumnMap::new(&m);
        let manifest = crate::circuit::jolt::circuit_manifest_digest(l, w, &cpu.manifest_digest, &m.manifest_digest);
        Ok(CircuitsJ { cpu, map, m, mmap, manifest, claims: ClaimManifest::kind1(l, w, ops != 0) })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// ledger-jolt.json "claim_lists" (J4.4, normative), verbatim from the spec (the file names its head).
    const LEDGER: &str = include_str!("../../../../artifacts/protocol/cpu-jolt/ledger-jolt-claim-lists.json");

    #[test]
    fn claim_manifest_equals_the_ledger_at_the_fixture_shapes() {
        let ledger: serde_json::Value = serde_json::from_str(LEDGER).expect("ledger lists");
        for (l, w_pc) in [(24usize, 22usize), (28, 22)] {
            // The ledger's list at this (L, w_f), whatever its key.
            let lists = ledger["claim_lists"].as_object().expect("claim lists");
            let r = lists.values().find(|r| (r["L"].as_u64(), r["w_f"].as_u64()) == (Some(l as u64), Some(w_pc as u64 - 1))).expect("a list at (L, w_f)");
            let shape = format!("L = {l}, w_pc = {w_pc}");
            for (p, tag) in [(false, "P0"), (true, "Pfull")] {
                let m = ClaimManifest::kind1(l, w_pc, p);
                for consumer in CONSUMERS {
                    let key = match consumer {
                        "shout" | "program_slot" => format!("{consumer}_{tag}"),
                        c => c.to_string(),
                    };
                    let want: Vec<&str> = r[&key].as_array().expect("list").iter().map(|x| x.as_str().expect("id")).collect();
                    let got: Vec<&str> = m.list(consumer).expect("consumer").iter().map(|c| c.on.as_str()).collect();
                    assert_eq!(got, want, "{shape} {key}");
                }
            }
        }
    }

    #[test]
    fn claim_counts_and_production_order() {
        let stages = crate::jolt_mode::types::tag::ORDER;
        for l in [17usize, 20, 24, 32] {
            for w_pc in [9usize, 16, 17, 22, 30] {
                for p in [false, true] {
                    let m = ClaimManifest::kind1(l, w_pc, p);
                    let len = |c: &str| m.list(c).expect("list").len();
                    let h = crate::circuit::jolt::w_hi(w_pc);
                    assert_eq!(len("dl_a"), 1 + 2 + l, "DL-A gamma: 1 + L + 2 (J13.3)");
                    assert_eq!(len("dl_c"), 26);
                    assert_eq!((len("shout"), len("program_slot")), if p { (12, 14) } else { (11, 13) });
                    let base = if h > 0 { 37 } else { 34 } + l + w_pc - 1;
                    assert_eq!((len("mosaic_cpu_without_U"), len("mosaic_cpu_with_U")), (base, base + 2));
                    for (consumer, list) in &m.lists {
                        assert!(list.iter().all(|c| stages.contains(&c.by.as_str())), "{consumer}: frozen tags only");
                        let order: Vec<usize> = list.iter().map(|c| stages.iter().position(|s| *s == c.by).expect("stage")).collect();
                        assert!(order.windows(2).all(|w| w[0] <= w[1]), "{consumer}: production order");
                    }
                    // DL-A: the ramaddr Z_b, then acc_ld and acc_st, then the L leaves (spec review round 3 #3).
                    let dl_a = m.list("dl_a").unwrap();
                    assert_eq!((dl_a[0].by.as_str(), dl_a[1].on.as_str(), dl_a[2].on.as_str()), ("spartan", "RAM Twist acc_ld(r_t) (stage 10)", "RAM Twist acc_st(r_t) (stage 10)"));
                }
            }
        }
    }

    /// The full-program shape (w_pc <= 16, w_hi = 0; here the RV64IMAC-sized table, L = 20, w_f = 15): no D.pc_hi anywhere,
    /// Mosaic's CPU part 34 + L + w_f claims (J13.3), Next and the boundary on (pc, cause, halt), Shout's tree on D.pc.
    #[test]
    fn claim_manifest_at_the_full_program_shape() {
        let (l, w_pc) = (20usize, 16usize);
        let m = ClaimManifest::kind1(l, w_pc, false);
        let mosaic: Vec<&str> = m.list("mosaic_cpu_without_U").unwrap().iter().map(|c| c.on.as_str()).collect();
        assert_eq!(mosaic.len(), 34 + l + (w_pc - 1));
        assert!(mosaic.iter().all(|c| !c.contains("pc_hi")));
        let zb: Vec<&str> = mosaic.iter().filter(|c| c.starts_with("Spartan Z_b")).copied().collect();
        assert_eq!(zb, ["D.rest0", "D.pc", "D.rest1", "D.cause", "D.rest2", "D.halt", "D.rest3"].map(|b| format!("Spartan Z_b {b} (stage 3)")).iter().map(String::as_str).collect::<Vec<_>>());
        assert_eq!(mosaic.iter().filter(|c| c.starts_with("Next ") || c.starts_with("boundary ")).count(), 3 + 3 + 1);
        assert_eq!(mosaic.iter().filter(|c| c.starts_with("Shout tree pc bit") && c.ends_with("(D.pc)")).count(), w_pc - 1);
        assert_eq!(m.list("mosaic_cpu_with_U").unwrap().len(), 34 + l + (w_pc - 1) + 2);
        assert_eq!((m.list("dl_a").unwrap().len(), m.list("dl_c").unwrap().len(), m.list("shout").unwrap().len()), (1 + 2 + l, 26, 11));
    }

    #[test]
    fn circuits_and_manifest() {
        let c = CircuitsJ::new(24, 24, 22, crate::rom::MOP_ALL).expect("circuits");
        assert_eq!(c.cpu.log_ram_words(), Some(24));
        let im = crate::circuit::jolt::instance(24, 22).unwrap().manifest_digest();
        assert_eq!(c.cpu.manifest_digest, im);
        assert_eq!(c.manifest, crate::circuit::jolt::circuit_manifest_digest(24, 22, &im, &Circuit::m_table_for(24, crate::rom::MOP_ALL).manifest_digest));
        let c0 = CircuitsJ::new(24, 24, 22, 0).expect("P = 0");
        assert_ne!(c0.manifest, c.manifest, "the operation set is bound");
        assert_eq!(c0.claims.list("shout").unwrap().len(), 11);
        for (n, l, w, ops) in [(0usize, 24u32, 22u32, 0u16), (24, 16, 22, 0), (24, 24, 31, 0), (24, 24, 22, 0x2000)] {
            assert!(CircuitsJ::new(n, l, w, ops).is_err(), "({n}, {l}, {w}, {ops:#x})");
        }
    }
}
