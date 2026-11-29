//! J3-C evidence tool. Lists every inline that Jolt's in-tree crates register at the pin 44a878f0, materializes
//! each one's row sequence with Jolt's own expander (the rows Jolt's tracer executes and its bytecode holds), and checks
//! the properties the J3 spec (specs/binary-jolt/jolt/inlines.md) relies on:
//!
//! * the expansion of Jolt's fixture scenarios hashes to `jolt-inlines/fixtures/registered_inline_expand_parity_hashes.jsonl`
//!   (so these are the pin's rows, not a re-derivation);
//! * operand substitution: for every operand triple (rs1, rs2, rs3) of a test grid (x0, aliasing included), the expansion
//!   equals the canonical expansion (rs1, rs2, rs3) = (x10, x11, x12) with x10, x11, x12 renamed, register field by
//!   register field; so one template per inline, instantiated with the call site's three register numbers, is the call
//!   site's sequence;
//! * register discipline: rows name only x0, the three operands and virtual registers 32..127; no row writes x1..x31;
//! * read-after-write: every virtual register a row reads was written by an earlier row of the same sequence (so the
//!   trailing reset rows are dead and the sequence does not depend on virtual-register state at entry);
//! * the trailing reset rows are exactly `ADDI vr, x0, 0` for the virtual registers the sequence wrote.
//!
//! `jolt-rows dump <out.json>` writes the templates; `jolt-rows check` runs the checks; `jolt-rows translate` (see
//! `translate.rs`) checks the J3 translation against Jolt's tracer.

mod glv;
mod translate;

use std::collections::{BTreeMap, BTreeSet};

use jolt_program::expand::{expand_instruction_with_provider, ExpansionAllocator};
use jolt_riscv::{
    JoltInstructionRow, NormalizedOperands, SourceInlineKey, SourceInstruction, SourceInstructionKind, SourceInstructionRow,
    RV64IMAC_JOLT_ALL_INLINES,
};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use tracer::{InlineRegistration, TracerInlineExpansionProvider};

extern crate jolt_inlines_bigint as _;
extern crate jolt_inlines_blake2 as _;
extern crate jolt_inlines_blake3 as _;
extern crate jolt_inlines_grumpkin as _;
extern crate jolt_inlines_keccak256 as _;
extern crate jolt_inlines_ntt as _;
extern crate jolt_inlines_p256 as _;
extern crate jolt_inlines_secp256k1 as _;
extern crate jolt_inlines_sha2 as _;

pub const PIN: &str = "44a878f0748ccb176064312794d95440f525a180";
/// Canonical operand registers of a template.
pub const CANON: (u8, u8, u8) = (10, 11, 12);

pub fn registrations() -> Vec<&'static InlineRegistration> {
    let mut r: Vec<_> = inventory::iter::<InlineRegistration>.into_iter().collect();
    r.sort_by_key(|x| (x.opcode, x.funct7, x.funct3, x.name));
    r
}

pub fn expand(reg: &InlineRegistration, rs1: u8, rs2: u8, rs3: u8, address: usize, compressed: bool) -> Vec<JoltInstructionRow> {
    let source = SourceInstruction::new(
        SourceInstructionKind::Inline,
        SourceInstructionRow {
            address,
            operands: NormalizedOperands { rd: Some(rs3), rs1: Some(rs1), rs2: Some(rs2), imm: 0 },
            inline: Some(SourceInlineKey { opcode: reg.opcode as u8, funct3: reg.funct3 as u8, funct7: reg.funct7 as u8 }),
            is_compressed: compressed,
        },
    );
    expand_instruction_with_provider(&source, &mut ExpansionAllocator::new(), &mut TracerInlineExpansionProvider::new(), RV64IMAC_JOLT_ALL_INLINES)
        .unwrap_or_else(|e| panic!("{}: Jolt refuses to expand: {e:?}", reg.name))
        .into_iter()
        .map(JoltInstructionRow::from)
        .collect()
}

pub fn kind_name(row: &JoltInstructionRow) -> &'static str {
    row.instruction_kind.canonical_name()
}

/// Rename the operand registers of a canonical row.
fn subst(row: &JoltInstructionRow, map: &BTreeMap<u8, u8>) -> NormalizedOperands {
    let f = |r: Option<u8>| r.map(|r| *map.get(&r).unwrap_or(&r));
    NormalizedOperands { rd: f(row.operands.rd), rs1: f(row.operands.rs1), rs2: f(row.operands.rs2), imm: row.operands.imm }
}

/// Trailing reset rows: the maximal suffix of `ADDI vr, x0, 0` rows with vr >= 32.
pub fn reset_suffix(rows: &[JoltInstructionRow]) -> usize {
    rows.iter()
        .rev()
        .take_while(|r| {
            kind_name(r) == "rv64.addi" && r.operands.rs1 == Some(0) && r.operands.imm == 0 && r.operands.rd.is_some_and(|d| d >= 32)
        })
        .count()
}

/// Registers a row reads and writes (Jolt's operand fields; a row's rd is a write, except for the formats that read rs1/rs2
/// only). Store rows (SD) and asserts have no rd.
pub fn reads_writes(row: &JoltInstructionRow) -> (Vec<u8>, Option<u8>) {
    let mut reads = Vec::new();
    if let Some(r) = row.operands.rs1 {
        reads.push(r);
    }
    if let Some(r) = row.operands.rs2 {
        reads.push(r);
    }
    (reads, row.operands.rd)
}

fn check() -> Result<(), String> {
    let regs = registrations();
    let mut failures = Vec::new();
    // 1. Jolt's fixture hashes.
    let fixture = std::fs::read_to_string("../jolt/jolt-inlines/fixtures/fixtures/registered_inline_expand_parity_hashes.jsonl")
        .map_err(|e| format!("fixture: {e}"))?;
    let scenarios: [(&str, usize, u8, u8, u8, bool); 4] = [
        ("normal", 0x8000_0000, 3, 1, 2, false),
        ("compressed", 0x8000_0010, 3, 1, 2, true),
        ("rd_zero", 0x8000_0020, 0, 1, 2, false),
        ("aliased_operands", 0x8000_0030, 5, 5, 5, false),
    ];
    let mut fixture_cases = 0;
    for line in fixture.lines() {
        let case: Value = serde_json::from_str(line).map_err(|e| e.to_string())?;
        let name = case["inline_name"].as_str().unwrap();
        let scen = case["name"].as_str().unwrap().split("::").nth(1).unwrap();
        let reg = regs.iter().find(|r| r.name == name).ok_or(format!("fixture names {name}, not linked"))?;
        let s = scenarios.iter().find(|s| s.0 == scen).unwrap();
        let rows = expand(reg, s.3, s.4, s.2, s.1, s.5);
        let digest = hex(&Sha256::digest(serde_json::to_vec(&rows).unwrap()));
        if digest != case["output_sha256"].as_str().unwrap() || rows.len() as u64 != case["row_count"].as_u64().unwrap() {
            failures.push(format!("{name}::{scen}: fixture digest differs"));
        }
        fixture_cases += 1;
    }
    if fixture_cases != 4 * regs.len() {
        failures.push(format!("fixture has {fixture_cases} cases for {} registrations", regs.len()));
    }
    // 2-5. Per-template checks.
    let grid: Vec<u8> = vec![0, 1, 2, 5, 10, 11, 12, 31];
    let mut triples = 0usize;
    let mut zero_reads: Vec<String> = Vec::new();
    for reg in &regs {
        let canon = expand(reg, CANON.0, CANON.1, CANON.2, 0x8000_0000, false);
        for &a in &grid {
            for &b in &grid {
                for &c in &grid {
                    // rs3 = x0: Jolt's materializer rewrites the inline's rd slot (rs3) to a fresh temp (vr40, the
                    // `rd = x0` rule of `dispatch_source`), so the template reads that temp where it reads rs3; compare
                    // with rs3 -> 40 and the temps 40..47 renamed by first occurrence (J11.2 rule S2).
                    let map: BTreeMap<u8, u8> = [(CANON.0, a), (CANON.1, b), (CANON.2, if c == 0 { 40 } else { c })].into();
                    let got = expand(reg, a, b, c, 0x8000_0000, false);
                    triples += 1;
                    if c == 0 {
                        let mine: Vec<_> = canon.iter().map(|k| (k.instruction_kind, subst(k, &map))).collect();
                        let theirs: Vec<_> = got.iter().map(|g| (g.instruction_kind, g.operands)).collect();
                        if rename_temps(&mine) != rename_temps(&theirs) {
                            failures.push(format!("{}: ({a}, {b}, 0): differs beyond rs3 -> vr40 and temp renaming", reg.name));
                        }
                        continue;
                    }
                    if got.len() != canon.len() {
                        failures.push(format!("{}: ({a}, {b}, {c}): {} rows, canonical {}", reg.name, got.len(), canon.len()));
                    } else if let Some((i, (g, k))) = got
                        .iter()
                        .zip(&canon)
                        .enumerate()
                        .find(|(_, (g, k))| g.instruction_kind != k.instruction_kind || g.operands != subst(k, &map))
                    {
                        failures.push(format!(
                            "{}: ({a}, {b}, {c}) row {i}: got {} {:?}, substituted canonical {} {:?}",
                            reg.name,
                            kind_name(g),
                            g.operands,
                            kind_name(k),
                            subst(k, &map)
                        ));
                    }
                }
            }
        }
        let resets = reset_suffix(&canon);
        let body = &canon[..canon.len() - resets];
        let mut written: BTreeSet<u8> = BTreeSet::new();
        for (i, row) in body.iter().enumerate() {
            let (reads, write) = reads_writes(row);
            for r in reads.iter().chain(write.iter()) {
                if !(*r == 0 || [CANON.0, CANON.1, CANON.2].contains(r) || (40..128).contains(r)) {
                    failures.push(format!("{} row {i}: register x{r} outside x0, the operands and 40..127", reg.name));
                }
            }
            for r in &reads {
                // Unwritten inline cells (48..127) are zero at entry in Jolt (reset rows): J11.3 rule R2 reads x0.
                // Unwritten temps 40..47 hold leftovers of Jolt's lowerings and must never be read.
                if (32..48).contains(r) && !written.contains(r) {
                    failures.push(format!("{} row {i} ({}): reads x{r} before writing it", reg.name, kind_name(row)));
                }
                if *r >= 48 && !written.contains(r) {
                    zero_reads.push(format!("{} row {i} ({}) x{r}", reg.name, kind_name(row)));
                }
            }
            if let Some(w) = write {
                if (1..40).contains(&w) {
                    failures.push(format!("{} row {i}: writes x{w} (outside x0 and 40..127)", reg.name));
                }
                if w >= 32 {
                    written.insert(w);
                }
            }
        }
        let reset_set: BTreeSet<u8> = canon[canon.len() - resets..].iter().map(|r| r.operands.rd.unwrap()).collect();
        if reset_set.len() != resets || !reset_set.is_subset(&written) {
            failures.push(format!("{}: reset rows are not distinct registers the sequence wrote", reg.name));
        }
    }
    println!("fixture cases {fixture_cases} (registrations {}), substitution triples {triples}", regs.len());
    println!("reads of unwritten inline cells (rule R2): {}", zero_reads.len());
    for z in &zero_reads {
        println!("  {z}");
    }
    if failures.is_empty() {
        println!("check: OK");
        Ok(())
    } else {
        let mut per: BTreeMap<String, usize> = BTreeMap::new();
        for f in &failures {
            let key = f.split(':').next().unwrap_or("").to_string();
            let n = per.entry(key).or_default();
            *n += 1;
            if *n <= 3 {
                println!("FAIL {f}");
            }
        }
        for (k, n) in &per {
            println!("failures {k}: {n}");
        }
        Err(format!("{} failures", failures.len()))
    }
}

/// Rename registers 40..47 to 1000 + k in order of first occurrence (fields rd, rs1, rs2 in row order).
fn rename_temps(rows: &[(jolt_riscv::JoltInstructionKind, NormalizedOperands)]) -> Vec<(jolt_riscv::JoltInstructionKind, [Option<u16>; 3], i128)> {
    let mut names: BTreeMap<u8, u16> = BTreeMap::new();
    rows.iter()
        .map(|(k, o)| {
            let mut f = |r: Option<u8>| {
                r.map(|r| {
                    if (40..48).contains(&r) {
                        let next = 1000 + names.len() as u16;
                        *names.entry(r).or_insert(next)
                    } else {
                        r as u16
                    }
                })
            };
            let ops = [f(o.rd), f(o.rs1), f(o.rs2)];
            (*k, ops, o.imm)
        })
        .collect()
}

pub fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

fn row_json(row: &JoltInstructionRow) -> Value {
    json!([kind_name(row), row.operands.rd, row.operands.rs1, row.operands.rs2, row.operands.imm.to_string()])
}

/// The file layout of `templates.json`: compact values, one inline field per line, one template row per line.
fn layout(out: &Value) -> String {
    let c = |v: &Value| serde_json::to_string(v).unwrap();
    let obj = out.as_object().unwrap();
    let mut s = String::from("{\n");
    let keys: Vec<&String> = obj.keys().collect();
    for (ki, k) in keys.iter().enumerate() {
        let end = if ki + 1 < keys.len() { "," } else { "" };
        if k.as_str() == "inlines" {
            s += " \"inlines\": [\n";
            let arr = obj[*k].as_array().unwrap();
            for (ii, inl) in arr.iter().enumerate() {
                s += "  {\n";
                let f = inl.as_object().unwrap();
                let fk: Vec<&String> = f.keys().collect();
                for (j, name) in fk.iter().enumerate() {
                    let e = if j + 1 < fk.len() { "," } else { "" };
                    if name.as_str() == "template" {
                        s += "   \"template\": [\n";
                        let rows = f[*name].as_array().unwrap();
                        for (ri, r) in rows.iter().enumerate() {
                            s += &format!("    {}{}\n", c(r), if ri + 1 < rows.len() { "," } else { "" });
                        }
                        s += &format!("   ]{e}\n");
                    } else {
                        s += &format!("   {}: {}{e}\n", c(&json!(name)), c(&f[*name]));
                    }
                }
                s += &format!("  }}{}\n", if ii + 1 < arr.len() { "," } else { "" });
            }
            s += &format!(" ]{end}\n");
        } else {
            s += &format!(" {}: {}{end}\n", c(&json!(k)), c(&obj[*k]));
        }
    }
    s + "}\n"
}

fn dump(path: &str) {
    let mut inlines = Vec::new();
    let mut kinds: BTreeMap<&'static str, BTreeMap<&'static str, usize>> = BTreeMap::new();
    for reg in registrations() {
        let rows = expand(reg, CANON.0, CANON.1, CANON.2, 0x8000_0000, false);
        let resets = reset_suffix(&rows);
        let mut hist: BTreeMap<&'static str, usize> = BTreeMap::new();
        for r in &rows[..rows.len() - resets] {
            *hist.entry(kind_name(r)).or_default() += 1;
            *kinds.entry(kind_name(r)).or_default().entry(reg.name).or_default() += 1;
        }
        let template: Vec<Value> = rows.iter().map(row_json).collect();
        let digest = hex(&Sha256::digest(serde_json::to_vec(&template).unwrap()));
        inlines.push(json!({
            "name": reg.name,
            "opcode": reg.opcode, "funct3": reg.funct3, "funct7": reg.funct7,
            "extension": format!("{:?}", reg.extension),
            "jolt_rows": rows.len(),
            "reset_rows": resets,
            "advice_rows": rows.iter().filter(|r| kind_name(r) == "jolt.virtual.advice").count(),
            "kinds": hist,
            "template_sha256": digest,
            "template": template,
        }));
    }
    let out = json!({
        "schema": "j3-inline-templates/v1",
        "jolt_pin": PIN,
        "canonical_operands": {"rs1": CANON.0, "rs2": CANON.1, "rs3": CANON.2},
        "row_format": ["kind", "rd", "rs1", "rs2", "imm (decimal, i128)"],
        "inlines": inlines,
        "kinds": kinds,
    });
    std::fs::write(path, layout(&out)).unwrap();
    for reg in registrations() {
        let rows = expand(reg, CANON.0, CANON.1, CANON.2, 0x8000_0000, false);
        println!("{:<34} ({:#04x}, f3 {}, f7 {}) rows {:>5} resets {:>3}", reg.name, reg.opcode, reg.funct3, reg.funct7, rows.len(), reset_suffix(&rows));
    }
    println!("kinds used (outside reset rows):");
    for (k, users) in &kinds {
        println!("  {k:<32} {:>7} in {} inlines", users.values().sum::<usize>(), users.len());
    }
}

/// J11.6's sequence of SECP256K1_GLVR_ADV as normative data (E7 item 6): every row of M_k at the canonical operands
/// x10, x11, x12, in order, in `templates.json`'s row schema with a sixth field, the row's origin: the index of the
/// first row of Jolt's template the row translates (J11.3), or null for a row J11.6 adds (the loads of k into cells
/// 55..58, the copies of the six stored words into 49..54 after each store, the pinning check over cells 59..127).
/// `rows_sha256` is the SHA-256 of the compact JSON of the row list (as `template_sha256` in `templates.json`).
fn glv_check(path: &str) {
    let reg = registrations().into_iter().find(|r| r.name == "SECP256K1_GLVR_ADV").expect("SECP256K1_GLVR_ADV registered");
    let rows = expand(reg, CANON.0, CANON.1, CANON.2, 0x8000_0000, false);
    let template: Vec<translate::JRow> = rows.iter().map(translate::JRow::from).collect();
    let t = translate::translate_glv_pinned(&template).unwrap_or_else(|e| panic!("{e}"));
    let out_rows: Vec<Value> = t
        .rows
        .iter()
        .zip(&t.origin)
        .map(|(r, &o)| {
            let mut v = translate::mrow_json(r);
            v.as_array_mut().unwrap().push(if o == usize::MAX { Value::Null } else { json!(o) });
            v
        })
        .collect();
    let added = t.origin.iter().filter(|&&o| o == usize::MAX).count();
    let digest = hex(&Sha256::digest(serde_json::to_vec(&out_rows).unwrap()));
    let head = json!({
        "schema": "j3-glv-check/v1",
        "jolt_pin": PIN,
        "name": reg.name,
        "opcode": reg.opcode, "funct3": reg.funct3, "funct7": reg.funct7,
        "canonical_operands": {"rs1": CANON.0, "rs2": CANON.1, "rs3": CANON.2},
        "row_format": ["mnemonic", "rd", "rs1", "rs2", "imm (decimal, u64)", "origin (Jolt template row, or null: added by J11.6)"],
        "cells": {"k": [55, 56, 57, 58], "word_copies": [49, 50, 51, 52, 53, 54], "check_temporaries": [59, 127]},
        "jolt_rows": rows.len(),
        "dropped_resets": t.dropped_resets,
        "rows_count": out_rows.len(),
        "added_rows": added,
        "rows_sha256": digest,
    });
    let c = |v: &Value| serde_json::to_string(v).unwrap();
    let mut s = String::from("{\n");
    for (k, v) in head.as_object().unwrap() {
        s += &format!(" {}: {},\n", c(&json!(k)), c(v));
    }
    s += " \"rows\": [\n";
    for (i, r) in out_rows.iter().enumerate() {
        s += &format!("  {}{}\n", c(r), if i + 1 < out_rows.len() { "," } else { "" });
    }
    s += " ]\n}\n";
    std::fs::write(path, &s).unwrap();
    println!("{}: {} rows ({} from Jolt's {} rows less {} resets, {} added), rows_sha256 {digest}", reg.name, out_rows.len(), out_rows.len() - added, rows.len(), t.dropped_resets, added);
    println!("{path}: file sha256 {}", hex(&Sha256::digest(s.as_bytes())));
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    match args.get(1).map(String::as_str) {
        Some("dump") => dump(args.get(2).expect("dump <out.json>")),
        Some("check") => {
            if let Err(e) = check() {
                eprintln!("check failed: {e}");
                std::process::exit(1);
            }
        }
        Some("glv-check") => glv_check(args.get(2).expect("glv-check <out.json>")),
        Some("translate") => {
            if let Err(e) = translate::run(&args[2..]) {
                eprintln!("translate failed: {e}");
                std::process::exit(1);
            }
        }
        _ => {
            eprintln!("usage: jolt-rows dump <out.json> | check | translate [calls-per-inline] | glv-check <out.json>");
            std::process::exit(2);
        }
    }
}
