//! The Jolt premises (specs/nullstar/jolt/J9-program.md J9.2: P1, P2′, P2J, P3J, P4J.1-5,
//! P5J, P_mem, P_T, P_noTrap, P_zero, P_entry; C's P-I1..P-I7 and P-X are checked on C's templates), fail
//! closed, in prover and verifier alike.
//!
//! Checked here, on every row: fit (every field within its width), P1, P2′, P2J (mop one-hot or 0, bits 13..15 clear),
//! P_mem, P_zero; guest rows `odd` = 0; pool rows live with `odd` = `last` = 1, `halt_ok` = 0, no LINK, `strap` or
//! `ebreak` (P4J.2, P4J.3); every row past the pool zero (P4J.4); every static control target even or the marker
//! (P3J, P4J.4); and P_entry ([`check_entry`]).
//! Per placement ([`check_placement`]): every slot's row against its class: P3J (a single-row instruction's pc4 is
//! pc_F + len or the marker, `halt_ok` as J9.1), P5J for plain rows (cells 0..31), P4J.1 (the entry: non-control or a
//! SINK branch, `halt_ok` = 0, pc4 = 2p_1 + 1), P4J.2 (the chain 2p_(i+1) + 1, the exit kinds), P4J.4 (every pool row
//! in exactly one sequence).
//! P5J for template instances (J3.1 per row class): A's (FENCE, SYSTEM, RV64A) name any cells, and only they name
//! 32..39; C's inline sequences (0x0B, 0x2B) name only x0 and cells 40..127 besides the site's operands, write no
//! operand except the static Keccak call's final result pointer, and read a cell in 40..127 only after an earlier row of the same instance wrote it; C's 0x5B templates
//! (J12's P-V) write only x0 or the instruction's rd and read only x0 or its register fields, per the word's format
//! (VirtualAssertEQ is B format: no rd). P_T and P_noTrap on every row ([`check`]).

use super::compile::GuestCtx;
use super::place::{Placement, Slot};
use super::sweep::Starts;
use super::wvec::{kflag, kmode, RowJ};
use super::TableJ;
use crate::zkvm::jolt_eei::layout::RAM_START;
use crate::zkvm::prover::params::Refusal;
use crate::zkvm::prover::templates::{Exit, Reg, Template};

fn refuse(row: &'static str, j: usize, why: &str) -> Refusal {
    Refusal {
        row,
        why: format!("row {j}: {why}"),
    }
}

fn is_static_control(r: &RowJ) -> bool {
    r.flags & (kflag::JUMP | kflag::BR_EQ | kflag::BR_LT | kflag::BR_INV) != 0
        && r.flags & kflag::JALR == 0
}

/// Every premise on every row of `table`; the first failure (the lowest row's) as a typed refusal naming the premise.
/// The rows of a large table are checked in parallel on a pool worker (`super::parallel`), the lowest failing row's
/// refusal returned all the same.
pub fn check(table: &TableJ) -> Result<(), Refusal> {
    use rayon::prelude::*;
    let w_pc = table.w_pc();
    let marker = 1u32 << w_pc;
    let (j_g, end) = (table.j_g as usize, (table.j_g + table.r_pool) as usize);
    let row = |j: usize, r: &RowJ| -> Result<(), Refusal> {
        if !r.fits(w_pc) {
            return Err(refuse("J9.1", j, "a field exceeds its width"));
        }
        if r.flags & kflag::LIVE == 0 {
            if *r != RowJ::default() {
                return Err(refuse("P_zero", j, "a non-live row with a nonzero field"));
            }
            if (j_g..end).contains(&j) {
                return Err(refuse("P4J.2", j, "a pool row that is not live"));
            }
            return Ok(());
        }
        if j >= end {
            return Err(refuse("P4J.4", j, "a live row past the pool"));
        }
        if r.flags & kflag::BR_EQ != 0 && r.flags & kflag::USE_IMM != 0 {
            return Err(refuse("P1", j, "br_eq and use_imm"));
        }
        if r.mode & (1 << kmode::TARGET) != 0 {
            return Err(refuse("P_T", j, "a row sets mode TARGET"));
        }
        if r.flags & kflag::STRAP != 0 {
            return Err(refuse("P_noTrap", j, "a row sets strap"));
        }
        if r.q_ld >> 7 != 0 {
            return Err(refuse(
                "J9.1",
                j,
                "q_ld bit 7 (the circuit reads 7 of q_ld's 8 columns, J4k's Router)",
            ));
        }
        if r.q_st >= 16 {
            return Err(refuse("P2′", j, "q_st >= 16"));
        }
        if r.mop.count_ones() > 1 || r.mop >> 13 != 0 {
            return Err(refuse("P2J", j, "mop not one-hot over the 13 operations"));
        }
        let mem = r.flags & kflag::MEM != 0;
        if mem != (r.flags & (kflag::LD | kflag::STORE) != 0) {
            return Err(refuse("P_mem", j, "mem != ld or store"));
        }
        // J6.3 P_mem (b) and (c): the instruction flags cover every RAM write the store Router makes
        // (q_st != 0) and every loaded value a register receives (mode LOAD) (security review D, V6).
        if (r.flags & kflag::STORE != 0) != (r.q_st != 0) {
            return Err(refuse("P_mem", j, "store != (q_st != 0)"));
        }
        if r.mode & (1 << kmode::LOAD) != 0 && r.flags & kflag::LD == 0 {
            return Err(refuse("P_mem", j, "mode LOAD without ld"));
        }
        if is_static_control(r) && r.target & 1 == 1 && r.target != marker {
            return Err(refuse("P4J.4", j, "an odd static target"));
        }
        if j < j_g {
            if r.flags & kflag::ODD != 0 {
                return Err(refuse("P3J", j, "a guest row with odd = 1"));
            }
        } else {
            let want = kflag::LIVE | kflag::ODD | kflag::LAST;
            if r.flags & want != want || r.flags & kflag::HALT_OK != 0 {
                return Err(refuse(
                    "P4J.2",
                    j,
                    "a pool row without odd = last = 1, halt_ok = 0",
                ));
            }
            if r.mode & (1 << kmode::LINK) != 0 || r.flags & (kflag::STRAP | kflag::EBREAK) != 0 {
                return Err(refuse(
                    "P4J.3",
                    j,
                    "a LINK, strap or ebreak row in a sequence",
                ));
            }
        }
        Ok(())
    };
    let rows = table.rows();
    let failure = if super::parallel(rows.len()) {
        rows.par_iter().enumerate().find_map_first(|(j, r)| row(j, r).err())
    } else {
        rows.iter().enumerate().find_map(|(j, r)| row(j, r).err())
    };
    match failure {
        Some(refusal) => Err(refusal),
        None => Ok(()),
    }
}

/// P_entry (J9.2): e_entry is even, in [text_start, text_end), an instruction start
/// of the sweep, and its slot is live.
pub fn check_entry(
    table: &TableJ,
    entry: u64,
    text_start: u64,
    text_end: u64,
    starts: &Starts,
) -> Result<(), Refusal> {
    let bad = |why: &str| {
        Err(Refusal {
            row: "P_entry",
            why: format!("e_entry {entry:#x}: {why}"),
        })
    };
    if entry & 1 == 1 {
        return bad("odd");
    }
    if entry < text_start || entry >= text_end {
        return bad("outside the text");
    }
    if !starts.is_start(entry) {
        return bad("not an instruction start of the sweep");
    }
    let j = ((entry - RAM_START) / 2) as usize;
    if table
        .rows()
        .get(j)
        .is_none_or(|r| r.flags & kflag::LIVE == 0)
    {
        return bad("its slot is not live");
    }
    Ok(())
}

fn is_control(r: &RowJ) -> bool {
    r.flags & (kflag::JUMP | kflag::JALR | kflag::BR_EQ | kflag::BR_LT | kflag::BR_INV) != 0
}

/// A SINK branch (J9.2): a conditional branch row, `jump` = `jalr` = 0, whose target is the marker.
fn is_sink_branch(r: &RowJ, marker: u32) -> bool {
    r.flags & (kflag::BR_EQ | kflag::BR_LT) != 0
        && r.flags & (kflag::JUMP | kflag::JALR) == 0
        && r.target == marker
}

/// The rows of `table` against the classes of `pl` (pass 1 of the builder): P3J, P5J (plain rows), P4J.1, P4J.2,
/// P4J.4.
pub fn check_placement(table: &TableJ, pl: &Placement, ctx: &GuestCtx) -> Result<(), Refusal> {
    let marker = ctx.marker();
    let rows = table.rows();
    let mut covered = vec![false; pl.r_pool as usize];
    for (j, slot) in pl.slots.iter().enumerate() {
        let r = &rows[j];
        let pc_a = ctx.code_base + 2 * j as u64;
        match slot {
            Slot::Zero => {
                if r.flags & kflag::LIVE != 0 {
                    return Err(refuse("P_zero", j, "a live row at a non-live slot"));
                }
            }
            Slot::Plain { p, .. } => {
                let len = if p & 3 == 3 { 4 } else { 2 };
                if r.pc4 != ctx.coord(pc_a + len) {
                    return Err(refuse(
                        "P3J",
                        j,
                        "a single-row instruction's pc4 is not pc_F + len",
                    ));
                }
                if r.ra1 > 31 || r.ra2 > 31 || r.wd > 31 {
                    return Err(refuse("P5J", j, "a plain row addresses a cell above 31"));
                }
                // rd and rs1 of a compressed parcel are its expansion's: the row's wd and ra1.
                if r.flags & (kflag::HALT_OK | kflag::EBREAK) != 0 {
                    return Err(refuse(
                        "P3J",
                        j,
                        "ordinary instruction marked as a halt",
                    ));
                }
            }
            Slot::Template {
                site,
                template,
                first_pool,
            } => {
                p5j_template(j, site.word, template)?;
                let m = template.rows.len() - 1;
                let successor = ctx.coord(pc_a + site.len as u64);
                if r.flags & kflag::LIVE == 0 {
                    return Err(refuse("P4J.1", j, "a template's entry is not live"));
                }
                if m == 0 {
                    let halt_marker = match site.word {
                        jolt_riscv::JOLT_SUCCESS_WORD => kflag::HALT_OK,
                        0x0010_0073 => kflag::EBREAK,
                        _ => 0,
                    };
                    if r.pc4 != successor || r.flags & (kflag::HALT_OK | kflag::EBREAK) != halt_marker {
                        return Err(refuse("P3J", j, "a one-row template's pc4 or halt_ok"));
                    }
                    continue;
                }
                if (is_control(r) && !is_sink_branch(r, marker)) || r.flags & (kflag::HALT_OK | kflag::EBREAK) != 0 {
                    return Err(refuse(
                        "P4J.1",
                        j,
                        "the entry is a control row or has halt_ok",
                    ));
                }
                if r.pc4 as u64 != 2 * first_pool + 1 {
                    return Err(refuse("P4J.1", j, "the entry's pc4 is not 2p_1 + 1"));
                }
                for i in 1..=m {
                    let p = first_pool + i as u64 - 1;
                    let q = &rows[p as usize];
                    let k = (p - pl.j_g) as usize;
                    if covered[k] {
                        return Err(refuse("P4J.4", p as usize, "a pool row in two sequences"));
                    }
                    covered[k] = true;
                    if i < m {
                        if (is_control(q) && !is_sink_branch(q, marker))
                            || q.pc4 as u64 != 2 * (p + 1) + 1
                        {
                            return Err(refuse(
                                "P4J.2",
                                p as usize,
                                "a sequence row breaks the pc4 chain",
                            ));
                        }
                        continue;
                    }
                    let exit_ok = match template.exit {
                        Exit::Sequential => {
                            (!is_control(q) || is_sink_branch(q, marker)) && q.pc4 == successor
                        }
                        Exit::RegisterJump => {
                            let want = kflag::JUMP | kflag::JALR | kflag::USE_IMM;
                            q.flags & want == want && q.imm == 0 && q.wd == 0 && q.pc4 == successor
                        }
                    };
                    if !exit_ok {
                        return Err(refuse(
                            "P4J.2",
                            p as usize,
                            "the last sequence row does not end by its exit kind",
                        ));
                    }
                }
            }
        }
    }
    if let Some(k) = covered.iter().position(|c| !c) {
        return Err(refuse(
            "P4J.4",
            pl.j_g as usize + k,
            "a pool row in no sequence",
        ));
    }
    Ok(())
}

/// The register fields of a 0x5B word, by kind (J12's table): (fields a row may read, fields a row may write).
/// AdviceL{B,H,W,D} rd: rd only (the lowering writes rd, then shifts it); VirtualRev8W rd, rs1: rd and rs1, writes rd;
/// VirtualAssertEQ rs1, rs2 (B format: w[11:7] are immediate bits, not a register): reads rs1, rs2, writes nothing;
/// VirtualHostIO and every other word: no field (review m1).
fn virt_fields(word: u32) -> (&'static [Reg], &'static [Reg]) {
    let (f3, f7) = ((word >> 12) & 7, word >> 25);
    match (f3, f7) {
        (0, 0..=3) => (&[Reg::Rd], &[Reg::Rd]),
        (0, 5) => (&[Reg::Rd, Reg::Rs1], &[Reg::Rd]),
        (1, _) => (&[Reg::Rs1, Reg::Rs2], &[]),
        _ => (&[], &[]),
    }
}

/// P5J for one template instance (J3.1): the cells its rows name, by the provider class of the site's opcode.
/// - A's (FENCE, SYSTEM, RV64A): any cell 0..127 (only they name 32..39; J8's lists are checked per kind).
/// - C's inline sequences (0x0B, 0x2B; J3.1 item 3, P-I5): x0, the site's operands (symbolic: the builder substitutes
///   them, S1) and cells 40..127; no write of an operand; a read of 40..127 only after an earlier row wrote the cell.
/// - C's guest-instruction templates (0x5B; J3.1 items 1 and 3, J12's premise P-V): a row writes only x0 or the
///   instruction's rd and reads only x0 or the instruction's register fields, per the word's format
///   ([`virt_fields`]: VirtualAssertEQ has no rd); no cell in 32..127. The fields may be named as concrete cells or
///   symbolically (Rd, Rs1, Rs2; never Rs3).
fn p5j_template(j: usize, word: u32, template: &Template) -> Result<(), Refusal> {
    let op = word & 0x7f;
    let inline = matches!(op, 0x0b | 0x2b);
    let virt = op == 0x5b;
    let (v_reads, v_writes) = virt_fields(word);
    let value = |f: Reg| match f {
        Reg::Rd => ((word >> 7) & 31) as u8,
        Reg::Rs1 => ((word >> 15) & 31) as u8,
        Reg::Rs2 => ((word >> 20) & 31) as u8,
        _ => u8::MAX,
    };
    let mut written = [false; 128];
    for (_row_index, t) in template.rows.iter().enumerate() {
        for (r, read) in [(t.ra1, true), (t.ra2, true), (t.wd, false)] {
            let allowed = if read { v_reads } else { v_writes };
            let c = match r {
                Reg::Cell(c) => c,
                // A symbolic operand: inline sequences never write one (P-I5); a 0x5B row names only its word's
                // fields, and writes only its rd (P-V).
                Reg::Rd | Reg::Rs1 | Reg::Rs2 | Reg::Rs3 => {
                    // The static Keccak ABI returns the checked output pointer in rd.
                    #[cfg(feature = "pcs-flock")]
                    if !read
                        && r == Reg::Rd
                        && super::super::keccak_shout::instruction(word)
                        && matches!(template.rows.len(), 30 | 55)
                        && _row_index + 1 == template.rows.len()
                        && t.row.mode == 1 << kmode::ADD
                        && t.ra1 == Reg::Cell(79)
                        && t.ra2 == Reg::Cell(0)
                        && t.imm == super::super::templates::Imm::Const(0)
                    {
                        continue;
                    }
                    if !read && inline {
                        return Err(refuse(
                            "P5J",
                            j,
                            "C's inline template writes a site operand",
                        ));
                    }
                    if virt && !allowed.contains(&r) {
                        return Err(refuse(
                            "P5J",
                            j,
                            if read {
                                "a 0x5B template reads an operand its word does not have"
                            } else {
                                "a 0x5B template writes an operand other than its word's rd"
                            },
                        ));
                    }
                    continue;
                }
            };
            if c > 127 {
                return Err(refuse("P5J", j, "a template names a cell above 127"));
            }
            if inline && c != 0 && c < 40 {
                return Err(refuse(
                    "P5J",
                    j,
                    "C's inline template names a cell in 1..39",
                ));
            }
            if inline && read && c >= 40 && !written[c as usize] {
                return Err(refuse(
                    "P5J",
                    j,
                    "C's template reads a cell in 40..127 before writing it",
                ));
            }
            if virt && c >= 32 {
                return Err(refuse("P5J", j, "a 0x5B template names a cell in 32..127"));
            }
            if virt && c != 0 && !allowed.iter().any(|&f| value(f) == c) {
                return Err(refuse(
                    "P5J",
                    j,
                    if read {
                        "a 0x5B template reads a register other than x0 or its word's register fields"
                    } else {
                        "a 0x5B template writes a register other than x0 or its word's rd"
                    },
                ));
            }
        }
        if let Reg::Cell(c) = t.wd {
            written[(c & 127) as usize] = true;
        }
    }
    Ok(())
}
