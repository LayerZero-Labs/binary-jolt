//! Per-site template instantiation and pool placement (specs/binary-jolt/jolt/J9-program.md J9.2
//! "Instantiation and placement", normative: the table is a deterministic function of Π and the templates).
//!
//! Two passes, because w_f depends on R_pool (J9.1's width rule) while the rows' fetch coordinates and the marker
//! depend on w_pc = w_f + 1:
//! 1. [`classify`] walks the guest slots j < J_G in increasing order and decides each slot: a zero row (outside the
//!    text, straddling text_end, a phantom inline word (N9), not decoded at execution, a provider's non-live answer),
//!    a plain row, a one-row template, or a multi-row template whose m sequence rows take the next m pool indices
//!    from J_G upward (sequences in slot order, rows in template order);
//! 2. [`emit`] writes the 2^w_f rows with the final w_pc: substituted operands, biased memory immediates, SINK targets,
//!    pc4 chaining (entry → 2p_1 + 1, r_i → 2p_(i+1) + 1, r_m → 2j + len), `odd`, `last` and `halt_ok` as P4J states.

use super::compile::{guest, is_template_opcode, Guest, GuestCtx};
use super::sweep::{image_byte, Starts};
use super::wvec::{kflag, RowJ};
use crate::zkvm::jolt_eei::decode::{self, When};
use crate::zkvm::jolt_eei::image::Image;
use crate::zkvm::rom;
use crate::zkvm::prover::params::Refusal;
use crate::zkvm::prover::templates::{
    Exit, Imm, Provided, Reg, Site, Template, TemplateProvider, TemplateRow,
};

/// What a provider-less template instruction becomes (the builder's policy; the spec table needs every provider).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Unprovided {
    /// Refuse the program (the spec's behaviour: every template instruction has its provider, J3.2 item 2).
    Refuse,
    /// A non-live row (tests and stand-ins before A's and C's providers land; not the spec table).
    NonLive,
}

/// One guest slot after pass 1.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Slot {
    Zero,
    /// A plain RV64IMC instruction (compiled in pass 2).
    Plain {
        p: u16,
        next: u16,
    },
    /// A provider's template; `first_pool` is p_1 for a multi-row template (unused for one row).
    Template {
        site: Site,
        template: Template,
        first_pool: u64,
    },
}

/// The outcome of pass 1.
#[derive(Clone, Debug)]
pub struct Placement {
    pub j_g: u64,
    pub r_pool: u64,
    pub slots: Vec<Slot>,
    /// Slots made non-live by `Unprovided::NonLive` (0 under `Refuse`).
    pub unprovided: u64,
}

fn ask(providers: &[&dyn TemplateProvider], site: &Site) -> Result<Option<Provided>, Refusal> {
    let mut answer = None;
    for p in providers {
        match p.provide(site) {
            Provided::NotMine => {}
            other => {
                if answer.is_some() {
                    return Err(Refusal {
                        row: "J3.2",
                        why: format!(
                            "two providers answer for {:#010x} at {:#x} ({})",
                            site.word,
                            site.pc_a,
                            p.name()
                        ),
                    });
                }
                answer = Some(other);
            }
        }
    }
    Ok(answer)
}

/// Pass 1 over the guest slots of `image` (code_base = `RAM_START`, J_G = ⌈(text_end − code_base)/2⌉).
pub fn classify(
    image: &Image,
    starts: &Starts,
    code_base: u64,
    providers: &[&dyn TemplateProvider],
    unprovided: Unprovided,
) -> Result<Placement, Refusal> {
    let j_g = super::sweep::guest_slots(image.text_end);
    let half = |a: u64| u16::from_le_bytes([image_byte(image, a), image_byte(image, a + 1)]);
    let (mut slots, mut r_pool, mut skipped) = (Vec::with_capacity(j_g as usize), 0u64, 0u64);
    for j in 0..j_g {
        let pc_a = code_base + 2 * j;
        if pc_a < image.text_start || pc_a >= image.text_end {
            slots.push(Slot::Zero);
            continue;
        }
        let (p, next) = (half(pc_a), half(pc_a + 2));
        let len = if p & 3 == 3 { 4 } else { 2 };
        if pc_a + len > image.text_end {
            slots.push(Slot::Zero); // straddles text_end (J9.2)
            continue;
        }
        let Ok((word, len)) = decode::instruction(p, next, When::Execute) else {
            slots.push(Slot::Zero); // the tracer's Decode fault (J5.5)
            continue;
        };
        if (matches!(word & 0x7f, 0x0b | 0x2b) || matches!(word, 0x0010_0073 | jolt_riscv::JOLT_SUCCESS_WORD)) && !starts.is_start(pc_a) {
            slots.push(Slot::Zero); // a phantom inline word (N9)
            continue;
        }
        if !is_template_opcode(word) {
            slots.push(Slot::Plain { p, next });
            continue;
        }
        let site = Site {
            pc_a,
            len: len as u8,
            word,
        };
        match ask(providers, &site)? {
            Some(Provided::Template(template)) => {
                if template.rows.is_empty() {
                    return Err(Refusal {
                        row: "J3.2",
                        why: format!("an empty template at {pc_a:#x}"),
                    });
                }
                let m = template.rows.len() as u64 - 1;
                if m as usize > crate::zkvm::prover::MAX_SEQ {
                    return Err(Refusal {
                        row: "P4J.5",
                        why: format!("{m} rows after the entry at {pc_a:#x}"),
                    });
                }
                slots.push(Slot::Template {
                    site,
                    template,
                    first_pool: j_g + r_pool,
                });
                r_pool += m;
            }
            Some(Provided::NonLive(_)) => slots.push(Slot::Zero),
            Some(Provided::NotMine) => {
                return Err(Refusal {
                    row: "J3.2",
                    why: format!("a provider answered NotMine at {pc_a:#x}"),
                })
            }
            None => match unprovided {
                Unprovided::Refuse => {
                    return Err(Refusal {
                        row: "J3.2",
                        why: format!("no template provider for {word:#010x} at {pc_a:#x}"),
                    })
                }
                Unprovided::NonLive => {
                    skipped += 1;
                    slots.push(Slot::Zero);
                }
            },
        }
    }
    Ok(Placement {
        j_g,
        r_pool,
        slots,
        unprovided: skipped,
    })
}

fn reg(r: Reg, site: &Site) -> u8 {
    match r {
        Reg::Cell(c) => c,
        Reg::Rd => site.rd(),
        Reg::Rs1 => site.rs1(),
        Reg::Rs2 => site.rs2(),
        Reg::Rs3 => ((site.word >> 7) & 31) as u8,
    }
}

/// A template row at `site` with its operands substituted (J9.2): registers, the immediate (+ c_ram on a memory row,
/// J3.3), `target` = SINK on an assert row. pc4, `odd`, `last` and `halt_ok` are the caller's.
pub fn instantiate(t: &TemplateRow, site: &Site, ctx: &GuestCtx) -> RowJ {
    let mut row = t.row;
    row.ra1 = reg(t.ra1, site);
    row.ra2 = reg(t.ra2, site);
    row.wd = reg(t.wd, site);
    row.imm = match t.imm {
        Imm::Const(c) => c,
        Imm::Operand => rom::decode(site.word).imm,
        Imm::PcA => site.pc_a,
        Imm::PcANext => site.pc_a + site.len as u64,
    };
    if row.flags & kflag::MEM != 0 {
        row.imm = row.imm.wrapping_add(ctx.c_ram);
    }
    // A static control row's target is its static target's fetch coordinate (J9.2 "Targets", erratum E5 at spec
    // 11c570f04): the template carries the offset
    // in `imm` (as the RV64IMAC protocol's rows do), relocated by pc_A. Static targets occur only on rows at the guest slot (P4J: a
    // sequence row is non-control, a SINK branch or the exit JALR), whose PC is pc_A. E.g. A's EBREAK, `JAL x0, 0`,
    // targets its own slot (a corpus finding, vr40-classes).
    let static_control = row.flags & (kflag::JUMP | kflag::BR_EQ | kflag::BR_LT | kflag::BR_INV)
        != 0
        && row.flags & kflag::JALR == 0;
    row.target = if t.sink {
        ctx.marker()
    } else if static_control {
        ctx.coord(site.pc_a.wrapping_add(row.imm))
    } else {
        0
    };
    row
}

/// Pass 2: the 2^w_f rows at w_pc = w_f + 1.
pub fn emit(pl: &Placement, w_f: u32, ctx: &GuestCtx) -> Result<Vec<RowJ>, Refusal> {
    let mut rows = vec![RowJ::default(); 1usize << w_f];
    for (j, slot) in pl.slots.iter().enumerate() {
        let pc_a = ctx.code_base + 2 * j as u64;
        match slot {
            Slot::Zero => {}
            Slot::Plain { p, next } => match guest(*p, *next, pc_a, ctx) {
                Guest::Row(r) => rows[j] = r,
                Guest::Refused(why) => {
                    return Err(Refusal {
                        row: "J9.2",
                        why: format!("{pc_a:#x}: {why}"),
                    })
                }
                g => {
                    return Err(Refusal {
                        row: "J9.2",
                        why: format!(
                            "{pc_a:#x}: pass 1 classified a plain slot, pass 2 compiles {g:?}"
                        ),
                    })
                }
            },
            Slot::Template {
                site,
                template,
                first_pool,
            } => {
                let successor = ctx.coord(pc_a + site.len as u64);
                let m = template.rows.len() - 1;
                let mut entry = instantiate(&template.rows[0], site, ctx);
                entry.flags &= !(kflag::ODD | kflag::HALT_OK);
                if m == 0 {
                    // A one-row template is a single-row instruction (J9.2): halt_ok as J9.1.
                    entry.pc4 = successor;
                    entry.flags |= match site.word {
                        jolt_riscv::JOLT_SUCCESS_WORD => kflag::HALT_OK,
                        0x0010_0073 => kflag::EBREAK,
                        _ => 0,
                    };
                    rows[j] = entry;
                    continue;
                }
                entry.pc4 = (2 * first_pool + 1) as u32;
                rows[j] = entry;
                for i in 1..=m {
                    let p = (first_pool + i as u64 - 1) as usize;
                    let mut r = instantiate(&template.rows[i], site, ctx);
                    r.flags = (r.flags | kflag::LIVE | kflag::ODD | kflag::LAST) & !kflag::HALT_OK;
                    r.pc4 = if i < m {
                        (2 * (p as u64 + 1) + 1) as u32
                    } else {
                        successor
                    };
                    if i == m && template.exit == Exit::RegisterJump {
                        r.target = 0;
                    }
                    rows[p] = r;
                }
            }
        }
    }
    Ok(rows)
}
