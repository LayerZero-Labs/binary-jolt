//! Jolt's inline row sequences at the pin, interpreted: the semantics of the inline kinds this module has no native
//! implementation for (BIGINT256_MUL, the three grumpkin, seven P-256 and two NTT kinds), and an independent check
//! of the native ones (`tests.rs`).
//!
//! `templates-44a878f0.rows` is the output of a reference harness over Jolt's tracer at the pin (`--templates`): for
//! each of the 27 inlines the pin's
//! all-inlines registry links, the rows the tracer runs for a call with rs1 = x10, rs2 = x11, rs3 = x12
//! (`INLINE::inline_sequence`, the materialized expansion of `expand_instruction_with_provider` under
//! `RV64IMAC_JOLT_ALL_INLINES`), reset rows included. The tracer executes exactly these rows, with the call's
//! registers in place of x10, x11, x12 (every row names the operands only through them; J3 spec J11.2), its
//! runtime advice in the `VirtualAdvice` rows ([`super::advice`]), and its register file: the inline registers
//! vr48..vr127 are zero between instructions (the reset rows), the instruction temporaries vr40..vr47 hold whatever
//! the last expansion left. An rs3 field of x0 is renamed to vr40 (Jolt's rd = x0 rewrite), which shifts the
//! template's own instruction temporaries up by one (J11.2 rule S2). The row semantics are the tracer's
//! (`tracer/src/instruction/*.rs` `exec`).

use super::{InlineFault, InlineMemory, Invalid};
use std::sync::OnceLock;

const DATA: &str = include_str!("templates-44a878f0.rows");

/// The Jolt row kinds the 27 templates use.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Op {
    Add,
    Addi,
    Addiw,
    Addw,
    And,
    Andi,
    Andn,
    Ld,
    Lui,
    Mul,
    Mulhu,
    Mulw,
    Or,
    Sd,
    Sltu,
    Sub,
    Subw,
    Xor,
    Xori,
    Advice,
    AssertEq,
    AssertLte,
    LoadW,
    Muli,
    PextSigned,
    Rev8W,
    Rotri,
    Rotriw,
    Srai,
    Srli,
    Srliw,
    WindowMaskW,
    XorRot(u32),
    XorRotL1,
    XorRotW(u32),
    ZeroExtendWord,
}

impl Op {
    fn parse(name: &str) -> Option<Op> {
        Some(match name {
            "rv64.add" => Op::Add,
            "rv64.addi" => Op::Addi,
            "rv64.addiw" => Op::Addiw,
            "rv64.addw" => Op::Addw,
            "rv64.and" => Op::And,
            "rv64.andi" => Op::Andi,
            "rv64.andn" => Op::Andn,
            "rv64.ld" => Op::Ld,
            "rv64.lui" => Op::Lui,
            "rv64.mul" => Op::Mul,
            "rv64.mulhu" => Op::Mulhu,
            "rv64.mulw" => Op::Mulw,
            "rv64.or" => Op::Or,
            "rv64.sd" => Op::Sd,
            "rv64.sltu" => Op::Sltu,
            "rv64.sub" => Op::Sub,
            "rv64.subw" => Op::Subw,
            "rv64.xor" => Op::Xor,
            "rv64.xori" => Op::Xori,
            "jolt.virtual.advice" => Op::Advice,
            "jolt.virtual.assert_eq" => Op::AssertEq,
            "jolt.virtual.assert_lte" => Op::AssertLte,
            "jolt.virtual.loadw" => Op::LoadW,
            "jolt.virtual.muli" => Op::Muli,
            "jolt.virtual.pextsigned" => Op::PextSigned,
            "jolt.virtual.rev8_w" => Op::Rev8W,
            "jolt.virtual.rotri" => Op::Rotri,
            "jolt.virtual.rotriw" => Op::Rotriw,
            "jolt.virtual.srai" => Op::Srai,
            "jolt.virtual.srli" => Op::Srli,
            "jolt.virtual.srliw" => Op::Srliw,
            "jolt.virtual.windowmaskw" => Op::WindowMaskW,
            "jolt.virtual.xorrotl1" => Op::XorRotL1,
            "jolt.virtual.zero_extend_word" => Op::ZeroExtendWord,
            _ => {
                if let Some(n) = name.strip_prefix("jolt.virtual.xorrotw") {
                    Op::XorRotW(n.parse().ok()?)
                } else if let Some(n) = name.strip_prefix("jolt.virtual.xorrot") {
                    Op::XorRot(n.parse().ok()?)
                } else {
                    return None;
                }
            }
        })
    }
}

/// An absent register field.
pub const NONE: u8 = u8::MAX;

/// One row: kind, rd, rs1, rs2 (Jolt's register indices, [`NONE`] if absent) and the immediate's 64-bit pattern.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Row {
    pub op: Op,
    pub rd: u8,
    pub rs1: u8,
    pub rs2: u8,
    pub imm: u64,
}

/// One inline's template.
#[derive(Clone, Debug)]
pub struct Template {
    pub name: String,
    /// (opcode, funct3, funct7).
    pub key: (u32, u32, u32),
    pub rows: Vec<Row>,
}

impl Template {
    /// Rows that read runtime advice.
    pub fn advice_rows(&self) -> usize {
        self.rows.iter().filter(|r| r.op == Op::Advice).count()
    }
}

fn parse() -> Result<Vec<Template>, String> {
    let mut out: Vec<Template> = Vec::new();
    for (n, line) in DATA.lines().enumerate() {
        let bad = || format!("templates line {}: {line}", n + 1);
        if line.starts_with('#') || line.is_empty() {
            continue;
        }
        let f: Vec<&str> = line.split_whitespace().collect();
        if f[0] == "inline" {
            let hex = |s: &str| u32::from_str_radix(s.trim_start_matches("0x"), 16).map_err(|_| bad());
            if f.len() != 6 {
                return Err(bad());
            }
            out.push(Template {
                name: f[1].to_string(),
                key: (hex(f[2])?, f[3].parse().map_err(|_| bad())?, hex(f[4])?),
                rows: Vec::with_capacity(f[5].parse().map_err(|_| bad())?),
            });
            continue;
        }
        let reg = |s: &str| if s == "-" { Ok(NONE) } else { s.parse::<u8>().map_err(|_| bad()) };
        let imm: i128 = f.get(4).ok_or_else(bad)?.parse().map_err(|_| bad())?;
        let row = Row { op: Op::parse(f[0]).ok_or_else(bad)?, rd: reg(f[1])?, rs1: reg(f[2])?, rs2: reg(f[3])?, imm: imm as u64 };
        out.last_mut().ok_or_else(bad)?.rows.push(row);
    }
    for t in &out {
        if t.rows.len() != t.rows.capacity() {
            return Err(format!("{}: {} rows, header says {}", t.name, t.rows.len(), t.rows.capacity()));
        }
    }
    Ok(out)
}

/// The 27 templates, parsed once.
pub fn templates() -> &'static [Template] {
    static T: OnceLock<Vec<Template>> = OnceLock::new();
    T.get_or_init(|| parse().expect("the inline templates parse"))
}

/// The template of an inline word's key (opcode, funct3, funct7), if Jolt registers one.
pub fn find(word: u32) -> Option<&'static Template> {
    let key = (word & 0x7f, (word >> 12) & 7, word >> 25);
    templates().iter().find(|t| t.key == key)
}

/// `VirtualPextSigned` (virtual_pext_signed.rs): `x`'s bits at `y`'s set positions packed toward bit 0, then
/// sign-extended from the window's top bit.
fn pext_signed(x: u64, y: u64) -> u64 {
    let pc = y.count_ones();
    if pc == 0 {
        return 0;
    }
    let mut bits = y;
    let mut out = 0u64;
    let mut k = 0;
    while bits != 0 {
        out |= ((x >> bits.trailing_zeros()) & 1) << k;
        k += 1;
        bits &= bits - 1;
    }
    let sign = (x >> y.ilog2()) & 1;
    out + if sign == 1 { ((1u128 << 64) - (1u128 << pc)) as u64 } else { 0 }
}

fn sx32(v: u64) -> u64 {
    v as u32 as i32 as i64 as u64
}

/// The register file of one call: x10, x11, x12 are the call's operand values (no row writes them), x40 is the
/// instruction temporary vr40, x41..x48 temporaries the call must write before it reads them, x48..x127 the inline
/// registers (zero between instructions).
struct Regs {
    x: [u64; 129],
    written: u128,
}

impl Regs {
    fn read(&self, r: u8) -> Result<u64, InlineFault> {
        match r {
            0 | NONE => Ok(0),
            10..=12 | 40 | 48..=128 => Ok(self.x[r as usize]),
            41..=47 if self.written >> r & 1 == 1 => Ok(self.x[r as usize]),
            _ => Err(InlineFault::Invalid(Invalid::Unmodeled)),
        }
    }

    fn write(&mut self, r: u8, v: u64) -> Result<(), InlineFault> {
        match r {
            0 | NONE => Ok(()),
            40..=128 => {
                self.x[r as usize] = v;
                self.written |= 1 << r;
                Ok(())
            }
            _ => Err(InlineFault::Invalid(Invalid::Unmodeled)),
        }
    }
}

/// Runs the template `t` for the inline `word` with operand pointer values `ops` (rs3 = vr40 for an rs3 field of
/// x0), the instruction temporary `temp` (vr40, read and left as the rows leave it) and the runtime `advice`, on
/// `mem`. Rows run in order and store as they go: a fault aborts the call (the tracer panics), with the stores
/// before it done.
pub fn run(t: &Template, word: u32, ops: [u64; 3], temp: &mut u64, advice: &[u64], mem: &mut dyn InlineMemory) -> Result<(), InlineFault> {
    let shift = (word >> 7) & 31 == 0;
    let map = |r: u8| if shift && (40..=47).contains(&r) { r + 1 } else { r };
    let mut regs = Regs { x: [0; 129], written: 0 };
    regs.x[10..13].copy_from_slice(&ops);
    regs.x[40] = *temp;
    let mut advice = advice.iter();
    for row in &t.rows {
        let (rd, a, b) = (map(row.rd), regs.read(map(row.rs1))?, regs.read(map(row.rs2))?);
        let imm = row.imm;
        let v = match row.op {
            Op::Add => a.wrapping_add(b),
            Op::Addi => a.wrapping_add(imm),
            Op::Addiw => sx32(a.wrapping_add(imm)),
            Op::Addw => sx32(a.wrapping_add(b)),
            Op::And => a & b,
            Op::Andi => a & imm,
            Op::Andn => a & !b,
            Op::Lui => imm,
            Op::Mul => a.wrapping_mul(b),
            Op::Mulhu => ((a as u128 * b as u128) >> 64) as u64,
            Op::Mulw => sx32(a.wrapping_mul(b)),
            Op::Or => a | b,
            Op::Sltu => (a < b) as u64,
            Op::Sub => a.wrapping_sub(b),
            Op::Subw => sx32(a.wrapping_sub(b)),
            Op::Xor => a ^ b,
            Op::Xori => a ^ imm,
            Op::Muli => a.wrapping_mul(imm),
            Op::PextSigned => pext_signed(a, b),
            Op::Rev8W => (a as u32).swap_bytes() as u64 | ((((a >> 32) as u32).swap_bytes() as u64) << 32),
            Op::Rotri => a.rotate_right(imm.trailing_zeros()),
            Op::Rotriw => (a as u32).rotate_right(imm.trailing_zeros().min(32)) as u64,
            Op::Srai => ((a as i64).wrapping_shr(imm.trailing_zeros())) as u64,
            Op::Srli => a.wrapping_shr(imm.trailing_zeros()),
            Op::Srliw => sx32((a as u32).checked_shr(imm.trailing_zeros()).unwrap_or(0) as u64),
            Op::WindowMaskW => 0xFFFF_FFFFu64 << (32 * ((a.wrapping_add(imm) >> 2) & 1)),
            Op::XorRot(n) => (a ^ b).rotate_right(n),
            Op::XorRotL1 => a ^ b.rotate_left(1),
            Op::XorRotW(n) => ((a as u32) ^ (b as u32)).rotate_right(n) as u64,
            Op::ZeroExtendWord => a & 0xFFFF_FFFF,
            Op::Advice => *advice.next().ok_or(InlineFault::Invalid(Invalid::Unmodeled))?,
            Op::Ld | Op::LoadW => {
                let ea = a.wrapping_add(imm);
                if ea & if row.op == Op::Ld { 7 } else { 3 } != 0 {
                    return Err(InlineFault::Misaligned { address: ea });
                }
                mem.load(ea & !7)?
            }
            Op::Sd => {
                let ea = a.wrapping_add(imm);
                if ea & 7 != 0 {
                    return Err(InlineFault::Misaligned { address: ea });
                }
                mem.store(ea, b)?;
                continue;
            }
            Op::AssertEq => {
                if imm == 0 && a != b {
                    return Err(InlineFault::Invalid(Invalid::AssertionFailed));
                }
                continue;
            }
            Op::AssertLte => {
                if a > b {
                    return Err(InlineFault::Invalid(Invalid::AssertionFailed));
                }
                continue;
            }
        };
        regs.write(rd, v)?;
    }
    if advice.next().is_some() {
        return Err(InlineFault::Invalid(Invalid::Unmodeled));
    }
    *temp = regs.x[40];
    Ok(())
}
