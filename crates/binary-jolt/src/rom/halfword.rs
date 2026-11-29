//! The RV64IMAC halfword table (docs/rv64imac-plan.md §2.3, §3.3, §10): one row per byte PC.
//!
//! Even row k compiles the parcel at byte k: a compressed parcel ([`super::rvc`], successor
//! k + 2) or a 32-bit instruction (it reads the next halfword, 0 past the image; successor k + 4).
//! An A instruction compiles to one row or to a micro-sequence whose other rows fill the odd rows
//! in PC order ([`super::atomic`]). An A instruction at 0xFFFC or 0xFFFE, whose successor is past
//! the image, compiles to its entry row alone with that successor: it traps or is unsatisfiable at
//! its own PC, as the instruction is.
//!
//! Image domain (§10, M-1): every even PC compiles, including the upper halves of 32-bit
//! instructions, so a 32-bit parcel that only decodes as A where a jump could land also takes odd
//! rows. An image whose A parcels need more than the 2^15 odd rows is outside the domain:
//! [`compile`] returns [`ImageError::OddRowsExhausted`] before allocating anything.
//!
//! [`check`] verifies premises P2-P5 of the compiled table, fail closed.
//!
//! The A mode (specs/binary-jolt/rv64imac.md C2, C8; both admitted): under [`AMode::Rv64a`] (A
//! mode 1, RV64A) the A parcels compile as above; under [`AMode::Illegal`] (A mode 0, RV64IMC) every
//! 32-bit parcel that is not M compiles to its one-cycle row, so an A word is the illegal row (cause 2)
//! with pc4 = pc + 4, the odd rows are all zero and every image of at most 2^14 words is in the domain.

use super::atomic::{self, AInst, VRES};
use super::{decode, flag, i_row, m_row, mode, rvc, AMode, MInst, MOp, RomRow, ROM_WORDS};

/// Rows of the halfword table: one per byte PC.
pub const ROWS: usize = 1 << 16;
/// Odd rows: the pool of sequence rows.
pub const ODD_ROWS: usize = ROWS / 2;
/// The longest micro-sequence (SC.W and SC.D).
pub const MAX_SEQUENCE: usize = 11;

/// Why an image has no halfword table.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ImageError {
    /// More than 2^14 words.
    TooLong { words: usize },
    /// The A parcels at even PCs need more odd rows than the table has (outside the image domain).
    OddRowsExhausted { needed: usize },
    /// A compiled row breaks the public-ROM lemma or P2-P5: a compiler defect, not an image property.
    Premise(String),
}

impl std::fmt::Display for ImageError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            ImageError::TooLong { words } => write!(f, "image of {words} words: at most 2^14"),
            ImageError::OddRowsExhausted { needed } => {
                write!(f, "the image's A parcels need {needed} odd ROM rows, more than the {ODD_ROWS} there are")
            }
            ImageError::Premise(e) => write!(f, "{e}"),
        }
    }
}

impl std::error::Error for ImageError {}

/// The 16-bit parcel at byte address `pc` of a 2^14-word image (0 past the image).
pub(crate) fn parcel(words: &[u32], pc: usize) -> u16 {
    words.get(pc / 4).map_or(0, |&w| (w >> (8 * (pc & 2))) as u16)
}

/// The 32-bit instruction starting at even byte PC `pc` (its upper half 0 past the image).
fn word_at(words: &[u32], pc: usize) -> u32 {
    parcel(words, pc) as u32 | (parcel(words, pc + 2) as u32) << 16
}

/// Length in bytes of the instruction whose first parcel is `p`.
fn parcel_len(p: u16) -> usize {
    if rvc::is_compressed(p) { 2 } else { 4 }
}

/// The A instruction a sequence starts for at even PC `pc`, if any: a 32-bit A parcel whose
/// successor is inside the image.
fn sequence_at(words: &[u32], pc: usize) -> Option<AInst> {
    let p = parcel(words, pc);
    (!rvc::is_compressed(p) && pc + 4 < ROWS).then(|| AInst::decode(word_at(words, pc))).flatten()
}

/// Even PCs whose 32-bit parcel decodes as A (an AMOSWAP row, a sequence entry or, at 0xFFFC and
/// 0xFFFE, an entry row alone), including parcels inside other instructions or data.
pub fn a_parcels(words: &[u32]) -> usize {
    (0..ROWS).step_by(2).filter(|&pc| !rvc::is_compressed(parcel(words, pc)) && AInst::decode(word_at(words, pc)).is_some()).count()
}

/// Odd rows the image's A parcels need (the sum over even PCs of each sequence's rows but the
/// entry). The image domain is `odd_rows_needed(words) <= ODD_ROWS`.
pub fn odd_rows_needed(words: &[u32]) -> usize {
    (0..ROWS).step_by(2).filter_map(|pc| sequence_at(words, pc)).map(|a| a.sequence().len() - 1).sum()
}

/// The image domain of A mode `a` (specs/binary-jolt/rv64imac.md C1): at most 2^14 words, and
/// under A mode 1 A parcels needing at most the 2^15 odd rows (`odd_rows_needed`). Every image of at
/// most 2^14 words is in A mode 0's domain. Prover and verifier evaluate it on the statement's image
/// before anything is proved (`Rom::halfword`, `Public::check`); outside it is a typed error.
pub fn check_domain(words: &[u32], a: AMode) -> Result<(), ImageError> {
    if words.len() > ROM_WORDS {
        return Err(ImageError::TooLong { words: words.len() });
    }
    let needed = if a == AMode::Rv64a { odd_rows_needed(words) } else { 0 };
    if needed > ODD_ROWS {
        return Err(ImageError::OddRowsExhausted { needed });
    }
    Ok(())
}

/// The table of a 2^14-word image under A mode `a`.
pub fn compile(words: &[u32], a: AMode) -> Result<Vec<RomRow>, ImageError> {
    debug_assert_eq!(words.len(), ROM_WORDS);
    check_domain(words, a)?;
    let mut rows = vec![RomRow::default(); ROWS];
    let mut slots = (1..ROWS as u32).step_by(2);
    for pc in (0..ROWS).step_by(2) {
        let p = parcel(words, pc);
        let next = (pc + parcel_len(p)) as u32;
        let at = pc as u32;
        if rvc::is_compressed(p) {
            // A reserved or F/D parcel compiles as the zero word: the illegal-instruction row.
            rows[pc] = i_row(&decode(rvc::expand_rvc(p).unwrap_or(0)), at, next, false);
            continue;
        }
        let raw = word_at(words, pc);
        if a == AMode::Illegal {
            // A mode 0: an A word is an illegal word (its one-cycle row, cause 2).
            rows[pc] = match MOp::decode(raw) {
                Some(op) => {
                    let d = decode(raw);
                    m_row(MInst { op, rd: d.rd, rs1: d.rs1, rs2: d.rs2 }, at)
                }
                None => i_row(&decode(raw), at, next, false),
            };
            continue;
        }
        if let Some(a) = sequence_at(words, pc) {
            let seq = a.sequence();
            let pcs: Vec<u32> = std::iter::once(at).chain(slots.by_ref().take(seq.len() - 1)).collect();
            assert_eq!(pcs.len(), seq.len(), "odd rows counted by odd_rows_needed");
            for (i, m) in seq.iter().enumerate() {
                rows[pcs[i] as usize] = m.row(pcs[i], pcs.get(i + 1).copied().unwrap_or(next));
            }
        } else if let Some(a) = AInst::decode(raw) {
            // At 0xFFFC/0xFFFE: the entry row alone (its access check, then the PC bound), writing
            // no virtual register.
            let mut entry = a.sequence()[0];
            if entry.rd >= 32 {
                entry.rd = 0;
            }
            rows[pc] = entry.row(at, next);
        } else if let Some(op) = MOp::decode(raw) {
            let d = decode(raw);
            rows[pc] = m_row(MInst { op, rd: d.rd, rs1: d.rs1, rs2: d.rs2 }, at);
        } else {
            rows[pc] = i_row(&decode(raw), at, next, false);
        }
    }
    Ok(rows)
}

/// Premises of the halfword table, fail closed: P2 for the M rows and P3-P5.
pub fn check(words: &[u32], rows: &[RomRow]) -> Result<(), String> {
    if rows.len() != ROWS {
        return Err(format!("halfword table has {} rows, not 2^16", rows.len()));
    }
    check_p2(words, rows)?;
    check_p3(words, rows)?;
    let member = check_p4(rows)?;
    check_p5(rows, &member)
}

/// P2 on the halfword table: every row's mop is one-hot over the 13 operations or 0; a 32-bit
/// parcel that decodes as M compiles to its M row ([`m_row`], pc4 = pc + 4); no other row is an M
/// row (odd rows included: sequences contain no M row).
pub fn check_p2(words: &[u32], rows: &[RomRow]) -> Result<(), String> {
    for (k, r) in rows.iter().enumerate() {
        if r.mop.count_ones() > 1 || r.mop >> 13 != 0 {
            return Err(format!("ROM row {k}: mop is not one-hot over 13 operations"));
        }
        let p = parcel(words, k);
        let m = (k % 2 == 0 && !rvc::is_compressed(p)).then(|| word_at(words, k)).and_then(|raw| {
            let d = decode(raw);
            MOp::decode(raw).map(|op| MInst { op, rd: d.rd, rs1: d.rs1, rs2: d.rs2 })
        });
        match m {
            Some(m) if *r != m_row(m, k as u32) => return Err(format!("ROM row {k}: an M parcel must compile to its M row")),
            None if r.mop != 0 || r.m.is_some() => return Err(format!("ROM row {k}: an M row without an M parcel")),
            _ => {}
        }
    }
    Ok(())
}

/// P3: on every guest (even) row, pc4 = pc + len, where len is the length of the parcel there,
/// unless pc4 is odd (a sequence entry: a 32-bit instruction whose sequence ends at pc + 4, P4);
/// every static control target is even (the target of every row whose control flags can select it:
/// JUMP, BR_EQ, BR_LT or BR_INV, the circuit's ctl = jump ⊕ br_inv ⊕ br_eq·eq ⊕ br_lt·lt, unless
/// JALR); no row sets `tmis`. With Next and the boundary pc(0) = 0
/// this gives pc[0] = 0 on every cycle outside a sequence.
pub fn check_p3(words: &[u32], rows: &[RomRow]) -> Result<(), String> {
    for pc in (0..rows.len()).step_by(2) {
        let r = &rows[pc];
        let len = parcel_len(parcel(words, pc));
        if r.pc4 & 1 == 0 && r.pc4 as usize != pc + len {
            return Err(format!("P3: ROM row {pc}: pc4 {:#x} is not pc + {len}", r.pc4));
        }
        if r.pc4 & 1 == 1 && len != 4 {
            return Err(format!("P3: ROM row {pc}: a compressed parcel enters a sequence"));
        }
        let control = r.has(flag::JUMP) || r.has(flag::BR_EQ) || r.has(flag::BR_LT) || r.has(flag::BR_INV);
        if control && !r.has(flag::JALR) && r.target & 1 != 0 {
            return Err(format!("P3: ROM row {pc}: odd control target {:#x}", r.target));
        }
    }
    if let Some(k) = rows.iter().position(|r| r.has(flag::TMIS)) {
        return Err(format!("P3: ROM row {k} sets tmis (no target is misaligned with IALIGN = 16)"));
    }
    Ok(())
}

const MASKS: u32 = flag::M1 | flag::M2 | flag::M3;

/// Width in bytes of the access a memory row's alignment masks check, if they are one of the
/// four natural sets (none, M1, M1|M2, M1|M2|M3).
fn access_bytes(r: &RomRow) -> Option<u32> {
    match r.flags & MASKS {
        0 => Some(1),
        m if m == flag::M1 => Some(2),
        m if m == flag::M1 | flag::M2 => Some(4),
        m if m == MASKS => Some(8),
        _ => None,
    }
}

/// Whether every Router kind a memory row selects has width `bytes` (at most one load and one
/// store kind).
fn kinds_have_width(r: &RomRow, bytes: u32) -> bool {
    const LOAD: [u32; 7] = [1, 2, 4, 8, 1, 2, 4];
    const STORE: [u32; 4] = [1, 2, 4, 8];
    let ok = |q: u8, widths: &[u32]| q.count_ones() <= 1 && (q == 0 || widths[q.trailing_zeros() as usize] == bytes);
    ok(r.q_ld, &LOAD) && ok(r.q_st, &STORE)
}

/// Whether a row computes `wd = ra1 <op> imm` with the adder's or the OR unit's immediate form.
fn imm_row(r: &RomRow, m: u32) -> bool {
    r.mode == 1 << m && r.has(flag::USE_IMM) && !r.has(flag::SUB) && !r.has(flag::BR_EQ)
}

/// P4 (sequences): an even row with an odd pc4 is a sequence entry, a live memory row whose
/// alignment masks are a natural set, and whose successor entry + 4 is inside the image; following
/// pc4 through odd rows, the sequence ends at entry + 4 within [`MAX_SEQUENCE`] rows; no odd row is
/// in two sequences and an odd row in none is all-zero. No row of a sequence is a control, link,
/// AUIPC, trap (ECALL, EBREAK, illegal) or M row; every memory row reads the entry's base register
/// (which no earlier row of the sequence writes) with offset 0, adds (no `sub`, no `br_eq`) and has
/// the entry's mask set and Router kinds of that width; only the last row may write a guest
/// register. So every access of a sequence is the entry's (checked) access and traps happen only
/// at the entry.
///
/// Virtual registers: every register field of a sequence row is below 64; a sequence reads
/// x32..x62 only after writing them (they carry nothing from one instruction to the next); x63, the
/// reservation, is written at most once per sequence, only after a 4- or 8-byte entry, and only as
/// `ORI x63, base, 7` after an entry without `store` (LR of either width: the tag of the aligned
/// 8-byte granule of its address) or as `ADDI x63, x0, 0` after an entry with `store` (SC, AMO). So
/// x63 is 0 or the granule tag of the last LR's address at every instruction boundary.
///
/// Returns the sequence rows (entries included).
pub fn check_p4(rows: &[RomRow]) -> Result<Vec<bool>, String> {
    let mut member = vec![false; rows.len()];
    for entry in (0..rows.len()).step_by(2) {
        let e = &rows[entry];
        if e.pc4 & 1 == 0 {
            continue;
        }
        let bytes = access_bytes(e).filter(|_| e.has(flag::LIVE) && e.has(flag::MEM));
        let Some(bytes) = bytes else {
            return Err(format!("P4: sequence entry {entry} is not a live memory row with natural masks"));
        };
        if entry + 4 >= ROWS {
            return Err(format!("P4: sequence entry {entry} continues past the image"));
        }
        let mut chain = vec![entry];
        let mut at = e.pc4 as usize;
        while at & 1 == 1 {
            if at >= rows.len() || member[at] || chain.contains(&at) {
                return Err(format!("P4: sequence from {entry} reaches row {at} twice or outside the table"));
            }
            chain.push(at);
            if chain.len() > MAX_SEQUENCE {
                return Err(format!("P4: sequence from {entry} is longer than {MAX_SEQUENCE} rows"));
            }
            at = rows[at].pc4 as usize;
        }
        if at != entry + 4 {
            return Err(format!("P4: sequence from {entry} continues at {at:#x}, not entry + 4"));
        }
        let base = e.ra1;
        let last_mem = chain.iter().rposition(|&k| rows[k].has(flag::MEM)).unwrap_or(0);
        let (mut defined, mut vres_writes) = (0u64, 0);
        for (i, &k) in chain.iter().enumerate() {
            let r = &rows[k];
            // Bound the register fields here (P5 runs after P4): the virtual-register set below
            // is a 32-bit window over x32..x63.
            if r.ra1 >= 64 || r.ra2 >= 64 || r.wd >= 64 {
                return Err(format!("P4: row {k} of the sequence from {entry} addresses a register outside x0..x63"));
            }
            let control = flag::STRAP | flag::EBREAK | flag::JUMP | flag::JALR | flag::BR_EQ | flag::BR_LT | flag::BR_INV | flag::TMIS;
            let link = r.mode & ((1 << mode::LINK) | (1 << mode::TARGET)) != 0;
            if !r.has(flag::LIVE) || !r.has(flag::LAST) || r.flags & control != 0 || link {
                return Err(format!("P4: row {k} of the sequence from {entry} is not a plain live row"));
            }
            if r.mop != 0 || r.m.is_some() {
                return Err(format!("P4: row {k} of the sequence from {entry} is an M row"));
            }
            if r.has(flag::MEM) {
                let same = r.ra1 == base && r.has(flag::USE_IMM) && r.imm == 0 && !r.has(flag::SUB) && r.flags & MASKS == e.flags & MASKS;
                if !same || !kinds_have_width(r, bytes) {
                    return Err(format!("P4: row {k} of the sequence from {entry} accesses memory other than the entry's word"));
                }
            } else if r.q_ld != 0 || r.q_st != 0 || r.has(flag::STORE) {
                return Err(format!("P4: row {k} of the sequence from {entry} selects a memory kind without an access"));
            }
            if i < last_mem && base != 0 && r.wd == base {
                return Err(format!("P4: row {k} of the sequence from {entry} writes the base register"));
            }
            if i + 1 < chain.len() && r.wd != 0 && r.wd < 32 {
                return Err(format!("P4: row {k} of the sequence from {entry} writes a guest register before the last row"));
            }
            for ra in [r.ra1, r.ra2] {
                if (32..VRES).contains(&ra) && defined >> (ra - 32) & 1 == 0 {
                    return Err(format!("P4: row {k} of the sequence from {entry} reads x{ra} before the sequence writes it"));
                }
            }
            if r.wd == VRES {
                // Only 4- and 8-byte entries (LR, SC, the AMOs) touch the reservation: a 1- or
                // 2-byte entry (an address aligned only to its width) could otherwise reserve a
                // granule no LR reserved.
                let wide = bytes == 4 || bytes == 8;
                let lr_tag = wide && !e.has(flag::STORE) && imm_row(r, mode::OR) && r.ra1 == base && r.imm == atomic::TAG as u64;
                let clear = wide && e.has(flag::STORE) && imm_row(r, mode::ADD) && r.ra1 == 0 && r.imm == 0;
                vres_writes += 1;
                if !(lr_tag || clear) || vres_writes > 1 {
                    return Err(format!("P4: row {k} of the sequence from {entry} writes the reservation other than as LR or SC"));
                }
            } else if r.wd >= 32 {
                defined |= 1 << (r.wd - 32);
            }
        }
        for &k in &chain {
            member[k] = true;
        }
    }
    let zero = RomRow::default();
    if let Some(k) = (1..rows.len()).step_by(2).find(|&k| !member[k] && rows[k] != zero) {
        return Err(format!("P4: odd row {k} is neither zero nor in a sequence"));
    }
    Ok(member)
}

/// P5 (register isolation): rows outside the sequences address only x0..x31; sequence rows
/// address x0..x63 (6-bit fields).
pub fn check_p5(rows: &[RomRow], member: &[bool]) -> Result<(), String> {
    for (k, r) in rows.iter().enumerate() {
        let limit = if member[k] { 64 } else { 32 };
        if r.ra1 >= limit || r.ra2 >= limit || r.wd >= limit {
            return Err(format!("P5: ROM row {k} addresses a register outside x0..x{}", limit - 1));
        }
    }
    Ok(())
}
