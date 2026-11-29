//! Honest test fixtures: non-repetitive random RV64I programs, their executions and witnesses
//! (the RV64IMAC protocol: the halfword table and the RV64IMAC executor).
//!
//! A program is a random loop body (ALU ops in 64- and 32-bit forms, immediates, register and
//! immediate shifts, aligned loads/stores of every width into a walking buffer, LUI), iterated so
//! the run ends at EBREAK a few cycles before T and then holds. Data changes on every iteration.

use crate::circuit::Circuit;
use crate::columns::{ColumnMap, GLayout};
use crate::exec::{self, inputs::TraceInputs, Config, Init, Trace};
use crate::mtable::{self, MTable};
use crate::mtable_pair::{self, PairTable};
use crate::protocol::TestRng;
use crate::rom::{enc::*, MOp, Rom};
use crate::witness::{self, Planes};

pub struct Fixture {
    pub n: usize,
    pub words: Vec<u32>,
    pub rom: Rom,
    pub trace: Trace,
    /// The trace values the stages read beside the planes (`TraceColumns::new` of the trace).
    pub columns: crate::exec::TraceColumns,
    pub circuit: Circuit,
    pub planes: Planes,
    pub map: ColumnMap,
    /// the M extension: the M table (2^l rows, none for l = `mtable::NO_TABLE`), its circuit (specialized to
    /// the image's op set), map and planes.
    pub l: usize,
    pub mcircuit: Circuit,
    pub mmap: ColumnMap,
    pub mt: MTable,
    pub mplanes: Planes,
    /// Design C (bitz.md M16): the pair table (2^lp slots, none for lp = `mtable::NO_TABLE`) and its
    /// planes (P.T).
    pub lp: usize,
    pub pt: PairTable,
    pub pplanes: Planes,
}

/// Registers used by the generator: x5 loop counter, x6 buffer pointer, x7..x31 data.
const DATA: std::ops::RangeInclusive<u32> = 7..=31;

fn reg(rng: &mut TestRng) -> u32 {
    let span = DATA.end() - DATA.start() + 1;
    DATA.start() + (rng.next_u64() % span as u64) as u32
}

/// One random body instruction; with probability `m_per_16`/16 an RV64M instruction from `ops`.
fn random_instr(rng: &mut TestRng, m_per_16: u64, ops: &[MOp]) -> u32 {
    let (rd, rs1, rs2) = (reg(rng), reg(rng), reg(rng));
    if m_per_16 > 0 && rng.next_u64() % 16 < m_per_16 {
        let op = ops[(rng.next_u64() % ops.len() as u64) as usize];
        // Mostly real destinations, sometimes x0.
        let rd = if rng.next_u64() % 8 == 0 { 0 } else { rd };
        return mword(op, rd, rs1, rs2);
    }
    let imm = (rng.next_u64() % 4096) as i32 - 2048;
    let off = 8 * (rng.next_u64() % 32) as i32; // aligned for every width
    match rng.next_u64() % 12 {
        0 | 1 => {
            // R-type: ADD SUB SLL SLT SLTU XOR SRL SRA OR AND
            let (f3, upper) = [(0, 0), (0, 0x20), (1, 0), (2, 0), (3, 0), (4, 0), (5, 0), (5, 0x20), (6, 0), (7, 0)]
                [(rng.next_u64() % 10) as usize];
            rword(f3, upper, false, rd, rs1, rs2)
        }
        2 => {
            // W forms: ADDW SUBW SLLW SRLW SRAW
            let (f3, upper) = [(0, 0), (0, 0x20), (1, 0), (5, 0), (5, 0x20)][(rng.next_u64() % 5) as usize];
            rword(f3, upper, true, rd, rs1, rs2)
        }
        3 | 4 => {
            // ADDI SLTI SLTIU XORI ORI ANDI
            let f3 = [0, 2, 3, 4, 6, 7][(rng.next_u64() % 6) as usize];
            iword(0x13, f3, imm, rd, rs1)
        }
        5 => {
            // SLLI SRLI SRAI (6-bit amounts) and ADDIW SLLIW SRLIW SRAIW
            let sh = (rng.next_u64() % 64) as i32;
            let shw = (rng.next_u64() % 32) as i32;
            match rng.next_u64() % 7 {
                0 => iword(0x13, 1, sh, rd, rs1),
                1 => iword(0x13, 5, sh, rd, rs1),
                2 => iword(0x13, 5, sh | 0x400, rd, rs1),
                3 => iword(0x1b, 0, imm, rd, rs1),
                4 => iword(0x1b, 1, shw, rd, rs1),
                5 => iword(0x1b, 5, shw, rd, rs1),
                _ => iword(0x1b, 5, shw | 0x400, rd, rs1),
            }
        }
        6 | 7 => {
            // Loads: LB LH LW LD LBU LHU LWU from the buffer
            let f3 = [0, 1, 2, 3, 4, 5, 6][(rng.next_u64() % 7) as usize];
            iword(0x03, f3, off, rd, 6)
        }
        8 | 9 => {
            // Stores: SB SH SW SD into the buffer
            let f3 = (rng.next_u64() % 4) as u32;
            sword(f3, off, 6, rs2)
        }
        10 => lui(rd, (rng.next_u64() & 0xfffff) as u32),
        _ => {
            // Data-dependent forward skip over one instruction (BEQ/BNE/BLT/BGE/BLTU/BGEU).
            let f3 = [0, 1, 4, 5, 6, 7][(rng.next_u64() % 6) as usize];
            bword(f3, 8, rs1, rs2)
        }
    }
}

/// A random program whose execution takes about `target` cycles and ends with EBREAK.
pub fn random_program(seed: u64, target: usize) -> Vec<u32> {
    random_program_m(seed, target, 0)
}

/// [`random_program`] with RV64M instructions in the loop body (`m_per_16`/16 of them).
pub fn random_program_m(seed: u64, target: usize, m_per_16: u64) -> Vec<u32> {
    random_program_ops(seed, target, m_per_16, &MOp::ALL)
}

/// [`random_program_m`] with the M instructions drawn from `ops` only.
pub fn random_program_ops(seed: u64, target: usize, m_per_16: u64, ops: &[MOp]) -> Vec<u32> {
    random_program_pairs(seed, target, m_per_16, ops, 0)
}

/// [`random_program_ops`] whose body also holds MUL/MULHU pairs on equal operands (bignum's pattern, design C):
/// with probability `pairs_per_16`/16 a body slot is `MUL rd, rs1, rs2; MULHU rd′, rs1, rs2` (rd ∉ {rs1, rs2}).
/// `pairs_per_16 = 0` is [`random_program_ops`] exactly (no extra draws).
pub fn random_program_pairs(seed: u64, target: usize, m_per_16: u64, ops: &[MOp], pairs_per_16: u64) -> Vec<u32> {
    let mut rng = TestRng(seed | 1);
    let body_len = 24 + (rng.next_u64() % 40) as usize;
    let mut w = Vec::new();
    // Seed the data registers with distinct values.
    for r in DATA {
        w.push(lui(r, (rng.next_u64() & 0xfffff) as u32));
        w.push(addi(r, r, (rng.next_u64() % 2048) as i32));
    }
    // Buffer at byte 0x40000 (RAM word 32768), well inside the 2^20-word bound.
    w.push(lui(6, 0x40));
    let prologue = w.len() + 3;
    // Each iteration runs at most body_len + 4 instructions (skips only shorten it).
    let iters = target.saturating_sub(prologue + 8) / (body_len + 4);
    let iters = iters.max(1) as u32;
    let lo = ((iters & 0xfff) as i32) << 20 >> 20;
    let hi = iters.wrapping_sub(lo as u32) >> 12;
    w.push(lui(5, hi));
    w.push(addi(5, 5, lo));
    let top = w.len() as i32;
    let mut body = Vec::with_capacity(body_len);
    while body.len() < body_len {
        if pairs_per_16 > 0 && rng.next_u64() % 16 < pairs_per_16 {
            let (rs1, rs2) = (reg(&mut rng), reg(&mut rng));
            let mut rd = reg(&mut rng);
            while rd == rs1 || rd == rs2 {
                rd = reg(&mut rng);
            }
            let rd2 = reg(&mut rng);
            body.push(mword(MOp::Mul, rd, rs1, rs2));
            body.push(mword(MOp::Mulhu, rd2, rs1, rs2));
            continue;
        }
        let ins = random_instr(&mut rng, m_per_16, ops);
        body.push(ins);
        if ins & 0x7f == 0x63 {
            body.push(addi(reg(&mut rng), reg(&mut rng), (rng.next_u64() % 64) as i32));
        }
    }
    w.extend(body);
    // Walk the buffer (wrap within 64 KiB) and loop.
    w.push(addi(6, 6, 8));
    w.push(lui(31, 0x40));
    w.push(addi(5, 5, -1));
    let here = w.len() as i32;
    w.push(bword(1, 4 * (top - here), 5, 0));
    w.push(rword(4, 0, false, 10, 7, 8));
    w.push(EBREAK);
    w
}

/// `words` with one dead-code word of every operation of `ops` appended (after the final EBREAK,
/// never executed): the image's op set grows by `ops`, its execution is unchanged.
pub fn with_dead_code(mut words: Vec<u32>, ops: &[MOp]) -> Vec<u32> {
    assert_eq!(words.last(), Some(&EBREAK));
    words.extend(ops.iter().map(|&op| mword(op, 7, 5, 6)));
    words
}

/// The `MOp`s of an op-set mask (`mop` bit order).
pub fn ops_of(mask: u16) -> Vec<MOp> {
    MOp::MOP_ORDER.iter().enumerate().filter(|&(f, _)| mask >> f & 1 == 1).map(|(_, &op)| op).collect()
}

/// Execute a random RV64I program for T = 2^n cycles and build the witness.
pub fn fixture(n: usize, seed: u64) -> Fixture {
    let t = 1usize << n;
    // Loops run at most body_len + 4 cycles per iteration; aim below T to leave halted cycles.
    fixture_words(n, random_program(seed, t - t / 8 - 4))
}

/// A random RV64IM program (about a quarter of the body M instructions).
pub fn fixture_m(n: usize, seed: u64) -> Fixture {
    let t = 1usize << n;
    fixture_words(n, random_program_m(seed, t - t / 8 - 4, 4))
}

/// The fixture of a program image (ℓ: the prover's choice, `mtable::choose_l`).
pub fn fixture_words(n: usize, words: Vec<u32>) -> Fixture {
    fixture_words_l(n, words, None)
}

/// [`fixture_m`] with an M table of exactly 2^l rows.
pub fn fixture_m_l(n: usize, seed: u64, l: usize) -> Fixture {
    let t = 1usize << n;
    fixture_words_l(n, random_program_m(seed, t - t / 8 - 4, 4), Some(l))
}

/// The fixture of a program image with ℓ given (`Some`, at least the M-cycle count) or chosen.
pub fn fixture_words_l(n: usize, words: Vec<u32>, l: Option<usize>) -> Fixture {
    fixture_words_pairs(n, words, l, None)
}

/// The fixture with ℓ and ℓ′ given or chosen (design C): `lp = Some(ℓ′)` forces a pair table of 2^ℓ′
/// slots (`Some(NO_TABLE)`: none), `None` lets the prover choose (`mtable_pair::choose_lp`).
pub fn fixture_words_pairs(n: usize, words: Vec<u32>, l: Option<usize>, lp: Option<usize>) -> Fixture {
    let rom = Rom::rv64imc(&words).expect("an image of at most 2^14 words");
    let init = Init::eei(&[0; 128], &[0; 128], &[]).expect("init");
    Fixture { words, ..fixture_rom(n, rom, &init, l, lp) }
}

/// The fixture of a table (either A mode) run from `init` for T = 2^n cycles, with ℓ and ℓ′ given or
/// chosen as in [`fixture_words_pairs`] (`words` is the table's 2^14-word image).
pub fn fixture_rom(n: usize, rom: Rom, init: &Init, l: Option<usize>, lp: Option<usize>) -> Fixture {
    let t = 1usize << n;
    let words = rom.words().to_vec();
    let sp = crate::timing::span("fixture.exec");
    let trace = exec::run_with(&rom, t, init, Config::default()).expect("satisfiable");
    drop(sp);
    let circuit = Circuit::ram20();
    let count = mtable::m_cycles(&trace, &rom).len();
    let ops = rom.m_ops();
    let pairing = (ops != 0).then(|| mtable_pair::Pairing::new(&trace, &rom));
    let pairs = pairing.as_ref().map_or(Vec::new(), |p| p.pairs.clone());
    let lp = lp.unwrap_or_else(|| mtable_pair::choose_lp(n, count, pairs.len()));
    // A forced ℓ′ holds at most 2^(ℓ′−1) live pairs (an even number).
    let live = if lp == mtable::NO_TABLE { 0 } else { pairs.len().min(1 << (lp - 1)) & !1 };
    let pt = PairTable::honest(&pairs[..live], lp, t);
    let single = count - 2 * pt.m;
    let l = l.unwrap_or_else(|| mtable::choose_l(n, ops, single).unwrap_or(mtable::L_MIN.max(single.next_power_of_two().trailing_zeros() as usize)));
    let paired = pt.paired(t);
    let mt = MTable::honest_excluding(&trace, &rom, l, (lp != mtable::NO_TABLE).then_some(paired.as_slice()));
    if let Some(p) = pairing.as_ref().filter(|_| lp != mtable::NO_TABLE) {
        // The one-pass single table (e2e_bench's) is the same table.
        let fast = MTable::honest_cycles(&trace, &rom, l, &p.singles(&pt, t));
        assert!(fast.tau == mt.tau && fast.rows == mt.rows && fast.mcov == mt.mcov, "MTable::honest_cycles");
        assert_eq!(p.m_cycles, mtable::m_cycles(&trace, &rom));
    }
    let mcov: Vec<u64> = mt.mcov.iter().zip(&pt.mcov).map(|(a, b)| a ^ b).collect();
    let sp = crate::timing::span("fixture.witness");
    let src = TraceInputs::new(&circuit, &trace, &rom).with_mcov(&mcov);
    let planes = witness::generate(&circuit, t, &src);
    drop(sp);
    let map = ColumnMap::new(&circuit);
    let mcircuit = Circuit::m_table_for(n, ops);
    let mplanes = mt.planes(&mcircuit);
    let mmap = ColumnMap::new(&mcircuit);
    let pplanes = pt.planes();
    let columns = crate::exec::TraceColumns::new(&trace.cycles);
    Fixture { n, words, rom, trace, columns, circuit, planes, map, l, mcircuit, mmap, mt, mplanes, lp, pt, pplanes }
}

impl Fixture {
    /// The committed layout of G.
    pub fn layout(&self) -> GLayout {
        GLayout::with_pairs(self.n, self.l, self.lp)
    }

    /// The frontend's public inputs for this fixture.
    pub fn public<'a>(&'a self, public_memory: &'a [(u64, u64)]) -> crate::frontend::Public<'a> {
        crate::frontend::Public {
            circuit: &self.circuit,
            map: &self.map,
            mcircuit: &self.mcircuit,
            mmap: &self.mmap,
            rom: &self.rom,
            n: self.n,
            l: self.l,
            lp: self.lp,
            bitz: crate::bitz::Profile::SHIPPED,
            public_output: self.trace.public_output,
            public_memory,
        }
    }

    /// The CPU and M planes as compact planes, as the benchmark prover makes them
    /// ([`witness::generate_compact`]).
    pub fn compact_planes(&self) -> (crate::witness::Planes, crate::witness::Planes) {
        let mcov: Vec<u64> = self.mt.mcov.iter().zip(&self.pt.mcov).map(|(a, b)| a ^ b).collect();
        let src = TraceInputs::new(&self.circuit, &self.trace, &self.rom).with_mcov(&mcov);
        let planes = witness::generate_compact(&self.circuit, 1 << self.n, &src, &crate::mstages::stored_cpu_blocks());
        (planes, self.mt.planes_compact(&self.mcircuit))
    }

    /// The stages' witness.
    pub fn stages<'a>(&'a self, private: &'a [u64; 16]) -> crate::frontend::StageWitness<'a> {
        let pair = (self.lp != mtable::NO_TABLE).then_some(crate::frontend::PairWitness { tau: &self.pt.tau, planes: &self.pplanes });
        crate::frontend::StageWitness { planes: &self.planes, trace: &self.columns, mplanes: &self.mplanes, tau: &self.mt.tau, pair, private }
    }

    /// P for this fixture and private window.
    pub fn pack(&self, private: &[u64; 16]) -> Vec<u128> {
        let pplanes = (self.lp != mtable::NO_TABLE).then_some(&self.pplanes);
        crate::mosaic::pack_with_pairs(&self.layout(), &self.circuit, &self.planes, &self.columns, &self.mcircuit, &self.mplanes, pplanes, private)
    }

    /// Bit of committed or virtual column z at cycle u.
    #[inline]
    pub fn bit(&self, z: usize, u: usize) -> bool {
        (self.planes.word(z, u >> 6) >> (u & 63)) & 1 == 1
    }

    /// Value of a named segment (<= 64 bits) at cycle u.
    pub fn value(&self, segment: &str, u: usize) -> u64 {
        self.circuit.segments[segment]
            .iter()
            .enumerate()
            .fold(0u64, |acc, (i, &z)| acc | ((self.bit(z, u) as u64) << i))
    }

    /// Dense table of column z over all cycles, as K values (oracle use).
    pub fn column_table(&self, z: usize) -> Vec<crate::protocol::K> {
        (0..1usize << self.n).map(|u| crate::protocol::K::from_raw(self.bit(z, u) as u128)).collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn random_fixtures_halt_with_ebreak_and_satisfy_rows() {
        for (n, seed) in [(8, 1u64), (10, 2), (12, 3)] {
            let f = fixture(n, seed);
            let last = f.trace.cycles.last().unwrap();
            assert!(last.halt(), "n={n} seed={seed} must halt before T");
            assert_eq!(last.cause(), 3, "EBREAK");
            assert_eq!(witness::check_f2(&f.circuit, &f.planes), 0);
            // Stores and loads actually happen.
            let mem = f.trace.cycles.iter().filter(|c| c.memory_access()).count();
            assert!(mem > (1 << n) / 20, "n={n}: {mem} memory accesses");
            // Next state equals the following cycle's state.
            for u in 0..(1 << n) - 1 {
                assert_eq!(f.trace.cycles[u].next_pc, f.trace.cycles[u + 1].pc);
            }
        }
    }
}
