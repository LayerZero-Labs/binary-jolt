//! The circuits in z order: the Jolt CPU circuit (built by [`jolt`]), the M table (parsed from
//! `artifacts/protocol/m`) and the pair table.

use crate::protocol::Poly;
use serde::Deserialize;
use std::collections::{HashMap, HashSet};

/// Jolt (Jolt EEI) CPU circuits from the parametric description (jolt.md J4.1 item 6).
pub mod jolt;

#[derive(Deserialize)]
struct Wire {
    id: usize,
    kind: String,
    segment: String,
    bit: usize,
}

#[derive(Deserialize)]
struct F2Row {
    #[serde(rename = "A")]
    a: Vec<usize>,
    #[serde(rename = "B")]
    b: Vec<usize>,
    #[serde(rename = "C")]
    c: Vec<usize>,
}

#[derive(Deserialize)]
struct F128Row {
    #[serde(rename = "A")]
    a: Vec<(usize, u128)>,
    #[serde(rename = "B")]
    b: Vec<(usize, u128)>,
    #[serde(rename = "C")]
    c: Vec<(usize, u128)>,
}

#[derive(Deserialize)]
struct Matrices {
    wires: Vec<Wire>,
    f2: Vec<F2Row>,
    f128: Vec<F128Row>,
}

#[derive(Deserialize)]
struct Select {
    guard: Vec<usize>,
    source: Vec<usize>,
}

#[derive(Deserialize)]
struct DefJson {
    column: usize,
    #[serde(rename = "A", default)]
    a: Vec<usize>,
    #[serde(rename = "B", default)]
    b: Vec<usize>,
    #[serde(default)]
    offset: Vec<usize>,
    #[serde(default)]
    select: Vec<Select>,
}

#[derive(Deserialize)]
struct Dag {
    definitions: Vec<DefJson>,
}

/// A block's column kind.
#[derive(Deserialize, Clone, Copy, Debug, PartialEq, Eq)]
#[serde(rename_all = "lowercase")]
pub enum BlockKind {
    /// Committed (a part of a G component).
    Direct,
    /// Owned by a later stage.
    Virtual,
    /// A block of the public zero polynomial, including at non-Boolean points.
    Zero,
    /// The constant column.
    Const,
    /// Checked by the verifier directly (no current circuit has one).
    Public,
}

/// A z block: `size` (a power of two) z columns from `base`, of which the first `columns.len()` hold the listed
/// circuit columns (generator wire ids).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Block {
    pub name: String,
    pub kind: BlockKind,
    pub columns: Vec<usize>,
    pub size: usize,
    pub base: usize,
    /// The polynomial the block's claims are on ([`crate::zkvm::columns::block_poly`]), `None` for public values.
    pub poly: Option<Poly>,
}

impl Block {
    pub fn new(name: String, kind: BlockKind, columns: Vec<usize>, size: usize, base: usize) -> Block {
        let poly = crate::zkvm::columns::block_poly(&name, size);
        Block { name, kind, columns, size, base, poly }
    }
}

#[derive(Deserialize)]
struct BlockJson {
    name: String,
    kind: BlockKind,
    columns: Vec<usize>,
    size: usize,
    base: usize,
}

#[derive(Deserialize)]
struct Layout {
    z_bits: usize,
    blocks: Vec<BlockJson>,
    column_to_z: HashMap<String, usize>,
}

/// One definition: z[col] = (^a)(^b) ^ (^offset), or a selector sum.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Def {
    Product { col: usize, a: Vec<usize>, b: Vec<usize>, offset: Vec<usize> },
    Select { col: usize, cases: Vec<(Vec<usize>, Vec<usize>)> },
}

impl Def {
    pub fn col(&self) -> usize {
        match self {
            Def::Product { col, .. } | Def::Select { col, .. } => *col,
        }
    }

    fn map(&self, z: impl Fn(usize) -> usize) -> Def {
        let v = |v: &[usize]| v.iter().map(|&c| z(c)).collect::<Vec<_>>();
        match self {
            Def::Product { col, a, b, offset } => Def::Product { col: z(*col), a: v(a), b: v(b), offset: v(offset) },
            Def::Select { col, cases } => Def::Select { col: z(*col), cases: cases.iter().map(|(g, s)| (v(g), v(s))).collect() },
        }
    }
}

/// One input segment of z, filled from the executor.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct InputSegment {
    pub name: String,
    /// z index of each bit, low bit first.
    pub z: Vec<usize>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Circuit {
    pub z_bits: usize,
    pub blocks: Vec<Block>,
    pub defs: Vec<Def>,
    pub inputs: Vec<InputSegment>,
    /// F2 rows over z indices.
    pub f2: Vec<[Vec<usize>; 3]>,
    /// F128 rows over z indices with raw GF(2^128) coefficients.
    pub f128: Vec<[Vec<(usize, u128)>; 3]>,
    pub const_z: usize,
    /// Every wire segment (inputs and DAG-defined columns alike): z index of each bit, low first.
    pub segments: HashMap<String, Vec<usize>>,
    /// The circuit's manifest digest: the Jolt instance's CPU manifest digest ([`Circuit::jolt`]), or for
    /// the M table the M manifest's digest with the op set ([`Circuit::m_table_for`]).
    pub manifest_digest: [u8; 32],
    /// The M table's op set (a mask in `mop` bit order), `None` for the CPU circuit.
    pub m_ops: Option<u16>,
}

/// A circuit over generator wire ids (wire 0 is the constant), as the generator holds it and as its artifacts
/// write it; [`Circuit::from_raw`] re-indexes it into z order.
pub(crate) struct RawCircuit {
    pub z_bits: usize,
    pub blocks: Vec<Block>,
    /// The z index of each wire id.
    pub column_to_z: Vec<usize>,
    /// Per wire, in id order (ids may skip): (id, segment, bit, whether it is the constant).
    pub wires: Vec<(usize, String, usize, bool)>,
    pub defs: Vec<Def>,
    pub f2: Vec<[Vec<usize>; 3]>,
    pub f128: Vec<[Vec<(usize, u128)>; 3]>,
}

/// Domain tag of the M circuit digest: (the M manifest's digest, the op set as u16 LE).
const M_CIRCUIT_TAG: &[u8] = b"magnetar/rv64m/m-circuit";

const M_MANIFEST: &str = include_str!("../../../../artifacts/protocol/m/manifest.json");
const M_MATRICES: &str = include_str!("../../../../artifacts/protocol/m/matrices.json");
const M_DAG: &str = include_str!("../../../../artifacts/protocol/m/dag.json");
const M_LAYOUT: &str = include_str!("../../../../artifacts/protocol/m/layout.json");

fn sha256_hex(bytes: &[u8]) -> String {
    use sha2::Digest;
    sha2::Sha256::digest(bytes).iter().map(|b| format!("{b:02x}")).collect()
}

impl Circuit {
    /// The Jolt CPU circuit for (L, w_pc) (jolt.md J4.1 item 6, J9.1), instantiated from the parametric description
    /// ([`jolt::instance`]) and checked, fail-closed, against the generator's record of the instance. Its
    /// `manifest_digest` is the instance's CPU manifest digest; the parameter set's circuit manifest is
    /// [`jolt::circuit_manifest_digest`].
    pub fn jolt(l: usize, w_pc: usize) -> Result<Self, String> {
        let (inst, raw) = jolt::instance(l, w_pc)?;
        jolt::check_against_grid(&inst)?;
        let mut circuit = Self::from_raw(raw);
        if circuit.log_ram_words() != Some(l) {
            return Err("guest circuit: ramaddr width differs from L".into());
        }
        circuit.manifest_digest = inst.manifest_digest();
        Ok(circuit)
    }

    /// The pair table of design C (specs/binary-jolt/bitz.md M16): one committed block p.T of
    /// 32 columns (τ′ of each slot, low bit first) and nothing else. Its Router blocks (x, y, w, k)
    /// are virtual and read through the M Router, and it has no rows to check, so it has no
    /// definitions, inputs or matrices; the circuit exists for the column map and the planes.
    pub fn pair_table() -> Self {
        const PAIR_TAG: &[u8] = b"magnetar/bitz/pair-table";
        let columns: Vec<usize> = (0..32).collect();
        let block = Block::new("p.T".into(), BlockKind::Direct, columns.clone(), 32, 0);
        Circuit {
            z_bits: 5,
            blocks: vec![block],
            defs: Vec::new(),
            inputs: Vec::new(),
            f2: Vec::new(),
            f128: Vec::new(),
            const_z: 0,
            segments: HashMap::from([("p.T".to_string(), columns)]),
            manifest_digest: crate::zkvm::statement::digest_framed(PAIR_TAG, &[]),
            m_ops: None,
        }
    }

    /// The M-extension M table (artifacts/protocol/m, specs/binary-jolt/rv64m.md M4-M6) for
    /// T = 2^n, specialized to the op set `ops` (the program key's operation set P): z_M (2^11 columns),
    /// R2_M (254 F2 rows), R128_M (13 emitted K rows plus the parametric row 14 `m.tau_zero`:
    /// 1 . sum_{n <= f < 32} X^f tau_f = 0) and the DL-M2, DL-M1 definitions, with k_o := 0 for
    /// every operation o outside `ops` ([`Circuit::specialize`]). The manifest pins the three
    /// artifacts (checked by the test `m_table_artifacts_match_their_manifest_pins`);
    /// `manifest_digest` binds the manifest's digest and `ops`. Panics on n outside 1..=32 or an
    /// op set outside the 13 M operations. The artifacts are parsed once per process.
    pub fn m_table_for(n: usize, ops: u16) -> Self {
        assert!((1..=32).contains(&n), "M table: n outside 1..=32");
        static BASE: std::sync::OnceLock<Circuit> = std::sync::OnceLock::new();
        let mut c = BASE.get_or_init(|| Self::parse(M_MATRICES, M_DAG, M_LAYOUT)).clone();
        let tau = c.segments["m.T"].clone();
        assert!(tau.len() == 32 && c.f128.len() == 13, "M table shape");
        c.f128.push([vec![(c.const_z, 1)], (n..32).map(|f| (tau[f], 1u128 << f)).collect(), Vec::new()]);
        c.specialize(ops).expect("M table specialization");
        c.manifest_digest = crate::zkvm::statement::digest_framed(M_CIRCUIT_TAG, &[&crate::zkvm::statement::digest_bytes(M_MANIFEST.as_bytes()), &ops.to_le_bytes()]);
        c.m_ops = Some(ops);
        c
    }

    /// The T = 2^n an M-table circuit was instantiated for ([`Circuit::m_table_for`]), read back from its parametric
    /// K row `m.tau_zero` (the last one: 1 · Σ_{n <= f < 32} X^f τ_f = 0). The manifest digest does not cover n (the
    /// parameter set binds n by itself), so a verifier checks with this that the M circuit it evaluates is the one of
    /// the bound n: an M table built for another n has the same digest and constrains other timestamp bits. `None` for
    /// a circuit without that row (the CPU circuit, the pair table).
    pub fn m_table_n(&self) -> Option<usize> {
        let tau = self.segments.get("m.T").filter(|t| t.len() == 32)?;
        let [one, row, empty] = self.f128.last()?;
        let n = 32usize.checked_sub(row.len())?;
        let parametric = one.as_slice() == [(self.const_z, 1u128)]
            && empty.is_empty()
            && row.iter().zip(n..32).all(|(&(z, k), f)| z == tau[f] && k == 1u128 << f);
        parametric.then_some(n)
    }

    /// ROM specialization of the M table: the image's op set is public, and the guard k_o of an
    /// operation o outside it is rom3(τ(j), o) = 0 on every row the M Router admits. So k_o is
    /// replaced by the constant 0: it leaves every select guard (a case whose guard becomes empty
    /// is deleted, its product being 0) and every K-row form (A, B, C). Every other part (blocks,
    /// F2 rows, product definitions, the K-row slots) is unchanged, so each row and definition
    /// equals the full one on every admitted row. k appears nowhere else (checked here).
    fn specialize(&mut self, ops: u16) -> Result<(), String> {
        if ops & !crate::zkvm::rom::MOP_ALL != 0 {
            return Err("M table: op set outside the 13 M operations".into());
        }
        let k = self.segments.get("m.k").ok_or("M table has no m.k block")?;
        let all: std::collections::HashSet<usize> = k[..13].iter().copied().collect();
        let absent: std::collections::HashSet<usize> = (0..13).filter(|&o| ops >> o & 1 == 0).map(|o| k[o]).collect();
        let reads_k = |v: &[usize]| v.iter().any(|z| all.contains(z));
        for d in &mut self.defs {
            match d {
                Def::Product { a, b, offset, .. } => {
                    if reads_k(a) || reads_k(b) || reads_k(offset) {
                        return Err("M table: a product definition reads k".into());
                    }
                }
                Def::Select { cases, .. } => {
                    if cases.iter().any(|(_, src)| reads_k(src)) {
                        return Err("M table: a select source reads k".into());
                    }
                    for (g, _) in cases.iter_mut() {
                        g.retain(|z| !absent.contains(z));
                    }
                    cases.retain(|(g, _)| !g.is_empty());
                }
            }
        }
        if self.f2.iter().any(|r| r.iter().any(|v| reads_k(v))) {
            return Err("M table: an F2 row reads k".into());
        }
        for row in &mut self.f128 {
            for v in row.iter_mut() {
                v.retain(|(z, _)| !absent.contains(z));
            }
        }
        Ok(())
    }

    /// L, the width of the RAM address segment.
    pub fn log_ram_words(&self) -> Option<usize> {
        self.segments.get(crate::zkvm::columns::roles::RAMADDR).map(Vec::len)
    }

    /// A circuit from its emitted artifacts; the caller sets `manifest_digest`.
    fn parse(matrices: &str, dag: &str, layout: &str) -> Self {
        Self::from_raw(RawCircuit::parse(matrices, dag, layout))
    }

    /// The circuit in z order; the caller sets `manifest_digest`. Inputs are the wires that are neither the
    /// constant nor defined, grouped by segment in wire order.
    pub(crate) fn from_raw(raw: RawCircuit) -> Self {
        let zof = |c: usize| raw.column_to_z[c];
        let defined: HashSet<usize> = raw.defs.iter().map(Def::col).collect();
        let mut inputs: Vec<InputSegment> = Vec::new();
        let mut index: HashMap<&str, usize> = HashMap::new();
        let mut segments: HashMap<String, Vec<usize>> = HashMap::new();
        let put = |z: &mut Vec<usize>, bit: usize, at: usize| {
            if z.len() <= bit {
                z.resize(bit + 1, usize::MAX);
            }
            z[bit] = at;
        };
        for (id, segment, bit, is_const) in &raw.wires {
            let id = *id;
            put(segments.entry(segment.clone()).or_default(), *bit, zof(id));
            if *is_const || defined.contains(&id) {
                continue;
            }
            let i = *index.entry(segment).or_insert_with(|| {
                inputs.push(InputSegment { name: segment.clone(), z: Vec::new() });
                inputs.len() - 1
            });
            put(&mut inputs[i].z, *bit, zof(id));
        }
        assert!(segments.values().all(|v| v.iter().all(|&z| z != usize::MAX)), "segment bits complete");
        let map = |v: &[usize]| v.iter().map(|&c| zof(c)).collect::<Vec<_>>();
        let mapc = |v: &[(usize, u128)]| v.iter().map(|&(c, k)| (zof(c), k)).collect::<Vec<_>>();
        Circuit {
            z_bits: raw.z_bits,
            defs: raw.defs.iter().map(|d| d.map(zof)).collect(),
            inputs,
            f2: raw.f2.iter().map(|[a, b, c]| [map(a), map(b), map(c)]).collect(),
            f128: raw.f128.iter().map(|[a, b, c]| [mapc(a), mapc(b), mapc(c)]).collect(),
            const_z: zof(0),
            segments,
            blocks: raw.blocks,
            manifest_digest: [0; 32],
            m_ops: None,
        }
    }
}

impl RawCircuit {
    /// The circuit of the emitted artifacts `matrices.json`, `dag.json` and `layout.json`.
    pub(crate) fn parse(matrices: &str, dag: &str, layout: &str) -> RawCircuit {
        let m: Matrices = serde_json::from_str(matrices).expect("matrices");
        let dag: Dag = serde_json::from_str(dag).expect("dag");
        let lay: Layout = serde_json::from_str(layout).expect("layout");
        let mut column_to_z = Vec::new();
        for (c, z) in lay.column_to_z {
            let c = c.parse::<usize>().expect("wire id");
            if column_to_z.len() <= c {
                column_to_z.resize(c + 1, usize::MAX);
            }
            column_to_z[c] = z;
        }
        let defs = dag
            .definitions
            .into_iter()
            .map(|d| {
                if d.select.is_empty() {
                    Def::Product { col: d.column, a: d.a, b: d.b, offset: d.offset }
                } else {
                    Def::Select { col: d.column, cases: d.select.into_iter().map(|s| (s.guard, s.source)).collect() }
                }
            })
            .collect();
        RawCircuit {
            z_bits: lay.z_bits,
            blocks: lay.blocks.into_iter().map(|b| Block::new(b.name, b.kind, b.columns, b.size, b.base)).collect(),
            column_to_z,
            wires: m.wires.into_iter().map(|w| (w.id, w.segment, w.bit, w.kind == "const")).collect(),
            defs,
            f2: m.f2.into_iter().map(|r| [r.a, r.b, r.c]).collect(),
            f128: m.f128.into_iter().map(|r| [r.a, r.b, r.c]).collect(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn m_table_artifacts_match_their_manifest_pins() {
        #[derive(Deserialize)]
        struct Manifest {
            artifacts: HashMap<String, String>,
        }
        let m: Manifest = serde_json::from_str(M_MANIFEST).unwrap();
        for (name, text) in [("matrices.json", M_MATRICES), ("dag.json", M_DAG), ("layout.json", M_LAYOUT)] {
            assert_eq!(m.artifacts[name], sha256_hex(text.as_bytes()), "{name}");
        }
    }
}
