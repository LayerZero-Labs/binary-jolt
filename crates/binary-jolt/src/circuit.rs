//! The emitted binary-jolt CPU circuit (`artifacts/protocol/cpu/ram<L>`), re-indexed into z order.

use serde::Deserialize;
use std::collections::HashMap;

/// Kind-1 (Jolt EEI) CPU circuits from the parametric description (jolt.md J4.1 item 6).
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

#[derive(Deserialize, Clone, PartialEq, Eq)]
pub struct Block {
    pub name: String,
    pub kind: String,
    pub owner: String,
    pub columns: Vec<usize>,
    pub size: usize,
    pub base: usize,
}

#[derive(Deserialize)]
struct Layout {
    z_bits: usize,
    blocks: Vec<Block>,
    column_to_z: HashMap<String, usize>,
}

/// One definition in z indices: z[col] = (^a)(^b) ^ (^offset), or a selector sum.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Def {
    Product { col: usize, a: Vec<usize>, b: Vec<usize>, offset: Vec<usize> },
    Select { col: usize, cases: Vec<(Vec<usize>, Vec<usize>)> },
}

/// One input segment of z, filled from the executor.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct InputSegment {
    pub name: String,
    /// z index of each bit, low bit first.
    pub z: Vec<usize>,
}

#[derive(PartialEq, Eq)]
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
    /// The circuit manifest digest of the parameter-set identity (README 2, 8): see
    /// [`Circuit::from_manifest`] and [`Circuit::parse`]. For the M table it binds the op set
    /// ([`Circuit::m_table_for`]).
    pub manifest_digest: [u8; 32],
    /// The M table's op set (a mask in `mop` bit order), `None` for the CPU circuit.
    pub m_ops: Option<u16>,
}

#[derive(Deserialize)]
struct Manifest {
    artifacts: HashMap<String, String>,
    log_ram_words: usize,
}

/// Domain tag of the digest a circuit without a manifest carries (never a manifest digest).
const UNMANIFESTED_TAG: &[u8] = b"magnetar/core/unmanifested-circuit";

/// Domain tag of the M circuit digest: (the M manifest's digest, the op set as u16 LE).
const M_CIRCUIT_TAG: &[u8] = b"magnetar/rv64m/m-circuit";

fn sha256_hex(bytes: &[u8]) -> String {
    use sha2::Digest;
    sha2::Sha256::digest(bytes).iter().map(|b| format!("{b:02x}")).collect()
}

impl Circuit {
    pub fn load(dir: &str) -> Self {
        let read = |name: &str| std::fs::read_to_string(format!("{dir}/{name}")).expect("artifact");
        Self::from_manifest(&read("manifest.json"), &read("matrices.json"), &read("dag.json"), &read("layout.json"))
            .unwrap_or_else(|e| panic!("{dir}: {e}"))
    }

    /// The reviewed T73 circuit for L = 20 (artifacts/protocol/cpu/ram20), embedded at build time.
    pub fn ram20() -> Self {
        Self::from_manifest(
            include_str!("../../../artifacts/protocol/cpu/ram20/manifest.json"),
            include_str!("../../../artifacts/protocol/cpu/ram20/matrices.json"),
            include_str!("../../../artifacts/protocol/cpu/ram20/dag.json"),
            include_str!("../../../artifacts/protocol/cpu/ram20/layout.json"),
        )
        .expect("embedded ram20 manifest")
    }

    /// The kind-1 CPU circuit for (L, w_pc) (jolt.md J4.1 item 6, J9.1), instantiated from the parametric description
    /// ([`jolt::instance`]) and checked, fail-closed, against the generator's record of the instance. Its
    /// `manifest_digest` is the instance's CPU manifest digest; the parameter set's circuit manifest is
    /// [`jolt::circuit_manifest_digest`].
    pub fn jolt(l: usize, w_pc: usize) -> Result<Self, String> {
        let inst = jolt::instance(l, w_pc)?;
        jolt::check_against_grid(&inst)?;
        let text = |name: &str| std::str::from_utf8(inst.artifact(name)).map_err(|e| format!("{name}: {e}"));
        let mut circuit = Self::parse(text("matrices.json")?, text("dag.json")?, text("layout.json")?);
        if circuit.log_ram_words() != Some(l) {
            return Err("kind-1 instance: ramaddr width differs from L".into());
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
        let block = Block { name: "p.T".into(), kind: "direct".into(), owner: "pair".into(), columns: columns.clone(), size: 32, base: 0 };
        Circuit {
            z_bits: 5,
            blocks: vec![block],
            defs: Vec::new(),
            inputs: Vec::new(),
            f2: Vec::new(),
            f128: Vec::new(),
            const_z: 0,
            segments: HashMap::from([("p.T".to_string(), columns)]),
            manifest_digest: crate::statement::digest_framed(PAIR_TAG, &[]),
            m_ops: None,
        }
    }

    /// The M-extension M table with every operation ([`Circuit::m_table_for`] with `MOP_ALL`).
    pub fn m_table(n: usize) -> Self {
        Self::m_table_for(n, crate::rom::MOP_ALL)
    }

    /// The M-extension M table (artifacts/protocol/m, specs/binary-jolt/rv64m.md M4-M6) for
    /// T = 2^n, specialized to the op set `ops` (`Rom::m_ops` of the image): z_M (2^11 columns),
    /// R2_M (254 F2 rows), R128_M (13 emitted K rows plus the parametric row 14 `m.tau_zero`:
    /// 1 . sum_{n <= f < 32} X^f tau_f = 0) and the DL-M2, DL-M1 definitions, with k_o := 0 for
    /// every operation o outside `ops` ([`Circuit::specialize`]). The manifest pins the three
    /// artifacts; `manifest_digest` binds the manifest's digest and `ops`.
    pub fn m_table_for(n: usize, ops: u16) -> Self {
        Self::m_table_from(
            include_str!("../../../artifacts/protocol/m/manifest.json"),
            include_str!("../../../artifacts/protocol/m/matrices.json"),
            include_str!("../../../artifacts/protocol/m/dag.json"),
            include_str!("../../../artifacts/protocol/m/layout.json"),
            n,
            ops,
        )
        .expect("embedded M-table manifest")
    }

    pub fn m_table_from(manifest: &str, matrices: &str, dag: &str, layout: &str, n: usize, ops: u16) -> Result<Self, String> {
        #[derive(Deserialize)]
        struct MManifest {
            artifacts: HashMap<String, String>,
        }
        let m: MManifest = serde_json::from_str(manifest).map_err(|e| format!("manifest: {e}"))?;
        for (name, text) in [("matrices.json", matrices), ("dag.json", dag), ("layout.json", layout)] {
            let pinned = m.artifacts.get(name).ok_or_else(|| format!("manifest does not pin {name}"))?;
            if *pinned != sha256_hex(text.as_bytes()) {
                return Err(format!("M table {name} differs from its manifest pin"));
            }
        }
        if !(1..=32).contains(&n) {
            return Err("M table: n outside 1..=32".into());
        }
        let mut c = Self::parse(matrices, dag, layout);
        let tau = c.segments.get("m.T").ok_or("M table has no m.T block")?.clone();
        if tau.len() != 32 || c.f128.len() != 13 {
            return Err("M table shape".into());
        }
        c.f128.push([vec![(c.const_z, 1)], (n..32).map(|f| (tau[f], 1u128 << f)).collect(), Vec::new()]);
        c.specialize(ops)?;
        c.manifest_digest = crate::statement::digest_framed(M_CIRCUIT_TAG, &[&crate::statement::digest_bytes(manifest.as_bytes()), &ops.to_le_bytes()]);
        c.m_ops = Some(ops);
        Ok(c)
    }

    /// The T = 2^n an M-table circuit was instantiated for ([`Circuit::m_table_from`]), read back from its parametric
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
        if ops & !crate::rom::MOP_ALL != 0 {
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

    /// A circuit from its emitted artifacts. The manifest's SHA-256 pins must match the three
    /// artifacts read and its `log_ram_words` the circuit's RAM address width; the manifest
    /// digest is then the jolt-transcript digest hash (SHA3-256) of the manifest bytes.
    pub fn from_manifest(manifest: &str, matrices: &str, dag: &str, layout: &str) -> Result<Self, String> {
        let m: Manifest = serde_json::from_str(manifest).map_err(|e| format!("manifest: {e}"))?;
        for (name, text) in [("matrices.json", matrices), ("dag.json", dag), ("layout.json", layout)] {
            let pinned = m.artifacts.get(name).ok_or_else(|| format!("manifest does not pin {name}"))?;
            if *pinned != sha256_hex(text.as_bytes()) {
                return Err(format!("{name} differs from its manifest pin"));
            }
        }
        let mut circuit = Self::parse(matrices, dag, layout);
        if circuit.log_ram_words() != Some(m.log_ram_words) {
            return Err("manifest log_ram_words differs from the circuit's ramaddr width".into());
        }
        circuit.manifest_digest = crate::statement::digest_bytes(manifest.as_bytes());
        Ok(circuit)
    }

    /// L, the width of the RAM address segment.
    pub fn log_ram_words(&self) -> Option<usize> {
        self.segments.get(crate::columns::roles::RAMADDR).map(Vec::len)
    }

    /// A circuit from raw artifacts without a manifest. Its `manifest_digest` is a digest of the
    /// three artifacts under a tag no manifest digest uses.
    pub fn parse(matrices: &str, dag: &str, layout: &str) -> Self {
        let manifest_digest =
            crate::statement::digest_framed(UNMANIFESTED_TAG, &[matrices.as_bytes(), dag.as_bytes(), layout.as_bytes()]);
        let m: Matrices = serde_json::from_str(matrices).expect("matrices");
        let dag: Dag = serde_json::from_str(dag).expect("dag");
        let lay: Layout = serde_json::from_str(layout).expect("layout");
        let zof = |c: usize| lay.column_to_z[&c.to_string()];
        let map = |v: &[usize]| v.iter().map(|&c| zof(c)).collect::<Vec<_>>();
        let defs = dag
            .definitions
            .iter()
            .map(|d| {
                if d.select.is_empty() {
                    Def::Product { col: zof(d.column), a: map(&d.a), b: map(&d.b), offset: map(&d.offset) }
                } else {
                    Def::Select {
                        col: zof(d.column),
                        cases: d.select.iter().map(|s| (map(&s.guard), map(&s.source))).collect(),
                    }
                }
            })
            .collect();
        let defined: std::collections::HashSet<usize> = dag.definitions.iter().map(|d| d.column).collect();
        let mut segs: Vec<InputSegment> = Vec::new();
        let mut index: HashMap<String, usize> = HashMap::new();
        for w in &m.wires {
            if w.kind == "const" || defined.contains(&w.id) {
                continue;
            }
            let i = *index.entry(w.segment.clone()).or_insert_with(|| {
                segs.push(InputSegment { name: w.segment.clone(), z: Vec::new() });
                segs.len() - 1
            });
            let seg = &mut segs[i];
            if seg.z.len() <= w.bit {
                seg.z.resize(w.bit + 1, usize::MAX);
            }
            seg.z[w.bit] = zof(w.id);
        }
        let f2 = m.f2.iter().map(|r| [map(&r.a), map(&r.b), map(&r.c)]).collect();
        let mapc = |v: &[(usize, u128)]| v.iter().map(|&(c, k)| (zof(c), k)).collect::<Vec<_>>();
        let f128 = m.f128.iter().map(|r| [mapc(&r.a), mapc(&r.b), mapc(&r.c)]).collect();
        let mut segments: HashMap<String, Vec<usize>> = HashMap::new();
        for w in &m.wires {
            let v = segments.entry(w.segment.clone()).or_default();
            if v.len() <= w.bit {
                v.resize(w.bit + 1, usize::MAX);
            }
            v[w.bit] = zof(w.id);
        }
        assert!(segments.values().all(|v| v.iter().all(|&z| z != usize::MAX)), "segment bits complete");
        Circuit { z_bits: lay.z_bits, blocks: lay.blocks, defs, inputs: segs, f2, f128, const_z: zof(0), segments, manifest_digest, m_ops: None }
    }
}
