//! Encode generated matrices, witness definitions, layout and manifest in the Python generator's wire format.

use super::*;
use crate::zkvm::circuit::{sha256_hex, Block, BlockKind, Def, RawCircuit};

fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

#[derive(Clone, serde::Serialize)]
#[serde(untagged)]
enum Json {
    Bool(bool),
    Num(u128),
    Int(i128),
    Str(String),
    Arr(Vec<Json>),
    Obj(BTreeMap<String, Json>),
}

fn num(n: usize) -> Json {
    Json::Num(n as u128)
}

fn s(x: &str) -> Json {
    Json::Str(x.to_string())
}

fn arr_n(v: &[usize]) -> Json {
    Json::Arr(v.iter().map(|&x| num(x)).collect())
}

fn obj(entries: Vec<(&str, Json)>) -> Json {
    Json::Obj(entries.into_iter().map(|(k, v)| (k.to_string(), v)).collect())
}

impl Json {
    /// Match the generator's sorted keys, one-space indentation and trailing newline.
    fn dump(&self) -> Vec<u8> {
        use serde::Serialize;
        let mut bytes = Vec::new();
        let formatter = serde_json::ser::PrettyFormatter::with_indent(b" ");
        self.serialize(&mut serde_json::Serializer::with_formatter(&mut bytes, formatter)).expect("serialize circuit artifact");
        bytes.push(b'\n');
        bytes
    }
}

/// A packed F128 row: its (label, first member, members) pieces, its member count, the guard (A, coefficient 1)
/// and the sparse B and C forms, columns ascending.
struct Packed<'a> {
    labels: Vec<(&'a str, usize, usize)>,
    members: usize,
    a: &'a [usize],
    b: Vec<(usize, u128)>,
    c: Vec<(usize, u128)>,
}

impl Builder {
    /// The F128 rows: each guard group's members packed first-fit into rows of at most [`PACK`] members, member k
    /// with coefficient X^k.
    fn packed(&self) -> Vec<Packed<'_>> {
        let mut rows = Vec::new();
        for (guard, chunks) in &self.groups {
            let mut bins: Vec<Bin> = Vec::new();
            for (label, members) in chunks {
                for piece in members.chunks(PACK) {
                    let fit = bins.iter().position(|b| b.iter().map(|(_, p)| p.len()).sum::<usize>() + piece.len() <= PACK);
                    match fit {
                        Some(i) => bins[i].push((label.as_str(), piece)),
                        None => bins.push(vec![(label.as_str(), piece)]),
                    }
                }
            }
            for b in bins {
                let (mut cb, mut cc): (BTreeMap<usize, u128>, BTreeMap<usize, u128>) = (BTreeMap::new(), BTreeMap::new());
                let mut labels = Vec::new();
                let mut k = 0usize;
                for (label, piece) in b {
                    labels.push((label, k, piece.len()));
                    for (x, y) in piece {
                        let beta = 1u128 << k;
                        for &col in x {
                            *cb.entry(col).or_insert(0) ^= beta;
                        }
                        for &col in y {
                            *cc.entry(col).or_insert(0) ^= beta;
                        }
                        k += 1;
                    }
                }
                let sparse = |m: BTreeMap<usize, u128>| m.into_iter().filter(|&(_, v)| v != 0).collect();
                rows.push(Packed { labels, members: k, a: guard, b: sparse(cb), c: sparse(cc) });
            }
        }
        rows
    }

    fn f128_rows(&self, packed: &[Packed]) -> (Vec<Json>, usize, usize) {
        let mut member_count = 0;
        let mut nonzero_count = 0;
        let mut rows = Vec::new();
        for r in packed {
            member_count += r.members;
            nonzero_count += r.a.len() + r.b.len() + r.c.len();
            let sparse = |v: &[(usize, u128)]| Json::Arr(v.iter().map(|&(c, k)| Json::Arr(vec![num(c), Json::Num(k)])).collect());
            rows.push(obj(vec![
                ("labels", Json::Arr(r.labels.iter().map(|&(l, k, n)| Json::Arr(vec![s(l), num(k), num(n)])).collect())),
                ("members", num(r.members)),
                ("A", Json::Arr(r.a.iter().map(|&c| Json::Arr(vec![num(c), num(1)])).collect())),
                ("B", sparse(&r.b)),
                ("C", sparse(&r.c)),
            ]));
        }
        (rows, member_count, nonzero_count)
    }

    /// The circuit over wire ids (what `matrices.json`, `dag.json` and `layout.json` write).
    fn raw(&self, packed: &[Packed], blocks: &[LBlock]) -> RawCircuit {
        let mut column_to_z = vec![usize::MAX; self.wires.len()];
        for b in blocks {
            for (k, &col) in b.columns.iter().enumerate() {
                column_to_z[col] = b.base + k;
            }
        }
        let kind = |k: &str| match k {
            "direct" => BlockKind::Direct,
            "virtual" => BlockKind::Virtual,
            "const" => BlockKind::Const,
            "zero" => BlockKind::Zero,
            _ => BlockKind::Public,
        };
        let defs = self
            .defs
            .iter()
            .map(|(col, a, b, offset)| match self.selector_defs.get(col) {
                Some(sel) => Def::Select { col: *col, cases: sel.clone() },
                None => Def::Product { col: *col, a: a.clone(), b: b.clone(), offset: offset.clone() },
            })
            .collect();
        RawCircuit {
            z_bits: Z_BITS,
            blocks: blocks.iter().map(|b| Block::new(b.name.clone(), kind(b.kind), b.columns.clone(), b.size, b.base)).collect(),
            column_to_z,
            wires: self.wires.iter().enumerate().map(|(id, w)| (id, w.segment.clone(), w.bit, w.kind == "const")).collect(),
            defs,
            f2: self.f2.iter().map(|(a, b, c, _)| [a.clone(), b.clone(), c.clone()]).collect(),
            f128: packed.iter().map(|r| [r.a.iter().map(|&c| (c, 1)).collect(), r.b.clone(), r.c.clone()]).collect(),
        }
    }

    /// `Circuit.emit()`: the matrices artifact.
    fn emit(&self, packed: &[Packed]) -> Json {
        let f2: Vec<Json> = self
            .f2
            .iter()
            .map(|(a, b, c, label)| obj(vec![("label", s(label)), ("A", arr_n(a)), ("B", arr_n(b)), ("C", arr_n(c))]))
            .collect();
        let (f128, f128_members, f128_nnz) = self.f128_rows(packed);
        let mut kinds: BTreeMap<String, Json> = BTreeMap::new();
        let mut kind_n: BTreeMap<&str, usize> = BTreeMap::new();
        let mut owners: BTreeMap<String, usize> = BTreeMap::new();
        for w in &self.wires {
            *kind_n.entry(w.kind).or_insert(0) += 1;
            *owners.entry(format!("{}:{}", w.kind, w.owner)).or_insert(0) += 1;
        }
        for (k, v) in &kind_n {
            kinds.insert(k.to_string(), num(*v));
        }
        let direct = kind_n.get("direct").copied().unwrap_or(0);
        let f2_nnz: usize = self.f2.iter().map(|(a, b, c, _)| a.len() + b.len() + c.len()).sum();
        let counts = obj(vec![
            ("columns", num(self.wires.len())),
            ("by_kind", Json::Obj(kinds)),
            ("by_owner", Json::Obj(owners.into_iter().map(|(k, v)| (k, num(v))).collect())),
            ("direct_defined", num(self.defined.len())),
            ("direct_undefined_state", Json::Int(direct as i128 - self.defined.len() as i128)),
            ("f2_rows", num(f2.len())),
            ("f128_rows", num(f128.len())),
            ("f128_members", num(f128_members)),
            ("f2_nnz", num(f2_nnz)),
            ("f128_nnz", num(f128_nnz)),
            ("folded", Json::Obj(self.folded.iter().map(|(k, v)| (k.to_string(), num(*v))).collect())),
        ]);
        let wires = self
            .wires
            .iter()
            .enumerate()
            .map(|(id, w)| {
                obj(vec![("id", num(id)), ("name", s(&w.name)), ("kind", s(w.kind)), ("owner", s(&w.owner)), ("segment", s(&w.segment)), ("bit", num(w.bit))])
            })
            .collect();
        let segments = self
            .segments
            .iter()
            .map(|(n, sg)| (n.clone(), obj(vec![("kind", s(sg.kind)), ("owner", s(&sg.owner)), ("first", num(sg.ids[0])), ("width", num(sg.ids.len()))])))
            .collect();
        let claims = self
            .claims
            .iter()
            .map(|c| obj(vec![("owner", s(&c.owner)), ("role", s(&c.role)), ("columns", arr_n(&c.columns)), ("note", s(&c.note))]))
            .collect();
        obj(vec![
            ("name", s(&self.name)),
            (
                "fields",
                obj(vec![
                    ("F2", s("GF(2)")),
                    (
                        "F128",
                        obj(vec![
                            ("modulus", s("X^128+X^7+X^2+X+1")),
                            ("element_encoding", s("bit i = coefficient of X^i")),
                            ("packing_basis", s("beta_k = X^k = 1<<k, k<128")),
                            ("guard_coefficients", s("1")),
                        ]),
                    ),
                ]),
            ),
            ("z_layout", s("z[i] = value of wire i; z[0] = 1; every z[i] is a bit")),
            ("wires", Json::Arr(wires)),
            ("segments", Json::Obj(segments)),
            ("f2", Json::Arr(f2)),
            ("f128", Json::Arr(f128)),
            ("claims", Json::Arr(claims)),
            ("counts", counts),
        ])
    }
}

fn block_json(b: &LBlock) -> Json {
    obj(vec![("name", s(&b.name)), ("kind", s(b.kind)), ("owner", s(&b.owner)), ("columns", arr_n(&b.columns)), ("size", num(b.size)), ("base", num(b.base))])
}

fn committed_components(blocks: &[LBlock]) -> (Vec<Json>, usize) {
    let mut v: Vec<(String, usize, usize)> = blocks.iter().filter(|b| b.kind == "direct").map(|b| (b.name.clone(), b.size, b.columns.len())).collect();
    v.push(("increment.register".into(), 64, 64));
    v.push(("increment.ram".into(), 64, 64));
    let bits = v.iter().map(|x| x.1).sum();
    (v.into_iter().map(|(n, w, u)| obj(vec![("name", s(&n)), ("width", num(w)), ("used", num(u))])).collect(), bits)
}

fn last_used_column(blocks: &[LBlock]) -> usize {
    blocks.iter().map(|b| b.base + b.columns.len() - 1).max().unwrap_or(0)
}

// ---------------------------------------------------------------------------------------------------------------
// Instances
// ---------------------------------------------------------------------------------------------------------------

/// One Jolt instance: its artifacts (in [`ARTIFACTS`] order) and manifest, exactly as `emit_jolt.instance` writes them.
pub struct Instance {
    pub l: usize,
    pub w_pc: usize,
    pub artifacts: Vec<(&'static str, Vec<u8>)>,
    pub manifest: Vec<u8>,
}

impl Instance {
    pub fn artifact(&self, name: &str) -> &[u8] {
        &self.artifacts.iter().find(|(n, _)| *n == name).expect("artifact").1
    }

    /// The instance's CPU manifest digest (J4.1 item 6): the digest hash of manifest.json, as the RV64IMAC protocol's CPU manifests.
    pub fn manifest_digest(&self) -> [u8; 32] {
        crate::zkvm::statement::digest_bytes(&self.manifest)
    }
}

/// The parametric description's digest (J4.1 item 6) over the embedded generator sources.
pub fn parametric_description_digest() -> [u8; 32] {
    static DIGEST: std::sync::OnceLock<[u8; 32]> = std::sync::OnceLock::new();
    *DIGEST.get_or_init(|| {
        let mut parts: Vec<&[u8]> = vec![VERSION.as_bytes()];
        for (path, bytes) in SOURCES.iter() {
            parts.push(path.as_bytes());
            parts.push(bytes);
        }
        crate::zkvm::statement::digest_framed(PD_TAG, &parts)
    })
}

/// The Jolt circuit manifest digest of the parameter set (J4.1 item 6): digest_framed(magnetar/jolt/circuit-manifest,
/// [kind, L (u64 LE), w_pc (u64 LE), A mode, the parametric description's digest, the instance's CPU manifest digest,
/// the M circuit's manifest digest for the operation set]).
pub fn circuit_manifest_digest(l: usize, w_pc: usize, instance_digest: &[u8; 32], m_circuit_digest: &[u8; 32]) -> [u8; 32] {
    let pd = parametric_description_digest();
    crate::zkvm::statement::digest_framed(
        MANIFEST_TAG,
        &[&[KIND], &(l as u64).to_le_bytes(), &(w_pc as u64).to_le_bytes(), &[A_MODE], &pd, instance_digest, m_circuit_digest],
    )
}

/// Build and emit the instance (L, w_pc) (`emit_jolt.instance`): its artifacts and its circuit over wire ids.
pub(crate) fn instance(l: usize, w_pc: usize) -> Result<(Instance, RawCircuit), String> {
    check_params(l, w_pc)?;
    let c = build(l, w_pc);
    let h = w_hi(w_pc);
    let packed = c.packed();
    let em = c.emit(&packed);
    let defs: Vec<Json> = c
        .defs
        .iter()
        .map(|(column, a, b, offset)| {
            let mut m: BTreeMap<String, Json> = BTreeMap::new();
            m.insert("column".into(), num(*column));
            if let Some(sel) = c.selector_defs.get(column) {
                m.insert("select".into(), Json::Arr(sel.iter().map(|(g, x)| obj(vec![("guard", arr_n(g)), ("source", arr_n(x))])).collect()));
            } else {
                m.insert("A".into(), arr_n(a));
                m.insert("B".into(), arr_n(b));
                m.insert("offset".into(), arr_n(offset));
            }
            if c.vdefs.contains_key(column) {
                m.insert("virtual".into(), Json::Bool(true));
                m.insert("owner".into(), s(&c.wires[*column].owner));
            }
            Json::Obj(m)
        })
        .collect();
    let dag = obj(vec![
        ("version", s(VERSION)),
        ("semantics", s("z[column] = (XOR_A z)(XOR_B z) XOR (XOR_offset z); select: XOR_k (XOR_guard z)(XOR_source z); evaluate in list order")),
        ("definitions", Json::Arr(defs)),
    ]);
    let blocks = layout(&c, w_pc)?;
    let mut column_to_z: BTreeMap<String, Json> = BTreeMap::new();
    for b in &blocks {
        for (k, col) in b.columns.iter().enumerate() {
            column_to_z.insert(col.to_string(), num(b.base + k));
        }
    }
    let (committed, committed_bits) = committed_components(&blocks);
    let lay = obj(vec![
        ("version", s(VERSION)),
        ("kind", num(KIND as usize)),
        ("L", num(l)),
        ("w_pc", num(w_pc)),
        ("w_hi", num(h)),
        ("z_bits", num(Z_BITS)),
        ("blocks", Json::Arr(blocks.iter().map(block_json).collect())),
        ("column_to_z", Json::Obj(column_to_z)),
        ("committed_components", Json::Arr(committed)),
        ("committed_bits_per_cycle", num(committed_bits)),
    ]);
    let schema = obj(vec![
        ("version", s(VERSION)),
        ("kind", num(KIND as usize)),
        ("w_pc", num(w_pc)),
        ("w_f", num(w_pc - 1)),
        ("code_base", Json::Num(CODE_BASE as u128)),
        ("fetch_index", s(&format!("pc[1:{w_pc}] (one row per halfword: row j = pc_F[1:w_f+1], 2^w_f rows; J9.1)"))),
        ("rom_w_fields", Json::Arr(w_fields(w_pc).iter().map(|(n, w)| Json::Arr(vec![s(n), num(*w)])).collect())),
        ("w_bits", num(w_fields(w_pc).iter().map(|f| f.1).sum())),
        ("modes", Json::Arr(MODES.iter().map(|m| s(m)).collect())),
        ("router_fields", Json::Arr(ROUTER_FIELDS.iter().map(|(n, w)| Json::Arr(vec![s(n), num(*w)])).collect())),
    ]);
    // The block manifest (layout_jolt.block_manifest).
    let mut by_base: Vec<&LBlock> = blocks.iter().collect();
    by_base.sort_by_key(|b| b.base);
    let mb: Vec<Json> = by_base
        .iter()
        .map(|b| obj(vec![("name", s(&b.name)), ("kind", s(b.kind)), ("owner", s(&b.owner)), ("base", num(b.base)), ("size", num(b.size)), ("used", num(b.columns.len()))]))
        .collect();
    let z_b: Vec<Json> = by_base
        .iter()
        .filter(|b| !matches!(b.kind, "const" | "zero"))
        .map(|b| obj(vec![("block", s(&b.name)), ("to", s(if b.kind == "direct" { "mosaic" } else { &b.owner }))]))
        .collect();
    let ext_claims: Vec<Json> = c.claims.iter().map(|cl| obj(vec![("owner", s(&cl.owner)), ("role", s(&cl.role)), ("width", num(cl.columns.len()))])).collect();
    let count = |key: &str| match &em {
        Json::Obj(m) => match &m["counts"] {
            Json::Obj(cm) => cm[key].clone(),
            _ => unreachable!(),
        },
        _ => unreachable!(),
    };
    let manifest_blocks = obj(vec![
        ("version", s(VERSION)),
        ("kind", num(KIND as usize)),
        ("L", num(l)),
        ("w_pc", num(w_pc)),
        ("w_hi", num(h)),
        ("z_bits", num(Z_BITS)),
        ("last_used_column", num(last_used_column(&blocks))),
        ("public_blocks", Json::Arr(by_base.iter().filter(|b| matches!(b.kind, "public" | "zero")).map(|b| s(&b.name)).collect())),
        ("blocks", Json::Arr(mb)),
        ("spartan_z_b", Json::Arr(z_b)),
        ("mosaic_direct_blocks", Json::Arr(by_base.iter().filter(|b| b.kind == "direct").map(|b| s(&b.name)).collect())),
        ("committed_bits_per_cycle", num(committed_bits)),
        ("external_claims", Json::Arr(ext_claims)),
        (
            "claim_lists",
            Json::Obj(
                claim_lists(l, w_pc)
                    .into_iter()
                    .map(|(k, v)| (k, Json::Arr(v.into_iter().map(|(c, by)| Json::Arr(vec![Json::Str(c), s(by)])).collect())))
                    .collect(),
            ),
        ),
        ("f2_rows", count("f2_rows")),
        ("f128_rows", count("f128_rows")),
    ]);
    // counts.json (datapath_jolt.summary, liveness as counts).
    let (dead, unconstrained, unread, claimed) = c.liveness();
    let direct = c.wires.iter().filter(|w| w.kind == "direct").count();
    let summary = obj(vec![
        ("version", s(VERSION)),
        ("kind", num(KIND as usize)),
        ("L", num(l)),
        ("w_pc", num(w_pc)),
        ("w_hi", num(h)),
        ("direct_bits", num(direct)),
        ("increment_bits", num(128)),
        ("committed_bits", num(direct + 128)),
        ("f2_rows", count("f2_rows")),
        ("f128_rows", count("f128_rows")),
        ("f2_nnz", count("f2_nnz")),
        ("f128_nnz", count("f128_nnz")),
        ("by_kind", count("by_kind")),
        (
            "liveness",
            obj(vec![
                ("dead_direct", num(dead.len())),
                ("unconstrained_direct", num(unconstrained.len())),
                ("unread_nonconstant", num(unread.len())),
                ("external_claimed_direct", num(claimed)),
            ]),
        ),
    ]);
    let artifacts: Vec<(&'static str, Vec<u8>)> = vec![
        ("matrices.json", em.dump()),
        ("dag.json", dag.dump()),
        ("layout.json", lay.dump()),
        ("rom-schema.json", schema.dump()),
        ("block-manifest.json", manifest_blocks.dump()),
        ("counts.json", summary.dump()),
    ];
    let manifest = obj(vec![
        ("version", s(VERSION)),
        ("kind", num(KIND as usize)),
        ("L", num(l)),
        ("w_pc", num(w_pc)),
        ("w_hi", num(h)),
        ("a_mode", num(A_MODE as usize)),
        ("artifacts", Json::Obj(artifacts.iter().map(|(n, b)| (n.to_string(), s(&sha256_hex(b)))).collect())),
        ("parametric_description", s(&hex(&parametric_description_digest()))),
        ("admitted", Json::Bool(false)),
    ]);
    debug_assert_eq!(ARTIFACTS.len(), artifacts.len());
    let raw = c.raw(&packed, &blocks);
    Ok((Instance { l, w_pc, artifacts, manifest: manifest.dump() }, raw))
}

#[derive(serde::Deserialize)]
struct GridFile {
    version: String,
    parametric_description: GridPd,
    instances: Vec<GridInstance>,
}

#[derive(serde::Deserialize)]
struct GridPd {
    digest: String,
    sources: Vec<(String, String)>,
}

#[derive(serde::Deserialize)]
struct GridInstance {
    #[serde(rename = "L")]
    l: usize,
    w_pc: usize,
    artifacts: BTreeMap<String, String>,
    manifest_sha256: String,
    manifest_digest: String,
}

fn grid() -> &'static Result<GridFile, String> {
    static G: std::sync::OnceLock<Result<GridFile, String>> = std::sync::OnceLock::new();
    G.get_or_init(|| {
        let g: GridFile = serde_json::from_str(GRID).map_err(|e| format!("grid.json: {e}"))?;
        if g.version != VERSION {
            return Err("grid.json is another generator version".into());
        }
        let sources: Vec<_> = SOURCES.iter().map(|(p, b)| (p.to_string(), sha256_hex(b))).collect();
        if g.parametric_description.sources != sources || g.parametric_description.digest != hex(&parametric_description_digest()) {
            return Err("the embedded generator sources differ from grid.json's parametric description".into());
        }
        Ok(g)
    })
}

/// Validate each instance's artifacts and manifest against the authenticated generator grid.
pub fn check_against_grid(inst: &Instance) -> Result<(), String> {
    let g = grid().as_ref().map_err(|e| e.clone())?;
    let row = g.instances.iter().find(|r| r.l == inst.l && r.w_pc == inst.w_pc).ok_or("grid.json has no such instance")?;
    for (name, bytes) in &inst.artifacts {
        if row.artifacts.get(*name).map(String::as_str) != Some(sha256_hex(bytes).as_str()) {
            return Err(format!("instance (L {}, w_pc {}): {name} differs from the generator's", inst.l, inst.w_pc));
        }
    }
    if row.manifest_sha256 != sha256_hex(&inst.manifest) || row.manifest_digest != hex(&inst.manifest_digest()) {
        return Err(format!("instance (L {}, w_pc {}): manifest differs from the generator's", inst.l, inst.w_pc));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[ignore = "regenerates all 352 circuit manifests"]
    /// Every instance's artifacts equal the generator's record, and the circuit [`instance`] builds directly equals
    /// the one its artifacts describe.
    fn every_instance_equals_the_generator() {
        for l in L_RANGE {
            for w_pc in W_PC_RANGE {
                let (inst, raw) = instance(l, w_pc).unwrap();
                check_against_grid(&inst).unwrap();
                let text = |name| std::str::from_utf8(inst.artifact(name)).unwrap();
                let parsed = RawCircuit::parse(text("matrices.json"), text("dag.json"), text("layout.json"));
                assert!(
                    crate::zkvm::circuit::Circuit::from_raw(raw) == crate::zkvm::circuit::Circuit::from_raw(parsed),
                    "(L {l}, w_pc {w_pc}): the built circuit differs from its artifacts"
                );
            }
        }
    }
}
