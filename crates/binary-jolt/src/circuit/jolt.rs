//! Kind-1 (Jolt EEI) CPU circuits, instantiated from the parametric description (specs/binary-jolt/jolt.md J4.1
//! item 6 and J4.4; J9.1).
//!
//! The parametric description is the kind-1 generator `tools/protocol/cpu/{datapath_jolt, layout_jolt, emit_jolt}.py`
//! with the RV64IMAC protocol and T72 modules it imports. This module is its port: [`instance`] builds, for an admitted (L, w_pc),
//! the same circuit with the same builder rules (T72's `circuit.py`: linear forms, product folding and CSE, packed
//! F128 groups with first-fit bins) and emits the same artifacts byte for byte (Python's `json.dumps(indent=1,
//! sort_keys=True)` plus a newline). [`Circuit::jolt`](super::Circuit::jolt) parses them with the RV64IMAC loader.
//!
//! Instantiation is fail-closed: every instance's artifact SHA-256s, its manifest digest and the description's digest
//! (computed here over the embedded generator sources) must equal the generator's committed record,
//! `artifacts/protocol/cpu-jolt/grid.json`. The test `every_instance_equals_the_generator` checks all 352 pairs.
//!
//! The kind-1 circuit manifest of the parameter set (J4.1 item 6) is [`circuit_manifest_digest`].

use sha2::Digest;
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::fmt::Write as _;

pub const VERSION: &str = "magnetar-jolt-kind1-cpu-proto";
pub const KIND: u8 = 1;
/// Kind 1 admits only A mode 1 (RV64A as Jolt, J4.1 item 4).
pub const A_MODE: u8 = 1;
/// RAM_START (J5.3): the code window starts here (J9.1).
pub const CODE_BASE: u64 = 1 << 31;
/// J8.4: 128 register cells.
pub const REG_BITS: usize = 7;
/// J14.3: L in [17, 32].
pub const L_RANGE: std::ops::RangeInclusive<usize> = 17..=32;
/// J9.1: w_pc = w_f + 1 with w_f in [8, 29].
pub const W_PC_RANGE: std::ops::RangeInclusive<usize> = 9..=30;
const PC_LO: usize = 16;
/// Packed F128 rows hold at most 64 members (datapath_jolt.Circuit; Spartan's word kernel).
const PACK: usize = 64;
const MOP_WIDTH: usize = 16;
const M_OPS: usize = 13;
/// The RV64IMAC protocol's twelve result modes, then C's ADVICE and ANDN (J11.4).
pub const MODES: [&str; 14] =
    ["ADD", "ADDW", "LT", "AND", "OR", "XOR", "IMM", "TARGET", "LINK", "SHIFT", "SHIFTW", "LOAD", "ADVICE", "ANDN"];
const ROUTER_FIELDS: [(&str, usize); 3] = [("q_kind", 8), ("q_st", 4), ("q_ld", 7)];

const PD_TAG: &[u8] = b"magnetar/jolt/cpu-parametric-description";
const MANIFEST_TAG: &[u8] = b"magnetar/jolt/circuit-manifest";
const ARTIFACTS: [&str; 6] = ["matrices.json", "dag.json", "layout.json", "rom-schema.json", "block-manifest.json", "counts.json"];

/// The parametric description's sources, in `emit_jolt.PARAMETRIC_SOURCES` order (repository paths and bytes).
const SOURCES: [(&str, &[u8]); 10] = [
    ("tools/protocol/cpu/datapath_jolt.py", include_bytes!("../../../../tools/protocol/cpu/datapath_jolt.py")),
    ("tools/protocol/cpu/layout_jolt.py", include_bytes!("../../../../tools/protocol/cpu/layout_jolt.py")),
    ("tools/protocol/cpu/emit_jolt.py", include_bytes!("../../../../tools/protocol/cpu/emit_jolt.py")),
    ("tools/protocol/cpu/datapath_rv64imac.py", include_bytes!("../../../../tools/protocol/cpu/datapath_rv64imac.py")),
    ("tools/protocol/base/circuit.py", include_bytes!("../../../../tools/protocol/base/circuit.py")),
    ("tools/protocol/base/datapath.py", include_bytes!("../../../../tools/protocol/base/datapath.py")),
    ("tools/protocol/base/microcode.py", include_bytes!("../../../../tools/protocol/base/microcode.py")),
    ("tools/protocol/base/onecycle_datapath.py", include_bytes!("../../../../tools/protocol/base/onecycle_datapath.py")),
    ("tools/protocol/base/onecycle_microcode.py", include_bytes!("../../../../tools/protocol/base/onecycle_microcode.py")),
    ("tools/protocol/base/onecycle_router.py", include_bytes!("../../../../tools/protocol/base/onecycle_router.py")),
];

/// The generator's record of every instance (`emit_jolt.py grid`).
const GRID: &str = include_str!("../../../../artifacts/protocol/cpu-jolt/grid.json");

fn sha256_hex(bytes: &[u8]) -> String {
    sha2::Sha256::digest(bytes).iter().map(|b| format!("{b:02x}")).collect()
}

fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

pub fn w_hi(w_pc: usize) -> usize {
    if w_pc <= PC_LO {
        0
    } else {
        (w_pc - PC_LO).next_power_of_two()
    }
}

pub fn check_params(l: usize, w_pc: usize) -> Result<(), String> {
    if !L_RANGE.contains(&l) {
        return Err(format!("kind 1 admits L in [17, 32], not {l}"));
    }
    if !W_PC_RANGE.contains(&w_pc) {
        return Err(format!("kind 1 admits w_pc in [9, 30], not {w_pc}"));
    }
    Ok(())
}

/// The kind-1 W vector (J9.1), normative order.
pub fn w_fields(w_pc: usize) -> Vec<(&'static str, usize)> {
    vec![
        ("live", 1), ("strap", 1), ("scause", 4), ("ebreak", 1), ("last", 1),
        ("ra1", REG_BITS), ("ra2", REG_BITS), ("wd", REG_BITS),
        ("use_imm", 1), ("sub", 1), ("sgn", 1), ("jump", 1), ("jalr", 1), ("br_eq", 1), ("br_lt", 1), ("br_inv", 1),
        ("mem", 1), ("store", 1), ("ld", 1), ("m1", 1), ("m2", 1), ("m3", 1),
        ("mode", MODES.len()), ("xr", 1), ("odd", 1), ("halt_ok", 1),
        ("imm", 64), ("pc4", w_pc + 1), ("target", w_pc + 1), ("mop", MOP_WIDTH),
    ]
}

// ---------------------------------------------------------------------------------------------------------------
// The interface for the other kind-1 lanes: roles, plane inputs and committed components (first drop, plan W1)
// ---------------------------------------------------------------------------------------------------------------

/// Segment names of the kind-1 CPU circuit ([`Circuit::jolt`](super::Circuit::jolt)). Every role of the RV64IMAC protocol's
/// `columns::roles` keeps its name and meaning in kind 1 (xa, b, offset, memory_access, ra1, ra2, wa, ramaddr, the
/// state words, the ports, mcov); the widths that change are ra1, ra2, wa (7 bits, J8.4) and ramaddr (L bits, J6.1).
/// Kind 1 adds the high PC bits and has no `public.output`.
pub mod roles {
    pub use crate::columns::roles::*;
    /// pc_F[16 : 16 + w_hi], the committed D.pc_hi; absent when w_hi = 0 (w_pc <= 16).
    pub const PC_HI: &str = "c0.state.pc_hi";
    /// The next state (virtual, Next's): pc_F[0:16], pc_F[16:16 + w_hi], halt, cause.
    pub const NEXT_PC: &str = "next.pc";
    pub const NEXT_PC_HI: &str = "next.pc_hi";
    pub const NEXT_HALT: &str = "next.halt";
    pub const NEXT_CAUSE: &str = "next.cause";
    /// The fetched row's W fields: `c0.rom.<field>` for each field of [`w_fields`](super::w_fields), J9.1's order.
    pub const ROM_PREFIX: &str = "c0.rom.";
    /// The mode guards (14 modes, then m_any) and the static cause (virtual-defined, DL-C's).
    pub const MODE_GUARD: &str = "c0.mode_guard";
    pub const STATIC_CAUSE: &str = "c0.static_cause";
}

/// One per-cycle input of the kind-1 planes: what a witness source fills (`witness::InputSource`) at every cycle. Every
/// other column is defined from these (`Circuit::defs`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PlaneInput {
    pub name: String,
    pub width: usize,
    pub what: &'static str,
}

/// The kind-1 circuit's per-cycle inputs for w_pc, in `Circuit::inputs` order: the state (D.pc, D.pc_hi, D.halt,
/// D.cause), the next state, the W fields of the row at pc_F[1 : w_pc] (J9.1's order), the five virtual ports and
/// mcov. Independent of L.
pub fn plane_inputs(w_pc: usize) -> Vec<PlaneInput> {
    let mut out = Vec::new();
    let mut push = |name: String, width: usize, what: &'static str| out.push(PlaneInput { name, width, what });
    for (prefix, what) in [("c0.state", "state at the cycle (committed)"), ("next", "state after the cycle (Next's)")] {
        for (f, w) in state_fields(w_pc) {
            push(format!("{prefix}.{f}"), w, what);
        }
    }
    for (f, w) in w_fields(w_pc) {
        push(format!("{}{f}", roles::ROM_PREFIX), w, "W field of the fetched row (Shout's)");
    }
    for (port, what) in [
        ("c0.rv1", "register value read on port 1 (register Twist's)"),
        ("c0.rv2", "register value read on port 2 (register Twist's)"),
        ("c0.wv", "register value written (register Twist's)"),
        ("c0.rx", "shift Router result"),
        ("c0.ly", "load Router result"),
    ] {
        push(port.to_string(), 64, what);
    }
    push("c0.mcov".to_string(), 1, "M coverage parity (the M Router's)");
    out
}

/// The committed per-cycle components of the kind-1 circuit for w_pc, in z-base order, as (z block, bits): D.rest0,
/// D.pc, D.rest1, D.pc_hi at its place by w_hi, D.cause, D.rest2, D.halt, D.rest3, then the two increments; 232 + w_hi
/// bits in all (J9.1, J10.2).
pub fn cpu_components(w_pc: usize) -> Vec<(&'static str, usize)> {
    let h = w_hi(w_pc);
    let mut v: Vec<(&'static str, usize)> = vec![
        ("direct.rest0", 64),
        ("direct.state.pc", 16),
        ("direct.rest1", 16),
        ("direct.state.cause", 4),
        ("direct.rest2", 2),
        ("direct.state.halt", 1),
        ("direct.rest3", 1),
    ];
    if h > 0 {
        let after = match h {
            16 | 8 => "direct.rest1",
            4 => "direct.state.cause",
            2 => "direct.rest2",
            _ => "direct.rest3",
        };
        let at = v.iter().position(|(n, _)| *n == after).expect("block") + 1;
        v.insert(at, ("direct.state.pc_hi", h));
    }
    v.push(("increment.register", 64));
    v.push(("increment.ram", 64));
    v
}

// ---------------------------------------------------------------------------------------------------------------
// JSON: the artifacts' encoding (Python json.dumps(value, indent=1, sort_keys=True) followed by "\n", ASCII)
// ---------------------------------------------------------------------------------------------------------------

#[derive(Clone, Debug)]
pub enum Json {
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
    fn write(&self, indent: usize, out: &mut String) {
        match self {
            Json::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
            Json::Num(n) => {
                let _ = write!(out, "{n}");
            }
            Json::Int(n) => {
                let _ = write!(out, "{n}");
            }
            Json::Str(x) => quote(x, out),
            Json::Arr(a) if a.is_empty() => out.push_str("[]"),
            Json::Obj(m) if m.is_empty() => out.push_str("{}"),
            Json::Arr(a) => {
                out.push('[');
                for (i, x) in a.iter().enumerate() {
                    if i > 0 {
                        out.push(',');
                    }
                    newline(indent + 1, out);
                    x.write(indent + 1, out);
                }
                newline(indent, out);
                out.push(']');
            }
            Json::Obj(m) => {
                out.push('{');
                for (i, (k, x)) in m.iter().enumerate() {
                    if i > 0 {
                        out.push(',');
                    }
                    newline(indent + 1, out);
                    quote(k, out);
                    out.push_str(": ");
                    x.write(indent + 1, out);
                }
                newline(indent, out);
                out.push('}');
            }
        }
    }

    /// The artifact bytes.
    pub fn dump(&self) -> Vec<u8> {
        let mut out = String::new();
        self.write(0, &mut out);
        out.push('\n');
        out.into_bytes()
    }
}

fn newline(indent: usize, out: &mut String) {
    out.push('\n');
    for _ in 0..indent {
        out.push(' ');
    }
}

fn quote(x: &str, out: &mut String) {
    out.push('"');
    for ch in x.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 || !c.is_ascii() => panic!("artifact strings are printable ASCII"),
            c => out.push(c),
        }
    }
    out.push('"');
}

// ---------------------------------------------------------------------------------------------------------------
// The builder (T72's circuit.py): bits are F2 linear forms over column ids (sorted, deduplicated); column 0 is 1
// ---------------------------------------------------------------------------------------------------------------

type Bit = Vec<usize>;
type Word = Vec<Bit>;

fn one() -> Bit {
    vec![0]
}

fn xor2(a: &Bit, b: &Bit) -> Bit {
    let (mut i, mut j, mut out) = (0, 0, Vec::with_capacity(a.len() + b.len()));
    while i < a.len() && j < b.len() {
        match a[i].cmp(&b[j]) {
            std::cmp::Ordering::Less => {
                out.push(a[i]);
                i += 1;
            }
            std::cmp::Ordering::Greater => {
                out.push(b[j]);
                j += 1;
            }
            std::cmp::Ordering::Equal => {
                i += 1;
                j += 1;
            }
        }
    }
    out.extend_from_slice(&a[i..]);
    out.extend_from_slice(&b[j..]);
    out
}

fn xor(items: &[&Bit]) -> Bit {
    items.iter().fold(Vec::new(), |acc, b| xor2(&acc, b))
}

fn xor1(items: &[&Bit]) -> Bit {
    xor2(&one(), &xor(items))
}

fn wxor(a: &[Bit], b: &[Bit]) -> Word {
    assert_eq!(a.len(), b.len(), "word width mismatch");
    a.iter().zip(b).map(|(x, y)| xor2(x, y)).collect()
}

fn zeros(width: usize) -> Word {
    vec![Vec::new(); width]
}

fn konst(value: u64, width: usize) -> Word {
    (0..width).map(|i| if i < 64 && value >> i & 1 == 1 { one() } else { Vec::new() }).collect()
}

fn zext(word: &[Bit], width: usize) -> Word {
    let mut w = word.to_vec();
    w.resize(width.max(word.len()), Vec::new());
    w
}

fn sext(word: &[Bit], bits: usize, width: usize) -> Word {
    let mut w = word[..bits].to_vec();
    while w.len() < width {
        w.push(word[bits - 1].clone());
    }
    w
}

fn cat(a: &[Bit], b: &[Bit]) -> Word {
    a.iter().chain(b).cloned().collect()
}

struct Wire {
    name: String,
    kind: &'static str,
    owner: String,
    segment: String,
    bit: usize,
}

struct Seg {
    kind: &'static str,
    owner: String,
    ids: Vec<usize>,
}

enum VDef {
    Prod(Bit, Bit, Bit),
    Select(Vec<(Bit, Bit)>),
}

struct ClaimRec {
    owner: String,
    role: String,
    columns: Vec<usize>,
    note: String,
}

type Group = (Bit, Vec<(String, Vec<(Bit, Bit)>)>);
/// A packed F128 row in the making: (label, members) pieces of at most PACK members in total.
type Bin<'a> = Vec<(&'a str, &'a [(Bit, Bit)])>;

struct Builder {
    name: String,
    wires: Vec<Wire>,
    segments: HashMap<String, Seg>,
    f2: Vec<(Bit, Bit, Bit, String)>,
    groups: Vec<Group>,
    group_index: HashMap<Bit, usize>,
    defs: Vec<(usize, Bit, Bit, Bit)>,
    selector_defs: HashMap<usize, Vec<(Bit, Bit)>>,
    defined: BTreeSet<usize>,
    vdefs: HashMap<usize, VDef>,
    claims: Vec<ClaimRec>,
    folded: BTreeMap<&'static str, usize>,
    cse: HashMap<(Bit, Bit), (usize, Bit)>,
}

impl Builder {
    fn new(name: String) -> Self {
        let mut segments = HashMap::new();
        segments.insert("one".to_string(), Seg { kind: "const", owner: "public".into(), ids: vec![0] });
        Builder {
            name,
            wires: vec![Wire { name: "one".into(), kind: "const", owner: "public".into(), segment: "one".into(), bit: 0 }],
            segments,
            f2: Vec::new(),
            groups: Vec::new(),
            group_index: HashMap::new(),
            defs: Vec::new(),
            selector_defs: HashMap::new(),
            defined: BTreeSet::new(),
            vdefs: HashMap::new(),
            claims: Vec::new(),
            folded: BTreeMap::new(),
            cse: HashMap::new(),
        }
    }

    fn fold(&mut self, what: &'static str) {
        *self.folded.entry(what).or_insert(0) += 1;
    }

    fn word(&mut self, name: &str, width: usize, kind: &'static str, owner: &str) -> Word {
        assert!(!self.segments.contains_key(name), "duplicate segment {name}");
        let mut ids = Vec::with_capacity(width);
        for bit in 0..width {
            ids.push(self.wires.len());
            let wname = if width > 1 { format!("{name}[{bit}]") } else { name.to_string() };
            self.wires.push(Wire { name: wname, kind, owner: owner.into(), segment: name.into(), bit });
        }
        let w = ids.iter().map(|&i| vec![i]).collect();
        self.segments.insert(name.to_string(), Seg { kind, owner: owner.into(), ids });
        w
    }

    fn ids(&self, name: &str) -> Vec<usize> {
        self.segments[name].ids.clone()
    }

    fn prod(&mut self, a: &Bit, b: &Bit, name: &str, offset: &Bit, owner: &str) -> Bit {
        if a.is_empty() || b.is_empty() {
            self.fold("product_zero");
            return offset.clone();
        }
        if *a == one() || *b == one() || a == b {
            self.fold("product_linear");
            return xor2(if *a == one() { b } else { a }, offset);
        }
        if xor2(a, b) == one() {
            self.fold("product_complement");
            return offset.clone();
        }
        let key = if a <= b { (a.clone(), b.clone()) } else { (b.clone(), a.clone()) };
        if let Some((column, old)) = self.cse.get(&key).cloned() {
            self.fold("product_cse");
            return xor2(&xor2(&vec![column], &old), offset);
        }
        let column = self.word(name, 1, "direct", owner)[0][0];
        self.cse.insert(key, (column, offset.clone()));
        self.defs.push((column, a.clone(), b.clone(), offset.clone()));
        self.defined.insert(column);
        self.f2.push((a.clone(), b.clone(), xor2(&vec![column], offset), name.to_string()));
        vec![column]
    }

    fn group(&mut self, guard: Bit, label: String, members: Vec<(Bit, Bit)>) {
        let i = match self.group_index.get(&guard) {
            Some(&i) => i,
            None => {
                self.groups.push((guard.clone(), Vec::new()));
                self.group_index.insert(guard, self.groups.len() - 1);
                self.groups.len() - 1
            }
        };
        self.groups[i].1.push((label, members));
    }

    fn define(&mut self, name: &str, guard: &Bit, x: &[Bit], owner: &str) -> Word {
        let offset = zeros(x.len());
        let w = self.word(name, x.len(), "direct", owner);
        let mut members = Vec::new();
        for (k, column) in self.ids(name).into_iter().enumerate() {
            self.defs.push((column, guard.clone(), x[k].clone(), offset[k].clone()));
            self.defined.insert(column);
            if !guard.is_empty() {
                members.push((x[k].clone(), xor2(&w[k], &offset[k])));
            } else {
                members.push((offset[k].clone(), w[k].clone()));
            }
        }
        let g = if guard.is_empty() { one() } else { guard.clone() };
        self.group(g, format!("define:{name}"), members);
        w
    }

    fn require(&mut self, guard: &Bit, x: &[Bit], y: &[Bit], label: &str) {
        assert_eq!(x.len(), y.len(), "width mismatch in {label}");
        if guard.is_empty() {
            self.fold("vacuous_guard");
            return;
        }
        let mut members = Vec::new();
        for (xk, yk) in x.iter().zip(y) {
            if xk.is_empty() && yk.is_empty() {
                self.fold("trivial_member");
                continue;
            }
            if *guard == one() && xk == yk {
                self.fold("trivial_member");
                continue;
            }
            assert!(!(*guard == one() && xor2(xk, yk) == one()), "constant-false constraint {label}");
            members.push((xk.clone(), yk.clone()));
        }
        if !members.is_empty() {
            self.group(guard.clone(), label.to_string(), members);
        }
    }

    fn vdefine(&mut self, name: &str, guard: &Bit, x: &[Bit], offset: Option<&[Bit]>, owner: &str) -> Word {
        let offset = offset.map(|o| o.to_vec()).unwrap_or_else(|| zeros(x.len()));
        assert_eq!(offset.len(), x.len(), "offset width mismatch");
        let w = self.word(name, x.len(), "virtual", owner);
        for (k, column) in self.ids(name).into_iter().enumerate() {
            self.defs.push((column, guard.clone(), x[k].clone(), offset[k].clone()));
            self.defined.insert(column);
            self.vdefs.insert(column, VDef::Prod(guard.clone(), x[k].clone(), offset[k].clone()));
        }
        w
    }

    fn vprod_word(&mut self, name: &str, a: &[Bit], b: &[Bit], owner: &str) -> Word {
        let w = self.word(name, a.len(), "virtual", owner);
        for (k, column) in self.ids(name).into_iter().enumerate() {
            self.defs.push((column, a[k].clone(), b[k].clone(), Vec::new()));
            self.defined.insert(column);
            self.vdefs.insert(column, VDef::Prod(a[k].clone(), b[k].clone(), Vec::new()));
        }
        w
    }

    fn vselect(&mut self, name: &str, cases: &[(Bit, Word)], owner: &str) -> Word {
        let width = cases[0].1.len();
        let w = self.word(name, width, "virtual", owner);
        for (bit, column) in self.ids(name).into_iter().enumerate() {
            let sel: Vec<(Bit, Bit)> = cases.iter().map(|(g, x)| (g.clone(), x[bit].clone())).collect();
            self.selector_defs.insert(column, sel.clone());
            self.defs.push((column, Vec::new(), Vec::new(), Vec::new()));
            self.defined.insert(column);
            self.vdefs.insert(column, VDef::Select(sel));
        }
        w
    }

    fn claim(&mut self, owner: &str, role: &str, word: &[Bit], note: &str) {
        let columns: Vec<usize> = word
            .iter()
            .map(|b| {
                assert_eq!(b.len(), 1, "expected single-column bits");
                b[0]
            })
            .collect();
        assert!(columns.iter().all(|&c| self.wires[c].kind == "direct" || self.vdefs.contains_key(&c)), "{owner}/{role} must read direct columns only");
        self.claims.push(ClaimRec { owner: owner.into(), role: role.into(), columns, note: note.into() });
    }

    fn f128_rows(&self) -> Vec<Json> {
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
                    labels.push(Json::Arr(vec![s(label), num(k), num(piece.len())]));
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
                let sparse = |m: &BTreeMap<usize, u128>| {
                    Json::Arr(m.iter().filter(|(_, &v)| v != 0).map(|(&c, &v)| Json::Arr(vec![num(c), Json::Num(v)])).collect())
                };
                rows.push(obj(vec![
                    ("labels", Json::Arr(labels)),
                    ("members", num(k)),
                    ("A", Json::Arr(guard.iter().map(|&c| Json::Arr(vec![num(c), num(1)])).collect())),
                    ("B", sparse(&cb)),
                    ("C", sparse(&cc)),
                ]));
            }
        }
        rows
    }

    /// `Circuit.emit()`: the matrices artifact.
    fn emit(&self) -> Json {
        let f2: Vec<Json> = self
            .f2
            .iter()
            .map(|(a, b, c, label)| obj(vec![("label", s(label)), ("A", arr_n(a)), ("B", arr_n(b)), ("C", arr_n(c))]))
            .collect();
        let f128 = self.f128_rows();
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
        let nnz = |r: &Json, key: &str| match r {
            Json::Obj(m) => match &m[key] {
                Json::Arr(a) => a.len(),
                _ => 0,
            },
            _ => 0,
        };
        let f128_nnz: usize = f128.iter().map(|r| nnz(r, "A") + nnz(r, "B") + nnz(r, "C")).sum();
        let f128_members: usize = f128
            .iter()
            .map(|r| match r {
                Json::Obj(m) => match m["members"] {
                    Json::Num(n) => n as usize,
                    _ => 0,
                },
                _ => 0,
            })
            .sum();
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

    /// `Circuit.liveness()`: (dead_direct, unconstrained_direct, unread_nonconstant, external_claimed_direct).
    fn liveness(&self) -> (Vec<String>, Vec<String>, Vec<String>, usize) {
        let mut uses: HashMap<usize, usize> = HashMap::new();
        let add = |f: &Bit, n: usize, uses: &mut HashMap<usize, usize>| {
            for &c in f {
                *uses.entry(c).or_insert(0) += n;
            }
        };
        for (a, b, c, _) in &self.f2 {
            add(a, 1, &mut uses);
            add(b, 1, &mut uses);
            add(c, 1, &mut uses);
        }
        for (guard, chunks) in &self.groups {
            let n: usize = chunks.iter().map(|(_, m)| m.len()).sum();
            add(guard, n, &mut uses);
            for (_, members) in chunks {
                for (x, y) in members {
                    add(x, 1, &mut uses);
                    add(y, 1, &mut uses);
                }
            }
        }
        for d in self.vdefs.values() {
            match d {
                VDef::Prod(g, x, o) => {
                    add(g, 1, &mut uses);
                    add(x, 1, &mut uses);
                    add(o, 1, &mut uses);
                }
                VDef::Select(cases) => {
                    for (g, x) in cases {
                        add(g, 1, &mut uses);
                        add(x, 1, &mut uses);
                    }
                }
            }
        }
        let claimed: BTreeSet<usize> = self.claims.iter().flat_map(|c| c.columns.iter().copied()).collect();
        let (mut dead, mut unconstrained, mut unread) = (Vec::new(), Vec::new(), Vec::new());
        for (i, w) in self.wires.iter().enumerate().skip(1) {
            let u = uses.get(&i).copied().unwrap_or(0);
            if w.kind == "direct" {
                if self.defined.contains(&i) && u < 2 && !claimed.contains(&i) {
                    dead.push(w.name.clone());
                }
                if !self.defined.contains(&i) && u == 0 {
                    unconstrained.push(w.name.clone());
                }
            } else if u == 0 && !claimed.contains(&i) {
                unread.push(w.name.clone());
            }
        }
        (dead, unconstrained, unread, claimed.len())
    }
}

// ---------------------------------------------------------------------------------------------------------------
// The kind-1 cycle (datapath_jolt.build_cycle)
// ---------------------------------------------------------------------------------------------------------------

fn state_fields(w_pc: usize) -> Vec<(&'static str, usize)> {
    let h = w_hi(w_pc);
    let mut v = vec![("pc", PC_LO)];
    if h > 0 {
        v.push(("pc_hi", h));
    }
    v.push(("halt", 1));
    v.push(("cause", 4));
    v
}

fn state(c: &mut Builder, prefix: &str, kind: &'static str, owner: &str, w_pc: usize) -> HashMap<&'static str, Word> {
    state_fields(w_pc).into_iter().map(|(name, width)| (name, c.word(&format!("{prefix}.{name}"), width, kind, owner))).collect()
}

fn pc_word(st: &HashMap<&'static str, Word>) -> Word {
    match st.get("pc_hi") {
        Some(hi) => cat(&st["pc"], hi),
        None => st["pc"].clone(),
    }
}

fn build_cycle(c: &mut Builder, st: &HashMap<&'static str, Word>, nx: &HashMap<&'static str, Word>, l: usize, w_pc: usize) {
    let p_w = PC_LO + w_hi(w_pc);
    let p = |name: &str| format!("c0.{name}");
    let mut rom: HashMap<&'static str, Word> = HashMap::new();
    for (name, width) in w_fields(w_pc) {
        let w = c.word(&p(&format!("rom.{name}")), width, "virtual", "code_shout");
        rom.insert(name, w);
    }
    let ports = [
        ("rv1", "register_twist"),
        ("rv2", "register_twist"),
        ("wv", "register_twist"),
        ("rx", "universal_shift_router"),
        ("ly", "load_router"),
    ];
    let mut port: HashMap<&'static str, Word> = HashMap::new();
    for (name, owner) in ports {
        let w = c.word(&p(name), 64, "virtual", owner);
        port.insert(name, w);
    }
    let bit = |name: &str| rom[name][0].clone();
    let pc = pc_word(st);
    let cause = st["cause"].clone();
    let halt = st["halt"][0].clone();
    let running = xor1(&[&halt]);
    let (rv1, rv2, wv) = (port["rv1"].clone(), port["rv2"].clone(), port["wv"].clone());

    // 1-4. Operands, adder, AND word, Eq64; xa with J11.4's xr term.
    let eq_mode = bit("br_eq");
    let xa = c.vselect(&p("xa"), &[(xor1(&[&eq_mode]), rv1.clone()), (bit("xr"), rv2.clone())], "dl.operands");
    let b = c.vselect(
        &p("b"),
        &[(eq_mode.clone(), wxor(&rv1, &rv2)), (bit("use_imm"), rom["imm"].clone()), (xor1(&[&eq_mode, &bit("use_imm")]), rv2.clone())],
        "dl.operands",
    );
    let sub = xor(&[&bit("sub"), &eq_mode]);
    let sgn = bit("sgn");
    let mut carry = vec![sub.clone()];
    for i in 0..64 {
        let (mut ai, mut bi) = (xa[i].clone(), xor(&[&b[i], &sub]));
        if i == 63 {
            ai = xor(&[&ai, &sgn]);
            bi = xor(&[&bi, &sgn]);
        }
        let ci = carry[i].clone();
        let next = c.prod(&xor(&[&ai, &ci]), &xor(&[&bi, &ci]), &p(&format!("carry[{}]", i + 1)), &ci, "aux");
        carry.push(next);
    }
    let sum: Word = (0..64).map(|i| xor(&[&xa[i], &b[i], &sub, &carry[i]])).collect();
    let offset = c.define(&p("offset"), &one(), &sum[..3], "aux");
    let lt = xor1(&[&carry[64]]);
    let andw = c.vprod_word(&p("and"), &xa, &b, "dl.and");
    let eq = carry[64].clone();

    // 5. Fetch and fault priority.
    let active = running.clone();
    let z = Vec::new();
    let f_static = c.prod(&active, &bit("strap"), &p("static_trap"), &z, "aux");
    let x = xor(&[&active, &f_static]);
    c.prod(&active, &bit("ebreak"), &p("ebreak_fires"), &z, "aux");
    let mis: Vec<Bit> = (0..3).map(|k| c.prod(&bit(&format!("m{}", k + 1)), &sum[k], &p(&format!("mem_misaligned[{k}]")), &z, "aux")).collect();
    let ok01 = c.prod(&xor1(&[&mis[0]]), &xor1(&[&mis[1]]), &p("mem_aligned01"), &z, "aux");
    let ok = c.prod(&ok01, &xor1(&[&mis[2]]), &p("mem_aligned"), &z, "aux");
    let f_mem = c.prod(&x, &xor1(&[&ok]), &p("mem_fault"), &z, "aux");
    let f_mem_store = c.prod(&f_mem, &bit("store"), &p("mem_fault_store"), &z, "aux");
    let beq = c.prod(&bit("br_eq"), &eq, &p("branch_eq"), &z, "aux");
    let blt = c.prod(&bit("br_lt"), &lt, &p("branch_lt"), &z, "aux");
    let ctl = xor(&[&bit("jump"), &bit("br_inv"), &beq, &blt]);
    let xc = c.prod(&x, &ctl, &p("control"), &z, "aux");
    let n = xor(&[&x, &f_mem]);
    let nl = c.prod(&n, &bit("last"), &p("retire"), &z, "aux");
    let g_ctl = xc;
    let g_jalr = c.prod(&g_ctl, &bit("jalr"), &p("retire_jalr"), &z, "aux");
    let g_mem = c.prod(&n, &bit("mem"), &p("memory_access"), &z, "aux");
    let m_any = xor(&rom["mop"][..M_OPS].iter().collect::<Vec<_>>());
    let mut guard_src = rom["mode"].clone();
    guard_src.push(m_any.clone());
    let gm = c.vdefine(&p("mode_guard"), &n, &guard_src, None, "dl.control");
    let mut we_src: Vec<&Bit> = rom["mode"].iter().collect();
    we_src.push(&m_any);
    let we = c.prod(&n, &xor(&we_src), &p("we"), &z, "aux");
    let trap = xor(&[&f_static, &f_mem]);

    // 6. Next state (J9.1).
    let pcn = pc_word(nx);
    let (cn, hn) = (nx["cause"].clone(), nx["halt"].clone());
    let ext = |w: &[Bit]| zext(&w[..w_pc], p_w);
    c.require(&xor1(&[&nl]), &wxor(&pcn, &pc), &zeros(p_w), &p("next.pc.hold"));
    let g_seq = xor(&[&nl, &g_ctl]);
    c.require(&g_seq, &wxor(&pcn, &ext(&rom["pc4"])), &zeros(p_w), &p("next.pc.sequential"));
    c.require(&g_seq, &rom["pc4"][w_pc..], &zeros(1), &p("next.pc.sequential_bound"));
    let g_static = xor(&[&g_ctl, &g_jalr]);
    c.require(&g_static, &wxor(&pcn, &ext(&rom["target"])), &zeros(p_w), &p("next.pc.static_target"));
    c.require(&g_static, &rom["target"][w_pc..], &zeros(1), &p("next.pc.static_target_bound"));
    let jalr_pc = zext(&cat(&konst(0, 1), &sum[1..w_pc]), p_w);
    c.require(&g_jalr, &wxor(&pcn, &jalr_pc), &zeros(p_w), &p("next.pc.jalr_target"));
    c.require(&g_jalr, &wxor(&sum[w_pc..], &konst(CODE_BASE >> w_pc, 64 - w_pc)), &zeros(64 - w_pc), &p("next.pc.jalr_target_bound"));
    c.require(&n, &[xor1(&[&bit("last")])], &zeros(1), &p("onecycle.final_phase"));
    c.require(&one(), &[xor(&[&halt, &trap])], &hn, &p("next.halt"));
    let scause = c.vdefine(&p("static_cause"), &active, &rom["scause"], None, "dl.control");
    let cause_next = vec![
        xor(&[&cause[0], &scause[0]]),
        xor(&[&cause[1], &scause[1], &f_mem_store]),
        xor(&[&cause[2], &scause[2], &f_mem]),
        xor(&[&cause[3], &scause[3]]),
    ];
    c.require(&one(), &cause_next, &cn, &p("next.cause"));
    c.require(&running, &cause, &zeros(4), &p("state.running_cause_zero"));
    c.f2.push((one(), xor(&[&pc[0], &bit("odd")]), Vec::new(), p("fetch.parity")));

    // 7. Register ports (7-bit addresses).
    let halt10: Word = (0..REG_BITS).map(|k| if (10 >> k) & 1 == 1 { halt.clone() } else { Vec::new() }).collect();
    let ra1 = c.vdefine(&p("ra1"), &active, &rom["ra1"], Some(&halt10), "dl.addresses");
    let ra2 = c.vdefine(&p("ra2"), &active, &rom["ra2"], None, "dl.addresses");
    c.require(&active, &[xor1(&[&bit("live")])], &zeros(1), &p("fetch.live_slot"));
    let wa = c.vdefine(&p("wa"), &we, &rom["wd"], None, "dl.addresses");
    c.require(&xor1(&[&we]), &wv, &zeros(64), &p("reg.wv_zero_without_write"));

    // 8-9. Results.
    let shiftz = port["rx"].clone();
    let lt_word = zext(std::slice::from_ref(&lt), 64);
    let or_word = wxor(&wxor(&xa, &b), &andw);
    let link = wxor(&zext(&rom["pc4"], 64), &konst(CODE_BASE, 64));
    let results: Vec<(&str, Word)> = vec![
        ("ADD", sum.clone()),
        ("ADDW", sext(&sum, 32, 64)),
        ("LT", lt_word),
        ("AND", andw.clone()),
        ("OR", or_word),
        ("XOR", wxor(&xa, &b)),
        ("IMM", rom["imm"].clone()),
        ("TARGET", zext(&rom["target"], 64)),
        ("LINK", link),
        ("SHIFT", shiftz.clone()),
        ("SHIFTW", sext(&shiftz, 32, 64)),
        ("LOAD", port["ly"].clone()),
        ("ANDN", wxor(&xa, &andw)),
    ];
    for (k, name) in MODES.iter().enumerate() {
        if *name == "ADVICE" {
            continue;
        }
        let r = &results.iter().find(|(m, _)| m == name).expect("mode result").1;
        c.require(&gm[k], &wxor(&wv, r), &zeros(64), &p(&format!("wv.mode.{name}")));
    }
    let mcov = c.word(&p("mcov"), 1, "virtual", "m_coverage");
    let g_m = gm[MODES.len()].clone();
    c.f2.push((g_m, xor1(&[&mcov[0]]), Vec::new(), "m.cover".to_string()));

    // 10. RAM word index (J6.1).
    let ramaddr = c.vdefine(&p("ramaddr"), &g_mem, &sum[3..3 + l], None, "dl.addresses");
    c.require(&g_mem, &sum[3 + l..], &zeros(61 - l), &p("ram.address_bound"));

    // Claims (the RV64IMAC protocol's, with the kind-1 widths).
    c.claim("universal_shift_router", &p("X_sh"), &xa, "direct shift source (alias of ALU operand A)");
    for (k, bk) in b.iter().enumerate().take(6) {
        c.claim("universal_shift_router", &p(&format!("amount[{k}]")), std::slice::from_ref(bk), "independent B_k evaluation");
    }
    c.claim("store_router+load_router", &p("offset"), &offset, "a(j) = sum[0:3], three direct copies");
    c.claim("store_router", &p("memory_access"), std::slice::from_ref(&g_mem), "gate of the store routing identity; Inc is zero without a normal access");
    for (name, w) in [("ra1", &ra1), ("ra2", &ra2), ("wa", &wa)] {
        c.claim("register_twist", &p(&format!("address.{name}")), w, "bit-decomposed register address");
    }
    c.claim("ram_twist", &p("address"), &ramaddr, "bit-decomposed window index (L bits)");
    c.claim("code_shout", &p("fetch.pc"), &pc[1..w_pc], "fetch index pc[1:w_f+1] (one row per halfword, J9.1)");
}

fn build(l: usize, w_pc: usize) -> Builder {
    let mut c = Builder::new(format!("magnetar-jolt-kind1-onecycle-L{l}-wpc{w_pc}"));
    let st = state(&mut c, "c0.state", "direct", "state", w_pc);
    let nx = state(&mut c, "next", "virtual", "next", w_pc);
    build_cycle(&mut c, &st, &nx, l, w_pc);
    for (name, _) in state_fields(w_pc) {
        c.claim("next+boundary", &format!("c0.state.{name}"), &st[name], "state-in read by the Next map and initial/final boundary");
    }
    c
}

// ---------------------------------------------------------------------------------------------------------------
// The layout (layout_jolt.segments) and the block manifest
// ---------------------------------------------------------------------------------------------------------------

struct LBlock {
    name: String,
    kind: &'static str,
    owner: String,
    columns: Vec<usize>,
    size: usize,
    base: usize,
}

const ROM1_SIZE: usize = 64;

fn split_pow2(columns: &[usize]) -> Vec<Vec<usize>> {
    let mut out = Vec::new();
    let mut rest = columns;
    while !rest.is_empty() {
        let size = 1usize << (usize::BITS - 1 - rest.len().leading_zeros());
        out.push(rest[..size].to_vec());
        rest = &rest[size..];
    }
    out
}

/// J9.1's bases (`layout_jolt.spec_bases`), which the layout must equal.
pub fn spec_bases(h: usize) -> BTreeMap<String, usize> {
    let mut e = BTreeMap::new();
    e.insert("virtual.rom0".to_string(), 0);
    for (k, name) in ["direct.rest0", "virtual.rom1", "virtual.rv1", "virtual.rv2", "virtual.wv", "virtual.rx", "virtual.ly", "virtual.xa", "virtual.b", "virtual.and"]
        .iter()
        .enumerate()
    {
        e.insert(name.to_string(), 128 + 64 * k);
    }
    e.insert("virtual.ramaddr".to_string(), 768);
    let mut base = 800usize;
    let pair = ["direct.state.pc_hi", "virtual.next.pc_hi"];
    let mut put = |names: Vec<&str>, size: usize, e: &mut BTreeMap<String, usize>| {
        base = base.div_ceil(size) * size;
        for name in names {
            e.insert(name.to_string(), base);
            base += size;
        }
    };
    let with = |v: &[&'static str], hh: usize| -> Vec<&'static str> {
        let mut v = v.to_vec();
        if h == hh {
            v.extend_from_slice(&pair);
        }
        v
    };
    put(with(&["direct.state.pc", "direct.rest1", "virtual.mode_guard", "virtual.next.pc"], 16), 16, &mut e);
    put(with(&["virtual.ra1", "virtual.ra2", "virtual.wa"], 8), 8, &mut e);
    put(with(&["direct.state.cause", "virtual.static_cause", "virtual.next.cause"], 4), 4, &mut e);
    put(with(&["direct.rest2"], 2), 2, &mut e);
    put(with(&["direct.state.halt", "direct.rest3", "virtual.next.halt", "const.one"], 1), 1, &mut e);
    put(vec!["virtual.rom3"], 16, &mut e);
    put(vec!["virtual.mcov"], 1, &mut e);
    e
}

fn layout(c: &Builder, w_pc: usize) -> Result<Vec<LBlock>, String> {
    let h = w_hi(w_pc);
    let ids = |name: &str| c.ids(name);
    let mut blocks: Vec<LBlock> = Vec::new();
    let mk = |name: &str, kind: &'static str, owner: &str, columns: Vec<usize>| LBlock { name: name.into(), kind, owner: owner.into(), size: columns.len().next_power_of_two(), columns, base: 0 };
    let mut used: BTreeSet<usize> = if h > 0 { ids("c0.state.pc_hi").into_iter().collect() } else { BTreeSet::new() };
    for (label, name) in [("direct.state.pc", "c0.state.pc"), ("direct.state.cause", "c0.state.cause"), ("direct.state.halt", "c0.state.halt")] {
        let cols = ids(name);
        used.extend(cols.iter().copied());
        blocks.push(mk(label, "direct", "mosaic", cols));
    }
    let rest: Vec<usize> = (0..c.wires.len()).filter(|&i| c.wires[i].kind == "direct" && !used.contains(&i)).collect();
    for (k, cols) in split_pow2(&rest).into_iter().enumerate() {
        blocks.push(mk(&format!("direct.rest{k}"), "direct", "mosaic", cols));
    }
    let mut rom: Vec<usize> = c.segments.iter().filter(|(n, _)| n.starts_with("c0.rom.") && n.as_str() != "c0.rom.mop").flat_map(|(_, sg)| sg.ids.iter().copied()).collect();
    rom.sort_unstable();
    let w_bits: usize = w_fields(w_pc).iter().map(|f| f.1).sum();
    if rom.len() != w_bits - MOP_WIDTH || rom.len() <= 128 || rom.len() > 128 + ROM1_SIZE {
        return Err("the ROM columns before mop are rom0 (128) and rom1 (at most 64)".into());
    }
    blocks.push(mk("virtual.rom0", "virtual", "code_shout", rom[..128].to_vec()));
    let mut rom1 = mk("virtual.rom1", "virtual", "code_shout", rom[128..].to_vec());
    rom1.size = ROM1_SIZE;
    blocks.push(rom1);
    for (name, owner) in [("c0.rv1", "register_twist"), ("c0.rv2", "register_twist"), ("c0.wv", "register_twist"), ("c0.rx", "universal_shift_router"), ("c0.ly", "load_router")] {
        blocks.push(mk(&format!("virtual.{}", &name[3..]), "virtual", owner, ids(name)));
    }
    for name in ["c0.xa", "c0.b", "c0.and", "c0.ramaddr", "c0.ra1", "c0.ra2", "c0.wa", "c0.mode_guard", "c0.static_cause"] {
        let owner = c.segments[name].owner.clone();
        blocks.push(mk(&format!("virtual.{}", &name[3..]), "virtual", &owner, ids(name)));
    }
    for part in ["pc", "cause", "halt"] {
        blocks.push(mk(&format!("virtual.next.{part}"), "virtual", "next", ids(&format!("next.{part}"))));
    }
    blocks.push(mk("const.one", "const", "public", vec![0]));
    let n_old = blocks.len();
    if h > 0 {
        blocks.push(mk("direct.state.pc_hi", "direct", "mosaic", ids("c0.state.pc_hi")));
        blocks.push(mk("virtual.next.pc_hi", "virtual", "next", ids("next.pc_hi")));
    }
    let n_sorted = blocks.len();
    blocks.push(mk("virtual.rom3", "virtual", "code_shout", ids("c0.rom.mop")));
    blocks.push(mk("virtual.mcov", "virtual", "m_coverage", ids("c0.mcov")));
    let mut covered: Vec<usize> = blocks.iter().flat_map(|b| b.columns.iter().copied()).collect();
    covered.sort_unstable();
    if covered != (0..c.wires.len()).collect::<Vec<_>>() {
        return Err("layout must cover every circuit column exactly once".into());
    }
    let mut order: Vec<usize> = (0..n_sorted).collect();
    order.sort_by_key(|&i| (std::cmp::Reverse(blocks[i].size), i >= n_old, i));
    order.extend(n_sorted..blocks.len());
    let mut base = 0usize;
    for &i in &order {
        let size = blocks[i].size;
        base = base.div_ceil(size) * size;
        blocks[i].base = base;
        base += size;
    }
    if base > 1 << 10 {
        return Err("layout exceeds the column space".into());
    }
    let mut placed: Vec<Option<LBlock>> = blocks.into_iter().map(Some).collect();
    let out: Vec<LBlock> = order.iter().map(|&i| placed[i].take().expect("placed once")).collect();
    let got: BTreeMap<String, usize> = out.iter().map(|b| (b.name.clone(), b.base)).collect();
    if got != spec_bases(h) {
        return Err("the kind-1 layout differs from J9.1's bases".into());
    }
    Ok(out)
}

// ---------------------------------------------------------------------------------------------------------------
// J13.3's claim lists (layout_jolt.claim_lists): [identifier, producer] in production order
// ---------------------------------------------------------------------------------------------------------------

/// One list of J13.3: (identifier as ledger-jolt.json "claim_lists" writes it, producing stage's pool tag).
pub type ClaimList = Vec<(String, &'static str)>;

fn zb_order(h: usize) -> Vec<&'static str> {
    let mut z = vec!["D.rest0", "D.pc", "D.rest1", "D.cause", "D.rest2", "D.halt", "D.rest3"];
    if h > 0 {
        let after = match h {
            16 | 8 => "D.rest1",
            4 => "D.cause",
            2 => "D.rest2",
            _ => "D.rest3",
        };
        let at = z.iter().position(|x| *x == after).expect("block") + 1;
        z.insert(at, "D.pc_hi");
    }
    z
}

fn mosaic_cpu_list(l: usize, w_pc: usize, u_present: bool) -> ClaimList {
    let (w_f, h) = (w_pc - 1, w_hi(w_pc));
    let mut out: ClaimList = zb_order(h).into_iter().map(|b| (format!("Spartan Z_b {b} (stage 3)"), "spartan")).collect();
    let mut state = vec!["D.pc"];
    if h > 0 {
        state.push("D.pc_hi");
    }
    state.extend(["D.cause", "D.halt"]);
    out.extend(state.iter().map(|b| (format!("Next {b}(r')"), "next")));
    out.extend(state.iter().map(|b| (format!("boundary {b}(0)"), "next")));
    out.push(("boundary D.halt(T-1)".into(), "next"));
    out.push(("store Inc_ram(nu_o || nu_t)".into(), "store"));
    out.push(("store memory_access(r'_t)".into(), "store"));
    if u_present {
        out.push(("RAM Twist U(rho1_o || r_k[0..d_U-3))".into(), "ram"));
        out.push(("RAM Twist U(rho2_o || r_k[0..d_U-3))".into(), "ram"));
    }
    out.extend(["rho1_o", "rho2_o", "r_o"].iter().map(|q| (format!("RAM Twist Inc_ram({q} || r')"), "ram")));
    for t in ["load", "store"] {
        out.extend((0..3).map(|i| (format!("Trees A D=4 {t} offset bit {i}"), "trees_a")));
    }
    out.extend((3..3 + l).map(|i| (format!("DL-A carry[{i}]"), "dl_a")));
    out.push(("DL-A memory_access".into(), "dl_a"));
    out.push(("register Twist Inc_reg(r_y[0..6) || r_t)".into(), "register"));
    out.extend(["r_y[0..6)", "xi_0..5", "kappa_6"].iter().map(|q| (format!("register Twist Inc_reg({q} || r')"), "register")));
    out.extend(["static_trap", "mem_fault", "halt", "we"].iter().map(|c| (format!("DL-C {c}"), "dl_c")));
    out.extend((1..=w_f).map(|i| (format!("Shout tree pc bit {i} ({})", if i < 16 { "D.pc" } else { "D.pc_hi" }), "shout")));
    out
}

/// Shout's gamma as (identifier, producer, ROM group).
fn shout_list(p_nonzero: bool) -> Vec<(&'static str, &'static str, &'static str)> {
    let mut out = vec![
        ("Spartan rom0 (stage 3)", "spartan", "rom0"),
        ("Spartan rom1 (stage 3)", "spartan", "rom1"),
        ("Spartan rom3 (stage 3)", "spartan", "rom3"),
        ("boundary rom.halt_ok at T-1 (stage 4)", "next", "rom0"),
        ("shift Router Q_kind (stage 5)", "routers", "q_kind"),
        ("load Router Q_ld (stage 5)", "routers", "q_ld"),
        ("store Router Q_st (stage 9)", "store", "q_st"),
        ("DL-A rom0 (stage 12)", "dl_a", "rom0"),
        ("DL-B rom0 (stage 13)", "dl_b", "rom0"),
    ];
    if p_nonzero {
        out.push(("M Router rom3 (stage 13, inside DL-B)", "dl_b", "rom3"));
    }
    out.push(("DL-C rom0 (stage 16)", "dl_c", "rom0"));
    out.push(("DL-C rom3 (stage 16)", "dl_c", "rom3"));
    out
}

/// Every list of J13.3 for the instance (L, w_pc), keyed as ledger-jolt.json's "claim_lists".
pub fn claim_lists(l: usize, w_pc: usize) -> BTreeMap<String, ClaimList> {
    let mut out = BTreeMap::new();
    out.insert("mosaic_cpu_without_U".to_string(), mosaic_cpu_list(l, w_pc, false));
    out.insert("mosaic_cpu_with_U".to_string(), mosaic_cpu_list(l, w_pc, true));
    let mut dl_a: ClaimList = vec![
        ("Spartan ramaddr Z_b (stage 3)".into(), "spartan"),
        ("RAM Twist acc_ld(r_t) (stage 10)".into(), "ram"),
        ("RAM Twist acc_st(r_t) (stage 10)".into(), "ram"),
    ];
    dl_a.extend((0..l).map(|i| (format!("Trees A ramaddr leaf bit {i} (stage 11, sent once for both trees)"), "trees_a")));
    out.insert("dl_a".to_string(), dl_a);
    let mut dl_c: ClaimList = ["mode_guard", "ra1", "ra2", "wa", "static_cause"].iter().map(|b| (format!("Spartan {b} Z_b"), "spartan")).collect();
    for a in ["ra1", "ra2", "wa"] {
        dl_c.extend((0..REG_BITS).map(|i| (format!("Trees B {a} leaf bit {i}"), "trees_b")));
    }
    out.insert("dl_c".to_string(), dl_c);
    out.insert(
        "trusted_advice_slot".to_string(),
        vec![("T(rho1_o || r_k[0..alpha_T)) (stage 10)".into(), "ram"), ("T(rho2_o || r_k[0..alpha_T)) (stage 10)".into(), "ram")],
    );
    for (tag, p) in [("P0", false), ("Pfull", true)] {
        let sh = shout_list(p);
        out.insert(format!("shout_{tag}"), sh.iter().map(|(c, by, _)| (c.to_string(), *by)).collect());
        let mut slot: ClaimList = vec![("Prog.img(rho1_o || r_k[0:M]) (stage 10)".into(), "ram"), ("Prog.img(rho2_o || r_k[0:M]) (stage 10)".into(), "ram")];
        slot.extend(sh.iter().enumerate().map(|(i, (c, _, g))| (format!("Prog.{g}(eta_{k} || r_k) = V_{k}: {c} (stage 17)", k = i + 1), "shout")));
        out.insert(format!("program_slot_{tag}"), slot);
    }
    out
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

/// One kind-1 instance: its artifacts (in [`ARTIFACTS`] order) and manifest, exactly as `emit_jolt.instance` writes them.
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
        crate::statement::digest_bytes(&self.manifest)
    }
}

/// The parametric description's digest (J4.1 item 6) over the embedded generator sources.
pub fn parametric_description_digest() -> [u8; 32] {
    let mut parts: Vec<&[u8]> = vec![VERSION.as_bytes()];
    for (path, bytes) in SOURCES.iter() {
        parts.push(path.as_bytes());
        parts.push(bytes);
    }
    crate::statement::digest_framed(PD_TAG, &parts)
}

/// The kind-1 circuit manifest digest of the parameter set (J4.1 item 6): digest_framed(magnetar/jolt/circuit-manifest,
/// [kind, L (u64 LE), w_pc (u64 LE), A mode, the parametric description's digest, the instance's CPU manifest digest,
/// the M circuit's manifest digest for the operation set]).
pub fn circuit_manifest_digest(l: usize, w_pc: usize, instance_digest: &[u8; 32], m_circuit_digest: &[u8; 32]) -> [u8; 32] {
    let pd = parametric_description_digest();
    crate::statement::digest_framed(
        MANIFEST_TAG,
        &[&[KIND], &(l as u64).to_le_bytes(), &(w_pc as u64).to_le_bytes(), &[A_MODE], &pd, instance_digest, m_circuit_digest],
    )
}

/// Build and emit the instance (L, w_pc) (`emit_jolt.instance`).
pub fn instance(l: usize, w_pc: usize) -> Result<Instance, String> {
    check_params(l, w_pc)?;
    let c = build(l, w_pc);
    let h = w_hi(w_pc);
    let em = c.emit();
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
        ("z_bits", num(10)),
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
        .filter(|b| b.kind != "const")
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
        ("z_bits", num(10)),
        ("last_used_column", num(last_used_column(&blocks))),
        ("public_blocks", Json::Arr(by_base.iter().filter(|b| b.kind == "public").map(|b| s(&b.name)).collect())),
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
    Ok(Instance { l, w_pc, artifacts, manifest: manifest.dump() })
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
    G.get_or_init(|| serde_json::from_str(GRID).map_err(|e| format!("grid.json: {e}")))
}

/// Check an instance against the generator's committed record (fail-closed): the description's sources and digest,
/// every artifact's SHA-256 and the manifest.
pub fn check_against_grid(inst: &Instance) -> Result<(), String> {
    let g = grid().as_ref().map_err(|e| e.clone())?;
    if g.version != VERSION {
        return Err("grid.json is another generator version".into());
    }
    let sources: Vec<(String, String)> = SOURCES.iter().map(|(p, b)| (p.to_string(), sha256_hex(b))).collect();
    if g.parametric_description.sources != sources || g.parametric_description.digest != hex(&parametric_description_digest()) {
        return Err("the embedded generator sources differ from grid.json's parametric description".into());
    }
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
    fn every_instance_equals_the_generator() {
        let g = grid().as_ref().expect("grid.json");
        assert_eq!(g.instances.len(), 16 * 22);
        for l in L_RANGE {
            for w_pc in W_PC_RANGE {
                let inst = instance(l, w_pc).expect("instance");
                check_against_grid(&inst).unwrap_or_else(|e| panic!("{e}"));
            }
        }
    }

    #[test]
    fn the_circuit_loads_with_kind_1_shapes() {
        for (l, w_pc) in [(17, 9), (24, 22), (28, 21), (32, 30)] {
            let c = crate::circuit::Circuit::jolt(l, w_pc).expect("instance");
            assert_eq!(c.z_bits, 10);
            assert_eq!(c.log_ram_words(), Some(l));
            assert_eq!(c.f2.len(), 82);
            assert_eq!(c.segments["c0.state.pc"].len(), 16);
            assert_eq!(c.segments.get("c0.state.pc_hi").map_or(0, Vec::len), w_hi(w_pc));
            assert_eq!(c.segments["c0.rom.pc4"].len(), w_pc + 1);
            assert_eq!(c.segments["c0.ra1"].len(), REG_BITS);
            assert!(!c.segments.contains_key("public.output"));
            assert!(c.blocks.iter().all(|b| b.kind != "public" && !b.name.contains("acc_")));
            let committed: usize = c.blocks.iter().filter(|b| b.kind == "direct").map(|b| b.size).sum::<usize>() + 128;
            assert_eq!(committed, 232 + w_hi(w_pc));
        }
    }

    /// The interface J4d (Routers) and J4x (planes, G components) code against, pinned on kind-1 instances.
    #[test]
    fn roles_plane_inputs_and_components() {
        use crate::columns::{ColumnMap, Component};
        use crate::protocol::{Poly, Segment};
        for (l, w_pc) in [(17usize, 9usize), (20, 16), (24, 17), (24, 22), (28, 21), (32, 30)] {
            let c = crate::circuit::Circuit::jolt(l, w_pc).expect("instance");
            let h = w_hi(w_pc);
            // The plane inputs are exactly the circuit's inputs, in order, with these widths.
            let got: Vec<(String, usize)> = c.inputs.iter().map(|s| (s.name.clone(), s.z.len())).collect();
            let want: Vec<(String, usize)> = plane_inputs(w_pc).into_iter().map(|p| (p.name, p.width)).collect();
            assert_eq!(got, want, "({l}, {w_pc})");
            // Roles: the RV64IMAC protocol's names; 7-bit register addresses, L-bit ramaddr, P_W = 16 + w_hi PC bits.
            for (role, width) in [(roles::XA, 64), (roles::B, 64), (roles::OFFSET, 3), (roles::MEMORY_ACCESS, 1), (roles::RA1, REG_BITS), (roles::RA2, REG_BITS), (roles::WA, REG_BITS), (roles::RAMADDR, l), (roles::PC, 16), (roles::HALT, 1), (roles::CAUSE, 4), (roles::RV1, 64), (roles::RV2, 64), (roles::WV, 64), (roles::RX, 64), (roles::LY, 64), (roles::MCOV, 1), (roles::NEXT_PC, 16), (roles::MODE_GUARD, 15), (roles::STATIC_CAUSE, 4)] {
                assert_eq!(c.segments.get(role).map(Vec::len), Some(width), "{role} at ({l}, {w_pc})");
            }
            assert_eq!(c.segments.get(roles::PC_HI).map_or(0, Vec::len), h);
            assert_eq!(c.segments.get(roles::NEXT_PC_HI).map_or(0, Vec::len), h);
            assert!(!c.segments.contains_key("public.output"));
            // J4d: the Routers' column roles load unchanged on kind-1 circuits.
            let cols = crate::router::Columns::new(&c);
            assert_eq!((cols.xa.len(), cols.amount.len(), cols.offset.len()), (64, 6, 3));
            // J4x/J4m: the committed components, their bases and widths; D.pc_hi maps to Component::PcHi.
            let comps = cpu_components(w_pc);
            assert_eq!(comps.iter().map(|x| x.1).sum::<usize>(), 232 + h);
            let direct: Vec<(&str, usize)> = {
                let mut d: Vec<&crate::circuit::Block> = c.blocks.iter().filter(|b| b.kind == "direct").collect();
                d.sort_by_key(|b| b.base);
                d.iter().map(|b| (b.name.as_str(), b.size)).collect()
            };
            assert_eq!(direct, comps[..comps.len() - 2].to_vec(), "({l}, {w_pc})");
            let map = ColumnMap::new(&c);
            for b in c.blocks.iter().filter(|b| b.kind == "direct") {
                let want = if b.name == "direct.state.pc_hi" { Component::PcHi(h.trailing_zeros() as u8) } else { Component::from_z_block(&b.name).expect("component") };
                for j in 0..b.size {
                    assert_eq!(map.locate(b.base + j), Some((Poly::Committed(want), j, b.size.trailing_zeros() as usize)));
                }
            }
            // Every virtual block has an owner segment (next.pc_hi: Segment::NextPcHi, columns.rs since J4.0's c16c824a0),
            // and ColumnMap locates every column of every block.
            for b in c.blocks.iter().filter(|b| b.kind == "virtual") {
                assert!(crate::columns::virtual_segment(&b.name).is_some(), "{} has no owner", b.name);
                for j in 0..b.size {
                    assert!(map.locate(b.base + j).is_some(), "{} column {j}", b.name);
                }
            }
            assert_eq!(crate::columns::virtual_segment("virtual.next.pc_hi"), Some(Segment::NextPcHi));
            // The z layout is J9.1's.
            let bases: BTreeMap<String, usize> = c.blocks.iter().map(|b| (b.name.clone(), b.base)).collect();
            assert_eq!(bases, spec_bases(h));
            assert_eq!(c.z_bits, 10);
        }
    }

    #[test]
    fn domain_is_refused() {
        for (l, w_pc) in [(16, 22), (33, 22), (24, 8), (24, 31)] {
            assert!(instance(l, w_pc).is_err());
            assert!(crate::circuit::Circuit::jolt(l, w_pc).is_err());
        }
    }

    #[test]
    fn manifest_digest_binds_every_part() {
        let inst = instance(24, 22).unwrap();
        let im = inst.manifest_digest();
        let m = crate::circuit::Circuit::m_table_for(24, crate::rom::MOP_ALL).manifest_digest;
        let a = circuit_manifest_digest(24, 22, &im, &m);
        assert_ne!(a, circuit_manifest_digest(25, 22, &im, &m));
        assert_ne!(a, circuit_manifest_digest(24, 21, &im, &m));
        assert_ne!(a, circuit_manifest_digest(24, 22, &m, &im));
        let m1 = crate::circuit::Circuit::m_table_for(24, 1).manifest_digest;
        assert_ne!(a, circuit_manifest_digest(24, 22, &im, &m1));
        // The kind-1 digest is not the RV64IMAC protocol's (kind 0's is the digest hash of the ram20 manifest).
        assert_ne!(im, crate::circuit::Circuit::ram20().manifest_digest);
    }

    /// J4.1 item 6's known answers at (L, w_pc) = (24, 22), as the spec's independent script computes them at this
    /// generator (the spec's independent known-answer computation). A generator change changes them and is a spec
    /// delta. (The final J3 head 64dbf3043 pins the values of J4k f5b524cbe, before the store retag of the claim lists:
    /// PD bcc20508…, circuit manifests 74d1b376… and f60738e3…; the re-pin is with the editor.)
    #[test]
    fn identity_known_answers() {
        let hex = |d: [u8; 32]| d.iter().map(|b| format!("{b:02x}")).collect::<String>();
        assert_eq!(hex(parametric_description_digest()), "c3408f307198cd49147baac525600e95c4c057ceb6a8906320652fd3eb999e51");
        let im = instance(24, 22).unwrap().manifest_digest();
        assert_eq!(hex(im), "b003af3f6c67fceee018d5e264fc6385bcfafacf485d4b0aa41fb46a8332d688");
        for (p, m_want, cm_want) in [
            (0, "24937c8f287a9aa9aacb5b4db16dcaf7948abbea706766a66b5675077ace0c94", "053d2ecf655c454fc93a104a3f0e316ee48e96ee6b62a6f868d5719e5abcade0"),
            (crate::rom::MOP_ALL, "b9fd0973446005cfc6f4c5869fd8599395f79919e498edebc54a1762e6461519", "f170cff9b1093d4d20d768a388a250d4faace5101f34ca1f2a5d0994f225245b"),
        ] {
            let m = crate::circuit::Circuit::m_table_for(24, p).manifest_digest;
            assert_eq!(hex(m), m_want, "M digest, P = {p:#x}");
            assert_eq!(hex(circuit_manifest_digest(24, 22, &im, &m)), cm_want, "circuit manifest, P = {p:#x}");
        }
    }

    /// The identity guard: PD recomputed from the ten sources, IM(24, 22), the M digests and
    /// the circuit manifests equal the values the spec pins in `identity_kat.json`, copied from the spec commit recorded
    /// in `artifacts/protocol/cpu-jolt/spec-pin/PIN` with its sha256 (the spec re-pins both together).
    /// Any edit to a PD source, even a comment or a producer label, fails here until the spec re-pins it as an
    /// [IDENTITY CHANGE]. Once the spec's own file is on this branch, the pin must equal it byte for byte.
    #[test]
    fn identity_equals_the_spec_pin() {
        let pin = include_str!("../../../../artifacts/protocol/cpu-jolt/spec-pin/PIN");
        let kat = include_str!("../../../../artifacts/protocol/cpu-jolt/spec-pin/identity_kat.json");
        let spec_commit = pin.lines().find_map(|l| l.strip_prefix("spec_commit ")).unwrap_or("the pinned spec");
        let digest = sha256_hex(kat.as_bytes());
        assert!(pin.lines().any(|l| l == format!("sha256 {digest} identity_kat.json")), "identity_kat.json: sha256 {digest} is not the PIN's");
        let theirs = concat!(env!("CARGO_MANIFEST_DIR"), "/../../specs/binary-jolt/kat/identity_kat.json");
        let bytes = std::fs::read(theirs).unwrap_or_else(|e| panic!("{theirs}: {e} (the spec's identity_kat.json must exist)"));
        assert!(bytes == kat.as_bytes(), "the spec's identity_kat.json moved; re-pin the spec's identity_kat.json and PIN");
        let v: serde_json::Value = serde_json::from_str(kat).expect("identity_kat.json");
        let want = |k: &str| v[k].as_str().unwrap_or_else(|| panic!("identity_kat.json: {k}")).to_string();
        let im = instance(24, 22).unwrap().manifest_digest();
        // PD first: a PD source edit shows as PD (then IM and the manifests follow from it).
        let mut got = vec![("PD".to_string(), hex(&parametric_description_digest())), ("IM(L=24,w_pc=22)".to_string(), hex(&im))];
        for (name, p) in [("P=0", 0), ("P=full(0x1fff)", crate::rom::MOP_ALL)] {
            let m = crate::circuit::Circuit::m_table_for(24, p).manifest_digest;
            got.push((format!("M_digest({name})"), hex(&m)));
            got.push((format!("circuit_manifest(L=24,w_pc=22,{name})"), hex(&circuit_manifest_digest(24, 22, &im, &m))));
        }
        for (key, value) in got {
            assert_eq!(value, want(&key), "{key} differs from the spec pin at {spec_commit}: an [IDENTITY CHANGE] to re-pin");
        }
    }
}
