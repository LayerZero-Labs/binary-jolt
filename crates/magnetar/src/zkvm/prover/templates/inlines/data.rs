//! The pinned source of the inline templates (J11.2): Jolt's materialized row sequence of each of the 27 inlines its
//! in-tree crates register at pin 708e6a05, at canonical operands rs1 = x10, rs2 = x11, rs3 = x12, as `jolt-rows dump`
//! (`tools/jolt-inlines`) wrote them from Jolt's own expander. The file's SHA-256 is pinned here, and each template
//! is checked against the digest the file records for it (SHA-256 of the compact JSON of its row list), so the rows
//! are exactly the pin's (the same tool re-derives Jolt's fixture `registered_inline_expand_parity_hashes.jsonl`).

use super::TemplateError;
use serde_json::Value;
use sha2::Digest;

/// The data file, compiled in.
pub const JSON: &str = include_str!("../../../../../data/jolt-inline-templates-708e6a05.json");
/// SHA-256 of [`JSON`] (J11.2's pinned data).
pub const SHA256: &str = "9bfab94ce3c39d526bb9244e3416d9a07bdce0920b8bf862569acaa91eac97dd";
/// The canonical operand registers of every template.
pub const CANON: (u8, u8, u8) = (10, 11, 12);

/// One row of a Jolt template: Jolt's canonical kind name, its register fields and its immediate (the low 64 bits of
/// the row's i128 immediate, as the tracer reads it).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct JRow {
    pub kind: &'static str,
    pub rd: Option<u8>,
    pub rs1: Option<u8>,
    pub rs2: Option<u8>,
    pub imm: u64,
}

/// One Jolt template.
#[derive(Clone, Debug)]
pub struct JoltTemplate {
    pub name: String,
    pub key: (u32, u32, u32),
    pub rows: Vec<JRow>,
    pub sha256: String,
}

fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

/// Jolt's kind names (J11.3 T1's domain plus the reset `rv64.addi` and the LW group), interned so rows are `Copy`.
const KINDS: [&str; 43] = [
    "rv64.add", "rv64.sub", "rv64.xor", "rv64.or", "rv64.and", "rv64.andn", "rv64.sltu", "rv64.addw", "rv64.subw",
    "rv64.addi", "rv64.xori", "rv64.andi", "rv64.addiw", "rv64.lui", "rv64.mul", "rv64.mulhu", "rv64.mulw",
    "rv64.ld", "rv64.sd", "jolt.virtual.advice", "jolt.virtual.assert_eq", "jolt.virtual.assert_lte",
    "jolt.virtual.muli", "jolt.virtual.srli", "jolt.virtual.srai", "jolt.virtual.srliw", "jolt.virtual.rotri",
    "jolt.virtual.rotriw", "jolt.virtual.xorrot32", "jolt.virtual.xorrot24", "jolt.virtual.xorrot16",
    "jolt.virtual.xorrot2", "jolt.virtual.xorrot61", "jolt.virtual.xorrot63", "jolt.virtual.xorrotw16", "jolt.virtual.xorrotw12", "jolt.virtual.xorrotw8",
    "jolt.virtual.xorrotw7", "jolt.virtual.xorrotw22", "jolt.virtual.xorrotw19", "jolt.virtual.xorrotw6",
    "jolt.virtual.xorrotl1", "jolt.virtual.rev8_w",
];
/// The rest of the union (the LW group and the zero extension).
const KINDS_MORE: [&str; 4] =
    ["jolt.virtual.zero_extend_word", "jolt.virtual.loadw", "jolt.virtual.windowmaskw", "jolt.virtual.pextsigned"];

fn intern(kind: &str) -> Option<&'static str> {
    KINDS.iter().chain(KINDS_MORE.iter()).copied().find(|k| *k == kind)
}

fn reg(v: &Value) -> Result<Option<u8>, TemplateError> {
    match v {
        Value::Null => Ok(None),
        Value::Number(n) => n
            .as_u64()
            .filter(|&r| r < 128)
            .map(|r| Some(r as u8))
            .ok_or_else(|| TemplateError::Data(format!("register field {n}"))),
        other => Err(TemplateError::Data(format!("register field {other}"))),
    }
}

/// Parse and check the pinned data: the file's SHA-256, every template's digest, every row's shape. A kind name
/// outside the known union is P-I1's refusal (J11.3).
pub fn load() -> Result<Vec<JoltTemplate>, TemplateError> {
    let digest = hex(&sha2::Sha256::digest(JSON.as_bytes()));
    if digest != SHA256 {
        return Err(TemplateError::Data(format!("file SHA-256 {digest}, pinned {SHA256}")));
    }
    let root: Value = serde_json::from_str(JSON).map_err(|e| TemplateError::Data(e.to_string()))?;
    if root["jolt_pin"].as_str() != Some(super::PIN) {
        return Err(TemplateError::Data("jolt_pin".into()));
    }
    let canon = &root["canonical_operands"];
    if (canon["rs1"].as_u64(), canon["rs2"].as_u64(), canon["rs3"].as_u64()) != (Some(10), Some(11), Some(12)) {
        return Err(TemplateError::Data("canonical operands".into()));
    }
    let inlines = root["inlines"].as_array().ok_or_else(|| TemplateError::Data("inlines".into()))?;
    let mut out = Vec::with_capacity(inlines.len());
    for i in inlines {
        let name = i["name"].as_str().ok_or_else(|| TemplateError::Data("name".into()))?.to_string();
        let field = |f: &str| i[f].as_u64().map(|v| v as u32).ok_or_else(|| TemplateError::Data(format!("{name}: {f}")));
        let key = (field("opcode")?, field("funct3")?, field("funct7")?);
        let template = i["template"].as_array().ok_or_else(|| TemplateError::Data(format!("{name}: template")))?;
        let sha = hex(&sha2::Sha256::digest(serde_json::to_vec(template).map_err(|e| TemplateError::Data(e.to_string()))?));
        if Some(sha.as_str()) != i["template_sha256"].as_str() {
            return Err(TemplateError::Data(format!("{name}: template digest {sha}")));
        }
        if template.len() as u64 != i["jolt_rows"].as_u64().unwrap_or(0) {
            return Err(TemplateError::Data(format!("{name}: row count")));
        }
        let mut rows = Vec::with_capacity(template.len());
        for (k, r) in template.iter().enumerate() {
            let a = r.as_array().filter(|a| a.len() == 5).ok_or_else(|| TemplateError::Data(format!("{name} row {k}")))?;
            let kind_name = a[0].as_str().ok_or_else(|| TemplateError::Data(format!("{name} row {k}: kind")))?;
            let kind = intern(kind_name).ok_or_else(|| TemplateError::Premise {
                kind: name.clone(),
                premise: "P-I1",
                detail: format!("row {k}: Jolt kind {kind_name} outside τ's domain"),
            })?;
            let imm: i128 = a[4]
                .as_str()
                .and_then(|s| s.parse().ok())
                .ok_or_else(|| TemplateError::Data(format!("{name} row {k}: imm")))?;
            rows.push(JRow { kind, rd: reg(&a[1])?, rs1: reg(&a[2])?, rs2: reg(&a[3])?, imm: imm as u64 });
        }
        out.push(JoltTemplate { name, key, rows, sha256: sha });
    }
    if out.len() != 27 {
        return Err(TemplateError::Data(format!("{} templates, S_J has 27", out.len())));
    }
    Ok(out)
}
