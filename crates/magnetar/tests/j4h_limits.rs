//! J4h: the limits whitelist (J4 plan §2.12b, §5.4 stage 1). Every constant item under `src/zkvm/prover/` and every hard-coded
//! bound on a per-program or per-proof parameter there is listed in `tools/jolt-examples/limits.tsv`, with its
//! value and the J14 row or J4.4 constant it implements (or, for non-limits, the spec item that fixes it). A new
//! constant, a changed value or a new literal bound fails this test until the whitelist names its source; a stale
//! entry fails too. Limits must cite J14 or J4.4, and the J14.3/J4.4 constants are checked by value.
//!
//! The scan is lexical (rustfmt-formatted code): comments are stripped and string literals blanked before matching;
//! a constant item is a line whose first tokens are `[pub[(..)]] const NAME:`; its value is the text up to the `;` at
//! bracket depth 0, with whitespace outside string literals removed. A bound is `p op k` or `k op p` with p one of
//! [`PARAMS`] (also as a field, `x.p`), op a comparison and k an integer literal other than an `== 0`/`!= 0` test;
//! and a large literal (`1 << k`, k >= 20, or a decimal literal >= 1,000,000) outside a constant item. `mod tests`
//! blocks are skipped.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

/// Per-program and per-proof parameter names (J14.1, J14.2, J14.5) whose literal bounds must be whitelisted.
const PARAMS: [&str; 17] = ["n", "n_max", "n_min", "l", "l_ram", "l_lo", "l_hi", "lp", "l_g", "w_f", "w_pc", "d_u", "s_u", "s_t", "k_h", "span", "w_hi"];

const CLASSES: [&str; 7] = ["limit", "encoding", "label", "layout", "data", "impl", "test"];

fn root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
}

fn rs_files(dir: &Path, out: &mut Vec<PathBuf>) {
    let mut entries: Vec<_> = std::fs::read_dir(dir).unwrap().map(|e| e.unwrap().path()).collect();
    entries.sort();
    for p in entries {
        if p.is_dir() {
            rs_files(&p, out);
        } else if p.extension().is_some_and(|e| e == "rs") {
            out.push(p);
        }
    }
}

/// The source with comments replaced by spaces (newlines kept) and, in a second copy, string and char literals
/// blanked too. Returns (comments stripped, comments and literals stripped).
fn strip(src: &str) -> (String, String) {
    let b: Vec<char> = src.chars().collect();
    let (mut code, mut bare) = (String::with_capacity(b.len()), String::with_capacity(b.len()));
    let mut i = 0;
    let blank = |c: char| if c == '\n' { '\n' } else { ' ' };
    while i < b.len() {
        let c = b[i];
        if c == '/' && b.get(i + 1) == Some(&'/') {
            while i < b.len() && b[i] != '\n' {
                code.push(' ');
                bare.push(' ');
                i += 1;
            }
        } else if c == '/' && b.get(i + 1) == Some(&'*') {
            let mut depth = 0;
            while i < b.len() {
                if b[i] == '/' && b.get(i + 1) == Some(&'*') {
                    depth += 1;
                    code.push_str("  ");
                    bare.push_str("  ");
                    i += 2;
                } else if b[i] == '*' && b.get(i + 1) == Some(&'/') {
                    depth -= 1;
                    code.push_str("  ");
                    bare.push_str("  ");
                    i += 2;
                    if depth == 0 {
                        break;
                    }
                } else {
                    code.push(blank(b[i]));
                    bare.push(blank(b[i]));
                    i += 1;
                }
            }
        } else if c == 'r' && (b.get(i + 1) == Some(&'"') || (b.get(i + 1) == Some(&'#') && !b[i.saturating_sub(1)].is_alphanumeric())) {
            // A raw string r"..." or r#"..."#.
            let mut j = i + 1;
            let mut hashes = 0;
            while b.get(j) == Some(&'#') {
                hashes += 1;
                j += 1;
            }
            if b.get(j) != Some(&'"') {
                code.push(c);
                bare.push(c);
                i += 1;
                continue;
            }
            let start = i;
            j += 1;
            loop {
                if b[j] == '"' && (0..hashes).all(|h| b.get(j + 1 + h) == Some(&'#')) {
                    j += 1 + hashes;
                    break;
                }
                j += 1;
            }
            for &ch in &b[start..j] {
                code.push(ch);
                bare.push(blank(ch));
            }
            i = j;
        } else if c == '"' {
            let start = i;
            let mut j = i + 1;
            while b[j] != '"' {
                j += if b[j] == '\\' { 2 } else { 1 };
            }
            for &ch in &b[start..=j] {
                code.push(ch);
                bare.push(if ch == '"' { '"' } else { blank(ch) });
            }
            i = j + 1;
        } else if c == '\'' {
            // A char literal ('x', '\n', '\u{..}') or a lifetime ('a).
            let end = if b.get(i + 1) == Some(&'\\') {
                (i + 2..b.len()).find(|&j| b[j] == '\'')
            } else if b.get(i + 2) == Some(&'\'') {
                Some(i + 2)
            } else {
                None
            };
            match end {
                Some(e) => {
                    for &ch in &b[i..=e] {
                        code.push(ch);
                        bare.push(blank(ch));
                    }
                    i = e + 1;
                }
                None => {
                    code.push(c);
                    bare.push(c);
                    i += 1;
                }
            }
        } else {
            code.push(c);
            bare.push(c);
            i += 1;
        }
    }
    (code, bare)
}

/// Line ranges (0-based, inclusive) of `mod tests { .. }` blocks in the literal-free source.
fn test_blocks(bare: &[&str]) -> Vec<(usize, usize)> {
    let mut out = Vec::new();
    let mut i = 0;
    while i < bare.len() {
        let t = bare[i].trim_start();
        if t.starts_with("mod tests") && t.contains('{') {
            let mut depth = 0i64;
            let mut j = i;
            loop {
                depth += bare[j].matches('{').count() as i64 - bare[j].matches('}').count() as i64;
                if depth == 0 {
                    break;
                }
                j += 1;
            }
            out.push((i, j));
            i = j + 1;
        } else {
            i += 1;
        }
    }
    out
}

/// Whitespace outside string literals removed (the literal-free copy says where literals are).
fn squash(code: &str, bare: &str) -> String {
    let mut in_lit = false;
    let mut out = String::new();
    for (c, k) in code.chars().zip(bare.chars()) {
        if k == '"' {
            in_lit = !in_lit;
            out.push(c);
        } else if in_lit || !c.is_whitespace() {
            out.push(c);
        }
    }
    out
}

#[derive(Debug, Default)]
struct Found {
    /// (file, name) -> value.
    consts: BTreeMap<(String, String), String>,
    /// (file, bound) -> count.
    bounds: BTreeMap<(String, String), usize>,
}

fn is_ident(c: char) -> bool {
    c.is_ascii_alphanumeric() || c == '_'
}

fn int_literal(s: &str) -> Option<(u128, usize)> {
    let t: String = s.chars().take_while(|&c| is_ident(c)).collect();
    if !t.starts_with(|c: char| c.is_ascii_digit()) {
        return None;
    }
    let mut d: String = t.chars().filter(|&c| c != '_').collect();
    for suf in ["u128", "usize", "u64", "u32", "u16", "u8", "i128", "isize", "i64", "i32", "i16", "i8"] {
        if let Some(x) = d.strip_suffix(suf) {
            d = x.to_string();
            break;
        }
    }
    let v = match (d.strip_prefix("0x"), d.strip_prefix("0b")) {
        (Some(h), _) => u128::from_str_radix(h, 16).ok()?,
        (_, Some(b)) => u128::from_str_radix(b, 2).ok()?,
        _ => d.parse().ok()?,
    };
    Some((v, t.len()))
}

/// The bounds on one literal-free code line.
fn line_bounds(line: &str) -> Vec<String> {
    const OPS: [&str; 6] = ["<=", ">=", "==", "!=", "<", ">"];
    let c: Vec<char> = line.chars().collect();
    let s = line;
    let mut out = Vec::new();
    // p op k
    for p in PARAMS {
        let mut from = 0;
        while let Some(off) = s[from..].find(p) {
            let at = from + off;
            from = at + p.len();
            let before = s[..at].chars().last();
            let after = s[at + p.len()..].chars().next();
            if before.is_some_and(|ch| is_ident(ch)) || after.is_some_and(is_ident) {
                continue;
            }
            let rest = s[at + p.len()..].trim_start();
            if let Some(op) = OPS.iter().find(|o| rest.starts_with(**o)) {
                if rest[op.len()..].starts_with(['<', '>', '=']) {
                    continue; // a shift or `<<=`
                }
                let lit = rest[op.len()..].trim_start();
                if let Some((v, len)) = int_literal(lit) {
                    if !(v == 0 && (*op == "==" || *op == "!=")) {
                        // A shifted literal (`n > 1 << 13`) is the bound as written, not its first literal.
                        let shift = lit[len..].trim_start().strip_prefix("<<").map(str::trim_start).and_then(|r| int_literal(r).map(|(_, kl)| &r[..kl]));
                        match shift {
                            Some(k) => out.push(format!("{p} {op} {} << {k}", &lit[..len])),
                            None => out.push(format!("{p} {op} {}", &lit[..len])),
                        }
                    }
                }
            }
        }
    }
    for (i, w) in s.char_indices() {
        // k op p: a literal, a comparison, then a parameter.
        if !w.is_ascii_digit() || (i > 0 && s[..i].chars().last().is_some_and(|ch| is_ident(ch) || ch == '.')) {
            continue;
        }
        let Some((_, len)) = int_literal(&s[i..]) else { continue };
        let rest = s[i + len..].trim_start();
        let Some(op) = OPS.iter().find(|o| rest.starts_with(**o)) else { continue };
        if rest[op.len()..].starts_with(['<', '>', '=']) {
            continue;
        }
        let tail = rest[op.len()..].trim_start();
        let ident: String = tail.chars().take_while(|&ch| is_ident(ch) || ch == '.').collect();
        let last = ident.rsplit('.').next().unwrap_or("");
        if PARAMS.contains(&last) && tail[ident.len()..].chars().next().is_none_or(|ch| !is_ident(ch) && ch != '(') {
            out.push(format!("{} {op} {last}", &s[i..i + len]));
        }
    }
    // Large literals: 1 << k (k >= 20) and decimal literals >= 1,000,000.
    let mut i = 0;
    while i < c.len() {
        if c[i].is_ascii_digit() && (i == 0 || !(is_ident(c[i - 1]) || c[i - 1] == '.')) {
            let (v, len) = int_literal(&s[s.char_indices().nth(i).unwrap().0..]).unwrap_or((0, 1));
            let text: String = c[i..i + len].iter().collect();
            if v >= 1_000_000 && !text.starts_with("0x") {
                out.push(format!("literal {text}"));
            }
            if v == 1 {
                let rest: String = c[i + len..].iter().collect();
                if let Some(r) = rest.trim_start().strip_prefix("<<") {
                    if let Some((k, kl)) = int_literal(r.trim_start()) {
                        if k >= 20 {
                            out.push(format!("1 << {}", &r.trim_start()[..kl]));
                        }
                    }
                }
            }
            i += len;
        } else {
            i += 1;
        }
    }
    out
}

fn scan() -> Found {
    let mut files = Vec::new();
    rs_files(&root().join("src/zkvm/prover"), &mut files);
    let mut found = Found::default();
    for f in files {
        let rel = f.strip_prefix(root()).unwrap().to_string_lossy().replace('\\', "/");
        let src = std::fs::read_to_string(&f).unwrap();
        let (code, bare) = strip(&src);
        let (code_l, bare_l): (Vec<&str>, Vec<&str>) = (code.lines().collect(), bare.lines().collect());
        let skip = test_blocks(&bare_l);
        let skipped = |i: usize| skip.iter().any(|&(a, b)| a <= i && i <= b);
        let mut i = 0;
        while i < bare_l.len() {
            if skipped(i) {
                i += 1;
                continue;
            }
            let t = bare_l[i].trim_start();
            let t = t.strip_prefix("pub").map(|r| if r.starts_with('(') { r.split_once(')').map_or(r, |(_, x)| x) } else { r }).unwrap_or(t).trim_start();
            let is_const = t.strip_prefix("const ").filter(|r| !r.starts_with("fn ") && r.contains(':')).is_some();
            if is_const {
                let name: String = t["const ".len()..].trim_start().chars().take_while(|&c| is_ident(c)).collect();
                // The value: from the first `=` to the `;` at depth 0, possibly over several lines.
                let (mut text, mut text_bare) = (String::new(), String::new());
                let mut j = i;
                loop {
                    text.push_str(code_l[j]);
                    text.push('\n');
                    text_bare.push_str(bare_l[j]);
                    text_bare.push('\n');
                    let mut depth = 0i64;
                    let done = text_bare.chars().any(|ch| {
                        match ch {
                            '(' | '[' | '{' => depth += 1,
                            ')' | ']' | '}' => depth -= 1,
                            ';' if depth == 0 => return true,
                            _ => {}
                        }
                        false
                    });
                    if done {
                        break;
                    }
                    j += 1;
                }
                let eq = text_bare.find('=').expect("a constant's value");
                let semi = {
                    let mut depth = 0i64;
                    text_bare
                        .char_indices()
                        .find(|&(_, ch)| {
                            match ch {
                                '(' | '[' | '{' => depth += 1,
                                ')' | ']' | '}' => depth -= 1,
                                ';' if depth == 0 => return true,
                                _ => {}
                            }
                            false
                        })
                        .unwrap()
                        .0
                };
                let value = squash(&text[eq + 1..semi], &text_bare[eq + 1..semi]);
                let prev = found.consts.insert((rel.clone(), name.clone()), value);
                assert!(prev.is_none(), "{rel}: two constants named {name} (the whitelist keys on file and name)");
                i = j + 1;
                continue;
            }
            for b in line_bounds(bare_l[i]) {
                *found.bounds.entry((rel.clone(), b)).or_default() += 1;
            }
            i += 1;
        }
    }
    found
}

#[derive(Debug)]
struct Entry {
    value: String,
    class: String,
    source: String,
}

/// The whitelist: `const <file> <name> <value> <class> <source>` and `bound <file> <bound> <count> <class> <source>`,
/// tab-separated; `#` starts a comment line.
fn whitelist() -> (BTreeMap<(String, String), Entry>, BTreeMap<(String, String), Entry>) {
    let path = root().join("../../tools/jolt-examples/limits.tsv");
    let text = std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    let (mut consts, mut bounds) = (BTreeMap::new(), BTreeMap::new());
    for (k, line) in text.lines().enumerate() {
        if line.trim().is_empty() || line.starts_with('#') {
            continue;
        }
        let f: Vec<&str> = line.split('\t').collect();
        assert_eq!(f.len(), 6, "limits.tsv line {}: six tab-separated fields", k + 1);
        assert!(CLASSES.contains(&f[4]), "limits.tsv line {}: class {:?}", k + 1, f[4]);
        assert!(!f[5].trim().is_empty(), "limits.tsv line {}: no source", k + 1);
        if f[4] == "limit" {
            assert!(f[5].starts_with("J14") || f[5].starts_with("J4.4"), "limits.tsv line {}: a limit cites J14 or J4.4, not {:?}", k + 1, f[5]);
        }
        // A value's line breaks (a multi-line string literal) are written `\n`.
        let e = Entry { value: f[3].replace("\\n", "\n"), class: f[4].to_string(), source: f[5].to_string() };
        let key = (f[1].to_string(), f[2].to_string());
        let dup = match f[0] {
            "const" => consts.insert(key, e).is_some(),
            "bound" => bounds.insert(key, e).is_some(),
            other => panic!("limits.tsv line {}: kind {other:?}", k + 1),
        };
        assert!(!dup, "limits.tsv line {}: duplicate entry", k + 1);
    }
    (consts, bounds)
}

#[test]
fn every_constant_and_bound_under_prover_is_whitelisted() {
    let found = scan();
    let (consts, bounds) = whitelist();
    let mut errors = Vec::new();
    let mut missing = Vec::new();
    for ((file, name), value) in &found.consts {
        match consts.get(&(file.clone(), name.clone())) {
            None => missing.push(format!("const\t{file}\t{name}\t{}\t?\t?", value.replace('\n', "\\n"))),
            Some(e) if e.value != *value => errors.push(format!("{file} {name}: value {value:?}, whitelisted {:?} ({} {})", e.value, e.class, e.source)),
            Some(_) => {}
        }
    }
    for ((file, b), count) in &found.bounds {
        match bounds.get(&(file.clone(), b.clone())) {
            None => missing.push(format!("bound\t{file}\t{b}\t{count}\t?\t?")),
            Some(e) if e.value != count.to_string() => errors.push(format!("{file} `{b}`: {count} occurrences, whitelisted {}", e.value)),
            Some(_) => {}
        }
    }
    for (file, name) in consts.keys() {
        if !found.consts.contains_key(&(file.clone(), name.clone())) {
            errors.push(format!("stale whitelist entry: const {file} {name}"));
        }
    }
    for (file, b) in bounds.keys() {
        if !found.bounds.contains_key(&(file.clone(), b.clone())) {
            errors.push(format!("stale whitelist entry: bound {file} `{b}`"));
        }
    }
    assert!(
        errors.is_empty() && missing.is_empty(),
        "limits whitelist (tools/jolt-examples/limits.tsv):\n{}\nmissing entries (fill in class and source):\n{}",
        errors.join("\n"),
        missing.join("\n")
    );
}

/// J14.3's protocol constants and J4.4's spec-version constants, by value.
#[test]
fn j14_and_j4_4_constants_have_their_spec_values() {
    use magnetar::zkvm::prover;
    assert_eq!(prover::RAM_START, 1 << 31, "J14.3 RAM_START");
    assert_eq!((prover::W_F_MIN, prover::W_F_MAX), (8, 29), "J14.1 Π2: 8 <= w_f <= 29");
    assert_eq!((prover::L_MIN, prover::L_MAX), (17, 32), "J14.3: L in [17, 32]");
    assert_eq!(prover::MAX_SEQ, 3_310, "J4.4 MAX_SEQ");
    assert_eq!((prover::FULL_MODE_MAX_W_F, prover::FULL_MODE_MAX_IMAGE_WORDS), (15, 1 << 13), "J4 plan §5.1: mode 0 bounds");
    assert_eq!(prover::cells::COUNT, 128, "J14.3: 128 register cells");
    assert_eq!(prover::exec::CODE_BASE, prover::RAM_START, "J9.1: the code window starts at RAM_START");
}

/// The scanner itself: comments and literals are ignored, multi-line values are joined, bounds are found both ways.
#[test]
fn the_scanner_reads_constants_and_bounds() {
    let src = "// const A: u32 = 1;\npub const B: u32 = 1 << 31; // x\npub(crate) const C: [u8; 2] = [\n    1, // a\n    2,\n];\nconst fn f() {}\nfn g(l: u32) { if l < 17 || 32 >= self.w_f { let s = \"n < 3\"; } let x = 1 << 24; let y = n == 0; if n > 1 << 13 {} }\n";
    let (code, bare) = strip(src);
    assert!(!code.contains("// x") && bare.contains("\"     \""));
    let lines: Vec<&str> = bare.lines().collect();
    let b = line_bounds(lines[7]);
    assert_eq!(b, vec!["n > 1 << 13".to_string(), "l < 17".to_string(), "32 >= w_f".to_string(), "1 << 24".to_string()]);
    assert_eq!(squash("[\n    1,\n    2,\n]", "[\n    1,\n    2,\n]"), "[1,2,]");
}

/// The program's last two bytes can share the first canary word at the edge of a power-of-two window.
#[test]
fn minimum_ram_window_contains_a_partial_image_word() {
    use magnetar::zkvm::jolt_eei::layout::{Layout, RAM_START};
    use magnetar::zkvm::prover::{ram::window::Window, testkit::honest::gen};
    let mut config = gen::config();
    let io_start = Layout::new(&config).unwrap().io_start();
    config.program_size = (1 << 20) - (RAM_START - io_start) + 2;
    let layout = Layout::new(&config).unwrap();
    let text = (RAM_START, layout.stack_end);
    let (minimum, _) = Window::bounds(&layout, text).unwrap();
    let window = Window::new(&layout, text, minimum).unwrap();
    assert_eq!(minimum, 18);
    assert_eq!(window.index(layout.stack_end - 1), Some(1 << 17));
}
