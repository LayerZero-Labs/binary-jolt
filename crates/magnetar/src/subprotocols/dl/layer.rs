//! Circuit definitions of broadcast and bitwise layers.

use crate::zkvm::circuit::{BlockKind, Circuit, Def};
use crate::zkvm::columns::ColumnMap;
use crate::protocol::{Poly, Segment};
use std::collections::BTreeSet;

/// A set of z columns whose XOR is the form's value.
pub(super) type Form = Vec<usize>;

pub(super) fn xor_forms(a: &[usize], b: &[usize]) -> Form {
    let mut odd = BTreeSet::new();
    for &column in a.iter().chain(b) {
        if !odd.insert(column) {
            odd.remove(&column);
        }
    }
    odd.into_iter().collect()
}

/// A broadcast-type virtual-defined block.
#[derive(Clone, Debug)]
pub struct Block {
    pub seg: Segment,
    pub lw: usize,
    pub used: usize,
    /// (guard, source form per k)
    pub terms: Vec<(Form, Vec<Form>)>,
    /// linear form per k
    pub linear: Vec<Form>,
}

/// Bitwise block: V_k = x_k y_k with x, y given as the z columns of two words.
#[derive(Clone, Debug)]
pub struct Bitwise {
    pub lw: usize,
    pub x: Vec<usize>,
    pub y: Vec<usize>,
    pub x_seg: Segment,
    pub y_seg: Segment,
}

pub enum Layer {
    Broadcast(Block),
    Bitwise(Bitwise),
}

/// Parse the definition layer of a virtual block from the circuit's definitions.
pub fn layer(c: &Circuit, seg: Segment) -> Layer {
    // Remove public zero coordinates from guard, source, and offset forms before the
    // sumcheck and its terminal openings are constructed on either side.
    let zeros: BTreeSet<_> = c.blocks.iter().filter(|b| b.kind == BlockKind::Zero)
        .flat_map(|b| b.base..b.base + b.size).collect();
    let sorted = |form: &[usize]| {
        let mut z: Form = form.iter().copied().filter(|i| !zeros.contains(i)).collect();
        z.sort_unstable();
        z
    };
    let blk = c
        .blocks
        .iter()
        .find(|b| b.poly == Some(crate::protocol::Poly::Virtual(seg)))
        .unwrap_or_else(|| panic!("block for {seg:?}"));
    let lw = blk.size.trailing_zeros() as usize;
    let used = blk.columns.len();
    let def_of = |z: usize| -> &Def {
        c.defs
            .iter()
            .find(|d| match d {
                Def::Product { col, .. } | Def::Select { col, .. } => *col == z,
            })
            .unwrap_or_else(|| panic!("definition of z {z}"))
    };
    let defs: Vec<&Def> = (0..used).map(|k| def_of(blk.base + k)).collect();
    match defs[0] {
        Def::Product { .. } => {
            let parts: Vec<(Form, Form, Form)> = defs
                .iter()
                .map(|d| match d {
                    Def::Product { a, b, offset, .. } => (sorted(a), sorted(b), sorted(offset)),
                    _ => panic!("mixed definitions in {seg:?}"),
                })
                .collect();
            let a_same = parts.iter().all(|p| p.0 == parts[0].0);
            let b_same = parts.iter().all(|p| p.1 == parts[0].1);
            if a_same || b_same {
                let (guard, src): (Form, Vec<Form>) =
                    if a_same { (parts[0].0.clone(), parts.iter().map(|p| p.1.clone()).collect()) } else { (parts[0].1.clone(), parts.iter().map(|p| p.0.clone()).collect()) };
                Layer::Broadcast(Block { seg, lw, used, terms: vec![(guard, src)], linear: parts.iter().map(|p| p.2.clone()).collect() })
            } else {
                // Bitwise product of two words: identify the words by the single columns.
                assert!(parts.iter().all(|p| p.0.len() == 1 && p.1.len() == 1 && p.2.is_empty()), "bitwise product of single columns");
                let x: Vec<usize> = parts.iter().map(|p| p.0[0]).collect();
                let y: Vec<usize> = parts.iter().map(|p| p.1[0]).collect();
                let map = ColumnMap::new(c);
                let seg_of = |z: usize| match map.locate(z) {
                    Some((Poly::Virtual(s), _, _)) => s,
                    other => panic!("bitwise source {other:?}"),
                };
                let (x_seg, y_seg) = (seg_of(x[0]), seg_of(y[0]));
                // The layer proves V(k, u) = x_seg(k, u) y_seg(k, u) over all 2^lw bits k, so every
                // product bit k must read bit k of both words, which are full blocks of width 2^lw.
                assert_eq!(used, 1 << lw, "bitwise block {seg:?} is full width");
                for k in 0..used {
                    assert_eq!(map.locate(x[k]), Some((Poly::Virtual(x_seg), k, lw)), "bitwise {seg:?} bit {k}: x column");
                    assert_eq!(map.locate(y[k]), Some((Poly::Virtual(y_seg), k, lw)), "bitwise {seg:?} bit {k}: y column");
                }
                Layer::Bitwise(Bitwise { lw, x_seg, y_seg, x, y })
            }
        }
        Def::Select { .. } => {
            let cases: Vec<Vec<(Form, Form)>> = defs
                .iter()
                .map(|d| match d {
                    Def::Select { cases, .. } => cases.iter().map(|(g, s)| (sorted(g), sorted(s))).collect(),
                    _ => panic!("mixed definitions in {seg:?}"),
                })
                .collect();
            let m = cases[0].len();
            let guards: Vec<Form> = (0..m).map(|j| cases[0][j].0.clone()).collect();
            assert!(cases.iter().all(|cs| cs.iter().map(|x| &x.0).eq(guards.iter())), "select guards broadcast");
            let gsum = guards.iter().fold(Vec::new(), |acc, g| xor_forms(&acc, g));
            if gsum == vec![c.const_z] {
                // sum_j g_j s_j = s_last + sum_{j<last} g_j (s_j + s_last)
                let last = m - 1;
                let terms = (0..last).map(|j| (guards[j].clone(), cases.iter().map(|cs| xor_forms(&cs[j].1, &cs[last].1)).collect())).collect();
                let linear = cases.iter().map(|cs| cs[last].1.clone()).collect();
                Layer::Broadcast(Block { seg, lw, used, terms, linear })
            } else {
                let terms = (0..m).map(|j| (guards[j].clone(), cases.iter().map(|cs| cs[j].1.clone()).collect())).collect();
                Layer::Broadcast(Block { seg, lw, used, terms, linear: vec![Vec::new(); used] })
            }
        }
    }
}
