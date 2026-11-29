//! Invalid-witness and forgery tests of kind 1 for the kind-1 circuit (J9.6: committed PC columns,
//! fetch.parity, P-X).
//! Each must fail without the constraint it targets (plan §4.1).
//!
//! Each test forges one cycle of honest kind-1 planes (`spartan::kind1::planes`: 2^n cycles of every row kind, cycle t
//! of kind t mod 12) and runs CPU Spartan on the forged witness with the honest prover; the kind-1 verifier
//! (`spartan::verify_k1`) must reject. That each forgery passes without its row is the generator's mutation check
//! (the generator's forgery tests: every forged cycle passes with the targeted row's members removed). Premises of the table (P-X, P_T, P_mem) are J4b1's: the circuit accepts those rows by design, and
//! `test_xr_is_a_table_premise` shows what an xr row outside P-X would compute.

use crate::circuit::Circuit;
use crate::protocol::*;
use crate::spartan::{prove, verify_k1};
use crate::witness::Planes;

const L: usize = 24;
const W_PC: usize = 22;
const N: usize = 8;
/// Row kinds of `spartan::kind1::cycles` (cycle t has kind t mod 12).
const ADD: usize = 0;
const ANDN: usize = 3;
const JAL_LINK: usize = 5;

fn setup() -> (Circuit, Planes) {
    let c = Circuit::jolt(L, W_PC).expect("kind-1 circuit");
    let p = crate::spartan::kind1::planes(&c, L, W_PC, N);
    (c, p)
}

fn cycle(kind: usize, k: usize) -> usize {
    12 * k + kind
}

fn flip(p: &mut Planes, y: usize, t: usize) {
    *p.dense_word_mut(y, t / 64) ^= 1 << (t % 64);
}

fn z(c: &Circuit, seg: &str, bit: usize) -> usize {
    c.segments[seg][bit]
}

fn accepts(c: &Circuit, p: &Planes) -> bool {
    let mut pr = jt::prover(b"madv-jk");
    if prove(&mut pr, c, p, N).is_err() {
        return false;
    }
    let narg = pr.narg().to_vec();
    let mut v = jt::verifier(b"madv-jk", &narg);
    verify_k1(&mut v, c, N).and_then(|_| v.finish()).is_ok()
}

#[test]
fn honest_kind_1_planes_are_accepted() {
    let (c, p) = setup();
    assert!(accepts(&c, &p));
}

#[test]
fn next_pc_columns_are_bound() {
    // Every bit of the next state's PC (next.pc and next.pc_hi; P_W = 24 at w_pc = 22) on a sequential cycle.
    let (c, p) = setup();
    for (seg, width) in [("next.pc", 16), ("next.pc_hi", 8)] {
        for k in 0..width {
            let mut q = p.clone();
            flip(&mut q, z(&c, seg, k), cycle(ADD, 1));
            assert!(!accepts(&c, &q), "{seg}[{k}]");
        }
    }
}

#[test]
fn pc_bits_at_or_above_w_pc_and_the_marker_are_rejected() {
    let (c, p) = setup();
    // pc bits 22 and 23 (pc_hi bits 6, 7) set on the next state of a sequential cycle: next.pc.sequential.
    for k in 6..8 {
        let mut q = p.clone();
        flip(&mut q, z(&c, "next.pc_hi", k), cycle(ADD, 2));
        assert!(!accepts(&c, &q), "pc bit {}", 16 + k);
    }
    // The marker successor: pc4 = [pc4] + 2^w_pc on a sequential retire (next.pc.sequential_bound).
    let mut q = p.clone();
    flip(&mut q, z(&c, "c0.rom.pc4", W_PC), cycle(ADD, 3));
    assert!(!accepts(&c, &q), "marker successor");
    // A taken static target at the marker (next.pc.static_target_bound): the JAL row's target bit w_pc.
    let mut q = p.clone();
    flip(&mut q, z(&c, "c0.rom.target", W_PC), cycle(JAL_LINK, 1));
    assert!(!accepts(&c, &q), "marker target");
}

#[test]
fn fetch_parity_is_rejected() {
    // An odd fetch coordinate on a guest row, or an even one on a pool row: rom.odd flipped (the F2 row fetch.parity).
    let (c, p) = setup();
    assert_eq!(crate::witness::check_f2(&c, &p), 0);
    for k in 0..4 {
        let mut q = p.clone();
        flip(&mut q, z(&c, "c0.rom.odd", 0), cycle(ADD, k));
        assert_eq!(crate::witness::check_f2(&c, &q), 1, "one F2 row fails");
        assert!(!accepts(&c, &q));
    }
    // pc[0] flipped instead: the same row.
    let mut q = p.clone();
    flip(&mut q, z(&c, "c0.state.pc", 0), cycle(ADD, 4));
    assert!(crate::witness::check_f2(&c, &q) >= 1);
    assert!(!accepts(&c, &q));
}

#[test]
fn andn_and_link_values_are_bound() {
    let (c, p) = setup();
    // ANDN: wv = xa AND NOT b (wv.mode.ANDN).
    let mut q = p.clone();
    flip(&mut q, z(&c, "c0.wv", 0), cycle(ANDN, 1));
    assert!(!accepts(&c, &q), "ANDN value");
    // LINK = code_base | pc4: bit 31 (code_base) and bit 0 forged (wv.mode.LINK).
    for k in [31, 0] {
        let mut q = p.clone();
        flip(&mut q, z(&c, "c0.wv", k), cycle(JAL_LINK, 2));
        assert!(!accepts(&c, &q), "LINK bit {k}");
    }
}

#[test]
fn spartan_makes_no_claim_on_acc() {
    // J6.3 (review #5): acc_ld and acc_st are no z blocks, so Spartan claims neither.
    let (c, p) = setup();
    let mut pr = jt::prover(b"madv-jk");
    let out = prove(&mut pr, &c, &p, N).expect("prove");
    assert!(out.claims.iter().all(|cl| !matches!(cl.poly, Poly::Virtual(Segment::AccLd | Segment::AccSt))));
    assert!(c.blocks.iter().all(|b| !b.name.contains("acc_")));
}

#[test]
fn mode_guard_padding_column_is_rejected_by_dl_c() {
    // mode_guard is 16 wide with 15 used (J11.4): column 15 is zero by definition. No CPU row reads it, so Spartan
    // accepts the forged column, and DL-C, which proves the block from its 15 definitions, rejects Spartan's Z_b claim.
    let (c, p) = setup();
    let base = c.blocks.iter().find(|b| b.name == "virtual.mode_guard").expect("block").base;
    let map = crate::columns::ColumnMap::new(&c);
    for forge in [false, true] {
        let mut q = p.clone();
        if forge {
            flip(&mut q, base + 15, cycle(ADD, 1));
        }
        let mut pr = jt::prover(b"madv-jk");
        let out = prove(&mut pr, &c, &q, N).expect("prove");
        let claim = out.claims.iter().find(|cl| cl.poly == Poly::Virtual(Segment::ModeGuard)).expect("Z_b").clone();
        let segs = [Segment::ModeGuard];
        let narg = {
            let mut pd = jt::prover(b"madv-jk-dl");
            crate::dl::prove_broadcast(&mut pd, &c, &map, &q, &segs, std::slice::from_ref(&claim)).expect("DL prover");
            pd.narg().to_vec()
        };
        let mut v = jt::verifier(b"madv-jk-dl", &narg);
        let ok = crate::dl::verify_broadcast(&mut v, &c, &map, &segs, &[claim]).and_then(|_| v.finish()).is_ok();
        assert_eq!(ok, !forge, "mode_guard[15] forged = {forge}");
    }
}
