//! binary-jolt (specs/binary-jolt/jolt.md): EEI kind 1, the Jolt-compatible mode. Experimental and
//! **not admitted** ([`admitted`] is false until J5's review).
//!
//! This module tree fixes the types, the enum variants and the stage signatures of the Jolt mode. A stage that is
//! not implemented yet fails closed: the prover returns
//! `Error::Witness`, the verifier `Error::Reject`, both with the message [`not_implemented`] gives.
//!
//! | Module | Owner | Spec |
//! |---|---|---|
//! | [`mod@self`], [`types`], [`frontend`], [`e2e`], [`testkit`] (synthetic part), [`stage::mblock`] | J4.0 | J0, J3, J13.2 |
//! | [`params`], [`keygen`], `crate::statement_jolt` | J4s | J4, J13.1, J14 |
//! | [`table`], [`templates`] (the API, `templates/mod.rs`), [`stage::next`] | J4b1 | J9.1-J9.3 (mode 0), J5.7 |
//! | [`stage::shout`], [`program_slot`], [`shout_sparse`] | J4b2 | J9.3 (mode 1), J9.4, J9.5 |
//! | [`ram`], [`stage::ram`], [`stage::trees_a`] | J4a | J6 |
//! | [`advice`] | J4c | J7 |
//! | [`templates::inlines`], [`templates::virt`], [`stage::routers`] (the Routers' kind-1 wiring) | J4d | J11, J12 |
//! | [`templates::traps`], [`templates::atomic`], [`templates::system`], [`stage::register`], [`stage::trees_b`] | J4g | J8 |
//! | [`exec`], [`trace`], [`advice_source`], [`honest`], [`testkit`] (honest part) | J4x | J5.2, J5.7, J2.3 |
//! | [`slots`], [`stage::mosaic`] | J4m | J10 |
//! | [`circuit`], [`stage::spartan`], [`stage::dl`] (DL-A/B/C wiring) | J4k | J9.1, J6.3, J8.4, J11.4, J4.4 |
//! | [`sites`] | J4l | J13.3 |
//!
//! Shared stage files outside this tree get kind-parametric changes from one owner each (plan §2.14): `shout.rs`
//! (J4b2), `next.rs` (J4b1), `twist/{ram,mod,sparse}.rs` and `tree.rs` (J4a), `twist/register.rs` (J4g),
//! `router.rs` (J4d), `circuit.rs`, `spartan.rs`, `dl.rs` (J4k), `columns.rs` (`GLayout`) and `mosaic.rs` (J4m),
//! `exec.rs` and `witness.rs` (J4x). Kind 0 takes the RV64IMAC protocol's code path bit for bit: the RV64IMAC protocol's 31 reference digests never
//! move.

pub mod advice;
pub mod advice_source;
pub mod assemble;
pub mod tracer_group;
pub mod tracer_host;
pub mod tracer_layer;
pub mod tracer_orchestrate;
pub mod circuit;
pub mod e2e;
pub mod exec;
pub mod frontend;
pub mod honest;
pub mod keygen;
pub mod params;
pub mod program_slot;
pub mod ram;
pub mod shout_sparse;
pub mod sites;
pub mod slots;
pub mod stage;
pub mod table;
pub mod templates;
pub mod testkit;
pub mod trace;
pub mod types;

use crate::bitz::ParGrind;
use crate::fpcheck::Labeled;
use crate::protocol::{Error, VerifierTr};

/// A spec version this crate proves. The RV64IMAC protocol is frozen; the Jolt mode has two EEI kinds (J0, J5.1).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum SpecVersion {
    Rv64imac,
    Jolt,
}

/// The EEI kind byte of the Jolt-mode parameter-set identity (J4.1 item 2).
#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Kind {
    /// The RV64IMAC protocol's EEI, circuit, table and stages under the Jolt-mode identity.
    BinaryJolt = 0,
    /// The Jolt EEI of J5 (this module tree).
    Jolt = 1,
}

/// The Jolt-mode spec version string (J4.1 item 1).
pub const SPEC_VERSION: &[u8] = b"magnetar/jolt";
/// The transcript's session tag (J13.1 item 1).
pub const SEPARATOR: &[u8] = b"magnetar/jolt/1";

/// `RAM_START` = code_base (J5.3, J9.1).
pub const RAM_START: u64 = 1 << 31;
/// The code-table index width bounds (J9.1: W_F_MIN, W_F_MAX; w_pc = w_f + 1).
pub const W_F_MIN: u32 = 8;
pub const W_F_MAX: u32 = 29;
/// Full-program mode bounds (J9.3): at most 2^15 table rows and 2^13 image doublewords.
pub const FULL_MODE_MAX_W_F: u32 = 15;
pub const FULL_MODE_MAX_IMAGE_WORDS: u64 = 1 << 13;
/// The longest template's rows after its entry (P4J.5; pinned in the spec:
/// NTT64_I32_POINTWISE_DOT6 has 3,311 rows).
pub const MAX_SEQ: usize = 3_310;
/// The RAM window's log2 doublewords (J14.3: 17 <= L <= 32).
pub const L_MIN: u32 = 17;
pub const L_MAX: u32 = 32;

/// The 128-cell register file (J3.1, J8.4): 7-bit register fields.
pub mod cells {
    pub const REG_BITS: u32 = 7;
    pub const COUNT: usize = 128;
    /// x0..x31: guest registers.
    pub const GUEST_END: u8 = 32;
    /// LR/SC reservations, word and doubleword (v32, v33).
    pub const RES_W: u8 = 32;
    pub const RES_D: u8 = 33;
    /// CSR cells (v34..v39): mtvec, mscratch, mepc, mcause, mtval, mstatus (MIE and MPIE only).
    pub const MTVEC: u8 = 34;
    pub const MSCRATCH: u8 = 35;
    pub const MEPC: u8 = 36;
    pub const MCAUSE: u8 = 37;
    pub const MTVAL: u8 = 38;
    pub const MSTATUS: u8 = 39;
    /// Sequence temporaries (Jolt's instruction registers v40..v47); `t0`..`t3` of J8 are 40..43.
    pub const TEMP_START: u8 = 40;
    /// Inline registers (Jolt's `allocate_for_inline`), 48..127; J12.4's strict-block cells s0..s6 are 120..126.
    pub const INLINE_START: u8 = 48;
    pub const STRICT_S0: u8 = 120;
}

/// The transcript bounds of every kind-1 prover stage (the M block needs both).
pub trait ProverJ: ParGrind + Labeled {}
impl<T: ParGrind + Labeled> ProverJ for T {}
/// The transcript bounds of every kind-1 verifier stage.
pub trait VerifierJ: VerifierTr + Labeled {}
impl<T: VerifierTr + Labeled> VerifierJ for T {}

/// Which side fails, for [`not_implemented`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Side {
    Prover,
    Verifier,
}

/// The fail-closed error of a stage that its lane has not implemented yet: the prover reports a witness error,
/// the verifier rejects. `what` names the lane and the item (e.g. "J4a: RAM Twist kind 1").
pub fn not_implemented(side: Side, what: &'static str) -> Error {
    match side {
        Side::Prover => Error::Witness(what),
        Side::Verifier => Error::Reject(what),
    }
}

/// Kind 1 is not admitted until J5's review (plan convention 8): the public verifier entry refuses it, and only
/// tests reach the kind-1 stages.
pub const fn admitted() -> bool {
    false
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn identity_constants() {
        assert_eq!(Kind::BinaryJolt as u8, 0);
        assert_eq!(Kind::Jolt as u8, 1);
        assert_eq!(MAX_SEQ, 3_311 - 1);
        assert!(!admitted());
        assert_eq!(cells::STRICT_S0 as usize + 6, 126);
        assert_eq!(1usize << cells::REG_BITS, cells::COUNT);
    }

    /// The `todo` macro stubs left in the kind-1 builders: each may only disappear (its owner replaces
    /// it with the implementation or a fail-closed error); a new one fails this test. Before I1 exposes a kind-1
    /// verifier the list must be empty on every verifier path (plan §3, J4.0's I1 checklist).
    ///
    /// The bound is an upper bound per file, not an exact count, on purpose: an exact count would make every lane
    /// edit this J4.0 file when it replaces one of its own stubs, a shared-file edit §2.14 rules out and a merge
    /// conflict between lanes. J4.0 lowers the bounds to the measured counts at each integration (the list is exact
    /// at the skeleton: 23), and every listed file must still exist, so a renamed file cannot carry its bound away.
    #[test]
    fn todo_stubs_only_shrink() {
        const ALLOWED: [(&str, usize); 12] = [
            ("jolt_mode/honest.rs", 1),
            ("jolt_mode/circuit.rs", 1),
            ("jolt_mode/advice.rs", 2),
            ("jolt_mode/slots.rs", 1),
            ("jolt_mode/program_slot.rs", 2),
            ("jolt_mode/table/premises.rs", 1),
            ("jolt_mode/table/mod.rs", 2),
            ("jolt_mode/keygen.rs", 2),
            ("jolt_mode/ram/window.rs", 2),
            ("jolt_mode/ram/final_ram.rs", 2),
            ("jolt_mode/ram/masks.rs", 2),
            ("columns.rs", 1),
        ];
        let src = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("src");
        let mut files = vec![src.join("statement_jolt.rs"), src.join("columns.rs")];
        let mut dirs = vec![src.join("jolt_mode")];
        while let Some(d) = dirs.pop() {
            for e in std::fs::read_dir(&d).unwrap() {
                let p = e.unwrap().path();
                if p.is_dir() {
                    dirs.push(p);
                } else if p.extension().is_some_and(|x| x == "rs") {
                    files.push(p);
                }
            }
        }
        for (rel, _) in ALLOWED {
            assert!(src.join(rel).is_file(), "{rel} is listed but missing");
        }
        let marker = concat!("todo", "!(");
        for f in files {
            let rel = f.strip_prefix(&src).unwrap().to_string_lossy().replace('\\', "/");
            let n = std::fs::read_to_string(&f).unwrap().matches(marker).count();
            let allowed = ALLOWED.iter().find(|(p, _)| *p == rel).map_or(0, |&(_, k)| k);
            assert!(n <= allowed, "{rel}: {n} stubs, at most {allowed} allowed (new stubs must fail closed)");
        }
    }

    /// No code or test is gated on the old `pcs` feature: since the PCS selection it is an alias outside `default`,
    /// so such a gate compiles out silently under the default features (some Akita tests
    /// disappeared that way). Gate on `pcs-akita`, or make the test backend-generic.
    #[test]
    fn no_test_is_gated_on_the_old_pcs_feature() {
        let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
        let needle = concat!("feature = ", "\"pcs\"");
        let mut dirs: Vec<std::path::PathBuf> = ["src", "tests", "benches", "examples"].iter().map(|d| root.join(d)).collect();
        let mut hits = Vec::new();
        while let Some(d) = dirs.pop() {
            let Ok(entries) = std::fs::read_dir(&d) else { continue };
            for e in entries {
                let p = e.unwrap().path();
                if p.is_dir() {
                    dirs.push(p);
                } else if p.extension().is_some_and(|x| x == "rs") && std::fs::read_to_string(&p).unwrap().contains(needle) {
                    hits.push(p.strip_prefix(root).unwrap().display().to_string());
                }
            }
        }
        assert!(hits.is_empty(), "gated on the old pcs feature: {hits:?}");
    }

    #[test]
    fn stubs_fail_closed() {
        assert_eq!(not_implemented(Side::Prover, "x"), Error::Witness("x"));
        assert_eq!(not_implemented(Side::Verifier, "x"), Error::Reject("x"));
    }

    /// Interface 20 (rebuilt now that every stage is in): with both advice terms and a
    /// committed program, the verifier's M0 terms are In, AdU, AdT, Img in J6.5's order, so the wire per value point is
    /// AdU, AdT, Img (In sends nothing): U1 T1 I1 U2 T2 I2. Each term is identified by the claims it makes (U, the
    /// trusted slot, the program slot). The prover side fails closed at the image (committed mode without Prog, or no
    /// image) and does not panic. In full mode it matches the verifier's list term by term.
    #[test]
    fn m0_term_lists_by_side() {
        use crate::protocol::one;
        use crate::jolt_mode::advice::{AdviceLayout, AdvicePublic, Region};
        use crate::jolt_mode::program_slot::ProgramPublic;
        use crate::jolt_mode::ram::m0::{prover_terms, verifier_terms, M0Term};
        // The test kit's obligation: the advice part comes from J4c's constructor, and each term is
        // identified by the claims its `term` makes at a point: U (AdU), the trusted slot (AdT), the program slot (Img
        // in committed mode), or none ("-": In, and Img in full mode, which the verifier evaluates).
        fn claims_on(t: &dyn M0Term, l: u32) -> &'static str {
            let (nu, r_k, sent) = (vec![one(); 6], vec![one(); l as usize], vec![one(); t.sent_per_point()]);
            let (_, c) = t.term(&nu, &r_k, &sent).expect("the term at a point");
            match (c.claims.len(), c.slots.trusted.len(), c.slots.program.len()) {
                (0, 0, 0) => "-",
                (1, 0, 0) => "U",
                (0, 1, 0) => "T",
                (0, 0, 1) => "I",
                other => panic!("a term with claims {other:?}"),
            }
        }
        let mut parts = crate::jolt_mode::testkit::Parts::from_rv64imac(crate::testkit::fixture(10, 1));
        let l = parts.ram.window.l;
        let regions = AdviceLayout { l, untrusted: Some(Region { alpha: 4, pre: 0 }), trusted: Some(Region { alpha: 4, pre: 1 }) };
        parts.advice = AdvicePublic::of_layout(regions, 3, true).expect("J4c's constructor");
        // A four-doubleword image at window index 64 through J4b2's constructor, then in committed mode.
        parts.program = ProgramPublic::full(&[1, 2, 3, 4], 64, l, 0).expect("J4b2's constructor");
        parts.program.image.committed = true;
        {
            let (public, witness) = (parts.public(), parts.witness());
            let terms = verifier_terms(&public).unwrap();
            assert_eq!(terms.iter().map(|t| claims_on(t.as_ref(), l)).collect::<Vec<_>>(), ["-", "U", "T", "I"]);
            assert_eq!(terms.iter().map(|t| t.sent_per_point()).collect::<Vec<_>>(), [0, 1, 1, 1]);
            // The prover's list fails closed at the program slot (committed mode without Prog), never by a panic.
            assert_eq!(prover_terms(&public, &witness).err(), Some(Error::Witness("image term: committed mode without Prog")));
        }
        // Full mode: the prover's list matches the verifier's term by term (claims, values sent, the term's value).
        parts.program.image.committed = false;
        {
            let (public, witness) = (parts.public(), parts.witness());
            let (v, p) = (verifier_terms(&public).unwrap(), prover_terms(&public, &witness).unwrap());
            assert_eq!(v.iter().map(|t| claims_on(t.as_ref(), l)).collect::<Vec<_>>(), ["-", "U", "T", "-"]);
            assert_eq!(v.len(), p.len());
            let (nu, r_k) = (vec![one(); 6], vec![one(); l as usize]);
            for (v, p) in v.iter().zip(&p) {
                assert_eq!((claims_on(v.as_ref(), l), v.sent_per_point()), (claims_on(p.as_ref(), l), p.sent_per_point()));
                let sent = p.prover_values(&nu, &r_k);
                assert_eq!(v.term(&nu, &r_k, &sent).unwrap().0, p.term(&nu, &r_k, &sent).unwrap().0);
            }
        }

        // The test kit's bare parts (no advice, no program image): In and an empty image term; the prover's list fails
        // closed at the image.
        let bare = crate::jolt_mode::testkit::Parts::from_rv64imac(crate::testkit::fixture(10, 1));
        let (public, witness) = (bare.public(), bare.witness());
        let terms = verifier_terms(&public).unwrap();
        assert_eq!(terms.iter().map(|t| t.sent_per_point()).collect::<Vec<_>>(), [0, 0]);
        assert_eq!(prover_terms(&public, &witness).err(), Some(Error::Witness("image term: no program image (ProgramPublic::none)")));
    }
}
