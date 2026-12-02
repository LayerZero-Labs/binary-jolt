//! An unknown `MAGNETAR_M_LANE` or `MAGNETAR_TREES_M_LANE` is ignored (specs/binary-jolt/jolt/J13-fs.md J13.2;
//! `zkvm::prover::frontend`): the frontend proves and verifies, with and without an M table, under the default
//! schedules. A binary of its own: the variables are the process's.
#![cfg(feature = "pcs-whir")]

use magnetar::pcs::hash::DefaultHash;
use magnetar::protocol::jt;
use magnetar::zkvm::prover::frontend;
use magnetar::zkvm::prover::sites::CensusData;
use magnetar::zkvm::prover::testkit::census::{self, Plan};
use magnetar::zkvm::rom::MOP_ALL;
use magnetar::zkvm::statement::statement_digest;

#[test]
fn an_unknown_schedule_is_ignored() {
    std::env::set_var("MAGNETAR_M_LANE", "garbage");
    std::env::set_var("MAGNETAR_TREES_M_LANE", "Concurrent");
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/ledger-pin/ledger-jolt-census.json");
    let data = CensusData::parse(&std::fs::read_to_string(path).expect("the pinned census")).expect("the census data");
    // The census' small cases at n = 17: P = 0 (no M table) and the full set (l = 11).
    for (ops, l) in [(0, 0), (MOP_ALL, 11)] {
        let case = data
            .cases
            .iter()
            .find(|c| (c.shape.as_str(), c.n, c.ops(), c.l, c.lp) == ("small", 17, ops, l, 0))
            .unwrap_or_else(|| panic!("no census case small n = 17 P = {ops:#06x}"));
        let parts = census::parts::<DefaultHash>(&Plan::of(case)).unwrap_or_else(|e| panic!("P = {ops:#06x}: {e}"));
        assert_eq!(frontend::has_m_lane(&parts.params), l != 0);
        let digest = statement_digest(&[0; 32], &[0; 32], &parts.statement);
        let (public, witness) = (parts.public(), parts.witness());
        let mut p = jt::prover(&digest);
        let proof = frontend::prove(&mut p, &public, &witness).expect("the frontend proves");
        assert_eq!(proof.m_lane.is_some(), l != 0, "P = {ops:#06x}: the M lane");
        assert_eq!(proof.trees_m_lane.is_some(), l != 0, "P = {ops:#06x}: the Trees M lane");
        let mut v = jt::verifier(&digest, p.narg());
        let claims = frontend::verify(&mut v, &public, proof.lane_sections()).expect("the frontend verifies");
        v.finish().expect("the verifier reads the whole NARG");
        assert!(claims == proof.claims, "P = {ops:#06x}: the slot claims");
    }
}
