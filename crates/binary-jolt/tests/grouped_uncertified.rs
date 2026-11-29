//! Review M2-1 (J1b): a build without `cfg(test)` admits no uncertified grouped class, whatever the environment.
//! This integration test links the library as production code does and sets `BINARY_JOLT_GROUPED_UNCERTIFIED=1`.
#![cfg(feature = "pcs-akita")]

use binary_jolt::pcs::{AkitaGrouped, Layout, Lifetime, Pcs, PcsError, Role, SlotId, SlotSpec};

#[test]
fn the_environment_cannot_admit_an_uncertified_grouped_class() {
    std::env::set_var("BINARY_JOLT_GROUPED_UNCERTIFIED", "1");
    let slot = |id, role, lifetime, log_carriers| SlotSpec { id: SlotId(id), role, lifetime, log_carriers, live_carriers: None };
    // [Program 2^12, Trace 2^18]: class (18, 23), not in GROUPED_CLASSES.
    let uncertified = Layout::new(vec![
        slot(1, Role::Program, Lifetime::Preprocessed, 12),
        slot(0, Role::Trace, Lifetime::Proof, 18),
    ])
    .unwrap();
    assert!(matches!(AkitaGrouped::params(&uncertified), Err(PcsError::NotAdmitted(_))));
    // A certified Jolt-mode layout is admitted: [Program 2^22, Trace 2^18], class (22, 25).
    let certified = Layout::new(vec![
        slot(1, Role::Program, Lifetime::Preprocessed, 22),
        slot(0, Role::Trace, Lifetime::Proof, 18),
    ])
    .unwrap();
    assert!(AkitaGrouped::params(&certified).is_ok());
}
