use super::*;

/// A private part of the setup memo for one test thread. The memo is process-wide, and the test runner runs tests
/// in parallel, so any other test may hold a key at the same geometry while a test inspects the memo (that it is
/// empty with no live key, that the Level 1 artifact is read and rewritten on a miss). Inside [`memo_scope::enter`]
/// the calling thread's memo keys are hashed with the scope's name: the memo logic is the same, but no other test's
/// entry is visible. Test builds only; outside a scope the key is unchanged.
pub(super) mod memo_scope {
    use std::cell::Cell;

    thread_local! {
        static SCOPE: Cell<Option<[u8; 32]>> = const { Cell::new(None) };
    }

    /// `key`, or within a scope `key` hashed with the scope's name.
    pub(in super::super) fn key(key: [u8; 32]) -> [u8; 32] {
        match SCOPE.with(Cell::get) {
            Some(scope) => super::super::sha256(&[key, scope].concat()),
            None => key,
        }
    }

    /// The scope ends when the guard drops (also on a panic), back to the scope it was entered from. The guard
    /// stays on the thread that entered the scope (not `Send`): the scope is that thread's.
    pub(in super::super) struct Guard {
        outer: Option<[u8; 32]>,
        _thread: std::marker::PhantomData<*const ()>,
    }

    impl Drop for Guard {
        fn drop(&mut self) {
            SCOPE.with(|scope| scope.set(self.outer));
        }
    }

    /// Enter the scope `name` on this thread (names are per test).
    pub(in super::super) fn enter(name: &str) -> Guard {
        let outer = SCOPE.with(|scope| scope.replace(Some(super::super::sha256(name.as_bytes()))));
        Guard { outer, _thread: std::marker::PhantomData }
    }
}

/// Key-cache Levels 0 and 1: the artifact rebuilds exactly the setup derived
/// from the registered seed; a tampered or foreign artifact is never used (the key falls back
/// to derivation and rewrites the pinned bytes); the memo returns the same setup in-process.
/// The test runs in its own memo scope, so a key that another test holds at 2^LOG_MIN at the same time does not
/// hide the misses it checks; it holds such a key itself, outside the scope, for its whole run.
#[test]
fn verifier_setup_cache_keeps_r3() {
    if shared_setup::directory().is_some() {
        return; // This test exercises the local artifact path without the CI setup override.
    }
    let n = LOG_MIN;
    let scratch = std::env::temp_dir().join(format!("binary-jolt-key-cache-test-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&scratch);
    std::fs::create_dir_all(&scratch).unwrap();
    let geometry = Geometry::new(n, &scratch).unwrap();
    // What a test running in parallel may do: hold the 2^LOG_MIN setup in the shared memo throughout.
    let held_elsewhere = registered_setup(&geometry).unwrap();
    let scope = memo_scope::enter("verifier_setup_cache_keeps_r3");
    let derived = registered_setup(&geometry).unwrap();
    assert!(!Arc::ptr_eq(&derived, &held_elsewhere), "the scope's memo entry is its own");
    // Level 0: a second request in this process returns the same allocation.
    assert!(Arc::ptr_eq(&derived, &cached_setup(setup_cache_key(&geometry)).unwrap().unwrap()));
    let bytes = verifier_artifact(&geometry, &derived.verifier_setup).unwrap();
    assert_eq!(Some(sha256(&bytes)), PINS[n - LOG_MIN].verifier_setup, "pin for log = {n}");
    // Level 1: the pinned bytes rebuild the derived setup exactly (matrix from the seed).
    let rebuilt = verifier_setup_from_artifact(&geometry, &bytes).unwrap();
    assert!(rebuilt == derived.verifier_setup);
    // Structural rejections behind the pin: another identity, truncation, trailing bytes.
    let mut foreign = bytes.clone();
    foreign[VERIFIER_ARTIFACT_TAG.len()] ^= 1;
    assert!(verifier_setup_from_artifact(&geometry, &foreign).is_err());
    assert!(verifier_setup_from_artifact(&geometry, &bytes[..bytes.len() - 1]).is_err());
    let mut longer = bytes.clone();
    longer.push(0);
    assert!(verifier_setup_from_artifact(&geometry, &longer).is_err());
    drop(derived);
    // With no live key the memo is empty; a tampered file fails the pin and is replaced.
    assert!(cached_setup(setup_cache_key(&geometry)).unwrap().is_none());
    let path = scratch.join(format!("verifier-setup-log{n}.bin"));
    let mut tampered = bytes.clone();
    let last = tampered.len() - 1;
    tampered[last] ^= 0x80;
    std::fs::write(&path, &tampered).unwrap();
    let key = VerifierKey::new(n, &scratch).unwrap();
    assert!(key.equals_registered_derivation().unwrap());
    assert_eq!(std::fs::read(&path).unwrap(), bytes);
    drop(key);
    // The rewritten artifact now loads (Level 1) and equals the derivation.
    let key = VerifierKey::new(n, &scratch).unwrap();
    assert!(key.equals_registered_derivation().unwrap());
    drop((key, scope));
    // Outside the scope, the shared memo still has the entry held elsewhere.
    assert!(Arc::ptr_eq(&held_elsewhere, &cached_setup(setup_cache_key(&geometry)).unwrap().unwrap()));
    let _ = std::fs::remove_dir_all(&scratch);
}

/// The binary root's SIS instances at N = 2^log (sis.tex, Table "Induced instances"), from the code's own geometry
/// ([`columns`], the source's padded carriers): the outer B (rank 2, width 243 C) and D (rank 2, width ⌈162 C / 64⌉)
/// tables at ℓ∞ radius 7 and the q24 root A (rank 3, width m = N / (4 C), radius 4ΓΔ = 1,506,960). Each must have a
/// record in `cells` (`base/sis-summary.json`'s `extra_cells`) at >= 169.07 modeled quantum bits.
fn root_cells_certified(log: usize, cells: &serde_json::Value) -> std::result::Result<(), String> {
    let c = columns(log).map_err(|e| e.to_string())?;
    let m = source_descriptor(log).map_err(|e| e.to_string())?.index_map().padded_carriers() / (4 * c);
    let required = [
        (format!("binary B image digits C={c}"), "rank=2".to_string(), format!("width={}", 243 * c), "linf=7".to_string()),
        (format!("binary D U digits C={c}"), "rank=2".to_string(), format!("width={}", (162 * c).div_ceil(64)), "linf=7".to_string()),
        ("q24 A".to_string(), "rank=3".to_string(), format!("width={m}"), "eta=1506960".to_string()),
    ];
    let bits = |rop: &str| -> Option<f64> { rop.split("log2:").nth(1)?.split('}').next()?.trim().parse().ok() };
    for (name, rank, width, radius) in required {
        let record = cells.as_array().into_iter().flatten().find(|cell| {
            [("name", &name), ("rank", &rank), ("width", &width), ("radius", &radius)]
                .iter()
                .all(|(key, value)| cell[*key].as_str() == Some(value.as_str()))
        });
        let record = record.ok_or(format!("no record for {name} {rank} {width} {radius}"))?;
        let rop = record["rop"].as_str().unwrap_or_default();
        match bits(rop) {
            Some(b) if b >= 169.07 => {}
            _ => return Err(format!("{name} {rank} {width} {radius}: {rop}")),
        }
    }
    Ok(())
}

/// The base rows' certification checks the binary root's own SIS instances, not only the ordinary schedule's
/// summary: every base row has its B, D and q24 A records, and the derivation refuses a row whose q24 A record is
/// missing (it used to certify the same rows without any of the 51 extra cells).
#[test]
fn base_rows_need_the_roots_sis_records() {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../docs/security/artifacts/base/sis-summary.json");
    let summary: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap();
    let cells = &summary["extra_cells"];
    for log in summary["sis_summary"].as_object().unwrap().keys().map(|k| k.parse::<usize>().unwrap()) {
        assert_eq!(root_cells_certified(log, cells), Ok(()), "2^{log}");
        let c = columns(log).unwrap();
        let m = source_descriptor(log).unwrap().index_map().padded_carriers() / (4 * c);
        let without_a: Vec<serde_json::Value> = cells
            .as_array()
            .unwrap()
            .iter()
            .filter(|cell| !(cell["name"] == "q24 A" && cell["width"] == format!("width={m}").as_str()))
            .cloned()
            .collect();
        assert!(root_cells_certified(log, &serde_json::Value::Array(without_a)).is_err(), "2^{log} without its q24 A record");
        assert!(root_cells_certified(log, &serde_json::Value::Array(Vec::new())).is_err(), "2^{log} without extra cells");
    }
}

/// `verify` takes one opening per slot of the key's layout, in layout order, before it reads a byte: a batch that
/// names the trace twice (and the program slot not at all), or the slots in another order, is refused as such.
#[test]
fn openings_must_follow_the_layout() {
    use super::super::channel::VerifierChannelExt;
    let scratch = std::env::temp_dir().join(format!("binary-jolt-pcs-layout-order-{}", std::process::id()));
    let env = KeyEnv { scratch: &scratch };
    let program = SlotSpec { id: SlotId(2), role: Role::Program, lifetime: Lifetime::Preprocessed, log_carriers: 19, live_carriers: None };
    let params = Akita::params(&Layout::new(vec![program, trace_spec(19)]).unwrap()).unwrap();
    let (pk, vk) = (Akita::prover_key(&params, &env).unwrap(), Akita::verifier_key(&params, &env).unwrap());
    let words = super::super::conformance::carriers(19, 0x6C1);
    let (c, _) = Akita::commit(&pk, SlotInput::new(TRACE, Carriers::Borrowed(&words))).unwrap();
    let claim = |slot| BitClaim { slot, point: vec![crate::protocol::zero(); 7 + 19], value: crate::protocol::zero() };
    for slots in [[TRACE, TRACE], [TRACE, program.id], [program.id, program.id]] {
        let mut v = crate::protocol::jt::verifier(b"magnetar-pcs-test/layout order", &[]);
        let batch = slots.iter().map(|&slot| VerifierOpening::<Akita> {
            claim: claim(slot), commitment: &c, absorbed: v.absorb_public(b"unread"),
        }).collect();
        let got = Akita::verify(&vk, v, batch);
        assert!(matches!(got, Err(PcsError::Reject("openings out of layout order"))), "{slots:?}: {got:?}");
    }
    let _ = std::fs::remove_dir_all(&scratch);
}
