//! The kind-1 instance binds the PCS identity, circuit, program and public I/O.
#![cfg(any(feature = "pcs-akita", feature = "pcs-whir", feature = "pcs-flock"))]

use binary_jolt::prover::{e2e, frontend, testkit::guest_parts, types::PublicJ};
use binary_jolt::pcs::{DefaultPcs, Layout, PcsIdentity, PcsKey};
use binary_jolt::protocol::jt;

struct Key(Layout, PcsIdentity);
impl PcsKey for Key {
    fn layout(&self) -> Layout {
        self.0.clone()
    }
    fn identity(&self) -> PcsIdentity {
        self.1
    }
}

fn accepts(public: &PublicJ, key: &Key, narg: &[u8]) -> bool {
    let instance = e2e::instance(key, public).unwrap();
    let mut v = jt::jolt_verifier(&instance, narg);
    frontend::verify(&mut v, public).is_ok() && v.finish().is_ok()
}

#[test]
fn every_statement_field_is_bound_before_the_first_challenge() {
    let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../tests/fixtures/jolt-guests/fibonacci");
    let mut parts = guest_parts::<DefaultPcs>(&dir, None).unwrap();
    let id = PcsIdentity {
        protocol: [1; 32],
        geometry: [2; 32],
        setup: [3; 32],
    };
    let key = Key(parts.slots.pcs.clone(), id);
    let mut p = jt::jolt_prover(&e2e::instance(&key, &parts.public()).unwrap());
    frontend::prove(&mut p, &parts.public(), &parts.witness()).unwrap();
    let narg = p.narg();
    assert!(accepts(&parts.public(), &key, narg));

    for i in 0..3 {
        let mut changed = id;
        [
            &mut changed.protocol,
            &mut changed.geometry,
            &mut changed.setup,
        ][i][0] ^= 1;
        assert!(!accepts(&parts.public(), &Key(key.layout(), changed), narg));
    }
    parts.params.bitz.r1 = 12;
    assert!(!accepts(&parts.public(), &key, narg));
    parts.params.bitz = binary_jolt::bitz::Profile::SHIPPED;
    parts.circuits.manifest[0] ^= 1;
    assert!(!accepts(&parts.public(), &key, narg));
    parts.circuits.manifest[0] ^= 1;
    parts.key.image_digest.as_mut().unwrap()[0] ^= 1;
    assert!(!accepts(&parts.public(), &key, narg));
    parts.key.image_digest.as_mut().unwrap()[0] ^= 1;

    let mutations: [fn(&mut binary_jolt::statement_jolt::JoltStatement); 5] = [
        |s: &mut binary_jolt::statement_jolt::JoltStatement| s.inputs.push(1),
        |s| s.outputs.push(1),
        |s| s.panic = !s.panic,
        |s| s.trusted_advice = Some([3; 32]),
        |s| s.d_u = Some(8),
    ];
    for mutate in mutations {
        let mut statement = parts.statement.clone();
        mutate(&mut statement);
        assert!(!accepts(
            &PublicJ {
                statement: &statement,
                ..parts.public()
            },
            &key,
            narg
        ));
    }
}
