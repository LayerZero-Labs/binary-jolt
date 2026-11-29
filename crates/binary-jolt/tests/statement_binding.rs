//! README 8 items 1-5 without the PCS: a frontend proof made under one statement is rejected
//! under any other, including changes the frontend's own checks never read (unreachable ROM words,
//! the circuit manifest digest, the PCS identity).
use binary_jolt::circuit::Circuit;
use binary_jolt::frontend::{self, Public, Witness};
use binary_jolt::rom::Rom;
use binary_jolt::statement::{PcsIdentity, Statement};
use binary_jolt::{exec, testkit, twist};

const PCS: PcsIdentity = PcsIdentity { protocol: [1; 32], geometry: [2; 32], setup: [3; 32] };

fn accepts(public: &Public, pcs: PcsIdentity, narg: &[u8]) -> bool {
    let mut v = Statement::new(public, pcs).unwrap().verifier(narg);
    frontend::verify(&mut v, public).and_then(|_| v.finish()).is_ok()
}

#[test]
fn every_statement_field_is_bound_before_the_first_challenge() {
    let n = 10;
    let f = testkit::fixture(n, 0xB1D);
    let init = exec::Init::eei(&[0; 128], &[0; 128], &[]).unwrap();
    let pm = twist::ram::public_memory(&init);
    let private = twist::ram::private_window(&init);
    let words = f.pack(&private);
    let public = f.public(&pm);
    let wit = Witness { stages: f.stages(&private), words: &words };
    let mut p = Statement::new(&public, PCS).unwrap().prover();
    frontend::prove(&mut p, &public, &wit).unwrap();
    let narg = p.narg().to_vec();
    assert!(accepts(&public, PCS, &narg));

    // Item 2: every parameter-set component.
    for i in 0..3 {
        let mut pcs = PCS;
        [&mut pcs.protocol, &mut pcs.geometry, &mut pcs.setup][i][31] ^= 0x80;
        assert!(!accepts(&public, pcs, &narg), "PCS identity component {i}");
    }
    let mut renamed = Circuit::ram20();
    renamed.manifest_digest[0] ^= 1;
    assert!(!accepts(&Public { circuit: &renamed, ..public }, PCS, &narg), "circuit manifest digest");
    // the M extension: the M-table manifest (with the image's op set, here none) is part of the circuit digest.
    let mut mrenamed = Circuit::m_table_for(n, f.rom.m_ops());
    mrenamed.manifest_digest[0] ^= 1;
    assert!(!accepts(&Public { mcircuit: &mrenamed, ..public }, PCS, &narg), "M circuit manifest digest");
    // Item 3: a word past the program that no cycle reads.
    let mut image = f.rom.words().to_vec();
    *image.last_mut().unwrap() = 0x0000_0013;
    let rom = Rom::rv64imc(&image).unwrap();
    assert!(!accepts(&Public { rom: &rom, ..public }, PCS, &narg), "program image");
    // Item 4: one more public word, and one changed input byte.
    let mut extra = pm.clone();
    extra.push((1 << 19, 5));
    assert!(!accepts(&Public { public_memory: &extra, ..public }, PCS, &narg), "public memory word");
    let mut input = [0u8; 128];
    input[0] = 1;
    let pm2 = twist::ram::public_memory(&exec::Init::eei(&input, &[0; 128], &[]).unwrap());
    assert!(!accepts(&Public { public_memory: &pm2, ..public }, PCS, &narg), "public input window");
    // Item 5.
    assert!(!accepts(&Public { public_output: public.public_output ^ 1, ..public }, PCS, &narg), "public output");
    // The bare frontend session (no statement) differs too.
    let mut v = binary_jolt::protocol::jt::verifier(b"", &narg);
    assert!(frontend::verify(&mut v, &public).and_then(|_| v.finish()).is_err());
}
