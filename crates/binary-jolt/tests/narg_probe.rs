//! Writes the frontend NARG for testkit::fixture(n, 0xC0FFEE) to $PROBE_OUT (n from $PROBE_N).
use binary_jolt::protocol::jt;
use binary_jolt::{exec, frontend, testkit, twist};

#[test]
fn narg_probe() {
    let (Some(out), Some(n)) = (std::env::var_os("PROBE_OUT"), std::env::var("PROBE_N").ok()) else { return };
    let n: usize = n.parse().unwrap();
    let f = testkit::fixture(n, 0xC0FFEE);
    let init = exec::Init::eei(&[0; 128], &[0; 128], &[]).unwrap();
    let pm = twist::ram::public_memory(&init);
    let private = twist::ram::private_window(&init);
    let public = f.public(&pm);
    let words = f.pack(&private);
    let wit = frontend::Witness { stages: f.stages(&private), words: &words };
    let mut p = jt::prover(b"probe");
    let wp = frontend::prove(&mut p, &public, &wit).expect("prove");
    let narg = p.narg().to_vec();
    let mut v = jt::verifier(b"probe", &narg);
    let wv = frontend::verify(&mut v, &public).expect("verify");
    v.finish().expect("eof");
    assert_eq!(wp, wv);
    std::fs::write(out, &narg).unwrap();
}
