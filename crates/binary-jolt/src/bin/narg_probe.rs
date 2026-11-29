//! Byte-identity probe: runs `frontend::prove` on `testkit::fixture(n, 0xC0FFEE)` exactly as
//! `frontend_bench` does, checks the verifier, and writes the NARG bytes to `<out>/narg_n<n>.bin`.
//! Usage: narg_probe <out_dir> <n>...
use binary_jolt::protocol::jt;
use binary_jolt::{exec, frontend, testkit, twist};

fn main() {
    let mut args = std::env::args().skip(1);
    let out = std::path::PathBuf::from(args.next().expect("out dir"));
    std::fs::create_dir_all(&out).expect("out dir");
    for n in args.map(|s| s.parse::<usize>().expect("n")) {
        let f = testkit::fixture(n, 0xC0FFEE);
        let init = exec::Init::eei(&[0; 128], &[0; 128], &[]).unwrap();
        let pm = twist::ram::public_memory(&init);
        let private = twist::ram::private_window(&init);
        let public = f.public(&pm);
        let words = f.pack(&private);
        let wit = frontend::Witness { stages: f.stages(&private), words: &words };
        let mut p = jt::prover(b"bench");
        let wp = frontend::prove(&mut p, &public, &wit).expect("prove");
        let narg = p.narg().to_vec();
        let mut v = jt::verifier(b"bench", &narg);
        let wv = frontend::verify(&mut v, &public).expect("verify");
        v.finish().expect("eof");
        assert_eq!(wp, wv);
        let path = out.join(format!("narg_n{n}.bin"));
        std::fs::write(&path, &narg).expect("write");
        println!("n={n} bytes={} verified=ok file={}", narg.len(), path.display());
    }
}
