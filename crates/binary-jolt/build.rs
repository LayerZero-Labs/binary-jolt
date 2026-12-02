//! `cfg(zmm)`: x86-64 with PCLMULQDQ, AVX-512F and VPCLMULQDQ, the condition of every four-lane ZMM field kernel.

fn main() {
    println!("cargo::rustc-check-cfg=cfg(zmm)");
    let arch = std::env::var("CARGO_CFG_TARGET_ARCH").unwrap_or_default();
    let features = std::env::var("CARGO_CFG_TARGET_FEATURE").unwrap_or_default();
    let has = |f: &str| features.split(',').any(|x| x == f);
    if arch == "x86_64" && has("pclmulqdq") && has("avx512f") && has("vpclmulqdq") {
        println!("cargo::rustc-cfg=zmm");
    }
}
