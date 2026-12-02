//! - `cfg(zmm)`: x86-64 with PCLMULQDQ, AVX-512F and VPCLMULQDQ, the condition of every four-lane ZMM field kernel.
//! - `cfg(all_pcs)`: the build has every PCS backend (features `pcs-akita`, `pcs-whir` and `pcs-flock`, the
//!   default), the condition of the tests that name more than one backend.

fn main() {
    println!("cargo::rustc-check-cfg=cfg(zmm)");
    println!("cargo::rustc-check-cfg=cfg(all_pcs)");
    let arch = std::env::var("CARGO_CFG_TARGET_ARCH").unwrap_or_default();
    let features = std::env::var("CARGO_CFG_TARGET_FEATURE").unwrap_or_default();
    let has = |f: &str| features.split(',').any(|x| x == f);
    if arch == "x86_64" && has("pclmulqdq") && has("avx512f") && has("vpclmulqdq") {
        println!("cargo::rustc-cfg=zmm");
    }
    let feature = |f: &str| std::env::var_os(format!("CARGO_FEATURE_{f}")).is_some();
    if feature("PCS_AKITA") && feature("PCS_WHIR") && feature("PCS_FLOCK") {
        println!("cargo::rustc-cfg=all_pcs");
    }
}
