fn main() {
    if std::env::var("CARGO_CFG_TARGET_ARCH").as_deref() == Ok("riscv64") {
        // ZeroOS uses a single JAL between these symbols. Keep them within its 1 MiB reach.
        println!("cargo:rerun-if-changed=entry.order");
        println!(
            "cargo:rustc-link-arg=--symbol-ordering-file={}/entry.order",
            env!("CARGO_MANIFEST_DIR")
        );
    }
}
