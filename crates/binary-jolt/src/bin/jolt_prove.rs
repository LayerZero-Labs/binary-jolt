//! Direct users to the guest proof CLI.

fn main() {
    eprintln!("Use e2e_bench --guest <guest directory> to prove and verify a guest ELF.");
    std::process::exit(2);
}
