//! The trusted-advice provider's tool: commit a trusted string under the build's backend and print C_T and
//! its digest (specs/binary-jolt/jolt/J7-advice.md J7.3; J4.3 item 7; J10.1, J10.3, J10.5).
//!
//! Usage: jolt_trusted_advice <program.json> <trusted_advice.bin> [--out <dir>]
//!
//! The program's `MemoryConfig` (`mem_conf`) gives s_T, the trusted maximum rounded up to 8 (Π4 with the owner's
//! decision D1); the string is at most s_T bytes (J7.4). The tool builds the trusted slot (n_T = log2(8·s_T) logical
//! variables; committed at c_T = J4m's `slots::committed_log` carriers, zeros above the logical slice, J10.4, J10.5) and
//! commits it through J4m's slot-local `slots::precommit` under `pcs::DefaultPcs`, the backend the build's
//! `default-pcs-*` feature names (plan §2.15 item 17). It prints s_T, n_T, c_T and the SHA-256 of the canonical carriers,
//! then C_T's encoding (hex, also written to `<out>/trusted_advice.commitment`) and its statement digest
//! digest_framed(`magnetar/jolt/trusted-advice`, [the Jolt backend byte, encoding]) (J4.3 item 7). A refusal exits 2.

use binary_jolt::jolt_eei::layout::{Layout, MemConfig};
use binary_jolt::pcs::{KeyEnv, Lifetime, Pcs, Role};
use binary_jolt::prover::advice::{trusted_slot_spec, AdviceError, TrustedAdvice, TRUSTED_SLOT};
use binary_jolt::statement_jolt::trusted_advice_digest;
use binary_jolt::prover::params::Backend;
use binary_jolt::prover::slots;
use sha2::{Digest, Sha256};
use std::path::{Path, PathBuf};

fn refuse(why: impl std::fmt::Display) -> ! {
    eprintln!("jolt_trusted_advice: refused: {why}");
    std::process::exit(2)
}

fn hex(b: &[u8]) -> String {
    b.iter().map(|x| format!("{x:02x}")).collect()
}

/// Π4 (Jolt's layout, the maxima rounded up to 8, D1) and the slot's logical slice (J7.3, J7.4).
#[cfg_attr(not(any(feature = "default-pcs-akita", feature = "default-pcs-whir", feature = "default-pcs-flock")), allow(dead_code))]
fn slice(config: &MemConfig, string: &[u8]) -> Result<(u64, TrustedAdvice), String> {
    let layout = Layout::new(config).map_err(|e| AdviceError::Layout(e).to_string())?;
    let s_t = layout.trusted_advice_end - layout.trusted_advice_start;
    Ok((s_t, TrustedAdvice::new(string, s_t).map_err(|e| e.to_string())?))
}

/// Commits `string`'s trusted slot under `B` through J4m's `slots::precommit`; prints the slot, C_T and its digest, and
/// writes C_T's encoding to `out`.
#[cfg_attr(not(any(feature = "default-pcs-akita", feature = "default-pcs-whir", feature = "default-pcs-flock")), allow(dead_code))]
fn commit<B: Pcs>(config: &MemConfig, string: &[u8], out: &Path) -> Result<(), String> {
    let backend = Backend::of(B::ID).ok_or_else(|| format!("{:?} has no Jolt backend byte (S9)", B::ID))?;
    let (s_t, slice) = slice(config, string)?;
    let c_t = slots::committed_log::<B>(TRUSTED_SLOT, Role::TrustedAdvice, Lifetime::Trusted, slice.n_t()).map_err(|e| e.to_string())?;
    let carriers = slice.carriers(c_t).map_err(|e| e.to_string())?;
    let mut h = Sha256::new();
    for c in &carriers {
        h.update(c.to_le_bytes());
    }
    println!("s_T = {s_t} bytes, |string| = {} bytes, n_T = {}, c_T = {c_t} ({backend:?})", string.len(), slice.n_t());
    println!("carriers sha256 = {}", hex(&h.finalize()));
    let scratch = out.join("scratch");
    std::fs::create_dir_all(&scratch).map_err(|e| format!("{}: {e}", scratch.display()))?;
    let (_, encoding) = slots::precommit::<B>(&trusted_slot_spec(c_t), &carriers, &KeyEnv { scratch: &scratch }).map_err(|e| e.to_string())?;
    let path = out.join("trusted_advice.commitment");
    std::fs::write(&path, &encoding).map_err(|e| format!("{}: {e}", path.display()))?;
    println!("C_T = {}", hex(&encoding));
    println!("C_T digest (J4.3 item 7) = {}", hex(&trusted_advice_digest(backend as u8, &encoding)));
    Ok(())
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 3 {
        eprintln!("usage: jolt_trusted_advice <program.json> <trusted_advice.bin> [--out <dir>]");
        std::process::exit(1);
    }
    let out = args.iter().position(|a| a == "--out").and_then(|i| args.get(i + 1)).map_or_else(|| PathBuf::from("."), PathBuf::from);
    // program_size does not move the advice regions (J5.3): the I/O block is the six sizes'.
    let json = std::fs::read(&args[1]).unwrap_or_else(|e| refuse(format!("{}: {e}", args[1])));
    let config = MemConfig::from_program_json(&json, 0).unwrap_or_else(|e| refuse(e));
    let string = std::fs::read(&args[2]).unwrap_or_else(|e| refuse(format!("{}: {e}", args[2])));
    #[cfg(any(feature = "default-pcs-akita", feature = "default-pcs-whir", feature = "default-pcs-flock"))]
    commit::<binary_jolt::pcs::DefaultPcs>(&config, &string, &out).unwrap_or_else(|e| refuse(e));
    #[cfg(not(any(feature = "default-pcs-akita", feature = "default-pcs-whir", feature = "default-pcs-flock")))]
    {
        let _ = (&config, &string, &out);
        refuse("built without a default-pcs-* feature: no backend to commit under");
    }
}
