//! Prove and verify a guest Keccak-256 chain with the compact permutation table.
use magnetar::{
    pcs::{self, flock::FlockFast, Pcs},
    zkvm::prover::{assemble, e2e, inputs::load_guest, keccak_shout, templates},
};
use sha3::{Digest, Keccak256, Sha3_256};
use std::{path::Path, time::Instant};

#[global_allocator]
static ALLOCATOR: magnetar::runtime::pool::RoomAllocator = magnetar::runtime::pool::RoomAllocator;

fn main() -> pcs::Result<()> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    let [directory, count, mode] = args.as_slice() else {
        return Err("usage: module_bench GUEST CHAIN_LENGTH --checked-stores|--shout".into());
    };
    let count: usize = count.parse()?;
    let mut expected = [0u8; 32];
    for _ in 0..count {
        expected = Keccak256::digest(expected).into();
    }
    let (elf, config, mut fixture) = load_guest(Path::new(directory), None)?;
    let start = Instant::now();
    let (provider, calls) = keccak_shout::prepare(&elf, &config, &mut fixture, 0, 1 << 30)?;
    let provider = match mode.as_str() {
        "--checked-stores" => provider.checked_stores(),
        "--shout" => provider,
        _ => return Err("unknown Keccak input binding".into()),
    };
    let providers: &[&dyn templates::TemplateProvider] = &[
        &provider,
        &templates::virt::Virtual,
        &templates::system::System,
        &templates::traps::Traps,
        &templates::atomic::Atomics,
    ];
    let (mut parts, facts) =
        assemble::parts_from_elf::<FlockFast>(&elf, config, &fixture, providers)?;
    drop(fixture);
    if parts.statement.outputs != expected || parts.statement.panic {
        return Err("incorrect guest digest or guest panic".into());
    }
    assert_eq!(parts.slots.pcs.slots().len(), 1);
    let env = pcs::KeyEnv {
        scratch: &std::env::temp_dir(),
    };
    let params = FlockFast::params(&parts.slots.pcs)?;
    let pk = FlockFast::prover_key(&params, &env)?;
    let vk = FlockFast::verifier_key(&params, &env)?;
    parts.cpu.allow_release();
    let g = parts.take_g();
    let t = Instant::now();
    let (proof, _) = e2e::prove::<FlockFast>(&pk, &parts.public(), &parts.witness(), g, vec![])?;
    let proving = t.elapsed().as_secs_f64();
    let t = Instant::now();
    e2e::verify_unadmitted::<FlockFast>(&vk, &parts.public(), None, &proof)?;
    let verification = t.elapsed().as_secs_f64();
    let total = start.elapsed().as_secs_f64();
    if let Some(path) = std::env::var_os("MAGNETAR_BENCH_PROOF_OUT") {
        std::fs::write(path, &proof)?;
    }
    let mut inputs = Sha3_256::new();
    for entry in parts.advice_w.untrusted.chunks_exact(512).take(calls) {
        inputs.update(&entry[..200]);
    }
    let hex = |s: &[u8]| s.iter().map(|x| format!("{x:02x}")).collect::<String>();
    println!("calls={calls} active_rows={} padded_rows={} proof_bytes={} prove_s={proving:.6} verify_s={verification:.6} end_to_end_s={total:.6} digest={} inputs_sha3_256={}", facts.halt_cycle + 1, 1usize << parts.params.n, proof.len(), hex(&expected),hex(&inputs.finalize()));
    Ok(())
}
