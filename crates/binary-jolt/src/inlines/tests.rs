use super::secp256k1::{self as k1, U256, N, P};
use super::*;

/// Cycles per inline of the kernels above compiled as plain RV64IMAC software (an external cost harness),
/// on binary-jolt's executor: the cycles from each `bench_*` entry to the next. Also checks every bench's output slot
/// against the native kernels on the inputs read from the ELF. Needs the guest ELF:
/// `RV_COST_ELF=… cargo test --release --lib inlines::tests::rv_cost -- --ignored --nocapture`.
#[test]
#[ignore]
fn rv_cost() {
    use crate::exec::elf::{run, Elf, End};
    let path = std::env::var("RV_COST_ELF").expect("set RV_COST_ELF to the rv-cost guest ELF");
    let elf = Elf::parse(&std::fs::read(&path).unwrap()).unwrap();
    let image = elf.image().unwrap();
    let benches = [
        ("bench_keccak256_absorb_permute", InlineKind::Keccak256AbsorbPermute),
        ("bench_sha256_compress", InlineKind::Sha256Compress),
        ("bench_blake2b_compress", InlineKind::Blake2bCompress),
        ("bench_secp256k1_mulq", InlineKind::Secp256k1MulQ),
        ("bench_secp256k1_squareq", InlineKind::Secp256k1SquareQ),
        ("bench_secp256k1_divq", InlineKind::Secp256k1DivQ),
        ("bench_secp256k1_mulr", InlineKind::Secp256k1MulR),
        ("bench_secp256k1_squarer", InlineKind::Secp256k1SquareR),
        ("bench_secp256k1_divr", InlineKind::Secp256k1DivR),
        ("bench_secp256k1_glvr", InlineKind::Secp256k1GlvrAdv),
    ];
    let mut marks: Vec<u64> = benches.iter().map(|(n, _)| elf.symbol(n).unwrap()).collect();
    marks.push(elf.symbol("bench_end").unwrap());
    let mut entered = vec![None; marks.len()];
    let mut cycle = 0u64;
    let r = run(&image, 20, None, 1 << 32, |c, _| {
        if let Some(i) = marks.iter().position(|&m| m == c.pc as u64) {
            entered[i].get_or_insert(cycle);
        }
        cycle += 1;
    })
    .unwrap();
    assert_eq!(r.end, End::Halted);

    let words = |sym: &str, n: usize| -> Vec<u64> {
        let bytes = elf.read(elf.symbol(sym).unwrap(), 8 * n).unwrap();
        bytes.chunks(8).map(|c| u64::from_le_bytes(c.try_into().unwrap())).collect()
    };
    let (state, block, a, b) = (words("STATE", 25), words("BLOCK", 18), words("A", 4), words("B", 4));
    let (a, b): (U256, U256) = (a.try_into().unwrap(), b.try_into().unwrap());
    let out_base = elf.symbol("OUT").unwrap();
    let slot = |i: usize, n: usize| r.ram_words(out_base + 8 * 25 * i as u64, n);

    let mut keccak_state: [u64; 25] = state.clone().try_into().unwrap();
    keccak::absorb_permute(&mut keccak_state, &block[..17].try_into().unwrap());
    assert_eq!(slot(0, 25), keccak_state);
    let mut h: [u32; 8] = core::array::from_fn(|i| (state[i / 2] >> (32 * (i % 2))) as u32);
    sha256::compress(&mut h, &core::array::from_fn(|i| ((block[i / 2] >> (32 * (i % 2))) as u32).swap_bytes()));
    assert_eq!(slot(1, 4), (0..4).map(|i| h[2 * i] as u64 | (h[2 * i + 1] as u64) << 32).collect::<Vec<_>>());
    let mut h2: [u64; 8] = state[..8].try_into().unwrap();
    blake2b::compress(&mut h2, &block[..16].try_into().unwrap(), [block[16], 0], [block[17].wrapping_neg(), 0]);
    assert_eq!(slot(2, 8), h2);
    assert_eq!(slot(3, 4), k1::mul(&a, &b, &P).unwrap().0);
    assert_eq!(slot(4, 4), k1::mul(&a, &a, &P).unwrap().0);
    assert_eq!(slot(5, 4), k1::div(&a, &b, &P).unwrap().0);
    assert_eq!(slot(6, 4), k1::mul(&a, &b, &N).unwrap().0);
    assert_eq!(slot(7, 4), k1::mul(&a, &a, &N).unwrap().0);
    assert_eq!(slot(8, 4), k1::div(&a, &b, &N).unwrap().0);
    assert_eq!(slot(9, 6), k1::glv_decompose(&a));

    println!("rv-cost ELF {path}: {} cycles in total", r.cycles);
    for (i, (name, kind)) in benches.iter().enumerate() {
        let cycles = entered[i + 1].unwrap() - entered[i].unwrap();
        println!("{:34} {:>9} cycles (Jolt {:>5} rows)  {name}", kind.name(), cycles, kind.jolt_cost().rows);
    }
}
