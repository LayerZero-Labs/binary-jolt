//! J4h: the Jolt-example fixture dumper (J4 plan §2.12b, §5.3 item 1). For each provable function of Jolt's examples
//! at 44a878f0, with the arguments its host (`examples/*/src/main.rs`) passes, it records a corpus entry:
//! `<out>/<entry>/program.elf` (the ELF the proof runs), `program.json` (`mem_conf` from the function's
//! `#[jolt::provable]` attributes, `memory_config_<f>()`) and `fixture/` with the device's `input.bin`,
//! `trusted_advice.bin`, `untrusted_advice.bin` (the SDK's postcard serialization of the public, trusted and untrusted
//! arguments) and `advice_tape.bin` (the SDK's `compute_advice` run, as `prove_<f>` computes it; absent when the
//! guest has no advice functions).
//!
//! The SDK's generated `trace_<f>_with_backend` serializes the arguments; a recording backend captures the ELF and the
//! inputs it receives and then traces with Jolt's tracer (whose result is not used: Jolt's tracer reports come from
//! jolt-ref on the dumped entry). Nothing of the Jolt checkout is changed.
//!
//! usage: j4h-dumper <out-dir> [entry-name-filter]   (JOLT_PATH: the `jolt` CLI built from the checkout). The
//! entries are those of the build's feature sets (Cargo.toml): nostd (default), std, field, c.

use jolt_program::execution::JoltProgram;
use jolt_sdk::{ExecutionBackend, MemoryLayout, TraceError, TraceInputs, TraceOutput, TracerBackend, TrustedAdvice, UntrustedAdvice};
use std::path::{Path, PathBuf};

/// Records the program and the inputs the SDK hands to the backend, then traces with Jolt's tracer.
struct Recorder {
    inner: TracerBackend,
    seen: Option<(Vec<u8>, TraceInputs)>,
}

impl Recorder {
    fn new() -> Recorder {
        Recorder { inner: TracerBackend::new(), seen: None }
    }
}

impl ExecutionBackend for Recorder {
    type Trace = <TracerBackend as ExecutionBackend>::Trace;

    fn trace(&mut self, program: &JoltProgram, inputs: TraceInputs) -> Result<TraceOutput<Self::Trace>, TraceError> {
        self.seen = Some((program.elf_bytes().to_vec(), inputs.clone()));
        self.inner.trace(program, inputs)
    }
}

fn target_dir() -> String {
    jolt_sdk::host::default_target_dir().to_string_lossy().into_owned()
}

/// A trace result as the dumper reports it (the trace's own output is not used).
fn ok<T>(r: Result<T, TraceError>) -> Result<(), String> {
    r.map(|_| ()).map_err(|e| format!("trace: {e:?}"))
}

/// Writes one entry from what the recorder saw and the compiled program (for the advice tape).
fn write(out: &Path, name: &str, program: &jolt_sdk::host::Program, rec: &Recorder, args: &str) -> Result<(), String> {
    let (elf, inputs) = rec.seen.as_ref().ok_or("the SDK did not reach the backend")?;
    let dir = out.join(name);
    let fx = dir.join("fixture");
    std::fs::create_dir_all(&fx).map_err(|e| e.to_string())?;
    std::fs::write(dir.join("program.elf"), elf).map_err(|e| e.to_string())?;
    let c = &inputs.memory_config;
    let mem_conf = serde_json::json!({"mem_conf": {
        "max_input_size": c.max_input_size, "max_output_size": c.max_output_size,
        "max_trusted_advice_size": c.max_trusted_advice_size, "max_untrusted_advice_size": c.max_untrusted_advice_size,
        "stack_size": c.stack_size, "heap_size": c.heap_size},
        "j4h": {"source": "jolt examples at 44a878f0", "entry": name, "args": args}});
    std::fs::write(dir.join("program.json"), serde_json::to_vec_pretty(&mem_conf).unwrap()).map_err(|e| e.to_string())?;
    std::fs::write(fx.join("input.bin"), &inputs.inputs).map_err(|e| e.to_string())?;
    std::fs::write(fx.join("trusted_advice.bin"), &inputs.trusted_advice).map_err(|e| e.to_string())?;
    std::fs::write(fx.join("untrusted_advice.bin"), &inputs.untrusted_advice).map_err(|e| e.to_string())?;
    let layout = MemoryLayout::new(c);
    let tape = jolt_sdk::compute_advice_tape(program, &inputs.inputs, &inputs.untrusted_advice, &inputs.trusted_advice, &layout)
        .map_err(|e| format!("compute_advice: {e}"))?;
    if let Some(t) = tape {
        std::fs::write(fx.join("advice_tape.bin"), t).map_err(|e| e.to_string())?;
    }
    Ok(())
}

/// examples/secp256k1-ecdsa-verify/src/main.rs's (z, r, s, q).
const SECP: ([u64; 4], [u64; 4], [u64; 4], [u64; 8]) = (
    [0x9088f7ace2efcde9, 0xc484efe37a5380ee, 0xa52e52d7da7dabfa, 0xb94d27b9934d3e08],
    [0xb8fc413b4b967ed8, 0x248d4b0b2829ab00, 0x587f69296af3cd88, 0x3a5d6a386e6cf7c0],
    [0x66a82f274e3dcafc, 0x299a02486be40321, 0x6212d714118f617e, 0x9d452f63cf91018d],
    [
        0x0012563f32ed0216,
        0xee00716af6a73670,
        0x91fc70e34e00e6c8,
        0xeeb6be8b9e68868b,
        0x4780de3d5fda972d,
        0xcb1b42d72491e47f,
        0xdc7f31262e4ba2b7,
        0xdc7b004d3bb2800d,
    ],
);

/// examples/p256-ecdsa-verify/src/main.rs's (z, r, s, q).
const P256: ([u64; 4], [u64; 4], [u64; 4], [u64; 8]) = (
    [0x219f7c40307c8edf, 0x83f30a857ad8f656, 0x06d6364bd78467c1, 0x4847be4ac21fe68a],
    [0x61ba8a2e970ae87c, 0xf81746f8e6b05ab8, 0x15ab9e9a0f4fc6c8, 0x42ed5ba7de86be7d],
    [0xde14a271eb1fb4d6, 0xbb8079f1b5d7dfc7, 0x86880d7edb977acd, 0x81f8aa8845318fbf],
    [
        0xe669622e60f29fb6,
        0xc049b8923b61fa6c,
        0xc961eb74c6356d68,
        0x60fed4ba255a9d31,
        0x77a3c294d4462299,
        0xf2f1b20c2d7e9f51,
        0xa41ae9e95628bc64,
        0x7903fe1008b8bc99,
    ],
);

type Entry = (&'static str, &'static str, fn(&str) -> jolt_sdk::host::Program, fn(&mut Recorder) -> Result<(), String>);

/// (entry name, the arguments as the host passes them, compile, trace with the recorder), for the feature sets of this
/// build (Cargo.toml: one build per set).
fn entries() -> Vec<Entry> {
    let mut v: Vec<Entry> = Vec::new();
    #[cfg(feature = "nostd")]
    v.extend(nostd::entries());
    #[cfg(feature = "std")]
    v.extend(std_guests::entries());
    #[cfg(feature = "field")]
    v.extend(field::entries());
    #[cfg(feature = "c")]
    v.extend(c_guests::entries());
    v
}

#[cfg(feature = "nostd")]
mod nostd {
    use super::*;

    /// examples/recover-ecdsa/src/main.rs's key, message and signature (r ‖ s ‖ recovery id).
    fn recover_inputs() -> (Vec<u8>, [u8; 32]) {
        use secp256k1::{ecdsa::RecoverableSignature, Message, SecretKey};
        const SECRET_KEY: [u8; 32] = [
            59, 148, 11, 85, 134, 130, 61, 253, 2, 174, 59, 70, 27, 180, 51, 107, 94, 203, 174, 253, 102, 39, 170, 146,
            46, 252, 4, 143, 236, 12, 136, 28,
        ];
        let seckey = SecretKey::from_secret_bytes(SECRET_KEY).unwrap();
        let msg_digest = *b"this must be secure hash output.";
        let signature = RecoverableSignature::sign_ecdsa_recoverable(Message::from_digest(msg_digest), &seckey);
        let (recovery_id, sig) = signature.serialize_compact();
        ([&sig[..], &[recovery_id as u8]].concat(), msg_digest)
    }

    pub fn entries() -> Vec<Entry> {
        vec![
            ("fibonacci", "fib(50)", fibonacci_guest::compile_fib, |r| ok(fibonacci_guest::trace_fib_with_backend(r, 50))),
            ("collatz-single", "collatz_convergence(19)", collatz_guest::compile_collatz_convergence, |r| {
                ok(collatz_guest::trace_collatz_convergence_with_backend(r, 19))
            }),
            ("collatz-range", "collatz_convergence_range(2^68, 2^68 + 100)", collatz_guest::compile_collatz_convergence_range, |r| {
                ok(collatz_guest::trace_collatz_convergence_range_with_backend(r, 1 << 68, (1 << 68) + 100))
            }),
            ("alloc", "alloc(41)", alloc_guest::compile_alloc, |r| ok(alloc_guest::trace_alloc_with_backend(r, 41))),
            ("muldiv", "muldiv(12031293, 17, 92)", muldiv_guest::compile_muldiv, |r| ok(muldiv_guest::trace_muldiv_with_backend(r, 12031293, 17, 92))),
            ("multi-function-add", "add(5, 10)", multi_function_guest::compile_add, |r| ok(multi_function_guest::trace_add_with_backend(r, 5, 10))),
            ("multi-function-mul", "mul(5, 10)", multi_function_guest::compile_mul, |r| ok(multi_function_guest::trace_mul_with_backend(r, 5, 10))),
            ("random", "rand(1, 10)", random_guest::compile_rand, |r| ok(random_guest::trace_rand_with_backend(r, 1, 10))),
            ("overflow-stack", "overflow_stack()", overflow_guest::compile_overflow_stack, |r| ok(overflow_guest::trace_overflow_stack_with_backend(r))),
            ("overflow-heap", "overflow_heap()", overflow_guest::compile_overflow_heap, |r| ok(overflow_guest::trace_overflow_heap_with_backend(r))),
            ("overflow-increased-stack", "allocate_stack_with_increased_size()", overflow_guest::compile_allocate_stack_with_increased_size, |r| {
                ok(overflow_guest::trace_allocate_stack_with_increased_size_with_backend(r))
            }),
            ("memory-ops", "memory_ops()", memory_ops_guest::compile_memory_ops, |r| ok(memory_ops_guest::trace_memory_ops_with_backend(r))),
            ("sha2-chain", "sha2_chain([5; 32], 1000)", sha2_chain_guest::compile_sha2_chain, |r| {
                ok(sha2_chain_guest::trace_sha2_chain_with_backend(r, [5u8; 32], 1000))
            }),
            ("sha3-chain", "sha3_chain([5; 32], 100)", sha3_chain_guest::compile_sha3_chain, |r| {
                ok(sha3_chain_guest::trace_sha3_chain_with_backend(r, [5u8; 32], 100))
            }),
            ("sha2-ex", "sha2(&[5; 32])", sha2_guest::compile_sha2, |r| ok(sha2_guest::trace_sha2_with_backend(r, &[5u8; 32]))),
            ("sha3-ex", "sha3(b\"Hello, world!\")", sha3_guest::compile_sha3, |r| ok(sha3_guest::trace_sha3_with_backend(r, b"Hello, world!"))),
            ("merkle-tree", "merkle_tree(&[5; 32], T([6; 32]), T([7; 32]), U([8; 32]))", merkle_tree_guest::compile_merkle_tree, |r| {
                ok(merkle_tree_guest::trace_merkle_tree_with_backend(
                    r,
                    &[5u8; 32],
                    TrustedAdvice::new([6u8; 32]),
                    TrustedAdvice::new([7u8; 32]),
                    UntrustedAdvice::new([8u8; 32]),
                ))
            }),
            ("advice-consumer", "advice_consumer(42, T(10), U(32))", advice_consumer_guest::compile_advice_consumer, |r| {
                ok(advice_consumer_guest::trace_advice_consumer_with_backend(r, 42, TrustedAdvice::new(10u64), UntrustedAdvice::new(32u64)))
            }),
            ("hash-bench", "hashbench()", hashbench_guest::compile_hashbench, |r| ok(hashbench_guest::trace_hashbench_with_backend(r))),
            ("btreemap", "btreemap(50)", btreemap_guest::compile_btreemap, |r| ok(btreemap_guest::trace_btreemap_with_backend(r, 50))),
            ("secp256k1-ecdsa-verify", "secp256k1_ecdsa_verify(z, r, s, q) of the host", secp256k1_ecdsa_verify_guest::compile_secp256k1_ecdsa_verify, |r| {
                let (z, rr, s, q) = SECP;
                ok(secp256k1_ecdsa_verify_guest::trace_secp256k1_ecdsa_verify_with_backend(r, z, rr, s, q))
            }),
            ("p256-ecdsa-verify", "p256_ecdsa_verify(z, r, s, q) of the host", p256_ecdsa_verify_guest::compile_p256_ecdsa_verify, |r| {
                let (z, rr, s, q) = P256;
                ok(p256_ecdsa_verify_guest::trace_p256_ecdsa_verify_with_backend(r, z, rr, s, q))
            }),
            ("backtrace-nostd", "panic_backtrace_nostd(true) (the host's default JOLT_BT_TRIGGER)", backtrace_guest_nostd::compile_panic_backtrace_nostd, |r| {
                ok(backtrace_guest_nostd::trace_panic_backtrace_nostd_with_backend(r, true))
            }),
            ("recover-ecdsa", "recover(&sig, msg) of the host's key and message", recover_ecdsa_guest::compile_recover, |r| {
                let (sig, msg) = recover_inputs();
                ok(recover_ecdsa_guest::trace_recover_with_backend(r, &sig, msg))
            }),
        ]
    }
}

#[cfg(feature = "std")]
mod std_guests {
    use super::*;

    pub fn entries() -> Vec<Entry> {
        vec![
            ("modinv", "modinv(3, 11)", modinv_guest::compile_modinv, |r| ok(modinv_guest::trace_modinv_with_backend(r, 3, 11))),
            ("advice-demo", "advice_demo(221, [1..5], [0..9])", advice_demo_guest::compile_advice_demo, |r| {
                ok(advice_demo_guest::trace_advice_demo_with_backend(r, 221u8, vec![1usize, 2, 3, 4, 5], vec![0usize, 1, 2, 3, 4, 5, 6, 7, 8, 9]))
            }),
            ("stdlib-int-to-string", "int_to_string(81)", stdlib_guest::compile_int_to_string, |r| ok(stdlib_guest::trace_int_to_string_with_backend(r, 81))),
            ("stdlib-string-concat", "string_concat(20)", stdlib_guest::compile_string_concat, |r| ok(stdlib_guest::trace_string_concat_with_backend(r, 20))),
            ("stdlib-parallel-sum-of-squares", "parallel_sum_of_squares(101)", stdlib_guest::compile_parallel_sum_of_squares, |r| {
                ok(stdlib_guest::trace_parallel_sum_of_squares_with_backend(r, 101))
            }),
            ("backtrace-std", "panic_backtrace_std(true) (the host's default JOLT_BT_TRIGGER)", backtrace_guest_std::compile_panic_backtrace_std, |r| {
                ok(backtrace_guest_std::trace_panic_backtrace_std_with_backend(r, true))
            }),
            ("large-alloc-roundtrip", "large_alloc_roundtrip()", large_alloc_guest::compile_large_alloc_roundtrip, |r| {
                ok(large_alloc_guest::trace_large_alloc_roundtrip_with_backend(r))
            }),
            ("large-alloc-shared-heap", "shared_heap_roundtrip()", large_alloc_guest::compile_shared_heap_roundtrip, |r| {
                ok(large_alloc_guest::trace_shared_heap_roundtrip_with_backend(r))
            }),
        ]
    }
}

#[cfg(feature = "field")]
mod field {
    use super::*;
    use jolt_field::{CanonicalBytes, Ring};
    /// The field of the field-inline build (examples/field-ops/src/main.rs: `pub type Fr = VerifierField`).
    type Fr = jolt_sdk::VerifierField;

    /// examples/field-ops/src/main.rs's PAIRS and expected eq(r, x) limbs.
    const PAIRS: [[u64; 2]; 4] = [[3, 5], [7, 2], [11, 13], [1, 9]];

    fn expected_limbs() -> [u64; 4] {
        let one = Fr::from_u64(1);
        let e = PAIRS.iter().fold(one, |acc, [r, x]| {
            let (r, x) = (Fr::from_u64(*r), Fr::from_u64(*x));
            acc * (r * x + (one - r) * (one - x))
        });
        let mut bytes = [0u8; 32];
        e.to_bytes_le(&mut bytes);
        let mut limbs = [0u64; 4];
        for (l, c) in limbs.iter_mut().zip(bytes.chunks_exact(8)) {
            *l = u64::from_le_bytes(c.try_into().unwrap());
        }
        limbs
    }

    pub fn entries() -> Vec<Entry> {
        vec![
            ("field-ops", "eval_eq_mle(PAIRS, limbs(eq_mle(PAIRS))) of the host", field_ops_guest::compile_eval_eq_mle, |r| {
                ok(field_ops_guest::trace_eval_eq_mle_with_backend(r, PAIRS, expected_limbs()))
            }),
            ("field-limbs", "check_limb_conversions(Some([1, 2, 3, 4, 5, 6]), Some(4))", field_limbs_guest::compile_check_limb_conversions, |r| {
                ok(field_limbs_guest::trace_check_limb_conversions_with_backend(r, Some([1, 2, 3, 4, 5, 6]), Some(4)))
            }),
        ]
    }
}

#[cfg(feature = "c")]
mod c_guests {
    use super::*;

    pub fn entries() -> Vec<Entry> {
        vec![("malloc", "alloc(12345)", malloc_guest::compile_alloc, |r| ok(malloc_guest::trace_alloc_with_backend(r, 12345)))]
    }
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let out = PathBuf::from(args.get(1).expect("usage: j4h-dumper <out-dir> [filter]"));
    let filter = args.get(2).cloned().unwrap_or_default();
    let mut failed = 0;
    for (name, call, compile, trace) in entries() {
        if !name.contains(&filter) {
            continue;
        }
        let result = std::panic::catch_unwind(|| {
            let program = compile(&target_dir());
            let mut rec = Recorder::new();
            // The trace may fail or panic (a guest that faults in the tracer): the inputs are recorded before it
            // runs; without them the error is the entry's.
            let traced = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| trace(&mut rec)));
            if rec.seen.is_none() {
                return Err(match traced {
                    Ok(Err(e)) => e,
                    Ok(Ok(())) => "the SDK did not reach the backend".into(),
                    Err(_) => "the trace panicked before the backend".into(),
                });
            }
            write(&out, name, &program, &rec, call)
        });
        match result {
            Ok(Ok(())) => eprintln!("{name}: {call}: written"),
            Ok(Err(e)) => {
                failed += 1;
                eprintln!("{name}: {call}: FAILED: {e}")
            }
            Err(_) => {
                failed += 1;
                eprintln!("{name}: {call}: FAILED: panic while compiling")
            }
        }
    }
    std::process::exit(if failed > 0 { 1 } else { 0 });
}
