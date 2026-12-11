//! Compiles the mldsa batch guest through the SDK (Jolt's CLI at the pin), traces it with Jolt's tracer on a
//! generator batch and records it as a corpus entry in tests/fixtures/jolt-guests' layout, as
//! tools/jolt-examples/dumper does for Jolt's examples: `<entry>/program.elf`, `program.json` (`mem_conf` from the
//! provable attributes, plus an `mldsa` record) and `fixture/` with `input.bin` (the SDK's postcard serialization of
//! the batch), the empty advice files and `expected.json` (the generator's). It checks the guest's public output
//! against the generator's expected results and prints the trace statistics.
//!
//! usage: mldsa-batch-runner <gen-out-dir> <entry-out-dir>   (JOLT_PATH: the CLI built from the checkout)
use jolt_program::execution::JoltProgram;
use jolt_sdk::{ExecutionBackend, MemoryLayout, TraceError, TraceInputs, TraceOutput, TracerBackend};
use std::path::PathBuf;

/// Records the program and the inputs the SDK hands to the backend, then traces with Jolt's tracer.
struct Recorder {
    inner: TracerBackend,
    seen: Option<(Vec<u8>, TraceInputs)>,
}

impl ExecutionBackend for Recorder {
    type Trace = <TracerBackend as ExecutionBackend>::Trace;

    fn trace(&mut self, program: &JoltProgram, inputs: TraceInputs) -> Result<TraceOutput<Self::Trace>, TraceError> {
        self.seen = Some((program.elf_bytes().to_vec(), inputs.clone()));
        self.inner.trace(program, inputs)
    }
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    assert_eq!(args.len(), 3, "usage: mldsa-batch-runner <gen-out-dir> <entry-out-dir>");
    let gen = PathBuf::from(&args[1]);
    let dir = PathBuf::from(&args[2]);
    let batch = std::fs::read(gen.join("batch.bin")).expect("batch.bin");
    let expected_json = std::fs::read(gen.join("expected.json")).expect("expected.json");
    let expected: serde_json::Value = serde_json::from_slice(&expected_json).unwrap();
    let n = expected["n"].as_u64().unwrap();

    let target = jolt_sdk::host::default_target_dir().to_string_lossy().into_owned();
    let program = guest::compile_verify_batch(&target);
    let mut rec = Recorder { inner: TracerBackend::new(), seen: None };
    let start = std::time::Instant::now();
    let out = guest::trace_verify_batch_with_backend(&mut rec, &batch).expect("trace");
    let trace_ms = start.elapsed().as_millis();
    let (elf, inputs) = rec.seen.as_ref().expect("the SDK did not reach the backend");

    // The public output against the generator's expectation.
    assert!(!out.device.panic, "the guest panicked");
    let (valid, bitmap): (u32, [u64; 4]) = jolt_sdk::postcard::from_bytes(&out.device.outputs).expect("output");
    let want_bitmap: Vec<u64> = expected["bitmap"].as_array().unwrap().iter().map(|w| w.as_u64().unwrap()).collect();
    assert_eq!(u64::from(valid), expected["valid_count"].as_u64().unwrap(), "valid count");
    assert_eq!(&bitmap[..], &want_bitmap[..], "bitmap");

    // Trace statistics: rows (Jolt cycles, virtual sequences expanded) and RISC-V instructions (a row starts one
    // when the previous row closed its instruction: no virtual sequence, or its last row).
    let rows = out.trace.rows();
    let mut instructions = 0u64;
    let mut prev_closed = true;
    for r in rows.iter().filter(|r| !r.is_noop()) {
        if prev_closed {
            instructions += 1;
        }
        prev_closed = matches!(r.virtual_sequence_remaining(), None | Some(0));
    }
    let trace_length = out.dimensions.trace_length;

    let fx = dir.join("fixture");
    std::fs::create_dir_all(&fx).unwrap();
    std::fs::write(dir.join("program.elf"), elf).unwrap();
    let c = &inputs.memory_config;
    let json = serde_json::json!({
        "mem_conf": {
            "max_input_size": c.max_input_size, "max_output_size": c.max_output_size,
            "max_trusted_advice_size": c.max_trusted_advice_size,
            "max_untrusted_advice_size": c.max_untrusted_advice_size,
            "stack_size": c.stack_size, "heap_size": c.heap_size},
        "mldsa": {
            "source": "tools/fixture-guests/mldsa at Jolt 708e6a05, ml-dsa 0.1.2",
            "entry": dir.file_name().unwrap().to_string_lossy(),
            "args": format!("verify_batch(batch.bin of mldsa-batch-gen N = {n})"),
            "n": n, "valid_count": valid, "bitmap": bitmap,
            "trace_length": trace_length, "riscv_instructions": instructions}});
    std::fs::write(dir.join("program.json"), serde_json::to_vec_pretty(&json).unwrap()).unwrap();
    std::fs::write(fx.join("input.bin"), &inputs.inputs).unwrap();
    std::fs::write(fx.join("trusted_advice.bin"), &inputs.trusted_advice).unwrap();
    std::fs::write(fx.join("untrusted_advice.bin"), &inputs.untrusted_advice).unwrap();
    std::fs::write(fx.join("expected.json"), &expected_json).unwrap();
    let layout = MemoryLayout::new(c);
    let tape = jolt_sdk::compute_advice_tape(&program, &inputs.inputs, &inputs.untrusted_advice, &inputs.trusted_advice, &layout)
        .expect("compute_advice");
    if let Some(t) = tape {
        std::fs::write(fx.join("advice_tape.bin"), t).unwrap();
    }
    println!(
        "n={n} valid={valid} trace_length={trace_length} riscv_instructions={instructions} rows_per_sig={} trace_ms={trace_ms} elf_bytes={} input_bytes={}",
        trace_length as u64 / n,
        elf.len(),
        inputs.inputs.len()
    );
}
