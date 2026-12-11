//! Compiles the linked ML-DSA guest through the SDK (Jolt's CLI at the pin), traces it with Jolt's tracer and records
//! it as a corpus entry in tests/fixtures/jolt-guests' layout: `<entry>/program.elf`, `program.json` (`mem_conf` from
//! the provable attributes, `mldsa_lane` (the set the program key declares, specs/nullstar/mldsa.md V12.5), plus an `mldsa_linked` record) and `fixture/` with `input.bin` (empty: the guest has no
//! public input), `trusted_advice.bin` (N records of the set's record size, 4096 or 8192 bytes: pk || sig || mu || tr
//! || zeros, then the message area: per record u32 LE length, six zero bytes and the message, padded to 8), `untrusted_advice.bin`
//! (N u64 LE verdict words) and `expected.json`.
//!
//! The records, messages and verdicts come from ../mldsa/gen (batch.bin: pk || mu || sig per case; tr.bin;
//! messages.bin; expected.json: ml-dsa's native `verify_mu` result per case). The SDK passes postcard-coded advice
//! arguments; this guest has none and reads the raw regions, so the backend wrapper puts the raw advice into the trace
//! inputs. The runner checks the guest's advice addresses against the host's MemoryLayout, the public output
//! (accepted count and the digest of the accepted indices) against the verdicts, that a verdict word of 2 makes the guest panic, and that a
//! changed message byte of an accepted record makes the guest drop it (its mu no longer matches).
//!
//! usage: mldsa-linked-runner <gen-out-dir> <entry-out-dir>   (JOLT_PATH: the CLI built from the checkout)
use jolt_program::execution::JoltProgram;
use jolt_sdk::{ExecutionBackend, MemoryLayout, TraceError, TraceInputs, TraceOutput, TracerBackend};
use std::path::PathBuf;

const PK: usize = guest::PK_BYTES;
const MU: usize = 64;
const SIG: usize = guest::SIG_BYTES;

/// Puts the raw advice into the inputs the SDK hands to the backend, records them, then traces with Jolt's tracer.
struct Injector {
    inner: TracerBackend,
    trusted: Vec<u8>,
    untrusted: Vec<u8>,
    seen: Option<(Vec<u8>, TraceInputs)>,
}

impl ExecutionBackend for Injector {
    type Trace = <TracerBackend as ExecutionBackend>::Trace;

    fn trace(&mut self, program: &JoltProgram, mut inputs: TraceInputs) -> Result<TraceOutput<Self::Trace>, TraceError> {
        assert!(inputs.trusted_advice.is_empty() && inputs.untrusted_advice.is_empty());
        inputs.trusted_advice = self.trusted.clone();
        inputs.untrusted_advice = self.untrusted.clone();
        self.seen = Some((program.elf_bytes().to_vec(), inputs.clone()));
        self.inner.trace(program, inputs)
    }
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    assert_eq!(args.len(), 3, "usage: mldsa-linked-runner <gen-out-dir> <entry-out-dir>");
    let gen = PathBuf::from(&args[1]);
    let dir = PathBuf::from(&args[2]);
    let batch = std::fs::read(gen.join("batch.bin")).expect("batch.bin");
    let trs = std::fs::read(gen.join("tr.bin")).expect("tr.bin");
    let messages = std::fs::read(gen.join("messages.bin")).expect("messages.bin");
    let gen_expected: serde_json::Value =
        serde_json::from_slice(&std::fs::read(gen.join("expected.json")).expect("expected.json")).unwrap();
    let n = gen_expected["n"].as_u64().unwrap() as usize;
    assert_eq!(n, guest::N, "the generator's N and the guest's N differ");
    assert_eq!(u32::from_le_bytes(batch[..4].try_into().unwrap()) as usize, n);
    assert_eq!(batch.len(), 4 + n * (PK + MU + SIG));

    // The V12 records and verdicts, and the expected output.
    let cases = gen_expected["cases"].as_array().unwrap();
    let mut trusted = vec![0u8; guest::MAX_TRUSTED_ADVICE_SIZE as usize];
    let mut untrusted = vec![0u8; guest::MAX_UNTRUSTED_ADVICE_SIZE as usize];
    let (mut valid_count, mut digest) = (0u64, 0u64);
    let mut records = Vec::new();
    // The message area after the records.
    assert_eq!(u32::from_le_bytes(messages[..4].try_into().unwrap()) as usize, n);
    // The fixed-length variant (V17) keeps each message in its record, after tr, and has no message area.
    let in_lane = guest::MSG_IN_LANE > 0;
    let (mut src_at, mut dst_at) = (4usize, guest::MSG_BASE);
    let mut first_accepted_msg = None;
    for (j, src) in batch[4..].chunks_exact(PK + MU + SIG).enumerate() {
        let (pk, rest) = src.split_at(PK);
        let (mu, sig) = rest.split_at(MU);
        let r = &mut trusted[j * guest::RECORD_BYTES..(j + 1) * guest::RECORD_BYTES];
        r[..PK].copy_from_slice(pk);
        r[PK..PK + SIG].copy_from_slice(sig);
        r[PK + SIG..PK + SIG + MU].copy_from_slice(mu);
        r[guest::TR_OFFSET..guest::TR_OFFSET + 64].copy_from_slice(&trs[64 * j..64 * j + 64]);
        // The entry: u32 LE length, six zero bytes, the message (at 2 mod 8, as in the hashed stream), padded to 8.
        let len = u32::from_le_bytes(messages[src_at..src_at + 4].try_into().unwrap()) as usize;
        if in_lane {
            assert_eq!(len, guest::MSG_IN_LANE, "the fixed-length variant's messages are MSG_IN_LANE bytes");
            let at = j * guest::RECORD_BYTES + guest::TR_OFFSET + 64;
            trusted[at..at + len].copy_from_slice(&messages[src_at + 4..src_at + 4 + len]);
        } else {
            trusted[dst_at..dst_at + 4].copy_from_slice(&messages[src_at..src_at + 4]);
            trusted[dst_at + 10..dst_at + 10 + len].copy_from_slice(&messages[src_at + 4..src_at + 4 + len]);
        }
        assert_eq!(cases[j]["index"].as_u64().unwrap() as usize, j);
        // The lane's verdict is ml-dsa's (the records hold the honest tr); every valid case's mu is its message's
        // (the generator checks it), so the guest accepts exactly the valid cases.
        let verdict = u64::from(cases[j]["valid"].as_bool().unwrap());
        untrusted[8 * j..8 * j + 8].copy_from_slice(&verdict.to_le_bytes());
        valid_count += verdict;
        if verdict == 1 {
            digest = digest.rotate_left(5) ^ (j as u64 + 1);
            if !in_lane {
                first_accepted_msg.get_or_insert(dst_at + 10);
            }
        }
        records.push(serde_json::json!({"index": j, "case": cases[j]["case"], "verdict": verdict, "message_bytes": len}));
        src_at += 4 + len;
        if !in_lane {
            dst_at = (dst_at + 10 + len).next_multiple_of(8);
        }
    }
    assert_eq!(src_at, messages.len());
    assert!(dst_at <= trusted.len(), "the message area overflows trusted advice");
    assert_eq!(valid_count, gen_expected["valid_count"].as_u64().unwrap());

    let target = jolt_sdk::host::default_target_dir().to_string_lossy().into_owned();
    let program = guest::compile_linked_verdicts(&target);
    let mut rec = Injector { inner: TracerBackend::new(), trusted: trusted.clone(), untrusted: untrusted.clone(), seen: None };
    let start = std::time::Instant::now();
    let out = guest::trace_linked_verdicts_with_backend(&mut rec).expect("trace");
    let trace_ms = start.elapsed().as_millis();
    let (elf, inputs) = rec.seen.clone().expect("the SDK did not reach the backend");

    // The guest's advice addresses against the host's layout.
    let c = &inputs.memory_config;
    let mut io_config = c.clone();
    io_config.program_size.get_or_insert(0);
    let layout = MemoryLayout::new(&io_config);
    assert_eq!(layout.trusted_advice_start, guest::TRUSTED_ADVICE_START, "trusted advice address");
    assert_eq!(layout.untrusted_advice_start, guest::UNTRUSTED_ADVICE_START, "untrusted advice address");
    assert_eq!(layout.max_trusted_advice_size, guest::MAX_TRUSTED_ADVICE_SIZE);
    assert_eq!(layout.max_untrusted_advice_size, guest::MAX_UNTRUSTED_ADVICE_SIZE);

    // The public output.
    assert!(!out.device.panic, "the guest panicked");
    let (got_valid, got_digest): (u64, u64) = jolt_sdk::postcard::from_bytes(&out.device.outputs).expect("output");
    assert_eq!(got_valid, valid_count, "accepted count");
    assert_eq!(got_digest, digest, "digest of the accepted indices");

    // A changed message byte of an accepted record: its mu no longer matches, so the guest drops it.
    if let Some(at) = first_accepted_msg {
        let mut t2 = trusted.clone();
        t2[at] ^= 1;
        let mut alt = Injector { inner: TracerBackend::new(), trusted: t2, untrusted: untrusted.clone(), seen: None };
        let alt_out = guest::trace_linked_verdicts_with_backend(&mut alt).expect("trace (changed message)");
        let (alt_valid, _): (u64, u64) = jolt_sdk::postcard::from_bytes(&alt_out.device.outputs).expect("output");
        assert_eq!(alt_valid, valid_count - 1, "a changed message must drop its record");
    }

    // A verdict word outside {0, 1} must panic the guest.
    let mut bad = untrusted.clone();
    bad[8 * (n - 1)] = 2;
    let mut neg = Injector { inner: TracerBackend::new(), trusted: trusted.clone(), untrusted: bad, seen: None };
    let neg_out = guest::trace_linked_verdicts_with_backend(&mut neg).expect("trace (bad verdict)");
    assert!(neg_out.device.panic, "a verdict word of 2 did not panic the guest");

    // Trace statistics, as ../mldsa/runner counts them.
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

    let outputs_hex: String = out.device.outputs.iter().map(|b| format!("{b:02x}")).collect();
    let expected = serde_json::json!({
        "scheme": format!("ML-DSA-{} (FIPS 204), external mu, ctx = \"\", ml-dsa 0.1.2 (verdicts: tools/fixture-guests/mldsa/gen)", guest::PARAM),
        "layout": format!("trusted advice: N records of {} B, pk ({PK}) || sig ({SIG}) || mu (64) || tr (64) || zeros, then per record u32 LE length || 6 zero bytes || message, padded to 8; untrusted advice: N u64 LE verdicts", guest::RECORD_BYTES),
        "n": n, "valid_count": valid_count, "digest": format!("{digest:#018x}"),
        "output_rule": "(accepted count, digest): record j accepted iff its verdict is 1 and SHAKE256(tr || 0 || 0 || M_j, 64) = mu; digest x = 0, x = x.rotate_left(5) ^ (j + 1) per accepted j",
        "outputs_hex": outputs_hex, "records": records});

    let fx = dir.join("fixture");
    std::fs::create_dir_all(&fx).unwrap();
    std::fs::write(dir.join("program.elf"), &elf).unwrap();
    let json = serde_json::json!({
        "mem_conf": {
            "max_input_size": c.max_input_size, "max_output_size": c.max_output_size,
            "max_trusted_advice_size": c.max_trusted_advice_size,
            "max_untrusted_advice_size": c.max_untrusted_advice_size,
            "stack_size": c.stack_size, "heap_size": c.heap_size},
        "mldsa_lane": if guest::MSG_IN_LANE > 0 {
            serde_json::json!({"set": guest::PARAM, "b": n.trailing_zeros(), "message_bytes": guest::MSG_IN_LANE})
        } else {
            serde_json::json!({"set": guest::PARAM, "b": n.trailing_zeros()})
        },
        "mldsa_linked": {
            "source": "tools/fixture-guests/mldsa-linked at Jolt 708e6a05 (records from tools/fixture-guests/mldsa/gen, ml-dsa 0.1.2)",
            "entry": dir.file_name().unwrap().to_string_lossy(),
            "args": format!("linked_verdicts() with N = {n} records and their messages in trusted advice and N verdicts in untrusted advice"),
            "n": n, "valid_count": valid_count, "message_area_bytes": dst_at - guest::MSG_BASE,
            "trusted_advice_start": format!("{:#x}", layout.trusted_advice_start),
            "untrusted_advice_start": format!("{:#x}", layout.untrusted_advice_start),
            "trace_length": trace_length, "riscv_instructions": instructions}});
    std::fs::write(dir.join("program.json"), serde_json::to_vec_pretty(&json).unwrap()).unwrap();
    std::fs::write(fx.join("input.bin"), &inputs.inputs).unwrap();
    std::fs::write(fx.join("trusted_advice.bin"), &inputs.trusted_advice).unwrap();
    std::fs::write(fx.join("untrusted_advice.bin"), &inputs.untrusted_advice).unwrap();
    std::fs::write(fx.join("expected.json"), serde_json::to_vec_pretty(&expected).unwrap()).unwrap();
    let full_layout = MemoryLayout::new(c);
    let tape = jolt_sdk::compute_advice_tape(&program, &inputs.inputs, &inputs.untrusted_advice, &inputs.trusted_advice, &full_layout)
        .expect("compute_advice");
    if let Some(t) = tape {
        std::fs::write(fx.join("advice_tape.bin"), t).unwrap();
    }
    println!(
        "n={n} valid={valid_count} trace_length={trace_length} riscv_instructions={instructions} trace_ms={trace_ms} elf_bytes={} trusted_bytes={} untrusted_bytes={} panic_on_bad_verdict=ok changed_message_dropped=ok",
        elf.len(),
        inputs.trusted_advice.len(),
        inputs.untrusted_advice.len()
    );
}
