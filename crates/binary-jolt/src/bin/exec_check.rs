//! Executor throughput on the T73 loop-with-memory program, and the witness rows on its trace.
//!
//! usage: exec_check [log_cycles=22] [artifact_dir] [--isa rv64imac|rv64im]
//!
//! The default runs the RV64IMAC EEI (RV64IMAC on the halfword table); `--isa rv64im` runs the same
//! program on the BitZ word table (the test oracle; no witness rows: the RV64IMAC circuit reads the
//! halfword table).
//!
//! usage: exec_check --elf FILE [--stop SYMBOL] [--max-cycles N] [--signature OUT]
//!
//! Runs an ELF on the RV64IMAC executor (execute-only; docs/rv64imac-plan.md M2): entry 0, code below 2^16,
//! every loaded byte in RAM (L = 20), zero registers. It stops at the halt, at `--stop`'s address or after
//! `--max-cycles` (default 10^8), and prints the halt state, a0 and the ACT4 RAM console (`rvmodel_console`).
//! `--signature` writes begin_signature..end_signature in Sail's format (one 64-bit word per line, hex, most
//! significant byte first). Exit status 0 iff the run halted through EBREAK with a0 = 1 (the ACT4 DUT's pass) or
//! reached `--stop`; 2 if the ELF does not fit the EEI (entry point not 0, code beyond 2^16).

use binary_jolt::circuit::Circuit;
use binary_jolt::exec::{self, elf, inputs::TraceInputs, Config, Init, Isa, DEFAULT_LOG_RAM_WORDS};
use binary_jolt::rom::enc;
use binary_jolt::witness;
use std::time::Instant;

fn take(args: &mut Vec<String>, flag: &str) -> Option<String> {
    let i = args.iter().position(|a| a == flag)?;
    let v = args.get(i + 1).cloned().unwrap_or_else(|| panic!("{flag} needs a value"));
    args.drain(i..i + 2);
    Some(v)
}

fn run_elf(path: &str, mut args: Vec<String>) -> ! {
    let stop_symbol = take(&mut args, "--stop");
    let max_cycles: u64 = take(&mut args, "--max-cycles").map(|s| s.parse().unwrap()).unwrap_or(100_000_000);
    let signature = take(&mut args, "--signature");
    let file = elf::Elf::parse(&std::fs::read(path).unwrap_or_else(|e| panic!("{path}: {e}"))).unwrap_or_else(|e| panic!("{path}: {e}"));
    let image = file.image().unwrap_or_else(|e| {
        eprintln!("{path}: not runnable on binary-jolt's EEI: {e}");
        std::process::exit(2)
    });
    let stop = stop_symbol.as_ref().map(|s| file.symbol(s).unwrap_or_else(|| panic!("no symbol {s}")));
    let t = Instant::now();
    let run = elf::run(&image, DEFAULT_LOG_RAM_WORDS, stop, max_cycles, |_, _| {}).unwrap_or_else(|e| panic!("{e}"));
    let m = &run.machine;
    println!(
        "{path}: {:?} after {} cycles ({:.1} ms): pc {:#x}, halt {}, cause {}, a0 {:#x}; code {} bytes, {} nonzero RAM words",
        run.end,
        run.cycles,
        t.elapsed().as_secs_f64() * 1e3,
        m.pc,
        m.halt,
        m.cause,
        m.regs[10],
        image.code_end,
        image.memory.len()
    );
    if let Some(base) = file.symbol("rvmodel_console") {
        print!("{}", run.console(base));
    }
    if let Some(out) = signature {
        let (b, e) = (file.symbol("begin_signature").expect("begin_signature"), file.symbol("end_signature").expect("end_signature"));
        let lines: String = run.ram_words(b, ((e - b) / 8) as usize).iter().map(|w| format!("{w:016x}\n")).collect();
        std::fs::write(&out, lines).unwrap_or_else(|e| panic!("{out}: {e}"));
    }
    let pass = match run.end {
        elf::End::Halted => m.cause == 3 && m.regs[10] == 1,
        elf::End::Stopped => true,
        _ => false,
    };
    std::process::exit(if pass { 0 } else { 1 });
}

fn main() {
    let mut args: Vec<String> = std::env::args().collect();
    if let Some(path) = take(&mut args, "--elf") {
        run_elf(&path, args);
    }
    let isa = match args.iter().position(|a| a == "--isa") {
        Some(i) => {
            let v = args.remove(i + 1);
            args.remove(i);
            match v.as_str() {
                "rv64im" => Isa::Rv64im,
                "rv64imac" => Isa::Rv64imac,
                other => panic!("unknown --isa {other}"),
            }
        }
        None => Isa::Rv64imac,
    };
    let log: u32 = args.get(1).map(|s| s.parse().unwrap()).unwrap_or(22);
    let dir = args.get(2).cloned();
    assert!(dir.is_none() || isa == Isa::Rv64imac, "witness rows need the halfword table (the RV64IMAC protocol)");
    let cycles = 1usize << log;
    // 9 cycles per iteration plus 8 setup/exit cycles: halt shortly before the end of the trace.
    let iterations = ((cycles - 64) / 9) as u32;
    let words = enc::loop_program(iterations);

    let t = Instant::now();
    let rom = isa.rom(&words).unwrap_or_else(|e| panic!("{e}"));
    let rom_s = t.elapsed().as_secs_f64();
    let init = Init::eei(&[0; 128], &[0; 128], &[]).unwrap();
    let cfg = Config { isa, ..Config::default() };
    println!("isa {isa:?}: cycle record = {} bytes, ROM build ({} rows) = {:.2} ms", std::mem::size_of::<exec::Cycle>(), rom.rows().len(), rom_s * 1e3);

    let t = Instant::now();
    let trace = exec::run_with(&rom, cycles, &init, cfg).expect("satisfiable");
    let cold = t.elapsed().as_secs_f64();
    let halted_at = trace.cycles.iter().position(|c| c.halt());
    println!(
        "log={log} iterations={iterations} cold run (fresh trace buffer) = {:.1} ms ({:.0} Mcycles/s); halted at {:?}, cause {}, output {:#x}",
        cold * 1e3,
        cycles as f64 / cold / 1e6,
        halted_at,
        trace.machine.cause,
        trace.public_output
    );
    let mut buf = Vec::with_capacity(cycles);
    let mut best = f64::MAX;
    for _ in 0..5 {
        let t = Instant::now();
        let (out, _) = exec::run_into(&rom, cycles, &init, cfg, &mut buf).unwrap();
        best = best.min(t.elapsed().as_secs_f64());
        assert_eq!(out, trace.public_output);
    }
    assert!(buf == trace.cycles);
    println!("warm run (reused buffer, best of 5) = {:.1} ms ({:.0} Mcycles/s)", best * 1e3, cycles as f64 / best / 1e6);

    if let Some(dir) = dir {
        let c = Circuit::load(&dir);
        let src = TraceInputs::new(&c, &trace, &rom);
        let t = Instant::now();
        let planes = witness::generate(&c, cycles, &src);
        let gen = t.elapsed().as_secs_f64();
        let t = Instant::now();
        let bad = witness::check_f2(&c, &planes);
        println!(
            "witness::generate (parallel) = {:.1} ms, check_f2 = {:.1} ms, F2 violations = {bad}",
            gen * 1e3,
            t.elapsed().as_secs_f64() * 1e3
        );
        assert_eq!(bad, 0);
    }
}
