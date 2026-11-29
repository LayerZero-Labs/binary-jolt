//! Instruction census of a guest run on the binary-jolt executor (no trace is stored, no proof).
//!
//! usage: isa_census --guest ROM --input INPUT128 [--isa rv64imac|rv64im|rv64i] [--max-cycles N] [--expect U64]
//!
//! ROM and INPUT128 are as for e2e_bench. Runs the EEI machine until it halts (or N cycles,
//! default 2^28) and prints one JSON object: active cycles before the halt (the trace length; the
//! smallest provable T = 2^n needs at least one halted cycle, so n = ceil(log2(cycles + 1))), the
//! halt cause, the public output, the count of every executed RV64M operation and the per-operation
//! RV64I mix. Under rv64i an M word is an illegal instruction and halts with cause 2.
//!
//! Under rv64imac (the default: the RV64IMAC EEI, docs/rv64imac-plan.md) the image runs on the halfword
//! table; rv64im and rv64i run the BitZ word table (the test oracle). Under rv64imac a
//! ROM may be a whole number of halfwords, compressed parcels and A instructions execute, and the
//! census adds the executed instructions (cycles outside A sequences), the C and A counts, the
//! sequence cycles, the image's sequence rows, and for plan Q7 the M operation set of the halfword
//! table (every even PC) against the one of the instructions a linear decode of the ROM's bytes
//! from 0 finds (the code as linked; the other 32-bit parcels are phantom words that start inside
//! an instruction or in the padding). It also reports the image's A parcels at even PCs (phantom
//! ones included), which the RV64IMAC protocol's A mode 0 compiles as illegal rows.
use binary_jolt::exec::{Init, Isa, Machine, DEFAULT_LOG_RAM_WORDS};
use binary_jolt::rom::atomic::{AInst, AOp};
use binary_jolt::rom::{self, rvc, MOp, Op};
use std::collections::BTreeMap;
use std::time::Instant;

type Result<T> = std::result::Result<T, Box<dyn std::error::Error + Send + Sync>>;

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let flag = |name: &str| args.iter().position(|a| a == name).map(|i| args[i + 1].clone());
    let path = flag("--guest").ok_or("--guest ROM required")?;
    let isa = match flag("--isa").as_deref().unwrap_or("rv64imac") {
        "rv64i" => Isa::Rv64i,
        "rv64im" => Isa::Rv64im,
        "rv64imac" => Isa::Rv64imac,
        other => return Err(format!("unknown --isa {other}").into()),
    };
    let imac = isa == Isa::Rv64imac;
    let mut bytes = std::fs::read(&path)?;
    let rom_len = bytes.len() as u32;
    if bytes.len() % if imac { 2 } else { 4 } != 0 {
        return Err(format!("ROM is not a whole number of {}", if imac { "halfwords" } else { "words" }).into());
    }
    let sha = {
        use sha2::Digest;
        sha2::Sha256::digest(&bytes).iter().map(|b| format!("{b:02x}")).collect::<String>()
    };
    bytes.resize(bytes.len().next_multiple_of(4), 0);
    let words: Vec<u32> = bytes.chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect();
    let input: [u8; 128] = std::fs::read(flag("--input").ok_or("--input required")?)?
        .try_into()
        .map_err(|_| "public input must be 128 bytes")?;
    let max: u64 = flag("--max-cycles").map(|s| s.parse()).transpose()?.unwrap_or(1 << 28);
    let expect: Option<u64> = flag("--expect").map(|s| s.parse()).transpose()?;

    let rom = isa.rom(&words)?;
    let image_m = rom.m_instructions().count();
    let mut m = Machine::new(&Init::eei(&input, &[0; 128], &[])?, DEFAULT_LOG_RAM_WORDS)?;
    let mut m_counts = [0u64; 13];
    let mut i_counts = [0u64; 52];
    let mut c_counts = [0u64; 33];
    let mut a_counts = [0u64; 22];
    let (mut active, mut instructions, mut sequence_cycles) = (0u64, 0u64, 0u64);
    let t = Instant::now();
    while !m.halt && active < max {
        let c = m.step_isa(rom.rows(), isa).map_err(|r| format!("unsatisfiable at cycle {active}: {}", r.reference_message()))?;
        if !c.active() {
            continue; // a misaligned PC traps (cause 0) without executing
        }
        active += 1;
        if !imac {
            let raw = rom.words()[c.fetch as usize];
            match (rom.row(c.fetch as usize).m, rom::decode(raw).op) {
                (Some(mi), _) if isa == Isa::Rv64im => m_counts[mi.op as usize] += 1,
                (_, Some(op)) => i_counts[op as usize] += 1,
                _ => {} // illegal word: traps
            }
            continue;
        }
        if c.pc % 2 == 1 {
            sequence_cycles += 1;
            continue;
        }
        instructions += 1;
        let p = rom.parcel(c.pc as u32);
        if let Some(ci) = rvc::decode_rvc(p) {
            c_counts[ci.op as usize] += 1;
            continue;
        }
        let raw = p as u32 | (rom.parcel(c.pc as u32 + 2) as u32) << 16;
        if let Some(a) = AInst::decode(raw) {
            a_counts[a.op as usize] += 1;
            continue;
        }
        match (rom.row(c.fetch as usize).m, rom::decode(raw).op) {
            (Some(mi), _) => m_counts[mi.op as usize] += 1,
            (_, Some(op)) => i_counts[op as usize] += 1,
            _ => {} // illegal: traps
        }
    }
    let secs = t.elapsed().as_secs_f64();
    // The halting cycle (EBREAK, or the trapping instruction) is active but leaves the machine
    // halted; `active` counts it, as the trace's last active row.
    let output = m.regs[10];
    if !m.halt {
        return Err(format!("no halt within {max} active cycles").into());
    }
    if let Some(e) = expect {
        if m.cause != 3 || output != e {
            return Err(format!("halt cause {} output {output} differs from the expected {e}", m.cause).into());
        }
    }
    let m_total: u64 = m_counts.iter().sum();
    let mul = MOp::ALL.iter().filter(|o| o.name().starts_with("MUL")).map(|&o| m_counts[o as usize]).sum::<u64>();
    let div = m_total - mul;
    let n_min = 64 - active.leading_zeros(); // ceil(log2(active + 1))
    let m_map: BTreeMap<&str, u64> = MOp::ALL.iter().map(|&o| (o.name(), m_counts[o as usize])).collect();
    let i_map: BTreeMap<&str, u64> = Op::ALL.iter().filter(|&&o| i_counts[o as usize] != 0).map(|&o| (o.name(), i_counts[o as usize])).collect();
    let mut json = serde_json::json!({
        "guest": path, "rom_sha256": sha, "isa": format!("{isa:?}").to_lowercase(),
        "image_m_instructions": image_m, "cycles": active, "n_min": n_min, "halt_cause": m.cause,
        "output": output, "m_total": m_total, "mul_total": mul, "div_rem_total": div,
        "mul_fraction": mul as f64 / active as f64, "m_fraction": m_total as f64 / active as f64,
        "m_counts": m_map, "i_counts": i_map, "exec_seconds": secs,
    });
    if imac {
        let c_map: BTreeMap<&str, u64> = rvc::COp::ALL.iter().filter(|&&o| c_counts[o as usize] != 0).map(|&o| (o.name(), c_counts[o as usize])).collect();
        let a_map: BTreeMap<&str, u64> = AOp::ALL.iter().filter(|&&o| a_counts[o as usize] != 0).map(|&o| (o.name(), a_counts[o as usize])).collect();
        // Linear decode of the ROM's bytes: instruction starts and their M operations (plan Q7).
        let (mut pc, mut linear_ops, mut linear_m) = (0u32, 0u16, 0usize);
        while pc < rom_len {
            let r = rom.row(pc as usize);
            linear_ops |= r.mop;
            linear_m += r.m.is_some() as usize;
            pc += if rvc::is_compressed(rom.parcel(pc)) { 2 } else { 4 };
        }
        let extra = serde_json::json!({
            "instructions": instructions, "sequence_cycles": sequence_cycles,
            "c_total": c_counts.iter().sum::<u64>(), "a_total": a_counts.iter().sum::<u64>(),
            "c_counts": c_map, "a_counts": a_map, "image_sequence_rows": rom.sequence_rows(),
            "image_m_ops_halfword": format!("{:#06x}", rom.m_ops()), "image_m_ops_linear": format!("{:#06x}", linear_ops),
            "image_m_parcels_linear": linear_m, "image_m_parcels_phantom": image_m - linear_m,
            "image_a_parcels": rom.a_parcels(),
        });
        json.as_object_mut().unwrap().extend(extra.as_object().unwrap().clone());
    }
    println!("{json}");
    Ok(())
}
