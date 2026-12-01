//! J2: a Jolt-compatible execute-only mode (docs/jolt-guest-plan.md J2; no protocol change).
//!
//! Runs a Jolt guest ELF as Jolt's tracer at the pin (a16z/jolt 44a878f0) runs it: code linked at 0x8000_0000,
//! Jolt's memory layout from `program.json` `mem_conf` (advice,
//! inputs, outputs, panic and termination words below RAM; program, stack canary, stack and heap above), the raw
//! fixture bytes as the device's inputs and advice, a pre-filled advice tape if the fixture has one, every register
//! zero at `e_entry` in M-mode, Jolt's CSRs, RV64A, its 0x5B instructions and its inlines, and its halt (a PC
//! stall) and faults. Bit-exact with the tracer is the contract; the differential against the tracer is an external harness.
//!
//! - [`layout`]: Jolt's `MemoryLayout`; [`image`]: the ELF as Jolt's emulator loads it, refused where Jolt refuses
//!   it; [`decode`]: which instructions Jolt decodes;
//! - the code image compiles to the Jolt table [`crate::rom::Rom::jolt`] (RV64IMAC rows for RV64IC and M parcels);
//!   [`ext`] decodes the other parcels as Jolt does; [`inline`] dispatches inlines to a backend;
//! - [`machine`] executes (the table for the loaded text, Jolt's fetch from memory elsewhere), keeps a memory
//!   census, a running digest of every step's effect and a state hash every 2^20 steps.
//!
//! The RV64IMAC prover, verifier and statement refuse the Jolt table ([`crate::rom::JOLT_EXECUTE_ONLY`]), as they
//! refuse the word-table oracle: this mode proves nothing.

pub mod decode;
pub mod ext;
pub mod image;
pub mod inline;
pub mod layout;
pub mod machine;
pub mod temps;

use crate::rom::Rom;
use image::Image;
use layout::{Layout, MemConfig};
use machine::{Device, Fault, Machine};
use std::path::Path;

/// A guest program in the Jolt EEI: its image, layout and Jolt table.
pub struct Program {
    pub image: Image,
    pub config: MemConfig,
    pub layout: Layout,
    pub rom: Rom,
    /// SHA-256 of the ELF file.
    pub elf_sha256: String,
}

/// One fixture: the raw bytes of `input.bin`, `trusted_advice.bin` and `untrusted_advice.bin` (missing files are
/// empty), which Jolt's host passes to the device unchanged, and `advice_tape.bin`, the advice tape the SDK's first
/// (`compute_advice`) run leaves and passes to the proving run (`create_emulator`'s `advice_tape`; absent: an empty
/// tape, as a tracer run without one gets `None`).
#[derive(Clone, Debug, Default)]
pub struct Fixture {
    pub input: Vec<u8>,
    pub trusted_advice: Vec<u8>,
    pub untrusted_advice: Vec<u8>,
    pub advice_tape: Option<Vec<u8>>,
}

impl Fixture {
    pub fn read(dir: &Path) -> std::io::Result<Fixture> {
        let read = |name: &str| -> std::io::Result<Option<Vec<u8>>> {
            let p = dir.join(name);
            if p.exists() { std::fs::read(p).map(Some) } else { Ok(None) }
        };
        Ok(Fixture {
            input: read("input.bin")?.unwrap_or_default(),
            trusted_advice: read("trusted_advice.bin")?.unwrap_or_default(),
            untrusted_advice: read("untrusted_advice.bin")?.unwrap_or_default(),
            advice_tape: read("advice_tape.bin")?,
        })
    }
}

impl Program {
    /// The program of an ELF and its `program.json`; an ELF Jolt refuses is an error.
    pub fn new(elf: &[u8], program_json: &[u8]) -> Result<Program, String> {
        use sha2::{Digest, Sha256};
        let image = Image::parse(elf)?;
        let config = MemConfig::from_program_json(program_json, image.program_size())?;
        let layout = Layout::new(&config)?;
        let rom = Rom::jolt(&image.code_words())?;
        Ok(Program { image, config, layout, rom, elf_sha256: machine::hex(&Sha256::digest(elf)) })
    }

    /// Reads `program.elf` and `program.json` of an external guest program's directory.
    pub fn read(dir: &Path) -> Result<Program, String> {
        let elf = std::fs::read(dir.join("program.elf")).map_err(|e| format!("program.elf: {e}"))?;
        let json = std::fs::read(dir.join("program.json")).map_err(|e| format!("program.json: {e}"))?;
        Program::new(&elf, &json)
    }

    /// A machine at the entry point with the fixture in the device and on the advice tape (`create_emulator`'s
    /// size checks; the tape's read position starts at 0, `AdviceTape::from_bytes`).
    pub fn machine(&self, fixture: &Fixture) -> Result<Machine<'_>, String> {
        // The capacities s_in, s_T, s_U: the maxima rounded up to 8, as Jolt's `create_emulator` under the SDK's rounded
        // `MemoryConfig` (J7.1's "J2 fix", J14.4 D1).
        let c = &self.config;
        let round8 = |x: u64| x.div_ceil(8) * 8;
        for (name, len, max) in [
            ("input", fixture.input.len(), round8(c.max_input_size)),
            ("trusted advice", fixture.trusted_advice.len(), round8(c.max_trusted_advice_size)),
            ("untrusted advice", fixture.untrusted_advice.len(), round8(c.max_untrusted_advice_size)),
        ] {
            if len as u64 > max {
                return Err(format!("{name} too long: {len} bytes, max {max}"));
            }
        }
        let device = Device {
            inputs: fixture.input.clone(),
            trusted_advice: fixture.trusted_advice.clone(),
            untrusted_advice: fixture.untrusted_advice.clone(),
            ..Device::default()
        };
        let mut m = Machine::new(
            self.layout,
            (self.image.text_start, self.image.text_end),
            self.rom.rows(),
            self.rom.words(),
            &self.image.loaded,
            self.image.entry,
            device,
        )?;
        m.advice_tape = fixture.advice_tape.clone().unwrap_or_default();
        m.image = Some(&self.image);
        Ok(m)
    }
}

/// The outcome of a run: `Ok` if the guest halted, the fault otherwise (the machine holds the state either way).
pub type Outcome = Result<(), Fault>;
