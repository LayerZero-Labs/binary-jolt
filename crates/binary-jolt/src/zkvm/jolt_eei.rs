//! A Jolt guest as Jolt's tracer at the pin (a16z/jolt 44a878f0) runs it: code linked at 0x8000_0000, Jolt's memory
//! layout from `program.json` `mem_conf`, the raw fixture bytes as the device's inputs and advice, and a pre-filled
//! advice tape if the fixture has one.
//!
//! - [`layout`]: Jolt's `MemoryLayout`; [`image`]: the ELF as Jolt's emulator loads it, refused where Jolt refuses
//!   it; [`decode`]: which instructions Jolt decodes; [`ext`]: the non-RV64IMAC parcels Jolt executes;
//! - [`reference`]: Jolt's tracer itself, stepped per guest instruction, the reference of tests and drivers.

pub mod decode;
pub mod ext;
pub mod image;
pub mod layout;
pub mod reference;

use image::Image;
use layout::{Layout, MemConfig};
use reference::Reference;
use std::path::Path;

/// A guest program in the Jolt EEI: its ELF, image and layout.
pub struct Program {
    pub elf: Vec<u8>,
    pub image: Image,
    pub config: MemConfig,
    pub layout: Layout,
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

/// `JoltDevice`: the guest's inputs and advice (read-only), its outputs and the panic flag.
#[derive(Clone, Debug, Default)]
pub struct Device {
    pub inputs: Vec<u8>,
    pub trusted_advice: Vec<u8>,
    pub untrusted_advice: Vec<u8>,
    pub outputs: Vec<u8>,
    pub panic: bool,
}

impl Program {
    /// The program of an ELF and its `program.json`; an ELF Jolt refuses is an error.
    pub fn new(elf: &[u8], program_json: &[u8]) -> Result<Program, String> {
        let image = Image::parse(elf)?;
        let config = MemConfig::from_program_json(program_json, image.program_size())?;
        let layout = Layout::new(&config)?;
        Ok(Program { elf: elf.to_vec(), image, config, layout })
    }

    /// Reads `program.elf` and `program.json` of an external guest program's directory.
    pub fn read(dir: &Path) -> Result<Program, String> {
        let elf = std::fs::read(dir.join("program.elf")).map_err(|e| format!("program.elf: {e}"))?;
        let json = std::fs::read(dir.join("program.json")).map_err(|e| format!("program.json: {e}"))?;
        Program::new(&elf, &json)
    }

    /// Jolt's tracer at the entry point with the fixture in the device and on the advice tape.
    pub fn reference(&self, fixture: &Fixture) -> Result<Reference, String> {
        Reference::new(&self.elf, &self.config, fixture)
    }
}
