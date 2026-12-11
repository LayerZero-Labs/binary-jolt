//! Owned inputs to the Jolt-compatible proof.

use super::advice::{AdvicePublic, AdviceWitness};
use super::circuit::CircuitsJ;
use super::params::{ProgramKey, ProgramMode, ProofParams};
use super::program_slot::{ProgramPublic, ProgramWitness};
use super::ram::{RamPublic, RamWitness};
use super::slots::{SlotLayout, SlotWitness};
use super::table::TableJ;
use super::templates::STANDARD_PROVIDERS;
use super::trace::CpuWitness;
use super::types::{MWitness, PairWitness, PublicJ, WitnessJ};
use crate::zkvm::jolt_eei::layout::MemConfig;
use crate::zkvm::witness::Planes;

/// The assembly result. The prover and verifier borrow the portions they need.
pub struct ProverInputs {
    pub circuits: CircuitsJ,
    pub key: ProgramKey,
    pub params: ProofParams,
    pub statement: crate::zkvm::statement::JoltStatement,
    pub table: TableJ,
    pub ram: RamPublic,
    pub advice: AdvicePublic,
    pub program: ProgramPublic,
    pub slots: SlotLayout,
    pub cpu: CpuWitness,
    pub mplanes: Planes,
    pub tau: Vec<u32>,
    /// The pair table's τ′ and planes (design C).
    pub pair: Option<(Vec<u32>, Planes)>,
    pub ram_w: RamWitness,
    pub advice_w: AdviceWitness,
    pub program_w: ProgramWitness,
    pub slots_w: SlotWitness,
    /// Linked ML-DSA mode (specs/nullstar/mldsa.md V12): the lane's public part and witness.
    pub mldsa: Option<(crate::mldsa::lane::LanePublic, crate::mldsa::lane::LaneWitness)>,
}

impl ProverInputs {
    pub fn public(&self) -> PublicJ<'_> {
        PublicJ {
            modules: &self.table.modules,
            circuits: &self.circuits,
            key: &self.key,
            params: &self.params,
            statement: &self.statement,
            // The verifier's own code table in full-program mode (J9.3 mode 0: it rebuilds the table from the public
            // program); none in committed mode, where the program slot replaces it.
            table: (self.key.mode == ProgramMode::Full).then_some(&self.table),
            ram: &self.ram,
            advice: &self.advice,
            program: &self.program,
            slots: &self.slots,
            mldsa: self.mldsa.as_ref().map(|(p, _)| p),
        }
    }

    /// G, the trace slot's packed bits, moved out for `e2e::prove`, which frees it at the opening; the
    /// witness's `slots.words` is then empty, and Mosaic refuses to read it.
    pub fn take_g(&mut self) -> Vec<u128> {
        std::mem::take(&mut self.slots_w.words)
    }

    pub fn witness(&self) -> WitnessJ<'_> {
        WitnessJ {
            cpu: &self.cpu,
            table: &self.table,
            m: MWitness {
                mplanes: &self.mplanes,
                tau: &self.tau,
                pair: self.pair.as_ref().map(|(tau, planes)| PairWitness { tau, planes }),
            },
            ram: &self.ram_w,
            advice: &self.advice_w,
            program: &self.program_w,
            slots: &self.slots_w,
            mldsa: self.mldsa.as_ref().map(|(_, w)| w),
        }
    }
}

/// Read a corpus entry. Older exported entries keep the fixture files beside the ELF.
pub fn load_guest(
    dir: &std::path::Path,
    fixture: Option<&std::path::Path>,
) -> crate::pcs::Result<(Vec<u8>, MemConfig, crate::zkvm::jolt_eei::Fixture)> {
    let elf = std::fs::read(dir.join("program.elf"))?;
    let json = std::fs::read(dir.join("program.json"))?;
    let image = crate::zkvm::jolt_eei::image::Image::parse(&elf)?;
    let config = MemConfig::from_program_json(&json, image.program_size())?;
    let nested = dir.join("fixture");
    let fixture_dir = fixture.unwrap_or_else(|| if nested.is_dir() { &nested } else { dir });
    Ok((elf, config, crate::zkvm::jolt_eei::Fixture::read(fixture_dir)?))
}

/// Assemble a full-program guest whose fixture has trusted advice, with the standard instruction templates: T
/// committed under `B` in `env` (in production its provider does this and hands over C_T's encoding), the program key
/// from the guest's `program.json`, with the ML-DSA lane it declares (`mldsa_lane`, V12.5), and then the lane's witness
/// from T's records. Returns the parts and T's commitment, whose [`TrustedCommitment::pre`] is the trusted slot's
/// precommitment for `e2e::prove` and whose encoding the verifier takes.
pub fn guest_parts_trusted<B: crate::pcs::Pcs>(
    dir: &std::path::Path,
    fixture: Option<&std::path::Path>,
    env: &crate::pcs::KeyEnv,
) -> Result<(ProverInputs, super::assemble::TrustedCommitment<B>), String> {
    let (elf, config, input) = load_guest(dir, fixture).map_err(|e| format!("guest: {e:?}"))?;
    let json = std::fs::read(dir.join("program.json")).map_err(|e| format!("program.json: {e}"))?;
    let trusted = super::assemble::TrustedCommitment::<B>::new(&config, &input.trusted_advice, env)?;
    let pre = super::assemble::Preprocessed::<B>::full_from_json(&elf, &json, STANDARD_PROVIDERS)?;
    let (parts, _, _) = pre.parts_trusted(&input, &trusted)?;
    Ok((parts, trusted))
}

/// Assemble a full-program guest with the standard instruction templates.
pub fn guest_parts<B: crate::pcs::Pcs>(
    dir: &std::path::Path, fixture: Option<&std::path::Path>,
) -> crate::pcs::Result<ProverInputs> {
    let (elf, config, input) = load_guest(dir, fixture)?;
    Ok(super::assemble::parts_from_elf::<B>(&elf, config, &input, STANDARD_PROVIDERS)?.0)
}
