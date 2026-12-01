//! Pinned inputs shared by the Akita jobs of one full-test run.
use super::*;
use akita_params::FlatMatrix;
use akita_serialization::{Compress, Validate};
use std::{fs, path::PathBuf};

pub(super) fn directory() -> Option<PathBuf> {
    std::env::var_os("BINARY_JOLT_AKITA_SETUP_DIR").map(PathBuf::from)
}

// The seed-derived public matrix has the same capacity for both CI geometries.
const MATRIX_SHA256: [u8; 32] = hex32("cc090a236104f85e042b0e0e58c1118294a92756d576bf396e311a3309256554");

pub(super) fn matrix(dir: &Path, elements: usize) -> Result<FlatMatrix<F>> {
    let bytes = fs::read(dir.join("matrix.bin"))?;
    if sha256(&bytes) != MATRIX_SHA256 {
        return Err("shared Akita matrix digest mismatch".into());
    }
    Ok(FlatMatrix::deserialize_with_expected_shape(bytes.as_slice(), Compress::No, Validate::Yes, elements, elements)?)
}

pub(super) fn verifier(dir: &Path, geometry: &Geometry) -> Result<AkitaVerifierSetup<F>> {
    let log = geometry.log;
    let bytes = fs::read(dir.join(format!("verifier-setup-log{log}.bin")))?;
    if Some(sha256(&bytes)) != pin(log)?.verifier_setup {
        return Err(format!("shared Akita verifier setup digest mismatch for log {log}").into());
    }
    verifier_setup_from_artifact(geometry, &bytes)
}

/// Derive the registered setup and export its portable parts. The CPU backend prepares its
/// process-owned prefix commitment handles on each runner.
pub fn prepare_shared_setup(logs: &[usize], scratch: &Path, output: &Path) -> Result<()> {
    if directory().is_some() {
        return Err("unset BINARY_JOLT_AKITA_SETUP_DIR to generate a fresh setup".into());
    }
    fs::create_dir_all(output)?;
    for (index, &log) in logs.iter().enumerate() {
        let geometry = Geometry::new(log, scratch)?;
        let catalog = fs::read(scratch.join("native-catalog.json"))?;
        if metrics::hex(&sha256(&catalog)) != pin(log)?.catalog_sha256 {
            return Err(format!("derived catalog differs from the pin for log {log}").into());
        }
        fs::write(output.join(format!("catalog-log{log}.json")), catalog)?;
        let setup = derive_setup(&geometry, &registered_seed())?;
        let mut matrix = Vec::new();
        setup.setup.expanded.shared_matrix().serialize_uncompressed(&mut matrix)?;
        if sha256(&matrix) != MATRIX_SHA256 {
            return Err(format!("derived matrix differs from the shared setup pin for log {log}").into());
        }
        if index == 0 {
            fs::write(output.join("matrix.bin"), matrix)?;
        }
        let bytes = verifier_artifact(&geometry, &setup.verifier_setup)?;
        if Some(sha256(&bytes)) != pin(log)?.verifier_setup {
            return Err(format!("derived verifier setup differs from the pin for log {log}").into());
        }
        fs::write(output.join(format!("verifier-setup-log{log}.bin")), bytes)?;
    }
    Ok(())
}
