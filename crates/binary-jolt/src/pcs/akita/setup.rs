//! Registered seed derivation, weak in-process cache and pinned verifier artifacts.

use super::*;

/// Build the prover handles from the seed. A shared artifact can supply the registered matrix and verifier setup.
pub(super) fn derive_setup(geometry: &Geometry, seed: &AkitaSetupSeed) -> Result<SeedSetup> {
    let timing = std::env::var_os("BINARY_JOLT_SETUP_TIMING").is_some();
    let started = std::time::Instant::now();
    let step = |name: &str| {
        if timing {
            eprintln!("setup_step log={} {name} at_ms={:.1}", geometry.log, started.elapsed().as_secs_f64() * 1e3);
        }
    };
    let mut capacity = akita_params::SetupMatrixCapacity::minimum();
    for row in geometry.scheme.schedules().catalog().rows() {
        capacity.num_field_elements = capacity
            .num_field_elements
            .max(akita_params::setup_matrix_capacity_for_schedule(row.schedule())?.num_field_elements);
    }
    let descriptor = AkitaSetupDescriptor {
        max_num_vars: geometry.log.max(geometry.carrier.group.num_vars()),
        max_num_batched_polys: 1,
        num_field_elements: capacity.num_field_elements,
        setup_seed: seed.clone(),
    };
    descriptor.check().map_err(|e| format!("setup descriptor: {e}"))?;
    let shared = shared_setup::directory().filter(|_| seed == &registered_seed());
    let matrix = match &shared {
        Some(dir) => shared_setup::matrix(dir, capacity.num_field_elements)?,
        None => akita_types::derive_public_matrix_prefix::<F>(capacity.num_field_elements, seed),
    };
    step("matrix");
    let expanded = Arc::new(AkitaExpandedSetup::from_trusted_seed_derived_parts_unchecked(descriptor, matrix));
    let mut setup = AkitaProverSetup {
        expanded: expanded.clone(),
        prefix_slots: akita_cpu_backend::SetupPrefixProverRegistry::new(seed.clone()),
    };
    let backend = Arc::new(Backend::new(expanded)?);
    step("backend");
    let prefixes =
        backend.prepare_binary_typed_prefixes(&geometry.manifest, &geometry.typed, &geometry.first, &geometry.later)?;
    step("typed_prefixes");
    setup.prefix_slots = backend.export_setup_prefixes(&geometry.later)?;
    step("export_prefixes");
    if let Some(dir) = shared {
        let verifier_setup = shared_setup::verifier(&dir, geometry)?;
        return Ok(SeedSetup { setup, backend, prefixes, verifier_setup });
    }
    let ordinary =
        geometry.scheme.setup_verifier_for_schedule(&setup, &geometry.schedule, &geometry.carrier_layout()?)?;
    step("ordinary_verifier");
    let verifier_setup = backend.prepare_binary_typed_verifier_setup(
        &ordinary,
        &geometry.manifest,
        &geometry.typed,
        &geometry.first,
        &prefixes.get(&geometry.first).ok_or("missing typed prefix")?.public,
    )?;
    step("typed_verifier");
    Ok(SeedSetup { setup, backend, prefixes, verifier_setup })
}

/// A weak entry shares one seed-derived setup for as long as any key holds it.
type SetupEntry = ([u8; 32], std::sync::Weak<SeedSetup>);
static SETUPS: std::sync::Mutex<Vec<SetupEntry>> = std::sync::Mutex::new(Vec::new());

pub(super) fn setup_cache_key(geometry: &Geometry) -> [u8; 32] {
    let id = &geometry.identity;
    let key = digest_framed(b"magnetar/base/registered-setup-memo", &[&id.protocol, &id.geometry, &id.setup]);
    #[cfg(test)]
    let key = tests::memo_scope::key(key);
    key
}

fn live_setup(entries: &mut Vec<SetupEntry>, key: [u8; 32]) -> Option<Arc<SeedSetup>> {
    entries.retain(|(_, weak)| weak.strong_count() > 0);
    entries.iter().find(|(k, _)| *k == key).and_then(|(_, weak)| weak.upgrade())
}

pub(super) fn cached_setup(key: [u8; 32]) -> Result<Option<Arc<SeedSetup>>> {
    let mut entries = SETUPS.lock().map_err(|_| "registered setup memo poisoned")?;
    Ok(live_setup(&mut entries, key))
}

pub(super) fn registered_setup(geometry: &Geometry) -> Result<Arc<SeedSetup>> {
    let key = setup_cache_key(geometry);
    if let Some(setup) = cached_setup(key)? {
        return Ok(setup);
    }
    // Derivation can run Rayon work. Holding the lock here could deadlock on a stolen setup job.
    let setup = Arc::new(derive_setup(geometry, &registered_seed())?);
    let mut entries = SETUPS.lock().map_err(|_| "registered setup memo poisoned")?;
    if let Some(published) = live_setup(&mut entries, key) {
        return Ok(published);
    }
    entries.push((key, Arc::downgrade(&setup)));
    Ok(setup)
}

pub(super) const VERIFIER_ARTIFACT_TAG: &[u8] = b"magnetar/base/verifier-setup-cache/v1";

/// The verifier setup's prefix part in canonical bytes: everything [`VerifierKey`] keeps beyond
/// the public matrix, which is re-derived from the registered seed on load. Tag, PCS identity,
/// matrix length, the prefix registry (public prefix commitments, uncompressed) and the context
/// of every slot in registry order.
pub(super) fn verifier_artifact(geometry: &Geometry, setup: &AkitaVerifierSetup<F>) -> Result<Vec<u8>> {
    let mut out = Vec::new();
    out.extend_from_slice(VERIFIER_ARTIFACT_TAG);
    let id = &geometry.identity;
    for part in [&id.protocol, &id.geometry, &id.setup] {
        out.extend_from_slice(part);
    }
    out.extend_from_slice(&(setup.expanded().descriptor().num_field_elements as u64).to_le_bytes());
    let mut registry = Vec::new();
    setup.prefix_slots().serialize_with_mode(&mut registry, akita_serialization::Compress::No)?;
    out.extend_from_slice(&(registry.len() as u64).to_le_bytes());
    out.extend_from_slice(&registry);
    // Akita serializes commitment rows in compact form (ring dimension 0); keep each row's
    // dimension so the loaded registry equals the derived one exactly.
    for (_, prefix) in setup.prefix_slots().iter() {
        out.extend_from_slice(&(prefix.commitment.rows.len() as u64).to_le_bytes());
        for row in &prefix.commitment.rows {
            out.extend_from_slice(&(row.ring_dim() as u64).to_le_bytes());
        }
    }
    for (slot, _) in setup.prefix_slots().iter() {
        match setup.prefix_context(slot) {
            Some(context) => {
                out.push(1);
                out.extend_from_slice(&(context.len() as u64).to_le_bytes());
                out.extend_from_slice(context);
            }
            None => out.push(0),
        }
    }
    Ok(out)
}

pub(super) fn sha256(bytes: &[u8]) -> [u8; 32] {
    use sha2::Digest;
    sha2::Sha256::digest(bytes).into()
}

/// The digest to pin for N = 2^log (derives the setup from the registered seed). Like [`derive_pin`] it
/// takes the unpinned geometry, so a row can be pinned before it is admitted; for a pinned row the
/// geometry, and so the artifact, are the same.
pub fn verifier_artifact_digest(log: usize, scratch: &Path) -> Result<[u8; 32]> {
    let geometry = Geometry::unpinned(log, scratch)?;
    let setup = registered_setup(&geometry)?;
    Ok(sha256(&verifier_artifact(&geometry, &setup.verifier_setup)?))
}

/// Rebuild the verifier setup from authenticated artifact bytes: the matrix prefix comes from
/// the registered seed here (the descriptor of `to_verifier_setup`), the prefix part from the
/// artifact, whose digest the caller checked against the row's `verifier_setup` pin ([`PINS`]).
pub(super) fn verifier_setup_from_artifact(geometry: &Geometry, bytes: &[u8]) -> Result<AkitaVerifierSetup<F>> {
    let mut reader = ArtifactReader(bytes);
    let id = &geometry.identity;
    if reader.take(VERIFIER_ARTIFACT_TAG.len())? != VERIFIER_ARTIFACT_TAG
        || reader.take(32)? != id.protocol
        || reader.take(32)? != id.geometry
        || reader.take(32)? != id.setup
    {
        return Err("verifier setup artifact for another identity".into());
    }
    let capacity =
        akita_params::verifier_setup_matrix_capacity_for_schedule(&geometry.schedule, &geometry.carrier_layout()?)?;
    if reader.u64()? != capacity.num_field_elements as u64 {
        return Err("verifier setup artifact has another matrix length".into());
    }
    let registry_len = usize::try_from(reader.u64()?)?;
    let registry = akita_types::SetupPrefixVerifierRegistry::<F>::deserialize_with_mode(
        reader.take(registry_len)?,
        akita_serialization::Compress::No,
        akita_serialization::Validate::Yes,
        &(),
    )?;
    let mut restored = akita_types::SetupPrefixVerifierRegistry::<F>::new(registry.setup_seed().clone());
    for (_, prefix) in registry.iter() {
        let count = usize::try_from(reader.u64()?)?;
        if count != prefix.commitment.rows.len() {
            return Err("verifier setup artifact row count mismatch".into());
        }
        let mut rows = Vec::with_capacity(count);
        for row in &prefix.commitment.rows {
            let ring_dim = usize::try_from(reader.u64()?)?;
            rows.push(akita_types::RingVec::from_coeffs_with_ring_dim(row.coeffs().to_vec(), ring_dim)?);
        }
        restored.insert(akita_types::SetupPrefixVerifierSlot {
            id: prefix.id.clone(),
            commitment: akita_types::SetupPrefixPublicCommitment { rows },
        })?;
    }
    let registry = restored;
    let seed = registered_seed();
    let descriptor = AkitaSetupDescriptor {
        max_num_vars: geometry.log.max(geometry.carrier.group.num_vars()),
        max_num_batched_polys: 1,
        num_field_elements: capacity.num_field_elements,
        setup_seed: seed.clone(),
    };
    descriptor.check().map_err(|e| format!("setup descriptor: {e}"))?;
    let matrix = akita_types::derive_public_matrix_prefix::<F>(capacity.num_field_elements, &seed);
    let expanded = Arc::new(AkitaExpandedSetup::from_trusted_seed_derived_parts_unchecked(descriptor, matrix));
    let slots: Vec<SetupPrefixSlotId> = registry.iter().map(|(slot, _)| slot.clone()).collect();
    let mut setup = AkitaVerifierSetup::from_parts(expanded, registry)?;
    for slot in slots {
        if reader.take(1)?[0] == 1 {
            let len = usize::try_from(reader.u64()?)?;
            setup = setup.with_prefix_context(slot, reader.take(len)?.to_vec())?;
        }
    }
    if !reader.0.is_empty() {
        return Err("trailing bytes in verifier setup artifact".into());
    }
    Ok(setup)
}

/// Bounds-checked cursor over artifact bytes.
struct ArtifactReader<'a>(&'a [u8]);

impl<'a> ArtifactReader<'a> {
    fn u64(&mut self) -> Result<u64> {
        Ok(u64::from_le_bytes(self.take(8)?.try_into()?))
    }

    fn take(&mut self, len: usize) -> Result<&'a [u8]> {
        if self.0.len() < len {
            return Err("truncated verifier setup artifact".into());
        }
        let (head, tail) = self.0.split_at(len);
        self.0 = tail;
        Ok(head)
    }
}

/// The verifier's setup, in order of cost: (Level 0) the setup this process already derived from
/// the registered seed; (Level 1) `scratch/verifier-setup-n{n}.bin` when its SHA-256 equals the
/// pin for n; otherwise derived from the registered seed, after which the artifact is written
/// (atomically) for the next process. An artifact without a matching pin is never used.
pub(super) fn verifier_setup(geometry: &Geometry, scratch: &Path) -> Result<AkitaVerifierSetup<F>> {
    if let Some(cached) = cached_setup(setup_cache_key(geometry))? {
        return Ok(cached.verifier_setup.clone());
    }
    if let Some(dir) = shared_setup::directory() {
        return shared_setup::verifier(&dir, geometry);
    }
    let pin = PINS[geometry.log - LOG_MIN].verifier_setup;
    let path = scratch.join(format!("verifier-setup-log{}.bin", geometry.log));
    if let (Some(pin), Ok(bytes)) = (pin, std::fs::read(&path)) {
        if sha256(&bytes) == pin {
            if let Ok(setup) = verifier_setup_from_artifact(geometry, &bytes) {
                return Ok(setup);
            }
        }
    }
    let derived = registered_setup(geometry)?;
    let bytes = verifier_artifact(geometry, &derived.verifier_setup)?;
    if pin == Some(sha256(&bytes)) {
        use std::io::Write;
        if let Ok(mut temporary) = tempfile::NamedTempFile::new_in(scratch) {
            if temporary.write_all(&bytes).is_ok() {
                let _ = temporary.persist(path);
            }
        }
    }
    Ok(derived.verifier_setup.clone())
}
