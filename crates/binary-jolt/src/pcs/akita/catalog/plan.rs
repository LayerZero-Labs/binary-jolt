use akita_error::{checked, AkitaError};
use akita_params::binary_setup::BinaryFieldProfile;
use akita_types::binary::{
    BinaryCommittedGroupManifest, BinaryIndexMap, BinaryRootColumnPolicy, BinarySourceDescriptor, BinaryRootWitnessPlan,
    OrdinaryNativeRootPlan, PrimeGroupClaim, PrimePlaneClaim, PrimePlaneManifest,
};

pub(super) fn plan(
    log: usize,
    shape: &str,
    geometry: BinaryRootColumnPolicy,
    carrier: &akita_params::GroupCommitPhaseParams,
    ordinary: Option<akita_params::GroupCommitPhaseParams>,
    dimension: usize,
) -> Result<akita_planner::prime_planes::BinaryPrimePlanePrice, AkitaError> {
    let descriptor = descriptor(log, geometry)?;
    let manifest = BinaryCommittedGroupManifest::with_field_profile(
        descriptor.clone(),
        0,
        carrier,
        BinaryFieldProfile::P128,
    )?;
    let planes = usize::from(shape != "binary-claim");
    let arity = checked::sum([log, 8]).ok_or(AkitaError::InvalidProof)?;
    let prime = PrimePlaneManifest::with_field_profile(
        &descriptor,
        (planes > 0).then(|| PrimeGroupClaim {
            point: vec![2.into(); arity],
            evaluations: vec![PrimePlaneClaim {
                polynomial: 0,
                value: 0.into(),
            }],
        }),
        BinaryFieldProfile::P128,
    )?;
    let price = akita_planner::prime_planes::price_binary_root_planes(
        &manifest, &prime, dimension, ordinary,
    )?;
    let mut canonical = BinaryRootWitnessPlan::for_profile(
        &descriptor,
        manifest.a_rank(),
        dimension,
        manifest.field_profile(),
        planes,
    )?;
    if let Some(ordinary) = ordinary {
        let ordinary =
            OrdinaryNativeRootPlan::new(ordinary, canonical.repacking().segments().len())?;
        canonical = canonical.with_ordinary(&ordinary)?;
    }
    let mut live = 0usize;
    let mut physical = 0usize;
    for (index, segment) in canonical.repacking().segments().iter().enumerate() {
        let natural = checked::product([
            segment.elements,
            segment.digits,
            segment.geometry.polynomial_modulus_dimension(),
            segment.geometry.coordinate_plane_count(),
        ])
        .ok_or(AkitaError::InvalidProof)?;
        live = checked::sum([live, natural]).ok_or(AkitaError::InvalidProof)?;
        physical = checked::sum([physical, canonical.repacking().segment_range(index)?.len()])
            .ok_or(AkitaError::InvalidProof)?;
        println!(
            "witness_segment index={index} natural_cells={natural} physical_cells={}",
            canonical.repacking().segment_range(index)?.len()
        );
    }
    println!("witness natural_cells={live} physical_cells={physical} minimal_domain={} destination_dimension={dimension}",
        canonical.repacking().domain_len());
    if price.outgoing_domain_len != canonical.repacking().domain_len()
        || price.outgoing_physical_cells != physical
    {
        return Err(AkitaError::InvalidSetup(
            "planner and canonical witness disagree".into(),
        ));
    }
    println!("planner_price planes={} d_live_digits={} d_columns={} d_rank={} outgoing_ring_elements={} canonical_plan_matches=true", price.planes, price.d_live_digits, price.d_columns, price.d_rank, price.outgoing_ring_elements);
    Ok(price)
}

fn descriptor(
    log_carriers: usize,
    policy: BinaryRootColumnPolicy,
) -> Result<BinarySourceDescriptor, AkitaError> {
    let count = checked::pow2(log_carriers).ok_or(AkitaError::InvalidProof)?;
    // Smoke exercises the same kernels with a narrow matrix; benchmark rows
    // take the admitted column count of their policy, with rank three.
    let columns = if log_carriers == 10 {
        2
    } else {
        let columns = policy.columns(log_carriers)?;
        policy.admit(log_carriers, columns)?;
        columns
    };
    let index = BinaryIndexMap::new(128, count, count, columns)?;
    let profiles =
        BinaryCommittedGroupManifest::profiles_for_field(&index, 1, 0, BinaryFieldProfile::P128)?;
    BinarySourceDescriptor::new(index, vec![[29; 32]], profiles)
}
