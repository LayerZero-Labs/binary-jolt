//! Prove and verify a Jolt guest. Also supports PCS setup, pin and site inspection.
#![allow(unexpected_cfgs)]
#[cfg(any(feature = "pcs-akita", feature = "pcs-whir", feature = "pcs-flock"))]
mod guest_bench;
use binary_jolt::pcs::Result;
#[cfg(feature = "pcs-akita")]
use binary_jolt::pcs;
#[cfg(feature = "pcs-akita")]
use std::time::Instant;

#[cfg(not(binary_jolt_system_alloc))]
#[global_allocator]
static ALLOCATOR: binary_jolt::pool::RoomAllocator = binary_jolt::pool::RoomAllocator;

#[cfg(all(feature = "pcs-flock", feature = "pcs-akita"))]
fn flock_sites<B: pcs::Pcs<Params = pcs::flock::FlockParams>>(
    layout: &pcs::Layout,
    env: &pcs::KeyEnv,
) -> Result<(pcs::flock::FlockParams, Vec<pcs::Site>)> {
    let params = B::params(layout)?;
    let sites = B::sites(&params, env)?;
    Ok((params, sites))
}

#[cfg(feature = "pcs-akita")]
fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let flag = |name: &str| {
        args.iter()
            .position(|a| a == name)
            .and_then(|i| args.get(i + 1))
            .cloned()
    };
    let inspection = [
        "--prepare-shared-setup",
        "--verifier-pins",
        "--verifier-key",
        "--pcs-sites",
        "--pins",
    ];
    if !args.iter().any(|a| inspection.contains(&a.as_str())) {
        return guest_bench::run(&args, true);
    }
    let scratch = match flag("--scratch") {
        Some(dir) => std::path::PathBuf::from(dir),
        None => guest_bench::default_scratch()?,
    };
    let logs: Vec<usize> = match flag("--logs") {
        Some(v) => v
            .split(',')
            .map(|x| x.parse())
            .collect::<std::result::Result<_, _>>()?,
        None => (pcs::LOG_MIN..=pcs::LOG_MAX).collect(),
    };
    if let Some(output) = flag("--prepare-shared-setup") {
        pcs::prepare_shared_setup(&logs, &scratch, std::path::Path::new(&output))?;
        return Ok(());
    }
    if args.iter().any(|a| a == "--verifier-pins") {
        for &log in &logs {
            let digest = pcs::verifier_artifact_digest(log, &scratch.join(format!("pins-{log}")))?;
            println!(
                "verifier_pin log_carriers={log} digest={}",
                pcs::hex(&digest)
            );
        }
        return Ok(());
    }
    if let Some(log) = flag("--verifier-key") {
        // Time VerifierKey::new alone (key cache Level 1): run twice in separate processes,
        // the first derives and writes the artifact, the second loads it.
        let log: usize = log.parse()?;
        let t = Instant::now();
        let key = pcs::VerifierKey::new(log, &scratch)?;
        println!(
            "verifier_key log_carriers={log} ms={:.1}",
            t.elapsed().as_secs_f64() * 1e3
        );
        if args.iter().any(|a| a == "--check") {
            println!(
                "verifier_key log_carriers={log} equals_registered_derivation={}",
                key.equals_registered_derivation()?
            );
        }
        return Ok(());
    }
    #[cfg(feature = "pcs-flock")]
    if args.iter().any(|a| a == "--pcs-sites")
        && flag("--pcs").is_some_and(|p| p.starts_with("flock-"))
    {
        // A Flock profile's sites per trace row, with the row's live configuration (its descriptor: the Ligerito TOML
        // and binary-jolt's line), for an external site checker.
        // Each size twice: as the trace (per proof) and as a precommitted program slot (J3's program and advice slots).
        let name = flag("--pcs").unwrap_or_default();
        let (mut rows, mut pre_rows) = (serde_json::Map::new(), serde_json::Map::new());
        for &log in &logs {
            let log32 = u32::try_from(log)?;
            let program = pcs::SlotSpec {
                id: pcs::SlotId(4),
                role: pcs::Role::Program,
                lifetime: pcs::Lifetime::Preprocessed,
                log_carriers: log32,
                live_carriers: None,
            };
            for (layout, out) in [
                (pcs::Layout::trace(log32), &mut rows),
                (pcs::Layout::new(vec![program])?, &mut pre_rows),
            ] {
                let env = pcs::KeyEnv { scratch: &scratch };
                let (params, sites) = match name.as_str() {
                    "flock-slim" => flock_sites::<pcs::flock::FlockSlim>(&layout, &env)?,
                    "flock-fast" => flock_sites::<pcs::flock::FlockFast>(&layout, &env)?,
                    "flock-ud" => flock_sites::<pcs::flock::FlockUd>(&layout, &env)?,
                    other => {
                        return Err(
                            format!("--pcs {other}: flock-slim, flock-fast or flock-ud").into()
                        )
                    }
                };
                let mut row = pcs::sites_json(&sites);
                // Squeeze-run membership (J3's per-run accounting): per site row its runs, per run its PoW.
                let (runs, run_grinds) = pcs::flock::site_runs(&params)?;
                for (site, runs) in row["sites"]
                    .as_array_mut()
                    .ok_or("sites")?
                    .iter_mut()
                    .zip(&runs)
                {
                    site["runs"] = serde_json::json!(runs);
                }
                row["run_grind_bits"] = serde_json::json!(run_grinds);
                row["profile"] = params.kind.name().into();
                row["descriptor"] = String::from_utf8(params.rows[0].1.descriptor()?)?.into();
                out.insert(log.to_string(), row);
            }
        }
        let out = serde_json::json!({"backend": "flock", "profile": name, "per_log_carriers": rows, "precommitted_per_log_carriers": pre_rows});
        println!("{}", serde_json::to_string_pretty(&out)?);
        return Ok(());
    }
    if args.iter().any(|a| a == "--pcs-sites") {
        // The Fiat–Shamir sites of Akita's opening per pinned row, in the ledger's JSON (pcs::sites_json); the catalog
        // of each row is planned (or read from BINARY_SOURCE_CATALOG_CACHE) and checked against the pins.
        use binary_jolt::pcs::Pcs;
        let mut rows = serde_json::Map::new();
        for &log in &logs {
            let params = pcs::Akita::params(&pcs::Layout::trace(u32::try_from(log)?))?;
            let sites = pcs::Akita::sites(
                &params,
                &pcs::KeyEnv {
                    scratch: &scratch.join(format!("pins-{log}")),
                },
            )?;
            rows.insert(log.to_string(), pcs::sites_json(&sites));
        }
        let out = serde_json::json!({"backend": "akita", "per_log_carriers": rows});
        println!("{}", serde_json::to_string_pretty(&out)?);
        return Ok(());
    }
    if args.iter().any(|a| a == "--pins") {
        for &log in &logs {
            let d = pcs::derive_pin(log, &scratch.join(format!("pins-{log}")))?;
            println!(
                "pin log_carriers={log} row={} plan={} seed_digest={}",
                pcs::hex(&d.row_digest),
                pcs::hex(&d.grinding_plan_digest),
                pcs::hex(&d.setup_seed_digest)
            );
        }
        return Ok(());
    }
    Err("missing PCS inspection arguments".into())
}

#[cfg(all(not(feature = "pcs-akita"), any(feature = "pcs-whir", feature = "pcs-flock")))]
fn main() -> Result<()> {
    guest_bench::run(&std::env::args().skip(1).collect::<Vec<_>>(), true)
}

#[cfg(not(any(feature = "pcs-akita", feature = "pcs-whir", feature = "pcs-flock")))]
fn main() -> Result<()> {
    Err("enable a PCS backend for the guest parameters".into())
}
