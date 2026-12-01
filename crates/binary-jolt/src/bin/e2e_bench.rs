//! End-to-end binary-jolt (RV64IMAC: the halfword table for every image) timing: execution and witness
//! (CPU planes and the M table), packing, commitment, frontend, opening and verification, through
//! `binary_jolt::pcs`. Experimental, non-admitted.
//!
//! usage: e2e_bench <n> [reps] [--guest ROM --input INPUT128 [--expect U64]] [--a-mode 0|1] [--l L] [--scratch DIR]
//!                  [--pcs akita|whir|whir16|flock-slim|flock-fast|flock-ud [--rv64imac-any-backend]] [--prover-mode repeated|single] [--shared-cycles]
//!        e2e_bench --pins
//!        e2e_bench --pcs-sites [--logs L1,L2,...]
//!        e2e_bench --pcs-sites --pcs flock-slim|flock-fast|flock-ud [--logs L1,L2,...]   (feature `pcs-flock`, J7f)
//!
//! The table is the halfword table under A mode `--a-mode` (default 0: A words are illegal, RV64IMC; 1:
//! RV64A, for images with A instructions; the A mode is a byte of the parameter set). The M circuit is
//! the one of the image's op set (`Rom::m_ops`, printed as m_ops). ℓ (the M table
//! has 2^ℓ rows) is `mtable::NO_TABLE` without M operations (no M block), else the least
//! ℓ >= mtable::L_MIN covering the trace's M cycles unless --l gives it; the carrier count
//! N = 2^(n_G - 7) follows from (n, ℓ).
//!
//! Without --guest the workload is `testkit::random_program(0xC0FFEE, ...)`, the frontend
//! benchmarks' random program. With --guest, ROM is a raw little-endian code image (at most
//! 2^16 bytes, a whole number of halfwords: an RV64IMC image may end on a compressed parcel; the
//! last odd byte count is refused) and INPUT128 the 128-byte public input window. The keys (catalog and setup) are
//! derived once per process and timed separately. Per rep, `exec` (the executed trace) is timed on
//! its own and `prove` runs from that trace to the proof: witness planes, packing of P, commitment,
//! frontend and opening (the scope of classic's prove timers). Rep 0 is the cold proof (first use of the
//! backend caches), later reps are warm. BINARY_SOURCE_CATALOG_CACHE points at the `wide-c-v1`
//! catalogs. the base protocol: the frontend ends with Mosaic; its bit claim is opened as an Akita width-1 word
//! claim (no ring switch).
//!
//! The statement is the RV64IMAC protocol's, whose spec has no backend byte: an RV64IMAC proof is an Akita proof, so the run proves with
//! Akita (`pcs::RV64IMAC_BACKEND`) whatever the build's `default-pcs-*` feature, and the RV64IMAC protocol's reference digests never depend on
//! it (the selection brief's requirement 5; `tests/e2e_bench_rv64imac.rs` checks it under each default). `--pcs` with
//! another backend is refused: an RV64IMAC statement has no backend byte, so its proof is Akita's. Until e2e_bench has a
//! Jolt mode, benchmarking another backend on the RV64IMAC statement needs `--pcs whir|whir16|flock-*` together
//! with `--rv64imac-any-backend`, and its output is a benchmark of that backend, not an RV64IMAC proof (binary WHIR at rate 1/4
//! `whir`, or 1/16 `whir16`, the optional smallest-proof profile for multi-GPU nodes; flock's slim, fast and P-UD
//! profiles `flock-slim`, `flock-fast`, `flock-ud`, J7f). `pcs::DefaultPcs` / `pcs::DEFAULT_BACKEND`
//! (binary WHIR by default) belong to the Jolt mode's (kind-1) entry points, not to this binary.
//!
//! `--prover-mode` is the prover key's `pcs::ProverMode`: `repeated` (the default) keeps Akita's setup caches between
//! proofs; `single` releases them after each commit and derives them again during Mosaic, for one proof per process
//! (large-n runs). The proof bytes are the same.
//!
//! BINARY_JOLT_BITZ_R1 (benchmarks only) sets BitZ's r₁ (the t rule's least t, `bitz::Profile::t_for`) in the parameter
//! set that both the prover and the verifier use (default `bitz::Profile::SHIPPED`, r₁ = 17); a value outside 12..=20 is
//! an error.
// `binary_jolt_system_alloc` is set through RUSTFLAGS only (no manifest feature declares it).
#![allow(unexpected_cfgs)]
use binary_jolt::bitz;
use binary_jolt::circuit::Circuit;
use binary_jolt::columns::ColumnMap;
use binary_jolt::exec::{self, inputs::TraceInputs, Config, Init};
use binary_jolt::frontend::{Public, Schedule};
use binary_jolt::pcs::{self, OwnedPairs, OwnedWitness, PcsIdentity, ProveTimings, ProverKey, Sizes, VerifierKey, VerifyTimings};
use binary_jolt::mtable::{self, MTable};
use binary_jolt::mtable_pair::{self, PairTable};
use binary_jolt::rom::{AMode, Rom};
use binary_jolt::{frontend, mosaic, testkit, twist, witness};
use std::time::Instant;

type Result<T> = std::result::Result<T, Box<dyn std::error::Error + Send + Sync>>;

/// Large allocations outside the table pool release pooled tables first (`pool::RoomAllocator`),
/// which is part of the measured prover configuration. `--cfg binary_jolt_system_alloc` in RUSTFLAGS
/// builds the binary on the system allocator instead: the library path without the allocator's
/// high-water rule (a benchmark arm).
#[cfg(not(binary_jolt_system_alloc))]
#[global_allocator]
static ALLOCATOR: binary_jolt::pool::RoomAllocator = binary_jolt::pool::RoomAllocator;

fn ms(s: f64) -> String {
    format!("{:.1}", s * 1e3)
}

/// The parameter set's BitZ profile: BitZ's, or r₁ from BINARY_JOLT_BITZ_R1 (benchmarks vary it).
fn bitz_profile() -> Result<bitz::Profile> {
    let Some(v) = std::env::var_os("BINARY_JOLT_BITZ_R1") else { return Ok(bitz::Profile::SHIPPED) };
    let r1: usize = v.to_str().and_then(|s| s.parse().ok()).ok_or("BINARY_JOLT_BITZ_R1 is not a number")?;
    let profile = bitz::Profile { r1, ..bitz::Profile::SHIPPED };
    profile.check().map_err(|e| format!("BINARY_JOLT_BITZ_R1: {e:?}"))?;
    Ok(profile)
}

/// The keys of the run's PCS backend (`--pcs`).
#[allow(clippy::large_enum_variant)]
enum Backend {
    Akita(ProverKey, VerifierKey),
    #[cfg(feature = "pcs-whir")]
    Whir(pcs::hash::whir::WhirKey, pcs::hash::whir::WhirKey),
    #[cfg(feature = "pcs-whir")]
    Whir16(pcs::hash::whir::WhirKey, pcs::hash::whir::WhirKey),
    #[cfg(feature = "pcs-flock")]
    FlockSlim(pcs::flock::FlockKey),
    #[cfg(feature = "pcs-flock")]
    FlockFast(pcs::flock::FlockKey),
    #[cfg(feature = "pcs-flock")]
    FlockUd(pcs::flock::FlockKey),
}

impl Backend {
    /// Binary WHIR's keys for the trace layout of 2^log carriers (transparent: no setup to load).
    #[cfg(feature = "pcs-whir")]
    fn whir<B: pcs::Pcs<ProverKey = pcs::hash::whir::WhirKey, VerifierKey = pcs::hash::whir::WhirKey>>(
        log: usize,
        scratch: &std::path::Path,
    ) -> Result<(pcs::hash::whir::WhirKey, pcs::hash::whir::WhirKey)> {
        let params = B::params(&pcs::Layout::trace(u32::try_from(log)?))?;
        let env = pcs::KeyEnv { scratch };
        Ok((B::prover_key(&params, &env)?, B::verifier_key(&params, &env)?))
    }

    fn name(&self) -> &'static str {
        match self {
            Backend::Akita(..) => "akita",
            #[cfg(feature = "pcs-whir")]
            Backend::Whir(..) => "whir-r2",
            #[cfg(feature = "pcs-whir")]
            Backend::Whir16(..) => "whir-r4",
            #[cfg(feature = "pcs-flock")]
            Backend::FlockSlim(..) => "flock-slim",
            #[cfg(feature = "pcs-flock")]
            Backend::FlockFast(..) => "flock-fast",
            #[cfg(feature = "pcs-flock")]
            Backend::FlockUd(..) => "flock-ud",
        }
    }

    fn identities(&self) -> (PcsIdentity, PcsIdentity) {
        #[cfg(any(feature = "pcs-whir", feature = "pcs-flock"))]
        use pcs::PcsKey;
        match self {
            Backend::Akita(p, v) => (p.geometry.identity, v.geometry.identity),
            #[cfg(feature = "pcs-whir")]
            Backend::Whir(p, v) | Backend::Whir16(p, v) => (p.identity(), v.identity()),
            #[cfg(feature = "pcs-flock")]
            Backend::FlockSlim(key) | Backend::FlockFast(key) | Backend::FlockUd(key) => (key.identity(), key.identity()),
        }
    }

    fn prove(&self, public: &Public, witness: OwnedWitness, pairs: Option<OwnedPairs>, schedule: Schedule) -> Result<(Vec<u8>, Sizes, ProveTimings)> {
        Ok(match self {
            Backend::Akita(p, _) => pcs::seam::prove_with_schedule::<pcs::Akita>(p, public, witness, pairs, schedule)?,
            #[cfg(feature = "pcs-whir")]
            Backend::Whir(p, _) => pcs::seam::prove_with_schedule::<pcs::hash::DefaultHash>(p, public, witness, pairs, schedule)?,
            #[cfg(feature = "pcs-whir")]
            Backend::Whir16(p, _) => pcs::seam::prove_with_schedule::<pcs::hash::whir::BinaryWhir<pcs::hash::whir::Sixteenth>>(p, public, witness, pairs, schedule)?,
            #[cfg(feature = "pcs-flock")]
            Backend::FlockSlim(key) => pcs::seam::prove_with_schedule::<pcs::flock::FlockSlim>(key, public, witness, pairs, schedule)?,
            #[cfg(feature = "pcs-flock")]
            Backend::FlockFast(key) => pcs::seam::prove_with_schedule::<pcs::flock::FlockFast>(key, public, witness, pairs, schedule)?,
            #[cfg(feature = "pcs-flock")]
            Backend::FlockUd(key) => pcs::seam::prove_with_schedule::<pcs::flock::FlockUd>(key, public, witness, pairs, schedule)?,
        })
    }

    fn verify(&self, public: &Public, proof: &[u8], schedule: Schedule) -> Result<VerifyTimings> {
        Ok(match self {
            Backend::Akita(_, v) => pcs::seam::verify_with_schedule::<pcs::Akita>(v, public, proof, schedule)?.1,
            #[cfg(feature = "pcs-whir")]
            Backend::Whir(_, v) => pcs::seam::verify_with_schedule::<pcs::hash::DefaultHash>(v, public, proof, schedule)?.1,
            #[cfg(feature = "pcs-whir")]
            Backend::Whir16(_, v) => pcs::seam::verify_with_schedule::<pcs::hash::whir::BinaryWhir<pcs::hash::whir::Sixteenth>>(v, public, proof, schedule)?.1,
            #[cfg(feature = "pcs-flock")]
            Backend::FlockSlim(key) => pcs::seam::verify_with_schedule::<pcs::flock::FlockSlim>(key, public, proof, schedule)?.1,
            #[cfg(feature = "pcs-flock")]
            Backend::FlockFast(key) => pcs::seam::verify_with_schedule::<pcs::flock::FlockFast>(key, public, proof, schedule)?.1,
            #[cfg(feature = "pcs-flock")]
            Backend::FlockUd(key) => pcs::seam::verify_with_schedule::<pcs::flock::FlockUd>(key, public, proof, schedule)?.1,
        })
    }
}

/// A Flock profile's key for the trace layout of 2^log carriers (one key proves and verifies), its rows printed.
#[cfg(feature = "pcs-flock")]
fn flock_key<B: pcs::Pcs<Params = pcs::flock::FlockParams, ProverKey = pcs::flock::FlockKey>>(log: usize, scratch: &std::path::Path) -> Result<pcs::flock::FlockKey> {
    let params = B::params(&pcs::Layout::trace(u32::try_from(log)?))?;
    println!("pcs=flock profile={:?} {}", params.kind, params.rows.iter().map(|(_, r)| format!("m={} cap_depth={} queries={:?} rates={:?}", r.m, r.cap_depth, r.verifier.queries, r.verifier.log_inv_rates)).collect::<String>());
    Ok(B::prover_key(&params, &pcs::KeyEnv { scratch })?)
}

#[cfg(feature = "pcs-flock")]
fn flock_sites<B: pcs::Pcs<Params = pcs::flock::FlockParams>>(layout: &pcs::Layout, env: &pcs::KeyEnv) -> Result<(pcs::flock::FlockParams, Vec<pcs::Site>)> {
    let params = B::params(layout)?;
    let sites = B::sites(&params, env)?;
    Ok((params, sites))
}

/// The default scratch directory, `e2e-base-<uid>` in the temporary directory, private to the user. The key setup
/// writes there under fixed names (the planner's catalog copy, the verifier-setup artifact and its temporary file),
/// following symlinks: in a shared temporary directory such as Linux's /tmp, a fixed-name directory another user
/// created first would let that user redirect those writes to any file the benchmark's user can write. The directory
/// is created with mode 0700, and an existing one must be a real directory owned by the user and closed to group and
/// others; otherwise pass `--scratch`.
#[cfg(unix)]
fn default_scratch() -> Result<std::path::PathBuf> {
    use std::os::unix::fs::{DirBuilderExt, MetadataExt};
    // SAFETY: getuid has no preconditions and cannot fail.
    let uid = unsafe { libc::getuid() };
    let dir = std::env::temp_dir().join(format!("e2e-base-{uid}"));
    match std::fs::DirBuilder::new().mode(0o700).create(&dir) {
        Err(e) if e.kind() != std::io::ErrorKind::AlreadyExists => return Err(e.into()),
        _ => {}
    }
    let meta = std::fs::symlink_metadata(&dir)?;
    if !meta.is_dir() || meta.uid() != uid || meta.mode() & 0o077 != 0 {
        return Err(format!("{} is not a private directory of this user: pass --scratch", dir.display()).into());
    }
    Ok(dir)
}

/// The default scratch directory: `e2e-base` in the (per-user) temporary directory.
#[cfg(not(unix))]
fn default_scratch() -> Result<std::path::PathBuf> {
    Ok(std::env::temp_dir().join("e2e-base"))
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let flag = |name: &str| args.iter().position(|a| a == name).map(|i| args[i + 1].clone());
    let scratch = match flag("--scratch") {
        Some(dir) => std::path::PathBuf::from(dir),
        None => default_scratch()?,
    };
    let logs: Vec<usize> = match flag("--logs") {
        Some(v) => v.split(',').map(|x| x.parse()).collect::<std::result::Result<_, _>>()?,
        None => (pcs::LOG_MIN..=pcs::LOG_MAX).collect(),
    };
    if let Some(output) = flag("--prepare-shared-setup") {
        pcs::prepare_shared_setup(&logs, &scratch, std::path::Path::new(&output))?;
        return Ok(());
    }
    if args.iter().any(|a| a == "--verifier-pins") {
        for &log in &logs {
            let digest = pcs::verifier_artifact_digest(log, &scratch.join(format!("pins-{log}")))?;
            println!("verifier_pin log_carriers={log} digest={}", pcs::hex(&digest));
        }
        return Ok(());
    }
    if let Some(log) = flag("--verifier-key") {
        // Time VerifierKey::new alone (key cache Level 1): run twice in separate processes,
        // the first derives and writes the artifact, the second loads it.
        let log: usize = log.parse()?;
        let t = Instant::now();
        let key = pcs::VerifierKey::new(log, &scratch)?;
        println!("verifier_key log_carriers={log} ms={:.1}", t.elapsed().as_secs_f64() * 1e3);
        if args.iter().any(|a| a == "--check") {
            println!("verifier_key log_carriers={log} equals_registered_derivation={}", key.equals_registered_derivation()?);
        }
        return Ok(());
    }
    #[cfg(feature = "pcs-flock")]
    if args.iter().any(|a| a == "--pcs-sites") && flag("--pcs").is_some_and(|p| p.starts_with("flock-")) {
        // A Flock profile's sites per trace row, with the row's live configuration (its descriptor: the Ligerito TOML
        // and binary-jolt's line), for an external site checker.
        // Each size twice: as the trace (per proof) and as a precommitted program slot (J3's program and advice slots).
        let name = flag("--pcs").unwrap_or_default();
        let (mut rows, mut pre_rows) = (serde_json::Map::new(), serde_json::Map::new());
        for &log in &logs {
            let log32 = u32::try_from(log)?;
            let program = pcs::SlotSpec { id: pcs::SlotId(4), role: pcs::Role::Program, lifetime: pcs::Lifetime::Preprocessed, log_carriers: log32, live_carriers: None };
            for (layout, out) in [(pcs::Layout::trace(log32), &mut rows), (pcs::Layout::new(vec![program])?, &mut pre_rows)] {
                let env = pcs::KeyEnv { scratch: &scratch };
                let (params, sites) = match name.as_str() {
                    "flock-slim" => flock_sites::<pcs::flock::FlockSlim>(&layout, &env)?,
                    "flock-fast" => flock_sites::<pcs::flock::FlockFast>(&layout, &env)?,
                    "flock-ud" => flock_sites::<pcs::flock::FlockUd>(&layout, &env)?,
                    other => return Err(format!("--pcs {other}: flock-slim, flock-fast or flock-ud").into()),
                };
                let mut row = pcs::sites_json(&sites);
                // Squeeze-run membership (J3's per-run accounting): per site row its runs, per run its PoW.
                let (runs, run_grinds) = pcs::flock::site_runs(&params)?;
                for (site, runs) in row["sites"].as_array_mut().ok_or("sites")?.iter_mut().zip(&runs) {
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
            let sites = pcs::Akita::sites(&params, &pcs::KeyEnv { scratch: &scratch.join(format!("pins-{log}")) })?;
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
    // Flags without a value; every other flag takes the next argument.
    const SWITCHES: [&str; 3] = ["--verifier-first", "--rv64imac-any-backend", "--shared-cycles"];
    let positional: Vec<&String> = {
        let mut out = Vec::new();
        let mut i = 0;
        while i < args.len() {
            if SWITCHES.contains(&args[i].as_str()) {
                i += 1;
            } else if args[i].starts_with("--") {
                i += 2;
            } else {
                out.push(&args[i]);
                i += 1;
            }
        }
        out
    };
    let n: usize = positional.first().map(|s| s.parse()).transpose()?.unwrap_or(20);
    let reps: usize = positional.get(1).map(|s| s.parse()).transpose()?.unwrap_or(3);
    let t_cycles = 1usize << n;
    let threads = rayon::current_num_threads();

    // Workload: the program image and the EEI initial state.
    let (label, words, input) = match flag("--guest") {
        Some(path) => {
            let mut bytes = std::fs::read(&path)?;
            if bytes.len() % 2 != 0 {
                return Err("ROM is not a whole number of halfwords".into());
            }
            // The image is the little-endian words of the zero-padded bytes (a trailing halfword is
            // the low half of the last word).
            bytes.resize(bytes.len().next_multiple_of(4), 0);
            let words: Vec<u32> = bytes.chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect();
            let input: [u8; 128] = std::fs::read(flag("--input").ok_or("--guest needs --input")?)?
                .try_into()
                .map_err(|_| "public input must be 128 bytes")?;
            (format!("guest:{path}"), words, input)
        }
        None => ("testkit:random_program(0xC0FFEE)".to_string(), testkit::random_program(0xC0FFEE, t_cycles - t_cycles / 8 - 4), [0u8; 128]),
    };
    // The RV64IMAC table under the A mode of the parameter set (default 0: the benchmark workloads have no A
    // instruction).
    let a_mode = match flag("--a-mode").as_deref() {
        None | Some("0") => AMode::Illegal,
        Some("1") => AMode::Rv64a,
        Some(other) => return Err(format!("--a-mode {other}: 0 or 1").into()),
    };
    let rom = Rom::halfword(&words, a_mode)?;
    let init = Init::eei(&input, &[0; 128], &[])?;
    let pm = twist::ram::public_memory(&init);
    let private = twist::ram::private_window(&init);
    let circuit = Circuit::ram20();
    let map = ColumnMap::new(&circuit);
    // The M circuit of the image's op set (ROM specialization; none used without M operations).
    let ops = rom.m_ops();
    let schedule = if args.iter().any(|a| a == "--shared-cycles") {
        Schedule::SharedCycles
    } else {
        Schedule::Separate
    };
    let mcircuit = Circuit::m_table_for(n, ops);
    let mmap = ColumnMap::new(&mcircuit);
    let expect: Option<u64> = flag("--expect").map(|s| s.parse()).transpose()?;
    // ℓ′ and ℓ from one execution (outside every timer): the M-cycle count of the trace and the
    // MUL/MULHU pairs (design C, bitz.md M16; `--lp 0` turns the pair table off).
    let (m_count, pair_count) = {
        let trace = exec::run_with(&rom, t_cycles, &init, Config::default())?;
        let pairs = if ops == 0 { 0 } else { mtable_pair::find_pairs(&trace, &rom).len() };
        (mtable::m_cycles(&trace, &rom).len(), pairs)
    };
    let lp: usize = match flag("--lp") {
        Some(v) => v.parse()?,
        None => mtable_pair::choose_lp(n, m_count, pair_count),
    };
    let live_pairs = if lp == mtable::NO_TABLE { 0 } else { pair_count.min(1 << (lp - 1)) & !1 };
    let single_count = m_count - 2 * live_pairs;
    let l: usize = match flag("--l") {
        Some(v) => v.parse()?,
        None => mtable::choose_l(n, ops, single_count).ok_or("more than 2^(n-1) M cycles: use a larger n")?,
    };
    if l != mtable::NO_TABLE && single_count > 1 << l {
        return Err(format!("{single_count} M cycles do not fit 2^{l} M rows").into());
    }
    // The RV64IMAC protocol's backend (Akita), unless --pcs names another as a benchmark override; never the build's default.
    let choice = flag("--pcs").unwrap_or_else(|| pcs::RV64IMAC_BACKEND.name().to_string());
    if choice != pcs::RV64IMAC_BACKEND.name() && !args.iter().any(|a| a == "--rv64imac-any-backend") {
        return Err(format!(
            "--pcs {choice}: an RV64IMAC statement has no backend byte, so its proof is {}'s (pcs::RV64IMAC_BACKEND); pass --rv64imac-any-backend to benchmark {choice} on the RV64IMAC statement (not an RV64IMAC proof)",
            pcs::RV64IMAC_BACKEND.name()
        )
        .into());
    }
    // Akita admits its certified rows; another backend its own (the seam's trace layout, checked again at the proof).
    let log = if choice == "akita" { pcs::log_carriers_with(n, l, lp)? } else { pcs::seam::trace_log_carriers(n, l, lp)? as usize };
    let layout = binary_jolt::columns::GLayout::with_pairs(n, l, lp);

    // --verifier-first builds the verifier key before the prover key, so it cannot reuse the
    // prover's in-process setup (Level 0) and loads the pinned artifact (Level 1) if present.
    let verifier_first = args.iter().any(|a| a == "--verifier-first");
    let mode = match flag("--prover-mode").as_deref() {
        None | Some("repeated") => pcs::ProverMode::Repeated,
        Some("single") => pcs::ProverMode::SingleProof,
        Some(other) => return Err(format!("--prover-mode {other}: repeated or single").into()),
    };
    let (backend, t_pk, t_vk) = match choice.as_str() {
        "akita" => {
            let t = Instant::now();
            let early = if verifier_first { Some(VerifierKey::new(log, &scratch.join(format!("verifier-{log}")))?) } else { None };
            let t_early = t.elapsed().as_secs_f64();
            let span = binary_jolt::timing::span("e2e.prover_key");
            let t = Instant::now();
            let prover = ProverKey::new(log, &scratch.join(format!("prover-{log}")))?.with_mode(mode);
            let t_pk = t.elapsed().as_secs_f64();
            drop(span);
            let span = binary_jolt::timing::span("e2e.verifier_key");
            let t = Instant::now();
            let verifier = match early {
                Some(key) => key,
                None => VerifierKey::new(log, &scratch.join(format!("verifier-{log}")))?,
            };
            let t_vk = t.elapsed().as_secs_f64() + t_early;
            drop(span);
            (Backend::Akita(prover, verifier), t_pk, t_vk)
        }
        #[cfg(feature = "pcs-whir")]
        "whir" => {
            let t = Instant::now();
            let (p, v) = Backend::whir::<pcs::hash::DefaultHash>(log, &scratch)?;
            (Backend::Whir(p, v), t.elapsed().as_secs_f64(), 0.0)
        }
        #[cfg(feature = "pcs-whir")]
        "whir16" => {
            let t = Instant::now();
            let (p, v) = Backend::whir::<pcs::hash::whir::BinaryWhir<pcs::hash::whir::Sixteenth>>(log, &scratch)?;
            (Backend::Whir16(p, v), t.elapsed().as_secs_f64(), 0.0)
        }
        #[cfg(feature = "pcs-flock")]
        "flock-slim" => {
            let t = Instant::now();
            (Backend::FlockSlim(flock_key::<pcs::flock::FlockSlim>(log, &scratch)?), t.elapsed().as_secs_f64(), 0.0)
        }
        #[cfg(feature = "pcs-flock")]
        "flock-fast" => {
            let t = Instant::now();
            (Backend::FlockFast(flock_key::<pcs::flock::FlockFast>(log, &scratch)?), t.elapsed().as_secs_f64(), 0.0)
        }
        #[cfg(feature = "pcs-flock")]
        "flock-ud" => {
            let t = Instant::now();
            (Backend::FlockUd(flock_key::<pcs::flock::FlockUd>(log, &scratch)?), t.elapsed().as_secs_f64(), 0.0)
        }
        other => {
            return Err(format!("--pcs {other}: akita, whir / whir16 (feature pcs-whir), or flock-slim / flock-fast / flock-ud (feature pcs-flock)").into())
        }
    };
    println!(
        "n={n} l={l} lp={lp} pairs={live_pairs} m_ops={ops:#06x} m_cycles={m_count} a_mode={} n_g={} carriers=2^{log} committed_bits={} m_row_bits=416 threads={threads} workload={label} program_words={} prover_key={}ms verifier_key={}ms allocator={} prover_mode={} schedule={schedule:?} pcs={}",
        a_mode as u8,
        layout.n_g,
        layout.used_bits,
        words.len(),
        ms(t_pk),
        ms(t_vk),
        if cfg!(binary_jolt_system_alloc) { "system" } else { "room" },
        match mode {
            pcs::ProverMode::Repeated => "repeated",
            pcs::ProverMode::SingleProof => "single",
        },
        backend.name()
    );

    let (id, verifier_id) = backend.identities();
    if id != verifier_id {
        return Err("prover and verifier keys name different PCS identities".into());
    }
    let bitz = bitz_profile()?;
    let parameters = binary_jolt::statement::ParameterSet::new(&circuit, &mcircuit, (n, l, lp), bitz, rom.a_mode(), id).map_err(|e| format!("{e:?}"))?;
    println!(
        "identity parameter_set={} bitz_r1={} circuit_manifest={} pcs_protocol={} pcs_geometry={} pcs_setup={} program_image={} public_memory={}",
        pcs::hex(&parameters.identity_with_schedule(schedule)),
        bitz.r1,
        pcs::hex(&parameters.circuit_manifest),
        pcs::hex(&id.protocol),
        pcs::hex(&id.geometry),
        pcs::hex(&id.setup),
        pcs::hex(&binary_jolt::statement::program_image_digest(&rom)),
        pcs::hex(&binary_jolt::statement::public_memory_digest(&pm)),
    );

    for rep in 0..reps {
        // Execution (outside the prove timer, like classic's tracing), then witness, fresh every rep.
        let _rep_span = binary_jolt::timing::span("e2e.rep");
        let span = binary_jolt::timing::span("e2e.exec");
        let t = Instant::now();
        let trace = exec::run_with(&rom, t_cycles, &init, Config::default())?;
        let t_exec = t.elapsed().as_secs_f64();
        drop(span);
        let span = binary_jolt::timing::span("e2e.witness");
        let t = Instant::now();
        // Design C: the honest pairing (one pass: the M cycles and the pairs), the pair table, then the single
        // table of the other M cycles.
        let (ptab, mt) = if lp == mtable::NO_TABLE {
            (PairTable::none(t_cycles), MTable::honest(&trace, &rom, l))
        } else {
            let pairing = mtable_pair::Pairing::new(&trace, &rom);
            let live = pairing.pairs.len().min(1 << (lp - 1)) & !1;
            if live < 2 {
                return Err(format!("--lp {lp}: the trace has {} MUL/MULHU pairs, a pair table needs 2", pairing.pairs.len()).into());
            }
            let ptab = PairTable::honest(&pairing.pairs[..live], lp, t_cycles);
            let mt = MTable::honest_cycles(&trace, &rom, l, &pairing.singles(&ptab, t_cycles));
            (ptab, mt)
        };
        let mcov: Vec<u64> = mt.mcov.iter().zip(&ptab.mcov).map(|(a, b)| a ^ b).collect();
        // The planes and the trace columns the prover keeps, from one pass over the cycles.
        let mut columns = exec::TraceColumns::zeroed(t_cycles);
        let planes = {
            let sink = columns.sink();
            let src = TraceInputs::new(&circuit, &trace, &rom).with_mcov(&mcov).with_columns(&sink);
            witness::generate_compact(&circuit, t_cycles, &src, &binary_jolt::mstages::stored_cpu_blocks())
        };
        let mplanes = mt.planes_compact(&mcircuit);
        let MTable { tau, .. } = mt;
        let pairs = (lp != mtable::NO_TABLE).then(|| pcs::OwnedPairs { planes: ptab.planes(), tau: ptab.tau });
        // The prover keeps only the trace values the planes do not hold; the cycles go here.
        let last = *trace.cycles.last().ok_or("empty trace")?;
        let active = trace.cycles.iter().position(|c| c.halt()).unwrap_or(t_cycles);
        let public_output = trace.public_output;
        // Freed here, before P is packed (the allocator's high-water mark then sees the trace gone).
        drop(trace);
        let t_witness = t.elapsed().as_secs_f64();
        drop(span);
        let span = binary_jolt::timing::span("e2e.pack");
        let t = Instant::now();
        let packed = mosaic::pack_with_pairs(&layout, &circuit, &planes, &columns, &mcircuit, &mplanes, pairs.as_ref().map(|q| &q.planes), &private);
        let t_pack = t.elapsed().as_secs_f64();
        drop(span);
        if !last.halt() || last.cause() != 3 {
            return Err(format!("the run does not end in EBREAK within 2^{n} cycles").into());
        }
        if let Some(e) = expect {
            if public_output != e {
                return Err(format!("output {public_output} differs from the expected {e}").into());
            }
        }

        let public = frontend::Public {
            circuit: &circuit,
            map: &map,
            mcircuit: &mcircuit,
            mmap: &mmap,
            rom: &rom,
            n,
            l,
            lp,
            bitz,
            public_output,
            public_memory: &pm,
        };
        // The proof owns the witness and frees each part once it no longer needs it.
        let witness = pcs::OwnedWitness { planes, trace: columns, mplanes, tau, words: packed, private };
        let span = binary_jolt::timing::span("e2e.prove_call");
        let t = Instant::now();
        let (proof, sizes, pt) = backend.prove(&public, witness, pairs, schedule)?;
        let t_prove = t.elapsed().as_secs_f64();
        drop(span);
        let span = binary_jolt::timing::span("e2e.verify");
        let t = Instant::now();
        let vt = backend.verify(&public, &proof, schedule)?;
        let t_verify = t.elapsed().as_secs_f64();
        drop(span);
        {
            // Proof identity, outside every timer (byte-identity checks across builds).
            use sha2::Digest;
            println!("proof rep={rep} sha256={}", pcs::hex(&sha2::Sha256::digest(&proof)));
        }
        let commit_plus_prove = pt.commit + pt.frontend + pt.opening;
        println!(
            "rep={rep} {} active_cycles={active} output={} exec={} prove={} witness={} pack={} commit={} frontend_prove={} opening={} commit_plus_prove={} prove_call={} verify={} frontend_verify={} opening_verify={} proof_bytes={} commitment_bytes={} frontend_bytes={} opening_bytes={} n={n} l={l} threads={threads}",
            if rep == 0 { "cold" } else { "warm" },
            public_output,
            ms(t_exec),
            ms(t_witness + t_pack + t_prove),
            ms(t_witness),
            ms(t_pack),
            ms(pt.commit),
            ms(pt.frontend),
            ms(pt.opening),
            ms(commit_plus_prove),
            ms(t_prove),
            format!("{:.2}", t_verify * 1e3),
            format!("{:.2}", vt.frontend * 1e3),
            format!("{:.2}", vt.opening * 1e3),
            proof.len(),
            sizes.commitment,
            sizes.frontend,
            sizes.opening,
        );
    }
    Ok(())
}

#[cfg(all(test, unix))]
mod tests {
    use super::default_scratch;
    use std::os::unix::fs::{MetadataExt, PermissionsExt};

    /// The default scratch directory is created private, and a directory at its name that another user could have
    /// planted (open to others, or a symlink) is refused, never written into.
    #[test]
    fn the_default_scratch_is_private() {
        let root = std::env::temp_dir().join(format!("e2e-bench-scratch-test-{}", std::process::id()));
        std::fs::create_dir_all(&root).unwrap();
        // temp_dir() reads TMPDIR on Unix; this binary's only test sets it.
        std::env::set_var("TMPDIR", &root);
        let dir = default_scratch().expect("a fresh private directory");
        assert!(dir.starts_with(&root));
        assert_eq!(std::fs::metadata(&dir).unwrap().mode() & 0o777, 0o700);
        assert_eq!(default_scratch().unwrap(), dir, "reused while private");
        std::fs::set_permissions(&dir, std::fs::Permissions::from_mode(0o777)).unwrap();
        assert!(default_scratch().is_err(), "a directory open to others");
        std::fs::remove_dir(&dir).unwrap();
        let elsewhere = root.join("elsewhere");
        std::fs::create_dir(&elsewhere).unwrap();
        std::fs::set_permissions(&elsewhere, std::fs::Permissions::from_mode(0o700)).unwrap();
        std::os::unix::fs::symlink(&elsewhere, &dir).unwrap();
        assert!(default_scratch().is_err(), "a symlink to another directory");
        std::fs::remove_dir_all(&root).unwrap();
    }
}
