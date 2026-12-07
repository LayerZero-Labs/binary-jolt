//! Frontend and end-to-end timings for a Jolt guest fixture.
use magnetar::{
    zkvm::prover::{e2e, frontend, inputs::guest_parts},
    pcs,
    protocol::jt,
};
use pcs::{Pcs, Result, WithBackend};
use std::{path::PathBuf, time::Instant};

/// The default scratch directory, `e2e-base-<uid>` in the temporary directory, private to the user. The key setup
/// writes there under fixed names (the planner's catalog copy, the verifier-setup artifact and its temporary file),
/// following symlinks: in a shared temporary directory such as Linux's /tmp, a fixed-name directory another user
/// created first would let that user redirect those writes to any file the benchmark's user can write. The directory
/// is created with mode 0700, and an existing one must be a real directory owned by the user and closed to group and
/// others; otherwise pass `--scratch`.
#[cfg(unix)]
pub fn default_scratch() -> Result<std::path::PathBuf> {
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
        return Err(format!(
            "{} is not a private directory of this user: pass --scratch",
            dir.display()
        )
        .into());
    }
    Ok(dir)
}

/// The default scratch directory: `e2e-base` in the (per-user) temporary directory.
#[cfg(not(unix))]
pub fn default_scratch() -> Result<std::path::PathBuf> {
    Ok(std::env::temp_dir().join("e2e-base"))
}

#[cfg(all(test, unix))]
mod tests {
    use super::default_scratch;
    use std::os::unix::fs::{MetadataExt, PermissionsExt};

    /// The default scratch directory is created private, and a directory at its name that another user could have
    /// planted (open to others, or a symlink) is refused, never written into.
    #[test]
    fn the_default_scratch_is_private() {
        let root =
            std::env::temp_dir().join(format!("e2e-bench-scratch-test-{}", std::process::id()));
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

struct Bench {
    guest: PathBuf,
    fixture: Option<PathBuf>,
    scratch: PathBuf,
    reps: usize,
    verify_reps: usize,
    with_pcs: bool,
}

impl WithBackend for Bench {
    type Output = Result<()>;

    fn run<B: Pcs>(self) -> Result<()> {
        let env = pcs::KeyEnv {
            scratch: &self.scratch,
        };
        let mut keys = None;
        for rep in 0..self.reps {
            let start = Instant::now();
            let mut parts = guest_parts::<B>(&self.guest, self.fixture.as_deref())?;
            let witness_ms = start.elapsed().as_millis();
            let (narg, prove_ms, verify_ms) = if self.with_pcs {
                if keys.is_none() {
                    let params = B::params(&parts.slots.pcs)?;
                    keys = Some((
                        B::prover_key(&params, &env)?,
                        B::verifier_key(&params, &env)?,
                    ));
                }
                let (pk, vk) = keys.as_ref().unwrap();
                let g = parts.take_g();
                let start = Instant::now();
                let proof =
                    e2e::prove::<B>(pk, &parts.public(), &parts.witness(), g, vec![])?.0;
                let prove_ms = start.elapsed().as_millis();
                let start = Instant::now();
                e2e::verify_unadmitted::<B>(vk, &parts.public(), None, &proof)?;
                let verify_ms = start.elapsed().as_millis();
                if self.verify_reps > 0 {
                    // The proof and key are warm. Exclude the first verification above.
                    let mut samples = Vec::with_capacity(self.verify_reps);
                    for _ in 0..self.verify_reps {
                        let t = Instant::now();
                        e2e::verify_unadmitted::<B>(vk, &parts.public(), None, &proof)?;
                        samples.push(t.elapsed().as_nanos());
                    }
                    samples.sort_unstable();
                    let median = (samples[(samples.len() - 1) / 2] + samples[samples.len() / 2]) as f64 / 2000.0;
                    println!("verify_reps={} verify_median_us={median:.3}", self.verify_reps);
                }
                (proof, prove_ms, verify_ms)
            } else {
                let mut p = jt::prover(b"frontend-bench");
                let start = Instant::now();
                let proved = frontend::prove(&mut p, &parts.public(), &parts.witness())
                    .map_err(|e| format!("{e:?}"))?;
                let prove_ms = start.elapsed().as_millis();
                let main = p.narg().to_vec();
                let start = Instant::now();
                let mut v = jt::verifier(b"frontend-bench", &main);
                let replay = frontend::verify(&mut v, &parts.public(), proved.lane_sections())
                    .map_err(|e| format!("{e:?}"))?;
                v.finish().map_err(|e| format!("{e:?}"))?;
                if replay != proved.claims {
                    return Err("frontend claims differ".into());
                }
                // The bytes as e2e frames them: each lane's length and NARG string first (the M lane's, then the Trees
                // M lane's), when there are lanes.
                let mut proof = Vec::new();
                for lane in [&proved.m_lane, &proved.trees_m_lane].into_iter().flatten() {
                    proof.extend_from_slice(&(lane.len() as u64).to_le_bytes());
                    proof.extend_from_slice(lane);
                }
                proof.extend_from_slice(&main);
                (proof, prove_ms, start.elapsed().as_millis())
            };
            let sha256: String = {
                use sha2::Digest;
                sha2::Sha256::digest(&narg).iter().map(|b| format!("{b:02x}")).collect()
            };
            println!("rep={rep} n={} pcs={} witness_ms={witness_ms} prove_ms={prove_ms} verify_ms={verify_ms} bytes={} sha256={sha256}", parts.params.n, B::ID, narg.len());
        }
        Ok(())
    }
}

pub fn run(args: &[String], with_pcs: bool) -> Result<()> {
    let mut guest = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../tests/fixtures/jolt-guests/fibonacci");
    let mut fixture = None;
    let mut scratch = None;
    let mut reps = 1;
    let mut verify_reps = 0;
    let mut backend = None;
    let mut args = args.iter();
    while let Some(flag) = args.next() {
        let value = args
            .next()
            .ok_or_else(|| format!("missing value for {flag}"))?;
        match flag.as_str() {
            "--guest" => guest = value.into(),
            "--fixture" => fixture = Some(value.into()),
            "--scratch" => scratch = Some(value.into()),
            "--reps" => reps = value.parse()?,
            "--verify-reps" if with_pcs => verify_reps = value.parse()?,
            "--pcs" => backend = Some(value.as_str()),
            _ => return Err(format!("unknown argument {flag}, expected --guest DIR --fixture DIR --reps N --pcs BACKEND --scratch DIR (e2e also supports --verify-reps N)").into()),
        }
    }
    if reps == 0 {
        return Err("--reps must be positive".into());
    }
    let scratch = match scratch {
        Some(dir) => dir,
        None => default_scratch()?,
    };
    let job = Bench {
        guest,
        fixture,
        scratch,
        reps,
        verify_reps,
        with_pcs,
    };
    match backend {
        #[cfg(feature = "pcs-whir")]
        Some("whir16") => job.run::<pcs::hash::whir::BinaryWhir<pcs::hash::whir::Sixteenth>>(),
        #[cfg(feature = "pcs-whir")]
        Some("whir-per-role") => job.run::<pcs::hash::PerRoleHash>(),
        #[cfg(feature = "pcs-flock")]
        Some("flock-fast") => job.run::<pcs::flock::FlockFast>(),
        #[cfg(feature = "pcs-flock")]
        Some("flock-ud") => job.run::<pcs::flock::FlockUd>(),
        #[cfg(feature = "pcs-flock")]
        Some("flock-slim") => job.run::<pcs::flock::FlockSlim>(),
        _ => pcs::dispatch(pcs::choose(backend.map(pcs::BackendId::from_name).transpose()?)?, job),
    }
}
