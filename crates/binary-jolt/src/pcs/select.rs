//! Which backend proves: every backend is built; the default is chosen at run time ([`default_backend`]: the
//! environment variable [`DEFAULT_ENV`], binary WHIR when it is unset), and a proof may name another ([`choose`]).
//!
//! - **Per proof.** The prover's parameter set carries the backend byte, so a verifier runs the backend the proof
//!   names, and a prover may override the default: [`choose`] picks the backend of a proof, [`dispatch`] runs a
//!   [`WithBackend`] job with it, and [`BackendId::from_name`] reads a command-line choice. The prover maps this byte
//!   to [`BackendId`] in `prover::params`.
//! - **Registration.** Backend byte 0 runs [`Akita`], 1 binary WHIR at rate 1/4 ([`super::hash::DefaultHash`]), 2
//!   flock's slim profile ([`flock::DefaultFlock`]). WHIR's rate-1/16 and per-role sets and flock's fast and P-UD
//!   profiles are reached by naming their types, not by id. Registering a backend is its module in `pcs/mod.rs` and
//!   its arm in [`dispatch`].

use super::*;

/// The environment variable that names the default backend: `akita`, `whir` or `flock`.
pub const DEFAULT_ENV: &str = "BINARY_JOLT_PCS";

/// The default backend: the one [`DEFAULT_ENV`] names, binary WHIR when it is unset; an error for any other value.
pub fn default_backend() -> Result<BackendId> {
    match std::env::var(DEFAULT_ENV) {
        Ok(name) => BackendId::from_name(&name),
        Err(std::env::VarError::NotPresent) => Ok(BackendId::BinaryWhir),
        Err(e) => Err(format!("{DEFAULT_ENV}: {e}").into()),
    }
}

/// The backend of one proof: the caller's explicit choice (a command-line flag, an API argument), else the default.
pub fn choose(choice: Option<BackendId>) -> Result<BackendId> {
    choice.map_or_else(default_backend, Ok)
}

/// A computation over one backend, which [`dispatch`] runs with the backend a proof names: generic code over [`Pcs`],
/// as a type with a method generic over the backend.
pub trait WithBackend {
    type Output;
    fn run<B: Pcs>(self) -> Self::Output;
}

// Each arm of `dispatch` runs the backend its id names.
const _: () = assert!(
    Akita::ID as u8 == BackendId::Akita as u8
        && <super::hash::DefaultHash as Pcs>::ID as u8 == BackendId::BinaryWhir as u8
        && <flock::DefaultFlock as Pcs>::ID as u8 == BackendId::Ligerito as u8
);

/// Runs `job` with the backend `id` names.
pub fn dispatch<J: WithBackend>(id: BackendId, job: J) -> J::Output {
    match id {
        BackendId::Akita => job.run::<Akita>(),
        BackendId::BinaryWhir => job.run::<super::hash::DefaultHash>(),
        BackendId::Ligerito => job.run::<flock::DefaultFlock>(),
    }
}

/// Runs the generic function `$f::<B>()` with the default backend B ([`default_backend`]), when `$when(id)` holds
/// for its id (always, without `$when`): the default-backend tests.
#[macro_export]
macro_rules! with_default_pcs {
    ($f:ident) => {
        $crate::with_default_pcs!($f, |_| true)
    };
    ($f:ident, $when:expr) => {{
        struct Job;
        impl $crate::pcs::WithBackend for Job {
            type Output = ();
            fn run<B: $crate::pcs::Pcs>(self) {
                $f::<B>()
            }
        }
        let id = $crate::pcs::default_backend().expect("the default PCS backend");
        let when: fn($crate::pcs::BackendId) -> bool = $when;
        if when(id) {
            $crate::pcs::dispatch(id, Job)
        }
    }};
}

impl BackendId {
    pub const ALL: [BackendId; 3] = [BackendId::Akita, BackendId::BinaryWhir, BackendId::Ligerito];

    /// The backend's name on a command line: `akita`, `whir`, `flock`.
    pub fn name(self) -> &'static str {
        match self {
            BackendId::Akita => "akita",
            BackendId::Ligerito => "flock",
            BackendId::BinaryWhir => "whir",
        }
    }

    /// The backend a command-line choice names: `akita`, `whir` or `flock`.
    pub fn from_name(name: &str) -> Result<BackendId> {
        match name {
            "akita" => Ok(BackendId::Akita),
            "whir" => Ok(BackendId::BinaryWhir),
            "flock" => Ok(BackendId::Ligerito),
            _ => Err(format!("unknown PCS backend `{name}` (akita, whir or flock)").into()),
        }
    }
}

impl fmt::Display for BackendId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.name())
    }
}

impl std::str::FromStr for BackendId {
    type Err = Error;
    fn from_str(name: &str) -> Result<BackendId> {
        BackendId::from_name(name)
    }
}

#[cfg(test)]
mod tests {
    use super::super::conformance::{self, Keys};
    use super::*;

    fn scratch(name: &str) -> std::path::PathBuf {
        std::env::temp_dir().join(format!("binary-jolt-pcs-select-{name}-{}", std::process::id()))
    }

    /// An end-to-end proof of the Fibonacci guest through the seam with backend `B`, verified: its NARG
    /// string.
    struct EndToEnd<'a>(&'a std::path::Path);

    impl WithBackend for EndToEnd<'_> {
        type Output = Vec<u8>;
        fn run<B: Pcs>(self) -> Vec<u8> {
            let mut parts = conformance::frontend_fixture::<B>();
            let keys = Keys::<B>::new(parts.slots.pcs.clone(), self.0);
            let g = parts.take_g();
            let narg = crate::runtime::workers::pins::on_the_pool(&["prover::e2e::prove"], || {
                crate::zkvm::prover::e2e::prove::<B>(&keys.pk, &parts.public(), &parts.witness(), g, vec![]).map(|(narg, _)| narg)
            }).expect("prove");
            crate::runtime::workers::pins::on_the_pool(&["prover::e2e::verify_unadmitted"], || {
                crate::zkvm::prover::e2e::verify_unadmitted::<B>(&keys.vk, &parts.public(), None, &narg)
            }).expect("verify");
            narg
        }
    }

    /// Every backend a proof names proves and verifies end to end, each with its own proof bytes.
    #[test]
    fn every_backend_proves_end_to_end() {
        let dir = scratch("e2e");
        let nargs: Vec<Vec<u8>> = BackendId::ALL.iter().map(|&id| dispatch(choose(Some(id)).unwrap(), EndToEnd(&dir))).collect();
        for (i, narg) in nargs.iter().enumerate() {
            assert!(nargs[..i].iter().all(|other| other != narg), "{}", BackendId::ALL[i]);
        }
        let _ = std::fs::remove_dir_all(&dir);
    }
}
