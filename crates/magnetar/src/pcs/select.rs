//! Which backend proves: every backend is built; the default is chosen at run time ([`default_backend`]: the
//! environment variable [`DEFAULT_ENV`], binary WHIR when it is unset), and a proof may name another ([`choose`]).
//!
//! - **Per proof.** The prover's parameter set carries the backend byte, so a verifier runs the backend the proof
//!   names, and a prover may override the default: [`choose`] picks the backend of a proof, [`dispatch`] runs a
//!   [`WithBackend`] job with it, and [`BackendId::from_name`] reads a command-line choice. The prover maps this byte
//!   to [`BackendId`] in `prover::params`.
//! - **Registration.** Backend byte 0 runs [`Akita`], 1 binary WHIR ([`super::hash::DefaultHash`] at rate 1/4, or
//!   [`super::hash::PerRoleHash`] when [`WHIR_RATES_ENV`] is `per-role`), 2 flock's slim profile
//!   ([`flock::DefaultFlock`]). WHIR's rate-1/16 set and flock's fast and P-UD profiles are reached by naming their
//!   types, not by id. Registering a backend is its module in `pcs/mod.rs` and its arm in [`dispatch`].

use super::*;

/// The environment variable that names the default backend: `akita`, `whir` or `flock`.
pub const DEFAULT_ENV: &str = "MAGNETAR_PCS";

/// The environment variable that selects binary WHIR's rate set: `quarter` (rate 1/4 for every slot, the default) or
/// `per-role` (the program and trusted advice at rate 1/16, the trace at rate 1/4: [`super::hash::PerRoleHash`]).
/// Prover and verifier must use the same set: it enters the PCS identity, so a mismatch is rejected. Trace-only proofs
/// are the same under both.
pub const WHIR_RATES_ENV: &str = "MAGNETAR_WHIR_RATES";

/// Binary WHIR's rate set ([`WHIR_RATES_ENV`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WhirRates {
    Quarter,
    PerRole,
}

impl WhirRates {
    /// The set a value of [`WHIR_RATES_ENV`] names (`None`: unset).
    pub fn from_name(name: Option<&str>) -> Result<WhirRates> {
        match name {
            None | Some("quarter") => Ok(WhirRates::Quarter),
            Some("per-role") => Ok(WhirRates::PerRole),
            Some(other) => Err(format!("{WHIR_RATES_ENV}: unknown rate set `{other}` (quarter or per-role)").into()),
        }
    }
}

/// The rate set [`WHIR_RATES_ENV`] selects.
pub fn whir_rates() -> Result<WhirRates> {
    match std::env::var(WHIR_RATES_ENV) {
        Ok(name) => WhirRates::from_name(Some(&name)),
        Err(std::env::VarError::NotPresent) => WhirRates::from_name(None),
        Err(e) => Err(format!("{WHIR_RATES_ENV}: {e}").into()),
    }
}

/// The default backend: the one [`DEFAULT_ENV`] names, else binary WHIR, else the first backend this build has
/// ([`BackendId::built`]). An error for an unknown name, a backend this build leaves out, or a build with none.
pub fn default_backend() -> Result<BackendId> {
    match std::env::var(DEFAULT_ENV) {
        Ok(name) => BackendId::from_name(&name)?.require_built(),
        Err(std::env::VarError::NotPresent) => BackendId::built()
            .find(|&id| id == BackendId::BinaryWhir)
            .or_else(|| BackendId::built().next())
            .ok_or_else(|| "this build has no PCS backend (features pcs-akita, pcs-whir, pcs-flock)".into()),
        Err(e) => Err(format!("{DEFAULT_ENV}: {e}").into()),
    }
}

/// The backend of one proof: the caller's explicit choice (a command-line flag, an API argument), else the default.
/// Also checks [`WHIR_RATES_ENV`], so an unknown rate set is an error here rather than a panic in [`dispatch`].
pub fn choose(choice: Option<BackendId>) -> Result<BackendId> {
    whir_rates()?;
    choice.map_or_else(default_backend, BackendId::require_built)
}

/// A computation over one backend, which [`dispatch`] runs with the backend a proof names: generic code over [`Pcs`],
/// as a type with a method generic over the backend.
pub trait WithBackend {
    type Output;
    fn run<B: Pcs>(self) -> Self::Output;
}

// Each arm of `dispatch` runs the backend its id names.
#[cfg(feature = "pcs-akita")]
const _: () = assert!(Akita::ID as u8 == BackendId::Akita as u8);
#[cfg(feature = "pcs-whir")]
const _: () = assert!(
    <super::hash::DefaultHash as Pcs>::ID as u8 == BackendId::BinaryWhir as u8
        && <super::hash::PerRoleHash as Pcs>::ID as u8 == BackendId::BinaryWhir as u8
);
#[cfg(feature = "pcs-flock")]
const _: () = assert!(<flock::DefaultFlock as Pcs>::ID as u8 == BackendId::Ligerito as u8);

/// Runs `job` with the backend `id` names, binary WHIR under the rate set of [`WHIR_RATES_ENV`]. Panics on an unknown
/// rate set or a backend this build leaves out ([`choose`] reports both as errors first).
pub fn dispatch<J: WithBackend>(id: BackendId, job: J) -> J::Output {
    dispatch_with(id, whir_rates().unwrap_or_else(|e| panic!("{e}")), job)
}

/// [`dispatch`] with an explicit WHIR rate set.
// A build without any backend never runs the job.
#[cfg_attr(not(any(feature = "pcs-akita", feature = "pcs-whir", feature = "pcs-flock")), allow(unused_variables))]
pub fn dispatch_with<J: WithBackend>(id: BackendId, rates: WhirRates, job: J) -> J::Output {
    match (id, rates) {
        #[cfg(feature = "pcs-akita")]
        (BackendId::Akita, _) => job.run::<Akita>(),
        #[cfg(feature = "pcs-whir")]
        (BackendId::BinaryWhir, WhirRates::Quarter) => job.run::<super::hash::DefaultHash>(),
        #[cfg(feature = "pcs-whir")]
        (BackendId::BinaryWhir, WhirRates::PerRole) => job.run::<super::hash::PerRoleHash>(),
        #[cfg(feature = "pcs-flock")]
        (BackendId::Ligerito, _) => job.run::<flock::DefaultFlock>(),
        #[allow(unreachable_patterns)]
        _ => panic!("PCS backend {id} is not in this build"),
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

    /// Whether this build includes the backend (its Cargo feature).
    pub const fn is_built(self) -> bool {
        match self {
            BackendId::Akita => cfg!(feature = "pcs-akita"),
            BackendId::BinaryWhir => cfg!(feature = "pcs-whir"),
            BackendId::Ligerito => cfg!(feature = "pcs-flock"),
        }
    }

    /// The backends this build includes, in [`BackendId::ALL`]'s order.
    pub fn built() -> impl Iterator<Item = BackendId> {
        BackendId::ALL.into_iter().filter(|id| id.is_built())
    }

    /// `self`, or an error naming the feature that would build it.
    pub fn require_built(self) -> Result<BackendId> {
        if self.is_built() {
            return Ok(self);
        }
        let feature = match self {
            BackendId::Akita => "pcs-akita",
            BackendId::BinaryWhir => "pcs-whir",
            BackendId::Ligerito => "pcs-flock",
        };
        Err(format!("PCS backend `{self}` is not in this build (feature {feature})").into())
    }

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

    /// The WHIR rate set is parsed fail-closed and selects the backend type binary WHIR's id runs.
    #[test]
    #[cfg(all_pcs)]
    fn whir_rates_select_the_rate_set_binary_whir_runs() {
        struct Name;
        impl WithBackend for Name {
            type Output = &'static str;
            fn run<B: Pcs>(self) -> &'static str {
                std::any::type_name::<B>()
            }
        }
        assert_eq!(WhirRates::from_name(None).unwrap(), WhirRates::Quarter);
        assert_eq!(WhirRates::from_name(Some("quarter")).unwrap(), WhirRates::Quarter);
        assert_eq!(WhirRates::from_name(Some("per-role")).unwrap(), WhirRates::PerRole);
        assert!(WhirRates::from_name(Some("sixteenth")).is_err());
        let whir = |rates| dispatch_with(BackendId::BinaryWhir, rates, Name);
        assert_eq!(whir(WhirRates::Quarter), std::any::type_name::<super::super::hash::DefaultHash>());
        assert_eq!(whir(WhirRates::PerRole), std::any::type_name::<super::super::hash::PerRoleHash>());
        assert_eq!(dispatch_with(BackendId::Akita, WhirRates::PerRole, Name), std::any::type_name::<Akita>());
    }

    fn scratch(name: &str) -> std::path::PathBuf {
        std::env::temp_dir().join(format!("magnetar-pcs-select-{name}-{}", std::process::id()))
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
        let mut proofs = Vec::new();
        for id in BackendId::ALL {
            let choice = choose(Some(id));
            if id.is_built() {
                let proof = dispatch(choice.unwrap(), EndToEnd(&dir));
                assert!(!proofs.contains(&proof), "{id}");
                proofs.push(proof);
            } else {
                assert!(choice.is_err(), "{id}");
            }
        }
        let _ = std::fs::remove_dir_all(&dir);
    }
}
