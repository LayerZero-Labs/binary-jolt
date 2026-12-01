//! Which backend proves: every backend is built (features `pcs-akita`, `pcs-whir`,
//! `pcs-flock`, all on by default), one Cargo feature names the default ([`DefaultPcs`]), and a proof may name another
//! at run time ([`dispatch`]).
//!
//! - **The default.** Exactly one of `default-pcs-akita`, `default-pcs-whir`, `default-pcs-flock` is on: a build with
//!   a backend and no default, or with two defaults, does not compile. Switching the default is that one feature,
//!   with no code change. Callers prove with [`DefaultPcs`] (generic code) or [`DEFAULT_BACKEND`] (code that runs a
//!   backend by id); only a backend's own tests and the RV64IMAC protocol's reference path name a backend: the RV64IMAC protocol's statement has no
//!   backend byte, so `pcs::{prove, verify}`, `e2e_bench` and the reference digests are Akita's whatever the default.
//! - **The RV64IMAC protocol.** The RV64IMAC protocol's path names [`Rv64imacPcs`] / [`RV64IMAC_BACKEND`] (Akita), never the default.
//! - **Per proof.** The Jolt mode's parameter set carries the backend byte, so a verifier runs the backend the proof names, and
//!   a prover may override the default: [`choose`] picks the backend of a proof, [`dispatch`] runs a [`WithBackend`]
//!   job with it, and [`BackendId::from_name`] reads a command-line choice. The byte's mapping to [`BackendId`] is
//!   The Jolt mode's (`jolt_mode::params`, J4s): this module never reads it.
//! - **Builds.** A plain build compiles Akita (and every registered backend): `default` turns them on. The frontend
//!   alone is `--no-default-features`; a backend without the default is `--no-default-features --features
//!   pcs-akita,default-pcs-akita` (the former `--no-default-features --features pcs` now stops at "no default-pcs-*
//!   feature", as it should). Cargo unifies features across a build, so two crates that depend on this one and pick
//!   different `default-pcs-*` features break the build with "more than one default-pcs-* feature": the default is
//!   chosen once, by the top-level crate.
//! - **Registration.** Binary WHIR (J7w) and flock (J7f) are registered. WHIR: `pcs-whir`; backend byte 1 and
//!   `default-pcs-whir` run [`super::hash::DefaultHash`]: rate 1/4 for every slot without the feature `whir-per-role`,
//!   the per-role set (the precommitted slots at rate 1/16, the trace at rate 1/4) with it. The uniform rate-1/16 set,
//!   and the per-role set in a build without the feature, are reached by name (`BinaryWhir<Sixteenth>`,
//!   `super::hash::PerRoleHash`), not by id. flock: `pcs-flock`, backend byte 2 runs its slim profile
//!   ([`flock::DefaultFlock`]); its fast and P-UD profiles are proved by naming their types. Registering is: the backend's
//!   dependencies in its `pcs-*` feature (`Cargo.toml`), its `#[cfg(feature = "pcs-…")]` module in `pcs/mod.rs`, its
//!   arm in [`dispatch`], and its [`DefaultPcs`] alias in place of its `default-pcs-*` compile error here.

use super::*;

/// The default backend: the one `default-pcs-*` feature names.
#[cfg(feature = "default-pcs-akita")]
pub type DefaultPcs = Akita;
/// The default backend: the one `default-pcs-*` feature names (flock's slim profile, [`flock::DefaultFlock`]).
#[cfg(feature = "default-pcs-flock")]
pub type DefaultPcs = flock::DefaultFlock;
/// The default backend: the one `default-pcs-*` feature names (binary WHIR, [`super::hash::DefaultHash`]: rate 1/4 for
/// every slot, or with the feature `whir-per-role` the per-role set, where the precommitted slots are at rate 1/16).
#[cfg(feature = "default-pcs-whir")]
pub type DefaultPcs = super::hash::DefaultHash;

#[cfg(any(
    all(feature = "default-pcs-akita", any(feature = "default-pcs-whir", feature = "default-pcs-flock")),
    all(feature = "default-pcs-whir", feature = "default-pcs-flock"),
))]
compile_error!(
    "more than one default-pcs-* feature: enable exactly one (default-pcs-akita, default-pcs-whir or default-pcs-flock)"
);

#[cfg(all(
    any(feature = "pcs-akita", feature = "pcs-whir", feature = "pcs-flock"),
    not(any(feature = "default-pcs-akita", feature = "default-pcs-whir", feature = "default-pcs-flock")),
))]
compile_error!("no default-pcs-* feature: enable exactly one (default-pcs-akita, default-pcs-whir or default-pcs-flock)");

/// The default backend's id. The Jolt mode only: nothing on the RV64IMAC protocol's path reads it ([`Rv64imacPcs`]).
#[cfg(any(feature = "pcs-akita", feature = "pcs-whir", feature = "pcs-flock"))]
pub const DEFAULT_BACKEND: BackendId = <DefaultPcs as Pcs>::ID;

/// The RV64IMAC protocol's backend, whatever the default: the RV64IMAC protocol's statement has no backend byte, so its proofs (`pcs::{prove, verify}`,
/// `e2e_bench`'s RV64IMAC mode, the 31 reference digests and every gate built on them) are Akita's. RV64IMAC code names this
/// alias or [`RV64IMAC_BACKEND`], never [`DefaultPcs`] or [`DEFAULT_BACKEND`], so switching the default cannot move an RV64IMAC
/// byte.
#[cfg(feature = "pcs-akita")]
pub type Rv64imacPcs = Akita;
/// The RV64IMAC protocol's backend id ([`Rv64imacPcs`]).
#[cfg(feature = "pcs-akita")]
pub const RV64IMAC_BACKEND: BackendId = BackendId::Akita;

/// The backend of one proof: the caller's explicit choice (a command-line flag, an API argument), else the default.
#[cfg(any(feature = "pcs-akita", feature = "pcs-whir", feature = "pcs-flock"))]
pub fn choose(choice: Option<BackendId>) -> BackendId {
    choice.unwrap_or(DEFAULT_BACKEND)
}

/// A computation over one backend, which [`dispatch`] runs with the backend a proof names: the generic code a caller
/// would write with [`DefaultPcs`], as a type with a method generic over the backend.
pub trait WithBackend {
    type Output;
    fn run<B: Pcs>(self) -> Self::Output;
}

/// Runs `job` with the backend `id` names; refuses an id no backend of this build registers, and an arm whose backend
/// has another id (a registration mistake: [`checked`]).
pub fn dispatch<J: WithBackend>(id: BackendId, job: J) -> Result<J::Output> {
    match id {
        #[cfg(feature = "pcs-akita")]
        BackendId::Akita => checked::<Akita, J>(id, job),
        #[cfg(feature = "pcs-flock")]
        BackendId::Ligerito => checked::<flock::DefaultFlock, J>(id, job),
        #[cfg(feature = "pcs-whir")]
        BackendId::BinaryWhir => checked::<super::hash::DefaultHash, J>(id, job),
        // Unreachable when every backend's feature is on (the default build); a build without one reaches it.
        #[allow(unreachable_patterns)]
        _ => {
            drop(job);
            Err(format!("the {id} PCS backend is not registered in this build").into())
        }
    }
}

/// One arm of [`dispatch`]: runs `job` with `B` only if `B` is the backend `id` names, so an arm
/// registered under the wrong id fails closed instead of proving with another backend.
fn checked<B: Pcs, J: WithBackend>(id: BackendId, job: J) -> Result<J::Output> {
    if B::ID != id {
        return Err(format!("dispatch's arm for {id} runs the {} backend", B::ID).into());
    }
    Ok(job.run::<B>())
}

/// The backends [`dispatch`] runs, in id order.
pub fn registered() -> Vec<BackendId> {
    BackendId::ALL.into_iter().filter(|&id| id.is_registered()).collect()
}

impl BackendId {
    pub const ALL: [BackendId; 3] = [BackendId::Akita, BackendId::BinaryWhir, BackendId::Ligerito];

    /// Whether [`dispatch`] runs this backend in this build.
    pub fn is_registered(self) -> bool {
        struct Probe;
        impl WithBackend for Probe {
            type Output = ();
            fn run<B: Pcs>(self) {}
        }
        dispatch(self, Probe).is_ok()
    }

    /// The backend's name on a command line: `akita`, `whir`, `flock`.
    pub fn name(self) -> &'static str {
        match self {
            BackendId::Akita => "akita",
            BackendId::Ligerito => "flock",
            BackendId::BinaryWhir => "whir",
        }
    }

    /// The backend a command-line choice names: `akita`, `whir` or `flock`. Whether this build runs it is
    /// [`dispatch`]'s answer.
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

    /// The default is the one backend its feature names, registered, and the choice of a proof without an override.
    #[test]
    fn the_default_is_one_registered_backend() {
        assert_eq!(DEFAULT_BACKEND, <DefaultPcs as Pcs>::ID);
        #[cfg(feature = "default-pcs-akita")]
        assert_eq!(DEFAULT_BACKEND, BackendId::Akita);
        #[cfg(feature = "default-pcs-flock")]
        assert_eq!(DEFAULT_BACKEND, BackendId::Ligerito);
        #[cfg(feature = "default-pcs-whir")]
        assert_eq!(DEFAULT_BACKEND, BackendId::BinaryWhir);
        assert!(DEFAULT_BACKEND.is_registered());
        #[cfg(feature = "pcs-akita")]
        assert_eq!((RV64IMAC_BACKEND, <Rv64imacPcs as Pcs>::ID), (BackendId::Akita, BackendId::Akita), "the RV64IMAC protocol is Akita's");
        assert_eq!(choose(None), DEFAULT_BACKEND);
        for id in BackendId::ALL {
            assert_eq!(choose(Some(id)), id, "an explicit choice overrides the default");
        }
    }

    /// Akita, WHIR and flock are registered here, each with its `pcs-*` feature; an arm registered under another
    /// backend's id fails closed (two real backends: each refuses the other's id).
    #[test]
    fn dispatch_runs_the_backend_it_is_given() {
        struct Id;
        impl WithBackend for Id {
            type Output = BackendId;
            fn run<B: Pcs>(self) -> BackendId {
                B::ID
            }
        }
        #[cfg(feature = "pcs-akita")]
        assert_eq!(dispatch(BackendId::Akita, Id).unwrap(), BackendId::Akita);
        #[cfg(feature = "pcs-whir")]
        assert_eq!(dispatch(BackendId::BinaryWhir, Id).unwrap(), BackendId::BinaryWhir);
        #[cfg(feature = "pcs-flock")]
        assert_eq!(dispatch(BackendId::Ligerito, Id).unwrap(), BackendId::Ligerito);
        // An arm registered under another backend's id fails closed.
        #[cfg(feature = "pcs-akita")]
        {
            assert!(checked::<Akita, _>(BackendId::Ligerito, Id).is_err());
            assert_eq!(checked::<Akita, _>(BackendId::Akita, Id).unwrap(), BackendId::Akita);
        }
        #[cfg(feature = "pcs-whir")]
        {
            assert!(checked::<super::super::hash::DefaultHash, _>(BackendId::Akita, Id).is_err());
            assert_eq!(checked::<super::super::hash::DefaultHash, _>(BackendId::BinaryWhir, Id).unwrap(), BackendId::BinaryWhir);
        }
        #[cfg(feature = "pcs-flock")]
        {
            assert!(checked::<super::super::flock::DefaultFlock, _>(BackendId::BinaryWhir, Id).is_err());
            assert_eq!(checked::<super::super::flock::DefaultFlock, _>(BackendId::Ligerito, Id).unwrap(), BackendId::Ligerito);
        }
        let on = |id: BackendId| match id {
            BackendId::Akita => cfg!(feature = "pcs-akita"),
            BackendId::Ligerito => cfg!(feature = "pcs-flock"),
            BackendId::BinaryWhir => cfg!(feature = "pcs-whir"),
        };
        let expected: Vec<BackendId> = BackendId::ALL.into_iter().filter(|&id| on(id)).collect();
        assert_eq!(registered(), expected);
    }

    /// Command-line names: the three backends round-trip; anything else is refused.
    #[test]
    fn backends_are_named_on_the_command_line() {
        for id in [BackendId::Akita, BackendId::BinaryWhir, BackendId::Ligerito] {
            assert_eq!(id.name().parse::<BackendId>().unwrap(), id);
            assert_eq!(id.to_string(), id.name());
        }
        for name in ["", "Akita", "test", "fri-binius", "ligerito"] {
            assert!(BackendId::from_name(name).is_err(), "{name}");
        }
    }

    /// The matrix's conformance entry: the default backend passes the suite on a trace slot of 2^19 carriers (a size
    /// every backend admits).
    #[test]
    fn the_default_backend_passes_the_conformance_suite() {
        let dir = scratch("conformance");
        let keys = Keys::<DefaultPcs>::new(Layout::trace(19), &dir);
        conformance::encodings(&keys);
        conformance::invariance(&keys);
        conformance::commitments_are_absorbed(&keys);
        conformance::openings(&keys);
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// An end-to-end proof of the M-heavy fixture (N = 2^19) through the seam with backend `B`, verified: its NARG
    /// string.
    struct EndToEnd<'a>(&'a std::path::Path);

    impl WithBackend for EndToEnd<'_> {
        type Output = Vec<u8>;
        fn run<B: Pcs>(self) -> Vec<u8> {
            let (f, pm) = conformance::frontend_fixture();
            let log = seam::trace_log_carriers(f.n, f.l, f.lp).unwrap();
            let keys = Keys::<B>::new(Layout::trace(log), self.0);
            // Kind 0's prover and verifier run on the prover's pool (crate::workers).
            let narg = crate::workers::pins::on_the_pool(&["pcs::seam::prove_frontend"], || conformance::frontend_proof::<B>(&keys.pk, &f, &pm));
            crate::workers::pins::on_the_pool(&["pcs::seam::verify_frontend"], || seam::verify::<B>(&keys.vk, &f.public(&pm), &narg).map(|_| ()))
                .expect("verifies");
            narg
        }
    }

    /// The matrix's end-to-end entry: the default backend proves and verifies, and so does every registered backend a
    /// proof names (the per-proof override). Proof bytes do not depend on the default: Akita's, WHIR's and flock's proofs
    /// of the fixture are the same under every `default-pcs-*` feature (the matrix runs this test under each).
    #[test]
    fn the_default_and_every_registered_backend_prove_end_to_end() {
        let dir = scratch("e2e");
        let by_default = dispatch(choose(None), EndToEnd(&dir)).unwrap();
        for id in registered() {
            let narg = if id == DEFAULT_BACKEND { by_default.clone() } else { dispatch(choose(Some(id)), EndToEnd(&dir)).unwrap() };
            assert_eq!(narg == by_default, id == DEFAULT_BACKEND, "{id}");
            // Every backend's proof bytes are recorded (the test backend's, which had none, is gone).
            let recorded = match id {
                BackendId::Akita => AKITA_FIXTURE_PROOF_SHA256,
                BackendId::BinaryWhir => WHIR_FIXTURE_PROOF_SHA256,
                BackendId::Ligerito => FLOCK_FIXTURE_PROOF_SHA256,
            };
            use sha2::Digest;
            let digest: [u8; 32] = sha2::Sha256::digest(&narg).into();
            let hex: String = digest.iter().map(|b| format!("{b:02x}")).collect();
            assert_eq!(hex, recorded, "{id}'s proof bytes");
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// SHA-256 of Akita's proof of `conformance::frontend_fixture` (recorded under `default-pcs-akita`).
    const AKITA_FIXTURE_PROOF_SHA256: &str = "faf0b64c2e10d60fc1599e3a92462d4b59b31e0f02cba5842b8d6778d39f7616";

    /// SHA-256 of binary WHIR's (rate 1/4) proof of `conformance::frontend_fixture` (recorded under `default-pcs-whir`).
    const WHIR_FIXTURE_PROOF_SHA256: &str = "1e3a13c2b3852f9f2ffca2f74606a37662d00144e80f138a7a8e936b1e671e52";

    /// SHA-256 of flock's (slim) proof of `conformance::frontend_fixture` (recorded under `default-pcs-akita`; the
    /// matrix checks it under `default-pcs-flock` too).
    const FLOCK_FIXTURE_PROOF_SHA256: &str = "612066fbd4ae4c351e176493f91f291ba7c94a36676336f000fd40bcba8b08ce";

    /// Backend byte 1 runs the build's WHIR set: rate 1/4 for every slot without the feature `whir-per-role`, the
    /// per-role set with it. On [T, G] the dispatched backend's PCS identity names WHIR's protocol digest or protocol_R,
    /// and trusted advice's commitment header names rate 1/4 or rate 1/16; the default backend (any `default-pcs-*`)
    /// plays no part.
    #[cfg(feature = "pcs-whir")]
    #[test]
    fn backend_byte_1_runs_the_builds_whir_set() {
        use super::super::hash::whir::{params::protocol_identity, protocol_r};
        struct TrustedAndTrace;
        impl WithBackend for TrustedAndTrace {
            type Output = (PcsIdentity, Vec<u8>);
            fn run<B: Pcs>(self) -> Self::Output {
                let t = SlotSpec { id: SlotId(1), role: Role::TrustedAdvice, lifetime: Lifetime::Trusted, log_carriers: 15, live_carriers: None };
                let g = SlotSpec { id: TRACE, role: Role::Trace, lifetime: Lifetime::Proof, log_carriers: 23, live_carriers: None };
                let params = B::params(&Layout::new(vec![t, g]).unwrap()).unwrap();
                let dir = scratch("byte-1");
                let pk = B::prover_key(&params, &KeyEnv { scratch: &dir }).unwrap();
                let words = conformance::carriers(15, 0xB1);
                let (c, _) = B::commit(&pk, SlotInput::new(t.id, Carriers::Borrowed(&words))).unwrap();
                (B::identity(&params).unwrap(), B::encode(&c).unwrap())
            }
        }
        let (identity, c_t) = dispatch(BackendId::BinaryWhir, TrustedAndTrace).unwrap();
        #[cfg(not(feature = "whir-per-role"))]
        assert_eq!((identity.protocol, c_t[3]), (protocol_identity(), 2), "without whir-per-role: rate 1/4 for every slot");
        #[cfg(feature = "whir-per-role")]
        assert_eq!((identity.protocol, c_t[3]), (protocol_r(), 4), "with whir-per-role: the per-role set");
        let _ = (protocol_identity, protocol_r);
    }
}
