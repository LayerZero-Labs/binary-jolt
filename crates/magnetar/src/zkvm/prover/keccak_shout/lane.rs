//! Compact Keccak reads committed table columns only. Its claims enter Mosaic after the CPU frontend.
use super::{prove_table, verify_table, PublicJ, Table};
use crate::protocol::{jt, Claim, Error, Labeled, ProverTr, Result, VerifierTr, K};
use crate::zkvm::prover::frontend::LaneNargs;
use crate::zkvm::prover::{
    types::{Claims, Pool},
    ProverJ, VerifierJ,
};

const SESSION: [u8; 32] = jolt_transcript::protocol_tag(b"nullstar/compact-keccak/lane/v1");
const FORK: &[u8] = b"nullstar/compact-keccak/fork/v1";
const DIGEST: &[u8] = b"nullstar/compact-keccak/digest/v1";
const JOIN: &[u8] = b"nullstar/compact-keccak/join/v1";

pub(in crate::zkvm::prover) fn prove<P: ProverJ>(
    tr: &mut P,
    public: &PublicJ,
    table: Table,
    g: &[u128],
    cpu: impl FnOnce(&mut P) -> Result<(Pool, LaneNargs)> + Send,
) -> Result<(Pool, LaneNargs)> {
    tr.label(FORK);
    let seed = jt::m_lane_bytes(&tr.challenges(jt::M_LANE_ELEMENTS));
    let depth = crate::runtime::measure::depth();
    let run = || {
        crate::runtime::measure::with_depth(depth, || {
            let mut lane = jt::lane_prover(&SESSION, &seed);
            let claims = prove_table(&mut lane, public, table, g)?;
            lane.label(DIGEST);
            let digest = lane.challenges(jt::M_LANE_ELEMENTS);
            Ok::<_, Error>((claims, digest, lane.narg().to_vec()))
        })
    };
    let cpu = |tr: &mut P| {
        let _span = crate::runtime::measure::scope("frontend.cpu_before_mosaic", None);
        cpu(tr)
    };
    let _span = crate::runtime::measure::scope("frontend.cpu_and_keccak", None);
    // The default uses the same bounded worker pool as the M lane. Both branches only
    // read the committed trace. The CPU never needs the Keccak result until Mosaic.
    let schedule = std::env::var("MAGNETAR_KECCAK_LANE").ok();
    let (main, child) = match schedule.as_deref() {
        Some("inline") => (cpu(tr), run()),
        Some("shared") => rayon::join(|| cpu(tr), run),
        _ => {
            let workers =
                crate::runtime::workers::m_lane().filter(|p| p.current_thread_index().is_none());
            std::thread::scope(|scope| {
                let child = workers.and_then(|p| {
                    std::thread::Builder::new()
                        .spawn_scoped(scope, move || p.install(run))
                        .ok()
                });
                let main = cpu(tr);
                let child = match child {
                    Some(thread) => thread
                        .join()
                        .unwrap_or_else(|e| std::panic::resume_unwind(e)),
                    None => run(),
                };
                (main, child)
            })
        }
    };
    let (mut pool, mut nargs) = main?;
    let (claims, digest, bytes) = child?;
    tr.label(JOIN);
    tr.send(&digest);
    pool.push(
        "module",
        Claims {
            claims,
            ..Default::default()
        },
    );
    nargs.keccak = Some(bytes);
    Ok((pool, nargs))
}

pub(in crate::zkvm::prover) fn fork_verifier(
    tr: &mut impl VerifierJ,
    public: &PublicJ,
    section: Option<&[u8]>,
) -> Result<Option<(Vec<K>, Vec<Claim>)>> {
    let (table, section) = match (super::descriptor(public), section) {
        (Some(table), Some(bytes)) => (table, bytes),
        (None, None) => return Ok(None),
        _ => {
            return Err(Error::Decode(
                "a Keccak lane section exactly with a compact Keccak table",
            ))
        }
    };
    tr.label(FORK);
    let seed = jt::m_lane_bytes(&tr.challenges(jt::M_LANE_ELEMENTS));
    let mut lane = jt::lane_verifier(&SESSION, &seed, section);
    let d = public
        .statement
        .d_u
        .ok_or(Error::Reject("Keccak requires committed advice"))?;
    let claims = verify_table(&mut lane, table, usize::from(d))?;
    lane.label(DIGEST);
    let digest = lane.challenges(jt::M_LANE_ELEMENTS);
    lane.finish()?;
    Ok(Some((digest, claims)))
}

pub(in crate::zkvm::prover) fn join_verifier(
    tr: &mut impl VerifierJ,
    pool: &mut Pool,
    lane: Option<(Vec<K>, Vec<Claim>)>,
) -> Result<()> {
    if let Some((digest, claims)) = lane {
        tr.label(JOIN);
        if tr.recv(jt::M_LANE_ELEMENTS)? != digest {
            return Err(Error::Reject("the Keccak lane digest"));
        }
        pool.push(
            "module",
            Claims {
                claims,
                ..Default::default()
            },
        );
    }
    Ok(())
}
