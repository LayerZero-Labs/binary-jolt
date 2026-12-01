use crate::pcs::seam;
use super::*;
use crate::pcs::conformance::{self, Keys};
use crate::pcs::Precommitment;
use crate::protocol::{ProverTr, VerifierTr};

fn slot(id: u8, role: Role, lifetime: Lifetime, log_carriers: u32) -> SlotSpec {
    SlotSpec { id: SlotId(id), role, lifetime, log_carriers, live_carriers: None }
}

fn scratch() -> std::path::PathBuf {
    let dir = std::env::temp_dir().join("binary-jolt-grouped");
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

fn uncertified() {
    // Every grouped test admits uncertified classes; no test sets anything else.
    std::env::set_var("BINARY_JOLT_GROUPED_UNCERTIFIED", "1");
}

fn jolt(trace: u32, advice: Option<u32>) -> Layout {
    let mut slots = vec![slot(1, Role::Program, Lifetime::Preprocessed, 22)];
    if let Some(log) = advice {
        slots.push(slot(2, Role::TrustedAdvice, Lifetime::Trusted, log));
    }
    slots.push(slot(0, Role::Trace, Lifetime::Proof, trace));
    Layout::new(slots).unwrap()
}

/// Plans the rows of two Jolt layouts per class (`J1B_GENERAL=1`: of the general table; `J1B_CLASSES=e:w,...`
/// to restrict) into
/// `BINARY_SOURCE_CATALOG_CACHE` (the probe's input), and checks the layouts of each class plan one successor.
#[test]
#[ignore = "plans grouped rows (long); run with --ignored and BINARY_SOURCE_CATALOG_CACHE set"]
fn plan_prover_rows() {
    uncertified();
    let wanted: Option<Vec<(usize, usize)>> = std::env::var("J1B_CLASSES").ok().map(|list| {
        list.split(',')
            .map(|pair| {
                let (e, w) = pair.split_once(':').unwrap();
                (e.parse().unwrap(), w.parse().unwrap())
            })
            .collect()
    });
    let mut by_class: std::collections::BTreeMap<(usize, usize), Vec<Layout>> = Default::default();
    if std::env::var("J1B_GENERAL").as_deref() == Ok("1") {
        // The general table (k <= 3): per class, the first and the last admitted layout in enumeration order.
        for trace in GROUPED_LOG_MIN as u32..=LOG_MAX as u32 {
            for program in GROUPED_LOG_MIN as u32..=LOG_MAX as u32 {
                for advice in std::iter::once(None).chain((GROUPED_LOG_MIN as u32..=LOG_MAX as u32).map(Some)) {
                    let mut slots = vec![slot(1, Role::Program, Lifetime::Preprocessed, program)];
                    if let Some(log) = advice {
                        slots.push(slot(2, Role::TrustedAdvice, Lifetime::Trusted, log));
                    }
                    slots.push(slot(0, Role::Trace, Lifetime::Proof, trace));
                    let layout = Layout::new(slots).unwrap();
                    if let Ok(class) = grouped_class_unchecked(&layout) {
                        let entry = by_class.entry((class.envelope_log, class.domain_log)).or_default();
                        if entry.len() < 2 {
                            entry.push(layout);
                        } else {
                            entry[1] = layout;
                        }
                    }
                }
            }
        }
    } else {
        for trace in LOG_MIN as u32..LOG_MAX as u32 {
            for advice in [None, Some(15), Some(19)] {
                let layout = jolt(trace, advice);
                let class = grouped_class_unchecked(&layout).unwrap();
                by_class.entry((class.envelope_log, class.domain_log)).or_default().push(layout);
            }
        }
    }
    for (class, layouts) in by_class {
        if wanted.as_ref().is_some_and(|w| !w.contains(&class)) {
            continue;
        }
        let started = std::time::Instant::now();
        let mut successors = Vec::new();
        // The singleton envelope row's first prefix slot: reused iff the class plans the same slot id.
        let (catalog, key) = native_catalog::build(class.0, SHAPE, COLUMN_POLICY, &scratch()).unwrap();
        let singleton = AkitaCommitmentScheme::<FullSize>::new(catalog);
        let singleton_first = singleton.schedules().resolve_key(&key).unwrap().schedule().recursive_folds[0]
            .params
            .setup_prefix()
            .and_then(|p| p.slot_id())
            .unwrap();
        let mut picked = vec![layouts.first().unwrap()];
        if layouts.len() > 1 {
            picked.push(layouts.last().unwrap());
        }
        for layout in picked {
            let g = GroupedGeometry::new(layout, &scratch()).unwrap();
            successors.push(class_suffix_digest(&g.schedule).unwrap());
            eprintln!(
                "class {class:?} layout {:?}: row {} plan {} target {} successor {} d_a {} prefix ({}, reused {}) ({:.1} s)",
                layout.slots().iter().map(|s| (s.role, s.log_carriers)).collect::<Vec<_>>(),
                metrics::hex(g.selection.row_digest.as_bytes()),
                metrics::hex(&g.grinding_plan.digest().unwrap()),
                g.grinding_plan.target_bits(),
                metrics::hex(successors.last().unwrap()),
                g.schedule.recursive_folds[0].params.d_a(),
                g.first.natural_len,
                g.first == singleton_first,
                started.elapsed().as_secs_f64()
            );
        }
        let one = successors.windows(2).all(|p| p[0] == p[1]);
        eprintln!("class {class:?}: one successor = {one}");
        assert!(one, "class {class:?} planned two suffixes");
    }
}

/// G~(point) of `words` without a 2^L eq table: the carrier coordinates split at 12 bits, low eq table of 4096
/// entries per chunk, high eq table over chunks, chunks in parallel.
fn fast_bit_mle(words: &[u128], point: &[K]) -> K {
    use rayon::prelude::*;
    let lo = crate::eq::eq_table(&point[..7]);
    let mut bytes = vec![[crate::protocol::zero(); 256]; 16];
    for (b, table) in bytes.iter_mut().enumerate() {
        for v in 1..256usize {
            let low = v & v.wrapping_neg();
            table[v] = table[v ^ low] + lo[8 * b + low.trailing_zeros() as usize];
        }
    }
    let carrier = &point[7..];
    let split = carrier.len().min(12);
    let (low, high) = (crate::eq::eq_table(&carrier[..split]), crate::eq::eq_table(&carrier[split..]));
    words
        .par_chunks(low.len())
        .zip(high.par_iter())
        .map(|(chunk, &h)| {
            let mut acc = crate::protocol::zero();
            for (&w, &e) in chunk.iter().zip(&low) {
                let mut value = crate::protocol::zero();
                for (b, table) in bytes.iter().enumerate() {
                    value += table[((w >> (8 * b)) & 0xff) as usize];
                }
                acc += e * value;
            }
            h * acc
        })
        .reduce(crate::protocol::zero, |a, b| a + b)
}

fn random_carriers(log: u32, seed: u64) -> Vec<u128> {
    use rayon::prelude::*;
    (0..1usize << log)
        .into_par_iter()
        .map(|i| {
            let mut x = (i as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ seed;
            x ^= x >> 31;
            x = x.wrapping_mul(0xbf58_476d_1ce4_e5b9);
            x ^= x >> 29;
            (u128::from(x) << 64) | u128::from(x.rotate_left(17) ^ 0xd6e8_feb8_6659_fd93)
        })
        .collect()
}

fn peak_rss_kb() -> i64 {
    let mut usage: libc::rusage = unsafe { std::mem::zeroed() };
    unsafe { libc::getrusage(libc::RUSAGE_SELF, &mut usage) };
    let kb = if cfg!(target_os = "macos") { usage.ru_maxrss / 1024 } else { usage.ru_maxrss };
    // With the measurement hooks on, ru_maxrss understates the peak (I1-20 review F2): take theirs.
    (crate::measure::process_peak(kb.max(0) as u64 * 1024) / 1024) as i64
}

/// One PCS proof of `layout` under `B` through the seam (commit the per-proof slots, a PIOP that only squeezes
/// each slot's point and sends its value, the opening), then its verification. Prints one record per rep.
fn measure<B: Pcs>(tag: &str, layout: Layout, words: &[(SlotId, Vec<u128>)], reps: usize) -> (usize, f64, f64, f64) {
    let started = std::time::Instant::now();
    let params = B::params(&layout).unwrap();
    let env = KeyEnv { scratch: &scratch() };
    let (pk, vk) = (B::prover_key(&params, &env).unwrap(), B::verifier_key(&params, &env).unwrap());
    let keys_s = started.elapsed().as_secs_f64();
    let mut pre = Vec::new();
    let precommit = std::time::Instant::now();
    let mut pre_commitments = Vec::new();
    for spec in layout.slots().iter().filter(|s| s.lifetime != Lifetime::Proof) {
        let w = &words.iter().find(|(id, _)| *id == spec.id).unwrap().1;
        let (commitment, data) = B::commit(&pk, SlotInput::new(spec.id, Carriers::Borrowed(w))).unwrap();
        pre_commitments.push((spec.id, commitment.clone()));
        pre.push(Some(Precommitment { slot: spec.id, commitment, data }));
    }
    let precommit_s = precommit.elapsed().as_secs_f64();
    let mut last = (0, 0.0, 0.0, 0.0);
    for rep in 0..reps {
        let pre_rep: Vec<Precommitment<B>> = if rep == 0 {
            pre.iter_mut().map(|p| p.take().unwrap()).collect()
        } else {
            // Later reps commit the precommitments again (not timed in the proof).
            layout
                .slots()
                .iter()
                .filter(|s| s.lifetime != Lifetime::Proof)
                .map(|spec| {
                    let w = &words.iter().find(|(id, _)| *id == spec.id).unwrap().1;
                    let (commitment, data) = B::commit(&pk, SlotInput::new(spec.id, Carriers::Borrowed(w))).unwrap();
                    Precommitment { slot: spec.id, commitment, data }
                })
                .collect()
        };
        let inputs: Vec<SlotInput<'_>> = layout
            .slots()
            .iter()
            .filter(|s| s.lifetime == Lifetime::Proof)
            .map(|s| SlotInput::new(s.id, Carriers::Borrowed(&words.iter().find(|(id, _)| *id == s.id).unwrap().1)))
            .collect();
        let ch = crate::protocol::jt::prover(b"magnetar/grouped/measure");
        let (narg, sizes, timings) = seam::prove_slots::<B>(&pk, ch, inputs, pre_rep, |p, preparations| {
            for job in preparations {
                job();
            }
            let mut claims = Vec::new();
            for spec in layout.slots() {
                let w = &words.iter().find(|(id, _)| *id == spec.id).unwrap().1;
                let point = p.challenges(7 + spec.log_carriers as usize);
                let value = fast_bit_mle(w, &point);
                p.send(&[value]);
                claims.push(BitClaim { slot: spec.id, point, value });
            }
            let carriers = words.iter().map(|(id, w)| (*id, Carriers::Borrowed(w.as_slice()))).collect();
            Ok(seam::PiopOutput { claims, carriers })
        })
        .unwrap();
        let verify = std::time::Instant::now();
        let ch = crate::protocol::jt::verifier(b"magnetar/grouped/measure", &narg);
        let piop = |v: &mut VerifierChannel<'_>| -> Result<Vec<BitClaim>> {
            let mut claims = Vec::new();
            for spec in layout.slots() {
                let point = v.challenges(7 + spec.log_carriers as usize);
                let value = v.recv(1).map_err(|e| format!("{e:?}"))?[0];
                claims.push(BitClaim { slot: spec.id, point, value });
            }
            Ok(claims)
        };
        seam::verify_slots::<B>(&vk, ch, pre_commitments.clone(), piop).unwrap();
        let verify_s = verify.elapsed().as_secs_f64();
        eprintln!(
            "j1b_measure {tag} rep={rep} keys_s={keys_s:.1} precommit_ms={:.0} commit_ms={:.0} open_ms={:.0} verify_ms={:.0} \
             commitment_bytes={} opening_bytes={} proof_bytes={} peak_rss_kb={}",
            precommit_s * 1e3,
            timings.commit * 1e3,
            timings.opening * 1e3,
            verify_s * 1e3,
            sizes.commitment,
            sizes.opening,
            narg.len(),
            peak_rss_kb()
        );
        last = (narg.len(), timings.commit, timings.opening, verify_s);
    }
    last
}

/// Milestone 3: the grouped opening against one opening per slot, PCS only, at a Jolt layout. One mode per
/// process (`J1B_MODE=grouped|perslot`), `J1B_TRACE` (log carriers), `J1B_PROGRAM` (default 22), `J1B_ADVICE`
/// (log or absent), `J1B_REPS` (default 3). One opening per slot pads slots below 2^18 to 2^18 (J1's interim).
#[test]
#[ignore = "a measurement; run one mode per process with --ignored"]
fn measure_grouped_against_one_opening_per_slot() {
    uncertified();
    let var = |name: &str| std::env::var(name).ok().and_then(|v| v.parse::<u32>().ok());
    let trace = var("J1B_TRACE").unwrap_or(18);
    let program = var("J1B_PROGRAM").unwrap_or(22);
    let advice = var("J1B_ADVICE");
    let reps = var("J1B_REPS").unwrap_or(3) as usize;
    let mode = std::env::var("J1B_MODE").unwrap_or_else(|_| "grouped".into());
    let mut slots = vec![slot(1, Role::Program, Lifetime::Preprocessed, program)];
    if let Some(log) = advice {
        slots.push(slot(2, Role::TrustedAdvice, Lifetime::Trusted, log));
    }
    slots.push(slot(0, Role::Trace, Lifetime::Proof, trace));
    let words: Vec<(SlotId, Vec<u128>)> =
        slots.iter().map(|s| (s.id, random_carriers(s.log_carriers, 0x51_0700 + u64::from(s.id.0)))).collect();
    let tag = format!("mode={mode} trace={trace} program={program} advice={advice:?}");
    match mode.as_str() {
        "grouped" => {
            measure::<AkitaGrouped>(&tag, Layout::new(slots).unwrap(), &words, reps);
        }
        "perslot" => {
            let mut total = (0usize, 0.0, 0.0, 0.0);
            for s in &slots {
                let log = s.log_carriers.max(LOG_MIN as u32);
                let mut w = words.iter().find(|(id, _)| *id == s.id).unwrap().1.clone();
                w.resize(1 << log, 0);
                let one = measure::<Akita>(&format!("{tag} slot={}:{log}", s.id.0), Layout::trace(log), &[(TRACE, w)], reps);
                total = (total.0 + one.0, total.1 + one.1, total.2 + one.2, total.3 + one.3);
            }
            eprintln!(
                "j1b_measure {tag} total proof_bytes={} commit_ms={:.0} open_ms={:.0} verify_ms={:.0} peak_rss_kb={}",
                total.0,
                total.1 * 1e3,
                total.2 * 1e3,
                total.3 * 1e3,
                peak_rss_kb()
            );
        }
        other => panic!("J1B_MODE={other}"),
    }
}

/// The committed program and the trace in one grouped opening: the conformance suite.
#[test]
#[ignore = "plans a grouped row and derives its setup (minutes); run with --ignored"]
fn a_program_and_the_trace_conform() {
    uncertified();
    let layout = Layout::new(vec![slot(1, Role::Program, Lifetime::Preprocessed, 12), slot(0, Role::Trace, Lifetime::Proof, 18)]).unwrap();
    let keys = Keys::<AkitaGrouped>::new(layout, &scratch());
    conformance::encodings(&keys);
    conformance::invariance(&keys);
    conformance::commitments_are_absorbed(&keys);
    conformance::openings(&keys);
}

/// Program, trusted advice and the trace, three sizes (2^12, 2^10, 2^18).
#[test]
#[ignore = "plans a grouped row and derives its setup (minutes); run with --ignored"]
fn three_slots_conform() {
    uncertified();
    let layout = Layout::new(vec![
        slot(1, Role::Program, Lifetime::Preprocessed, 12),
        slot(2, Role::TrustedAdvice, Lifetime::Trusted, 10),
        slot(0, Role::Trace, Lifetime::Proof, 18),
    ])
    .unwrap();
    let keys = Keys::<AkitaGrouped>::new(layout, &scratch());
    conformance::encodings(&keys);
    conformance::commitments_are_absorbed(&keys);
    conformance::openings(&keys);
    rewrapped_commitments_are_rejected(&keys);
}

/// N4: a slot's commitment bytes decoded as any other slot of the layout (another role id, size or both) are
/// rejected: binding is by the verifier's manifest (review F10).
fn rewrapped_commitments_are_rejected(keys: &Keys<AkitaGrouped>) {
    let slots = keys.layout.slots();
    for (i, a) in slots.iter().enumerate() {
        let words = conformance::carriers(a.log_carriers, 0x4e4 + i as u64);
        let (commitment, _) = AkitaGrouped::commit(&keys.pk, SlotInput::new(a.id, Carriers::Borrowed(&words))).unwrap();
        let bytes = AkitaGrouped::encode(&commitment).unwrap();
        assert!(AkitaGrouped::decode(&keys.vk, a.id, &bytes).is_ok());
        for b in slots.iter().filter(|b| b.id != a.id) {
            assert!(
                AkitaGrouped::decode(&keys.vk, b.id, &bytes).is_err(),
                "slot {}'s commitment decoded as slot {}",
                a.id.0,
                b.id.0
            );
        }
    }
}

/// Two per-proof slots of one size: their commitment messages swapped are rejected.
#[test]
#[ignore = "plans a grouped row and derives its setup (minutes); run with --ignored"]
fn swapped_slots_are_rejected() {
    uncertified();
    let layout = Layout::new(vec![slot(2, Role::UntrustedAdvice, Lifetime::Proof, 18), slot(0, Role::Trace, Lifetime::Proof, 18)]).unwrap();
    let keys = Keys::<AkitaGrouped>::new(layout, &scratch());
    conformance::openings(&keys);
    conformance::swapped_commitments(&keys);
    rewrapped_commitments_are_rejected(&keys);
}
