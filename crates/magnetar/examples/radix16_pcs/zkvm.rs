//! Trace-only guest experiment. At the Mosaic point (b, a), the sixteen conditional
//! digit evaluations recover the four packed bit evaluations by a public linear map.
//! Committing them to the transcript before drawing r binds the map to one PCS opening
//! at (r, a). The guest relation uses the projected bits even for an arbitrary binary
//! commitment. Honest provers encode exactly one selector per digit, including digit zero.
#[path = "pc.rs"]
mod pc;
use super::*;
use magnetar::pcs::PcsKey;
use magnetar::protocol::one;
use magnetar::zkvm::prover::{
    e2e, frontend,
    inputs::ProverInputs,
    stage,
    types::{PublicJ, WitnessJ},
};
use sha2::{Digest, Sha256};

#[derive(Clone, Copy, PartialEq)]
pub(super) enum Mode {
    Digits(Encoding),
    Pc,
}

const PACKED: Mode = Mode::Digits(Encoding::Packed);
const RADIX16: Mode = Mode::Digits(Encoding::OneHot);

/// The encoding after validating the canonical guest's slot layout.
#[derive(Clone, Copy)]
enum Projection {
    Digits(Encoding),
    Pc(pc::Placement),
}

fn opening_layout(public: &PublicJ, mode: Mode) -> Result<(Layout, Projection)> {
    let guest = &public.slots.pcs;
    let [trace] = guest.slots() else {
        return Err("the guest experiment requires a trace-only layout".into());
    };
    if trace.id != TRACE {
        return Err("the guest layout lacks the trace slot".into());
    }
    Ok(match mode {
        PACKED => (guest.clone(), Projection::Digits(Encoding::Packed)),
        RADIX16 => (
            Layout::trace(trace.log_carriers + 2),
            Projection::Digits(Encoding::OneHot),
        ),
        Mode::Pc => {
            let pc = pc::Placement::new(public.slots)?;
            (Layout::trace(pc.log_carriers()), Projection::Pc(pc))
        }
    })
}

fn instance(
    guest_key: &impl PcsKey,
    opening_key: &impl PcsKey,
    public: &PublicJ,
    mode: Mode,
) -> Result<([u8; 32], Projection)> {
    let (layout, projection) = opening_layout(public, mode)?;
    if opening_key.layout() != layout {
        return Err("the PCS key does not match the experimental encoding".into());
    }
    let identity = opening_key.identity();
    let mut h = Sha256::new();
    if let Projection::Pc(pc) = projection {
        h.update(b"magnetar/experimental/zkvm/pc-radix4-projection/v1");
        for coordinate in [pc.k, pc.pc, pc.spare, pc.prefix_vars] {
            h.update((coordinate as u64).to_le_bytes());
        }
    } else {
        h.update(b"magnetar/experimental/zkvm/radix16-projection/v1");
        h.update([u8::from(mode == RADIX16)]);
    }
    h.update(e2e::instance(guest_key, public)?);
    h.update(identity.protocol);
    h.update(identity.geometry);
    h.update(identity.setup);
    Ok((h.finalize().into(), projection))
}

/// Accumulate Boolean-row weights directly from indices. Zero digits, including
/// all implicit padding, take the mass left after summing the nonzero digits.
fn histogram(words: &[u128], row: &[K]) -> [K; 16] {
    let low = row.len().min(10);
    let lane = eq_table(&row[..low]);
    let high = eq_table(&row[low..]);
    let mut h = words
        .par_chunks(1 << (low - 5))
        .zip(high.par_iter())
        .map(|(words, &scale)| {
            let mut bins = [zero(); 16];
            for (&word, weights) in words.iter().zip(lane.chunks_exact(32)) {
                let mut rest = word;
                while rest != 0 {
                    let pos = rest.trailing_zeros() as usize / 4;
                    let digit = ((rest >> (4 * pos)) & 15) as usize;
                    bins[digit] += weights[pos];
                    rest &= !(15u128 << (4 * pos));
                }
            }
            bins.map(|v| v * scale)
        })
        .reduce(|| [zero(); 16], |a, b| std::array::from_fn(|d| a[d] + b[d]));
    h[0] = h[1..].iter().copied().fold(one(), |a, b| a + b);
    h
}

fn check_projection(t: &BitClaim, h: &[K; 16]) -> Result<()> {
    let w = eq_table(&t.point[..2]);
    let mut value = zero();
    for (d, &mass) in h.iter().enumerate() {
        let bits = (0..4).filter(|i| d >> i & 1 != 0);
        value += mass * bits.fold(zero(), |a, i| a + w[i]);
    }
    if value != t.value {
        return Err("digit evaluations do not project to the guest trace claim".into());
    }
    Ok(())
}

fn opening_claim(t: &BitClaim, h: &[K; 16], mut r: Vec<K>) -> BitClaim {
    let value = eq_table(&r)
        .iter()
        .zip(h)
        .fold(zero(), |a, (&w, &v)| a + w * v);
    r.extend_from_slice(&t.point[2..]);
    BitClaim {
        slot: TRACE,
        point: r,
        value,
    }
}

fn trace_claim(claims: &[BitClaim], public: &PublicJ) -> Result<()> {
    let [claim] = claims else {
        return Err("expected a single Mosaic claim".into());
    };
    let log = public
        .slots
        .pcs
        .slot(TRACE)
        .ok_or("missing trace slot")?
        .log_carriers;
    if claim.slot != TRACE || claim.point.len() != 7 + log as usize {
        return Err("unexpected Mosaic trace claim".into());
    }
    Ok(())
}

/// Commitment reads the encoded trace by range. After Mosaic, the original
/// allocation can move to the opening for either geometry-preserving encoding.
struct TraceSource {
    words: std::sync::RwLock<Vec<u128>>,
    projection: Projection,
    len: usize,
}

impl CarrierSource for TraceSource {
    fn len(&self) -> usize { self.len }

    fn read(&self, first: usize, out: &mut [u128]) -> PcsResult<()> {
        let words = self.words.read().map_err(|_| PcsError::Witness("trace source poisoned".into()))?;
        match self.projection {
            Projection::Digits(encoding) => Digits { words: &words, encoding }.read(first, out),
            Projection::Pc(layout) => pc::Source { layout, words: &words }.read(first, out),
        }
    }
}

fn prove<B: Pcs>(
    guest_key: &B::VerifierKey,
    opening_key: &B::ProverKey,
    public: &PublicJ,
    witness: &WitnessJ,
    words: Vec<u128>,
    mode: Mode,
) -> Result<(Vec<u8>, seam::Sizes, seam::ProveTimings)> {
    let circuits = e2e::validated_circuits::<B>(guest_key, public)?;
    let public = &PublicJ {
        circuits: &circuits,
        ..*public
    };
    let (statement, projection) = instance(guest_key, opening_key, public, mode)?;
    let len = 1 << opening_key.layout().slot(TRACE).ok_or("missing trace slot")?.log_carriers;
    let source = TraceSource { words: std::sync::RwLock::new(words), projection, len };
    let logical_words = 1 << (public.slots.g.n_g - 7);
    let mut lanes = frontend::LaneNargs::default();
    let (main, sizes, timings) = seam::prove_slots::<B>(
        opening_key,
        jt::prover(&statement),
        vec![SlotInput::new(TRACE, Carriers::Ranged(&source))],
        vec![],
        |p, preparations| {
            let fail = |e| format!("guest frontend prove: {e:?}");
            let (pool, nargs) = frontend::prove_before_mosaic(p, public, witness).map_err(fail)?;
            lanes = nargs;
            let words = source.words.read().map_err(|_| "trace source poisoned")?;
            let g = words.get(..logical_words).ok_or("incomplete logical trace")?;
            let mut claims = seam::alongside(preparations, || {
                stage::mosaic::prove_with_g(p, public, witness, g, pool)
            })
            .map_err(fail)?;
            trace_claim(&claims, public)?;
            if mode == RADIX16 {
                let t = &claims[0];
                let h = histogram(g, &t.point[2..]);
                check_projection(t, &h)?;
                p.send(&h);
                claims[0] = opening_claim(t, &h, p.challenges(4));
            } else if let Projection::Pc(pc) = projection {
                let t = &claims[0];
                let q = pc.evaluate(g, &t.point);
                pc.check(t, &q)?;
                p.send(&q);
                claims[0] = pc.claim(t, q, &p.challenges(1 + pc.prefix_vars));
            }
            drop(words);
            let carriers = if mode == RADIX16 {
                Carriers::Ranged(&source)
            } else {
                let mut words = std::mem::take(&mut *source.words.write().map_err(|_| "trace source poisoned")?);
                if let Projection::Pc(pc) = projection {
                    pc.encode_in_place(&mut words);
                }
                Carriers::Owned(words)
            };
            Ok(seam::PiopOutput { claims, carriers: vec![(TRACE, carriers)] })
        },
    )?;
    let (proof, sizes) = e2e::frame(lanes, main, sizes);
    Ok((proof, sizes, timings))
}

fn verify<B: Pcs>(
    guest_key: &B::VerifierKey,
    opening_key: &B::VerifierKey,
    public: &PublicJ,
    mode: Mode,
    proof: &[u8],
) -> Result<()> {
    let circuits = e2e::validated_circuits::<B>(guest_key, public)?;
    let public = &PublicJ {
        circuits: &circuits,
        ..*public
    };
    let (statement, projection) = instance(guest_key, opening_key, public, mode)?;
    let (lanes, main) = e2e::split(
        proof,
        frontend::has_m_lane(public.params),
        frontend::has_trees_m_lane(public.params),
    )?;
    seam::verify_slots::<B>(opening_key, jt::verifier(&statement, main), vec![], |v| {
        let mut claims = frontend::verify(v, public, lanes)
            .map_err(|e| format!("guest frontend verify: {e:?}"))?;
        trace_claim(&claims, public)?;
        if mode == RADIX16 {
            let t = &claims[0];
            let h: [K; 16] = v
                .recv(16)
                .map_err(|e| format!("digit evaluations: {e:?}"))?
                .try_into()
                .map_err(|_| "expected sixteen digit evaluations")?;
            check_projection(t, &h)?;
            claims[0] = opening_claim(t, &h, v.challenges(4));
        } else if let Projection::Pc(pc) = projection {
            let t = &claims[0];
            let q = v
                .recv(pc.fields())
                .map_err(|e| format!("PC prefix values: {e:?}"))?;
            pc.check(t, &q)?;
            claims[0] = pc.claim(t, q, &v.challenges(1 + pc.prefix_vars));
        }
        Ok(claims)
    })?;
    Ok(())
}

struct Keys<B: Pcs> {
    guest: B::VerifierKey,
    prover: B::ProverKey,
    lifted: Option<B::VerifierKey>,
}

impl<B: Pcs> Keys<B> {
    fn new(parts: &ProverInputs, mode: Mode) -> Result<Self> {
        let env = KeyEnv {
            scratch: &std::env::temp_dir(),
        };
        let guest = B::params(&parts.slots.pcs)?;
        let guest = B::verifier_key(&guest, &env)?;
        let (layout, _) = opening_layout(&parts.public(), mode)?;
        let opening = B::params(&layout)?;
        let prover = B::prover_key(&opening, &env)?;
        let lifted = (layout != parts.slots.pcs)
            .then(|| B::verifier_key(&opening, &env))
            .transpose()?;
        Ok(Self {
            guest,
            prover,
            lifted,
        })
    }
    fn verifier(&self) -> &B::VerifierKey {
        self.lifted.as_ref().unwrap_or(&self.guest)
    }
}

pub(super) fn run<B: Pcs>(
    guest: &Path,
    fixture: &Path,
    mode: Mode,
    reps: usize,
    verify_reps: usize,
) -> Result<()> {
    if reps == 0 {
        return Err("--zkvm needs at least one proof".into());
    }
    let start = Instant::now();
    let mut parts = guest_parts::<B>(guest, Some(fixture))?;
    let witness_ms = start.elapsed().as_secs_f64() * 1e3;
    let keys = Keys::<B>::new(&parts, mode)?;
    let mut words = parts.take_g();
    let trace = parts.slots.pcs.slot(TRACE).ok_or("missing trace slot")?;
    let capacity = 1usize << trace.log_carriers;
    if words.len() != 1 << (parts.slots.g.n_g - 7) || words.len() > capacity {
        return Err("the trace has the wrong size for the guest layout".into());
    }
    words.resize(capacity, 0);
    let (public, witness) = (parts.public(), parts.witness());
    let mode_name = match mode {
        PACKED => "packed",
        RADIX16 => "one-hot",
        Mode::Pc => "pc-one-hot",
    };
    let (layout, projection) = opening_layout(&public, mode)?;
    let carriers = 1usize << layout.slot(TRACE).unwrap().log_carriers;
    println!(
        "protocol=experimental-zkvm encoding={mode_name} index_bytes={} carriers={carriers}",
        16 * words.len()
    );
    if let Projection::Pc(pc) = projection {
        println!(
            "pc_block_bits={} pc_prefix={} spare_prefix={} projection_fields={}",
            pc.k,
            pc.pc,
            pc.spare,
            pc.fields()
        );
    }
    workers::install("radix16_pcs --zkvm", || -> Result<()> {
        for rep in 0..reps {
            let start = Instant::now();
            let input = if rep + 1 == reps { std::mem::take(&mut words) } else { words.clone() };
            let (proof, _, timings) = prove::<B>(&keys.guest, &keys.prover, &public, &witness, input, mode)?;
            let prove_ms = start.elapsed().as_secs_f64() * 1e3;
            let start = Instant::now();
            verify::<B>(&keys.guest, keys.verifier(), &public, mode, &proof)?;
            let verify_ms = start.elapsed().as_secs_f64() * 1e3;
            if verify_reps > 0 {
                let mut samples = Vec::with_capacity(verify_reps);
                for _ in 0..verify_reps {
                    let start = Instant::now();
                    verify::<B>(&keys.guest, keys.verifier(), &public, mode, &proof)?;
                    samples.push(start.elapsed().as_secs_f64() * 1e6);
                }
                samples.sort_by(f64::total_cmp);
                let median = (samples[(verify_reps - 1) / 2] + samples[verify_reps / 2]) * 0.5;
                println!("verify_reps={verify_reps} verify_median_us={median:.3}");
            }
            let digest: String = Sha256::digest(&proof)
                .iter()
                .map(|b| format!("{b:02x}"))
                .collect();
            println!("rep={rep} n={} witness_ms={witness_ms:.3} prove_ms={prove_ms:.3} verify_ms={verify_ms:.3} commit_ms={:.3} frontend_ms={:.3} open_ms={:.3} bytes={} sha256={digest}",
                parts.params.n, 1e3 * timings.commit, 1e3 * timings.frontend, 1e3 * timings.opening, proof.len());
        }
        Ok(())
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn projection_includes_implicit_zero_digits() {
        let mut padded = vec![0; 256];
        padded[0] = 0x1fed_cba9_8765_4321;
        padded[32] = u128::MAX;
        let row: Vec<_> = (0..13)
            .map(|i| K::from_raw(13u128.rotate_left(7 * i)))
            .collect();
        let h = histogram(&padded[..33], &row);
        let mut expected = [zero(); 16];
        for (a, w) in eq_table(&row).into_iter().enumerate() {
            expected[(padded[a / 32] >> (4 * (a % 32)) & 15) as usize] += w;
        }
        assert_eq!(h, expected);
        let digits = Digits {
            words: &padded,
            encoding: Encoding::Packed,
        };
        let point = [&[K::from_raw(2), K::from_raw(3)][..], &row].concat();
        let t = BitClaim {
            slot: TRACE,
            value: digits.evaluate(&point),
            point,
        };
        check_projection(&t, &h).unwrap();
        let mut wrong = h;
        wrong[1] += one();
        assert!(check_projection(&t, &wrong).is_err());
        let claim = opening_claim(&t, &h, vec![K::from_raw(7); 4]);
        let lifted = Digits {
            words: &padded,
            encoding: Encoding::OneHot,
        };
        assert_eq!(lifted.evaluate(&claim.point), claim.value);
    }

    fn guest_round_trip<B: Pcs>(guest: &str, encodings: &[Mode]) {
        let dir = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../tests/fixtures/jolt-guests")
            .join(guest);
        workers::install("radix16 guest test", || {
            let mut parts = guest_parts::<B>(&dir, Some(&dir.join("fixture"))).unwrap();
            let mut words = parts.take_g();
            words.resize(1 << parts.slots.pcs.slot(TRACE).unwrap().log_carriers, 0);
            let (public, witness) = (parts.public(), parts.witness());
            for &mode in encodings {
                let keys = Keys::<B>::new(&parts, mode).unwrap();
                let (mut proof, sizes, _) =
                    prove::<B>(&keys.guest, &keys.prover, &public, &witness, words.clone(), mode).unwrap();
                let check =
                    |proof: &[u8]| verify::<B>(&keys.guest, keys.verifier(), &public, mode, proof);
                check(&proof).unwrap();
                if mode == Mode::Pc {
                    // A warm canonical shape still checks the rows in the supplied instance.
                    let mut altered = magnetar::zkvm::prover::circuit::CircuitsJ::new(
                        public.params.n, public.params.l_ram, public.key.w_f + 1, public.key.ops,
                        public.params.l != magnetar::subprotocols::mtable::NO_TABLE,
                    ).unwrap();
                    altered.cpu.f2.clear();
                    let forged = PublicJ { circuits: &altered, ..public };
                    let error = verify::<B>(&keys.guest, keys.verifier(), &forged, mode, &proof).unwrap_err();
                    assert!(error.to_string().contains("circuit rows"));
                }
                if guest == "muldiv" {
                    assert!(sizes.m_lane > 8 && sizes.trees_m_lane > 8);
                    let header: [u8; 8] = proof[..8].try_into().unwrap();
                    proof[..8].fill(255);
                    assert!(check(&proof).is_err());
                    proof[..8].copy_from_slice(&header);
                }
                assert!(e2e::verify_unadmitted::<B>(&keys.guest, &public, None, &proof).is_err());
                if mode == RADIX16 {
                    let h = sizes.lanes() + sizes.commitment + sizes.frontend - 16 * 16;
                    // Digit 15 supplies all four bits, so its projection coefficient is always one.
                    proof[h + 15 * 16] ^= 1;
                    assert!(check(&proof)
                        .unwrap_err()
                        .to_string()
                        .contains("do not project"));
                    proof[h + 15 * 16] ^= 1;
                    // Digit zero is invisible to the packed projection. The subsequent PCS opening binds it.
                    proof[h] ^= 1;
                    assert!(check(&proof).is_err());
                    proof[h] ^= 1;
                }
                if mode == Mode::Pc {
                    let pc = pc::Placement::new(public.slots).unwrap();
                    assert!(
                        verify::<B>(&keys.guest, &keys.guest, &public, PACKED, &proof).is_err()
                    );
                    let q = sizes.lanes() + sizes.commitment + sizes.frontend - pc.fields() * 16;
                    let visible = q + (2 * pc.pc + 1) * 16;
                    proof[visible] ^= 1;
                    assert!(check(&proof)
                        .unwrap_err()
                        .to_string()
                        .contains("do not project"));
                    proof[visible] ^= 1;
                    // Selector zero disappears in both reconstructed PC bits but remains bound by H.
                    let invisible = q + 2 * pc.pc * 16;
                    proof[invisible] ^= 1;
                    assert!(check(&proof).is_err());
                    proof[invisible] ^= 1;
                }
                *proof.last_mut().unwrap() ^= 1;
                assert!(check(&proof).is_err());
            }
        });
    }

    #[test]
    fn flock_guest_round_trip() {
        guest_round_trip::<FlockFast>("fibonacci", &[PACKED, RADIX16, Mode::Pc]);
    }

    #[test]
    fn whir_guest_round_trip() {
        guest_round_trip::<DefaultHash>("fibonacci", &[PACKED, RADIX16, Mode::Pc]);
    }
    #[test]
    fn guest_with_m_lanes() {
        guest_round_trip::<DefaultHash>("muldiv", &[RADIX16, Mode::Pc]);
    }
    #[test]
    fn slim_guest_round_trip() {
        guest_round_trip::<magnetar::pcs::flock::FlockSlim>("fibonacci", &[PACKED, Mode::Pc]);
    }
}
