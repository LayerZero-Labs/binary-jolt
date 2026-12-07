//! Commit and open a guest trace as bits or as radix-16 digit selectors.
//! Commit time includes the first binding answers. Open time includes backend preparation
//! and excludes the independent claim evaluator. Verify time includes receipt of the root.
//! The codeword byte count is the logical L0 payload before Merkle hashing.
//! A run with zero repetitions reports the packed source density.
//! Pass `--zkvm` to prove and verify the entire trace-only guest with the selected commitment.
//! Usage: radix16_pcs [--zkvm] GUEST FIXTURE BACKEND ENCODING REPS [--verify-reps N]
//! The guest runner also supports flock-slim and PC-only radix-4 selectors (pc-one-hot).
#![allow(unexpected_cfgs)]
#[cfg(not(magnetar_system_alloc))]
#[global_allocator]
static ALLOCATOR: magnetar::runtime::pool::RoomAllocator = magnetar::runtime::pool::RoomAllocator;

#[path = "radix16_pcs/zkvm.rs"]
mod zkvm;
use magnetar::field::eq::eq_table;
use magnetar::pcs::{
    flock::FlockFast, hash::DefaultHash, seam, BitClaim, CarrierSource, Carriers, KeyEnv, Layout,
    Pcs, PcsError, PcsResult, Result, SlotInput, TRACE,
};
use magnetar::protocol::{jt, zero, ProverTr, VerifierTr, K};
use magnetar::runtime::workers;
use magnetar::zkvm::prover::inputs::guest_parts;
use rayon::prelude::*;
use std::{path::Path, time::Instant};

#[derive(Clone, Copy, PartialEq)]
enum Encoding {
    Packed,
    OneHot,
}

/// Store 32 four-bit indices per word. One lifted carrier holds 8 selectors.
struct Digits<'a> {
    words: &'a [u128],
    encoding: Encoding,
}

// A byte supplies two consecutive radix-16 selectors. The table fits in 1 KiB.
const SELECTOR_PAIRS: [u32; 256] = {
    let mut table = [0; 256];
    let mut b = 0;
    while b < 256 {
        table[b] = (1 << (b & 15)) | (1 << (16 + (b >> 4)));
        b += 1;
    }
    table
};

impl CarrierSource for Digits<'_> {
    fn len(&self) -> usize {
        self.words.len()
            * if self.encoding == Encoding::Packed {
                1
            } else {
                4
            }
    }

    fn read(&self, first: usize, out: &mut [u128]) -> PcsResult<()> {
        let end = first
            .checked_add(out.len())
            .filter(|&end| end <= self.len())
            .ok_or_else(|| PcsError::Witness("digit carrier out of bounds".into()))?;
        if self.encoding == Encoding::Packed {
            out.copy_from_slice(&self.words[first..end]);
        } else {
            for (i, slot) in (first..end).zip(out) {
                let digits = (self.words[i / 4] >> (32 * (i % 4))) as u32;
                *slot = digits.to_le_bytes().into_iter().enumerate().fold(0, |bits, (j, byte)| {
                    bits | (u128::from(SELECTOR_PAIRS[byte as usize]) << (32 * j))
                });
            }
        }
        Ok(())
    }
}

impl Digits<'_> {
    /// From the digit indices alone, evaluate the claimed multilinear
    /// polynomial. This deliberately does not call the carrier generator.
    fn evaluate(&self, point: &[K]) -> K {
        let selector_bits = if self.encoding == Encoding::OneHot {
            4
        } else {
            2
        };
        let (selector, row) = point.split_at(selector_bits);
        let weights = eq_table(selector);
        let by_digit: [K; 16] = std::array::from_fn(|digit| {
            if self.encoding == Encoding::OneHot {
                weights[digit]
            } else {
                (0..4)
                    .filter(|b| digit >> b & 1 != 0)
                    .fold(zero(), |value, b| value + weights[b])
            }
        });
        // Split the digit's row coordinate to keep the evaluator's storage bounded.
        let low = row.len().min(10);
        let prefix: Vec<[K; 16]> = eq_table(&row[..low])
            .into_iter()
            .map(|w| by_digit.map(|v| w * v))
            .collect();
        let high = eq_table(&row[low..]);
        let chunk = 1usize << (low - 5);
        self.words
            .par_chunks_exact(chunk)
            .zip(high.par_iter())
            .map(|(words, &scale)| {
                let mut partial = zero();
                for (&word, weights) in words.iter().zip(prefix.chunks_exact(32)) {
                    for (j, w) in weights.iter().enumerate() {
                        partial += w[((word >> (4 * j)) & 15) as usize];
                    }
                }
                partial * scale
            })
            .reduce(zero, |a, b| a + b)
    }
}

fn run<B: Pcs>(guest: &Path, fixture: &Path, encoding: Encoding, reps: usize) -> Result<()> {
    let (words, original) = {
        let mut parts = guest_parts::<B>(guest, Some(fixture))?;
        let log_carriers = parts
            .slots
            .pcs
            .slot(TRACE)
            .ok_or("guest lacks trace")?
            .log_carriers;
        let mut words = parts.take_g();
        let original = words.len();
        words.resize(1usize << log_carriers, 0);
        (words, original)
    };
    let digits = Digits {
        words: &words,
        encoding,
    };
    let log = digits.len().ilog2();
    let params = B::params(&Layout::trace(log))?;
    let scratch = std::env::temp_dir();
    let env = KeyEnv { scratch: &scratch };
    let (pk, vk) = (
        B::prover_key(&params, &env)?,
        B::verifier_key(&params, &env)?,
    );
    let encoding_name = if encoding == Encoding::OneHot {
        "one-hot"
    } else {
        "packed"
    };
    let statement = format!("magnetar/radix16-pcs/{}/{encoding_name}/{log}", B::ID);
    let coefficient_bytes = 16 * digits.len();
    let codeword_bytes = match B::ID {
        magnetar::pcs::BackendId::Ligerito => {
            use magnetar::pcs::flock::params::{ProfileKind, SlotRow};
            16 * SlotRow::new(ProfileKind::Fast, log)?
                .pcs
                .codeword_len_f128()
        }
        magnetar::pcs::BackendId::BinaryWhir => {
            use magnetar::pcs::hash::whir::{Quarter, WhirProfile};
            coefficient_bytes << Quarter::PROFILE.log_inv_rate
        }
        _ => return Err("the diagnostic supports only Flock Fast and WHIR".into()),
    };
    println!("encoding={encoding_name} original_words={original} index_bytes={} index_capacity_bytes={} digits={} carriers={} coefficient_bytes={coefficient_bytes} l0_codeword_bytes={codeword_bytes}",
        16 * words.len(), 16 * words.capacity(), 32 * words.len(), digits.len());
    if reps == 0 {
        let mut zero_words = 0;
        let mut singleton_words = 0;
        let mut repeated_quartets = 0;
        let mut sparse_quartets = 0;
        for group in words.chunks_exact(4) {
            zero_words += group.iter().filter(|&&x| x == 0).count();
            singleton_words += group.iter().filter(|&&x| x.is_power_of_two()).count();
            repeated_quartets += usize::from(group[1..].iter().all(|&x| x == group[0]));
            sparse_quartets += usize::from(group.iter().map(|x| x.count_ones()).sum::<u32>() <= 32);
        }
        println!("zero_words={zero_words} singleton_words={singleton_words} repeated_quartets={repeated_quartets} sparse_quartets={sparse_quartets}");
        return Ok(());
    }
    workers::install("radix16_pcs", || -> Result<()> {
        for rep in 0..reps {
            let mut start_open = None;
            let start = Instant::now();
            let mut commitment_ms = 0.0;
            let mut evaluated = None;
            let (proof, _, _) = seam::prove_slots::<B>(
                &pk,
                jt::prover(statement.as_bytes()),
                vec![SlotInput::new(TRACE, Carriers::Ranged(&digits))],
                vec![],
                |p, preparations| {
                    commitment_ms = start.elapsed().as_secs_f64() * 1e3;
                    let point = p.challenges(log as usize + 7);
                    let value = digits.evaluate(&point);
                    evaluated = Some(value);
                    p.send(&[value]);
                    start_open = Some(Instant::now());
                    for job in preparations {
                        job();
                    }
                    Ok(seam::PiopOutput {
                        claims: vec![BitClaim {
                            slot: TRACE,
                            point,
                            value,
                        }],
                        carriers: vec![(TRACE, Carriers::Ranged(&digits))],
                    })
                },
            )?;
            let open_ms = start_open.ok_or("missing opening")?.elapsed().as_secs_f64() * 1e3;
            let start_verify = Instant::now();
            let (claims, _) = seam::verify_slots::<B>(
                &vk,
                jt::verifier(statement.as_bytes(), &proof),
                vec![],
                |v| {
                    let point = v.challenges(log as usize + 7);
                    let value = v.recv(1).map_err(|e| format!("{e:?}"))?[0];
                    Ok(vec![BitClaim {
                        slot: TRACE,
                        point,
                        value,
                    }])
                },
            )?;
            let verify_ms = start_verify.elapsed().as_secs_f64() * 1e3;
            if Some(claims[0].value) != evaluated {
                return Err("verified a different evaluation".into());
            }
            println!("rep={rep} commit_ms={commitment_ms:.3} open_ms={open_ms:.3} verify_ms={verify_ms:.3} bytes={}", proof.len());
        }
        Ok(())
    })
}

fn main() -> Result<()> {
    let args: Vec<_> = std::env::args().collect();
    let args = &args[1..];
    let full_guest = args.first().is_some_and(|arg| arg == "--zkvm");
    let [guest, fixture, backend, encoding, reps, rest @ ..] = &args[usize::from(full_guest)..]
    else {
        return Err(
            "usage: radix16_pcs [--zkvm] GUEST FIXTURE BACKEND ENCODING REPS [--verify-reps N]"
                .into(),
        );
    };
    let verify_reps = match rest {
        [] => 0,
        [flag, n] if full_guest && flag == "--verify-reps" => n.parse()?,
        _ => return Err("unexpected trailing arguments".into()),
    };
    let (guest, fixture, reps) = (Path::new(guest), Path::new(fixture), reps.parse()?);
    let mode = match encoding.as_str() {
        "pc-one-hot" if full_guest => zkvm::Mode::Pc,
        "one-hot" => zkvm::Mode::Digits(Encoding::OneHot),
        "packed" => zkvm::Mode::Digits(Encoding::Packed),
        _ => return Err("unknown encoding for this diagnostic".into()),
    };
    if full_guest {
        return match backend.as_str() {
            "flock-fast" => zkvm::run::<FlockFast>(guest, fixture, mode, reps, verify_reps),
            "flock-slim" => zkvm::run::<magnetar::pcs::flock::FlockSlim>(
                guest,
                fixture,
                mode,
                reps,
                verify_reps,
            ),
            "whir" => zkvm::run::<DefaultHash>(guest, fixture, mode, reps, verify_reps),
            _ => Err("unknown guest backend".into()),
        };
    }
    let zkvm::Mode::Digits(encoding) = mode else {
        return Err("PC encoding requires --zkvm".into());
    };
    match backend.as_str() {
        "flock-fast" => run::<FlockFast>(guest, fixture, encoding, reps),
        "whir" => run::<DefaultHash>(guest, fixture, encoding, reps),
        _ => Err("unknown backend".into()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bit_and_digit_claims_match_independent_dense_mles() {
        let words = [0, 0xff01_08be_2345_69ac, u128::MAX, 0];
        for encoding in [Encoding::Packed, Encoding::OneHot] {
            let digits = Digits {
                words: &words,
                encoding,
            };
            let mut carriers = vec![0; digits.len()];
            for (i, word) in carriers.iter_mut().enumerate() {
                digits.read(i, std::slice::from_mut(word)).unwrap();
            }
            if encoding == Encoding::OneHot {
                for (i, &word) in carriers.iter().enumerate() {
                    for j in 0..8 {
                        let digit = (words[i / 4] >> (32 * (i % 4) + 4 * j)) & 15;
                        assert_eq!((word >> (16 * j)) & 0xffff, 1 << digit);
                    }
                }
            }
            let point: Vec<_> = (0..digits.len().ilog2() + 7)
                .map(|i| K::from_raw(13u128.rotate_left(9 * i)))
                .collect();
            let dense = eq_table(&point)
                .iter()
                .enumerate()
                .filter(|(i, _)| carriers[i / 128] >> (i % 128) & 1 != 0)
                .fold(zero(), |acc, (_, &weight)| acc + weight);
            assert_eq!(digits.evaluate(&point), dense);
        }
    }
}
