//! Full-state Keccak-f table. A CPU pointer selects a read-only 8 KiB entry.
//! Words 0..25 are its input, 32..57 its output, and 64..639 its internal states.
use super::{circuit::*, inner::fold_blocks, outer, Packing, State};
use crate::field::eq::{eq_table, ByteTables};
use crate::protocol::*;
use crate::subprotocols::sumcheck::dense_product_rounds;

pub const ENTRY_BYTES: usize = WORDS * 8;

fn offset(r: usize) -> usize {
    match r {
        0 => 0,
        24 => 32,
        _ => 64 + 25 * (r - 1),
    }
}

/// Materialize the entire permutation once for a unique input.
pub fn entry(input: State) -> ([u8; ENTRY_BYTES], State) {
    let mut bytes = [0; ENTRY_BYTES];
    let mut state = input;
    for r in 0..=24 {
        for (k, lane) in state.iter().enumerate() {
            let start = 8 * (offset(r) + k);
            bytes[start..start + 8].copy_from_slice(&lane.to_le_bytes());
        }
        if let Some(&rc) = RC.get(r) {
            state = round(&linear(&state), rc);
        }
    }
    (bytes, state)
}

fn packing(log: usize) -> Packing {
    Packing {
        copies: 1,
        copy_bits: 0,
        tiles_log: log,
        tile_words: WORDS,
        used_words: WORDS,
    }
}

fn word(entry: &[u128], i: usize) -> u64 {
    (entry[i / 2] >> (64 * (i % 2))) as u64
}

// The transpose of the affine map from all 25 committed states to A, B and C.
// r.lane is the skip polynomial's interpolation functional, not a Boolean MLE point.
fn wiring(r: &outer::RowWeights, rho: &[K], offset: fn(usize) -> usize) -> (Vec<K>, K) {
    let weights = eq_table(&r.suffix[..10]);
    let bit = &r.lane;
    let bits = ByteTables::new(bit);
    let mut map = vec![zero(); WORDS * 64];
    let mut constant = zero();
    for (round, rc) in RC.into_iter().enumerate() {
        let row = &weights[25 * round..25 * (round + 1)];
        let mut pre = [zero(); 25];
        for (j, &e) in row.iter().enumerate() {
            constant += rho[0] * e;
            pre[neighbor(j, 1)] += rho[0] * e;
            pre[neighbor(j, 2)] += rho[1] * e;
            pre[j] += rho[2] * e;
            let at = 64 * (offset(round + 1) + j);
            for z in 0..64 {
                map[at + z] += rho[2] * e * bit[z];
            }
        }
        constant += rho[2] * row[0] * bits.sum_bits(&[rc]);
        let theta: [[K; 64]; 25] = std::array::from_fn(|j| {
            std::array::from_fn(|z| pre[PI[j]] * bit[(z + RHO[j] as usize) % 64])
        });
        let parity: [[K; 64]; 5] = std::array::from_fn(|x| {
            std::array::from_fn(|z| (0..5).fold(zero(), |v, y| v + theta[x + 5 * y][z]))
        });
        for j in 0..25 {
            let at = 64 * (offset(round) + j);
            for z in 0..64 {
                map[at + z] +=
                    theta[j][z] + parity[(j + 1) % 5][z] + parity[(j + 4) % 5][(z + 1) % 64];
            }
        }
    }
    (map, constant)
}

fn dot(a: &[K], b: &[K]) -> K {
    a.iter().zip(b).fold(zero(), |v, (&a, &b)| v + a * b)
}

/// Each pass reads the committed round states for one permutation into worker-local storage.
pub(super) struct ChiRows<'a> {
    pub parts: [&'a [u128]; 3],
    pub blocks: usize,
}

impl ChiRows<'_> {
    pub fn fill(&self, i: usize, rows: &mut [[u64; 2]], check: bool) -> Result<()> {
        let slices: [&[u128]; 3] = std::array::from_fn(|j| {
            let n = WIDTHS[j] / 2;
            &self.parts[j][i * n..(i + 1) * n]
        });
        let state = |r, k| {
            let at = compact_offset(r) + k;
            match at {
                0..512 => word(slices[0], at),
                512..576 => word(slices[1], at - 512),
                _ => word(slices[2], at - 576),
            }
        };
        for (r, rc) in RC.into_iter().enumerate() {
            let b = linear(&std::array::from_fn(|k| state(r, k)));
            if check && round(&b, rc) != std::array::from_fn(|k| state(r + 1, k)) {
                return Err(Error::Witness("invalid Keccak permutation table"));
            }
            for j in 0..25 {
                rows[r * 25 + j] = [!b[neighbor(j, 1)], b[neighbor(j, 2)]];
            }
        }
        Ok(())
    }

    pub fn block(&self, i: usize) -> [[u64; 2]; SLACK_CHECKS] {
        let mut block = [[0; 2]; SLACK_CHECKS];
        self.fill(i, &mut block, false).expect("rounds checked during the skip message");
        block
    }
}

// The virtual 1024-word row contains 575 intermediate words, one pad,
// then the two guest-visible 32-word banks at offsets 576 and 608.
// Its three aligned subcubes open independently in the same trace slot.
fn compact_offset(r: usize) -> usize {
    match r {
        0 => 576,
        24 => 608,
        _ => 25 * (r - 1),
    }
}
const WIDTHS: [usize; 3] = [512, 64, 64];
fn compact_openings(y: &[K], batch: &[K], values: [K; 3]) -> ([(Vec<K>, K); 3], K) {
    let starts = [0, 512, 576];
    let mut whole = zero();
    let claims = std::array::from_fn(|i| {
        let bits = 6 + WIDTHS[i].ilog2() as usize;
        whole += crate::field::eq::eq_at(&y[bits..], starts[i] / WIDTHS[i]) * values[i];
        ([&y[..bits], batch].concat(), values[i])
    });
    (claims, whole)
}
pub(crate) fn prove_compact(
    tr: &mut impl ProverTr,
    parts: [&[u128]; 3],
    log: usize,
) -> Result<[(Vec<K>, K); 3]> {
    let p = packing(log);
    let rows = ChiRows { parts, blocks: 1 << log };
    let timer = crate::runtime::measure::scope("module.keccak_outer", None);
    let (r, v) = outer::prove(tr, rows, p)?;
    drop(timer);
    let _timer = crate::runtime::measure::scope("module.keccak_inner", None);
    tr.grind(0);
    let rho = tr.challenges(3);
    let (matrix, constant) = wiring(&r, &rho, compact_offset);
    let batch = &r.suffix[10..];
    let folded: [Vec<K>; 3] = std::array::from_fn(|i| {
        fold_blocks(
            parts[i],
            batch,
            Packing {
                tile_words: WIDTHS[i],
                used_words: WIDTHS[i],
                ..p
            },
        )
    });
    let mut z = folded.concat();
    z.resize(1 << LOCAL_BITS, zero());
    let (y, _, _, _) = dense_product_rounds(tr, matrix, z, dot(&rho, &v) + constant, LOCAL_BITS, 1);
    let values = std::array::from_fn(|i| mle(&folded[i], &y[..folded[i].len().ilog2() as usize]));
    tr.send(&values);
    Ok(compact_openings(&y, batch, values).0)
}
pub(crate) fn verify_compact(tr: &mut impl VerifierTr, log: usize) -> Result<[(Vec<K>, K); 3]> {
    let (r, v) = outer::verify(tr, log)?;
    tr.check_grind(0)?;
    let rho = tr.challenges(3);
    let (matrix, constant) = wiring(&r, &rho, compact_offset);
    let (y, terminal) = verify_rounds(tr, dot(&rho, &v) + constant, LOCAL_BITS, 2, 1)?;
    let (claims, value) = compact_openings(&y, &r.suffix[10..], tr.recv(3)?.try_into().unwrap());
    if terminal != dot(&matrix, &eq_table(&y)) * value {
        return Err(Error::Reject("Keccak compact inner sumcheck"));
    }
    Ok(claims)
}
