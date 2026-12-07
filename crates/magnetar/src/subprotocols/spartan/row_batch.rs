//! A common row challenge and a random mixture of the two residual polynomials.
//! Both families are zero padded to the same row domain.
use super::*;
use crate::field::eq::{eq_table_par, ByteTables};
use crate::field::simd::{Mul, Wide, V};
use crate::runtime::measure::span;
use crate::subprotocols::sumcheck::tail::{hole_blocks, hole_mass};
use rayon::prelude::*;
mod cache;
mod skip;
const LOCAL: usize = 5;

// Only symmetric cross products survive evaluation against equal A and B row weights.
fn binary_upper(
    c: &Circuit,
    planes: &Planes,
    tu: &[K],
    low: &[K],
    tail: &Range<usize>,
    diag: &[K],
) -> Vec<Vec<K>> {
    let cols: Vec<_> =
        c.f2.iter()
            .flat_map(|r| r[..2].iter().flatten().copied())
            .collect();
    let plan = planes.plan(&cols);
    let weights = eq_table(low);
    let tabs = ByteTables::new(&weights);
    let tiles = diag.len();
    let pairs: Vec<_> = (0..tiles)
        .flat_map(|i| (i + 1..tiles).map(move |j| (i, j)))
        .collect();
    let split = tu.len().min(12);
    let lo = eq_table(&tu[..split]);
    let hi = eq_table_par(&tu[split..]);
    let per = lo.len() / 64;
    let hole = hole_blocks(hi.len(), per, tail);
    let eval = |w, buf: &mut crate::zkvm::witness::ChunkBuf, acc: &mut [Wide], constant: bool| {
        let cw = planes.chunk_plan(w, plan.as_ref(), buf);
        let s = [0, 1].map(|side| {
            let mut v = [0; kernels::MAX_ROWS];
            kernels::row_words(&c.f2, side, cw, &mut v);
            kernels::row_vectors(&v, c.f2.len())
        });
        let width = 1 << low.len();
        let mask = u128::MAX >> (128 - width);
        for t in 0..if constant { 1 } else { 64 } {
            let bits = |s: [u64; 2]| s[0] as u128 | (s[1] as u128) << 64;
            let (a, b) = (bits(s[0][t]), bits(s[1][t]));
            let e = if constant {
                one()
            } else {
                lo[(64 * w + t) & (lo.len() - 1)]
            };
            for (sum, &(i, j)) in acc.iter_mut().zip(&pairs) {
                let x = (((a >> (width * i)) ^ (a >> (width * j))) & mask) as u64;
                let y = (((b >> (width * i)) ^ (b >> (width * j))) & mask) as u64;
                if x == 0 || y == 0 {
                    continue;
                }
                sum.madd(
                    &Mul::new(e),
                    V::of(tabs.sum_bits(&[x]) * tabs.sum_bits(&[y])),
                );
            }
        }
    };
    let mut products = hi
        .par_iter()
        .enumerate()
        .filter(|(h, _)| !hole.contains(h))
        .map(|(h, &eh)| {
            let mut acc = vec![Wide::zero(); pairs.len()];
            let mut buf = planes.buf();
            for w in h * per..(h + 1) * per {
                eval(w, &mut buf, &mut acc, false);
            }
            acc.into_iter().map(|v| eh * v.get()).collect::<Vec<_>>()
        })
        .reduce(
            || vec![zero(); pairs.len()],
            |mut a, b| {
                for (x, y) in a.iter_mut().zip(b) {
                    *x += y;
                }
                a
            },
        );
    if !hole.is_empty() {
        let mut acc = vec![Wide::zero(); pairs.len()];
        eval(tail.start, &mut planes.buf(), &mut acc, true);
        let mass = hole_mass(&hi, hole);
        for (x, v) in products.iter_mut().zip(acc) {
            *x += mass * v.get();
        }
    }
    let mut m = vec![vec![zero(); tiles]; tiles];
    for (i, &d) in diag.iter().enumerate() {
        m[i][i] = d;
    }
    for ((i, j), p) in pairs.into_iter().zip(products) {
        m[i][j] = p + diag[i] + diag[j];
    }
    m
}
pub(crate) fn prove<P: ProverTr>(
    tr: &mut P,
    c: &Circuit,
    planes: &Planes,
    n: usize,
) -> Result<Vec<Claim>> {
    assert!(n >= 8 && planes.words * 64 == 1usize << n);
    assert!(c.f2.len() <= kernels::MAX_ROWS && c.f128.len() <= 32);
    let h = f2_row_vars(c).max(f128_row_vars(c));
    assert!(h >= LOCAL);
    tr.grind(grind_bits((n + h - 1) as u64));
    let tau = tr.challenges(n + h - 1);
    let tu = &tau[..n];
    let high = &tau[n..n + h - 2];
    let lambda = tau[n + h - 2];
    let tail = planes.tail_chunks();
    let packed = F128Rows::new(c);
    let row_timer = span("row_batch.rows");
    let timer = span("row_batch.local_moments");
    let grid = Grid::new(h);
    let (mut q, m, l) = f128_rows::row_moments(c, &packed, planes, tu, &grid, LOCAL, &tail);
    drop(timer);
    // At a Boolean row the honest residual vanishes. Keep its A*B value
    // separately as the linear C moment. Infinity coordinates contain only
    // the product, since C has degree one in each row coordinate.
    let lin: Vec<_> = grid.binary[..c.f2.len()]
        .iter()
        .map(|&i| std::mem::replace(&mut q[i], zero()))
        .collect();
    let quotient = skip::samples(&grid, &q, &m, &l, high, lambda);
    tr.send(&quotient);
    tr.grind(skip::GRIND);
    let x = tr.challenge();
    let mut row = skip::coordinates(x).to_vec();
    let mut g = GruenClaim {
        claim: skip::claim(&quotient, x),
        pi: one(),
    };
    for k in 2..LOCAL {
        let (a, b) = small_round(&q, &row, &high[k - 1..]);
        let (p, v) = f128_round_msg(&m, &l, &high[k - 1..], &row);
        row.push(g.send_factored(tr, high[k - 2], lambda * a + p, lambda * b + v, G_ROW)?);
    }
    let weights = eq_table(&row);
    let width = weights.len();
    let tiles = c.f2.len().div_ceil(width);
    let linear: Vec<_> = lin
        .chunks(width)
        .map(|block| {
            block
                .iter()
                .zip(&weights)
                .fold(zero(), |s, (&x, &w)| s + x * w)
        })
        .collect();
    let w3 = kernels::grid_weights(&row);
    let diag: Vec<_> = (0..tiles)
        .map(|t| {
            linear[t]
                + q[grid.binary[t * width]..]
                    .iter()
                    .zip(&w3)
                    .fold(zero(), |s, (&x, &w)| s + x * w)
        })
        .collect();
    let timer = span("row_batch.binary_cross");
    let upper = binary_upper(c, planes, tu, &row, &tail, &diag);
    drop(timer);
    for k in LOCAL..h {
        let (a, b) = f128_round_msg(&upper, &linear, &high[k - 1..], &row[LOCAL..]);
        let (p, v) = f128_round_msg(&m, &l, &high[k - 1..], &row);
        row.push(g.send_factored(tr, high[k - 2], lambda * a + p, lambda * b + v, G_ROW)?);
    }
    drop(row_timer);
    let timer = span("row_batch.bind");
    let weights = eq_table(&row);
    let fill = f128_rows::cycle_cache_fill(c, &packed, planes, &weights, lambda);
    let (mut batch, first) = cache::bind_first(tr, &mut g, tu, &weights, c, &tail, fill)?;
    drop(timer);
    let timer = span("row_batch.cycles");
    let mut ru = vec![first];
    ru.extend(batch.prove_factored(tr, G_CYCLE)?);
    drop(batch);
    drop(timer);
    // Reconstruct all six terminal values from the actual public matrices.
    // The five cycle columns contain only the mixed C value.
    let z = z_at(c, planes, &ru, &tail);
    let mut values = [zero(); 6];
    for (i, r) in c.f2.iter().enumerate() {
        for side in 0..3 {
            values[side] += weights[i] * r[side].iter().fold(zero(), |s, &y| s + z[y]);
        }
    }
    for (i, r) in c.f128.iter().enumerate() {
        for side in 0..3 {
            values[3 + side] += weights[i]
                * r[side]
                    .iter()
                    .fold(zero(), |s, &(y, v)| s + K::from_raw(v) * z[y]);
        }
    }
    tr.send(&values);
    tr.grind(0);
    let rho = tr.challenges(6);
    let claim = (0..6).fold(zero(), |s, i| s + rho[i] * values[i]);
    let (ry, ..) = dense_product_rounds(
        tr,
        inner_weights(c, &row, &row, &rho),
        z.clone(),
        claim,
        c.z_bits,
        G_INNER,
    );
    let blocks: Vec<_> = block_order(c)
        .into_iter()
        .map(|i| {
            let b = &c.blocks[i];
            (
                i,
                eq_table(&ry[..b.size.trailing_zeros() as usize])
                    .iter()
                    .zip(&z[b.base..])
                    .fold(zero(), |s, (&a, &v)| s + a * v),
            )
        })
        .collect();
    tr.send(&blocks.iter().map(|v| v.1).collect::<Vec<_>>());
    Ok(route_claims(c, &blocks, &ru, &ry))
}

pub(crate) fn verify<V: VerifierTr>(tr: &mut V, c: &Circuit, n: usize) -> Result<Vec<Claim>> {
    let h = f2_row_vars(c).max(f128_row_vars(c));
    tr.check_grind(grind_bits((n + h - 1) as u64))?;
    let tau = tr.challenges(n + h - 1);
    let lambda = tau[n + h - 2];
    let quotient = tr.recv(4)?;
    tr.check_grind(skip::GRIND)?;
    let x = tr.challenge();
    let mut row = skip::coordinates(x).to_vec();
    let mut g = GruenClaim {
        claim: skip::claim(&quotient, x),
        pi: one(),
    };
    let mut read = |point: &[K], grind| -> Result<Vec<K>> {
        let mut r = Vec::with_capacity(point.len());
        for &t in point {
            let q = tr.recv(2)?;
            tr.check_grind(grind)?;
            let x = tr.challenge();
            g.bind_factored(t, q[0], q[1], x)?;
            r.push(x);
        }
        Ok(r)
    };
    row.extend(read(&tau[n..n + h - 2], G_ROW)?);
    let ru = read(&tau[..n], G_CYCLE)?;
    let fin = g.claim;
    let v = tr.recv(6)?;
    let eq = eq_eval(&tau[n..n + h - 2], &row[2..]) * eq_eval(&tau[..n], &ru);
    if fin != eq * (lambda * (v[0] * v[1] + v[2]) + v[3] * v[4] + v[5]) {
        return Err(Error::Reject("batched row and cycle final claim"));
    }
    tr.check_grind(0)?;
    let rho = tr.challenges(6);
    let claim = (0..6).fold(zero(), |s, i| s + rho[i] * v[i]);
    let (ry, fin) = verify_rounds(tr, claim, c.z_bits, 2, G_INNER)?;
    let order = block_order(c);
    let blocks: Vec<_> = order.iter().copied().zip(tr.recv(order.len())?).collect();
    let mut z = zero();
    for &(i, val) in &blocks {
        let b = &c.blocks[i];
        let k = b.size.trailing_zeros() as usize;
        z += crate::field::eq::eq_at(&ry[k..], b.base >> k) * val;
        if b.kind == BlockKind::Const && val != one() {
            return Err(Error::Reject("batched row constant"));
        }
        if b.kind == BlockKind::Public {
            return Err(Error::Reject("unexpected public CPU block"));
        }
    }
    if fin != inner_weight_eval(c, &row, &row, &rho, &ry) * z {
        return Err(Error::Reject("batched row inner claim"));
    }
    Ok(route_claims(c, &blocks, &ru, &ry))
}

#[cfg(all(test, feature = "pcs-flock"))]
mod tests {
    use super::*;
    use crate::pcs::flock::FlockSlim;
    use crate::zkvm::prover::inputs::guest_parts;

    fn residual(a: [K; 6], lambda: K) -> K {
        lambda * (a[0] * a[1] + a[2]) + a[3] * a[4] + a[5]
    }

    fn infinity(a: [K; 6], b: [K; 6], lambda: K) -> K {
        lambda * (a[0] + b[0]) * (a[1] + b[1]) + (a[3] + b[3]) * (a[4] + b[4])
    }

    #[test]
    fn every_joint_round_matches_dense_field_arithmetic() {
        let guest = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../tests/fixtures/jolt-guests/fibonacci");
        let parts = guest_parts::<FlockSlim>(&guest, None).unwrap();
        let c = &parts.circuits.cpu;
        let planes = parts.cpu.planes();
        let n = parts.params.n;
        let h = f2_row_vars(c).max(f128_row_vars(c));
        let tag = b"joint-row-reference";
        let mut prover = jt::prover(tag);
        let claims = prove(&mut prover, c, &planes, n).unwrap();
        let proof = prover.narg();
        let mut verifier = jt::verifier(tag, proof);
        assert_eq!(verify(&mut verifier, c, n).unwrap(), claims);
        verifier.finish().unwrap();

        let mut tr = jt::verifier(tag, proof);
        tr.check_grind(grind_bits((n + h - 1) as u64)).unwrap();
        let tau = tr.challenges(n + h - 1);
        let lambda = tau[n + h - 2];
        let trace_weights = eq_table(&tau[..n]);
        let mut buf = planes.buf();
        let mut cycles = (0..1 << n)
            .map(|t| {
                let cw = planes.chunk_into(t / 64, &mut buf);
                let bit = |y: usize| (cw[y] >> (t % 64)) & 1;
                let mut rows = vec![[zero(); 6]; 1 << h];
                for (dst, r) in rows.iter_mut().zip(&c.f2) {
                    for side in 0..3 {
                        dst[side] = K::from_raw(r[side].iter().fold(0, |s, &y| s ^ bit(y)) as u128);
                    }
                }
                for (dst, r) in rows.iter_mut().zip(&c.f128) {
                    for side in 0..3 {
                        dst[3 + side] = K::from_raw(
                            r[side]
                                .iter()
                                .filter(|&&(y, _)| bit(y) != 0)
                                .fold(0, |s, &(_, v)| s ^ v),
                        );
                    }
                }
                rows
            })
            .collect::<Vec<_>>();
        let fold = |values: &mut Vec<[K; 6]>, r: K| {
            for i in 0..values.len() / 2 {
                let a = values[2 * i];
                let b = values[2 * i + 1];
                values[i] = std::array::from_fn(|k| a[k] + r * (a[k] + b[k]));
            }
            values.truncate(values.len() / 2);
        };
        let quotient = tr.recv(4).unwrap();
        tr.check_grind(skip::GRIND).unwrap();
        let x = tr.challenge();
        let high = eq_table(&tau[n..n + h - 2]);
        for rows in &mut cycles {
            for coord in skip::coordinates(x) {
                fold(rows, coord);
            }
        }
        let direct = cycles
            .iter()
            .zip(&trace_weights)
            .fold(zero(), |sum, (rows, &e)| {
                sum + e * rows
                    .iter()
                    .zip(&high)
                    .fold(zero(), |s, (&r, &w)| s + w * residual(r, lambda))
            });
        assert_eq!(skip::claim(&quotient, x), direct, "four-row skip");
        for k in 2..h {
            let ew = eq_table(&tau[n + k - 1..n + h - 2]);
            let mut q = [zero(); 2];
            for (&e, rows) in trace_weights.iter().zip(&cycles) {
                for (&w, pair) in ew.iter().zip(rows.chunks_exact(2)) {
                    q[0] += e * w * residual(pair[0], lambda);
                    q[1] += e * w * infinity(pair[0], pair[1], lambda);
                }
            }
            assert_eq!(tr.recv(2).unwrap(), q, "row round {k}");
            tr.check_grind(G_ROW).unwrap();
            let r = tr.challenge();
            for rows in &mut cycles {
                fold(rows, r);
            }
        }
        let mut table = cycles.into_iter().map(|row| row[0]).collect::<Vec<_>>();
        for k in 0..n {
            let ew = eq_table(&tau[k + 1..n]);
            let mut q = [zero(); 2];
            for (&w, pair) in ew.iter().zip(table.chunks_exact(2)) {
                q[0] += w * residual(pair[0], lambda);
                q[1] += w * infinity(pair[0], pair[1], lambda);
            }
            assert_eq!(tr.recv(2).unwrap(), q, "cycle round {k}");
            tr.check_grind(G_CYCLE).unwrap();
            fold(&mut table, tr.challenge());
        }
        assert_eq!(tr.recv(6).unwrap(), table[0]);
    }

    #[test]
    fn spartan_rejects_nonzero_public_trap_state() {
        let guest = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../tests/fixtures/jolt-guests/fibonacci");
        let parts = guest_parts::<FlockSlim>(&guest, None).unwrap();
        let c = &parts.circuits.cpu;
        let honest = parts.cpu.planes();
        let mut buf = honest.buf();
        let mut data = Vec::with_capacity(honest.z_cols * honest.words);
        for w in 0..honest.words {
            data.extend_from_slice(honest.chunk_into(w, &mut buf));
        }
        let base = Planes::dense(honest.z_cols, honest.words, data);
        let zero_blocks: Vec<_> = c.blocks.iter().filter(|b| b.kind == BlockKind::Zero).collect();
        assert_eq!(zero_blocks.len(), 4);
        for b in zero_blocks {
            assert!(b.poly.is_none());
            let mut changed = base.clone();
            *changed.dense_word_mut(b.base, 0) ^= 1;
            let mut p = jt::prover(b"public-trap-state");
            if prove(&mut p, c, &changed, parts.params.n).is_ok() {
                let mut v = jt::verifier(b"public-trap-state", p.narg());
                assert!(verify(&mut v, c, parts.params.n).is_err(), "{}", b.name);
            }
        }
    }

    #[test]
    fn both_actual_c_matrices_are_bound() {
        let guest = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../tests/fixtures/jolt-guests/fibonacci");
        let parts = guest_parts::<FlockSlim>(&guest, None).unwrap();
        let tag = b"joint-row-invalid-witness";
        for binary in [true, false] {
            let mut bad = parts.circuits.cpu.clone();
            if binary {
                bad.f2[0][2].push(bad.const_z);
            } else {
                bad.f128[0][2].push((bad.const_z, 1));
            }
            let mut p = jt::prover(tag);
            if prove(&mut p, &bad, &parts.cpu.planes(), parts.params.n).is_ok() {
                let mut v = jt::verifier(tag, p.narg());
                assert!(verify(&mut v, &bad, parts.params.n).is_err());
            }
        }
    }
}
