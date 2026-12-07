use super::*;

#[test]
fn singleton_rounds_match_dense_pairs() {
    let u: [K; 64] = std::array::from_fn(|i| K::from_raw((i as u128 + 11).pow(9)));
    for pos in 0..64 {
        let mut data = u;
        let h = K::from_raw(0x16619);
        let mut hs = vec![zero(); 64];
        hs[pos] = h;
        let mut us = u.to_vec();
        for k in 0..5 {
            let r = K::from_raw((17 + k as u128).pow(11));
            let n = hs.len();
            let mass = if k == 0 { h } else { data[n] };
            let msg = fold_singleton(&mut data[..n], pos >> k, mass, r);
            let fold = |v: &[K]| {
                v.chunks_exact(2)
                    .map(|p| p[0] + r * (p[0] + p[1]))
                    .collect::<Vec<_>>()
            };
            hs = fold(&hs);
            us = fold(&us);
            assert_eq!(msg, pair_msg(&hs, &us, n / 2));
            assert_eq!(data[n / 2], hs[pos >> (k + 1)]);
            assert_eq!(data[..n / 2], us);
        }
    }
}

#[test]
fn repeated_masks_match_direct_source_reads() {
    use crate::zkvm::witness::PlaneBatch;
    let width = 512;
    let blocks = [(0, 64), (100, 64), (400, 16)];
    for varying in [0usize, 80, 200] {
        let mut chunks = vec![u64::MAX; 64 * width];
        for (w, col) in chunks.chunks_exact_mut(width).enumerate() {
            for &(base, len) in &blocks {
                for i in base..base + len {
                    col[i] = if i < varying {
                        (i as u64 + 1).wrapping_pow(7).rotate_left(w as u32)
                    } else {
                        0x1100_1001_0010_0001u64.rotate_left((i % 3) as u32)
                    };
                }
            }
        }
        let batch = PlaneBatch::from_rows(&chunks, width, true);
        let planes = Planes::from_batches(vec![batch], 64);
        assert_eq!(planes.slot(400), planes.slot(403));
        let cols: Vec<_> = blocks
            .iter()
            .flat_map(|&(base, len)| base..base + len)
            .collect();
        let weights: Vec<Vec<K>> = (0..5)
            .map(|p| {
                cols.iter()
                    .map(|&i| K::from_raw((1 + p + i as u128).pow(8)))
                    .collect()
            })
            .collect();
        let gen = UGen::new(&planes, &blocks, &weights);
        assert_eq!(gen.lanes < cols.len().div_ceil(64), varying < 200);
        let eq = eq_table(&(1..=6).map(|i| K::from_raw(17 + i * i)).collect::<Vec<_>>());
        let table = ByteTables::new(&eq);
        let fixed = gen.folded_fixed(&eq);
        for w in [0, 12, 63] {
            let mut expected = vec![zero(); weights.len()];
            gen.chunk(w, |p, t, value| {
                let reference = cols
                    .iter()
                    .zip(&weights[p])
                    .filter(|(&z, _)| chunks[w * width + z] >> t & 1 != 0)
                    .fold(zero(), |a, (_, v)| a + *v);
                assert_eq!(value, reference);
                expected[p] += reference * eq[t];
            });
            let mut sums = vec![crate::field::simd::Wide::zero(); weights.len()];
            gen.folded_chunk(w, &table, &fixed, &mut sums);
            assert_eq!(
                sums.into_iter().map(|s| s.get()).collect::<Vec<_>>(),
                expected
            );
        }
    }
}

#[test]
fn delayed_blocks_give_the_dense_transcript() {
    let n = 9;
    let cycles = 1 << n;
    let planes = Planes::dense(
        8,
        cycles / 64,
        (0..64u64)
            .map(|i| (i + 5).wrapping_pow(19).rotate_left(i as u32))
            .collect(),
    );
    let blocks = [(0, 3), (5, 2)];
    let taus = [
        [0, 127, 130, 130, 146, 228, 269, 330],
        [258, 80, 138, 135, 191, 193, 256, 258],
    ];
    let views: Vec<_> = taus.iter().map(|tau| RowView::new(tau)).collect();
    let r0 = [K::from_raw(17), K::from_raw(99), K::from_raw(123)];
    let r1 = [K::from_raw(999), K::from_raw(5), K::from_raw(333)];
    let points = [(0, r0.as_slice()), (1, r1.as_slice()), (0, r1.as_slice())];
    let weights: Vec<Vec<K>> = (0..points.len())
        .map(|p| {
            (1..=5u128)
                .map(|i| K::from_raw((17 * p as u128 + i).pow(9)))
                .collect()
        })
        .collect();
    let ru: Vec<_> = (0..n)
        .map(|i| K::from_raw((3 + i as u128).pow(11)))
        .collect();
    let gamma = K::from_raw(78101);
    let mut pairs = Vec::new();
    for ((table, point), weights) in points.iter().zip(&weights) {
        let mut h = vec![zero(); cycles];
        for (&t, w) in taus[*table].iter().zip(eq_table(point)) {
            h[t as usize] += w;
        }
        let cols = [0, 1, 2, 5, 6];
        let u = (0..cycles)
            .map(|t| {
                cols.iter()
                    .zip(weights)
                    .filter(|(&c, _)| planes.word(c, t / 64) >> (t & 63) & 1 != 0)
                    .fold(zero(), |a, (_, w)| a + *w)
            })
            .collect::<Vec<_>>();
        pairs.push((h, u));
    }
    let mut h = vec![zero(); cycles];
    for &t in taus.iter().flatten() {
        h[t as usize] += one();
    }
    pairs.push((h, eq_table(&ru).iter().map(|&u| gamma * u).collect()));
    let claim = pairs
        .iter()
        .flat_map(|(h, u)| h.iter().zip(u))
        .fold(zero(), |s, (&h, &u)| s + h * u);
    let mut dense = jt::prover(b"delayed router");
    let (point, expected, _) = product_rounds(&mut dense, pairs, claim, n, 0);
    let mut delayed = jt::prover(b"delayed router");
    assert_eq!(
        t_phase_sorted(
            &mut delayed,
            &planes,
            &blocks,
            &weights,
            &points,
            (gamma, &ru),
            &views,
            n,
            claim,
            0
        ),
        (point, expected)
    );
    assert_eq!(dense.narg(), delayed.narg());
}

#[test]
fn indexed_coverage_matches_dense_on_overlaps_and_gaps() {
    let tau = [0, 0, 11, 27, 40, 63, 65, 123, 199];
    let other: Vec<_> = (0..64).chain([65, 65, 197]).collect();
    let views = [RowView::new(&tau), RowView::new(&other)];
    let ru: Vec<_> = (2..10u128).map(|i| K::from_raw(i.pow(13))).collect();
    let rho: Vec<_> = (11..16u128).map(|i| K::from_raw(i.pow(14))).collect();
    for k in 0..=5 {
        let cov = CovRound::new(K::from_raw(193), &ru, &rho[..k]);
        for w in 0..4 {
            let rows: Vec<_> = views.iter().map(|v| rows_of(&v.tau, 64 * w, 64)).collect();
            let n = 64 >> k;
            let mut hs = vec![zero(); n];
            cov.h(&views, &rows, &mut hs);
            let eq = cov_eq(K::from_raw(193), &ru, &rho[..k]);
            let us: Vec<_> = (0..n).map(|i| eq.at(n * w + i)).collect();
            assert_eq!(cov.msg(&views, &rows, w), pair_msg(&hs, &us, n));
        }
    }
}
