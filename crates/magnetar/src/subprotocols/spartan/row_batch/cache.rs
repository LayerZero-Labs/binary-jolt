//! Each four-cycle record holds four field columns and four packed guard
//! masks. Expand the guard masks during the first cycle binding. Each subsequent pair of cycles
//! needs ten field entries and fits in the original seventeen-entry record.
use super::*;
use crate::subprotocols::sumcheck::{eq_pass_tail, PassTail, ProductBatch, ProductInst};

pub(super) fn bind_first<P: ProverTr>(
    tr: &mut P,
    g: &mut GruenClaim,
    tu: &[K],
    weights: &[K],
    c: &Circuit,
    tail: &Range<usize>,
    fill: impl Fn(usize, &mut [u128]) + Sync,
) -> Result<(ProductBatch, K)> {
    let n = tu.len();
    let groups = (1usize << n) / 4;
    let packed = ByteTables::new(&weights[..c.f128.len()]);
    let unpack = |raw: &[u128], i: usize| -> [K; 5] {
        let x = &raw[4 * i..];
        let guard = (raw[16] >> (32 * i)) as u32;
        [
            K::from_raw(x[0]),
            K::from_raw(x[1]),
            packed.sum_bits(&[guard as u64]),
            K::from_raw(x[2]),
            K::from_raw(x[3]),
        ]
    };
    let product = |a: [K; 5], b: [K; 5]| -> [K; 2] {
        [
            a[0] * a[1] + a[2] * a[3] + a[4],
            (a[0] + b[0]) * (a[1] + b[1]) + (a[2] + b[2]) * (a[3] + b[3]),
        ]
    };
    let mut constant = [0u128; 17];
    if !tail.is_empty() {
        fill(64 * tail.start, &mut constant);
    }
    let constant = unpack(&constant, 0);
    let [p, q] = product(constant, constant);
    let tail_vals = [p, q, p, q];
    let tail_info = PassTail {
        pairs: 16 * tail.start..16 * tail.end,
        vals: &tail_vals,
    };
    let mut data = crate::runtime::pool::take(17 * groups);
    let (q, skip) = eq_pass_tail(
        &[&tu[2..]],
        4,
        groups,
        &mut data,
        17,
        Some(tail_info),
        |j, raw, out| {
            fill(4 * j, raw);
            for (group, v) in raw.chunks_exact(17).zip(out.chunks_exact_mut(4)) {
                v[..2].copy_from_slice(&product(unpack(group, 0), unpack(group, 1)));
                v[2..].copy_from_slice(&product(unpack(group, 2), unpack(group, 3)));
            }
        },
    );
    let first = [0, 1].map(|i| q[i] + tu[1] * (q[i] + q[i + 2]));
    let r = g.send_factored(tr, tu[0], first[0], first[1], G_CYCLE)?;
    let m = Mul::new(r);
    let bind = |src: &[u128]| {
        let mut out = [0u128; 10];
        for (k, dst) in out.chunks_exact_mut(5).enumerate() {
            let a = unpack(src, 2 * k);
            let b = unpack(src, 2 * k + 1);
            for i in 0..5 {
                dst[i] = m.fold(V::of(a[i]), V::of(b[i])).get().to_raw();
            }
        }
        out
    };
    // Compact forward. Each parallel wave's writes stop before any of its reads.
    let mut start = groups.min(256);
    for j in 0..start {
        if !skip.contains(&j) {
            let out = bind(&data[17 * j..17 * j + 17]);
            data[10 * j..10 * j + 10].copy_from_slice(&out);
        }
    }
    while start < groups {
        let end = groups.min(17 * start / 10);
        let (dst, src) = data.split_at_mut(17 * start);
        dst[10 * start..10 * end]
            .par_chunks_mut(10 * 256)
            .zip(src[..17 * (end - start)].par_chunks(17 * 256))
            .enumerate()
            .for_each(|(block, (dst, src))| {
                let j0 = start + 256 * block;
                for (i, (out, group)) in dst
                    .chunks_exact_mut(10)
                    .zip(src.chunks_exact(17))
                    .enumerate()
                {
                    if !skip.contains(&(j0 + i)) {
                        out.copy_from_slice(&bind(group));
                    }
                }
            });
        start = end;
    }
    let inst = ProductInst {
        tau: tu.to_vec(),
        coef: one(),
        claim: g.claim,
        pi: g.pi,
        prods: vec![(0, 1), (2, 3)],
        lin: vec![4],
    };
    Ok((
        ProductBatch::from_evaluated(
            5,
            data,
            inst,
            1,
            2 * skip.start..2 * skip.end,
            constant.map(|x| x.to_raw()).to_vec(),
        ),
        r,
    ))
}
