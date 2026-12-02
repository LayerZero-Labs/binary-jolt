//! The root layer with a general row weight (R6): a degree-3 sumcheck of W L R over the row variables.

use super::*;

/// (c0, c2, c3) of s(X) = W(X) L(X) R(X) on one pair, each factor linear: f(X) = f0 + X (f0 + f1).
#[inline]
fn cubic([w0, w1]: [K; 2], [l0, l1]: [K; 2], [r0, r1]: [K; 2]) -> [K; 3] {
    let (dw, dl, dr) = (w0 + w1, l0 + l1, r0 + r1);
    let dlr = dl * dr;
    [w0 * l0 * r0, w0 * dlr + dw * (l0 * dr + dl * r0), dw * dlr]
}

fn add3(a: [K; 3], b: [K; 3]) -> [K; 3] {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

/// Send the degree-3 round (c0, c2, c3; c1 from the claim: s(0) + s(1) = c1 + c2 + c3 in
/// characteristic 2), update the claim, return the challenge.
fn cubic_round<P: ProverTr>(tr: &mut P, claim: &mut K, [c0, c2, c3]: [K; 3]) -> K {
    let s = [c0, *claim + c2 + c3, c2, c3];
    let r = prove_round(tr, &s, G_ROUND);
    *claim = poly_eval(&s, r);
    r
}

/// Σ over the pairs (2i, 2i + 1) of (c0, c2, c3) of W(X) L(X) R(X) (`cubic`), from tables holding the
/// pairs consecutively; four pairs per ZMM product on x86-64.
fn cubic_sum(w: &[K], l: &[K], r: &[K]) -> [K; 3] {
    debug_assert!(w.len() == l.len() && l.len() == r.len() && w.len().is_multiple_of(2));
    #[cfg(all(target_arch = "x86_64", target_feature = "pclmulqdq", target_feature = "avx512f", target_feature = "vpclmulqdq"))]
    let (mut acc, done) = {
        use crate::simd::{mul4, Wide4, V4};
        let n8 = w.len() & !7;
        let pairs = |t: &[K], i: usize| -> (V4, V4) {
            // SAFETY: i + 8 <= n8 <= t.len(); K is a 16-byte u128 wrapper.
            let (x, y) = unsafe { (V4::load(t.as_ptr().add(i) as *const u128), V4::load(t.as_ptr().add(i + 4) as *const u128)) };
            (V4::evens(x, y), V4::odds(x, y))
        };
        let (mut a0, mut a2, mut a3) = (Wide4::zero(), Wide4::zero(), Wide4::zero());
        for i in (0..n8).step_by(8) {
            let ((w0, w1), (l0, l1), (r0, r1)) = (pairs(w, i), pairs(l, i), pairs(r, i));
            let (dw, dl, dr) = (w0.add(w1), l0.add(l1), r0.add(r1));
            let dlr = mul4(dl, dr);
            a0.madd2(w0, mul4(l0, r0));
            a2.madd2(w0, dlr);
            a2.madd2(dw, mul4(l0, dr).add(mul4(dl, r0)));
            a3.madd2(dw, dlr);
        }
        ([a0.sum().get(), a2.sum().get(), a3.sum().get()], n8)
    };
    #[cfg(not(all(target_arch = "x86_64", target_feature = "pclmulqdq", target_feature = "avx512f", target_feature = "vpclmulqdq")))]
    let (mut acc, done) = ([zero(); 3], 0);
    for i in (done..w.len()).step_by(2) {
        acc = add3(acc, cubic([w[i], w[i + 1]], [l[i], l[i + 1]], [r[i], r[i + 1]]));
    }
    acc
}

/// Bind three tables at r into `dst` (dst[t][i] = src[t][2i] + r (src[t][2i] + src[t][2i + 1])) and,
/// with `msg`, return the next round's (c0, c2, c3) over the pairs of the outputs, in one pass:
/// on x86-64 sixteen inputs give eight outputs per table and the four pairs' products, all on ZMM
/// registers (streamed past the caches when `nt`).
fn fold3_cubic(src: [&[K]; 3], dst: [&mut [K]; 3], r: K, nt: bool, msg: bool) -> [K; 3] {
    let len = dst[0].len();
    debug_assert!(src.iter().all(|s| s.len() == 2 * len) && dst.iter().all(|d| d.len() == len));
    let [dw, dl, dr] = dst;
    #[cfg(all(target_arch = "x86_64", target_feature = "pclmulqdq", target_feature = "avx512f", target_feature = "vpclmulqdq"))]
    let (mut acc, done) = {
        use crate::simd::{mul4, Mul, Mul4, Wide4, V4};
        let m4 = Mul4::splat(&Mul::new(r));
        let n8 = len & !7;
        // Outputs i .. i + 8 of one table, stored; returns the pairs' (even, odd) entries.
        let fold8 = |t: &[K], o: &mut [K], i: usize| -> (V4, V4) {
            // SAFETY: 2i + 16 <= t.len() and i + 8 <= o.len(); K is a 16-byte u128 wrapper.
            unsafe {
                let p = t.as_ptr().add(2 * i) as *const u128;
                let (x0, x1, x2, x3) = (V4::load(p), V4::load(p.add(4)), V4::load(p.add(8)), V4::load(p.add(12)));
                let y1 = m4.fold(V4::evens(x0, x1), V4::odds(x0, x1));
                let y2 = m4.fold(V4::evens(x2, x3), V4::odds(x2, x3));
                let q = o.as_mut_ptr().add(i) as *mut u128;
                if nt {
                    y1.stream(q);
                    y2.stream(q.add(4));
                } else {
                    y1.store(q);
                    y2.store(q.add(4));
                }
                (V4::evens(y1, y2), V4::odds(y1, y2))
            }
        };
        let (mut a0, mut a2, mut a3) = (Wide4::zero(), Wide4::zero(), Wide4::zero());
        for i in (0..n8).step_by(8) {
            let ((w0, w1), (l0, l1), (r0, r1)) = (fold8(src[0], dw, i), fold8(src[1], dl, i), fold8(src[2], dr, i));
            if msg {
                let (dwv, dlv, drv) = (w0.add(w1), l0.add(l1), r0.add(r1));
                let dlr = mul4(dlv, drv);
                a0.madd2(w0, mul4(l0, r0));
                a2.madd2(w0, dlr);
                a2.madd2(dwv, mul4(l0, drv).add(mul4(dlv, r0)));
                a3.madd2(dwv, dlr);
            }
        }
        if nt {
            crate::simd::stream_fence();
        }
        ([a0.sum().get(), a2.sum().get(), a3.sum().get()], n8)
    };
    #[cfg(not(all(target_arch = "x86_64", target_feature = "pclmulqdq", target_feature = "avx512f", target_feature = "vpclmulqdq")))]
    let (mut acc, done, _) = ([zero(); 3], 0, nt);
    let bind = |t: &[K], i: usize| t[2 * i] + r * (t[2 * i] + t[2 * i + 1]);
    for i in done..len {
        (dw[i], dl[i], dr[i]) = (bind(src[0], i), bind(src[1], i), bind(src[2], i));
    }
    if msg {
        for i in (done..len - len % 2).step_by(2) {
            acc = add3(acc, cubic([dw[i], dw[i + 1]], [dl[i], dl[i + 1]], [dr[i], dr[i + 1]]));
        }
    }
    acc
}

/// The root layer with a general row weight (R6): Σ_u W(u) L(u) R(u) = claim over n row rounds,
/// `w` = γ W as a table, L and R the children values (`vals`) at the addresses. Round 0 streams
/// L, R from the addresses; the tables bound to r_0 are then folded with the next round's message
/// in one pass per round (the message on the chunk just written, in cache). Returns the point and
/// (L, R) at it.
pub(super) fn weighted_root<P: ProverTr>(tr: &mut P, addr: &[u32], vals: &ChildValues, w: &[K], mut claim: K) -> Result<(Vec<K>, [K; 2])> {
    const CH: usize = 1 << 12;
    let n = w.len().trailing_zeros() as usize;
    assert!(n >= 1 && addr.len() == w.len());
    let half = w.len() / 2;
    // (L, R) at the positions of pairs j0 .. j0 + len, laid out as pairs.
    let fill = |j0: usize, l: &mut [K], r: &mut [K]| {
        for (i, (l, r)) in l.chunks_exact_mut(2).zip(r.chunks_exact_mut(2)).enumerate() {
            let (a0, a1) = (addr[2 * (j0 + i)], addr[2 * (j0 + i) + 1]);
            let (l0, r0) = vals.at(a0);
            // Equal addresses (padding rows): one lookup.
            let (l1, r1) = if a1 == a0 { (l0, r0) } else { vals.at(a1) };
            (l[0], l[1], r[0], r[1]) = (l0, l1, r0, r1);
        }
    };
    let c = (0..half.div_ceil(CH))
        .into_par_iter()
        .map(|k| {
            let (j0, len) = (k * CH, CH.min(half - k * CH));
            let (mut l, mut r) = (vec![zero(); 2 * len], vec![zero(); 2 * len]);
            fill(j0, &mut l, &mut r);
            cubic_sum(&w[2 * j0..2 * (j0 + len)], &l, &r)
        })
        .reduce(|| [zero(); 3], add3);
    let mut point = Vec::with_capacity(n);
    let r0 = cubic_round(tr, &mut claim, c);
    point.push(r0);
    // Tables bound at r0 (W, L, R), with the next round's message over their pairs.
    let nt = crate::sumcheck::streams(half) && n > 1;
    let mut t: [Vec<K>; 3] = [crate::pool::take(half), crate::pool::take(half), crate::pool::take(half)];
    let [tw, tl, tr_] = &mut t;
    let mut c = tw
        .par_chunks_mut(CH)
        .zip(tl.par_chunks_mut(CH))
        .zip(tr_.par_chunks_mut(CH))
        .enumerate()
        .map(|(k, ((ow, ol), or))| {
            let (j0, len) = (k * CH, ow.len());
            let (mut l, mut r) = (vec![zero(); 2 * len], vec![zero(); 2 * len]);
            fill(j0, &mut l, &mut r);
            fold3_cubic([&w[2 * j0..2 * (j0 + len)], &l, &r], [ow, ol, or], r0, nt, n > 1)
        })
        .reduce(|| [zero(); 3], add3);
    // Rounds 1 .. n-1: send, then fold every table by the challenge with the next message.
    for round in 1..n {
        let r = cubic_round(tr, &mut claim, c);
        point.push(r);
        let len = t[0].len() / 2;
        let mut next: [Vec<K>; 3] = [crate::pool::take(len), crate::pool::take(len), crate::pool::take(len)];
        let last = round + 1 == n;
        let nt = crate::sumcheck::streams(len) && !last;
        {
            let [sw, sl, sr] = &t;
            let [nw, nl, nr] = &mut next;
            c = nw
                .par_chunks_mut(CH)
                .zip(nl.par_chunks_mut(CH))
                .zip(nr.par_chunks_mut(CH))
                .enumerate()
                .map(|(k, ((ow, ol), or))| {
                    let (j0, l) = (k * CH, ow.len());
                    let src = [&sw[2 * j0..2 * (j0 + l)], &sl[2 * j0..2 * (j0 + l)], &sr[2 * j0..2 * (j0 + l)]];
                    fold3_cubic(src, [ow, ol, or], r, nt, !last)
                })
                .reduce(|| [zero(); 3], add3);
        }
        for (old, new) in t.iter_mut().zip(next) {
            crate::pool::give(std::mem::replace(old, new));
        }
    }
    let (wf, lf, rf) = (t[0][0], t[1][0], t[2][0]);
    debug_assert_eq!(claim, wf * lf * rf, "weighted root final");
    for x in t {
        crate::pool::give(x);
    }
    Ok((point, [lf, rf]))
}
