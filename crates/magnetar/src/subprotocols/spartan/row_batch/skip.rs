//! Bind the low two Boolean axes with one degree-eight univariate check.
use super::*;
use jolt_algebra::Field;

pub(super) const GRIND: u32 = 3;
const SAMPLES: [u128; 4] = [4, 5, 6, 8];

fn pair(x: K) -> K {
    x * (x + one())
}

// Maps 0,1,2,3 to (0,0), (1,0), (0,1), (1,1), respectively.
pub(super) fn coordinates(x: K) -> [K; 2] {
    let two = K::from_raw(2);
    let hi = pair(x) * pair(two).inverse().expect("distinct row nodes");
    [x + two * hi, hi]
}

fn vanish(x: K) -> K {
    let y = pair(x);
    y * (y + pair(K::from_raw(2)))
}

// Each operand on the curve is a quadratic plus a multiple of lo*hi.
// Only (lo*hi)^2 contributes above degree six. In characteristic two its
// degree-seven coefficient vanishes. The divisor has no cubic coefficient,
// so the degree-four quotient has basis 1, x, x^2, x^4.
pub(super) fn claim(samples: &[K], x: K) -> K {
    let origin = K::from_raw(SAMPLES[0]);
    let d = |i: usize| K::from_raw(SAMPLES[i]) + origin;
    // Newton basis on four affinely independent sample nodes.
    let base = samples[0];
    let a = samples[1] + base; // d(1) = 1
    let b = (samples[2] + base + a * d(2)) * pair(d(2)).inverse().expect("distinct samples");
    let c = (samples[3] + base + a * d(3) + b * pair(d(3)))
        * vanish(d(3)).inverse().expect("independent samples");
    let dx = x + origin;
    vanish(x) * (base + a * dx + b * pair(dx) + c * vanish(dx))
}

pub(super) fn samples(
    grid: &Grid,
    binary: &[K],
    m: &[Vec<K>],
    linear: &[K],
    high: &[K],
    lambda: K,
) -> [K; 4] {
    let weights = eq_table(high);
    SAMPLES.map(|node| {
        let x = K::from_raw(node);
        let low = coordinates(x);
        let binary_weights = kernels::grid_weights(&low);
        let packed_weights = eq_table(&low);
        let mut sum = zero();
        for (group, &w) in weights.iter().enumerate() {
            let start = group * 4;
            let index = grid.binary[start];
            let b = binary[index..index + 9]
                .iter()
                .zip(&binary_weights)
                .fold(zero(), |s, (&q, &a)| s + q * a);
            let mut p = zero();
            for (i, &a) in packed_weights
                .iter()
                .enumerate()
                .take(m.len().saturating_sub(start))
            {
                let mut value = linear[start + i];
                for (j, &b) in packed_weights.iter().enumerate().take(m.len() - start) {
                    value += m[start + i][start + j] * b;
                }
                p += a * value;
            }
            sum += w * (lambda * b + p);
        }
        sum * vanish(x).inverse().expect("sample outside the row domain")
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn curve_and_quotient_match_independent_four_row_products() {
        let a = [7, 23, 19, 35].map(K::from_raw);
        let b = [11, 9, 8, 51].map(K::from_raw);
        let c = std::array::from_fn::<_, 4, _>(|i| a[i] * b[i]);
        let residual = |x| {
            let [lo, hi] = coordinates(x);
            let eval = |v: [K; 4]| {
                let even = v[0] + lo * (v[1] + v[0]);
                let odd = v[2] + lo * (v[3] + v[2]);
                even + hi * (even + odd)
            };
            eval(a) * eval(b) + eval(c)
        };
        let q = SAMPLES.map(|raw| {
            let x = K::from_raw(raw);
            residual(x) * vanish(x).inverse().unwrap()
        });
        for i in 0..4 {
            assert_eq!(
                coordinates(K::from_raw(i)),
                [K::from_raw(i & 1), K::from_raw(i >> 1)]
            );
        }
        for i in 0..32 {
            let x = K::from_raw(i);
            assert_eq!(claim(&q, x), residual(x));
        }
        for i in 0..4 {
            let mut bad = q;
            bad[i] += one();
            let x = K::from_raw(SAMPLES[i]);
            assert_ne!(claim(&bad, x), residual(x));
        }
    }
}
