//! Shift has 15 small variables, load has 12, and Spartan gives both the same cycle point.
//! Bind the first three shift variables alone. Once that residual claim is fixed, combine it
//! with the load claim using a fresh field coefficient. The remaining 12 small rounds and all
//! cycle rounds share a point. Each terminal factor is still claimed against its own owner.

use super::load::Load;
use super::shift::Shift;
use super::word::{factors, small_tables, WordRouter};
use super::*;
use crate::protocol::{prove_compressed_round, verify_round};

const PREFIX: usize = 3;
// The third shift draw and the mixing coefficient share one squeeze run.
const PREFIX_MIX_GRIND: u32 = 2;

fn prefix_grind(round: usize) -> u32 {
    if round + 1 == PREFIX {
        PREFIX_MIX_GRIND
    } else {
        grind_bits(SMALL_ROUND_LOSS)
    }
}

struct PairedRows<S, L>(S, L);

impl<S: Rows<ShiftRow>, L: Rows<LoadRow>> Rows<(ShiftRow, LoadRow)> for PairedRows<S, L> {
    fn len(&self) -> usize {
        self.0.len()
    }

    #[inline]
    fn get(&self, t: usize) -> (ShiftRow, LoadRow) {
        (self.0.get(t), self.1.get(t))
    }
}

fn points<'a>(rx: &'a Claim, ly: &'a Claim, n: usize) -> Result<(&'a [K], &'a [K], &'a [K])> {
    let (shift, cycle) = check_point(rx, Segment::Rx, n)?;
    let (load, cycle_load) = check_point(ly, Segment::Ly, n)?;
    if cycle != cycle_load {
        return Err(Error::Reject("shift and load require one Spartan cycle point"));
    }
    Ok((shift, load, cycle))
}

fn outputs<C: RouterColumns + ?Sized>(cols: &C, small: &[K], rt: Vec<K>, v: [K; 6]) -> (ShiftOut, LoadOut) {
    let (se, sm, sx) = tensor::SHIFT.split(small);
    let (le, lm, lx) = tensor::LOAD.split(&small[PREFIX..]);
    (
        Shift::out(cols, se, sm, sx, rt.clone(), [v[0], v[1], v[2]]),
        Load::out(cols, le, lm, lx, rt, [v[3], v[4], v[5]]),
    )
}

pub fn prove<P: ProverTr + ?Sized, C: RouterColumns + ?Sized>(
    tr: &mut P,
    cols: &C,
    shift: impl Rows<ShiftRow>,
    load: impl Rows<LoadRow>,
    rx: &Claim,
    ly: &Claim,
) -> Result<(ShiftOut, LoadOut)> {
    let n = log2_len(shift.len());
    if load.len() != shift.len() {
        return Err(Error::Witness("shift and load row counts differ"));
    }
    let (ro_sh, ro_ld, cycle) = points(rx, ly, n).map_err(|_| Error::Witness("shift and load input claims"))?;
    let shift_tail = rows_tail(&shift);
    let load_tail = rows_tail(&load);
    let mut sh = small_tables::<Shift>(&shift, ro_sh, cycle, &shift_tail);
    let mut ld = small_tables::<Load>(&load, ro_ld, cycle, &load_tail);
    let timer = crate::runtime::measure::span("router.shift_load.small");
    let mut small = Vec::with_capacity(tensor::SHIFT.small_vars());
    for i in 0..PREFIX {
        let r = prove_compressed_round(tr, &sh.message(), prefix_grind(i));
        sh.bind(r);
        small.push(r);
    }
    tr.grind(0);
    let lambda = tr.challenge();
    for _ in 0..tensor::LOAD.small_vars() {
        let (a, b) = (sh.message(), ld.message());
        let msg: [K; 2] = std::array::from_fn(|k| a[k] + lambda * b[k]);
        let r = prove_compressed_round(tr, &msg, grind_bits(SMALL_ROUND_LOSS));
        sh.bind(r);
        ld.bind(r);
        small.push(r);
    }
    let ((c_sh, w_sh), (c_ld, w_ld)) = (sh.finals(), ld.finals());
    drop((timer, sh, ld));
    let _timer = crate::runtime::measure::span("router.shift_load.cycle");
    // Scale the selector lookup tables once. A zero-weight term is skipped in the
    // cubic but we still fold its unscaled selector for the downstream opening.
    let weights = [c_sh, lambda * c_ld];
    let selector_scales = weights.map(|w| if w == zero() { one() } else { w });
    let eval_sh = factors::<Shift>(&small, selector_scales[0]);
    let eval_ld = factors::<Load>(&small[PREFIX..], selector_scales[1]);
    let (rt, mut values) = cycle_rounds(
        tr,
        cycle,
        one(),
        PairedRows(shift, load),
        |(sh, ld)| {
            let [a, b, c] = eval_sh(sh);
            let [d, e, f] = eval_ld(ld);
            [a, b, c, d, e, f]
        },
        |(sh, ld)| sh.q_kind != 0 || ld.q_ld & 0x7f != 0,
        c_sh * w_sh + lambda * c_ld * w_ld,
        grind_bits(WORD_CYCLE_LOSS),
        3,
        |a, s| {
            let mut q = [V::zero(); 3];
            for (start, wt) in [0, 3].into_iter().zip(&weights) {
                if *wt == zero() || (a[start].get() == zero() && s[start].get() == zero()) {
                    continue;
                }
                let vals = coeffs3(
                    &[a[start], a[start + 1], a[start + 2]],
                    &[s[start], s[start + 1], s[start + 2]],
                );
                for (out, v) in q.iter_mut().zip(vals) {
                    *out = out.add(v);
                }
            }
            q
        },
        shift_tail.start.max(load_tail.start)..(1 << n),
    )?;
    for (col, scale) in [0, 3].into_iter().zip(selector_scales) {
        values[col] *= jolt_algebra::Field::inverse(&scale).expect("selector scale is nonzero");
    }
    tr.send(&values);
    Ok(outputs(cols, &small, rt, values))
}

pub fn verify<V: VerifierTr + ?Sized, C: RouterColumns + ?Sized>(
    tr: &mut V,
    cols: &C,
    n: usize,
    rx: &Claim,
    ly: &Claim,
) -> Result<(ShiftOut, LoadOut)> {
    let (ro_sh, ro_ld, cycle) = points(rx, ly, n)?;
    let mut small = Vec::with_capacity(tensor::SHIFT.small_vars());
    let mut claim = rx.value;
    for i in 0..PREFIX {
        let (r, next) = verify_round(tr, claim, 2, prefix_grind(i))?;
        small.push(r);
        claim = next;
    }
    tr.check_grind(0)?;
    let lambda = tr.challenge();
    let (suffix, claim) = verify_rounds(
        tr,
        claim + lambda * ly.value,
        tensor::LOAD.small_vars(),
        2,
        grind_bits(SMALL_ROUND_LOSS),
    )?;
    small.extend_from_slice(&suffix);
    let (rt, fin) = verify_rounds(tr, claim, n, 4, grind_bits(WORD_CYCLE_LOSS))?;
    let v: [K; 6] = tr
        .recv(6)?
        .try_into()
        .map_err(|_| Error::Reject("shift and load terminal arity"))?;
    let (se, sm, sx) = tensor::SHIFT.split(&small);
    let (le, lm, lx) = tensor::LOAD.split(&suffix);
    let shift = tensor::SHIFT.mle(ro_sh, se, sm, sx) * v[0] * v[1] * v[2];
    let load = tensor::LOAD.mle(ro_ld, le, lm, lx) * v[3] * v[4] * v[5];
    if fin != eq_eval(cycle, &rt) * (shift + lambda * load) {
        return Err(Error::Reject("batched shift and load Router final identity"));
    }
    Ok(outputs(cols, &small, rt, v))
}
