// Modified by LayerZero Labs in 2026 (from Jolt); see MODIFICATIONS.md.
use jolt_field::{Accumulator, Field, JoltField};
#[cfg(feature = "parallel")]
use rayon::prelude::*;

use crate::{BindingOrder, EqPolynomial, Polynomial, UnivariatePoly};

/// Solve one endpoint equation without dividing by a possibly zero factor.
fn gruen_recover_endpoint<F: Field>(
    known: F,
    missing_factor: F,
    hint: F,
    endpoint: impl FnOnce() -> F,
) -> Result<F, F> {
    if let Some(inverse) = missing_factor.inverse() {
        Ok((hint - known) * inverse)
    } else {
        let value = endpoint();
        let actual = known + missing_factor * value;
        if actual == hint {
            Ok(value)
        } else {
            Err(actual)
        }
    }
}

/// Coefficient convolution by a linear factor works in every characteristic.
fn gruen_mul_linear<F: Field>(linear: (F, F), q: &[F]) -> UnivariatePoly<F> {
    let (zero, one) = linear;
    let slope = one - zero;
    let mut coefficients = vec![F::zero(); q.len() + 1];
    for (i, &value) in q.iter().enumerate() {
        coefficients[i] += zero * value;
        coefficients[i + 1] += slope * value;
    }
    UnivariatePoly::new(coefficients)
}

#[cfg_attr(feature = "allocative", derive(allocative::Allocative))]
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TensorEqTable<F: JoltField> {
    e_out: Vec<F>,
    e_in: Vec<F>,
    in_bits: usize,
}

impl<F: JoltField> TensorEqTable<F> {
    pub fn new(point: &[F]) -> Self {
        Self::new_with_scaling(point, F::one())
    }

    pub fn new_with_scaling(point: &[F], scale: F) -> Self {
        Self::new_with_scaling_and_split(point, scale, point.len() / 2)
    }

    /// Factors `scale * eq(point, x)` with the first `split` coordinates in the
    /// outer table. `split` must be at most `point.len()`.
    pub fn new_with_scaling_and_split(point: &[F], scale: F, split: usize) -> Self {
        let (out_point, in_point) = point.split_at(split);
        #[cfg(feature = "parallel")]
        let (e_out, e_in) = rayon::join(
            || EqPolynomial::<F>::evals(out_point, Some(scale)),
            || EqPolynomial::<F>::evals(in_point, None),
        );
        #[cfg(not(feature = "parallel"))]
        let (e_out, e_in) = (
            EqPolynomial::<F>::evals(out_point, Some(scale)),
            EqPolynomial::<F>::evals(in_point, None),
        );
        Self {
            e_out,
            e_in,
            in_bits: in_point.len(),
        }
    }

    pub fn len(&self) -> usize {
        self.e_out.len() * self.e_in.len()
    }

    pub fn is_empty(&self) -> bool {
        self.e_out.is_empty() || self.e_in.is_empty()
    }

    pub fn e_out(&self) -> &[F] {
        &self.e_out
    }

    pub fn e_in(&self) -> &[F] {
        &self.e_in
    }

    fn factors_at_index(&self, index: usize) -> (F, F) {
        let x_out = index >> self.in_bits;
        let x_in = index & ((1usize << self.in_bits) - 1);
        (self.e_out[x_out], self.e_in[x_in])
    }

    pub fn evaluate_index(&self, index: usize) -> F {
        let (outer, inner) = self.factors_at_index(index);
        outer * inner
    }

    /// Sum the tables at one Boolean index with a single accumulator reduction.
    pub fn sum_at_index(tables: &[Self], index: usize) -> F {
        let mut sum = F::Accumulator::default();
        for table in tables {
            let (outer, inner) = table.factors_at_index(index);
            sum.fmadd(outer, inner);
        }
        sum.reduce()
    }

    pub fn evaluate_slices(&self, values: &[&[F]]) -> Vec<F> {
        if values.is_empty() {
            return Vec::new();
        }
        debug_assert!(
            values.iter().all(|values| values.len() == self.len()),
            "TensorEqTable::evaluate_slices length mismatch"
        );

        self.par_fold_out_in(
            || vec![F::zero(); values.len()],
            |inner, row, _x_in, e_in| {
                if e_in.is_zero() {
                    return;
                }
                for (accumulator, values) in inner.iter_mut().zip(values) {
                    *accumulator += e_in * values[row];
                }
            },
            |_x_out, e_out, mut inner| {
                if e_out.is_zero() {
                    inner.fill(F::zero());
                } else {
                    for value in &mut inner {
                        *value *= e_out;
                    }
                }
                inner
            },
            |mut left, right| {
                for (left, right) in left.iter_mut().zip(right) {
                    *left += right;
                }
                left
            },
        )
    }

    #[inline(always)]
    pub fn group_index(&self, x_out: usize, x_in: usize) -> usize {
        (x_out << self.in_bits) | x_in
    }

    #[inline]
    pub fn par_fold_out_in<
        OuterAcc: Send,
        InnerAcc: Send,
        MakeInner: Fn() -> InnerAcc + Sync + Send,
        InnerStep: Fn(&mut InnerAcc, usize, usize, F) + Sync + Send,
        OuterStep: Fn(usize, F, InnerAcc) -> OuterAcc + Sync + Send,
        Merge: Fn(OuterAcc, OuterAcc) -> OuterAcc + Sync + Send,
    >(
        &self,
        make_inner: MakeInner,
        inner_step: InnerStep,
        outer_step: OuterStep,
        merge: Merge,
    ) -> OuterAcc {
        self.par_fold_out_in_prefix(self.len(), make_inner, inner_step, outer_step, merge)
    }

    /// Fold the first `len` rows; callers account for any omitted suffix separately.
    pub fn par_fold_out_in_prefix<
        OuterAcc: Send,
        InnerAcc: Send,
        MakeInner: Fn() -> InnerAcc + Sync + Send,
        InnerStep: Fn(&mut InnerAcc, usize, usize, F) + Sync + Send,
        OuterStep: Fn(usize, F, InnerAcc) -> OuterAcc + Sync + Send,
        Merge: Fn(OuterAcc, OuterAcc) -> OuterAcc + Sync + Send,
    >(
        &self,
        len: usize,
        make_inner: MakeInner,
        inner_step: InnerStep,
        outer_step: OuterStep,
        merge: Merge,
    ) -> OuterAcc {
        assert!(len <= self.len());
        let outer_len = len.div_ceil(self.e_in.len());
        #[cfg(feature = "parallel")]
        {
            (0..outer_len)
                .into_par_iter()
                .map(|x_out| {
                    let mut inner_acc = make_inner();
                    for (x_in, &e_in) in self
                        .e_in
                        .iter()
                        .take(len - x_out * self.e_in.len())
                        .enumerate()
                    {
                        let row = self.group_index(x_out, x_in);
                        inner_step(&mut inner_acc, row, x_in, e_in);
                    }
                    outer_step(x_out, self.e_out[x_out], inner_acc)
                })
                .reduce_with(merge)
                .unwrap_or_else(|| {
                    let inner_acc = make_inner();
                    outer_step(0, F::zero(), inner_acc)
                })
        }
        #[cfg(not(feature = "parallel"))]
        {
            let mut acc = None;
            for (x_out, &e_out) in self.e_out.iter().take(outer_len).enumerate() {
                let mut inner_acc = make_inner();
                for (x_in, &e_in) in self
                    .e_in
                    .iter()
                    .take(len - x_out * self.e_in.len())
                    .enumerate()
                {
                    let row = self.group_index(x_out, x_in);
                    inner_step(&mut inner_acc, row, x_in, e_in);
                }
                let value = outer_step(x_out, e_out, inner_acc);
                acc = Some(match acc {
                    Some(acc) => merge(acc, value),
                    None => value,
                });
            }
            acc.unwrap_or_else(|| {
                let inner_acc = make_inner();
                outer_step(0, F::zero(), inner_acc)
            })
        }
    }
}

#[cfg_attr(feature = "allocative", derive(allocative::Allocative))]
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GruenSplitEqPolynomial<F: JoltField> {
    current_index: usize,
    current_scalar: F,
    point: Vec<F>,
    e_in_vec: Vec<Vec<F>>,
    e_out_vec: Vec<Vec<F>>,
    binding_order: BindingOrder,
}

impl<F: JoltField> GruenSplitEqPolynomial<F> {
    pub fn new(point: &[F], binding_order: BindingOrder) -> Self {
        Self::new_with_scaling(point, binding_order, None)
    }

    pub fn new_with_scaling(
        point: &[F],
        binding_order: BindingOrder,
        scaling_factor: Option<F>,
    ) -> Self {
        if point.is_empty() {
            return Self {
                current_index: match binding_order {
                    BindingOrder::LowToHigh => 0,
                    BindingOrder::HighToLow => 0,
                },
                current_scalar: scaling_factor.unwrap_or(F::one()),
                point: Vec::new(),
                e_in_vec: vec![vec![F::one()]],
                e_out_vec: vec![vec![F::one()]],
                binding_order,
            };
        }

        match binding_order {
            BindingOrder::LowToHigh => {
                let split = point.len() / 2;
                let head = &point[..point.len() - 1];
                let (out_point, in_point) = head.split_at(split.min(head.len()));
                #[cfg(feature = "parallel")]
                let (e_out_vec, e_in_vec) = rayon::join(
                    || EqPolynomial::<F>::evals_cached(out_point, None),
                    || EqPolynomial::<F>::evals_cached(in_point, None),
                );
                #[cfg(not(feature = "parallel"))]
                let (e_out_vec, e_in_vec) = (
                    EqPolynomial::<F>::evals_cached(out_point, None),
                    EqPolynomial::<F>::evals_cached(in_point, None),
                );
                Self {
                    current_index: point.len(),
                    current_scalar: scaling_factor.unwrap_or(F::one()),
                    point: point.to_vec(),
                    e_in_vec,
                    e_out_vec,
                    binding_order,
                }
            }
            BindingOrder::HighToLow => {
                let split = point.len() / 2;
                let tail = &point[1..];
                let (in_point, out_point) = tail.split_at(split.min(tail.len()));
                #[cfg(feature = "parallel")]
                let (e_in_vec, e_out_vec) = rayon::join(
                    || EqPolynomial::<F>::evals_cached_rev(in_point, None),
                    || EqPolynomial::<F>::evals_cached_rev(out_point, None),
                );
                #[cfg(not(feature = "parallel"))]
                let (e_in_vec, e_out_vec) = (
                    EqPolynomial::<F>::evals_cached_rev(in_point, None),
                    EqPolynomial::<F>::evals_cached_rev(out_point, None),
                );
                Self {
                    current_index: 0,
                    current_scalar: scaling_factor.unwrap_or(F::one()),
                    point: point.to_vec(),
                    e_in_vec,
                    e_out_vec,
                    binding_order,
                }
            }
        }
    }

    pub fn current_scalar(&self) -> F {
        self.current_scalar
    }

    pub fn current_linear_evals(&self) -> (F, F) {
        let point = match self.binding_order {
            BindingOrder::LowToHigh => self.point[self.current_index - 1],
            BindingOrder::HighToLow => self.point[self.current_index],
        };
        let at_one = self.current_scalar * point;
        (self.current_scalar - at_one, at_one)
    }

    pub fn current_index(&self) -> usize {
        self.current_index
    }

    pub fn e_in_current(&self) -> &[F] {
        &self.e_in_vec[self.e_in_vec.len() - 1]
    }

    pub fn e_out_current(&self) -> &[F] {
        &self.e_out_vec[self.e_out_vec.len() - 1]
    }

    pub fn e_in_current_len(&self) -> usize {
        self.e_in_current().len()
    }

    pub fn e_out_current_len(&self) -> usize {
        self.e_out_current().len()
    }

    pub fn e_out_in_for_window(&self, window_size: usize) -> (&[F], &[F]) {
        assert!(
            matches!(self.binding_order, BindingOrder::LowToHigh),
            "streaming split-eq windows are only defined for low-to-high"
        );

        let window_size = core::cmp::min(window_size, self.current_index);
        let head_len = self.current_index.saturating_sub(window_size);
        let split = self.point.len() / 2;

        let head_out_bits = core::cmp::min(head_len, split);
        let head_in_bits = head_len.saturating_sub(head_out_bits);

        debug_assert_eq!(head_out_bits + head_in_bits, head_len);
        debug_assert!(head_out_bits < self.e_out_vec.len());
        debug_assert!(head_in_bits < self.e_in_vec.len());

        (&self.e_out_vec[head_out_bits], &self.e_in_vec[head_in_bits])
    }

    pub fn e_active_for_window(&self, window_size: usize) -> Vec<F> {
        assert!(
            matches!(self.binding_order, BindingOrder::LowToHigh),
            "streaming split-eq windows are only defined for low-to-high"
        );

        if window_size <= 1 {
            return vec![F::one()];
        }

        let num_unbound = self.current_index;
        if window_size > num_unbound {
            return vec![F::one()];
        }

        let remaining_point = &self.point[..num_unbound];
        let window_start = remaining_point.len() - window_size;
        let (_, window_point) = remaining_point.split_at(window_start);
        let (active_point, _) = window_point.split_at(window_size - 1);
        EqPolynomial::<F>::evals(active_point, None)
    }

    pub fn bind(&mut self, challenge: F) {
        if self.point.is_empty() {
            return;
        }

        match self.binding_order {
            BindingOrder::LowToHigh => {
                let point = self.point[self.current_index - 1];
                let product = point * challenge;
                self.current_scalar *= F::one() - point - challenge + product + product;
                self.current_index -= 1;
                if self.point.len() / 2 < self.current_index && self.e_in_vec.len() > 1 {
                    let _ = self.e_in_vec.pop();
                } else if 0 < self.current_index && self.e_out_vec.len() > 1 {
                    let _ = self.e_out_vec.pop();
                }
            }
            BindingOrder::HighToLow => {
                let point = self.point[self.current_index];
                let product = point * challenge;
                self.current_scalar *= F::one() - point - challenge + product + product;
                self.current_index += 1;
                if self.current_index <= self.point.len() / 2 && self.e_in_vec.len() > 1 {
                    let _ = self.e_in_vec.pop();
                } else if self.current_index <= self.point.len() && self.e_out_vec.len() > 1 {
                    let _ = self.e_out_vec.pop();
                }
            }
        }
    }

    pub fn merge(&self) -> Polynomial<F> {
        let evals = match self.binding_order {
            BindingOrder::LowToHigh => EqPolynomial::<F>::evals(
                &self.point[..self.current_index],
                Some(self.current_scalar),
            ),
            BindingOrder::HighToLow => EqPolynomial::<F>::evals(
                &self.point[self.current_index..],
                Some(self.current_scalar),
            ),
        };
        Polynomial::new(evals)
    }

    /// Computes the cubic `s = l*q` from `q(0)`, its leading coefficient,
    /// and the sumcheck hint. The missing endpoint is evaluated only when
    /// `l(1)` vanishes. An error carries the actual endpoint sum.
    /// Coefficients are reconstructed directly, so this also works in
    /// characteristic two and retains exactly four coefficients.
    pub fn gruen_poly_deg_3(
        &self,
        q_constant: F,
        q_quadratic_coeff: F,
        s_0_plus_s_1: F,
        q_at_one: impl FnOnce() -> F,
    ) -> Result<UnivariatePoly<F>, F> {
        let (eq_eval_0, eq_eval_1) = self.current_linear_evals();
        if self.current_scalar.is_zero() {
            return Self::zero_round(4, s_0_plus_s_1);
        }
        let cubic_eval_0 = eq_eval_0 * q_constant;
        let q_one = gruen_recover_endpoint(cubic_eval_0, eq_eval_1, s_0_plus_s_1, q_at_one)?;
        // q(0), q(1) and its quadratic coefficient determine q without an
        // integer grid. In particular, no colliding nodes 2/3 occur in F_2.
        Ok(self.round_poly_from_q_coeffs(&[
            q_constant,
            q_one - q_constant - q_quadratic_coeff,
            q_quadratic_coeff,
        ]))
    }

    /// Toom samples are `q(1)..q(d-1), q`'s leading coefficient, with `d>=2`.
    /// `q_evals` must contain at least two entries.
    /// The missing `q(0)` is evaluated only when `l(0)` vanishes.
    /// Finite integer nodes must be distinct. For characteristic two and
    /// degree above two, use [`Self::round_poly_from_q_coeffs`] instead.
    pub fn gruen_poly_from_evals(
        &self,
        q_evals: &[F],
        s_0_plus_s_1: F,
        q_at_zero: impl FnOnce() -> F,
    ) -> Result<UnivariatePoly<F>, F> {
        if self.current_scalar.is_zero() {
            return Self::zero_round(q_evals.len() + 2, s_0_plus_s_1);
        }
        let q_zero = self.recover_q_zero(q_evals[0], s_0_plus_s_1, q_at_zero)?;
        let mut full_q_evals = Vec::with_capacity(q_evals.len() + 1);
        full_q_evals.push(q_zero);
        full_q_evals.extend_from_slice(q_evals);
        let q_coeffs = UnivariatePoly::from_evals_toom(&full_q_evals).into_coefficients();
        Ok(self.round_poly_from_q_coeffs(&q_coeffs))
    }

    /// Degree-two message for a linear inner factor, with lazy `q(0)` recovery.
    pub fn gruen_poly_deg_2(
        &self,
        q_one: F,
        s_0_plus_s_1: F,
        q_at_zero: impl FnOnce() -> F,
    ) -> Result<UnivariatePoly<F>, F> {
        if self.current_scalar.is_zero() {
            return Self::zero_round(3, s_0_plus_s_1);
        }
        let q_zero = self.recover_q_zero(q_one, s_0_plus_s_1, q_at_zero)?;
        Ok(self.round_poly_from_q_coeffs(&[q_zero, q_one - q_zero]))
    }

    fn recover_q_zero(&self, q_one: F, hint: F, q_at_zero: impl FnOnce() -> F) -> Result<F, F> {
        let (l_zero, l_one) = self.current_linear_evals();
        gruen_recover_endpoint(l_one * q_one, l_zero, hint, q_at_zero)
    }

    /// Recover `q(1)` for the current `l*q` round in any characteristic.
    /// The closure is called once only when `l(1)` is zero; an inconsistent
    /// hint then returns the actual endpoint sum. A variable must remain.
    pub fn recover_q_one(&self, q_zero: F, hint: F, q_at_one: impl FnOnce() -> F) -> Result<F, F> {
        let (l_zero, l_one) = self.current_linear_evals();
        gruen_recover_endpoint(l_zero * q_zero, l_one, hint, q_at_one)
    }

    /// Multiply the current linear factor by ascending coefficients of `q`.
    /// Retains `q_coeffs.len()+1` coefficients, including trailing zeros. An
    /// empty input gives one zero coefficient. A variable must remain; the
    /// caller supplies the degree bound and performs the round consistency check.
    pub fn round_poly_from_q_coeffs(&self, q_coeffs: &[F]) -> UnivariatePoly<F> {
        gruen_mul_linear(self.current_linear_evals(), q_coeffs)
    }

    fn zero_round(coefficients: usize, hint: F) -> Result<UnivariatePoly<F>, F> {
        if hint.is_zero() {
            Ok(UnivariatePoly::new(vec![F::zero(); coefficients]))
        } else {
            Err(F::zero())
        }
    }

    #[inline(always)]
    pub fn group_index(&self, x_out: usize, x_in: usize) -> usize {
        let in_bits = self.e_in_current_len().trailing_zeros() as usize;
        (x_out << in_bits) | x_in
    }

    /// Sum of the remaining-variable equality weights on `start..domain_len`.
    /// The current variable's linear factor and bound scalar are applied by
    /// the Gruen reconstruction, not included in this weight.
    /// Only defined for low-to-high binding, where group and polynomial order agree.
    pub fn suffix_weight(&self, start: usize) -> F {
        assert!(
            matches!(self.binding_order, BindingOrder::LowToHigh),
            "split-eq suffix weights are only defined for low-to-high"
        );
        EqPolynomial::suffix_sum(&self.point[..self.current_index.saturating_sub(1)], start)
    }

    #[inline]
    pub fn par_fold_out_in<
        OuterAcc: Send,
        InnerAcc: Send,
        MakeInner: Fn() -> InnerAcc + Sync + Send,
        InnerStep: Fn(&mut InnerAcc, usize, usize, F) + Sync + Send,
        OuterStep: Fn(usize, F, InnerAcc) -> OuterAcc + Sync + Send,
        Merge: Fn(OuterAcc, OuterAcc) -> OuterAcc + Sync + Send,
    >(
        &self,
        make_inner: MakeInner,
        inner_step: InnerStep,
        outer_step: OuterStep,
        merge: Merge,
    ) -> OuterAcc {
        self.par_fold_out_in_prefix(
            self.e_out_current_len() * self.e_in_current_len(),
            make_inner,
            inner_step,
            outer_step,
            merge,
        )
    }

    /// Fold the first `len` remaining-variable rows in group order. `len` counts
    /// polynomial rows only for [`BindingOrder::LowToHigh`]; in that order a caller
    /// can add a constant suffix's contribution using [`Self::suffix_weight`].
    pub fn par_fold_out_in_prefix<
        OuterAcc: Send,
        InnerAcc: Send,
        MakeInner: Fn() -> InnerAcc + Sync + Send,
        InnerStep: Fn(&mut InnerAcc, usize, usize, F) + Sync + Send,
        OuterStep: Fn(usize, F, InnerAcc) -> OuterAcc + Sync + Send,
        Merge: Fn(OuterAcc, OuterAcc) -> OuterAcc + Sync + Send,
    >(
        &self,
        len: usize,
        make_inner: MakeInner,
        inner_step: InnerStep,
        outer_step: OuterStep,
        merge: Merge,
    ) -> OuterAcc {
        let e_out = self.e_out_current();
        let e_in = self.e_in_current();
        assert!(len <= e_out.len() * e_in.len());
        let outer_len = len.div_ceil(e_in.len());
        #[cfg(feature = "parallel")]
        {
            (0..outer_len)
                .into_par_iter()
                .map(|x_out| {
                    let mut inner_acc = make_inner();
                    let inner_len = (len - x_out * e_in.len()).min(e_in.len());
                    for (x_in, &e_in) in e_in[..inner_len].iter().enumerate() {
                        let row = self.group_index(x_out, x_in);
                        inner_step(&mut inner_acc, row, x_in, e_in);
                    }
                    outer_step(x_out, e_out[x_out], inner_acc)
                })
                .reduce_with(merge)
                .unwrap_or_else(|| {
                    let inner_acc = make_inner();
                    outer_step(0, F::zero(), inner_acc)
                })
        }
        #[cfg(not(feature = "parallel"))]
        {
            let mut acc = None;
            for (x_out, &e_out_val) in e_out[..outer_len].iter().enumerate() {
                let mut inner_acc = make_inner();
                let inner_len = (len - x_out * e_in.len()).min(e_in.len());
                for (x_in, &e_in_val) in e_in[..inner_len].iter().enumerate() {
                    let row = self.group_index(x_out, x_in);
                    inner_step(&mut inner_acc, row, x_in, e_in_val);
                }
                let value = outer_step(x_out, e_out_val, inner_acc);
                acc = Some(match acc {
                    Some(acc) => merge(acc, value),
                    None => value,
                });
            }
            acc.unwrap_or_else(|| {
                let inner_acc = make_inner();
                outer_step(0, F::zero(), inner_acc)
            })
        }
    }
}

#[cfg(test)]
#[expect(
    clippy::unwrap_used,
    clippy::panic,
    reason = "test module asserts successful reconstruction and forbidden lazy endpoint evaluation"
)]
mod tests;
