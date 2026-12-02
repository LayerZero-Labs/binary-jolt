// SPDX-License-Identifier: MIT OR Apache-2.0
//! The zerocheck verifier: O(ℓ·d) field operations plus one evaluation of the batched constraint.

use super::field::{eq_eval, one, zero};
use crate::protocol::{FpVerifier, Labeled};
use super::prove::{compressed_eval, g_round, g_tau};
use super::design_a::{self as da, CONSTRAINTS, DEGREE, INPUTS};
use super::{header, Claims};
use crate::protocol::{Error, Result, VerifierTr};

/// Verify a zerocheck of design A on 2^log_n rows; returns the claims the caller must discharge
/// (in_k~(point) = evals[k], on the committed bits).
pub fn verify<T>(tr: &mut T, log_n: usize) -> Result<Claims>
where
    T: VerifierTr + Labeled + ?Sized,
{
    assert!(log_n >= 1, "fpcheck needs at least two rows");
    let (m, d, nc) = (INPUTS, DEGREE, CONSTRAINTS);
    tr.label(&header(log_n));
    tr.check_grind(g_tau(log_n, nc))?;
    let ch = tr.challenges_fp(nc - 1 + log_n);
    let mut beta = vec![one()];
    beta.extend_from_slice(&ch[..nc - 1]);
    let tau = &ch[nc - 1..];
    let g = g_round(d);
    let mut claim = zero();
    let mut point = Vec::with_capacity(log_n);
    for _ in 0..log_n {
        let msg = tr.recv_fp(d + 1)?;
        tr.check_grind(g)?;
        let r = tr.challenge_fp();
        claim = compressed_eval(&msg, claim, r);
        point.push(r);
    }
    let evals = tr.recv_fp(m)?;
    if eq_eval(tau, &point) * da::eval(&evals, &beta) != claim {
        return Err(Error::Reject("fpcheck final evaluation"));
    }
    Ok(Claims { point, evals })
}
