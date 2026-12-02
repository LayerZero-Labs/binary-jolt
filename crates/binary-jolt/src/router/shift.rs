use super::word::{self, WordRouter};
use super::*;

/// The universal shift Router (README 5.3): rx~(r_o, r_t) = sum eq(r_t, t) R_sh(r_o, h, s, i) Q_kind(t, h) XA(t, i)
/// E_s(t), small variables h (3), s (6), i (6).
struct Shift;

impl WordRouter for Shift {
    type Row = ShiftRow;
    type Out = ShiftOut;
    const OUTPUT: Segment = Segment::Rx;
    const TENSOR: tensor::Tensor = tensor::SHIFT;
    const CYCLE_LOSS: u64 = SHIFT_CYCLE_LOSS;
    const SPANS: [&'static str; 3] = ["router.shift.scatter", "router.shift.small", "router.shift.cycle"];
    const ERRORS: [&'static str; 2] = ["shift input claim shape", "shift Router final identity"];

    fn parts(r: &ShiftRow) -> (u8, usize, u64) {
        (r.q_kind, (r.amount & 63) as usize, r.xa)
    }

    fn out<C: RouterColumns + ?Sized>(cols: &C, eta: &[K], sigma: &[K], iota: &[K], rt: Vec<K>, [q, xa, e]: [K; 3]) -> ShiftOut {
        ShiftOut {
            q_kind: Claim { poly: Poly::Virtual(Segment::QKind), point: cat(eta, &rt), value: q },
            xa: Claim { poly: Poly::Virtual(Segment::Xa), point: cat(iota, &rt), value: xa },
            amount: EqAddrClaim { bits: cols.amount().to_vec(), rho: sigma.to_vec(), point: rt, value: e },
        }
    }
}

pub fn prove<P: ProverTr + ?Sized, C: RouterColumns + ?Sized>(tr: &mut P, cols: &C, owned_rows: impl Rows<ShiftRow>, input: &Claim) -> Result<ShiftOut> {
    word::prove::<Shift, _, _>(tr, cols, owned_rows, input)
}

pub fn verify<V: VerifierTr + ?Sized, C: RouterColumns + ?Sized>(tr: &mut V, cols: &C, n: usize, input: &Claim) -> Result<ShiftOut> {
    word::verify::<Shift, _, _>(tr, cols, n, input)
}
