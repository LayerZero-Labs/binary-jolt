use super::word::{self, WordRouter};
use super::*;

/// The load Router (README 5.4): ly~(r_o, r_t) = sum eq(r_t, t) R_ld(r_o, x, h, a') Q_ld(t, h) ramrv(t, x) E_a'(t),
/// small variables h (3), x (6), a' (3).
struct Load;

impl WordRouter for Load {
    type Row = LoadRow;
    type Out = LoadOut;
    const OUTPUT: Segment = Segment::Ly;
    const TENSOR: tensor::Tensor = tensor::LOAD;
    const CYCLE_LOSS: u64 = LOAD_CYCLE_LOSS;
    const SPANS: [&'static str; 3] = ["router.load.scatter", "router.load.small", "router.load.cycle"];
    const ERRORS: [&'static str; 2] = ["load input claim shape", "load Router final identity"];

    fn parts(r: &LoadRow) -> (u8, usize, u64) {
        (r.q_ld & 0x7f, (r.offset & 7) as usize, r.ramrv)
    }

    fn out<C: RouterColumns + ?Sized>(cols: &C, eta: &[K], alpha: &[K], xi: &[K], rt: Vec<K>, [q, x, e]: [K; 3]) -> LoadOut {
        LoadOut {
            q_ld: Claim { poly: Poly::Virtual(Segment::QLd), point: cat(eta, &rt), value: q },
            ramrv: Claim { poly: Poly::Virtual(Segment::RamRv), point: cat(xi, &rt), value: x },
            offset: EqAddrClaim { bits: cols.offset().to_vec(), rho: alpha.to_vec(), point: rt, value: e },
        }
    }
}

pub fn prove<P: ProverTr + ?Sized, C: RouterColumns + ?Sized>(tr: &mut P, cols: &C, owned_rows: impl Rows<LoadRow>, input: &Claim) -> Result<LoadOut> {
    word::prove::<Load, _, _>(tr, cols, owned_rows, input)
}

pub fn verify<V: VerifierTr + ?Sized, C: RouterColumns + ?Sized>(tr: &mut V, cols: &C, n: usize, input: &Claim) -> Result<LoadOut> {
    word::verify::<Load, _, _>(tr, cols, n, input)
}
