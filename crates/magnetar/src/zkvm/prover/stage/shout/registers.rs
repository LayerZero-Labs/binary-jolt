//! Register Twist's selectors are functions of the fetched program row. Full
//! mode evaluates them from the public table. In committed mode, all selector
//! openings at the final bytecode point share one product tree over program
//! rows. Its leaves open the register bits in the existing program slot.
use super::*;
use crate::subprotocols::tree;
use crate::zkvm::columns::{roles, ColumnMap};
use crate::zkvm::prover::cells::REG_BITS;
use crate::zkvm::prover::table::wvec::{w_offset, WFieldJ};
use crate::zkvm::witness::Planes;

const WIDTH: usize = REG_BITS as usize;
const VIEWS: [(ProgGroup, u32); 3] = [
    (ProgGroup::Read1Selector, REG_BITS),
    (ProgGroup::Read2Selector, REG_BITS),
    (ProgGroup::WriteSelector, REG_BITS),
];

pub(super) fn row_groups() -> impl Iterator<Item = &'static (ProgGroup, u32)> {
    GROUPS.iter().chain(&VIEWS)
}

pub(super) fn is_selector(group: ProgGroup) -> bool {
    port(group).is_some()
}

fn port(group: ProgGroup) -> Option<usize> {
    VIEWS.iter().position(|&(view, _)| view == group)
}

pub(super) fn take(pool: &mut Pool, public: &PublicJ) -> Result<Vec<ShoutClaimJ>> {
    let selectors = pool.take_addr();
    // Three read/write openings, followed by the second WA from Val evaluation.
    let expected = [(roles::RA1, 0), (roles::RA2, 1), (roles::WA, 2), (roles::WA, 2)];
    if selectors.len() != expected.len() {
        return Err(Error::Reject("register selector count"));
    }
    let mut claims = Vec::with_capacity(expected.len());
    for ((by, claim), (name, port)) in selectors.into_iter().zip(expected) {
        if by != tag::REGISTER || public.circuits.cpu.segments.get(name) != Some(&claim.bits)
            || claim.rho.len() != WIDTH || claim.point.len() != public.params.n
        {
            return Err(Error::Reject("register selector source or point"));
        }
        claims.push(ShoutClaimJ { group: VIEWS[port].0, eta: claim.rho, point: claim.point, value: claim.value });
    }
    Ok(claims)
}

// Compact planes 0..21 contain the three port words. Their program-slot
// coordinates are the original ROM0 field offsets and the effective WD field.
fn program_columns(w_f: usize) -> ColumnMap {
    let w_pc = w_f as u32 + 1;
    let bases = [
        (Segment::Rom0, w_offset(WFieldJ::Ra1, w_pc) as usize, 7),
        (Segment::Rom0, w_offset(WFieldJ::Ra2, w_pc) as usize, 7),
        (Segment::WriteAddress, 0, 3),
    ];
    ColumnMap::from_columns(bases.into_iter().flat_map(|(seg, start, log)| {
        (0..WIDTH).map(move |i| (Poly::Virtual(seg), start + i, log))
    }))
}

fn program_planes(table: &TableJ) -> Planes {
    let stride = WIDTH * 3;
    let words = table.rows().len() / 64;
    let mut planes = vec![0; words * stride];
    planes.par_chunks_mut(stride).zip(table.rows().par_chunks_exact(64)).for_each(|(chunk, rows)| {
        for (i, row) in rows.iter().enumerate() {
            for (bits, mut address) in chunk.chunks_exact_mut(WIDTH).zip([row.ra1, row.ra2, row.write_address()]) {
                while address != 0 {
                    bits[address.trailing_zeros() as usize] |= 1 << i;
                    address &= address - 1;
                }
            }
        }
    });
    Planes::dense(stride, words, planes)
}

fn roots(claims: &[ShoutClaimJ], out: &CoreOut) -> Result<Vec<EqAddrClaim>> {
    let mut roots: Vec<EqAddrClaim> = Vec::new();
    for (claim, &value) in claims.iter().zip(&out.values) {
        if let Some(port) = port(claim.group) {
            // WA appears at two cycle points, but Shout finishes both at the
            // same row point and with the same register challenge.
            let bits = (port * WIDTH..(port + 1) * WIDTH).collect();
            if let Some(previous) = roots.iter().find(|r| r.bits == bits && r.rho == claim.eta) {
                if previous.value != value {
                    return Err(Error::Reject("inconsistent register selector at the bytecode point"));
                }
                continue;
            }
            roots.push(EqAddrClaim { bits, rho: claim.eta.clone(), point: out.r_k.clone(), value });
        }
    }
    Ok(roots)
}

fn slots(claims: &[ShoutClaimJ], out: &CoreOut, leaves: Vec<Claim>) -> Result<Vec<SlotClaim>> {
    let mut slots = slot_claims(claims, out);
    for leaf in leaves {
        let group = match leaf.poly {
            Poly::Virtual(Segment::Rom0) => ProgGroup::Rom0,
            Poly::Virtual(Segment::WriteAddress) => ProgGroup::WriteAddress,
            _ => return Err(Error::Reject("register program leaf")),
        };
        slots.push(SlotClaim { poly: SlotPoly::Program(group), point: leaf.point, value: leaf.value });
    }
    Ok(slots)
}

pub(super) fn prove_slots<P: ProverJ>(tr: &mut P, table: &TableJ, claims: &[ShoutClaimJ], out: &CoreOut) -> Result<Vec<SlotClaim>> {
    let roots = roots(claims, out)?;
    let leaves = tree::prove(tr, &program_planes(table), &program_columns(out.r_k.len()), &roots)?;
    slots(claims, out, leaves)
}

pub(super) fn verify_slots<V: VerifierJ>(tr: &mut V, claims: &[ShoutClaimJ], out: &CoreOut) -> Result<Vec<SlotClaim>> {
    let roots = roots(claims, out)?;
    let leaves = tree::verify(tr, &program_columns(out.r_k.len()), &roots)?;
    slots(claims, out, leaves)
}

#[cfg(all(test, feature = "pcs-whir"))]
mod tests {
    use super::*;
    use crate::zkvm::prover::table::wvec::RowJ;

    #[test]
    fn committed_selector_openings_bind_effective_addresses() {
        let rows = vec![
            RowJ { ra1: 127, ra2: 45, wd: 65, mode: 1, ..Default::default() },
            RowJ { ra1: 18, ra2: 7, wd: 99, ..Default::default() },
            RowJ { ra1: 81, wd: 91, mop: 1, ..Default::default() },
        ];
        let table = TableJ::from_rows(8, rows, 3, 0);
        let mut rng = TestRng(9107);
        let rho = rng.ks(WIDTH);
        let rk = rng.ks(table.w_f as usize);
        let claims: Vec<_> = [0, 1, 2, 2].into_iter().map(|port| ShoutClaimJ {
            group: VIEWS[port].0, eta: rho.clone(), point: vec![zero(); 9], value: zero(),
        }).collect();
        let mut out = CoreOut {
            values: column_values(&table, &claims, &FactoredEq::new(&rk)),
            r_k: rk, r_t: Vec::new(), ra: zero(),
        };
        let eq = eq_table(&rho);
        let row_weights = eq_table(&out.r_k);
        // The store-like row names wd=99 in raw bytecode but selects cell zero.
        let expected = eq[0] + row_weights[0] * (eq[65] + eq[0]) + row_weights[2] * (eq[91] + eq[0]);
        assert_eq!(out.values[2], expected);
        let mut p = jt::prover(b"program selector openings");
        let slots = prove_slots(&mut p, &table, &claims, &out).unwrap();
        let mut v = jt::verifier(b"program selector openings", p.narg());
        assert_eq!(verify_slots(&mut v, &claims, &out).unwrap(), slots);
        assert_eq!(slots.len(), 3 * WIDTH);
        for slot in slots {
            let SlotPoly::Program(group) = slot.poly else { panic!("expected a program opening") };
            let (field, point) = slot.point.split_at(group_vars(group) as usize);
            let bit = field.iter().enumerate().fold(0, |bit, (i, x)| bit | (usize::from(*x == one()) << i));
            let value = eq_table(point).iter().enumerate().filter(|(row, _)| table.group(group, *row) >> bit & 1 != 0)
                .fold(zero(), |sum, (_, weight)| sum + *weight);
            assert_eq!(slot.value, value);
        }
        for i in 0..3 {
            let mut forged = out.clone();
            forged.values[i] += one();
            if i == 2 {
                forged.values[3] = forged.values[2];
            }
            let mut v = jt::verifier(b"program selector openings", p.narg());
            assert!(verify_slots(&mut v, &claims, &forged).is_err());
        }
        out.values[3] += one();
        let mut v = jt::verifier(b"program selector openings", p.narg());
        assert!(verify_slots(&mut v, &claims, &out).is_err());
    }
}
