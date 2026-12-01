//! Next and the kind-1 boundary (README 5.2
//! as amended; J13.3: μ = (pc, pc_hi, cause, halt); J5.7: pc(0) = the entry coordinate, halt(T − 1) = 0, and the
//! known-value claim rom.halt_ok(T − 1) = 1, pushed for Shout). Takes NextPc, NextPcHi, NextCause, NextHalt; pushes, under
//! [`tag::NEXT`], the Mosaic claims (D.pc, D.pc_hi, D.cause, D.halt at r′, then the boundary's) and rom0's halt_ok claim.
//!
//! The reduction is `crate::next::{prove_k1, verify_k1}`; this file reads its inputs from the parts: D's z columns from
//! the kind-1 CPU circuit (J4k), w_hi from the key's w_f (`table::w_hi`, J9.1), pc_F = e_entry − code_base (J5.7; the
//! key's P_entry holds) and halt_ok's rom0 column (`wvec::w_offset`, J9.1's W order).

use crate::columns::roles;
use crate::next::{self, BoundaryK1, NextOutK1, PartK1};
use crate::protocol::{Claim, Error, Result, Segment};
use crate::jolt_mode::table::{self, wvec, wvec::WFieldJ};
use crate::jolt_mode::types::{tag, Claims, Pool, PublicJ, WitnessJ};
use crate::jolt_mode::{ProverJ, VerifierJ, RAM_START};

/// D.pc_hi's z block in the kind-1 CPU circuit (J9.1 `direct.state.pc_hi`; the circuit's segment name, J4k's).
pub const PC_HI: &str = "c0.state.pc_hi";

/// The virtual segments Next takes, in μ's order.
const SEGMENTS: [Segment; 4] = [Segment::NextPc, Segment::NextPcHi, Segment::NextCause, Segment::NextHalt];


/// The parts and the boundary data of the stage, from the public parts.
fn setup(pub_: &PublicJ) -> Result<(Vec<PartK1>, BoundaryK1)> {
    let seg = |name: &str| pub_.circuits.cpu.segments.get(name).cloned().ok_or(Error::Reject("next: a D block is missing from the circuit"));
    let w_pc = pub_.key.w_f + 1;
    let w_hi = table::w_hi(w_pc) as usize;
    let pc_hi = if w_hi == 0 { Vec::new() } else { seg(PC_HI)? };
    if pc_hi.len() != w_hi {
        return Err(Error::Reject("next: D.pc_hi's width is not w_hi"));
    }
    let parts = next::parts_k1(seg(roles::PC)?, pc_hi, seg(roles::CAUSE)?, seg(roles::HALT)?);
    let entry = pub_.key.entry.checked_sub(RAM_START).ok_or(Error::Reject("next: entry below code_base"))?;
    let halt_ok_col = wvec::w_offset(WFieldJ::HaltOk, w_pc) as usize;
    Ok((parts, BoundaryK1 { entry, halt_ok_col }))
}

fn take(pool: &mut Pool) -> Vec<Claim> {
    pool.take(&SEGMENTS).into_iter().map(|(_, c)| c).collect()
}

fn push(pool: &mut Pool, out: NextOutK1) {
    let mut claims = out.claims;
    claims.push(out.halt_ok);
    pool.push(tag::NEXT, Claims { claims, ..Claims::default() });
}

pub fn prove<P: ProverJ>(tr: &mut P, pub_: &PublicJ, wit: &WitnessJ, pool: &mut Pool) -> Result<()> {
    let (parts, boundary) = setup(pub_)?;
    let inputs = take(pool);
    let out = next::prove_k1(tr, &wit.cpu.planes(), pub_.params.n, &parts, &inputs, &boundary)?;
    push(pool, out);
    Ok(())
}

pub fn verify<V: VerifierJ>(tr: &mut V, pub_: &PublicJ, pool: &mut Pool) -> Result<()> {
    let (parts, boundary) = setup(pub_)?;
    let shape: Vec<_> = parts.iter().map(|p| (p.seg, p.comp)).collect();
    let inputs = take(pool);
    let out = next::verify_k1(tr, pub_.params.n, &shape, &inputs, &boundary)?;
    push(pool, out);
    Ok(())
}
