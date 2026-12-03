//! Next and the Jolt boundary (README 5.2
//! as amended; J13.3: μ = (pc, pc_hi); J5.7: pc(0) = the entry coordinate, and the
//! final ROM claim for the public success or panic exit, pushed for Shout). Takes NextPc and NextPcHi; pushes, under
//! [`tag::NEXT`], the Mosaic claims (D.pc and D.pc_hi at r′, then the boundary's) and rom0's exit claim.
//!
//! The reduction is `crate::subprotocols::next::{prove, verify}`; this file reads its inputs from the parts: D's z columns from
//! the Jolt CPU circuit, w_hi from the key's w_f (`circuit::jolt::w_hi`, J9.1), pc_F = e_entry − code_base (J5.7; the
//! key's P_entry holds) and the selected exit flag's rom0 column (`wvec::w_offset`, J9.1's W order).

use crate::zkvm::columns::roles;
use crate::subprotocols::next::{self, Boundary, NextOut, Part};
use crate::protocol::{Claim, Error, Result, Segment};
use crate::zkvm::prover::table::{wvec, wvec::WFieldJ};
use crate::zkvm::prover::types::{tag, Claims, Pool, PublicJ, WitnessJ};
use crate::zkvm::prover::{ProverJ, VerifierJ, RAM_START};

/// D.pc_hi's z block in the Jolt CPU circuit (J9.1 `direct.state.pc_hi`; the circuit's segment name, J4k's).
pub const PC_HI: &str = "c0.state.pc_hi";

/// The virtual segments Next takes, in μ's order.
const SEGMENTS: [Segment; 2] = [Segment::NextPc, Segment::NextPcHi];


/// The parts and the boundary data of the stage, from the public parts.
fn setup(pub_: &PublicJ) -> Result<(Vec<Part>, Boundary)> {
    let seg = |name: &str| pub_.circuits.cpu.segments.get(name).cloned().ok_or(Error::Reject("next: a D block is missing from the circuit"));
    let w_pc = pub_.key.w_f + 1;
    let w_hi = crate::zkvm::circuit::jolt::w_hi(w_pc as usize);
    let pc_hi = if w_hi == 0 { Vec::new() } else { seg(PC_HI)? };
    if pc_hi.len() != w_hi {
        return Err(Error::Reject("next: D.pc_hi's width is not w_hi"));
    }
    let parts = next::parts_for_columns(seg(roles::PC)?, pc_hi);
    let entry = pub_.key.entry.checked_sub(RAM_START).ok_or(Error::Reject("next: entry below code_base"))?;
    // Both halt opcodes lower to an inert self-loop. The last ROM opening
    // selects the opcode required by the public exit status.
    let halt = if pub_.statement.panic { WFieldJ::Ebreak } else { WFieldJ::HaltOk };
    let halt_ok_col = wvec::w_offset(halt, w_pc) as usize;
    Ok((parts, Boundary { entry, halt_ok_col }))
}

fn take(pool: &mut Pool) -> Vec<Claim> {
    pool.take(&SEGMENTS).into_iter().map(|(_, c)| c).collect()
}

fn push(pool: &mut Pool, out: NextOut) {
    let mut claims = out.claims;
    claims.push(out.halt_ok);
    pool.push(tag::NEXT, Claims { claims, ..Claims::default() });
}

pub fn prove<P: ProverJ>(tr: &mut P, pub_: &PublicJ, wit: &WitnessJ, pool: &mut Pool) -> Result<()> {
    let (parts, boundary) = setup(pub_)?;
    let inputs = take(pool);
    let out = next::prove(tr, &wit.cpu.planes(), pub_.params.n, &parts, &inputs, &boundary)?;
    push(pool, out);
    Ok(())
}

pub fn verify<V: VerifierJ>(tr: &mut V, pub_: &PublicJ, pool: &mut Pool) -> Result<()> {
    let (parts, boundary) = setup(pub_)?;
    let shape: Vec<_> = parts.iter().map(|p| (p.seg, p.comp)).collect();
    let inputs = take(pool);
    let out = next::verify(tr, pub_.params.n, &shape, &inputs, &boundary)?;
    push(pool, out);
    Ok(())
}
