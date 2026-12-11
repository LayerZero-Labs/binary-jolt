//! Committed compact Keccak tables in protected guest memory.
use super::types::PublicJ;
use crate::protocol::*;
#[cfg(feature = "pcs-flock")]
use crate::zkvm::columns::Component;
use crate::zkvm::statement::digest_framed;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum Module {
    KeccakShout = 4,
    KeccakCheckedStore = 5,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Table {
    pub module: Module,
    pub byte_offset: usize,
    pub log_entries: u8,
}

impl Table {
    pub(super) fn log_bytes(self) -> usize {
        usize::from(self.log_entries) + 9
    }

    #[cfg(feature = "pcs-flock")]
    pub(super) fn component_claim(self, log_u: usize, mut point: Vec<K>, value: K) -> Claim {
        let size = self.log_bytes();
        point.extend(bits_point(self.byte_offset >> size, log_u - size));
        Claim {
            poly: Poly::Committed(Component::U),
            point,
            value,
        }
    }
}

pub(super) fn instance(base: [u8; 32], tables: &[Table]) -> [u8; 32] {
    if tables.is_empty() {
        return base;
    }
    let mut desc = Vec::new();
    for t in tables {
        desc.push(t.module as u8);
        desc.extend_from_slice(&(t.byte_offset as u64).to_le_bytes());
        desc.push(t.log_entries);
    }
    digest_framed(
        b"nullstar/cpu-module-tables/compact-keccak-lane/v1",
        &[&base, &desc],
    )
}

pub(super) fn validate(public: &PublicJ) -> Result<()> {
    if let Some(t) = public.table {
        if public.modules != t.modules {
            return Err(Error::Reject("program requires its CPU module tables"));
        }
    } else if !public.modules.is_empty() {
        return Err(Error::Reject(
            "module profile requires a full program table",
        ));
    }
    if public.modules.is_empty() {
        return Ok(());
    }
    #[cfg(feature = "pcs-flock")]
    super::keccak_shout::validate(public)?;
    #[cfg(not(feature = "pcs-flock"))]
    if !public.modules.is_empty() {
        return Err(Error::Reject("compact Keccak requires Flock"));
    }
    let mut previous_end = 0;
    for &t in public.modules {
        let d = public
            .statement
            .d_u
            .ok_or(Error::Reject("module requires committed advice"))?;
        if t.log_bytes() > usize::from(d) || usize::from(d) >= usize::BITS as usize - 3 {
            return Err(Error::Reject("module table size"));
        }
        let size = 1usize << t.log_bytes();
        let end = t
            .byte_offset
            .checked_add(size)
            .ok_or(Error::Reject("module table overflow"))?;
        if t.byte_offset < previous_end || t.byte_offset % size != 0 || end > 1usize << d {
            return Err(Error::Reject("module table placement"));
        }
        previous_end = end;
    }
    Ok(())
}

/// Extend the ordinary trace slot with just the private columns required by the
/// program profile. Both sides derive the same offsets before commitment.
#[cfg(feature = "pcs-flock")]
pub(crate) fn layout<B: crate::pcs::Pcs>(
    p: &PublicJ,
    mut slots: super::slots::SlotLayout,
) -> std::result::Result<super::slots::SlotLayout, super::params::Refusal> {
    use super::{keccak_shout, params::Refusal, slots::committed_log};
    use crate::pcs::{Layout, Lifetime, Role, TRACE};
    let order = if let Some(t) = keccak_shout::descriptor(p) {
        let log = t.log_entries as usize;
        vec![
            (keccak_shout::ROUND_TAIL as usize, 6 + log),
            (keccak_shout::ROUND_FIELD as usize, 9 + log),
        ]
    } else {
        return Ok(slots);
    };
    let g = &mut slots.g;
    for (i, dim) in order {
        let log = 6 + dim;
        let size = 1usize << log;
        let base = g.used_bits.next_multiple_of(size);
        g.placed.push((Component::KeccakWord(i as u8), base, log));
        g.used_bits = base + size;
    }
    g.n_g = g.used_bits.next_power_of_two().ilog2() as usize;
    let fail = |e: crate::pcs::PcsError| Refusal {
        row: "Keccak",
        why: e.to_string(),
    };
    let mut specs = slots.pcs.slots().to_vec();
    let trace = specs.iter_mut().find(|s| s.id == TRACE).unwrap();
    trace.log_carriers =
        committed_log::<B>(TRACE, Role::Trace, Lifetime::Proof, g.n_g as u32).map_err(fail)?;
    slots.pcs = Layout::new(specs).map_err(fail)?;
    B::params(&slots.pcs).map_err(fail)?;
    Ok(slots)
}
