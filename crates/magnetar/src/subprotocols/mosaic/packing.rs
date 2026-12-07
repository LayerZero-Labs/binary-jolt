//! Pack the committed component planes into Mosaic carriers.

use super::LO;
use crate::zkvm::circuit::Circuit;
use crate::zkvm::columns::{Component, GLayout};
use crate::protocol::K;
use crate::zkvm::witness::{transpose64, Planes};
use rayon::prelude::*;

/// With a zero-initialized destination, all-zero blocks need no writes.
/// The bits of block `zb..zb + width` of `planes`, row-major (bit f of row u at f + width u), into
/// `region` (128-bit words; width a power of two <= 64 dividing 128, region covering every row).
fn pack_block(planes: &Planes, zb: usize, width: usize, region: &mut [u128]) {
    pack_block_prefix(planes, zb, width, planes.words * 64, region);
}

/// [`pack_block`] of the first `rows` rows only (a multiple of 64, `region` covering them): the general-row prefix of
/// the single M table (MR, MC1..MC4 on 2^ℓ_g rows). The rows beyond are zero (the assembly refuses a table where they
/// are not, `mtable::prefix::check_prefix`); debug builds check it here again.
fn pack_block_prefix(planes: &Planes, zb: usize, width: usize, rows: usize, region: &mut [u128]) {
    assert!(width.is_power_of_two() && width <= 64 && rows.is_multiple_of(64) && rows <= planes.words * 64);
    assert_eq!(region.len() * 128, rows * width, "the region covers the packed rows");
    let per_word = 128 / width;
    let columns: Vec<_> = (zb..zb + width).collect();
    let slots = planes.slots(&columns);
    debug_assert!(
        (rows / 64..planes.words).into_par_iter().all(|w| slots.iter().all(|&s| planes.stored_chunk(w)[s] == 0)),
        "block {zb} holds a nonzero bit beyond its first {rows} rows"
    );
    if width == 1 {
        let slot = slots[0];
        if let Some(mask) = planes.repeated_mask(zb) {
            if mask != 0 { region.fill(mask as u128 | ((mask as u128) << 64)); }
        } else {
            region.par_iter_mut().enumerate().for_each(|(w, out)| {
                *out = planes.stored_chunk(2 * w)[slot] as u128 | ((planes.stored_chunk(2 * w + 1)[slot] as u128) << 64);
            });
        }
        return;
    }
    let pack = |m: &mut [u64; 64], out: &mut [u128]| {
        transpose64(m);
        out.fill(0);
        for (u, &row) in m.iter().enumerate() {
            out[u / per_word] |= (row as u128) << ((u % per_word) * width);
        }
    };
    let carriers = width / 2;
    if let Some(masks) = columns.iter().map(|&y| planes.repeated_mask(y)).collect::<Option<Vec<_>>>() {
        let mut pattern = [0u64; 64];
        pattern[..width].copy_from_slice(&masks);
        let mut words = vec![0; carriers];
        pack(&mut pattern, &mut words);
        if words.iter().all(|&x| x == 0) { return; }
        region.par_chunks_mut(carriers * 256).for_each(|block| {
            for dst in block.chunks_exact_mut(carriers) {
                dst.copy_from_slice(&words);
            }
        });
        return;
    }
    let first = slots[0];
    let contiguous = slots.iter().copied().eq(first..first + width);
    region.par_chunks_mut(carriers).enumerate().for_each(|(chunk, out)| {
        let cw = planes.stored_chunk(chunk);
        let mut m = [0; 64];
        if contiguous {
            m[..width].copy_from_slice(&cw[first..first + width]);
        } else {
            for (dst, &s) in m.iter_mut().zip(&slots) {
                *dst = cw[s];
            }
        }
        if m[..width].iter().any(|&x| x != 0) {
            pack(&mut m, out);
        }
    });
}

/// The pair table's τ′ bits (P.T, bitz.md M16) into its region: block p.T of the pair planes.
fn pack_pairs(lay: &GLayout, pplanes: Option<&Planes>, region: &mut [u128]) {
    let pl = pplanes.expect("a layout with P.T needs the pair-table planes");
    assert_eq!(pl.words * 64, 1 << lay.lp);
    let c = Circuit::pair_table();
    let blk = c.blocks.iter().find(|b| Some(b.name.as_str()) == Component::PT.z_block()).expect("p.T");
    pack_block(pl, blk.base, blk.size, region);
}
/// Pack CPU columns, M tables and untrusted advice into their aligned regions in G.
#[allow(clippy::too_many_arguments)]
pub fn pack(
    lay: &GLayout,
    circ: &Circuit,
    planes: &Planes,
    inc_reg: &[u64],
    inc_ram: &[u64],
    mcirc: &Circuit,
    mplanes: &Planes,
    pplanes: Option<&Planes>,
    u: Option<&[u64]>,
) -> Vec<u128> {
    let (n, l) = (lay.n, lay.l);
    let t = 1usize << n;
    assert_eq!((inc_reg.len(), inc_ram.len()), (t, t), "one increment per cycle");
    assert_eq!(planes.words * 64, t);
    assert_eq!(mplanes.words * 64, if l == crate::subprotocols::mtable::NO_TABLE { 0 } else { 1 << l });
    let len = 1usize << (lay.n_g - LO);
    crate::runtime::pool::reserve(len * 16);
    let mut words = vec![0; len];
    let mut rest: &mut [u128] = &mut words;
    let mut at = 0usize;
    for &(comp, base, size) in &lay.placed {
        let (start, len) = (base / 128, ((1usize << size) / 128).max(1));
        let (_, tail) = rest.split_at_mut(start - at);
        let (region, tail) = tail.split_at_mut(len);
        rest = tail;
        at = start + len;
        let width = 1usize << comp.log_width();
        match comp {
            Component::IncReg | Component::IncRam => {
                let inc = if comp == Component::IncReg { inc_reg } else { inc_ram };
                const PAGE_WORDS: usize = 1024;
                region.par_chunks_mut(PAGE_WORDS).zip(inc.par_chunks(2 * PAGE_WORDS)).for_each(|(dst, src)| {
                    if src.iter().any(|&x| x != 0) {
                        for (word, pair) in dst.iter_mut().zip(src.chunks_exact(2)) {
                            *word = pair[0] as u128 | ((pair[1] as u128) << 64);
                        }
                    }
                });
            }
            Component::U => {
                let u = u.expect("a layout with U needs the untrusted-advice words");
                assert_eq!(u.len() * 64, 1 << size, "U holds 2^(d_U - 3) words of 64 bits");
                for (j, &word) in u.iter().enumerate() {
                    region[j / 2] |= (word as u128) << (64 * (j % 2));
                }
            }
            Component::PT => pack_pairs(lay, pplanes, region),
            Component::PcHi(_) => {
                let blk = circ.blocks.iter().find(|b| b.name == "direct.state.pc_hi").expect("the guest circuit's D.pc_hi block");
                assert_eq!(blk.size, width, "D.pc_hi's width");
                pack_block(planes, blk.base, width, region);
            }
            c => {
                let (pl, cc) = if c.is_m() { (mplanes, mcirc) } else { (planes, circ) };
                let blk = cc.blocks.iter().find(|b| Some(b.name.as_str()) == c.z_block()).expect("block");
                assert_eq!(blk.size, width);
                // MR, MC1..MC4 on the first 2^ℓ_g rows of the single table (J10.2); every other block on all its rows.
                pack_block_prefix(pl, blk.base, width, 1 << lay.row_vars(c), region);
            }
        }
    }
    words
}

/// Dense G as K values (test oracle only; 2^(n+8) entries).
pub fn dense_g(words: &[u128]) -> Vec<K> {
    let mut g = Vec::with_capacity(words.len() * 128);
    for &w in words {
        for j in 0..128 {
            g.push(K::from_raw((w >> j) & 1));
        }
    }
    g
}
