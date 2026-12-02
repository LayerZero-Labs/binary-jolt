use super::*;
use crate::zkvm::prover::table::wvec::RowJ;
use crate::zkvm::prover::table::TableJ;
use std::sync::RwLockReadGuard;

/// What the Routers read from the Jolt code table: the row the fetch coordinate pc_F selects (J9.1).
pub trait FetchTable: Sync {
    fn row_at(&self, pc_f: u64) -> &RowJ;
}

impl FetchTable for TableJ {
    fn row_at(&self, pc_f: u64) -> &RowJ {
        self.fetch(pc_f)
    }
}

fn check_lengths(t: usize, planes: &Planes) {
    assert!(t.is_power_of_two() && t >= 64 && planes.words * 64 == t, "trace and witness of 2^n >= 64 cycles");
}

/// The shift and load rows of every cycle t, as columns: q_kind and q_ld of the table row at `pc_f(t)`; xa, the
/// amount bits and the offset bits from the planes; ramrv from the trace column (held while the rows live).
pub fn shift_load_rows<'a, C: RouterColumns + ?Sized, T: FetchTable + ?Sized>(
    cols: &C,
    table: &T,
    pc_f: impl Fn(usize) -> u64 + Sync,
    ramrv: RwLockReadGuard<'a, Vec<u64>>,
    planes: &Planes,
) -> (ShiftCols, LoadCols<'a>) {
    let _ph = crate::runtime::measure::span("router.rows.kind1");
    let t = ramrv.len();
    check_lengths(t, planes);
    let (mut sh_small, mut ld_small, mut xa_col) = (Vec::<u16>::with_capacity(t), Vec::<u16>::with_capacity(t), crate::runtime::pool::storage::<u64>(t));
    let (mut xc, mut am, mut oc) = (cols.xa().to_vec(), cols.amount().to_vec(), cols.offset().to_vec());
    let rd = planes.reader(&mut [&mut xc, &mut am, &mut oc]);
    sh_small.spare_capacity_mut()[..t]
        .par_chunks_mut(64)
        .zip(ld_small.spare_capacity_mut()[..t].par_chunks_mut(64))
        .zip(xa_col.spare_capacity_mut()[..t].par_chunks_mut(64))
        .enumerate()
        .for_each_init(|| rd.buf(), |buf, (w, ((ss, ls), xs))| {
            let cw = rd.chunk(w, buf);
            let (xa, b, off) = (chunk_bits(cw, &xc), chunk_bits(cw, &am), chunk_bits(cw, &oc));
            for u in 0..ss.len() {
                let row = table.row_at(pc_f(64 * w + u));
                ss[u].write(row.q_kind as u16 | ((b[u] as u8 as u16) << 8));
                ls[u].write(row.q_ld as u16 | ((off[u] as u8 as u16) << 8));
                xs[u].write(xa[u]);
            }
        });
    // SAFETY: every 64-cycle chunk of the three columns was written in full above.
    unsafe {
        sh_small.set_len(t);
        ld_small.set_len(t);
        xa_col.set_len(t);
    }
    (ShiftCols { small: sh_small, xa: xa_col }, LoadCols { small: ld_small, ramrv })
}

/// The store rows of every cycle t, as columns: q_st of the table row at `pc_f(t)` (P2′: below 16); g and the
/// offset bits and rv2 from the planes; ramrv and Inc_ram from the trace columns.
pub fn store_rows<'a, C: RouterColumns + ?Sized, T: FetchTable + ?Sized>(
    cols: &C,
    table: &T,
    pc_f: impl Fn(usize) -> u64 + Sync,
    ramrv: RwLockReadGuard<'a, Vec<u64>>,
    inc_ram: &'a [u64],
    planes: &Planes,
) -> StoreCols<'a> {
    let _ph = crate::runtime::measure::span("router.rows.store.kind1");
    let t = ramrv.len();
    check_lengths(t, planes);
    assert_eq!(inc_ram.len(), t, "Inc_ram: one word per cycle");
    assert_eq!(cols.rv2().len(), 64, "c0.rv2: 64 columns");
    // Bits 0..3: offset, bit 3: memory_access.
    let (mut bits, mut rv2c): (Vec<usize>, Vec<usize>) = (cols.offset().iter().copied().chain([cols.memory_access()]).collect(), cols.rv2().to_vec());
    let rd = planes.reader(&mut [&mut bits, &mut rv2c]);
    let (mut small, mut rv2_col) = (Vec::<u8>::with_capacity(t), crate::runtime::pool::storage::<u64>(t));
    small.spare_capacity_mut()[..t].par_chunks_mut(64).zip(rv2_col.spare_capacity_mut()[..t].par_chunks_mut(64)).enumerate().for_each_init(
        || rd.buf(),
        |buf, (w, (ss, rs))| {
            let cw = rd.chunk(w, buf);
            let (v, rv2) = (chunk_bits(cw, &bits), chunk_bits(cw, &rv2c));
            for u in 0..ss.len() {
                let q_st = table.row_at(pc_f(64 * w + u)).q_st;
                assert!(q_st < 16, "q_st: 4 bits (P2′)");
                ss[u].write((v[u] >> 3 & 1) as u8 | ((v[u] & 7) as u8) << 1 | q_st << 4);
                rs[u].write(rv2[u]);
            }
        },
    );
    // SAFETY: every 64-cycle chunk of both columns was written in full above.
    unsafe {
        small.set_len(t);
        rv2_col.set_len(t);
    }
    StoreCols { small, rv2: rv2_col, ramrv, inc_ram }
}
