//! The window W_L = [io_start, io_start + 2^(L+3)) and its window indices (J6.1), and the per-program
//! bounds L_lo(Π), L_hi(Π) (J14.1).
//!
//! A byte address a that is a multiple of 8 has window index k(a) = (a - io_start)/8. Every boundary of Jolt's layout
//! (J5.3) is a multiple of 8 except stack_end and heap_end; the text range need not be 8-aligned either. The indices
//! follow J6.1's table exactly:
//! - k_t0 = ⌊(text_start - io_start)/8⌋, k_t1 = ⌈(text_end - io_start)/8⌉: every doubleword that overlaps the text;
//! - k_c0 = ⌊(stack_end - io_start)/8⌋, k_c1 = ⌈(stack_end + 128 - io_start)/8⌉: the doublewords that
//!   overlap the canary;
//! - k_h = ⌈(heap_end - io_start)/8⌉ = k_ram + `Layout::ram_doublewords`: the first doubleword at or above
//!   ⌈heap_end⌉₈.

use crate::zkvm::jolt_eei::layout::{Layout, STACK_CANARY};
use crate::zkvm::prover::params::Refusal;
use crate::zkvm::prover::{L_MAX, L_MIN, RAM_START};

/// Window indices of the layout (J6.1's table), in doublewords from io_start.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Window {
    pub io_start: u64,
    /// L: the window has 2^L doublewords.
    pub l: u32,
    pub k_in: u64,
    pub k_out: u64,
    pub k_ioend: u64,
    pub k_ram: u64,
    pub k_t0: u64,
    pub k_t1: u64,
    pub k_c0: u64,
    pub k_c1: u64,
    pub k_h: u64,
}

/// The least L with 2^L >= x (x >= 1).
fn ceil_log2(x: u64) -> u32 {
    if x <= 1 {
        0
    } else {
        64 - (x - 1).leading_zeros()
    }
}

/// The window indices that do not depend on L, after J14's admission checks on the layout and the text.
fn indices(layout: &Layout, text: (u64, u64)) -> Result<Window, Refusal> {
    let io_start = layout.io_start();
    let refuse = |row: &'static str, why: String| Refusal { row, why };
    // Jolt's io_start > 0 gives an io block of at most 2^30 bytes (J5.3); the I/O boundaries are multiples of 8.
    if io_start == 0 || io_start % 8 != 0 || io_start > RAM_START {
        return Err(refuse("Π4", format!("io_start {io_start:#x} is not a positive multiple of 8 below RAM_START")));
    }
    let (text_start, text_end) = text;
    if !(RAM_START <= text_start && text_start < text_end && text_end <= layout.stack_end) {
        return Err(refuse("Π1", format!("text [{text_start:#x}, {text_end:#x}) is not inside the program image")));
    }
    let k = |a: u64| (a - io_start) / 8;
    let k_up = |a: u64| (a - io_start).div_ceil(8);
    let k_h = k_up(layout.heap_end);
    // J14 Π4: span <= 2^32 doublewords (L <= 32).
    if k_h > 1u64 << L_MAX {
        return Err(refuse("Π4", format!("span of {k_h} doublewords exceeds 2^{L_MAX}")));
    }

    let w = Window {
        io_start,
        l: 0,
        k_in: k(layout.input_start),
        k_out: k(layout.output_start),
        k_ioend: k(layout.output_end),
        k_ram: k(RAM_START),
        k_t0: k(text_start),
        k_t1: k_up(text_end),
        k_c0: k(layout.stack_end),
        k_c1: k_up(layout.stack_end + STACK_CANARY),
        k_h,
    };
    // Text lies inside the image. Its last word may overlap the start of the canary.
    debug_assert_eq!(w.k_ioend, k(layout.io_end));
    if !(w.k_ioend <= w.k_ram && w.k_ram <= w.k_t0 && w.k_t0 < w.k_t1 && w.k_t1 <= k_up(layout.stack_end) && w.k_c1 <= w.k_h) {
        return Err(refuse("Π3", format!("layout indices out of order: {w:?}")));
    }
    Ok(w)
}

impl Window {
    /// The window of a layout and text range at L, refused outside [L_lo(Π), L_hi(Π)] (J14 S2).
    pub fn new(layout: &Layout, text: (u64, u64), l: u32) -> Result<Window, Refusal> {
        let (lo, largest) = Self::largest(layout, text)?;
        let hi = largest.l;
        if l < lo || l > hi {
            return Err(Refusal { row: "S2", why: format!("L = {l} outside [L_lo, L_hi] = [{lo}, {hi}]") });
        }
        Ok(Window { l, ..largest })
    }

    /// (L_lo(Π), L_hi(Π)) of J14.1: L_lo covers every word of the program image (the window covers the io block and the program
    /// image), L_hi = max(L_lo, ⌈log2 k_h⌉) <= 32 (the window can cover everything up to the heap end).
    pub fn bounds(layout: &Layout, text: (u64, u64)) -> Result<(u32, u32), Refusal> {
        Self::largest(layout, text).map(|(lo, largest)| (lo, largest.l))
    }

    /// The lowest permitted L and the full window used before the execution trace is sized.
    pub(in crate::zkvm::prover) fn largest(layout: &Layout, text: (u64, u64)) -> Result<(u32, Window), Refusal> {
        let w = indices(layout, text)?;
        // The image and the canary can share a word. Include that word in the minimum window.
        let image_end = (layout.stack_end - w.io_start).div_ceil(8);
        let lo = L_MIN.max(ceil_log2(image_end));
        let hi = lo.max(ceil_log2(w.k_h));
        debug_assert!(hi <= L_MAX, "checked by the span bound");
        Ok((lo, Window { l: hi, ..w }))
    }

    /// The number of doublewords in the window, 2^L.
    pub fn words(&self) -> u64 {
        1u64 << self.l
    }

    /// k(a) for a byte address a: `Some` iff a lies in the window (Lemma W; outside it an access is unsatisfiable).
    /// The index is that of the doubleword holding a.
    pub fn index(&self, a: u64) -> Option<u64> {
        let s = a.wrapping_sub(self.io_start);
        (s >> (self.l + 3) == 0).then_some(s >> 3)
    }
}
