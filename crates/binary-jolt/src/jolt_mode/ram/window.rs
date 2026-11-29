//! The window W_L = [io_start, io_start + 2^(L+3)) and its window indices (J6.1), and the per-program
//! bounds L_lo(Π), L_hi(Π) (J14.1).
//!
//! A byte address a that is a multiple of 8 has window index k(a) = (a - io_start)/8. Every boundary of Jolt's layout
//! (J5.3) is a multiple of 8 except stack_end and heap_end; the text range need not be 8-aligned either. The indices
//! follow J6.1's table exactly:
//! - k_t0 = ⌊(text_start - io_start)/8⌋, k_t1 = ⌈(text_end - io_start)/8⌉: every doubleword that overlaps the text;
//! - k_c0 = ⌈(stack_end - io_start)/8⌉, k_c1 = ⌈(stack_end + 128 - io_start)/8⌉: the canary doublewords d with
//!   stack_end <= d < stack_end + 128;
//! - k_h = ⌈(heap_end - io_start)/8⌉ = k_ram + `Layout::ram_doublewords`: the first doubleword at or above
//!   ⌈heap_end⌉₈.

use crate::jolt_eei::layout::{Layout, STACK_CANARY};
use crate::jolt_mode::params::Refusal;
use crate::jolt_mode::{L_MAX, L_MIN, RAM_START};

/// Window indices of the layout (J6.1's table), in doublewords from io_start.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Window {
    pub io_start: u64,
    /// L: the window has 2^L doublewords.
    pub l: u32,
    pub k_in: u64,
    pub k_out: u64,
    pub k_pan: u64,
    pub k_term: u64,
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
    let k_pan = k(layout.panic);
    let w = Window {
        io_start,
        l: 0,
        k_in: k(layout.input_start),
        k_out: k(layout.output_start),
        k_pan,
        k_term: k_pan + 1,
        k_ioend: k_pan + 2,
        k_ram: k(RAM_START),
        k_t0: k(text_start),
        k_t1: k_up(text_end),
        k_c0: k_up(layout.stack_end),
        k_c1: k_up(layout.stack_end + STACK_CANARY),
        k_h,
    };
    // J6.1: k_ioend <= k_ram <= k_t0 < k_t1 <= k_c0 (the I/O block below RAM, the text inside the image).
    debug_assert_eq!(w.k_ioend, k(layout.io_end));
    if !(w.k_ioend <= w.k_ram && w.k_ram <= w.k_t0 && w.k_t0 < w.k_t1 && w.k_t1 <= w.k_c0 && w.k_c1 <= w.k_h) {
        return Err(refuse("Π3", format!("layout indices out of order: {w:?}")));
    }
    Ok(w)
}

impl Window {
    /// The window of a layout and text range at L, refused outside [L_lo(Π), L_hi(Π)] (J14 S2).
    pub fn new(layout: &Layout, text: (u64, u64), l: u32) -> Result<Window, Refusal> {
        let (lo, hi) = Self::bounds(layout, text)?;
        if l < lo || l > hi {
            return Err(Refusal { row: "S2", why: format!("L = {l} outside [L_lo, L_hi] = [{lo}, {hi}]") });
        }
        Ok(Window { l, ..indices(layout, text)? })
    }

    /// (L_lo(Π), L_hi(Π)) of J14.1: L_lo = max(17, ⌈log2 k_c0⌉) (the window covers the io block and the program
    /// image), L_hi = max(L_lo, ⌈log2 k_h⌉) <= 32 (the window can cover everything up to the heap end).
    pub fn bounds(layout: &Layout, text: (u64, u64)) -> Result<(u32, u32), Refusal> {
        let w = indices(layout, text)?;
        let lo = L_MIN.max(ceil_log2(w.k_c0));
        let hi = lo.max(ceil_log2(w.k_h));
        debug_assert!(hi <= L_MAX, "checked by the span bound");
        Ok((lo, hi))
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::jolt_eei::layout::MemConfig;

    /// The large-advice layout (the reference tracer's print, `jolt_eei::layout::tests`) with a text range inside it.
    fn large() -> (Layout, (u64, u64)) {
        let c = MemConfig {
            max_input_size: 112,
            max_trusted_advice_size: 8 << 20,
            max_untrusted_advice_size: 32 << 20,
            max_output_size: 0,
            stack_size: 0x40000,
            heap_size: 0x4000_0000,
            program_size: 2408496,
        };
        (Layout::new(&c).unwrap(), (RAM_START, RAM_START + 2_300_000))
    }

    #[test]
    fn large_indices_match_j6_1() {
        let (l, text) = large();
        // io block 2^23 doublewords, image up to stack_end 0x8024_C030: ⌈log2⌉ = 24; heap end: 28.
        assert_eq!(Window::bounds(&l, text).unwrap(), (24, 28));
        let w = Window::new(&l, text, 28).unwrap();
        assert_eq!(w.io_start, 0x7C00_0000);
        assert_eq!(w.k_ram, 1 << 23);
        assert_eq!(w.k_in, (0x7E80_0000 - 0x7C00_0000) / 8);
        assert_eq!((w.k_out, w.k_pan, w.k_term, w.k_ioend), (w.k_in + 14, w.k_in + 14, w.k_in + 15, w.k_in + 16));
        assert_eq!(w.k_c0, (0x8024_C030u64 - 0x7C00_0000).div_ceil(8));
        assert_eq!(w.k_c1, w.k_c0 + 16);
        assert_eq!(w.k_h, (0xC028_C0B0u64 - 0x7C00_0000).div_ceil(8));
        assert_eq!(w.k_h, w.k_ram + l.ram_doublewords());
        assert_eq!(Window::new(&l, text, 23).unwrap_err().row, "S2");
        assert_eq!(Window::new(&l, text, 29).unwrap_err().row, "S2");
    }

    #[test]
    fn floor_is_17_and_unaligned_ends_round_up() {
        // A tiny layout: no advice, 8-byte input and output, the image ends 4 bytes into a doubleword.
        let c = MemConfig {
            max_input_size: 8,
            max_trusted_advice_size: 0,
            max_untrusted_advice_size: 0,
            max_output_size: 8,
            stack_size: 64,
            heap_size: 4,
            program_size: 0x104,
        };
        let l = Layout::new(&c).unwrap();
        let text = (RAM_START, RAM_START + 0x102);
        assert_eq!(Window::bounds(&l, text).unwrap(), (17, 17));
        let w = Window::new(&l, text, 17).unwrap();
        assert_eq!(w.k_ram, 4);
        assert_eq!(w.k_t1, w.k_ram + 0x102u64.div_ceil(8));
        assert_eq!(w.k_c0, w.k_ram + 0x104u64.div_ceil(8));
        assert_eq!(w.k_c1, w.k_ram + (0x104u64 + 128).div_ceil(8));
        assert_eq!(w.k_h, w.k_ram + l.ram_doublewords());
    }

    #[test]
    fn index_is_lemma_w() {
        let (l, text) = large();
        let w = Window::new(&l, text, 28).unwrap();
        assert_eq!(w.index(w.io_start), Some(0));
        assert_eq!(w.index(w.io_start + 8 * ((1 << 28) - 1) + 7), Some((1 << 28) - 1));
        assert_eq!(w.index(w.io_start + 8 * (1 << 28)), None);
        assert_eq!(w.index(w.io_start - 1), None);
        assert_eq!(w.index(0), None);
        assert_eq!(w.index(u64::MAX), None);
    }

    #[test]
    fn text_outside_the_image_is_refused() {
        let (l, _) = large();
        assert_eq!(Window::bounds(&l, (RAM_START - 8, RAM_START + 8)).unwrap_err().row, "Π1");
        assert_eq!(Window::bounds(&l, (RAM_START, l.stack_end + 2)).unwrap_err().row, "Π1");
    }

    #[test]
    fn ceil_log2_edges() {
        assert_eq!((ceil_log2(1), ceil_log2(2), ceil_log2(3), ceil_log2(1 << 32), ceil_log2((1 << 32) + 1)), (0, 1, 2, 32, 33));
    }
}
