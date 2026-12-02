//! The shift, load and store Routers' semantics on 64-bit words (the guest datapath's operations).

#[inline(always)]
fn sx32(v: u64) -> u64 {
    v as u32 as i32 as i64 as u64
}

/// Universal shift Router (onecycle_router.apply): XOR over set kind bits of the route of kind h
/// by amount b & 63 (W kinds: b & 31, low word in, sign-extended out).
#[inline(always)]
pub fn shift_route(q_kind: u8, b: u64, x: u64) -> u64 {
    let mut y = 0;
    let mut q = q_kind;
    let s = (b & 63) as u32;
    let a = s & 31;
    while q != 0 {
        y ^= match q.trailing_zeros() {
            0 => x << s,
            1 => x >> s,
            2 => ((x as i64) >> s) as u64,
            3 => sx32(((x as u32) << a) as u64),
            4 => sx32(((x as u32) >> a) as u64),
            5 => ((x as u32 as i32) >> a) as i64 as u64,
            _ => 0, // padded kinds 6, 7
        };
        q &= q - 1;
    }
    y
}

/// Load Router (datapath.apply_load_router): kinds LB, LH, LW, LD, LBU, LHU, LWU at byte offset a.
/// Bit o < w reads source 8a + o; LB/LH/LW fill o >= w from 8a + w - 1; sources >= 64 are absent.
#[inline(always)]
pub fn load_route(xm: u64, q_ld: u8, a: u32) -> u64 {
    const WIDTH: [u32; 7] = [8, 16, 32, 64, 8, 16, 32];
    let base = 8 * a;
    let mut y = 0;
    let mut q = q_ld & 0x7f;
    while q != 0 {
        let h = q.trailing_zeros() as usize;
        let w = WIDTH[h];
        let mask = if w == 64 { u64::MAX } else { (1u64 << w) - 1 };
        let mut v = (xm >> base) & mask;
        if h < 3 && base + w - 1 < 64 && (xm >> (base + w - 1)) & 1 == 1 {
            v |= !mask;
        }
        y ^= v;
        q &= q - 1;
    }
    y
}

/// Store Router (datapath.apply_store_router): kinds SB, SH, SW, SD at byte offset a. Output bit
/// o in [8a, min(8a + w, 64)) is old[o] ^ src[o - 8a]; every other bit is zero.
#[inline(always)]
pub fn store_route(xm: u64, xs: u64, q_st: u8, a: u32) -> u64 {
    const WIDTH: [u32; 4] = [8, 16, 32, 64];
    let lo = 8 * a;
    let mut y = 0;
    let mut q = q_st & 0xf;
    while q != 0 {
        let w = WIDTH[q.trailing_zeros() as usize].min(64 - lo);
        let window = if w == 64 { u64::MAX } else { ((1u64 << w) - 1) << lo };
        y ^= (xm ^ (xs << lo)) & window;
        q &= q - 1;
    }
    y
}
