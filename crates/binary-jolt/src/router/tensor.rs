/// Universal shift kinds SLL64 SRL64 SRA64 SLLW SRLW SRAW (3 kind bits; 6, 7 are padding).
pub const SHIFT_KINDS: usize = 6;
/// Jolt's shift kinds: the six, then 6 = ROTR and 7 = ROTRW/REV8W (J11.4).
pub const SHIFT_KINDS_JOLT: usize = 8;
/// Kind 6 (ROTR).
pub const ROTR: usize = 6;
/// Kind 7 (ROTRW for s < 32, REV8W for s >= 32).
pub const ROTRW_REV8W: usize = 7;
/// The amount at which kind 7 is REV8W (J12.3; any s >= 32 is).
pub const REV8W_AMOUNT: u64 = 32;

/// R_sh(o, h, s, i) for the kind set `kinds`: the RV64IMAC protocol's [`shift_source`] for h < 6; for Jolt also
/// R_sh(o, 6, s, i) = [i = (o + s) mod 64], R_sh(o, 7, s, i) = [o < 32]·[i = (o + s) mod 32] for s < 32 and
/// [i = 32·floor(o/32) + 8·(3 - floor((o mod 32)/8)) + o mod 8] for s >= 32 (J11.4 item 2).
pub fn shift_source_k(o: usize, h: usize, s: usize) -> Option<usize> {
    match h {
        ROTR => Some((o + s) % 64),
        ROTRW_REV8W if s < 32 => (o < 32).then_some((o + s) % 32),
        ROTRW_REV8W => Some(32 * (o / 32) + 8 * (3 - (o % 32) / 8) + o % 8),
        _ => shift_source(o, h, s),
    }
}

/// rx for one cycle: the XOR over the set bits of `q_kind` of each kind's route of `x` by s = b & 63, i.e.
/// rx_o = XOR_h q_h · x[shift_source_k(o, h, s)]. For the historical RV64IMAC protocol it equals `exec::shift_route`; the Jolt
/// executor uses it for ROTR, ROTRW and REV8W rows.
pub fn shift_apply(q_kind: u8, b: u64, x: u64) -> u64 {
    let s = (b & 63) as usize;
    let mut y = 0u64;
    let mut q = q_kind;
    while q != 0 {
        let h = q.trailing_zeros() as usize;
        for o in 0..64 {
            if let Some(i) = shift_source_k(o, h, s) {
                y ^= ((x >> i) & 1) << o;
            }
        }
        q &= q - 1;
    }
    y
}

/// Load kinds LB LH LW LD LBU LHU LWU (3 kind bits; 7 is padding).
pub const LOAD_KINDS: usize = 7;
/// Store kinds SB SH SW SD (2 kind bits).
pub const STORE_KINDS: usize = 4;

/// R_sh(o, h, s, i) = 1 exactly at i = shift_source(o, h, s) (onecycle_router.source).
pub fn shift_source(o: usize, h: usize, s: usize) -> Option<usize> {
    if h >= SHIFT_KINDS {
        return None;
    }
    let width = if h < 3 { 64 } else { 32 };
    let a = s % width;
    let out = if h < 3 { o } else { o.min(31) };
    match h % 3 {
        0 => (out >= a).then(|| out - a),
        1 => (out + a < width).then_some(out + a),
        _ => Some((out + a).min(width - 1)),
    }
}

/// R_ld(o, x, h, a) = 1 exactly at x = load_source(o, h, a) (datapath.load_sources): bit o < w
/// reads 8a + o, LB/LH/LW fill o >= w from 8a + w - 1, and sources >= 64 are absent.
pub fn load_source(o: usize, h: usize, a: usize) -> Option<usize> {
    const BYTES: [usize; LOAD_KINDS] = [1, 2, 4, 8, 1, 2, 4];
    if h >= LOAD_KINDS {
        return None;
    }
    let (w, base) = (8 * BYTES[h], 8 * a);
    let x = if o < w {
        base + o
    } else if h < 3 {
        base + w - 1
    } else {
        return None;
    };
    (x < 64).then_some(x)
}

/// R_st(o, x, h, a) = 1 exactly at x = o (old word) and x = 64 + o - 8a (store source) for o in
/// the window [8a, min(8a + w, 64)) (datapath.store_sources).
pub fn store_sources(o: usize, h: usize, a: usize) -> Option<[usize; 2]> {
    const BYTES: [usize; STORE_KINDS] = [1, 2, 4, 8];
    let (lo, w) = (8 * a, 8 * BYTES[h]);
    (lo <= o && o < (lo + w).min(64)).then(|| [o, 64 + o - lo])
}
