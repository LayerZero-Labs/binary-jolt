//! Committed components of G and the map from z columns to claims.
//!
//! Per cycle G commits the direct z blocks (rest0 64, pc 16, rest1 16, rest2 2, rest3 1, and the
//! Jolt D.pc_hi when w_pc > 16) and the two 64-bit increments; the M table, the pair table and the untrusted advice U
//! add their own components. [`GLayout`] places them at aligned bases, sorted by size. In the frontend of
//! `specs/nullstar/jolt/` (J10.2) the single M table's R and C1..C4 cover its general-row prefix of 2^ℓ_g rows.

use crate::zkvm::circuit::Circuit;
use crate::protocol::{bits_point, Claim, Poly, Segment, K};

/// log2 of G's per-cycle width (256 bits).
pub const G_LOG_PER_CYCLE: usize = 8;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Component {
    KeccakWord(u8),
    Rest0,
    IncReg,
    IncRam,
    Pc,
    Rest1,
    Rest2,
    Rest3,
    /// M-extension M components (specs/nullstar/rv64m.md M4, M12): 64 bits per M row
    /// (M.Q, M.R, M.C1..M.C4) and 32 (M.T), p(f, j) at f + 2^k j.
    MQ,
    MR,
    MC1,
    MC2,
    MC3,
    MC4,
    MT,
    /// BitZ design C (specs/nullstar/bitz.md M16): τ′ of the pair table, 32 bits per slot
    /// (2^ℓ′ slots), p(f, j) at f + 32 j.
    PT,
    /// Jolt (jolt/J9-program.md J9.1, J10-slots.md J10.2): D.pc_hi, the w_hi high PC bits per cycle; the
    /// field is log2(w_hi) (w_hi in {1, 2, 4, 8, 16}).
    PcHi(u8),
    /// Jolt (J7-advice.md J7.2, J10.2): U, the untrusted advice at the declared length 2^d_U bytes,
    /// U(o ‖ j) = bit o of word j (64 bits per row, 2^(d_U − 3) rows).
    U,
}

impl Component {
    /// Per-cycle components in G order (size descending, ties in this order).
    pub const PER_CYCLE: [Component; 7] = [
        Component::Rest0,
        Component::IncReg,
        Component::IncRam,
        Component::Pc,
        Component::Rest1,
        Component::Rest2,
        Component::Rest3,
    ];

    /// The M components in table order (M12).
    pub const M_ROW: [Component; 7] =
        [Component::MQ, Component::MR, Component::MC1, Component::MC2, Component::MC3, Component::MC4, Component::MT];

    /// The M components committed on the general-row prefix only (2^ℓ_g rows, J10.2): R and the carry chains.
    pub const M_GENERAL: [Component; 5] = [Component::MR, Component::MC1, Component::MC2, Component::MC3, Component::MC4];

    /// Whether the component holds M-table rows (else per cycle, the pair table, or U).
    pub fn is_m(self) -> bool {
        Self::M_ROW.contains(&self)
    }

    /// Whether the component holds the M table's general-row prefix: one row per prefix row (R, C1..C4; else the
    /// M components have one row per M-table row).
    pub fn is_m_general(self) -> bool {
        Self::M_GENERAL.contains(&self)
    }

    /// Whether the component has one row per pair-table slot (design C).
    pub fn is_pair(self) -> bool {
        self == Component::PT
    }

    pub fn log_width(self) -> usize {
        match self {
            Component::MQ | Component::MR | Component::MC1 | Component::MC2 | Component::MC3 | Component::MC4 => 6,
            Component::MT | Component::PT => 5,
            Component::Rest0 | Component::IncReg | Component::IncRam => 6,
            Component::Pc | Component::Rest1 => 4,
            Component::Rest2 => 1,
            Component::Rest3 => 0,
            Component::PcHi(lw) => lw as usize,
            Component::U | Component::KeccakWord(_) => 6,
        }
    }

    /// The z block that holds the component, if any ([`BLOCKS`]).
    pub fn z_block(self) -> Option<&'static str> {
        BLOCKS.iter().find(|(_, o)| matches!(o, BlockOwner::Committed(c) if *c == self)).map(|&(name, _)| name)
    }
}

/// Where the claims on a z block go.
#[derive(Clone, Copy, Debug)]
enum BlockOwner {
    /// A committed component of G (Mosaic).
    Committed(Component),
    /// Jolt's D.pc_hi (J9.1): the component [`Component::PcHi`] of the block's log width.
    PcHi,
    /// A virtual segment, discharged by its owning stage.
    Virtual(Segment),
}

/// Every z block of the circuits (the Jolt CPU circuit, the M table, the pair table) with the owner of its claims.
/// The public zero blocks and `const.one` have no owner. The only place block names are matched: [`block_poly`] resolves a
/// circuit's blocks once, when it is built ([`crate::zkvm::circuit::Block::poly`]).
const BLOCKS: [(&str, BlockOwner); 48] = {
    use BlockOwner::{Committed as C, Virtual as V};
    use Component as K;
    use Segment as S;
    [
        ("direct.rest0", C(K::Rest0)),
        ("direct.state.pc", C(K::Pc)),
        ("direct.rest1", C(K::Rest1)),
        ("direct.rest2", C(K::Rest2)),
        ("direct.rest3", C(K::Rest3)),
        ("direct.state.pc_hi", BlockOwner::PcHi),
        ("m.Q", C(K::MQ)),
        ("m.R", C(K::MR)),
        ("m.C1", C(K::MC1)),
        ("m.C2", C(K::MC2)),
        ("m.C3", C(K::MC3)),
        ("m.C4", C(K::MC4)),
        ("m.T", C(K::MT)),
        ("p.T", C(K::PT)),
        ("virtual.rom0", V(S::Rom0)),
        ("virtual.rom1", V(S::Rom1)),
        ("virtual.rv1", V(S::Rv1)),
        ("virtual.rv2", V(S::Rv2)),
        ("virtual.wv", V(S::Wv)),
        ("virtual.rx", V(S::Rx)),
        ("virtual.ly", V(S::Ly)),
        ("virtual.next.pc", V(S::NextPc)),
        ("virtual.next.pc_hi", V(S::NextPcHi)),
        ("virtual.xa", V(S::Xa)),
        ("virtual.b", V(S::B)),
        ("virtual.and", V(S::And)),
        ("virtual.ramaddr", V(S::RamAddr)),
        ("virtual.ra1", V(S::Ra1)),
        ("virtual.ra2", V(S::Ra2)),
        ("virtual.wa", V(S::Wa)),
        ("virtual.mode_guard", V(S::ModeGuard)),
        ("virtual.static_cause", V(S::StaticCause)),
        ("virtual.rom3", V(S::Rom3)),
        ("virtual.mcov", V(S::Mcov)),
        ("m.x", V(S::MX)),
        ("m.y", V(S::MY)),
        ("m.w", V(S::MW)),
        ("m.cc", V(S::MCc)),
        ("m.k", V(S::MK)),
        ("m.a", V(S::MA)),
        ("m.b", V(S::MB)),
        ("m.lo", V(S::MLo)),
        ("m.E", V(S::ME)),
        ("m.sg", V(S::MSg)),
        ("m.p", V(S::MP)),
        ("m.pp", V(S::MPp)),
        ("m.hi", V(S::MHi)),
        ("m.yn", V(S::MYn)),
    ]
};

/// The polynomial a z block's claims are on: its committed component (checked against the block's width) or its
/// virtual segment; `None` for a block without an owner (the constant).
pub fn block_poly(name: &str, size: usize) -> Option<Poly> {
    let lw = size.trailing_zeros() as usize;
    let &(_, owner) = BLOCKS.iter().find(|(n, _)| *n == name)?;
    Some(match owner {
        BlockOwner::Committed(c) => {
            assert_eq!(lw, c.log_width(), "{name} width");
            Poly::Committed(c)
        }
        BlockOwner::PcHi => Poly::Committed(Component::PcHi(lw as u8)),
        BlockOwner::Virtual(seg) => Poly::Virtual(seg),
    })
}

/// z column -> (owner polynomial, offset within its block, block log width).
pub struct ColumnMap {
    entries: Vec<Option<(Poly, usize, usize)>>,
}

impl ColumnMap {
    /// Owners of a dense sequence of bit columns, in plane order.
    pub(crate) fn from_columns(columns: impl Iterator<Item = (Poly, usize, usize)>) -> Self {
        Self { entries: columns.map(Some).collect() }
    }

    pub fn new(c: &Circuit) -> Self {
        let mut entries = vec![None; 1 << c.z_bits];
        for b in &c.blocks {
            let lw = b.size.trailing_zeros() as usize;
            if let Some(p) = b.poly {
                for j in 0..b.size {
                    entries[b.base + j] = Some((p, j, lw));
                }
            }
        }
        ColumnMap { entries }
    }

    /// Owner, offset and block log width of a z column (committed or virtual).
    pub fn locate(&self, z: usize) -> Option<(Poly, usize, usize)> {
        self.entries.get(z).copied().flatten()
    }

    /// A claim that column `z` has MLE `value` at cycle point `r_u` (on its committed component
    /// or on its virtual block).
    pub fn column_claim(&self, z: usize, r_u: &[K], value: K) -> Claim {
        let (poly, off, lw) = self.locate(z).expect("column with an owner");
        let mut point = bits_point(off, lw);
        point.extend_from_slice(r_u);
        Claim { poly, point, value }
    }
}

pub mod roles {
    pub const XA: &str = "c0.xa";
    pub const B: &str = "c0.b";
    pub const OFFSET: &str = "c0.offset";
    pub const MEMORY_ACCESS: &str = "c0.memory_access";
    pub const RA1: &str = "c0.ra1";
    pub const RA2: &str = "c0.ra2";
    pub const WA: &str = "c0.wa";
    pub const RAMADDR: &str = "c0.ramaddr";
    pub const PC: &str = "c0.state.pc";
    pub const RV1: &str = "c0.rv1";
    pub const RV2: &str = "c0.rv2";
    pub const WV: &str = "c0.wv";
}

/// The committed layout of G (README 4.2 as amended by rv64m.md M12 and bitz.md M16, and J10.2): every component
/// sorted by size, descending (ties: the CPU components in R 4.1 order, then the M components in
/// table order, then the pair table's P.T, then U), each at the next base that is a multiple of its
/// size. Bases are in bits of G; `n_g` = ceil(log2 |G|_used). MQ and MT have 2^ℓ rows, MR and MC1..MC4 2^ℓ_g.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GLayout {
    pub n: usize,
    pub l: usize,
    /// log2 of the pair table's slots (design C), `mtable::NO_TABLE` without one.
    pub lp: usize,
    /// log2 of the single table's general-row prefix (MR, MC1..MC4 rows): L_G_MIN <= ℓ_g <= ℓ, `mtable::NO_TABLE`
    /// without an M table.
    pub l_g: usize,
    pub n_g: usize,
    pub used_bits: usize,
    /// (component, base bit, log2 size in bits), in placement order.
    pub placed: Vec<(Component, usize, usize)>,
}

impl GLayout {
    /// The layout of (n, ℓ, ℓ′, ℓ_g, w_hi, d_U).
    ///
    /// # Panics
    ///
    /// When ℓ_g does not fit ℓ (L_G_MIN.min(ℓ) <= ℓ_g <= ℓ with an M table, `NO_TABLE` without one), when w_hi is above
    /// 16, or when d_U is below 3. The public `slots::SlotLayout::for_program` builds this layout from the parameter
    /// set it is given, so it panics on such a set too; `stage::multiplication::check` refuses a parameter set whose
    /// ℓ_g does not fit before any layout is built.
    pub fn new(n: usize, l: usize, lp: usize, l_g: usize, log_w_hi: Option<u8>, d_u: Option<u8>) -> Self {
        use crate::subprotocols::mtable::{L_G_MIN, NO_TABLE};
        assert!(
            if l == NO_TABLE { l_g == NO_TABLE } else { (L_G_MIN.min(l)..=l).contains(&l_g) },
            "the general-row prefix ℓ_g = {l_g} does not fit ℓ = {l}"
        );
        let mut comps: Vec<(Component, usize)> = Vec::with_capacity(20);
        for c in Component::PER_CYCLE {
            comps.push((c, c.log_width() + n));
            if c == Component::Rest1 {
                if let Some(lw) = log_w_hi {
                    assert!(lw <= 4, "w_hi = 2^{lw} is above 16 (J9.1)");
                    comps.push((Component::PcHi(lw), lw as usize + n));
                }
            }
        }
        if l != crate::subprotocols::mtable::NO_TABLE {
            comps.extend(Component::M_ROW.iter().map(|&c| (c, c.log_width() + if c.is_m_general() { l_g } else { l })));
        }
        if lp != crate::subprotocols::mtable::NO_TABLE {
            comps.push((Component::PT, Component::PT.log_width() + lp));
        }
        if let Some(d) = d_u {
            assert!(d >= 3, "d_U = {d} is below one 64-bit row (J7.2: 3 <= d_U)");
            // 64 bits per row, 2^(d_U - 3) rows: 2^(d_U + 3) bits.
            comps.push((Component::U, Component::U.log_width() + d as usize - 3));
        }
        comps.sort_by_key(|&(_, s)| std::cmp::Reverse(s));
        let mut base = 0usize;
        let mut placed = Vec::with_capacity(comps.len());
        for (c, s) in comps {
            let size = 1usize << s;
            base = base.div_ceil(size) * size;
            placed.push((c, base, s));
            base += size;
        }
        let n_g = (base.max(2) - 1).ilog2() as usize + 1;
        GLayout { n, l, lp, l_g, n_g, used_bits: base, placed }
    }

    /// (base bit, log2 size) of a component.
    pub fn of(&self, c: Component) -> (usize, usize) {
        let &(_, b, s) = self.placed.iter().find(|p| p.0 == c).expect("placed component");
        (b, s)
    }

    /// Row variables of a component's claims: n (per cycle), ℓ (MQ, MT), ℓ_g (the general-row prefix: MR, MC1..MC4),
    /// ℓ′ (pair table), or for Jolt's U its 2^(d_U - 3) rows, from its placed size (panics as [`GLayout::of`] when U is
    /// not placed).
    pub fn row_vars(&self, c: Component) -> usize {
        match c {
            Component::U | Component::KeccakWord(_) => self.of(c).1 - c.log_width(),
            c if c.is_m_general() => self.l_g,
            c if c.is_m() => self.l,
            c if c.is_pair() => self.lp,
            _ => self.n,
        }
    }

    /// Carriers of P: N = 2^(n_G - 7).
    pub fn log_carriers(&self) -> usize {
        self.n_g - 7
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// J10.2 with a general-row prefix: MR, MC1..MC4 at ℓ_g + 6 bits of row and column variables, MQ and MT at ℓ; ℓ_g = ℓ
    /// is the full table's layout. The census pair (the small shape, n = 17, ℓ = 14: n_G 25 at ℓ_g = 6 and 7, 26 at
    /// ℓ_g = 14), the declared-advice example (2^21 bits of U: n_G 25), and sum-of-squares n80000 and n320000's drops.
    #[test]
    fn the_general_prefix_shrinks_g() {
        let g = |n, l, l_g, w_hi: Option<u8>, d_u: Option<u8>| {
            let g = GLayout::new(n, l, crate::subprotocols::mtable::NO_TABLE, l_g, w_hi, d_u);
            (g.n_g, g.used_bits)
        };
        assert_eq!(g(17, 14, 6, None, None), (25, 31_346_688));
        assert_eq!(g(17, 14, 7, None, None), (25, 31_367_168));
        assert_eq!(g(17, 14, 14, None, None), (26, 36_569_088));
        assert_eq!(g(17, 14, 6, None, Some(18)), (25, 33_443_840));
        assert_eq!(g(17, 12, 6, Some(4), None), (25, 32_264_192));
        assert_eq!((g(20, 17, 6, Some(2), None).0, g(20, 17, 17, Some(2), None).0), (28, 29));
        assert_eq!((g(22, 19, 6, Some(2), None).0, g(22, 19, 19, Some(2), None).0), (30, 31));
        let full = GLayout::new(20, 17, 0, 17, Some(2), None);
        let split = GLayout::new(20, 17, 0, 6, Some(2), None);
        for c in Component::M_ROW {
            let rows = if c.is_m_general() { 6 } else { 17 };
            assert_eq!((split.row_vars(c), split.of(c).1), (rows, c.log_width() + rows), "{c:?}");
            assert_eq!(full.row_vars(c), 17, "{c:?}");
        }
    }

    /// J10.2 at ℓ = n (rv64m.md M4: more than T/2 M cycles at the same n), n = 17..=29. Without a general row
    /// (ℓ_g = L_G_MIN) G uses 323·2^n + 20480 bits: n_G = n + 9, N = 2^(n+2), one power of two below padding to n + 1
    /// (550·2^n + 20480 bits: N = 2^(n+3)). With every row general (ℓ_g = n) it uses 643·2^n bits: N = 2^(n+3), as
    /// padding does (870·2^n). Over every w_hi, prefix, pair table and U, padding to n + 1 (the same M, pair and U
    /// components beside twice the CPU part) never takes fewer carriers, and the most ℓ = n takes is 2^(n+3).
    #[test]
    fn an_m_table_as_large_as_the_trace() {
        use crate::subprotocols::mtable::{L_G_MIN, L_MIN, NO_TABLE};
        for n in 17..=29usize {
            let short = GLayout::new(n, n, NO_TABLE, L_G_MIN, None, None);
            assert_eq!((short.used_bits, short.n_g, short.log_carriers()), (323 * (1 << n) + 20480, n + 9, n + 2), "n={n}");
            assert_eq!(GLayout::new(n + 1, n, NO_TABLE, L_G_MIN, None, None).log_carriers(), n + 3, "n={n} padded");
            let full = GLayout::new(n, n, NO_TABLE, n, None, None);
            assert_eq!((full.used_bits, full.n_g, full.log_carriers()), (643 * (1 << n), n + 10, n + 3), "n={n}");
            assert_eq!(GLayout::new(n + 1, n, NO_TABLE, n, None, None).log_carriers(), n + 3, "n={n} padded");
            let paired = GLayout::new(n, n, n - 1, L_G_MIN, None, None);
            assert_eq!((paired.used_bits, paired.log_carriers()), (339 * (1 << n) + 20480, n + 2), "n={n} with pairs");
            for w_hi in [None, Some(0), Some(2), Some(4)] {
                for lp in [NO_TABLE, L_MIN, n - 1, n] {
                    for l_g in [L_G_MIN, n / 2, n] {
                        for d_u in [None, Some(3), Some(n as u8)] {
                            let at = GLayout::new(n, n, lp, l_g, w_hi, d_u);
                            let padded = GLayout::new(n + 1, n, lp, l_g, w_hi, d_u);
                            assert!(at.log_carriers() <= padded.log_carriers(), "n={n} lp={lp} l_g={l_g} {w_hi:?} {d_u:?}");
                            assert!(at.log_carriers() <= n + 3, "n={n} lp={lp} l_g={l_g} {w_hi:?} {d_u:?}");
                            let sizes: usize = at.placed.iter().map(|&(_, _, s)| 1usize << s).sum();
                            assert_eq!(sizes, at.used_bits, "gap-free");
                            for &(_, base, s) in &at.placed {
                                assert!(base % (1usize << s) == 0 && base + (1usize << s) <= at.used_bits);
                            }
                        }
                    }
                }
            }
        }
    }
}
