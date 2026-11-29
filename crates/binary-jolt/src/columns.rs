//! Committed components of G (base prototype) and the map from z columns to claims.
//!
//! The RV64IMAC protocol commits 232 bits per cycle: the direct z blocks (rest0 64, pc 16, rest1 16, cause 4,
//! rest2 2, halt 1, rest3 1) and the two 64-bit increments, plus the 2^10-bit private window (BitZ:
//! 236, with rest2 4, rest3 2 and rest4 1; the RV64IMAC protocol deletes `pc_aligned`, `active`, `jalr_target_bit1`
//! and `target_fault`). G has n+8 variables (256 bits per cycle); components sit at aligned bases
//! sorted by size, ties by the order below; PI starts at 232 T (2^10-aligned for n >= 8).

use crate::circuit::Circuit;
use crate::protocol::{bits_point, Claim, Poly, Segment, K};

/// log2 of G's per-cycle width (256 bits).
pub const G_LOG_PER_CYCLE: usize = 8;
pub const COMMITTED_BITS_PER_CYCLE: usize = 232;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Component {
    Rest0,
    IncReg,
    IncRam,
    Pc,
    Rest1,
    Cause,
    Rest2,
    Halt,
    Rest3,
    /// Private input window, 2^10 bits total: p(b, w), b in {0,1}^6, w in {0,1}^4.
    Pi,
    /// M-extension M components (specs/binary-jolt/rv64m.md M4, M12): 64 bits per M row
    /// (M.Q, M.R, M.C1..M.C4) and 32 (M.T), p(f, j) at f + 2^k j.
    MQ,
    MR,
    MC1,
    MC2,
    MC3,
    MC4,
    MT,
    /// BitZ design C (specs/binary-jolt/bitz.md M16): τ′ of the pair table, 32 bits per slot
    /// (2^ℓ′ slots), p(f, j) at f + 32 j.
    PT,
    /// kind 1 (J4 skeleton; jolt/J9-program.md J9.1, J10-slots.md J10.2): D.pc_hi, the w_hi high PC bits
    /// per cycle; the field is log2(w_hi) (w_hi in {1, 2, 4, 8, 16}). Kind 0 never places it. Owner after the
    /// skeleton: J4m (the kind-1 G layout).
    PcHi(u8),
    /// kind 1 (J7-advice.md J7.2, J10.2): U, the untrusted advice at the declared length 2^d_U bytes,
    /// U(o ‖ j) = bit o of word j (64 bits per row, 2^(d_U − 3) rows). Kind 0 never places it. 
    U,
}

impl Component {
    /// Per-cycle components in G order (size descending, ties by this order: Halt before Rest3,
    /// as Halt before Rest4 in BitZ).
    pub const PER_CYCLE: [Component; 9] = [
        Component::Rest0,
        Component::IncReg,
        Component::IncRam,
        Component::Pc,
        Component::Rest1,
        Component::Cause,
        Component::Rest2,
        Component::Halt,
        Component::Rest3,
    ];

    /// The M components in table order (M12).
    pub const M_ROW: [Component; 7] =
        [Component::MQ, Component::MR, Component::MC1, Component::MC2, Component::MC3, Component::MC4, Component::MT];

    /// Whether the component has one row per M-table row (else per cycle, the pair table, or PI).
    pub fn is_m(self) -> bool {
        Self::M_ROW.contains(&self)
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
            Component::Cause => 2,
            Component::Rest2 => 1,
            Component::Halt | Component::Rest3 => 0,
            Component::Pi => 10,
            Component::PcHi(lw) => lw as usize,
            Component::U => 6,
        }
    }

    pub fn base_per_cycle(self) -> usize {
        match self {
            Component::Rest0 => 0,
            Component::IncReg => 64,
            Component::IncRam => 128,
            Component::Pc => 192,
            Component::Rest1 => 208,
            Component::Cause => 224,
            Component::Rest2 => 228,
            Component::Halt => 230,
            Component::Rest3 => 231,
            Component::Pi => 232,
            _ => panic!("{self:?} is not a per-cycle component"),
        }
    }

    pub fn z_block(self) -> Option<&'static str> {
        Some(match self {
            Component::Rest0 => "direct.rest0",
            Component::Pc => "direct.state.pc",
            Component::Rest1 => "direct.rest1",
            Component::Cause => "direct.state.cause",
            Component::Rest2 => "direct.rest2",
            Component::Rest3 => "direct.rest3",
            Component::Halt => "direct.state.halt",
            Component::MQ => "m.Q",
            Component::MR => "m.R",
            Component::MC1 => "m.C1",
            Component::MC2 => "m.C2",
            Component::MC3 => "m.C3",
            Component::MC4 => "m.C4",
            Component::MT => "m.T",
            Component::PT => "p.T",
            _ => return None,
        })
    }

    pub fn from_z_block(name: &str) -> Option<Component> {
        Self::PER_CYCLE.into_iter().chain(Self::M_ROW).chain([Component::PT]).find(|c| c.z_block() == Some(name))
    }
}

/// Virtual z blocks and the segment that owns their claims.
pub fn virtual_segment(name: &str) -> Option<Segment> {
    Some(match name {
        "virtual.rom0" => Segment::Rom0,
        "virtual.rom1" => Segment::Rom1,
        "virtual.rom2" => Segment::Rom2,
        "virtual.rv1" => Segment::Rv1,
        "virtual.rv2" => Segment::Rv2,
        "virtual.wv" => Segment::Wv,
        "virtual.rx" => Segment::Rx,
        "virtual.ly" => Segment::Ly,
        "virtual.next.pc" => Segment::NextPc,
        "virtual.next.cause" => Segment::NextCause,
        "virtual.next.halt" => Segment::NextHalt,
        // kind 1 (J9.1): the next state's high PC bits, owned by Next. No RV64IMAC circuit has the block.
        "virtual.next.pc_hi" => Segment::NextPcHi,
        "virtual.xa" => Segment::Xa,
        "virtual.b" => Segment::B,
        "virtual.and" => Segment::And,
        "virtual.ramaddr" => Segment::RamAddr,
        "virtual.ra1" => Segment::Ra1,
        "virtual.ra2" => Segment::Ra2,
        "virtual.wa" => Segment::Wa,
        "virtual.mode_guard" => Segment::ModeGuard,
        "virtual.static_cause" => Segment::StaticCause,
        "virtual.rom3" => Segment::Rom3,
        "virtual.mcov" => Segment::Mcov,
        "m.x" => Segment::MX,
        "m.y" => Segment::MY,
        "m.w" => Segment::MW,
        "m.cc" => Segment::MCc,
        "m.k" => Segment::MK,
        "m.a" => Segment::MA,
        "m.b" => Segment::MB,
        "m.lo" => Segment::MLo,
        "m.E" => Segment::ME,
        "m.sg" => Segment::MSg,
        "m.p" => Segment::MP,
        "m.pp" => Segment::MPp,
        "m.hi" => Segment::MHi,
        "m.yn" => Segment::MYn,
        _ => return None,
    })
}

/// z column -> (owner polynomial, offset within its block, block log width).
pub struct ColumnMap {
    entries: Vec<Option<(Poly, usize, usize)>>,
}

impl ColumnMap {
    pub fn new(c: &Circuit) -> Self {
        let mut entries = vec![None; 1 << c.z_bits];
        for b in &c.blocks {
            let lw = b.size.trailing_zeros() as usize;
            let poly = if b.name == "direct.state.pc_hi" {
                // kind 1 (J9.1): D.pc_hi, w_hi = 2^lw columns. Kind 0's circuits have no such block.
                Some(Poly::Committed(Component::PcHi(lw as u8)))
            } else if let Some(comp) = Component::from_z_block(&b.name) {
                assert_eq!(lw, comp.log_width(), "{} width", b.name);
                Some(Poly::Committed(comp))
            } else {
                virtual_segment(&b.name).map(Poly::Virtual)
            };
            if let Some(p) = poly {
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

    /// Back-compat: the committed component and offset of a direct column.
    pub fn of(&self, z: usize) -> Option<(Component, usize)> {
        match self.locate(z)? {
            (Poly::Committed(c), off, _) => Some((c, off)),
            _ => None,
        }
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
    pub const HALT: &str = "c0.state.halt";
    pub const CAUSE: &str = "c0.state.cause";
    pub const RV1: &str = "c0.rv1";
    pub const RV2: &str = "c0.rv2";
    pub const WV: &str = "c0.wv";
    pub const RX: &str = "c0.rx";
    pub const LY: &str = "c0.ly";
    pub const MCOV: &str = "c0.mcov";
}

/// The committed layout of G (README 4.2 as amended by rv64m.md M12 and bitz.md M16): every component
/// except PI sorted by size, descending (ties: the CPU components in R 4.1 order, then the M
/// components in table order, then the pair table's P.T), each at the next base that is a multiple
/// of its size; PI last. Bases are in bits of G; `n_g` = ceil(log2 |G|_used).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GLayout {
    pub n: usize,
    pub l: usize,
    /// log2 of the pair table's slots (design C), `mtable::NO_TABLE` without one.
    pub lp: usize,
    pub n_g: usize,
    pub used_bits: usize,
    /// (component, base bit, log2 size in bits), in placement order.
    pub placed: Vec<(Component, usize, usize)>,
}

impl GLayout {
    /// The layout for T = 2^n and 2^l M rows without a pair table; `l = mtable::NO_TABLE` places
    /// no M component.
    pub fn new(n: usize, l: usize) -> Self {
        Self::with_pairs(n, l, crate::mtable::NO_TABLE)
    }

    /// The layout with a pair table of 2^lp slots (design C; `lp = mtable::NO_TABLE`: none, the M-extension
    /// layout exactly).
    pub fn with_pairs(n: usize, l: usize, lp: usize) -> Self {
        let mut comps: Vec<(Component, usize)> = Component::PER_CYCLE.iter().map(|&c| (c, c.log_width() + n)).collect();
        if l != crate::mtable::NO_TABLE {
            comps.extend(Component::M_ROW.iter().map(|&c| (c, c.log_width() + l)));
        }
        if lp != crate::mtable::NO_TABLE {
            comps.push((Component::PT, Component::PT.log_width() + lp));
        }
        // Stable sort: ties keep the CPU-then-M order above.
        comps.sort_by_key(|&(_, s)| std::cmp::Reverse(s));
        comps.push((Component::Pi, Component::Pi.log_width()));
        let mut base = 0usize;
        let mut placed = Vec::with_capacity(comps.len());
        for (c, s) in comps {
            let size = 1usize << s;
            base = base.div_ceil(size) * size;
            placed.push((c, base, s));
            base += size;
        }
        let n_g = (base.max(2) - 1).ilog2() as usize + 1;
        GLayout { n, l, lp, n_g, used_bits: base, placed }
    }

    /// The kind-1 layout (jolt/J10-slots.md J10.2; J4 skeleton): the per-cycle components with
    /// D.pc_hi of w_hi = 2^log_w_hi bits (none when `log_w_hi` is `None`, w_pc <= 16), the M and pair tables as the RV64IMAC protocol,
    /// U of 2^(d_U + 3) bits when the statement declares d_U, and no PI; n_G = ceil(log2 used).
    ///
    /// Placement is rv64m.md M12's rule: sizes descending, ties in insertion order (the CPU components in J10.2's order,
    /// D.pc_hi after D.rest1, then M in table order, P.T, U), each at the next base that is a multiple of its size, so
    /// the used length is the sum of the sizes.
    pub fn kind1(n: usize, l: usize, lp: usize, log_w_hi: Option<u8>, d_u: Option<u8>) -> Self {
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
        if l != crate::mtable::NO_TABLE {
            comps.extend(Component::M_ROW.iter().map(|&c| (c, c.log_width() + l)));
        }
        if lp != crate::mtable::NO_TABLE {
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
        GLayout { n, l, lp, n_g, used_bits: base, placed }
    }

    /// (base bit, log2 size) of a component.
    pub fn of(&self, c: Component) -> (usize, usize) {
        let &(_, b, s) = self.placed.iter().find(|p| p.0 == c).expect("placed component");
        (b, s)
    }

    /// Row variables of a component's claims: n (per cycle), l (M table), lp (pair table), 0 (PI), or for kind 1's U
    /// its 2^(d_U - 3) rows, from its placed size (panics as [`GLayout::of`] when U is not placed).
    pub fn row_vars(&self, c: Component) -> usize {
        match c {
            Component::Pi => 0,
            Component::U => self.of(Component::U).1 - Component::U.log_width(),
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

    #[test]
    fn components_match_layout() {
        let c = Circuit::ram20();
        let map = ColumnMap::new(&c);
        let direct: usize = c.blocks.iter().filter(|b| b.kind == "direct").map(|b| b.size).sum();
        assert_eq!(direct + 128, COMMITTED_BITS_PER_CYCLE);
        let mut end = 0;
        for comp in Component::PER_CYCLE {
            let w = 1usize << comp.log_width();
            assert_eq!(comp.base_per_cycle() % w, 0);
            assert_eq!(comp.base_per_cycle(), end);
            end += w;
        }
        assert_eq!(end, COMMITTED_BITS_PER_CYCLE);
        // Every block column has an owner.
        for b in &c.blocks {
            if b.kind == "virtual" || b.kind == "direct" {
                for j in 0..b.size {
                    assert!(map.locate(b.base + j).is_some(), "{}", b.name);
                }
            }
        }
    }

    /// kind 1: the next state's high PC bits map to their segment (J4k's kind-1 layout names the block), and no
    /// RV64IMAC artifact has the block.
    #[test]
    fn kind1_next_pc_hi_block() {
        assert_eq!(virtual_segment("virtual.next.pc_hi"), Some(Segment::NextPcHi));
        let c = Circuit::ram20();
        assert!(c.blocks.iter().all(|b| b.name != "virtual.next.pc_hi" && b.name != "direct.state.pc_hi"));
    }

    /// Large traces (bitz.md M17): the layout rule of rv64m.md M12 and bitz.md M16 holds, in exact usize arithmetic,
    /// for every n up to 32 (G up to 2^41 bits): n_G = n + 8 iff 232·2^n + 416·2^ℓ + 32·2^ℓ′ + 1024 fits 2^(n+8)
    /// (the RV64IMAC protocol's 232 committed bits; here: ℓ <= n − 5 without pairs), else n + 9; every component stays aligned and
    /// inside G.
    #[test]
    fn layout_holds_for_large_traces() {
        for n in 17..=32usize {
            let none = GLayout::new(n, crate::mtable::NO_TABLE);
            assert_eq!((none.n_g, none.log_carriers()), (n + 8, n + 1), "n={n}");
            for l in crate::mtable::L_MIN..n {
                let g = GLayout::new(n, l);
                assert_eq!(g.n_g, n + 8 + (l + 4 >= n) as usize, "n={n} l={l}");
                assert_eq!(g.used_bits, COMMITTED_BITS_PER_CYCLE * (1usize << n) + 416 * (1usize << l) + 1024, "n={n} l={l}");
                for lp in crate::mtable::L_MIN..=n {
                    let g = GLayout::with_pairs(n, l, lp);
                    let used = COMMITTED_BITS_PER_CYCLE * (1usize << n) + 416 * (1usize << l) + 32 * (1usize << lp) + 1024;
                    assert!(g.used_bits >= used && g.used_bits <= 1usize << g.n_g, "n={n} l={l} lp={lp}");
                    assert!((n + 8..=n + 9).contains(&g.n_g), "n={n} l={l} lp={lp}");
                    for &(_, base, s) in &g.placed {
                        assert!(base % (1usize << s) == 0 && base + (1usize << s) <= g.used_bits);
                    }
                }
            }
        }
        // bignum-mul's design C shape at n = 25..30: N = 2^(n+1); divrem's (l = n − 2): N = 2^(n+2).
        for n in 25..=30usize {
            assert_eq!(GLayout::with_pairs(n, 8, n - 2).log_carriers(), n + 1);
            assert_eq!(GLayout::new(n, n - 2).log_carriers(), n + 2);
        }
    }

    /// J10.2's placement, checked independently of the packing loop: every component at a base that is a multiple
    /// of its size, no two overlapping, no PI, the used length the sum of the sizes (descending powers of two pack
    /// without gaps), n_G = ceil(log2 used), and ties in J10.2's order (D.pc_hi after D.rest1, the CPU block before
    /// M, P.T and U).
    fn check_kind1(g: &GLayout, expected_used: usize) {
        assert!(g.placed.iter().all(|&(c, _, _)| c != Component::Pi), "kind 1 has no PI");
        let mut spans: Vec<(usize, usize)> = g.placed.iter().map(|&(_, b, s)| (b, b + (1 << s))).collect();
        assert!(g.placed.iter().all(|&(_, b, s)| b % (1 << s) == 0), "aligned bases");
        spans.sort();
        assert!(spans.windows(2).all(|w| w[0].1 <= w[1].0), "no overlap");
        let sizes: usize = g.placed.iter().map(|&(_, _, s)| 1usize << s).sum();
        assert_eq!((g.used_bits, sizes), (expected_used, expected_used), "used length = sum of the sizes");
        assert_eq!(g.n_g, expected_used.next_power_of_two().trailing_zeros() as usize, "n_G = ceil(log2 used)");
        assert!(g.placed.windows(2).all(|w| w[0].2 >= w[1].2), "sizes descending");
        let order = |c: Component| g.placed.iter().position(|p| p.0 == c);
        if let Some(hi) = g.placed.iter().map(|p| p.0).find(|c| matches!(c, Component::PcHi(_))) {
            assert!(order(Component::Rest1) < order(hi), "D.pc_hi after D.rest1");
        }
    }

    /// The kind-1 G layout (jolt.md J10.2): 232 + w_hi bits per cycle for every w_hi of J9.1, the M and pair
    /// tables as the RV64IMAC protocol, U at the declared length, no PI; the budget n_G = n + 8 and its overflow, and the spec's
    /// large-U example (n = 17 with 32 MiB of untrusted advice: n_G = 29).
    #[test]
    fn kind1_g_layout() {
        use crate::mtable::NO_TABLE;
        for n in [17usize, 20, 24] {
            for lw in [None, Some(0u8), Some(1), Some(2), Some(3), Some(4)] {
                let w_hi = lw.map_or(0, |lw| 1usize << lw);
                let g = GLayout::kind1(n, NO_TABLE, NO_TABLE, lw, None);
                check_kind1(&g, (COMMITTED_BITS_PER_CYCLE + w_hi) << n);
                assert_eq!(g.n_g, n + 8);
                if let Some(lw) = lw {
                    assert_eq!(g.of(Component::PcHi(lw)).1, lw as usize + n);
                }
            }
            // Without D.pc_hi and U, kind 1 places exactly the RV64IMAC protocol's components but PI.
            let rv64imac = GLayout::with_pairs(n, n - 6, n - 7);
            let k1 = GLayout::kind1(n, n - 6, n - 7, None, None);
            assert_eq!(k1.placed[..], rv64imac.placed[..rv64imac.placed.len() - 1]);
        }
        // The budget with the 16 + 8 split (w_hi = 8): l = n - 5 (13 * 2^n bits of M) and U at 2^(n-2) bytes fit.
        let n = 20;
        let (m, u) = (416usize << (n - 5), 2usize << n);
        let g = GLayout::kind1(n, n - 5, NO_TABLE, Some(3), Some(n as u8 - 2));
        check_kind1(&g, ((232 + 8) << n) + m + u);
        assert_eq!(g.n_g, n + 8);
        assert_eq!(g.of(Component::U), (g.of(Component::U).0, n + 1));
        assert_eq!(g.row_vars(Component::U), n - 2 - 3, "2^(d_U - 3) rows of 64 bits");
        // l = n - 4 overflows under any Pc layout (26 * 2^n bits of M).
        let g = GLayout::kind1(n, n - 4, NO_TABLE, Some(3), None);
        check_kind1(&g, ((232 + 8) << n) + (416 << (n - 4)));
        assert_eq!(g.n_g, n + 9);
        // n = 17, a declared 32 MiB of untrusted advice: U alone is 2^28 bits, n_G = 29.
        let g = GLayout::kind1(17, NO_TABLE, NO_TABLE, None, Some(25));
        check_kind1(&g, (1 << 28) + (232 << 17));
        assert_eq!(g.n_g, 29);
        assert_eq!(g.placed[0], (Component::U, 0, 28), "U is the largest component, placed first");
        // The smallest U (d_U = 3, one 64-bit row) after every other component.
        let g = GLayout::kind1(17, NO_TABLE, NO_TABLE, Some(4), Some(3));
        check_kind1(&g, (248 << 17) + 64);
        assert_eq!(g.placed.last().unwrap().0, Component::U);
        assert_eq!(g.row_vars(Component::U), 0, "one row");
    }
}
