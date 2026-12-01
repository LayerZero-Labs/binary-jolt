//! The program slot of committed mode (specs/binary-jolt/jolt/J9-program.md J9.3): Prog, the
//! table's column groups and the image component Img′ placed by rv64m.md M12, its logical n_P; and the image term of M0
//! (J9.5) for both modes.
//!
//! Bit order of a slot (J10.4): x ∈ {0,1}^n_P, little-endian, bit x in carrier x ≫ 7 at bit x & 127. A component of
//! 2^c bits at base b (a multiple of 2^c) has its own variables low and the suffix b ≫ c above them; a column group
//! X(f, k) has its column f (c_X variables) below its row k (w_f variables), Img′(b, j) its bit b (6 variables) below
//! its doubleword j (M variables), so the claims Prog.X(η ‖ r_k) and Prog.img(ν ‖ r_k[0:M]) read their points low
//! first.

use super::ram::m0::M0Term;
use super::table::TableJ;
use super::types::{Claims, ProgGroup, SlotClaim, SlotClaims, SlotPoly};
use crate::eq::{eq_table, eq_table_par, ByteTables};
use crate::jolt_eei::image::Image;
use crate::protocol::{eq1, zero, Error, Result, K};
use crate::jolt_mode::params::Refusal;
use crate::jolt_mode::{not_implemented, Side, RAM_START};
use rayon::prelude::*;
use std::borrow::Cow;

/// The program part of [`crate::jolt_mode::types::PublicJ`]: the image term's shape and, in full mode, Img′ (the verifier
/// builds it from Π, as it builds the table; J9.3 mode 0). Built through its constructors (J4.0's test kit uses
/// [`ProgramPublic::none`]).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ProgramPublic {
    pub image: ImageTerm,
    /// Img′ (2^M doublewords) in full mode; `None` in committed mode, whose verifier has the program key, not the
    /// image.
    pub img: Option<Vec<u64>>,
    /// The table's index width w_f (the program key's; Prog's column groups have 2^w_f rows). 0 for
    /// [`ProgramPublic::none`].
    pub w_f: u32,
}

/// The program part of [`crate::jolt_mode::types::WitnessJ`]: Prog in committed mode.
pub struct ProgramWitness {
    pub slot: Option<ProgramSlot>,
}

impl ProgramPublic {
    /// No program image: the test kit's synthetic parts. Callers outside this file use the constructors, never a
    /// struct literal, so J4b2 can add fields. Its image term evaluates nothing (`l` = 0 refuses every point) and the
    /// prover has no term for it (interface 20 fails closed).
    pub fn none() -> Self {
        ProgramPublic { image: ImageTerm { m: 0, a0: 0, committed: false, l: 0 }, img: None, w_f: 0 }
    }

    /// Full-program mode (J9.3 mode 0): the image's doublewords from `RAM_START` (`image_words`) at window index
    /// `ram_w` in a window of 2^l doublewords, for a table of 2^w_f rows; the verifier evaluates the term itself.
    pub fn full(words: &[u64], ram_w: u64, l: u32, w_f: u32) -> std::result::Result<Self, Refusal> {
        let image = ImageTerm::new(words.len() as u64, ram_w, l, false)?;
        let img = img_prime(words, ram_w, image.m, image.a0);
        Ok(ProgramPublic { image, img: Some(img), w_f })
    }

    /// Committed-program mode (J9.3 mode 1): the block from the program key's program_size (N = ⌈program_size/8⌉
    /// doublewords) and the key's w_f; the prover sends u_q and the verifier holds no image.
    pub fn committed(n: u64, ram_w: u64, l: u32, w_f: u32) -> std::result::Result<Self, Refusal> {
        Ok(ProgramPublic { image: ImageTerm::new(n, ram_w, l, true)?, img: None, w_f })
    }

    /// Interface 21 (J4m's per-slot Mosaic): where Prog holds `poly`, as (base bit, log2 size in bits), by J9.3's
    /// placement (rv64m.md M12) from the key's w_f and the image block's M, never from the proof. `None` in full mode (no
    /// program slot) and for a polynomial that is not a component of Prog ([`SlotPoly::TrustedAdvice`]).
    pub fn place(&self, poly: SlotPoly) -> Option<(usize, usize)> {
        if !self.image.committed {
            return None;
        }
        let (comps, _) = layout(self.w_f, self.image.m);
        comps.iter().find(|c| c.poly == poly).map(|c| (c.base as usize, c.log_size as usize))
    }

    /// Prog's logical variable count n_P (J9.3) in committed mode, which the program key binds.
    pub fn n_p(&self) -> Option<u32> {
        self.image.committed.then(|| layout(self.w_f, self.image.m).1)
    }

    /// Interface 20: the verifier's image term. Full mode: an [`ImageEval`] over its own Img′; committed mode: the
    /// term alone (it reads u_q). A full-mode public without Img′ ([`ProgramPublic::none`]) gives the bare term, which
    /// rejects when evaluated.
    pub fn verifier_term(&self) -> Result<Box<dyn M0Term + '_>> {
        Ok(match (&self.img, self.image.committed) {
            (Some(img), false) => Box::new(ImageEval { term: &self.image, img: Cow::Borrowed(img.as_slice()) }),
            _ => Box::new(&self.image),
        })
    }
}

impl ProgramWitness {
    /// No program slot (full mode, or the test kit's synthetic parts).
    pub fn none() -> Self {
        ProgramWitness { slot: None }
    }

    /// Interface 20: the prover's image term for `public`, with Img′: from Prog in committed mode (it sends u_q),
    /// from the public part in full mode (it sends nothing; the term is the verifier's). Fails closed (a witness
    /// error, no panic) without Img′: committed mode without Prog, or a public part without an image.
    pub fn prover_term<'a>(&'a self, public: &'a ProgramPublic) -> Result<Box<dyn M0Term + 'a>> {
        let term = &public.image;
        if term.committed {
            let slot = self.slot.as_ref().ok_or(Error::Witness("image term: committed mode without Prog"))?;
            let img = slot.img_prime();
            if img.len() != 1 << term.m {
                return Err(Error::Witness("image term: Prog's image component is not the key's block"));
            }
            return Ok(Box::new(ImageEval { term, img: Cow::Owned(img) }));
        }
        match &public.img {
            Some(img) => Ok(Box::new(ImageEval { term, img: Cow::Borrowed(img.as_slice()) })),
            None => Err(not_implemented(Side::Prover, "image term: no program image (ProgramPublic::none)")),
        }
    }
}

/// The table's column groups in J9.3's order (the tie order of the placement), with their log column counts c_X.
pub const GROUPS: [(ProgGroup, u32); 6] =
    [(ProgGroup::Rom0, 7), (ProgGroup::Rom1, 6), (ProgGroup::Rom3, 4), (ProgGroup::QKind, 3), (ProgGroup::QLd, 3), (ProgGroup::QSt, 2)];

/// The log column count c_X of a column group.
pub fn group_vars(g: ProgGroup) -> u32 {
    GROUPS.iter().find(|x| x.0 == g).expect("a column group").1
}

/// A component of Prog: 2^log_size bits at `base`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Component {
    pub poly: SlotPoly,
    pub log_size: u32,
    pub base: u64,
}

/// Prog's components (J9.3; rv64m.md M12): the column groups X (2^(w_f + c_X) bits) and Img′ (2^(M + 6) bits), sizes
/// descending, ties in J9.3's order (the groups as [`GROUPS`], then the image), each at the next multiple of its size
/// (a descending list of powers of two packs without gaps); and the logical n_P = ⌈log2(Σ sizes)⌉.
pub fn layout(w_f: u32, m: u32) -> (Vec<Component>, u32) {
    let mut comps: Vec<Component> =
        GROUPS.iter().map(|&(g, c)| Component { poly: SlotPoly::Program(g), log_size: w_f + c, base: 0 }).collect();
    comps.push(Component { poly: SlotPoly::ProgramImage, log_size: m + 6, base: 0 });
    // Stable: equal sizes keep J9.3's order.
    comps.sort_by(|a, b| b.log_size.cmp(&a.log_size));
    let mut used = 0u64;
    for c in &mut comps {
        debug_assert!(used.is_multiple_of(1 << c.log_size));
        c.base = used;
        used += 1 << c.log_size;
    }
    (comps, used.next_power_of_two().trailing_zeros())
}

/// Committed mode's key-generation output for the program slot (J9.3, J10.3, J10.5): Prog, its committed size
/// c_P (log2 carriers; J10.5's max(n_P − 7, c_min(B)), J4m's [`crate::jolt_mode::slots::committed_log`]) and C_P, made by
/// J4m's slot-local precommitment ([`crate::jolt_mode::slots::precommit`]): its canonical encoding (the program key's
/// `program_commitment`) and the prover's precommitment (the opening's prover data; one per prove call:
/// [`commit_program`] is deterministic).
pub struct CommittedProgram<B: crate::pcs::Pcs> {
    pub slot: ProgramSlot,
    pub log_carriers: u32,
    pub encoding: Vec<u8>,
    pub precommitment: crate::pcs::Precommitment<B>,
}

/// The program image's doublewords as M0 sees them (J9.5: N = ⌈program_size/8⌉ from `RAM_START`) and the window index
/// of `RAM_START` (J6.1: k_ram = (RAM_START − io_start)/8).
pub fn image_and_ram_w(image: &Image, layout: &crate::jolt_eei::layout::Layout) -> (Vec<u64>, u64) {
    (image_words(image), (RAM_START - layout.io_start()) / 8)
}

/// Commits the program slot of `table` and `image` under `B` (J9.3's key generation): Prog with J9.5's image block
/// (refused, Π4, when no admitted window holds it: `l_hi` is the largest L the program admits, J6.1, J14), c_P on `B`'s
/// certified rows (refused, J14.4, when `B` has no row for n_P), and C_P through J4m's slot-local precommitment.
pub fn commit_program<B: crate::pcs::Pcs>(
    table: &TableJ,
    image: &Image,
    layout: &crate::jolt_eei::layout::Layout,
    l_hi: u32,
    env: &crate::pcs::KeyEnv,
) -> std::result::Result<CommittedProgram<B>, Refusal> {
    use crate::pcs::{Lifetime, Role};
    let (_, ram_w) = image_and_ram_w(image, layout);
    let slot = ProgramSlot::build(table, image, ram_w, l_hi)?;
    let log_carriers = crate::jolt_mode::slots::committed_log::<B>(crate::jolt_mode::slots::PROGRAM, Role::Program, Lifetime::Preprocessed, slot.n_p)
        .map_err(|e| Refusal { row: "J14.4", why: format!("the program slot (n_P = {}): {e}", slot.n_p) })?;
    let (precommitment, encoding) =
        slot.commit::<B>(log_carriers, env).map_err(|e| Refusal { row: "J14.4", why: format!("C_P: {e}") })?;
    Ok(CommittedProgram { slot, log_carriers, encoding, precommitment })
}

/// Prog as bits (logical size 2^n_P), for the commitment and the per-slot Mosaic.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ProgramSlot {
    pub n_p: u32,
    /// The components in placement order.
    pub components: Vec<Component>,
    /// 2^(n_P − 7) carriers of 128 bits (zero above the components).
    pub carriers: Vec<u128>,
}

impl ProgramSlot {
    /// Prog of a table and its image (J9.3): the table's column groups and Img′ of J9.5's block for the window index
    /// `ram_w` of `RAM_START`. Refuses a block that leaves a window of 2^l doublewords (as [`ImageTerm::new`]); key
    /// generation passes the largest L the program admits (J14), so it refuses only a block no admitted window holds.
    pub fn build(table: &TableJ, image: &Image, ram_w: u64, l: u32) -> std::result::Result<ProgramSlot, Refusal> {
        let words = image_words(image);
        let t = ImageTerm::new(words.len() as u64, ram_w, l, true)?;
        let img = img_prime(&words, ram_w, t.m, t.a0);
        ProgramSlot::from_groups(table.w_f, |g, j| table.group(g, j), &img)
    }

    /// Img′ back from Prog's image component (2^M doublewords): the committed-mode prover's data for the image term
    /// ([`ImageEval`]).
    pub fn img_prime(&self) -> Vec<u64> {
        let c = self.component(SlotPoly::ProgramImage).expect("Prog has an image component");
        (0..1u64 << (c.log_size - 6)).map(|j| (self.carriers[((c.base + 64 * j) >> 7) as usize] >> ((c.base + 64 * j) & 127)) as u64).collect()
    }

    /// Prog from the column groups' bits per row (`group(X, k)`: column f at bit f) and Img′ (2^M doublewords).
    /// Refuses a group value with a bit at or above its column count.
    pub fn from_groups(w_f: u32, group: impl Fn(ProgGroup, usize) -> u128 + Sync, img: &[u64]) -> std::result::Result<ProgramSlot, Refusal> {
        assert!(img.len().is_power_of_two(), "Img′ has 2^M doublewords");
        let m = img.len().trailing_zeros();
        let (components, n_p) = layout(w_f, m);
        assert!(n_p >= 7, "Prog fills at least one carrier");
        let mut carriers = vec![0u128; 1 << (n_p - 7)];
        for c in &components {
            if c.poly == SlotPoly::ProgramImage && c.log_size < 7 {
                // One doubleword (M = 0): half a carrier.
                carriers[(c.base >> 7) as usize] |= (img[0] as u128) << (c.base & 127);
                continue;
            }
            let out = &mut carriers[(c.base >> 7) as usize..((c.base + (1 << c.log_size)) >> 7) as usize];
            match c.poly {
                SlotPoly::Program(g) => {
                    let cols = group_vars(g);
                    let per = 128 >> cols; // rows per carrier
                    out.par_iter_mut().enumerate().try_for_each(|(ci, w)| {
                        for r in 0..per {
                            let k = ci * per + r;
                            let bits = group(g, k);
                            if cols < 7 && bits >> (1u32 << cols) != 0 {
                                return Err(Refusal { row: "J9.3", why: format!("{g:?} row {k}: a bit past its {} columns", 1u32 << cols) });
                            }
                            *w |= bits << (r << cols);
                        }
                        Ok(())
                    })?;
                }
                SlotPoly::ProgramImage => {
                    out.par_iter_mut().enumerate().for_each(|(ci, w)| *w = img[2 * ci] as u128 | (img[2 * ci + 1] as u128) << 64);
                }
                SlotPoly::TrustedAdvice => unreachable!("not a program component"),
            }
        }
        Ok(ProgramSlot { n_p, components, carriers })
    }

    /// Prog's carriers at its committed size 2^c_P (J10.4's zero padding): its 2^(n_P − 7) logical carriers, zero
    /// above them. c_P is J10.5's max(n_P − 7, c_min(B)), J4m's `slots::committed_log`.
    pub fn committed_carriers(&self, c_p: u32) -> Vec<u128> {
        assert!(c_p + 7 >= self.n_p, "c_P = {c_p} carriers below Prog's 2^{} bits", self.n_p);
        let mut out = self.carriers.clone();
        out.resize(1 << c_p, 0);
        out
    }

    /// Key generation (J9.3): C_P = Commit(Prog) on the program slot's certified row c_P, through J4m's
    /// slot-local precommitment ([`crate::jolt_mode::slots::precommit`]; slot id 2, role Program, lifetime Preprocessed,
    /// J10.1), so one C_P serves every proof of the program (J10.3, round 3 #5). Returns the precommitment and its
    /// canonical encoding (the program key's `program_commitment`).
    pub fn commit<B: crate::pcs::Pcs>(&self, c_p: u32, env: &crate::pcs::KeyEnv) -> crate::pcs::PcsResult<(crate::pcs::Precommitment<B>, Vec<u8>)> {
        use crate::pcs::{Lifetime, Role, SlotSpec};
        let spec = SlotSpec { id: crate::jolt_mode::slots::PROGRAM, role: Role::Program, lifetime: Lifetime::Preprocessed, log_carriers: c_p, live_carriers: None };
        crate::jolt_mode::slots::precommit::<B>(&spec, &self.committed_carriers(c_p), env)
    }

    /// The component of `poly`.
    pub fn component(&self, poly: SlotPoly) -> Option<&Component> {
        self.components.iter().find(|c| c.poly == poly)
    }

    /// Bit x of Prog.
    pub fn bit(&self, x: u64) -> bool {
        (self.carriers[(x >> 7) as usize] >> (x & 127)) & 1 == 1
    }
}

/// The image's doublewords from `RAM_START`: N = ⌈program_size/8⌉ of them, little-endian, zero where no section
/// supplies a byte (J5.3, `Image::byte_map`'s loading order).
pub fn image_words(image: &Image) -> Vec<u64> {
    let n = image.program_size().div_ceil(8) as usize;
    let mut bytes = vec![0u8; 8 * n];
    for (a, d) in &image.loaded {
        for (i, &x) in d.iter().enumerate() {
            let at = a + i as u64;
            if at >= RAM_START && at - RAM_START < 8 * n as u64 {
                bytes[(at - RAM_START) as usize] = x;
            }
        }
    }
    bytes.chunks_exact(8).map(|c| u64::from_le_bytes(c.try_into().unwrap())).collect()
}

/// J9.5's aligned block of an image of `n` doublewords at window indices [ram_w, ram_w + n): the least M with
/// ⌊ram_w/2^M⌋ = ⌊(ram_w + n − 1)/2^M⌋, and a₀ = ⌊ram_w/2^M⌋·2^M. An empty image has M = 0 and a₀ = ram_w.
pub fn image_block(n: u64, ram_w: u64) -> (u32, u64) {
    if n == 0 {
        return (0, ram_w);
    }
    let last = ram_w + n - 1;
    let m = (0..64).find(|&m| ram_w >> m == last >> m).expect("a common prefix");
    (m, (ram_w >> m) << m)
}

/// Img′(j) for j < 2^M: the image doubleword at window index a₀ + j, zero outside [ram_w, ram_w + N).
pub fn img_prime(words: &[u64], ram_w: u64, m: u32, a0: u64) -> Vec<u64> {
    (0..1u64 << m)
        .map(|j| {
            let k = a0 + j;
            if k >= ram_w && k - ram_w < words.len() as u64 { words[(k - ram_w) as usize] } else { 0 }
        })
        .collect()
}

/// Img (J9.5): the verifier's own evaluation in full mode, the prover's u_q and their slot claims in committed mode.
/// The shape of the term (frozen by the J4 skeleton); the image data it evaluates is held by [`ImageEval`]. Alone it
/// is the committed-mode verifier's term, which has the program key, not the image.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ImageTerm {
    /// M and a₀ of J9.5's aligned block.
    pub m: u32,
    pub a0: u64,
    /// Committed mode: the prover sends u_q (else the verifier evaluates the image itself).
    pub committed: bool,
    /// The RAM window's log2 doublewords: r_k ∈ K^L (review m6).
    pub l: u32,
}

impl ImageTerm {
    /// The term of an image of `n` doublewords at window index `ram_w` in a window of 2^l doublewords. Refuses a
    /// block that leaves the window (M > L; J6.1's L range excludes it for an admitted program).
    pub fn new(n: u64, ram_w: u64, l: u32, committed: bool) -> std::result::Result<ImageTerm, Refusal> {
        let (m, a0) = image_block(n, ram_w);
        if m > l || a0 + (1 << m) > 1u64 << l {
            return Err(Refusal { row: "Π4", why: format!("the image block 2^{m} at {a0} leaves the window of 2^{l} doublewords") });
        }
        Ok(ImageTerm { m, a0, committed, l })
    }

    /// Ĩmg′(ν, r) for ν ∈ K^6 and r = r_k[0:M]: Σ_j eq(r, j) Σ_b eq(ν, b) Img′_j(b), with `img` = Img′ (2^M
    /// doublewords).
    pub fn eval(&self, img: &[u64], nu: &[K], r: &[K]) -> K {
        assert!(nu.len() == 6 && r.len() == self.m as usize && img.len() == 1 << self.m);
        let bt = ByteTables::new(&eq_table(nu));
        let e = if self.m >= 16 { eq_table_par(r) } else { eq_table(r) };
        img.par_iter().zip(&e).map(|(&w, &ej)| ej * bt.sum_bits(&[w])).reduce(zero, |a, b| a + b)
    }

    /// eq(r_k[M:L], a₀ ≫ M), O(L).
    pub fn block_weight(&self, r_k: &[K]) -> K {
        let hi = self.a0 >> self.m;
        r_k[self.m as usize..].iter().enumerate().fold(crate::protocol::one(), |acc, (i, &x)| acc * eq1(K::from_raw(((hi >> i) & 1) as u128), x))
    }

    /// M̃0_img(ν, r_k) = eq(r_k[M:L], a₀ ≫ M)·Ĩmg′(ν, r_k[0:M]): in full mode Ĩmg′ from `img`, in committed mode the
    /// value sent, whose claim Prog.img(ν ‖ r_k[0:M]) = u_q joins the program slot's list.
    fn term_with(&self, img: Option<&[u64]>, nu: &[K], r_k: &[K], sent: &[K]) -> Result<(K, Claims)> {
        if nu.len() != 6 || r_k.len() != self.l as usize || self.m > self.l {
            return Err(Error::Reject("image term point"));
        }
        let lo = &r_k[..self.m as usize];
        if !self.committed {
            if !sent.is_empty() {
                return Err(Error::Reject("image term: no values in full mode"));
            }
            let img = img.ok_or(Error::Reject("image term: full mode without the image"))?;
            return Ok((self.block_weight(r_k) * self.eval(img, nu, lo), Claims::default()));
        }
        let &[u] = sent else { return Err(Error::Reject("image term: one value per point")) };
        let claim = SlotClaim { poly: SlotPoly::ProgramImage, point: nu.iter().chain(lo).copied().collect(), value: u };
        Ok((self.block_weight(r_k) * u, Claims { slots: SlotClaims { program: vec![claim], trusted: vec![] }, ..Claims::default() }))
    }
}

/// The term without Img′: the committed-mode verifier's, and in full mode a prover's (which sends nothing).
impl M0Term for ImageTerm {
    fn sent_per_point(&self) -> usize {
        self.committed as usize
    }
    /// Full mode: nothing. Committed mode needs Img′ (an [`ImageEval`]; e.g. from [`ProgramSlot::img_prime`]).
    fn prover_values(&self, _nu: &[K], _r_k: &[K]) -> Vec<K> {
        assert!(!self.committed, "the committed-mode prover's image term is an ImageEval (it needs Img′)");
        Vec::new()
    }
    fn term(&self, nu: &[K], r_k: &[K], sent: &[K]) -> Result<(K, Claims)> {
        self.term_with(None, nu, r_k, sent)
    }
}

/// The image term with Img′: the prover's in both modes and the full-mode verifier's.
pub struct ImageEval<'a> {
    pub term: &'a ImageTerm,
    /// Img′ (2^M doublewords): borrowed from the public part, or read back from Prog.
    pub img: Cow<'a, [u64]>,
}

impl M0Term for ImageEval<'_> {
    fn sent_per_point(&self) -> usize {
        self.term.committed as usize
    }

    /// Committed mode: u_q = Ĩmg′(ν_q, r_k[0:M]).
    fn prover_values(&self, nu: &[K], r_k: &[K]) -> Vec<K> {
        if self.term.committed { vec![self.term.eval(&self.img, nu, &r_k[..self.term.m as usize])] } else { Vec::new() }
    }

    fn term(&self, nu: &[K], r_k: &[K], sent: &[K]) -> Result<(K, Claims)> {
        self.term.term_with(Some(&self.img), nu, r_k, sent)
    }
}

#[cfg(test)]
mod committed_tests;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::protocol::{one, TestRng};

    /// The multilinear extension of a bit vector at a point (brute force).
    fn mle_bits(bit: impl Fn(u64) -> bool, point: &[K]) -> K {
        let e = eq_table(point);
        e.iter().enumerate().filter(|(x, _)| bit(*x as u64)).fold(zero(), |a, (_, &w)| a + w)
    }

    /// J9.5's block against its definition, the spec's examples and the plan's image-dominated case.
    #[test]
    fn image_block_matches_the_definition() {
        // ram_w = 2^22, 323,750 doublewords: M = 19, a₀ = ram_w.
        assert_eq!(image_block(323_750, 1 << 22), (19, 1 << 22));
        // Image-dominated (plan §4.3, R1 #15): 2^w = 2, N = 2^16 gives M = ⌈log2(2 + 2^16)⌉ = 17, a₀ = 0.
        assert_eq!(image_block(1 << 16, 2), (17, 0));
        for ram_w in [1u64, 2, 4, 64, 1 << 10] {
            for n in [1u64, 2, 3, 7, 8, 9, 63, 64, 65, 1000, 5000] {
                let (m, a0) = image_block(n, ram_w);
                assert!(a0 <= ram_w && ram_w + n <= a0 + (1 << m), "covers: ram_w={ram_w} n={n}");
                assert_eq!(a0 % (1 << m), 0);
                // Least: no smaller aligned block covers it.
                assert!(m == 0 || (ram_w >> (m - 1)) != (ram_w + n - 1) >> (m - 1));
                if n <= ram_w {
                    assert_eq!((m, a0), (n.next_power_of_two().trailing_zeros(), ram_w), "aligned to its own size");
                }
            }
        }
    }

    /// The image term equals the multilinear extension of M0's image part over the whole window, in both modes:
    /// full (the verifier evaluates) and committed (the prover's u_q, its slot claim), and a forged u_q moves the term.
    #[test]
    fn image_term_is_the_window_mle() {
        let mut rng = TestRng(95);
        for (l, ram_w, n) in [(8u32, 16u64, 5usize), (9, 64, 64), (10, 2, 300), (12, 256, 100), (11, 1024, 1)] {
            let words: Vec<u64> = (0..n).map(|i| if i % 5 == 3 { 0 } else { rng.next_u64() }).collect();
            let (nu, r_k) = (rng.ks(6), rng.ks(l as usize));
            // M0_img(k, o) over {0,1}^(6 + L), o low.
            let bit = |x: u64| {
                let (o, k) = (x & 63, x >> 6);
                k >= ram_w && k - ram_w < n as u64 && (words[(k - ram_w) as usize] >> o) & 1 == 1
            };
            let point: Vec<K> = nu.iter().chain(&r_k).copied().collect();
            let want = mle_bits(bit, &point);
            let full_term = ImageTerm::new(n as u64, ram_w, l, false).unwrap();
            let img = img_prime(&words, ram_w, full_term.m, full_term.a0);
            let full = ImageEval { term: &full_term, img: Cow::Borrowed(&img) };
            assert_eq!(full.sent_per_point(), 0);
            let (got, claims) = full.term(&nu, &r_k, &[]).unwrap();
            assert_eq!((got, claims), (want, Claims::default()), "full: l={l} ram_w={ram_w} n={n}");
            assert!(full.term(&nu, &r_k, &[one()]).is_err());
            assert!(full_term.term(&nu, &r_k, &[]).is_err(), "full mode needs the image");
            assert!(full_term.prover_values(&nu, &r_k).is_empty(), "a full-mode prover sends nothing");
            let comm_term = ImageTerm::new(n as u64, ram_w, l, true).unwrap();
            let prover = ImageEval { term: &comm_term, img: Cow::Borrowed(&img) };
            let sent = prover.prover_values(&nu, &r_k);
            let verifier = ImageTerm::new(n as u64, ram_w, l, true).unwrap();
            let (got, claims) = verifier.term(&nu, &r_k, &sent).unwrap();
            assert_eq!(got, want, "committed");
            let m = verifier.m as usize;
            assert_eq!(claims.slots.program, vec![SlotClaim { poly: SlotPoly::ProgramImage, point: point[..6 + m].to_vec(), value: sent[0] }]);
            assert!(claims.claims.is_empty() && claims.addr.is_empty() && claims.slots.trusted.is_empty());
            // A forged u_q changes the term unless the block weight vanishes, and its slot claim carries the forgery.
            let (bad, bad_claims) = verifier.term(&nu, &r_k, &[sent[0] + one()]).unwrap();
            assert_ne!(bad, want);
            assert_eq!(bad_claims.slots.program[0].value, sent[0] + one());
            assert!(verifier.term(&nu, &r_k, &[]).is_err() && verifier.term(&nu, &r_k, &[one(), one()]).is_err());
        }
        // A block past the window is refused; a point of another window width is rejected (review m6).
        assert!(ImageTerm::new(1 << 9, 1 << 8, 8, true).is_err());
        let t = ImageTerm::new(5, 16, 8, true).unwrap();
        let (nu, r) = (rng.ks(6), rng.ks(9));
        assert!(t.term(&nu, &r[..8], &[one()]).is_ok());
        assert!(t.term(&nu, &r, &[one()]).is_err() && t.term(&nu, &r[..7], &[one()]).is_err());
    }

    /// Interface 20: the prover's term (`ProgramWitness::prover_term`) and the verifier's
    /// (`ProgramPublic::verifier_term`) agree term by term in both modes: full mode sends nothing and both evaluate
    /// the window MLE from Img′; committed mode sends u_q from Prog's image component and the verifier's term reads
    /// it, with its claim true on Prog. Without Img′ the prover fails closed with a witness error, never a panic.
    #[test]
    fn interface_20_terms_agree_by_side() {
        let mut rng = TestRng(97);
        let (l, ram_w) = (11u32, 64u64);
        let words: Vec<u64> = (0..100).map(|i| if i % 6 == 1 { 0 } else { rng.next_u64() }).collect();
        let (nu, r_k) = (rng.ks(6), rng.ks(l as usize));
        let bit = |x: u64| {
            let (o, k) = (x & 63, x >> 6);
            k >= ram_w && k - ram_w < words.len() as u64 && (words[(k - ram_w) as usize] >> o) & 1 == 1
        };
        let point: Vec<K> = nu.iter().chain(&r_k).copied().collect();
        let want = mle_bits(bit, &point);
        // Full mode.
        let public = ProgramPublic::full(&words, ram_w, l, 8).unwrap();
        assert_eq!((public.place(SlotPoly::ProgramImage), public.n_p()), (None, None), "full mode: no program slot");
        let witness = ProgramWitness::none();
        let (pt, vt) = (witness.prover_term(&public).unwrap(), public.verifier_term().unwrap());
        assert_eq!((pt.sent_per_point(), vt.sent_per_point()), (0, 0));
        assert!(pt.prover_values(&nu, &r_k).is_empty());
        assert_eq!(vt.term(&nu, &r_k, &[]).unwrap(), (want, Claims::default()));
        assert_eq!(pt.term(&nu, &r_k, &[]).unwrap(), (want, Claims::default()));
        // Committed mode: Prog from a small table and the image's Img′.
        let public = ProgramPublic::committed(words.len() as u64, ram_w, l, 8).unwrap();
        let img = img_prime(&words, ram_w, public.image.m, public.image.a0);
        let slot = ProgramSlot::from_groups(8, |_, k| (k as u128) & 3, &img).unwrap();
        // Interface 21: the verifier's placement is the slot's, component by component, and n_P agrees.
        assert_eq!(public.n_p(), Some(slot.n_p));
        for c in &slot.components {
            assert_eq!(public.place(c.poly), Some((c.base as usize, c.log_size as usize)), "{:?}", c.poly);
        }
        assert_eq!(public.place(SlotPoly::TrustedAdvice), None);
        let witness = ProgramWitness { slot: Some(slot) };
        let (pt, vt) = (witness.prover_term(&public).unwrap(), public.verifier_term().unwrap());
        assert_eq!((pt.sent_per_point(), vt.sent_per_point()), (1, 1));
        let sent = pt.prover_values(&nu, &r_k);
        let (got, claims) = vt.term(&nu, &r_k, &sent).unwrap();
        assert_eq!(got, want);
        assert_eq!(claims.slots.program.len(), 1);
        let c = &claims.slots.program[0];
        let slot = witness.slot.as_ref().unwrap();
        let comp = slot.component(SlotPoly::ProgramImage).unwrap();
        let e = eq_table(&c.point);
        let on_prog = (0..1u64 << comp.log_size).filter(|&x| slot.bit(comp.base + x)).fold(zero(), |a, x| a + e[x as usize]);
        assert_eq!(on_prog, c.value, "u_q's claim holds on Prog");
        // Fail closed without Img′.
        assert!(matches!(ProgramWitness::none().prover_term(&public), Err(Error::Witness(_))), "committed mode without Prog");
        let none = ProgramPublic::none();
        assert!(matches!(ProgramWitness::none().prover_term(&none), Err(Error::Witness(_))));
        assert!(none.verifier_term().unwrap().term(&nu, &r_k, &[]).is_err());
    }

    /// Prog's layout: n_P at the spec's large-guest size (w_f = 21, M = 19: n_P = 29) and the image-dominated case (w_f = 18,
    /// M = 17: n_P = 27), placement descending with J9.3's tie order, without gaps.
    #[test]
    fn prog_layout_places_descending() {
        let (comps, n_p) = layout(21, 19);
        assert_eq!(n_p, 29);
        let order: Vec<SlotPoly> = comps.iter().map(|c| c.poly).collect();
        use ProgGroup::*;
        use SlotPoly::{Program, ProgramImage};
        assert_eq!(order, vec![Program(Rom0), Program(Rom1), Program(Rom3), ProgramImage, Program(QKind), Program(QLd), Program(QSt)]);
        assert_eq!(layout(18, 17).1, 27);
        assert_eq!(layout(8, 0).1, 16);
        for (w_f, m) in [(8u32, 0u32), (8, 9), (13, 10), (21, 19), (29, 27), (29, 31)] {
            let (comps, n_p) = layout(w_f, m);
            let mut at = 0;
            for c in &comps {
                assert_eq!(c.base, at, "no gaps");
                assert_eq!(c.base % (1 << c.log_size), 0, "aligned");
                at += 1 << c.log_size;
            }
            assert!(at <= 1 << n_p && at > 1 << (n_p - 1));
        }
    }

    /// Every component of Prog holds its group or Img′ in the claims' variable order: the slot's MLE at
    /// (point ‖ suffix) is the component's MLE at point; bits outside the components are 0; and a group value past
    /// its columns is refused.
    #[test]
    fn prog_components_hold_their_tables() {
        let mut rng = TestRng(96);
        let w_f = 8u32;
        let rows: Vec<[u128; 6]> = (0..1usize << w_f)
            .map(|_| std::array::from_fn(|i| {
                let r = (rng.next_u64() as u128) << 64 | rng.next_u64() as u128;
                let cols = GROUPS[i].1;
                if cols == 7 { r } else { r & ((1u128 << (1 << cols)) - 1) }
            }))
            .collect();
        let gi = |g: ProgGroup| GROUPS.iter().position(|x| x.0 == g).unwrap();
        // Img′ of 2^5 doublewords, and of one (M = 0: half a carrier).
        for words in [32usize, 1] {
            let img: Vec<u64> = (0..words).map(|_| rng.next_u64()).collect();
            let slot = ProgramSlot::from_groups(w_f, |g, k| rows[k][gi(g)], &img).unwrap();
            assert_eq!(slot.carriers.len(), 1 << (slot.n_p - 7));
            for c in &slot.components {
                let point = rng.ks(c.log_size as usize);
                let suffix: Vec<K> = (0..slot.n_p - c.log_size).map(|i| K::from_raw(((c.base >> (c.log_size + i)) & 1) as u128)).collect();
                let full: Vec<K> = point.iter().chain(&suffix).copied().collect();
                let got = mle_bits(|x| slot.bit(x), &full);
                let want = match c.poly {
                    SlotPoly::Program(g) => {
                        let cols = group_vars(g);
                        mle_bits(|x| (rows[(x >> cols) as usize][gi(g)] >> (x & ((1 << cols) - 1))) & 1 == 1, &point)
                    }
                    _ => mle_bits(|x| (img[(x >> 6) as usize] >> (x & 63)) & 1 == 1, &point),
                };
                assert_eq!(got, want, "{:?}", c.poly);
            }
            assert_eq!(slot.img_prime(), img, "Img′ back from Prog");
            let end = slot.components.iter().map(|c| c.base + (1 << c.log_size)).max().unwrap();
            assert!((end..1 << slot.n_p).all(|x| !slot.bit(x)), "zero above the components");
            let bad = ProgramSlot::from_groups(w_f, |g, k| if g == ProgGroup::QSt && k == 3 { 1 << 4 } else { rows[k][gi(g)] }, &img);
            assert_eq!(bad.unwrap_err().row, "J9.3");
        }
    }
}
