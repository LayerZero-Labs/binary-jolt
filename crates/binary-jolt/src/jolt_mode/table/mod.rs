//! The kind-1 code table (specs/binary-jolt/jolt/J9-program.md J9.1-J9.2): halfword rows over
//! the code window from `RAM_START`, guest slots j < J_G, pool rows for sequence rows, zero rows elsewhere; templates
//! instantiated per site; every premise checked fail closed.
//!
//! J4 skeleton (J4.0): [`TableJ`]'s public surface and [`wvec::RowJ`] are frozen; J4b1 implements the builder.

pub mod compile;
pub mod place;
pub mod premises;
pub mod sweep;
pub mod wvec;

use super::params::{ProgramRecord, Refusal};
use super::templates::TemplateProvider;
use super::types::ProgGroup;
use wvec::RowJ;

/// The code table of a program (2^w_f halfword rows). `Default` is the empty table (stage tests' placeholder).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct TableJ {
    /// Index width (2^w_f rows); w_pc = w_f + 1.
    pub w_f: u32,
    /// Guest slots and pool rows (J9.1).
    pub j_g: u64,
    pub r_pool: u64,
    /// The operation set P: the OR of `mop` over every row (P2J).
    pub ops: u16,
    /// SHA-256 over the rows in index order (J4b1 fixes the encoding; pinned per external ELF).
    pub digest: [u8; 32],
    rows: Vec<RowJ>,
}

impl TableJ {
    /// The table of Π with the templates of `providers` (A's J8 and C's J11/J12), every premise of J9.2 checked.
    /// Deterministic: a function of Π and the templates.
    pub fn build(
        record: &ProgramRecord,
        providers: &[&dyn TemplateProvider],
    ) -> Result<TableJ, Refusal> {
        // J9.2 sweeps the **admission image** (decode_elf's view: every section at or above RAM_START, a later header
        // winning), which the runtime `image` does not determine: building from it would let two ELFs that differ only
        // in admission bytes share a start map and a key (review F1). So the table comes from the ELF the
        // record was parsed from (`record.elf`, J4s), and a record without it fails closed.
        match &record.elf {
            Some(elf) => Self::build_elf(elf.bytes(), record, providers),
            None => Err(Refusal {
                row: "J9.2",
                why: "the record carries no ELF: the table builder needs the admission image"
                    .into(),
            }),
        }
    }

    /// The spec table (every template instruction provided) of the program whose ELF is `elf`.
    pub fn build_elf(
        elf: &[u8],
        record: &ProgramRecord,
        providers: &[&dyn TemplateProvider],
    ) -> Result<TableJ, Refusal> {
        Self::build_with(elf, record, providers, place::Unprovided::Refuse).map(|(t, _)| t)
    }

    /// [`TableJ::build_elf`] with a policy for template instructions no provider answers: `Refuse` is the spec's table;
    /// `NonLive` makes them non-live rows (a stand-in until A's and C's providers land; not the spec table). Checks that
    /// `elf` is the record's program (its parsed image equals `record.image`, else Π1), sweeps the ELF's admission image
    /// (J9.2) and returns the instruction starts too, whose digest the full-mode key binds (J4.2).
    pub fn build_with(
        elf: &[u8],
        record: &ProgramRecord,
        providers: &[&dyn TemplateProvider],
        unprovided: place::Unprovided,
    ) -> Result<(TableJ, sweep::Starts), Refusal> {
        let parsed =
            crate::jolt_eei::image::Image::parse(elf).map_err(|why| Refusal { row: "Π1", why })?;
        let same = |a: &crate::jolt_eei::image::Image, b: &crate::jolt_eei::image::Image| {
            (a.entry, a.text_start, a.text_end, a.program_end)
                == (b.entry, b.text_start, b.text_end, b.program_end)
                && a.sections == b.sections
                && a.loaded == b.loaded
        };
        if !same(&parsed, &record.image) {
            return Err(Refusal {
                row: "Π1",
                why: "the ELF is not the record's program image".into(),
            });
        }
        let admission = sweep::starts_from_elf(elf, &record.image)
            .map_err(|why| Refusal { row: "Π1", why })?;
        Self::build_admitted(record, &admission, providers, unprovided)
    }

    /// The table from the admission image's instruction starts `admission` (J9.2: `sweep::starts_from_elf`), which
    /// must be over the record's merged executable ranges. Crate-private: outside the crate the
    /// starts always come from the ELF through [`TableJ::build_with`], so no caller can skip J9.2's admission sweep. N9's phantom words, P_entry and the start-map digest follow
    /// them; the rows are compiled from the runtime image (what the tracer executes, J5.3).
    pub(crate) fn build_admitted(
        record: &ProgramRecord,
        admission: &sweep::Starts,
        providers: &[&dyn TemplateProvider],
        unprovided: place::Unprovided,
    ) -> Result<(TableJ, sweep::Starts), Refusal> {
        use crate::jolt_eei::layout::RAM_START;
        let image = &record.image;
        if admission.ranges != sweep::merged_ranges(&image.sections) {
            return Err(Refusal {
                row: "J9.2",
                why: "the instruction starts are not over the record's ranges".into(),
            });
        }
        let starts = admission.clone();
        let pl = place::classify(image, &starts, RAM_START, providers, unprovided)?;
        let w_f = width_rule(pl.j_g, pl.r_pool)?;
        full_mode_bounds(record, w_f)?;
        let ctx = compile::GuestCtx::new(RAM_START, w_f + 1, record.layout.io_start());
        let rows = place::emit(&pl, w_f, &ctx)?;
        let ops = rows.iter().fold(0u16, |p, r| p | r.mop);
        let mut t = TableJ {
            w_f,
            j_g: pl.j_g,
            r_pool: pl.r_pool,
            ops,
            digest: [0; 32],
            rows,
        };
        t.digest = t.compute_digest();
        premises::check(&t)?;
        premises::check_placement(&t, &pl, &ctx)?;
        premises::check_entry(&t, image.entry, image.text_start, image.text_end, &starts)?;
        Ok((t, starts))
    }

    /// The table digest: SHA-256 over u64_le(w_f), then every row in index order as its W vector at w_pc (4 × u64 LE)
    /// and its selectors q_kind, q_ld, q_st (one byte each). J4b1's encoding (not a transcript input; the full-mode
    /// key binds the image and the start map, J4.2); pinned per external ELF by `tests/j4b1_table.rs`.
    fn compute_digest(&self) -> [u8; 32] {
        use sha2::{Digest, Sha256};
        let mut h = Sha256::new();
        h.update((self.w_f as u64).to_le_bytes());
        for r in &self.rows {
            for x in r.w_bits(self.w_pc()) {
                h.update(x.to_le_bytes());
            }
            h.update([r.q_kind, r.q_ld, r.q_st]);
        }
        h.finalize().into()
    }

    /// Every row, in index order (2^w_f).
    pub fn rows(&self) -> &[RowJ] {
        &self.rows
    }

    /// A table from given rows, for stage tests until `build` lands (J4.0, for the Routers'
    /// tests): rows beyond `rows.len()` up to 2^w_f are zero rows, P is the OR of `mop` over the rows,
    /// and the digest is zero (J4b1 fixes its encoding).
    #[cfg(test)]
    pub(crate) fn from_rows(w_f: u32, mut rows: Vec<RowJ>, j_g: u64, r_pool: u64) -> TableJ {
        assert!(rows.len() <= 1 << w_f, "more rows than 2^w_f");
        let ops = rows.iter().fold(0u16, |a, r| a | r.mop);
        rows.resize(1 << w_f, RowJ::default());
        TableJ {
            w_f,
            j_g,
            r_pool,
            ops,
            digest: [0; 32],
            rows,
        }
    }

    pub fn w_pc(&self) -> u32 {
        self.w_f + 1
    }

    /// The row at index j < 2^w_f (zero rows included).
    pub fn row(&self, j: usize) -> &RowJ {
        &self.rows[j]
    }

    /// The row fetched at fetch coordinate pc_F (index pc_F[1..w_f+1]).
    pub fn fetch(&self, pc_f: u64) -> &RowJ {
        self.row(((pc_f >> 1) & ((1u64 << self.w_f) - 1)) as usize)
    }

    /// The bits of row j in column group `g` (rom0: W bits 0..127; rom1: the W bits between rom0 and `mop`;
    /// rom3: `mop`; q_kind, q_ld, q_st), column f at bit f.
    pub fn group(&self, g: ProgGroup, j: usize) -> u128 {
        wvec::group_bits(self.row(j), g, self.w_pc())
    }
}

/// D.pc_hi's width (J9.1, O4): w_hi = 0 if w_pc <= 16, else 2^⌈log2(w_pc − 16)⌉; the committed PC has 16 + w_hi bits.
pub fn w_hi(w_pc: u32) -> u32 {
    if w_pc <= 16 {
        0
    } else {
        (w_pc - 16).next_power_of_two()
    }
}

/// J9.3: full-program mode (the verifier rebuilds the table) is admitted only for w_f <= 15 and an image of at most
/// 2^13 doublewords (N = ⌈program_size/8⌉, J9.5); outside, a typed refusal before the transcript (J14.4, Π7).
pub fn full_mode_bounds(record: &ProgramRecord, w_f: u32) -> Result<(), Refusal> {
    use super::params::ProgramMode;
    if record.mode != ProgramMode::Full {
        return Ok(());
    }
    if w_f > super::FULL_MODE_MAX_W_F {
        return Err(Refusal {
            row: "Π7",
            why: format!(
                "full-program mode with w_f = {w_f} > {}",
                super::FULL_MODE_MAX_W_F
            ),
        });
    }
    let n = record.config.program_size.div_ceil(8);
    if n > super::FULL_MODE_MAX_IMAGE_WORDS {
        return Err(Refusal {
            row: "Π7",
            why: format!(
                "full-program mode with an image of {n} > {} doublewords",
                super::FULL_MODE_MAX_IMAGE_WORDS
            ),
        });
    }
    Ok(())
}

/// The width rule (J9.1): w_f = max(W_F_MIN, ⌈log2(J_G + R_pool)⌉), refused above W_F_MAX (J14.4) with a typed error.
pub fn width_rule(j_g: u64, r_pool: u64) -> Result<u32, Refusal> {
    use crate::jolt_mode::{W_F_MAX, W_F_MIN};
    let rows = j_g.checked_add(r_pool).ok_or_else(|| Refusal {
        row: "Π2",
        why: "row count overflows".into(),
    })?;
    let log = if rows <= 1 {
        0
    } else {
        64 - (rows - 1).leading_zeros()
    };
    let w_f = log.max(W_F_MIN);
    if w_f > W_F_MAX {
        return Err(Refusal {
            row: "Π2",
            why: format!("J_G + R_pool = {rows} needs w_f = {w_f} > {W_F_MAX}"),
        });
    }
    Ok(w_f)
}
