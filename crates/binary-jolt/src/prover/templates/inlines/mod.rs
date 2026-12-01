//! Jolt's inlines in kind 1 (specs/binary-jolt/jolt/J11-inlines.md): the 27 kinds Jolt's in-tree crates
//! register at pin 44a878f0, each a **template** of C rows built from Jolt's own materialized row sequence by the
//! translation R of J11.3 (R1 resets dropped, R2 zero reads, R3 the LW group, τ of table T1, R4 the strict blocks and
//! the GLV pinning check, R5 the guard loads), then instantiated per call site with the site's rs1, rs2, rs3 (J11.2).
//!
//! The templates' source is pinned data: `data/jolt-inline-templates-44a878f0.json`, Jolt's expansion at canonical
//! operands x10, x11, x12 (`tools/jolt-inlines`, `jolt-rows dump`), checked here against its SHA-256 and each
//! template's digest ([`data`]). The rows are over the RV64IMAC protocol's row kinds and C's modes (J11.4: ANDN, ADVICE, shift kinds
//! ROTR and ROTRW/REV8W with the `xr` bit; J12.2: assertion branches to SINK); [`CRow`] is that vocabulary with
//! symbolic operands (`rows`), and [`lower`] maps it onto the table's `TemplateRow`s for the provider [`Inlines`].
//!
//! Files: [`data`] (the pinned templates), [`translate`] (R1-R3, τ, and R4/R5 through [`strict`], [`glv`],
//! [`guard`]), `premises` (P-I3, P-I5, P-I7, P-X, P1), `rows` (C rows, the 27 templates, dispatch), `lower` (template
//! rows, the provider). Only `lower` depends on the kind-1 table types, so an external oracle compiles the others
//! from the same files and runs them against Jolt's tracer.
//!
//! Provenance: the translation ports the inline evidence tool (`tools/jolt-inlines/jolt-rows/src/{translate.rs,
//! glv.rs}`); its oracle is Jolt's tracer in lockstep (an external oracle), not
//! the ported code.

pub mod data;
pub mod glv;
pub mod guard;
mod lower;
mod premises;
mod rows;
pub mod strict;
pub mod translate;

pub use lower::{lower, Inlines};
pub use rows::*;
