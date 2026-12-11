<!-- Copied from the Akita tree magnetar builds against, specs/evidence/binary-source-wide-columns/: this README, probe-26-28.tsv, probe-26-28-exact.tsv and catalogs/. The probe/ crate is not copied; relative links resolve in that tree. The copy names this project nullstar where the original names it by its former name. pcs_sites_large.py (nullstar) reads these files. -->
# Evidence: single-block `wide-c-v1` rows up to 2^28 carriers (`binary-source-wide-columns.md`)

Scope: the identity admitted above `2^26` carriers, nullstar's `binary-claim` on `wide-c-v1` (one
P128 polynomial, word claim, padded-stride lanes); every other identity fails closed at
`2^27`/`2^28` ([spec, "Admitted identities"](../../binary-source-wide-columns.md#admitted-identities)).

- `catalogs/`: the planned native catalogs (`binary_source_full_size --phase catalog`,
  `binary-claim`, `wide-c-v1`) for `2^26..2^28` carriers. The `2^26` file is byte-identical to the
  row nullstar caches (`catalog-cache-wide-26`).
- `probe/`: standalone crate (not a workspace member) reading this tree by relative path; its
  `Cargo.lock` pins the resolution of this tree's lock. Run from `probe/`:
  - `cargo run --release --offline -- ../catalogs/*.json > ../probe-26-28.tsv` reproduces
    `probe-26-28.tsv` byte for byte. Records: `ROW` (geometry, A blocks, root output, grinding plan
    size), `RUN` (every Fiat–Shamir run with its per-query bits, grinding counted), `FSMIN`, `SIS`
    (every `estimate_schedule_security` instance), `SISMIN`, `ROOTSIS` (root B, D and q24 A at the
    row's widths).
  - `cargo run --release --offline -- --exact ../catalogs/*.json > ../probe-26-28-exact.tsv`
    reproduces `probe-26-28-exact.tsv`: `ROW`, then every SIS instance re-estimated without early
    classification (`EXACT` for the schedule, `ROOTEXACT` for root B / D / A: the production
    estimate, exact ADPS16 quantum and ADPS16 classical proven-pruned at 128 bits; L2 instances
    keep the Euclidean table) and `EXACTMIN`, the binding instance of the row. A few minutes.
  - `cargo run --release --offline -- WIDTHS <B widths> A <A widths>` estimates single instances.
- Both TSVs were generated with Rust 1.95 (`rust-toolchain.toml`) on aarch64-apple-darwin, from
  the tree of the commit that adds them.

## Reading the SIS numbers

The planner's estimates (`SIS`, `SISMIN`, `ROOTSIS`, `production=`) use the proven-pruned search
at the 169-bit target: an instance above the target reports a **certified lower bound**
(`ProvenAboveTarget`), `169.07` for most of them, not its estimated cost. `SISMIN ... 169.0700`
therefore names the first instance at that floor, not the binding one. The exact minima
(`EXACTMIN`):

| N | binding instance | exact quantum bits | margin over 169 | classical |
|---:|---|---:|---:|---:|
| 2^26 | recursive fold 0 setup prefix A (d 256, rank 3, width 9216) | 171.455 | 2.46 | proven >= 128.188 |
| 2^27 | recursive fold 1 setup prefix A (d 64, rank 10, width 22,528, linf 427,818,804) | **169.335** | **0.34** | proven >= 128.188 |
| 2^28 | recursive fold 2 final group B (d 64, rank 1, width 12,288, linf 15) | 171.455 | 2.46 | proven >= 128.188 |

Root A_q24 is 212.795 bits exact at every width (16384, 32768, 65536), B 354.040, D 672.835.
Every instance of every row is proven >= 169 modeled quantum bits and >= 128 classical bits; the
binding instance of the three rows is the `2^27` level-1 setup-prefix A, 0.34 bits above the
quantum target.

## Fiat–Shamir

`FSMIN` is 128.000 in every row, from fold-challenge work runs, which have
`set_bits + g - log2(loss) >= 128` with equality at some suffix folds (and the root column work
`136 + 2 - 10 = 128` against the floored family size `2^136`, 128.30 bits unfloored). No proof-of-work run
over P128 is at 128.000: the grinding rule gives a P128 run one bit more than `log2(loss)` for a
power-of-two loss (`model.tex`, `P < 2^128`), so such a run has more than 128 bits per query.
