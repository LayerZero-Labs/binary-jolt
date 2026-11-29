> Copied from the Akita tree binary-jolt builds against, `specs/evidence/binary-source-block-rows/README.md`, below this
> note (one reference to an internal note removed). Its links and paths are relative to that Akita tree and do not
> resolve in binary-jolt.

# Evidence: block-diagonal A rows (`binary-source-block-rows.md`)

Every admitted split of a column into several A blocks (`BINARY_EVIDENCED_A_BLOCKS`; spec,
"Admitted block rows") has its planned catalog, its probe records and its exact binding instance
here. Run the probe from [`../binary-source-wide-columns/probe`](../binary-source-wide-columns/probe)
(standalone crate; Rust 1.95, aarch64-apple-darwin; the TSVs were generated from the tree that adds
them):

- `catalogs/`: the planned native catalogs (`binary_source_full_size --phase catalog`,
  `binary-claim`, `wide-c-v1`, default blocks) for `2^29..2^32` carriers.
  - `cargo run --release --offline -- ../../binary-source-block-rows/catalogs/*.json` reproduces
    `probe-29-32.tsv` byte for byte (`ROW`, `RUN`, `FSMIN`, `SIS`, `SISMIN`, `ROOTSIS`; `ROW`
    carries the A block width and count, read from the geometry label).
  - the same with `--exact` before the paths reproduces `probe-29-32-exact.tsv` (every SIS instance
    re-estimated without early classification, root B / D / A, `EXACTMIN` = the binding instance).
- `catalogs-narrow/`: the planned catalogs of the evidenced narrower planner candidates
  (`wide-c-v1-a{m_A}`): `2^26` a8192, `2^27` a16384, `2^28` a32768 and a16384, `2^29` and `2^30`
  a32768. `probe-narrow.tsv` and `probe-narrow-exact.tsv` are the normal and `--exact` probe
  records of `../../binary-source-block-rows/catalogs-narrow/*.json`. No other narrow width is
  admitted; in particular `2^32` a32768 (binding instance 169.070, 0.07 bits) is not.
- `widths-sis.tsv` / `widths-exact.tsv`: `probe [--exact] WIDTHS <B widths> 106021444 106021445
  2592 A <A widths>`: the rank-two B instance (degree 64 mod P, radius 7) at `243 C G` for
  `C = 1024` and `G = 1..4096` with points between, at the certified rank-two cutoff 106,021,444
  and one column past it; the D instance at its width 2592 (also labeled `B`: same instance
  family); the q24 A instance at the nine certified widths. `widths-exact.tsv` gives the exact
  quantum and the classical bits of each.

## Binding instances (exact quantum, `EXACTMIN`)

| N | m_A | G | binding instance | bits | margin |
|---:|---:|---:|---|---:|---:|
| 2^26 | 8192 | 2 | recursive fold 1 setup prefix A | 169.335 | 0.34 |
| 2^27 | 16384 | 2 | recursive fold 1 setup prefix A | 169.335 | 0.34 |
| 2^28 | 32768 | 2 | recursive fold 1 setup prefix A | 169.335 | 0.34 |
| 2^28 | 16384 | 4 | recursive fold 2 final group B | 171.455 | 2.46 |
| 2^29 | 65536 | 2 | recursive fold 1 setup prefix A | 169.335 | 0.34 |
| 2^29 | 32768 | 4 | recursive fold 1 setup prefix A | 169.335 | 0.34 |
| 2^30 | 65536 | 4 | recursive fold 1 setup prefix A | 169.335 | 0.34 |
| 2^30 | 32768 | 8 | recursive fold 1 setup prefix A | 169.335 | 0.34 |
| 2^31 | 65536 | 8 | recursive fold 1 setup prefix A | 169.335 | 0.34 |
| 2^32 | 65536 | 16 | recursive fold 1 shared D (d 64, rank 1, width 12,128, radius 15) | 171.985 | 2.99 |

The setup-prefix A instance is d 64, rank 10, width 22,528, radius 427,818,804. Every instance of
every row is also proven >= 128.188 classical bits, and `FSMIN` is 128.000 in every row.

## Root B against its width

P128 B has rank two at every width, so its bits fall with the block count (exact quantum,
`widths-exact.tsv`): 354.04 at 248,832 (one block of `C = 1024`), 323.30 / 295.48 / 270.57 /
248.31 at 2 / 4 / 8 / 16 blocks, 228.17 at 32, 193.72 at 128, 170.93 at 95,551,488 and 169.07 at
the cutoff 106,021,444; one column more is 168.81 (production `Finite`, not certified), and 512
blocks of 256 rows at `2^29` (127,401,984) or 4096 at `2^32` (1,019,215,872) are 165.63 and 131.97.
The cutoff is the generated SIS table's (`akita-params` `sis/generated_sis_table`, row
`q128, d 64, rank 2, radius 7`, `max_width 106021444`, `Exact`); `digit_commitment_rank` fails
closed above it. Every admitted row's B is at most 3,981,312 (248.31 bits). D (2592) is 672.84
bits; q24 A is 212.80 bits at every width.

## Proofs at `2^28..2^30`

The full-size example has been proved and verified at `2^28` (single block), `2^29` (`G = 2`) and
`2^30` (`G = 4`), with the thirteen-byte projections at `2^29` and `2^30`, and the cost of every
evidenced width up to `2^30` was measured.
