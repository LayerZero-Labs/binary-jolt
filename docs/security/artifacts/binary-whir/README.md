# Binary-WHIR site tables (J7w)

| file | what | from |
|---|---|---|
| `impl_sites_ae1f1c054.json` | the implementation's site ledger, rate 1/4, 2^23..2^31 carriers (DKT26 fold counts) | the prototype backend's ledger script |
| `dr_w_sites_b2ebe6c2a_r2_bcgm26_m20.json` | an independent table, rate 1/4 with the pins, μ = 16..33 (2^15..2^32 carriers), folds by BCGM26 at m = 20 | an independent site script (`whir_sites_dr.py --rate 2 --pins --mu 16-33 --mca bcgm26 --mca-m 20 --json`) |
| `dr_w_sites_b2ebe6c2a_r4_bcgm26_m20.json` | the same at rate 1/16 (derived phases) | the same script: `--rate 4 --mu 16-33 --mca bcgm26 --mca-m 20 --json` |
| `j7w_sites_<profile>.json` | the backend's site export: J1's `sites_json` per certified row (2^15..2^32), both profiles | written by a test of `crates/binary-jolt/src/pcs/hash/whir` that has since been removed; nothing in the code regenerates it now |

The backend's library tests that compared the live configuration with these tables
(`quarter_sites_equal_the_implementation_ledger`, `sites_equal_the_deep_review_tables`) and wrote the export
(`the_site_export_is_the_live_configuration`, `J7W_WRITE_SITES=1`) have been removed. Two tests in
`crates/binary-jolt/src/pcs/hash/whir/tests/` still check the live configuration: `every_certified_row_meets_128_bits`
checks every site of every certified row of both profiles against the per-query target and pins the least margin, and
`per_role_sites_match_the_imported_exports_field_by_field` compares the per-role sites of [P 2^15, T 2^15, G 2^28]
with the export's rate-1/16 2^15 row and rate-1/4 2^28 row, field by field. No test compares the other rows with the
files (design note `docs/notes/binary-whir-backend.md` §4).
