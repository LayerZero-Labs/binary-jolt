# Hash backends' site exports, imported for ledger_jolt.py (J10.5, J13.4)

Copies of the backends' per-row site tables (J1 §1.7 `sites_json` schema: role, level, set, loss or error_log2,
multiplicity, grind_bits, rate_log2, meets_target, reference), imported so that `ledger_jolt.py` re-checks every site
and every squeeze run and instantiates the tables per slot. Do not edit: re-export them from the backend and re-import
them. `ledger-jolt.json` records each file's SHA-256 (`backend_sources`).

| File | Source |
|---|---|
| `whir/j7w_sites_r2-k6-d4-f4-pow16-b129.json` | binary WHIR at rate 1/4, `CERTIFIED_LOGS = 15..=32`: the export `tests::the_site_export_is_the_live_configuration` writes; the same bytes as `docs/security/artifacts/binary-whir/j7w_sites_r2-k6-d4-f4-pow16-b129.json` |
| `whir/j7w_sites_r4-k6-d4-f4-pow16-b129.json` | the same, rate 1/16 |
| `flock/flock-slim.json` | `e2e_bench --pcs-sites --pcs flock-slim --logs 15,16,17,18,19,20,21,22,23,24,25,26,27,28,29,30,31` (`--logs` takes a comma list): per-proof and precommitted rows, with the per-squeeze-run export (`runs` per site, `run_grind_bits` per row; transport PoW 8) |
| `flock/flock-fast.json` | the same, `flock-fast` |
| `flock/flock-ud.json` | the same, `flock-ud` (P-UD) |
| `flock/flock-sites-check.log` | the site checker's run on those exports: 102 rows equal to the configuration and pinned, every squeeze run >= 129 bits |

Regenerating the flock exports from the current code gives the same bytes for flock-slim and flock-fast. flock-ud
differs only at 2^31, in both the per-proof and the precommitted row, by 1 ULP in `interactive_error_log2`
(-110.46135969967938 imported, -110.46135969967936 regenerated) and in one site's `error_log2` (-113.40341803317138,
-113.40341803317136); every site, multiplicity, grinding, run and descriptor is identical. The ledger reads the
imports, so it is unaffected. A deterministic f64 summation order in the export, or a check at a stated tolerance,
would remove the difference.

**Re-export with the shipped references.** The two WHIR files were re-exported with each site's `reference`
pointing at the shipped analysis (`docs/notes/binary-whir-adaptation.md`): the folds now cite "binary-whir-adaptation
§3 Theorem 3 and §5.2 (fold)". Every other field of every site and row is unchanged.


WHIR's export lists per-proof slots; a precommitted slot's table is the same row with its first site, the commitment
OOD, read as the precommitment OOD (the same loss comb2(l0)·mu0 and set, the point from the slot-local domain and
the root: `sites.rs` `slot_sites(g, precommitted = true)`; `tests::w_c1_precommitments_bind_their_ood_sample`,
`tests::w_c1_a_precommitment_serves_every_trace_size_and_layout`). The slot-local domain changes no site.

`whir/whir-r-first-sites.json` holds the two forms of a WHIR row's first site, as `sites.rs` gives them: a per-proof
slot's commitment OOD (`REF_OOD0`) and a precommitted slot's precommitment OOD (`REF_PRE`), role and reference.
`ledger_jolt.py` checks the exports' first site against the first, builds its precommitted rows with the second and
records the file's SHA-256 (`ledger-jolt.json` `whir_R.first_sites`); the backend's test
(`per_role_sites_match_the_imported_exports_field_by_field`) checks the live sites against the same file, so a change
on either side fails the other's check.

WHIR's opt-in per-role parameter set (J10.3) has no export of its own: the ledger's `whir-R` entry reads the
precommitted rows from the rate-1/16 file and the trace rows from the rate-1/4 file, and
`tests::per_role_sites_are_the_two_rates_rows` checks that the backend's sites for a per-role layout are exactly those
rows. `tests::export_per_role_sites` (ignored) writes the sites of [P 2^15, T 2^15, G 2^28] for comparison.

**Squeeze runs.** `ledger_jolt.py` `row_runs` checks every squeeze run of every row at 2^-129 per query. flock's
exports give run membership (per site `runs`, the run index of each of its `multiplicity` rounds; per row
`run_grind_bits`, each run's PoW), and the ledger sums each run's errors exactly. WHIR's exports give none, so the
ledger uses the grind-headed joint bound: every grinding round starts its own run (a PoW absorbs its nonce) and is
charged every non-grinding site of its row (J10.5).
