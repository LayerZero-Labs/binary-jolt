# Maintaining the technical and security reports

Revise the report when a protocol step, transcript, identity, execution contract, optimization, PCS backend, certified parameter row, security ledger or public claim changes. A prover-only change warrants a revision when it changes the account of how an existing proof is computed. Use the specification and implementation map in the PDF to locate affected sections.

1. Pin a merged commit of public `main`. Set the full and abbreviated commit and its commit date in `macros.tex`. Check the README, the security report, the relevant specification amendments and both verifier and prover entry points at that commit. Take unresolved discrepancies to the maintainer.
2. Regenerate the public evidence in a clean checkout on a compute host, with Python 3.10 or newer and assertions enabled. From `docs/security/artifacts` run the commands below. Check the exit status and compare the generated JSON and TeX with the pinned evidence. If backend parameters changed, first refresh the backend exports using the commands in `backends/README.md` and the row inventories in `large-rows/` and `block-rows/`.
3. Rebuild the parameter tables from the regenerated evidence. `ledger-jolt.json` gives the squeeze-run margins for the hash backends and the frontend configuration grid (`grid`). For Akita, evaluate `min(r["min_margin_bits"] for r in ledger_jolt.pcs_rows().values())`. This Akita inventory prices the squeeze runs of the row’s grinding plan and three further root site types: the field-switch challenge, its sumcheck rounds, recorded as one entry with their multiplicity, and the projection J. The two large-row JSON files give the completed SIS minima. Distinguish site rates, squeeze-run rates, single-proof interactive error, estimator results and extraction hypotheses. Keep evidence for each sentence and table outside the repository.
4. Check the literature against its primary sources and update the section map. Increment the document version and add an entry to the revisions appendix with literal values for the version, implementation commit, date and changes. Each history row permanently identifies its own revision.
5. Build the PDF, check references, links, table widths and the printed revision, and repeat independent technical review and correction on the same sources and PDF until the final revision is confirmed. Commit the PDF alongside the sources. Apply the same implementation pin to the security report's current scope statement. Preserve earlier pins that identify historical results. Check the affected security sections against the verifier and the ledger. Rebuild both PDFs and check their existing links in the project README.

```sh
set -e
for script in pcs_bounds.py pcs_sites_base.py large-rows/pcs_sites_large.py \
  block-rows/pcs_sites_block.py certified_rows.py ledger.py gen_tables.py \
  ledger_rv64m.py ledger_bitz.py ledger_rv64imac.py ledger_bitz_large.py \
  ledger_rv64imac_large.py ledger_rv64imac_shared.py ledger_jolt.py
do
  python3 "$script"
done
```

At the version 0.2 to 0.8 pins, the uniform WHIR site export test that wrote the checked-in exports no longer exists, as `backends/README.md` records. It was removed with the library tests that were not end-to-end. A remaining test compares the live per-role sites with two rows of the checked-in uniform exports. The checked-in exports stand: WHIR's parameters and sites are unchanged since version 0.1 (for version 0.8 only the exports' descriptive `backend` and `about` strings changed, as `backends/README.md` records), and the library changes since then are prover-only patches (`local-prover.diff`) that keep every opening message and the challenge schedule, while the protocol patch that the backend identity hashes (`local.diff`) is unchanged. If WHIR parameters change, first restore an exporter that writes carrier exponents 15 through 32 for each uniform profile, and place identical copies of each profile's JSON in `binary-whir/` and `backends/whir/` before running the ledger.

At this pin, regenerate the flock schedule directly as well. The checked-in flock exports separate draws that now share a run. From the public project's root on the compute host, set the shell variable `report_build` to an absolute temporary build directory outside the checkout, then run the following commands.

~~~sh
set -e
(cd crates/magnetar && cargo build --locked --bin e2e_bench --target-dir "$report_build")
for profile in slim fast ud
do
  "$report_build/debug/e2e_bench" --pcs-sites --pcs "flock-$profile" --logs 15,16,17,18,19,20,21,22,23,24,25,26,27,28,29,30,31 > "$report_build/flock-$profile.json"
done
~~~

In the security artifacts directory, pass both the `per_log_carriers` and `precommitted_per_log_carriers` dictionaries from each new export to `ledger_jolt.check_rows`. The minimum of the returned `min_run_margin_bits` values gives the printed margin for that profile. The P-UD equality at 129 bits is rounded in floating point. For the final column of the first appendix table, take the maximum of `interactive_error_log2` across all trace and precommitted rows per profile. Use these same freshly exported rows for flock, and the output of `backend_rows(pcs_rows(), load_backends())` for the other profiles.

The trace-only projection comparison in Appendix A uses the analytical table parameters below, with the full general-row prefix (`l_g` equal to the single table's logarithm). It evaluates the ledger's reporting form of the union, which divides every frontend loss by 2^128, including the prime-field losses. Run this in the same directory after regeneration.

```python
import math
import ledger_jolt as j

rows = j.backend_rows(j.pcs_rows(), j.load_backends())
registry = dict(j.A_REGISTRY, final_ram_window_log=1)
for pair in (0, 30):
    sites = j.frontend_sites(30, 29, j.FULL, pair, 8, 17, registry=registry, l_g=29)
    frontend = j.bitz.summary(sites)["interactive_error_log2"]
    log_carriers = j.layout(30, 29, pair, 9, None, l_g=29)["n_G"] - 7
    for backend in ("akita", "whir-r2", "whir-r4"):
        opening = rows[backend]["trace"][log_carriers]["interactive_error_log2"]
        print(backend, pair, math.log2(2**frontend + 2**opening))
```

Build from `docs/report` with pdfLaTeX, BibTeX and latexmk. The PDF omits build timestamps and identifiers so two clean builds with the same TeX and font versions can be compared by SHA-256.

Version 0.1 used pdfTeX 1.40.29 from TeX Live 2026, supplied by [TinyTeX-1-darwin-v2026.12.tar.xz](https://github.com/rstudio/tinytex-releases/releases/download/v2026.12/TinyTeX-1-darwin-v2026.12.tar.xz). The archive's SHA-256 is `5ef214c3e1fc5de02f8300c766e480a11c1853e51062a80800eeb931cf88a632`. Install the additional `microtype` package at TeX Live revision 78228 (version 3.2d) to reproduce this build. Use `tlmgr info --only-installed microtype` to confirm its revision. Versions 0.2, 0.3, 0.6, 0.7 and 0.8 used the same installation. The PDF that added versions 0.4 and 0.5 was built with another and does not rebuild byte-identically with this one.

```sh
latexmk -pdf -interaction=nonstopmode -halt-on-error nullstar.tex
```

From `docs/security`, rebuild the security report after regenerating the evidence.

```sh
latexmk -pdf -interaction=nonstopmode -halt-on-error nullstar-security.tex
```
