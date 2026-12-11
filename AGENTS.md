# Technical and security reports

Update both the [technical report](docs/report/) and the [security report](docs/security/) whenever a meaningful protocol change merges into `main`. This includes changes to execution semantics, the proof relation, transcript, parameter identity, PCS, security assumptions, ledger coverage or public security claims. Also update both reports when a prover optimization changes how a proof is computed. Explain how the change affects verification, security bounds and any open analysis.

Compare the previous report pin with the merged implementation and cover all relevant changes between them. Pin both reports to the full implementation SHA and commit date. Preserve historical pins and record the new technical report revision. Make these changes in a subsequent documentation commit so the pin identifies the code the reports describe.

Follow the [maintenance guide](docs/report/MAINTAINING.md) to regenerate evidence, review both reports, and rebuild and commit both PDFs with their sources.
