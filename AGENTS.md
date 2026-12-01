# Companion report

Keep the [binary-jolt technical report](docs/report/) in sync with the implementation on `main`. Revise it whenever a change affects the protocol, execution semantics, transcript or parameter identity, a prover optimization, a PCS backend, the security ledger or a public security claim.

When such a change merges, compare the report's previous implementation pin with the current merged implementation commit and cover all relevant changes between them. Record that commit's full SHA and commit date in the report. Make the report update in a subsequent documentation commit so the pin identifies the implementation it describes.

Follow the [maintenance guide](docs/report/MAINTAINING.md) to regenerate the evidence, update the revision history, review the text and rebuild the checked-in PDF.
