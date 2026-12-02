# Prover optimization to-do

The optimizations we plan to work on next, in priority order, and the ones we measured and set aside, with the
reason. The goal is prove time on multiplication-heavy guests (bignum multiplication, ECDSA, sum of squares) at
128-bit classical security. We delete this file when the list is done.

Gains are standalone A/Bs on a 96-vCPU cloud instance, each against the branch the change was built on (not
necessarily the current one), with prove time normalized for grinding time, so they do not add up. "Prover only"
means proof bytes are unchanged.

## Next

| # | Change | Kind | Status | Measured |
|---|---|---|---|---|
| 1 | Binary DFT: take a large codeword's zeros from the allocator | prover only | implemented and measured; worth it only for large guests | on the 15-guest set prove −0.4% (−0.7% with huge pages), within noise; commit −3% to −9% on guests with codewords of 64 MiB or more |
| 2 | Trees M on a transcript lane of its own, beside the M lane | protocol (Fiat-Shamir order) | measured twice; spec being drafted | set prove −2.3% and −2.5%, sum of squares −5% to −6%, ECDSA −4% to −6%; all four extra lanes −4.1% |
| 3 | Tracer step loop: inlining and code layout | prover only (witness) | observed | the same tracer source traced 28–45% faster in another build of the same code; about 0.8 s of witness time on the set |

## Design or evaluation stage

| Change | Kind | Status |
|---|---|---|
| Transcript lanes for the store, bitwise and Next stages, beyond the Trees M lane (item 2) | protocol (Fiat-Shamir order) | about 1.8 points more than the Trees M lane alone, for three more lanes; contention costs in RAM, shift/load and register stages |
| Run the M lane's BitZ grind on the whole machine once the main chain reaches the join | prover only | ceiling under 1% |
| Fused PCS terms | protocol | design under revision |
| Witness from checkpoints: share the final advice tape across items instead of copying it up to each item's checkpoint | prover only (witness) | only matters for advice tapes of hundreds of MiB or more, where the copy budget shrinks the waves |
| Stage schedule across the whole PIOP (shared points, batching the M and BitZ stages with the CPU stages, Mosaic group count) | protocol | design notes; options 5 and 6 measured at 5–15 ms each and set aside |

## Measured and set aside

| Change | Why |
|---|---|
| Shared cycle rounds across the Routers | +0.1% / −0.4%: the lockstep costs what the batching saves |
| Spartan bit tables | 0.3% to 0.55% |
| Zero top of G as a backend hint | −0.6% to −1.4%, within noise |
| Per-kernel pinned thread pools for the round DFTs | under 1% of prove |
| Fat LTO | +1.4% prove and a 4× longer build |
| More threads for the M lane (40 instead of 24 on 96 vCPUs) | +0.4%: the lane already finishes before the main chain needs it, and the main chain loses what the lane gains |

## Housekeeping

- Revise `docs/report` for the merged implementation, as `docs/report/MAINTAINING.md` describes.
- Benchmark builds: compare arms built with `codegen-units = 1` and functions aligned to 64 bytes, which removes
  the code-placement differences that move small guests by a few percent between otherwise equal trees.
- The serial ledger's label for design C's "DL-B + M Router" round (`ledger_bitz.py`, `ledger_rv64m.py`) is stale;
  the ledger already counts the true loss.
- Format the crate with rustfmt; CI reports it only.
