# magnetar

The magnetar packed frontend implements `specs/binary-jolt` from execution to the single PCS word claim. It is experimental and non-admitted, and it carries no security claim of its own; the security report is `docs/security`.

This crate is its own Cargo workspace root, with its own lockfile and its own Akita pin (`Cargo.toml`). Its `[patch]` of the Jolt Git source points `jolt-field`, `jolt-poly` and `jolt-transcript` at the path crates beside it, so magnetar and Akita resolve to one `jolt-field`/`jolt-transcript` identity. The root workspace holds only the Jolt crates magnetar builds on; it has no Akita dependency and no `[patch]` of the Jolt Git source.

## Modules and the specification

| Module | Specification | Contents |
| --- | --- | --- |
| `prover::assemble` | J2, J5 | Guest ELF, execution trace and witness |
| `prover::frontend` | J13.2 | Execution stages and Mosaic |
| `statement_jolt` | J4 | Program, parameter and statement identities |
| `prover::e2e`, `pcs` | J10, J13 | Per-slot commitments, frontend and openings |
| `mtable::product`, `fpcheck`, `bitz` | M9′ | Integer product relation |
| `router`, `twist`, `tree`, `shout` | J6, J8, J9 | Memory, registers and instruction lookups |

See the [protocol schedule](../../specs/binary-jolt/jolt/J13-fs.md) for the stage order and the [repository README](../../README.md) for the corpus driver, backend features and security status.

## Benchmarks

Run from this crate directory. Both commands use a full-program guest directory containing `program.elf`, `program.json`, and a fixture. Use `--fixture DIR` for a separate fixture.

```sh
cargo run --release --bin frontend_bench -- --guest ../../tests/fixtures/jolt-guests/fibonacci --reps 3
cargo run --release --bin e2e_bench -- --guest ../../tests/fixtures/jolt-guests/fibonacci --pcs whir --reps 3
```

The frontend benchmark times proof generation through Mosaic and verifier replay. The end-to-end benchmark includes the trace commitment and PCS opening. Both assemble a fresh witness per repetition. `--pcs` selects the backend. The research verifier checks the proof under the selected parameters.

CPU Spartan batches binary and packed constraints on a common row domain. A four-row univariate check binds the first two row coordinates. The prover then binds the remaining row coordinates and cycles. Set `MAGNETAR_TIMING=1` to see the CPU Spartan elapsed time.

Akita setup tools remain available through `e2e_bench --pins`, `--verifier-pins`, `--verifier-key`, `--prepare-shared-setup`, and `--pcs-sites`.
