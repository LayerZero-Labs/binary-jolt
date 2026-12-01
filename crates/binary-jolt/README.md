# binary-jolt

The binary-jolt packed frontend implements `specs/binary-jolt` from execution to the single PCS word claim. It is experimental and non-admitted, and it carries no security claim of its own; the security report is `docs/security`.

This crate is its own Cargo workspace root, with its own lockfile and its own Akita pin (`Cargo.toml`). Its `[patch]` of the Jolt Git source points `jolt-field`, `jolt-poly` and `jolt-transcript` at the path crates beside it, so binary-jolt and Akita resolve to one `jolt-field`/`jolt-transcript` identity. The root workspace holds only the Jolt crates binary-jolt builds on; it has no Akita dependency and no `[patch]` of the Jolt Git source.

## Modules and the specification

| Module | Specification | Contents |
| --- | --- | --- |
| `exec`, `rom` | eei.md | RV64I one-cycle executor, micro-ROM rows, the EEI initial state |
| `circuit`, `witness` | 3, artifacts | emitted ram20 circuit (embedded), bit-sliced witness planes |
| `columns` | 4.1–4.2 | committed components, G bases, z column → (component, offset) |
| `protocol` | 5.0, 8 | claims, compressed rounds with grinding, Gruen rounds, jolt-transcript adapters |
| `spartan` (+ `spartan2` kernels) | 5.1 | F2^128 row phase, joint cycle phase (F2 rows free, small-value rounds), F2 row phase, inner phase, segment split |
| `next` | 5.2 | Next sumcheck with the O(n) succ MLE; boundary claims |
| `router` | 5.3–5.5 | shift, load, fresh Inc_ram point and store Routers; tensor MLE evaluators |
| `twist` | 5.6–5.7 | register and RAM Twist (sparse cycle-major read/write checking, Val evaluation) |
| `tree` | 5.0 | product trees batched per (D, n) with leaf opening |
| `shout` | 5.8 | address-first Shout over the 2^14-row micro-ROM |
| `mosaic` | 4.3, 7.1–7.3 | packing of P, lift, grouped batching; the base protocol: its claim G~(r_G) = v_G is the PCS claim (no ring switch) |
| `frontend` | 5.9 | all stages in order, ending in Mosaic's bit claim G~(r_G) = v_G, the PCS claim (the base protocol) |
| `statement` | 2, 8 | parameter-set identity, program image and public memory digests, the transcript instance (items 1–5) |
| `pcs` (feature `pcs-akita`) | 4.3, 7.3, 8, 9 | end-to-end proof: Akita binary-source commitment (item 6), frontend, opening of G~(r_G) = v_G as a width-1 word claim on the same transcript; registered setup, pinned `wide-c-v1` rows |
| `testkit` | — | non-repetitive random RV64I programs, executed and witnessed (tests and benchmarks) |
| `timing` | — | `BINARY_JOLT_TIMING=1` phase spans |

## Transcript order where the specification leaves a choice

Each choice follows the specification's listing order, and the module docs restate it.

- **Spartan.** Z_b is sent for every z block in ascending base. The verifier checks the `public.output` and `const.one` blocks against known values.
- **Routers.**
  - Shift sends Q_kind, XA, E.
  - Load sends Q_ld, ramrv, E.
  - Store sends Inc_ram(ν) right after the fresh point. After its rounds it sends g, Q_st, ramrv(ξ0..5), rv2(ξ0..5), E; X_st is never sent.
- **Twists.**
  - Register Twist sends Val_ρ, Val_ρ′, Inc(ρ_o, r_t), RA1, RA2, WA. After the Val evaluation it sends WA(r_k, r′), Inc(ν1, r′), Inc(ν2, r′).
  - RAM Twist sends Val_ρ1, Val_ρ2, RA, PI(ν1), PI(ν2). After the Val evaluation it sends RA(r_k, r′), Inc(ν1, r′), Inc(ν2, r′).
- **Product trees.** Groups run in ascending D. Per layer, γ comes first, then the rounds (i variables first, then u), the child pairs, and one σ per tree. After the last layer, each tree's leaf values follow in increasing t.
- **Mosaic.** α is drawn per claim, in the orchestrator's claim order.

## Parameter range

PI sits at G index 478·T, which is 2^10-aligned only for n ≥ 9. `mosaic::pack`/`lift` assert this. The specification's range n ≥ 16 satisfies it, and the tests use n ≥ 9 wherever PI is involved.

## Tests

The vectors for `tests/exec_vs_reference.rs` come from the Python reference:

```sh
python3 -B -I crates/binary-jolt/tools/gen_vectors.py . crates/binary-jolt/tests/data/vectors.json
cd crates/binary-jolt
cargo test --release --no-fail-fast
```

Every reduction has an independent dense oracle, wrong-input and tampered-proof tests, and malicious-witness tests. `tests/adversarial.rs` forges each base virtual-defined column end to end, with every other owner kept consistent, and runs the halted and fault programs through the frontend; the forged-witness tests run with `--release` only, because the honest prover's debug assertions stop it on a forged witness. `frontend::tests` runs the whole protocol end to end and checks the final claim G~(r_G) = v_G against the bits of the packed polynomial (a test-only evaluation oracle that stands in for the PCS).

## End-to-end proofs (feature `pcs-akita`, the base protocol)

PCS backends are features, all on by default: `pcs-akita`, `pcs-whir` (binary WHIR) and `pcs-flock` (flock). Exactly one `default-pcs-*` feature names the default backend, `pcs::DefaultPcs`:
`default-pcs-whir`, binary WHIR at rate 1/4 (the opt-in feature `whir-per-role` commits and opens the precommitted slots at rate 1/16); switching it is one feature, e.g.
`--no-default-features --features pcs-akita,pcs-whir,pcs-flock,default-pcs-akita`, and a proof may name another
backend at run time (`pcs::dispatch`). The RV64IMAC protocol below proves with Akita (`pcs::Rv64imacPcs`) whatever the default: `e2e_bench`
without `--pcs` is Akita's RV64IMAC-protocol proof under every default (`tests/e2e_bench_rv64imac.rs`), and it refuses `--pcs` naming
another backend unless `--rv64imac-any-backend` asks for a benchmark of it (not an RV64IMAC proof). A plain build compiles
every registered backend; `--no-default-features` builds the plain frontend, and a backend without the default needs
its default too (`--no-default-features --features pcs-akita,default-pcs-akita`; `--features pcs`, the former name of
`pcs-akita`, alone no longer builds without `default`). Cargo unifies features, so two dependent crates that pick
different `default-pcs-*` features do not build together: the top-level crate picks the default.

`pcs-akita` links the binary-source Akita with the wide-column geometry `wide-c-v1`
(git dependencies on the Akita repository, `Cargo.toml`: binary-source
opening, stage 2 block rows, J6a borrowed carriers, J1b's grouped root, which main's verifier does not use; Rust 1.95;
provenance in `docs/third-party-provenance.md`) and adds `pcs`, `bin/e2e_bench` and
the `pcs_seam` and `e2e_binding` tests.
`pcs::ProverKey`/`pcs::VerifierKey` admit n ∈ [17, 30] (`pcs::N_MIN`, `pcs::N_MAX`; bitz.md M17′), one binary
group of N = 2^log 128-bit carriers (`pcs::log_carriers_with`: 2^(n+1), or 2^(n+2) for some M layouts) read as
words of width 1 (the opened claim is Mosaic's bit claim on G), C = `pcs::columns(log)` (256 up to 2^23
carriers, 512 at 2^24, 1024 at 2^25; the larger rows as pinned), the pinned `wide-c-v1`
catalog row and grinding plan (`pcs::PINS`), and the setup derived from the registered seed;
`pcs::verify` takes no setup argument. Key cache: a process reuses the setup it derived from the
registered seed (Level 0); `VerifierKey::new(log, scratch)` loads `scratch/verifier-setup-log{log}.bin` only
when its SHA-256 equals `pcs::PINS[log − LOG_MIN].verifier_setup` (Level 1, matrix re-derived from the seed), otherwise it
derives the setup and writes the pinned artifact. `e2e_bench --verifier-pins` prints the pins. Set `BINARY_SOURCE_CATALOG_CACHE` to the `wide-c-v1` native
catalogs (otherwise rows are planned). The binding of every statement field is described in
the binding map.

```sh
BINARY_SOURCE_CATALOG_CACHE=<catalogs> RUSTUP_TOOLCHAIN=1.95 CARGO_TARGET_DIR=<scratch> \
  cargo test --release --features pcs
<target>/release/e2e_bench 22 3 [--guest arithmetic.rom --input input128.bin --expect <u64>]
```

## Benchmarks (component timings, not end-to-end proofs)

```sh
CARGO_TARGET_DIR=<scratch>/target cargo build --release --offline --bin frontend_bench
BINARY_JOLT_TIMING=1 RAYON_NUM_THREADS=12 <target>/release/frontend_bench 22 3
```

`frontend_bench` runs `testkit::fixture(n)` (execution and witness), packing, `frontend::prove` and the verifier replay. It does not include the PCS commitment or opening (see `pcs` below).
