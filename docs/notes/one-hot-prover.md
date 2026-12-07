# One-hot prover experiment

The default prover keeps the packed Mosaic trace commitment. It stores addresses as indices and uses those indices in the early sumcheck rounds. The experimental guest prover can commit selectors for every radix-16 digit or for the program-counter digits alone. Both modes verify complete guest executions.

## Witness and sumchecks

CPU replay packs up to 4,096 cycles per batch. When a column repeats the same 64-cycle bit mask throughout the trace, the prover records that mask. Consumers can evaluate the column from just the six low cycle coordinates. Mosaic and the multiplication router map logical columns to stored slots. Columns with a common fingerprint share one slot only after an exact comparison across every replay batch. The router sums the weights of aliased columns before reading their values. Zero RAM columns and empty packed regions can use zero-filled pages without touching each page.

Shout accumulates address weights by residue for its first three cycle rounds. Register Twist reads packed register indices, and idle writes have a sparse representation. The multiplication router evaluates early rounds directly from the routed index on singleton blocks. Its U table is first stored after a challenge. Dense inputs use the general kernels.

Register Twist groups 128-cycle blocks with identical read and write addresses. For each schedule, it sums the initial register values and write increments with the high-coordinate equality weights. The addresses are fixed within each group, so the same weighted values give every product coefficient for the first seven rounds. The prover then materializes only the remaining rows. Traces with more than eight schedules use the ordinary walk. A RAM trace whose accessed cells all start at zero and receive only zero increments has zero product messages. The prover still absorbs each round and computes the address opening.

DL evaluates binary forms from their stored columns and fixed masks. Exact aliases cancel in characteristic two. Identical guards and lanes share reads. An inactive guard can skip its source in the initial grid, and later openings still read the complete source. The guest trace also stores ordinary steps in 32 bytes and keeps advice effects and exceptional addresses separately.

The address tree can represent a repeating block of one-hot addresses plus exceptional rows. Every accepted block is checked against the witness. The background block accounts for the low cycle coordinates. Each exception removes the background contribution and adds the indexed one. Sparse and dense trees share challenges in the same batch.

## Commitments

WHIR commits Reed–Solomon evaluations. Each Merkle leaf depends on the encoded row. The prover reuses a leaf digest only for identical encoded inputs. When coefficient columns repeat, it can encode their distinct values, stream the initial Merkle rows, and reconstruct the queried cosets. Unrelated columns follow the dense encoder. For sparse dictionaries, the opening groups repeated positions within each suffix bank before multiplying by the high-coordinate equality weights.

For repeated eight-coefficient groups, WHIR separates the first coefficient, which contributes unchanged to all eight outputs of the first three additive transform stages. It evaluates each distinct seven-coefficient remainder once per coset. The same identity reconstructs queried rows. The initial opening fold also uses a packed dot product and reuses it for equal adjacent rows. The construction checks the complete dictionary and falls back when the groups have too few repetitions.

Ligerito consumes a ranged source of packed coefficients, exploits known-zero suffixes in its additive transform, and accumulates ring-switch contributions from sparse coefficients. Repeated or sparse groups also reduce work in the first opening fold. For position-major trace codewords of at least 512 MiB, the prover samples coefficient columns before choosing whether to retain the encoded leaves through the frontend. When the sample predicts sufficient repetition, it keeps the Merkle cap and paths, releases the initial codeword and reconstructs only the requested rows at opening. It checks all coefficients before using the compressed column dictionary. For repeating groups of four positions, the commitment and the deferred opening can share the two low transform stages. They keep the first coefficient separate and reuse results only for equal triples of the other coefficients. Set `MAGNETAR_FLOCK_NO_COSET=1` to disable this reuse. High-entropy inputs can use the ordinary encoder. Set `MAGNETAR_FLOCK_DEFER_L0=0` to retain the codeword or `=1` to force release on eligible proof traces.

## Committing the radix-16 selectors

The experimental trace polynomial is \(H(d,a)=[d=\mathrm{digit}(a)]\). There are sixteen Boolean selector positions per digit and one nonzero bit. Thirty-two digit indices fit in each original 128-bit carrier. The commitment consumes four times as many logical carriers, each containing eight digit selectors.

Mosaic produces a claim on the packed bits at \(t=(s,u)\), where the two low coordinates \(s\) select a bit of a digit. The prover sends the sixteen values \(h_d=H(d,u)\). The verifier checks that the packed claim equals

\[
\sum_{d=0}^{15} h_d \sum_{i=0}^3 [\mathrm{bit}_i(d)=1]\,\mathrm{eq}(s,i).
\]

After absorbing the sixteen values, the verifier draws four coordinates \(r\) and opens the selector commitment at \((r,u)\) to \(\sum_d \mathrm{eq}(r,d)h_d\). The projection checks the reconstructed bit claim. Certifying a unique digit encoding would require a separate constraint. The honest source selects exactly one position for each digit, including position zero for each padded digit. Mosaic checks the logical trace. The four-coordinate evaluation adds a multilinear identity test of degree at most four over the challenge field. The experiment binds its own transcript domain, guest instance, encoding and commitment geometry. It supports the single trace slot.

## Committing only the PC selectors

The PC experiment splits each 16-bit low program counter into eight radix-4 digits. The original PC block holds selectors 0 and 1. A second, equally aligned block holds selectors 2 and 3. Other trace components retain their packed encoding. The second block uses unused space at the end of the commitment when it fits. Otherwise the experiment adds one address coordinate. The commitment reads both blocks directly from the packed digits. After Mosaic, the prover converts the PC and its spare block in place and hands the allocation to the opening.

At Mosaic's point, the prover fixes the coordinates inside the block, except for the low bit. It sends the two remaining evaluations for each block prefix. The verifier reconstructs the original PC bits as the sums of selectors 1 and 3, and selectors 2 and 3. It combines these with the ordinary blocks and checks the Mosaic claim. It then samples the low bit and prefix coordinates and authenticates the whole evaluation table with a single PCS opening. The number of extra fields is twice the number of physical block prefixes. The added identity test has degree at most one plus the number of prefix coordinates.

Both selector layouts authenticate the projected execution witness. The verifier's linear projection accepts other representations of the same bits. The experimental verifier has a separate transcript domain. Production admission would require security accounting for the added challenge.

## Isolated kernel timings

These comparisons use the same input on each side. Stages overlap in full proofs, so the savings cannot be added.

| Operation | Input | Original | Optimized |
|---|---|---:|---:|
| Register Twist proof | n25 MUL, three proofs per arm | 735.5 ms | 316.8 ms |
| DL-B proof | n25 MUL, four measured proofs per arm | 721.4 ms | 657.3 ms |
| WHIR expansion and low NTT, per coset | n25 MUL coefficient map, one worker | 7.68 ms | 5.91 ms |
| Ligerito L0 encoding | n20 MUL, 64 lanes, one worker | 130.9 ms | 93.1 ms |
| Ligerito preparation and recovery of 120 queried rows | same witness and geometry | 55.3 ms | 21.8 ms |

The register comparison produced identical 2,873-byte proofs. The Ligerito comparison checked all 8,388,608 codeword words, the Merkle cap, and all queried rows. The WHIR comparison paid a separate 4.9 ms once to build the shared plan.

## Other timing changes

On ARM processors with SHA3 instructions, the prover can use them for Keccak nonce search. It returns the same least nonce. In a paired n25 MUL proof, nonce search fell from 1.575 s to 1.262 s with identical proof bytes. This is a separate contribution to total proving time. Public-input preparation and verification share the last canonical circuit shape, indexed by trace dimension, RAM and PC widths, operation set, and M-table presence. The cache only holds circuits generated from those public parameters. Preparing the public inputs can populate the cache before the first verification. Every call still checks the supplied rows, manifests, key, and statement.

## Measurements

The baseline implementation is `44023ee7b88d80aa3c9509256d3de591fedeeade`. All timed runs used the same Apple M4 Max, native CPU flags, repository worker settings and Cargo profile. The machine had 16 CPU cores and 64 GiB of RAM. The OS was macOS 26.5.2 and the compiler was rustc 1.95.0. The original binary includes the timing hook for repeated verification.

Each sample came from a fresh process. Execution order alternated and each arm had one discarded warmup. Tables show independent medians for each arm. The large traces and the full radix-16 comparison used five measured samples per arm. The fixture guests used three. Witness plus proof is the sum of guest execution, witness assembly, commitment, frontend, and opening in the same process. Key generation and verification are separate. Peak RSS covers the whole process. Warm verifier time is the median of 21 additional verifications per proof. Positive time saved means lower witness-plus-proof time. The [raw samples](one-hot-measurements.jsonl) contain every warmup, proof digest, and measurement.

### Original prover to selective PC commitment

Each cell reads original packed prover → optimized prover committing radix-4 PC selectors. Each large guest executes 33,554,424 instructions. The MUL guest executes one multiplication per 64 instructions. All other trace components use packed coefficients in this experiment.

| Guest | Backend | Witness + proof (s) | Proof (s) | Peak RSS (GiB) | Warm verify (ms) | Time saved |
|---|---|---:|---:|---:|---:|---:|
| ADD | Ligerito Fast | 6.724 → 4.393 | 5.674 → 3.421 | 12.70 → 6.03 | 10.84 → 6.24 | +34.7% |
| ADD | Ligerito Slim | 7.346 → 4.790 | 6.289 → 3.808 | 14.91 → 7.59 | 9.12 → 4.71 | +34.8% |
| ADD | WHIR | 9.667 → 6.100 | 8.617 → 5.115 | 15.48 → 6.46 | 14.51 → 10.64 | +36.9% |
| MUL | Ligerito Fast | 7.820 → 5.671 | 6.735 → 4.648 | 12.67 → 7.51 | 12.32 → 7.69 | +27.5% |
| MUL | Ligerito Slim | 8.618 → 6.263 | 7.543 → 5.247 | 14.60 → 9.32 | 10.88 → 6.42 | +27.3% |
| MUL | WHIR | 11.112 → 7.811 | 10.034 → 6.779 | 15.58 → 8.60 | 15.92 → 12.26 | +29.7% |

This comparison measures the whole implementation, including circuit reuse and ARM nonce search. Its speedup cannot be attributed entirely to the PC encoding.

### Compatible prover

Each cell reads original packed prover → optimized packed prover. Every compatible proof matched the original SHA-256 digest. These two arms use the same transcript and verification rules.

| Guest | Backend | Witness + proof (s) | Proof (s) | Peak RSS (GiB) | Warm verify (ms) | Time saved |
|---|---|---:|---:|---:|---:|---:|
| ADD | Ligerito Fast | 6.724 → 4.391 | 5.674 → 3.418 | 12.70 → 6.09 | 10.84 → 6.20 | +34.7% |
| ADD | Ligerito Slim | 7.346 → 4.768 | 6.289 → 3.799 | 14.91 → 7.65 | 9.12 → 4.88 | +35.1% |
| ADD | WHIR | 9.667 → 5.942 | 8.617 → 4.961 | 15.48 → 6.52 | 14.51 → 10.02 | +38.5% |
| MUL | Ligerito Fast | 7.820 → 5.819 | 6.735 → 4.798 | 12.67 → 7.57 | 12.32 → 7.70 | +25.6% |
| MUL | Ligerito Slim | 8.618 → 6.735 | 7.543 → 5.708 | 14.60 → 9.38 | 10.88 → 6.60 | +21.8% |
| MUL | WHIR | 11.112 → 7.672 | 10.034 → 6.648 | 15.58 → 8.66 | 15.92 → 11.46 | +31.0% |

### Effect of changing only the commitment

Each cell reads optimized experimental packed → optimized experimental PC selectors. The physical commitment dimension is the same in all four cases. The proof adds 32 field values for the projection. The encoding changes the transcript, so honest prover grinding can take a different number of trials in either direction.

| Guest | Backend | Witness + proof (s) | Commit (ms) | Open (ms) | Warm verify (ms) | Time saved |
|---|---|---:|---:|---:|---:|---:|
| ADD | Ligerito Slim | 4.748 → 4.790 | 605 → 616 | 457 → 460 | 4.88 → 4.71 | -0.9% |
| ADD | WHIR | 6.139 → 6.100 | 1331 → 1307 | 983 → 980 | 10.65 → 10.64 | +0.6% |
| MUL | Ligerito Slim | 6.587 → 6.263 | 813 → 806 | 556 → 560 | 6.43 → 6.42 | +4.9% |
| MUL | WHIR | 8.208 → 7.811 | 1814 → 1811 | 1040 → 1045 | 12.14 → 12.26 | +4.8% |

### Full radix-16 commitment

Each cell reads optimized packed → selectors for every radix-16 digit. The guest executes 1,048,568 ADD instructions. The selector codeword has four times as many coefficients. Both arms produce a complete guest proof.

| Guest | Backend | Witness + proof (s) | Proof (s) | Peak RSS (GiB) | Warm verify (ms) | Time saved |
|---|---|---:|---:|---:|---:|---:|
| ADD | Ligerito Fast | 0.226 → 0.290 | 0.176 → 0.240 | 0.31 → 0.86 | 4.88 → 5.12 | -28.3% |
| ADD | WHIR | 0.262 → 0.553 | 0.206 → 0.504 | 0.25 → 0.45 | 8.78 → 9.52 | -111.1% |

### Fixture guests

Each cell reads original packed prover → optimized PC selectors. These inputs include multiplication and hash operations, including the supplied 1,000-iteration SHA-256 chain.

| Guest | Backend | Witness + proof (s) | Proof (s) | Peak RSS (GiB) | Warm verify (ms) | Time saved |
|---|---|---:|---:|---:|---:|---:|
| muldiv | Ligerito Slim | 0.262 → 0.108 | 0.247 → 0.093 | 0.10 → 0.08 | 9.16 → 4.68 | +58.8% |
| muldiv | WHIR | 0.196 → 0.191 | 0.181 → 0.176 | 0.09 → 0.06 | 13.18 → 9.20 | +2.7% |
| sha2-ex | Ligerito Slim | 0.158 → 0.182 | 0.132 → 0.156 | 0.11 → 0.09 | 9.36 → 4.73 | -14.9% |
| sha2-ex | WHIR | 0.132 → 0.138 | 0.107 → 0.113 | 0.10 → 0.08 | 13.29 → 9.17 | -4.9% |
| sha2-chain | Ligerito Slim | 0.708 → 0.707 | 0.603 → 0.592 | 1.07 → 1.17 | 9.04 → 4.54 | +0.1% |
| sha2-chain | WHIR | 0.858 → 0.807 | 0.752 → 0.692 | 1.12 → 1.23 | 13.50 → 9.52 | +5.9% |

### Large SHA-256 chain

The same supplied SHA-256 guest ran 16,000 iterations with the original 32-byte input. This produced an n25 execution with changing hash state. The benchmark used three measured fresh processes per arm after one warmup. Each cell reads original packed prover → optimized PC selectors.

| Backend | Witness + proof (s) | Time saved | Peak RSS (GiB) | Warm verify (ms) |
|---|---:|---:|---:|---:|
| Ligerito Slim | 8.865 → 8.832 | +0.4% | 14.35 → 15.60 | 10.01 → 5.29 |
| WHIR | 11.372 → 11.002 | +3.3% | 15.60 → 16.85 | 15.02 → 11.23 |

The end-to-end gains and memory reductions measured on the n25 ADD and MUL loops do not carry over to this SHA-256 workload.

## Verification

A separate test loaded a fixed proof in a fresh verifier process. It constructed the public inputs and verifier key before timing the first verification. The process did no proving and had never verified a proof. Public input preparation generates the canonical circuit shape and can seed the bounded cache. Each median below uses five processes after one discarded warmup. [Raw first-verification samples](one-hot-cold-verification.jsonl)

| Guest | Backend | Original cold verify (ms) | PC selectors cold verify (ms) |
|---|---|---:|---:|
| ADD | Ligerito Slim | 9.29 | 4.80 |
| ADD | WHIR | 13.57 | 9.14 |
| MUL | Ligerito Slim | 11.07 | 6.75 |
| MUL | WHIR | 15.36 | 11.20 |

The two-backend library, integration, and example suite passed 370 tests and ignored 15. Separate dense-oracle tests checked the vendored WHIR and Ligerito kernels. The selector tests cover a changed projection, a proof from another domain, and caller-supplied circuit rows after warming the circuit cache. All 244 timed processes proved and verified a full guest execution. The driver checked each digest against prior samples when available.

The measured binary SHA-256 digests are `78154d39ca849f44c8a1eb12340a1d567eedcc9b493b9fb9ab145966d20106ed` for the original prover, `a58077d7146aed147d2ec2c1246164f51b8389addcbe7e29063cfd8fd1eba728` for the compatible prover, and `dcdbbdaea048e5a3a0aaff7fe3e5a27569908878d39289e4f632e6e7ef23a612` for the selector experiment.

## Reproduction

Build the two revisions with the same Rust toolchain, native CPU flags, Cargo profile and features.

```sh
RUSTFLAGS='-C target-cpu=native' cargo build --offline --locked \
  --manifest-path crates/magnetar/Cargo.toml --profile build-fast \
  --no-default-features --features pcs-whir,pcs-flock --bin e2e_bench
```

Use two separate binaries. The driver generates the repository's CI ADD and MUL guests, alternates execution order and records peak RSS for each fresh process. It checks the entire proof digest between binaries that use the same encoding and between runs of each encoding.

```sh
python3 tools/ci/one_hot_benchmark.py --base-bin "$BASE_BIN" --head-bin "$HEAD_BIN" \
  --kind add --kind mul --log 25 --repeats 5 --out measurements.jsonl
```

The optional `--verify-reps N` reports the median of N additional verifications of the same proof with a warm key. Both binaries must support this timing option.

For a full packed or radix-16 proof, build the example with the same features and profile. Use the guest's fixture directory, or the guest directory for a generated CI trace.

```sh
RUSTFLAGS='-C target-cpu=native' cargo build --offline --locked --manifest-path crates/magnetar/Cargo.toml \
  --profile build-fast --no-default-features --features pcs-whir,pcs-flock --example radix16_pcs
"$RADIX_BIN" --zkvm "$GUEST" "$FIXTURE" flock-fast one-hot 1
"$RADIX_BIN" --zkvm "$GUEST" "$FIXTURE" whir packed 1
```

Omit `--zkvm` to measure the commitment and opening alone with an independently evaluated claim.

Use the same example binary twice to isolate the commitment encoding.

```sh
python3 tools/ci/one_hot_benchmark.py --base-bin "$RADIX_BIN" --head-bin "$RADIX_BIN" \
  --base-encoding packed --head-encoding pc-one-hot --backend flock-slim --backend whir \
  --kind add --kind mul --log 25 --repeats 5 --verify-reps 21 --out pc-measurements.jsonl
```
