# Reth mainnet block benchmark

The guest executes Ethereum mainnet block 26,439,257 with the Reth v2.11.0 block executor. It recovers the transaction senders, authenticates reads against the parent state root, and runs the pre-block calls, seven transactions, and 16 withdrawals. It checks the post-state and receipts roots and returns the block hash and both roots as 96 bytes. The guest supports the Osaka fork and the state operations this block exercises. Account deletions, account wipes, and historical BLOCKHASH reads older than the parent are unsupported.

The [fixture](../../../tests/fixtures/reth-mainnet-26439257) contains the RV64 ELF, memory configuration, public input, and pinned block identity. The input encodes the child block, parent header, trie nodes and accessed bytecode. Its guest instruction count is 25,963,175. Its CPU trace has 32,932,781 active rows and 621,651 padding rows.

The PR benchmark compares the target and PR corpus binaries on the same checked-in bytes. At log 25 it runs three proofs per revision for each of Binary WHIR and Ligerito. See the trace benchmark summary for prove time, verify time, proof size and peak RSS. The job log contains the component timers. Each proof uses Magnetar's research verifier.

## Rebuild the guest

Use Rust 1.99.1 with the RV64 IMAC target and the Jolt CLI from the SDK commit pinned in Cargo.toml. From this directory run the following command.

```sh
JOLT_FUNC_NAME=verify_block RUSTUP_TOOLCHAIN=1.99.1 jolt build \
  -p reth-block-guest --mode no-std --backtrace off --stack-size 524288 --heap-size 4194304 \
  -- --release --locked --features guest
sha256sum target/riscv64imac-unknown-none-elf/release/reth-block-guest
```

## Regenerate the witness

Use an Ethereum archive RPC with eth_getProof and eth_getRawTransactionByHash support. The preparation tool checks the header hashes, reruns the native guest to discover trie reads, and compares its output to the chain. RPC providers can supply different valid proof-node sets. CI uses the exact input pinned in block.json.

```sh
cargo +1.99.1 build --locked
python3 -m pip install rlp 'eth-hash[pycryptodome]'
python3 prepare.py 26439257 target/debug/reth-block-guest target/block --rpc "$ETH_RPC_URL"
```

## Run the CI comparison

From the repository root, pass the two Linux corpus binaries and their revisions. For Ligerito, use the backend selector `flock`.

```sh
python3 tools/ci/trace_benchmark.py --base "$BASE_SHA" --head "$HEAD_SHA" \
  --base-bin "$BASE_CORPUS" --head-bin "$HEAD_CORPUS" --log 25 --kind reth \
  --backend whir --output benchmark.json
```
