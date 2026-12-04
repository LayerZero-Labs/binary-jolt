"""Collect a mainnet Osaka witness. Requires rlp and eth-hash[pycryptodome]."""
import argparse
import json
import re
import subprocess
from pathlib import Path

import rlp
from eth_hash.auto import keccak

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("number", type=int)
parser.add_argument("native", type=Path)
parser.add_argument("out", type=Path)
parser.add_argument("--rpc", action="append", required=True)
args = parser.parse_args()
args.out.mkdir(exist_ok=True, parents=True)

def rpc(method, params):
    errors = []
    payload = json.dumps(dict(jsonrpc="2.0", id=1, method=method, params=params))
    for url in args.rpc:
        result = subprocess.run(["curl", "-sS", "--max-time", "12", "-H", "Content-Type: application/json",
                                 "--data-binary", payload, url], capture_output=True)
        try:
            data = json.loads(result.stdout)
            if data.get("result") is not None:
                return data["result"]
            errors.append(data.get("error"))
        except ValueError:
            errors.append(result.returncode)
    raise RuntimeError((method, errors))

def raw(s):
    return bytes.fromhex(s.removeprefix("0x"))

def header(b):
    fields = "parentHash sha3Uncles miner stateRoot transactionsRoot receiptsRoot logsBloom difficulty number gasLimit gasUsed timestamp extraData mixHash nonce baseFeePerGas withdrawalsRoot blobGasUsed excessBlobGas parentBeaconBlockRoot requestsHash".split()
    ints = set("difficulty number gasLimit gasUsed timestamp baseFeePerGas blobGasUsed excessBlobGas".split())
    items = [int(b[k], 16) if k in ints else raw(b[k]) for k in fields]
    assert keccak(rlp.encode(items)) == raw(b["hash"])
    return items

block = rpc("eth_getBlockByNumber", [hex(args.number), False])
parent = rpc("eth_getBlockByHash", [block["parentHash"], False])
expected = [block[k] for k in ("hash", "stateRoot", "receiptsRoot")]
assert not block["uncles"]
transactions = []
for tx_hash in block["transactions"]:
    encoded = raw(rpc("eth_getRawTransactionByHash", [tx_hash]))
    assert keccak(encoded) == raw(tx_hash)
    transactions.append(rlp.decode(encoded) if encoded[0] >= 0xc0 else encoded)
withdrawals = [[int(w["index"], 16), int(w["validatorIndex"], 16), raw(w["address"]), int(w["amount"], 16)]
               for w in block["withdrawals"]]
child = rlp.encode([header(block), transactions, [], withdrawals])
parent_header = rlp.encode(header(parent))
nodes, codes = {}, {}
seen = set()
witness = args.out / "witness.rlp"
if witness.exists():
    old_child, old_parent, old_nodes, old_codes = rlp.decode(witness.read_bytes())
    assert (old_child, old_parent) == (child, parent_header)
    nodes.update((keccak(n), n) for n in old_nodes)
    codes.update(("0x" + keccak(c).hex(), c) for c in old_codes)
while True:
    witness.write_bytes(rlp.encode([child, parent_header, list(nodes.values()), list(codes.values())]))
    run = subprocess.run([args.native.resolve(), witness], capture_output=True, text=True)
    if run.returncode == 0:
        assert run.stdout.split() == expected, run.stdout
        break
    # A deletion can expose a sibling outside the prestate read path. The poststate
    # proof can contain that sibling with a merged compact path. Recover its old
    # encoding and accept it only under the hash requested by the guest.
    sibling = re.search(r"need-sibling (0x[0-9a-fA-F]{40}) (0x[0-9a-fA-F]+) (0x[0-9a-fA-F]{64})",run.stderr)
    if sibling:
        address, slot, digest = sibling.groups()
        assert digest not in seen, run.stderr
        seen.add(digest)
        post = rpc("eth_getProof", [address,[slot],block["number"]])
        target = raw(digest)
        for encoded in post["storageProof"][0]["proof"]:
            blob = raw(encoded)
            node = rlp.decode(blob)
            if keccak(blob) == target:
                nodes[target] = blob
                break
            if len(node) == 2:
                path = node[0].hex()
                flag = int(path[0], 16)
                digits = path[1 if flag & 1 else 2:]
                for offset in range(len(digits)+1):
                    suffix = digits[offset:]
                    prefix = format((flag & 2) + len(suffix)%2,"x") + ("" if len(suffix)%2 else "0")
                    candidate = rlp.encode([bytes.fromhex(prefix + suffix),node[1]])
                    if keccak(candidate) == target:
                        nodes[target] = candidate
                        break
        if target not in nodes:
            raise RuntimeError("Missing branch-collapse sibling " + digest)
        continue
    match = re.search(r"need-(account|storage) (0x[0-9a-fA-F]{40})(?: (0x[0-9a-fA-F]+))?", run.stderr)
    if not match or match.group() in seen:
        raise RuntimeError(run.stderr)
    seen.add(match.group())
    _, address, slot = match.groups()
    print(match.group(), flush=True)
    proof = rpc("eth_getProof", [address, [slot] if slot else [], parent["number"]])
    for encoded in proof["accountProof"] + [n for p in proof["storageProof"] for n in p["proof"]]:
        node = raw(encoded)
        nodes[keccak(node)] = node
    if raw(proof["codeHash"]) not in (bytes(32), keccak(b"")) and proof["codeHash"] not in codes:
        code = raw(rpc("eth_getCode", [address, parent["number"]]))
        assert keccak(code) == raw(proof["codeHash"])
        codes[proof["codeHash"]] = code
data = witness.read_bytes()
length = len(data)
prefix = bytearray()
while length >= 128:
    prefix.append((length & 127) | 128)
    length >>= 7
prefix.append(length)
fixture = args.out / "fixture"
fixture.mkdir(exist_ok=True)
(fixture / "input.bin").write_bytes(prefix + data)
(args.out / "expected.bin").write_bytes(b"".join(map(raw,expected)))
(args.out / "block.json").write_text(json.dumps(block, indent=2) + "\n")
print("Authenticated block, state and receipts", *expected)
