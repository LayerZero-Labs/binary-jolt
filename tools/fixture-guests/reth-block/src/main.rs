#![cfg_attr(target_arch = "riscv64", no_std)]
#![cfg_attr(target_arch = "riscv64", no_main)]
extern crate alloc;
mod trie;
use alloc::{collections::BTreeMap, sync::Arc, vec::Vec};
use alloy_consensus::{
    Header,
    proofs::{calculate_transaction_root, calculate_withdrawals_root},
};
use alloy_eips::{eip7840::BlobParams, eip7892::BlobScheduleBlobParams};
use alloy_primitives::{Address, B256, Bytes, U256};
use alloy_trie::TrieAccount;
use evm2::{
    bytecode::Bytecode,
    evm::{AccountInfo, Database, Db},
};
use reth_chainspec::{Chain, ChainSpec, DepositContract, EthereumHardfork, mainnet};
use reth_ethereum_primitives::{Block, Receipt};
use reth_evm::{BlockExecutorFactory, ConfigureEvm};
use reth_evm_ethereum::{EthBlockExecutorFactory, EthEvmConfig};
use reth_primitives_traits::Block as _;
use trie::{Trie, hash};

#[derive(alloy_rlp::RlpDecodable)]
struct Witness {
    block: Bytes,
    parent: Bytes,
    nodes: Vec<Bytes>,
    codes: Vec<Bytes>,
}

struct WitnessDb {
    trie: Trie,
    codes: BTreeMap<B256, Bytes>,
    state_root: B256,
    parent_number: u64,
    parent_hash: B256,
}
impl WitnessDb {
    fn account(&self, address: &Address) -> Option<TrieAccount> {
        self.trie
            .get(self.state_root, hash(address.as_slice()))
            .unwrap_or_else(|| panic!("need-account {address:#x}"))
            .map(|r| alloy_rlp::decode_exact(r).unwrap())
    }
}
impl Database for WitnessDb {
    type Error = core::convert::Infallible;
    fn get_account(&mut self, address: &Address) -> Result<Option<AccountInfo>, Self::Error> {
        Ok(self.account(address).map(|a| AccountInfo {
            balance: a.balance,
            nonce: a.nonce,
            code_hash: a.code_hash,
            code: None,
            ..Default::default()
        }))
    }
    fn get_code_by_hash(&mut self, key: &B256) -> Result<Bytecode, Self::Error> {
        Ok(Bytecode::new_raw(
            self.codes
                .get(key)
                .expect("missing authenticated code")
                .clone(),
        ))
    }
    fn get_storage(&mut self, address: &Address, key: &U256) -> Result<U256, Self::Error> {
        let Some(a) = self.account(address) else {
            return Ok(U256::ZERO);
        };
        let val = self
            .trie
            .get(a.storage_root, hash(&key.to_be_bytes::<32>()))
            .unwrap_or_else(|| panic!("need-storage {address:#x} {key:#x}"));
        Ok(val
            .map(|r| alloy_rlp::decode_exact(r).unwrap())
            .unwrap_or_default())
    }
    fn get_block_hash(&mut self, n: &U256) -> Result<B256, Self::Error> {
        assert_eq!(
            *n,
            U256::from(self.parent_number),
            "historical block witness required"
        );
        Ok(self.parent_hash)
    }
}

fn replay(input: &[u8]) -> ([u8; 32], [u8; 32], [u8; 32]) {
    use reth_evm::BlockExecutor;
    let w: Witness = alloy_rlp::decode_exact(input).unwrap();
    let block: Block = alloy_rlp::decode_exact(w.block).unwrap();
    let parent: Header = alloy_rlp::decode_exact(&w.parent).unwrap();
    let parent_hash = hash(&w.parent);
    assert_eq!(block.header.parent_hash, parent_hash);
    assert_eq!(block.header.number, parent.number.checked_add(1).unwrap());
    assert!(
        block.body.ommers.is_empty()
            && block.header.ommers_hash == alloy_consensus::EMPTY_OMMER_ROOT_HASH
    );
    assert_eq!(
        calculate_transaction_root(&block.body.transactions),
        block.header.transactions_root
    );
    assert_eq!(
        Some(calculate_withdrawals_root(
            block.body.withdrawals.as_ref().unwrap()
        )),
        block.header.withdrawals_root
    );
    let block = block.try_into_recovered().unwrap();
    let h = block.header();
    let mut db = WitnessDb {
        trie: Trie::new(w.nodes),
        codes: w.codes.into_iter().map(|c| (hash(&c), c)).collect(),
        state_root: parent.state_root,
        parent_number: parent.number,
        parent_hash,
    };
    let chain = Arc::new(ChainSpec {
        chain: Chain::mainnet(),
        hardforks: EthereumHardfork::mainnet().into(),
        deposit_contract: Some(DepositContract::new(
            alloy_eips::eip6110::MAINNET_DEPOSIT_CONTRACT_ADDRESS,
            11052984,
            alloy_primitives::b256!(
                "649bbc62d0e31342afea4e5cd82d4049e7e1ee912fc0889aa790803be39038c5"
            ),
        )),
        blob_params: BlobScheduleBlobParams::default().with_scheduled([
            (mainnet::MAINNET_BPO1_TIMESTAMP, BlobParams::bpo1()),
            (mainnet::MAINNET_BPO2_TIMESTAMP, BlobParams::bpo2()),
        ]),
        ..Default::default()
    });
    let config = EthEvmConfig::new(chain.clone());
    let env = config.evm_env(h).unwrap();
    assert_eq!(env.spec, evm2::SpecId::OSAKA);
    let factory = EthBlockExecutorFactory::new(chain);
    let evm = factory.evm_with_env(Db::new(&mut db), env);
    let ctx = config.context_for_block(block.sealed_block()).unwrap();
    let mut executor = factory.create_executor(evm, ctx);
    executor.apply_pre_execution_changes().unwrap();
    for tx in block.transactions_recovered() {
        executor.execute_transaction(tx).unwrap();
    }
    let out = executor.finish().unwrap();
    assert_eq!(out.result.gas_used, h.gas_used);
    assert_eq!(Some(out.result.blob_gas_used), h.blob_gas_used);
    assert_eq!(Some(out.result.requests.requests_hash()), h.requests_hash);
    let receipts = Receipt::calculate_receipt_root_no_memo(&out.result.receipts);
    assert_eq!(receipts, h.receipts_root);
    let mut root = parent.state_root;
    for (addr, change) in out.state.state {
        assert!(!change.status.was_destroyed(), "account wipe unsupported");
        if change.info == change.original_info && change.storage.values().all(|s| !s.is_changed()) {
            continue;
        }
        let info = change.info.expect("account deletion unsupported");
        let mut acct = db.account(&addr).unwrap_or_default();
        for (k, s) in change.storage {
            if !s.is_changed() {
                continue;
            }
            let key = hash(&k.to_be_bytes::<32>());
            acct.storage_root = if s.present_value.is_zero() {
                db.trie
                    .remove(acct.storage_root, key)
                    .unwrap_or_else(|digest| panic!("need-sibling {addr:#x} {k:#x} {digest:#x}"))
            } else {
                db.trie
                    .replace(acct.storage_root, key, alloy_rlp::encode(s.present_value))
            };
        }
        acct.nonce = info.nonce;
        acct.balance = info.balance;
        acct.code_hash = info.code_hash;
        root = db
            .trie
            .replace(root, hash(addr.as_slice()), alloy_rlp::encode(acct));
    }
    assert_eq!(root, h.state_root);
    (hash(&alloy_rlp::encode(h)).0, root.0, receipts.0)
}

#[cfg(target_arch = "riscv64")]
#[jolt::provable(
    stack_size = 524288,
    heap_size = 4194304,
    max_input_size = 1048576,
    max_output_size = 128,
    max_trace_length = 33554432
)]
fn verify_block(input: &[u8]) -> ([u8; 32], [u8; 32], [u8; 32]) {
    replay(input)
}

#[cfg(not(target_arch = "riscv64"))]
fn main() {
    let bytes = std::fs::read(std::env::args_os().nth(1).expect("witness file")).unwrap();
    let (block, state, receipts) = replay(&bytes);
    println!(
        "{} {} {}",
        B256::from(block),
        B256::from(state),
        B256::from(receipts)
    );
}
