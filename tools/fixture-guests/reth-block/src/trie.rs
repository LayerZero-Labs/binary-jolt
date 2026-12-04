//! Authenticated Ethereum MPT reads and updates.
use alloc::{collections::BTreeMap, vec::Vec};
use alloy_primitives::{B256, Bytes};
use alloy_trie::{
    EMPTY_ROOT_HASH, Nibbles,
    nodes::{BranchNode, ExtensionNode, LeafNode, RlpNode, TrieNode},
};

pub fn hash(bytes: &[u8]) -> B256 {
    #[cfg(target_arch = "riscv64")]
    {
        jolt_inlines_keccak256::Keccak256::digest(bytes).into()
    }
    #[cfg(not(target_arch = "riscv64"))]
    {
        alloy_primitives::keccak256(bytes)
    }
}

pub struct Trie(BTreeMap<B256, Bytes>);

impl Trie {
    pub fn new(nodes: Vec<Bytes>) -> Self {
        Self(nodes.into_iter().map(|n| (hash(&n), n)).collect())
    }

    // None at the outer level denotes an incomplete witness, distinct from proven absence.
    pub fn get(&self, root: B256, key: B256) -> Option<Option<Vec<u8>>> {
        if root == EMPTY_ROOT_HASH {
            return Some(None);
        }
        let key = Nibbles::unpack(key);
        let mut path = RlpNode::word_rlp(&root);
        let mut depth = 0;
        loop {
            match self.decode(&path)? {
                TrieNode::EmptyRoot => return Some(None),
                TrieNode::Branch(b) => {
                    let digit = key.get(depth)?;
                    if !b.state_mask.is_bit_set(digit) {
                        return Some(None);
                    }
                    path =
                        b.stack[(0..digit).filter(|&i| b.state_mask.is_bit_set(i)).count()].clone();
                    depth += 1;
                }
                TrieNode::Extension(e) => {
                    if !key.slice(depth..).starts_with(&e.key) {
                        return Some(None);
                    }
                    depth += e.key.len();
                    path = e.child;
                }
                TrieNode::Leaf(l) => return Some((l.key == key.slice(depth..)).then_some(l.value)),
            }
        }
    }

    fn decode(&self, path: &RlpNode) -> Option<TrieNode> {
        let bytes = match path.as_hash() {
            Some(h) => self.0.get(&h)?.as_ref(),
            None => path.as_slice(),
        };
        Some(alloy_rlp::decode_exact(bytes).expect("invalid trie node"))
    }

    pub fn replace(&mut self, root: B256, key: B256, value: Vec<u8>) -> B256 {
        let key = Nibbles::unpack(key);
        let raw = if root == EMPTY_ROOT_HASH {
            alloy_rlp::encode(LeafNode::new(key, value))
        } else {
            self.rewrite(&RlpNode::word_rlp(&root), key, value)
        };
        let digest = hash(&raw);
        self.0.insert(digest, raw.into());
        digest
    }

    pub fn remove(&mut self, root: B256, key: B256) -> Result<B256, B256> {
        let Some(node) = self.remove_at(&RlpNode::word_rlp(&root), Nibbles::unpack(key))? else {
            return Ok(EMPTY_ROOT_HASH);
        };
        let raw = alloy_rlp::encode(node);
        let digest = hash(&raw);
        self.0.insert(digest, raw.into());
        Ok(digest)
    }

    fn prefix(&mut self, prefix: Nibbles, child: TrieNode) -> TrieNode {
        match child {
            TrieNode::Extension(e) => {
                TrieNode::Extension(ExtensionNode::new(prefix.join(&e.key), e.child))
            }
            TrieNode::Leaf(l) => TrieNode::Leaf(LeafNode::new(prefix.join(&l.key), l.value)),
            TrieNode::Branch(_) => TrieNode::Extension(ExtensionNode::new(
                prefix,
                self.child(alloy_rlp::encode(child)),
            )),
            TrieNode::EmptyRoot => unreachable!(),
        }
    }

    // Collapse unary branches and merge adjacent compact paths after removing an occupied leaf.
    fn remove_at(&mut self, path: &RlpNode, key: Nibbles) -> Result<Option<TrieNode>, B256> {
        let node = self.decode(path).ok_or_else(|| path.as_hash().unwrap())?;
        Ok(match node {
            TrieNode::Leaf(l) => {
                assert_eq!(key, l.key);
                None
            }
            TrieNode::Extension(e) => {
                assert!(key.starts_with(&e.key));
                self.remove_at(&e.child, key.slice(e.key.len()..))?
                    .map(|child| self.prefix(e.key, child))
            }
            TrieNode::Branch(mut b) => {
                let digit = key.get(0).unwrap();
                assert!(b.state_mask.is_bit_set(digit));
                let idx = (0..digit).filter(|&i| b.state_mask.is_bit_set(i)).count();
                if let Some(child) = self.remove_at(&b.stack[idx], key.slice(1..))? {
                    b.stack[idx] = self.child(alloy_rlp::encode(child));
                } else {
                    b.stack.remove(idx);
                    b.state_mask.unset_bit(digit);
                }
                if b.stack.len() == 1 {
                    let sole = (0..16).find(|&i| b.state_mask.is_bit_set(i)).unwrap();
                    let path = &b.stack[0];
                    let child = self.decode(path).ok_or_else(|| path.as_hash().unwrap())?;
                    Some(self.prefix(Nibbles::from_nibbles([sole]), child))
                } else {
                    Some(TrieNode::Branch(b))
                }
            }
            TrieNode::EmptyRoot => panic!("missing deleted leaf"),
        })
    }

    fn child(&mut self, raw: Vec<u8>) -> RlpNode {
        if raw.len() < 32 {
            return RlpNode::from_raw(&raw).unwrap();
        }
        let digest = hash(&raw);
        self.0.insert(digest, raw.into());
        RlpNode::word_rlp(&digest)
    }

    fn split(
        &mut self,
        key: Nibbles,
        value: Vec<u8>,
        old_key: Nibbles,
        old_value: Option<Vec<u8>>,
        old_child: Option<RlpNode>,
    ) -> Vec<u8> {
        let common = key.common_prefix_length(&old_key);
        let a = key.get(common).unwrap();
        let b = old_key.get(common).unwrap();
        let left = self.child(alloy_rlp::encode(LeafNode::new(
            key.slice(common + 1..),
            value,
        )));
        let suffix = old_key.slice(common + 1..);
        let right = match old_value {
            Some(bytes) => self.child(alloy_rlp::encode(LeafNode::new(suffix, bytes))),
            None => {
                let child = old_child.unwrap();
                if suffix.is_empty() {
                    child
                } else {
                    self.child(alloy_rlp::encode(ExtensionNode::new(suffix, child)))
                }
            }
        };
        let stack = if a < b {
            alloc::vec![left, right]
        } else {
            alloc::vec![right, left]
        };
        let branch = alloy_rlp::encode(BranchNode::new(stack, ((1u16 << a) | (1u16 << b)).into()));
        if common == 0 {
            branch
        } else {
            let child = self.child(branch);
            alloy_rlp::encode(ExtensionNode::new(key.slice(..common), child))
        }
    }

    fn rewrite(&mut self, path: &RlpNode, key: Nibbles, value: Vec<u8>) -> Vec<u8> {
        let mut node = self.decode(path).expect("missing update witness");
        match &mut node {
            TrieNode::Branch(b) => {
                let digit = key.get(0).unwrap();

                let idx = (0..digit).filter(|&i| b.state_mask.is_bit_set(i)).count();
                if b.state_mask.is_bit_set(digit) {
                    let raw = self.rewrite(&b.stack[idx], key.slice(1..), value);
                    b.stack[idx] = self.child(raw);
                } else {
                    let leaf = self.child(alloy_rlp::encode(LeafNode::new(key.slice(1..), value)));
                    b.stack.insert(idx, leaf);
                    b.state_mask.set_bit(digit);
                }
            }
            TrieNode::Extension(e) => {
                if !key.starts_with(&e.key) {
                    return self.split(key, value, e.key, None, Some(e.child.clone()));
                }
                let raw = self.rewrite(&e.child, key.slice(e.key.len()..), value);
                e.child = self.child(raw);
            }
            TrieNode::Leaf(l) => {
                if l.key != key {
                    return self.split(
                        key,
                        value,
                        l.key,
                        Some(core::mem::take(&mut l.value)),
                        None,
                    );
                }
                l.value = value;
            }
            TrieNode::EmptyRoot => panic!("new trie"),
        }
        alloy_rlp::encode(node)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloy_primitives::U256;
    use alloy_trie::root::storage_root_unsorted;

    #[test]
    fn deletion_matches_alloy_root_after_branch_collapses() {
        let mut trie = Trie::new(Vec::new());
        let mut entries = Vec::new();
        let mut root = EMPTY_ROOT_HASH;
        for (suffix, value) in [(0x1234u16, 1u64), (0x1235, 2), (0x12ff, 3), (0x9876, 4)] {
            let key = B256::from(U256::from(suffix));
            let value = U256::from(value);
            entries.push((key, value));
            root = trie.replace(root, key, alloy_rlp::encode(value));
        }
        assert_eq!(root, storage_root_unsorted(entries.clone()));
        while !entries.is_empty() {
            let (key, _) = entries.remove(0);
            root = trie.remove(root, key).unwrap();
            assert_eq!(root, storage_root_unsorted(entries.clone()));
            assert_eq!(trie.get(root, key), Some(None));
        }
    }
}
