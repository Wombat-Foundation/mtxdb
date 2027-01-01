//! Persistent immutable MSC4511 causal tries with structural sharing.
//!
//! The store keeps canonical causal-trie nodes in a write-once collection.
//! Every node record is content-addressed by the first 16 bytes of its full
//! 32-byte canonical hash; reads recompute the canonical hash and reject any
//! mismatch. New keys only copy the path to the root and reuse unchanged
//! subtrees by hash, so roots share history across branches. A batch inserts
//! all keys in memory first and writes only nodes reachable from the final
//! root, in the same transaction as the root metadata record.
//!
//! Root metadata records carry a pinned flag. Checkpoints name retained roots
//! by label. Garbage collection marks nodes reachable from pinned roots and
//! checkpoint roots and removes every unreachable node and root metadata record
//! in a version-guarded transaction. Proofs read the stored nodes directly;
//! they never reconstruct an in-memory trie.

#![allow(clippy::arithmetic_side_effects)]

use std::collections::{BTreeMap, BTreeSet};

use base64::engine::general_purpose::URL_SAFE_NO_PAD;
use base64::Engine as _;
use bytes::Bytes;
use rezzy::unstable::msc4511::merkle::causal::{
    CausalProof, CausalQueryKind, ProofStep, ProofTerminal,
};

use crate::database::{Database, DatabaseTransaction};
use crate::event_record::decode_event_record;
use crate::interop::event_record_id;
use crate::layout::ShardType;
use crate::storage::{NodeData, NodeId, StorageEngine, StorageError};
use crate::template::{derive_collection_id, MEMBER_NAMESPACE_INTL};

/// Full 32-byte MSC4511 hash.
pub type Hash = [u8; 32];
/// Maximum depth accepted in a causal leaf.
pub const MAX_EVENT_DEPTH: u64 = (1_u64 << 53) - 1;

const NODE_MAGIC: [u8; 4] = *b"CTN1";
const ROOT_MAGIC: [u8; 4] = *b"CTR1";
const CHECKPOINT_MAGIC: [u8; 4] = *b"CTC1";
const KIND_LEAF: u8 = 1;
const KIND_BRANCH: u8 = 2;
const KIND_LEAF_REF: u8 = 3;
const ROOT_RECORD_LEN: usize = 4 + 32 + 8 + 1;

fn h(parts: &[&[u8]]) -> Hash {
    let mut hasher = blake3::Hasher::new();
    for part in parts {
        hasher.update(part);
    }
    *hasher.finalize().as_bytes()
}

fn causal_empty_hash() -> Hash {
    h(&[b"msc4511:causal-empty:blake3:v1"])
}

fn causal_leaf_hash(key: &Hash, depth: u64) -> Hash {
    h(&[b"msc4511:causal-leaf:blake3:v1", key, &depth.to_be_bytes()])
}

fn bit(key: &Hash, index: usize) -> u8 {
    key[index / 8] >> (7 - index % 8) & 1
}

fn mask(key: &Hash, depth: usize) -> Hash {
    let mut out = [0_u8; 32];
    let bytes = depth.div_ceil(8);
    out[..bytes].copy_from_slice(&key[..bytes]);
    if depth % 8 != 0 {
        out[bytes - 1] &= 0xFF << (8 - depth % 8);
    }
    out
}

fn first_differing_bit(a: &Hash, b: &Hash) -> usize {
    for index in 0..256 {
        if bit(a, index) != bit(b, index) {
            return index;
        }
    }
    256
}

fn prefix_matches(key: &Hash, prefix: &Hash, depth: usize) -> bool {
    (0..depth).all(|index| bit(key, index) == bit(prefix, index))
}

fn causal_branch_hash(depth: u8, prefix: &Hash, left: &(Hash, u64), right: &(Hash, u64)) -> Hash {
    let depth_bits = usize::from(depth);
    let masked = mask(prefix, depth_bits);
    h(&[
        b"msc4511:causal-branch:blake3:v1",
        &u16::from(depth).to_be_bytes(),
        &masked[..depth_bits.div_ceil(8)],
        &left.0,
        &left.1.to_be_bytes(),
        &right.0,
        &right.1.to_be_bytes(),
    ])
}

fn node_id(hash: &Hash) -> NodeId {
    let mut id = [0_u8; 16];
    id.copy_from_slice(&hash[..16]);
    id
}

fn root_id(hash: &Hash) -> NodeId {
    let mut input = b"causal-root-id:".to_vec();
    input.extend_from_slice(hash);
    let digest = h(&[&input]);
    let mut id = [0_u8; 16];
    id.copy_from_slice(&digest[..16]);
    id
}

fn checkpoint_id(label: &str) -> NodeId {
    let mut input = b"causal-checkpoint-id:".to_vec();
    input.extend_from_slice(label.as_bytes());
    let digest = h(&[&input]);
    let mut id = [0_u8; 16];
    id.copy_from_slice(&digest[..16]);
    id
}

/// A root handle: canonical root hash and committed key count.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Root {
    /// Canonical causal root hash.
    pub hash: Hash,
    /// Number of leaves under the root.
    pub count: u64,
}

/// A retained root and whether it is pinned.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RootRecord {
    /// Root hash and count.
    pub root: Root,
    /// Whether the root is explicitly retained.
    pub pinned: bool,
}

/// Result of inserting a batch and publishing its root.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct InsertResult {
    /// Final published root.
    pub root: Root,
    /// Number of node records newly written by this publication.
    pub written_nodes: usize,
    /// Raw bytes written for newly created node records.
    pub written_bytes: usize,
}

/// Accumulated garbage-collection result.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct GcReport {
    /// Node records kept because they are reachable from retained roots.
    pub retained_nodes: usize,
    /// Node records removed as unreachable.
    pub removed_nodes: usize,
    /// Root metadata records removed as unreferenced.
    pub removed_roots: usize,
}

/// Errors specific to causal-trie storage beyond [`StorageError`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CausalTrieError {
    /// A key already has a different committed depth.
    ConflictingDepth {
        /// New depth.
        existing: u64,
        /// Attempted depth.
        requested: u64,
    },
    /// A depth is outside the valid event-depth range.
    InvalidDepth(u64),
    /// A checkpoint label is empty or too long.
    InvalidLabel,
}

impl core::fmt::Display for CausalTrieError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::ConflictingDepth {
                existing,
                requested,
            } => {
                write!(f, "causal depth conflict: {existing} vs {requested}")
            }
            Self::InvalidDepth(depth) => write!(f, "invalid causal depth {depth}"),
            Self::InvalidLabel => f.write_str("invalid causal checkpoint label"),
        }
    }
}

impl std::error::Error for CausalTrieError {}

impl From<CausalTrieError> for StorageError {
    fn from(error: CausalTrieError) -> Self {
        StorageError::Corrupt(error.to_string())
    }
}

fn corrupt(reason: &str) -> StorageError {
    StorageError::Corrupt(format!("causal trie: {reason}"))
}

fn varint_encode(mut value: u64, out: &mut Vec<u8>) {
    loop {
        let mut byte = u8::try_from(value & 0x7F).unwrap_or(0);
        value >>= 7;
        if value != 0 {
            byte |= 0x80;
        }
        out.push(byte);
        if value == 0 {
            break;
        }
    }
}

fn varint_decode(bytes: &[u8]) -> Result<(u64, usize), StorageError> {
    let mut value = 0_u64;
    let mut shift = 0_u32;
    for (index, byte) in bytes.iter().copied().enumerate() {
        if shift >= 64 || index >= 10 {
            return Err(corrupt("leaf depth varint overflow"));
        }
        let low = u64::from(byte & 0x7F);
        if shift == 63 && low > 1 {
            return Err(corrupt("leaf depth varint overflow"));
        }
        value |= low << shift;
        if byte & 0x80 == 0 {
            if index > 0 && byte == 0 {
                return Err(corrupt("noncanonical leaf depth varint"));
            }
            return Ok((value, index + 1));
        }
        shift += 7;
    }
    Err(corrupt("truncated leaf depth varint"))
}

#[derive(Debug, Clone, Copy)]
struct StoredNode {
    hash: Hash,
    count: u64,
    kind: NodeKindRef,
}

#[derive(Debug, Clone, Copy)]
enum NodeKindRef {
    Leaf {
        key: Hash,
        depth: u64,
    },
    Branch {
        depth: u8,
        prefix: Hash,
        left: (Hash, u64),
        right: (Hash, u64),
    },
}

/// Dual 32-byte hash payload for event ID mapping.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct LeafReferenceConfig {
    pool: ShardType,
    collection: [u8; 16],
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum LeafEncoding {
    FullKey,
    EventRecordReference(LeafReferenceConfig),
}

/// Canonical Matrix event ID (`$` plus unpadded base64url root) for a hash.
#[must_use]
pub fn event_id_from_root(root: &Hash) -> String {
    format!("${}", URL_SAFE_NO_PAD.encode(root))
}

/// Decodes a canonical event ID back to its 32-byte event root.
///
/// # Errors
/// Returns [`StorageError::Corrupt`] when the identifier is not canonical.
pub fn root_from_event_id(event_id: &str) -> Result<Hash, StorageError> {
    let encoded = event_id
        .strip_prefix('$')
        .ok_or_else(|| corrupt("event id has no dollar prefix"))?;
    let raw = URL_SAFE_NO_PAD
        .decode(encoded.as_bytes())
        .map_err(|_| corrupt("event id is not unpadded base64url"))?;
    let root: Hash = raw
        .try_into()
        .map_err(|_| corrupt("event id root length is not 32 bytes"))?;
    if URL_SAFE_NO_PAD.encode(root) != encoded {
        return Err(corrupt("event id is not canonical"));
    }
    Ok(root)
}

fn event_record_id_for_root(root: &Hash) -> [u8; 16] {
    event_record_id(event_id_from_root(root).as_bytes())
}

fn resolve_event_record_key(
    txn: &DatabaseTransaction<'_>,
    config: LeafReferenceConfig,
    id: &[u8; 16],
) -> Result<Hash, StorageError> {
    let records = txn.get(config.pool, &config.collection, &[*id])?;
    let Some(record) = records.into_iter().next().flatten() else {
        return Err(corrupt("missing event record for leaf reference"));
    };
    let event = decode_event_record(&record.bytes)?;
    if event_record_id(&event.event_id) != *id {
        return Err(corrupt("event record id does not match leaf reference"));
    }
    let text = core::str::from_utf8(&event.event_id)
        .map_err(|_| corrupt("referenced event id is not UTF-8"))?;
    let root = root_from_event_id(text)?;
    if event_record_id_for_root(&root) != *id {
        return Err(corrupt("referenced event id does not map to its root"));
    }
    Ok(root)
}

fn encode_node(kind: &NodeKindRef, encoding: LeafEncoding) -> Vec<u8> {
    let mut out = Vec::with_capacity(96);
    out.extend_from_slice(&NODE_MAGIC);
    match kind {
        NodeKindRef::Leaf { key, depth } => match encoding {
            LeafEncoding::FullKey => {
                out.push(KIND_LEAF);
                out.extend_from_slice(key);
                varint_encode(*depth, &mut out);
            }
            LeafEncoding::EventRecordReference(_) => {
                out.push(KIND_LEAF_REF);
                out.extend_from_slice(&event_record_id_for_root(key));
                varint_encode(*depth, &mut out);
            }
        },
        NodeKindRef::Branch {
            depth,
            prefix,
            left,
            right,
        } => {
            out.push(KIND_BRANCH);
            out.extend_from_slice(&u16::from(*depth).to_be_bytes());
            let bytes = usize::from(*depth).div_ceil(8);
            out.extend_from_slice(&prefix[..bytes]);
            out.extend_from_slice(&left.0);
            out.extend_from_slice(&left.1.to_be_bytes());
            out.extend_from_slice(&right.0);
            out.extend_from_slice(&right.1.to_be_bytes());
        }
    }
    out
}

fn recompute_kind(kind: &NodeKindRef) -> Hash {
    match kind {
        NodeKindRef::Leaf { key, depth } => causal_leaf_hash(key, *depth),
        NodeKindRef::Branch {
            depth,
            prefix,
            left,
            right,
        } => causal_branch_hash(*depth, prefix, left, right),
    }
}

type LeafResolver<'a> = &'a dyn Fn(&[u8; 16]) -> Result<Hash, StorageError>;

#[allow(clippy::too_many_lines)]
fn decode_node(
    bytes: &[u8],
    resolver: Option<LeafResolver<'_>>,
) -> Result<StoredNode, StorageError> {
    if bytes.get(..4) != Some(NODE_MAGIC.as_slice()) {
        return Err(corrupt("node magic"));
    }
    let rest = bytes.get(4..).ok_or_else(|| corrupt("truncated node"))?;
    match rest.first().copied() {
        Some(KIND_LEAF) => {
            let key = rest
                .get(1..33)
                .ok_or_else(|| corrupt("truncated leaf key"))?;
            let mut key_bytes = [0_u8; 32];
            key_bytes.copy_from_slice(key);
            let (depth, used) = varint_decode(&rest[33..])?;
            if used != rest.len() - 33 {
                return Err(corrupt("trailing leaf bytes"));
            }
            if depth == 0 || depth > MAX_EVENT_DEPTH {
                return Err(corrupt("invalid leaf depth"));
            }
            let kind = NodeKindRef::Leaf {
                key: key_bytes,
                depth,
            };
            Ok(StoredNode {
                hash: recompute_kind(&kind),
                count: 1,
                kind,
            })
        }
        Some(KIND_LEAF_REF) => {
            let id = rest
                .get(1..17)
                .ok_or_else(|| corrupt("truncated leaf reference"))?;
            let mut reference = [0_u8; 16];
            reference.copy_from_slice(id);
            let (depth, used) = varint_decode(&rest[17..])?;
            if used != rest.len() - 17 {
                return Err(corrupt("trailing leaf reference bytes"));
            }
            if depth == 0 || depth > MAX_EVENT_DEPTH {
                return Err(corrupt("invalid leaf depth"));
            }
            let resolve = resolver.ok_or_else(|| corrupt("leaf reference without resolver"))?;
            let key = resolve(&reference)?;
            let kind = NodeKindRef::Leaf { key, depth };
            Ok(StoredNode {
                hash: recompute_kind(&kind),
                count: 1,
                kind,
            })
        }
        Some(KIND_BRANCH) => {
            let depth = u16::from_be_bytes(
                rest.get(1..3)
                    .ok_or_else(|| corrupt("truncated branch depth"))?
                    .try_into()
                    .map_err(|_| corrupt("branch depth"))?,
            );
            let depth = u8::try_from(depth).map_err(|_| corrupt("branch depth > 255"))?;
            let prefix_bytes = usize::from(depth).div_ceil(8);
            let prefix_slice = rest
                .get(3..3 + prefix_bytes)
                .ok_or_else(|| corrupt("truncated branch prefix"))?;
            let mut prefix = [0_u8; 32];
            prefix[..prefix_bytes].copy_from_slice(prefix_slice);
            if prefix_bytes > 0
                && depth % 8 != 0
                && prefix[prefix_bytes - 1] & ((1_u8 << (8 - depth % 8)) - 1) != 0
            {
                return Err(corrupt("noncanonical branch prefix padding"));
            }
            let fields = 3 + prefix_bytes;
            let left_hash = rest
                .get(fields..fields + 32)
                .ok_or_else(|| corrupt("truncated left hash"))?;
            let left_count = u64::from_be_bytes(
                rest.get(fields + 32..fields + 40)
                    .ok_or_else(|| corrupt("truncated left count"))?
                    .try_into()
                    .map_err(|_| corrupt("left count"))?,
            );
            let right_hash = rest
                .get(fields + 40..fields + 72)
                .ok_or_else(|| corrupt("truncated right hash"))?;
            let right_count = u64::from_be_bytes(
                rest.get(fields + 72..fields + 80)
                    .ok_or_else(|| corrupt("truncated right count"))?
                    .try_into()
                    .map_err(|_| corrupt("right count"))?,
            );
            if fields + 80 != rest.len() {
                return Err(corrupt("trailing branch bytes"));
            }
            let mut left = [0_u8; 32];
            let mut right = [0_u8; 32];
            left.copy_from_slice(left_hash);
            right.copy_from_slice(right_hash);
            if left_count == 0 || right_count == 0 {
                return Err(corrupt("branch child count is zero"));
            }
            let count = left_count
                .checked_add(right_count)
                .ok_or_else(|| corrupt("branch count overflow"))?;
            let kind = NodeKindRef::Branch {
                depth,
                prefix,
                left: (left, left_count),
                right: (right, right_count),
            };
            Ok(StoredNode {
                hash: recompute_kind(&kind),
                count,
                kind,
            })
        }
        _ => Err(corrupt("unknown node kind")),
    }
}

fn load_node(
    txn: &DatabaseTransaction<'_>,
    pool: ShardType,
    collection: [u8; 16],
    encoding: LeafEncoding,
    expected: &Hash,
) -> Result<StoredNode, StorageError> {
    let records = txn.get(pool, &collection, &[node_id(expected)])?;
    let Some(record) = records.into_iter().next().flatten() else {
        return Err(corrupt("missing node"));
    };
    let node = match encoding {
        LeafEncoding::FullKey => decode_node(&record.bytes, None)?,
        LeafEncoding::EventRecordReference(config) => {
            let resolver = |id: &[u8; 16]| resolve_event_record_key(txn, config, id);
            decode_node(&record.bytes, Some(&resolver))?
        }
    };
    if node.hash != *expected {
        return Err(corrupt("node hash mismatch"));
    }
    Ok(node)
}

#[derive(Debug, Clone)]
enum WorkChild {
    Stored(Hash, u64),
    New(Box<WorkNode>),
}

#[derive(Debug, Clone)]
enum WorkNode {
    Leaf {
        key: Hash,
        depth: u64,
    },
    Branch {
        depth: u8,
        prefix: Hash,
        left: WorkChild,
        right: WorkChild,
    },
}

impl WorkNode {
    fn from_stored(node: StoredNode) -> Self {
        match node.kind {
            NodeKindRef::Leaf { key, depth } => Self::Leaf { key, depth },
            NodeKindRef::Branch {
                depth,
                prefix,
                left,
                right,
            } => Self::Branch {
                depth,
                prefix,
                left: WorkChild::Stored(left.0, left.1),
                right: WorkChild::Stored(right.0, right.1),
            },
        }
    }
}

fn materialize(
    node: WorkNode,
    out: &mut BTreeMap<Hash, Vec<u8>>,
    encoding: LeafEncoding,
) -> Result<(Hash, u64), StorageError> {
    let (kind, count) = match node {
        WorkNode::Leaf { key, depth } => (NodeKindRef::Leaf { key, depth }, 1),
        WorkNode::Branch {
            depth,
            prefix,
            left,
            right,
        } => {
            let mut emit = |child: WorkChild| -> Result<(Hash, u64), StorageError> {
                match child {
                    WorkChild::Stored(hash, count) => Ok((hash, count)),
                    WorkChild::New(node) => materialize(*node, out, encoding),
                }
            };
            let left = emit(left)?;
            let right = emit(right)?;
            let count = left
                .1
                .checked_add(right.1)
                .ok_or_else(|| corrupt("branch count overflow"))?;
            (
                NodeKindRef::Branch {
                    depth,
                    prefix,
                    left,
                    right,
                },
                count,
            )
        }
    };
    let hash = recompute_kind(&kind);
    let bytes = encode_node(&kind, encoding);
    out.insert(hash, bytes);
    Ok((hash, count))
}

#[allow(clippy::too_many_lines)]
fn insert_work(
    txn: &DatabaseTransaction<'_>,
    pool: ShardType,
    collection: [u8; 16],
    encoding: LeafEncoding,
    node: WorkNode,
    key: Hash,
    depth: u64,
) -> Result<WorkNode, StorageError> {
    match node {
        WorkNode::Leaf {
            key: existing_key,
            depth: existing_depth,
        } => {
            if existing_key == key {
                if existing_depth != depth {
                    return Err(CausalTrieError::ConflictingDepth {
                        existing: existing_depth,
                        requested: depth,
                    }
                    .into());
                }
                return Ok(WorkNode::Leaf { key, depth });
            }
            let split = first_differing_bit(&existing_key, &key);
            if split >= 256 {
                return Err(corrupt("distinct keys have no differing bit"));
            }
            let split_u8 = u8::try_from(split).map_err(|_| corrupt("split depth > 255"))?;
            let existing_prefix = mask(&existing_key, split);
            let existing = WorkChild::New(Box::new(WorkNode::Leaf {
                key: existing_key,
                depth: existing_depth,
            }));
            let incoming = WorkChild::New(Box::new(WorkNode::Leaf { key, depth }));
            if bit(&existing_key, split) == 0 {
                Ok(WorkNode::Branch {
                    depth: split_u8,
                    prefix: existing_prefix,
                    left: existing,
                    right: incoming,
                })
            } else {
                Ok(WorkNode::Branch {
                    depth: split_u8,
                    prefix: existing_prefix,
                    left: incoming,
                    right: existing,
                })
            }
        }
        WorkNode::Branch {
            depth: branch_depth,
            prefix,
            left,
            right,
        } => {
            let depth_usize = usize::from(branch_depth);
            if !prefix_matches(&key, &prefix, depth_usize) {
                let split = first_differing_bit(&prefix, &key);
                if split >= depth_usize {
                    return Err(corrupt("branch prefix mismatch"));
                }
                let split_u8 = u8::try_from(split).map_err(|_| corrupt("split depth > 255"))?;
                let new_prefix = mask(&prefix, split);
                let existing = WorkChild::New(Box::new(WorkNode::Branch {
                    depth: branch_depth,
                    prefix,
                    left,
                    right,
                }));
                let incoming = WorkChild::New(Box::new(WorkNode::Leaf { key, depth }));
                if bit(&key, split) == 0 {
                    return Ok(WorkNode::Branch {
                        depth: split_u8,
                        prefix: new_prefix,
                        left: incoming,
                        right: existing,
                    });
                }
                return Ok(WorkNode::Branch {
                    depth: split_u8,
                    prefix: new_prefix,
                    left: existing,
                    right: incoming,
                });
            }
            let go_left = bit(&key, depth_usize) == 0;
            let (child, other, child_is_left) = if go_left {
                (left, right, true)
            } else {
                (right, left, false)
            };
            let child_node = match child {
                WorkChild::Stored(hash, _) => {
                    let stored = load_node(txn, pool, collection, encoding, &hash)?;
                    WorkNode::from_stored(stored)
                }
                WorkChild::New(node) => *node,
            };
            let updated = insert_work(txn, pool, collection, encoding, child_node, key, depth)?;
            let updated = WorkChild::New(Box::new(updated));
            if child_is_left {
                Ok(WorkNode::Branch {
                    depth: branch_depth,
                    prefix,
                    left: updated,
                    right: other,
                })
            } else {
                Ok(WorkNode::Branch {
                    depth: branch_depth,
                    prefix,
                    left: other,
                    right: updated,
                })
            }
        }
    }
}

fn encode_root_record(root: &Root, pinned: bool) -> Vec<u8> {
    let mut out = Vec::with_capacity(ROOT_RECORD_LEN);
    out.extend_from_slice(&ROOT_MAGIC);
    out.extend_from_slice(&root.hash);
    out.extend_from_slice(&root.count.to_be_bytes());
    out.push(u8::from(pinned));
    out
}

fn decode_root_record(bytes: &[u8]) -> Result<RootRecord, StorageError> {
    if bytes.len() != ROOT_RECORD_LEN || bytes.get(..4) != Some(ROOT_MAGIC.as_slice()) {
        return Err(corrupt("root metadata record"));
    }
    let mut hash = [0_u8; 32];
    hash.copy_from_slice(&bytes[4..36]);
    let count = u64::from_be_bytes(
        bytes[36..44]
            .try_into()
            .map_err(|_| corrupt("root count"))?,
    );
    match bytes[44] {
        0 | 1 => Ok(RootRecord {
            root: Root { hash, count },
            pinned: bytes[44] == 1,
        }),
        _ => Err(corrupt("root pinned flag")),
    }
}

fn encode_checkpoint(label: &str, root: &Root) -> Vec<u8> {
    let mut out = Vec::with_capacity(4 + 4 + label.len() + 40);
    out.extend_from_slice(&CHECKPOINT_MAGIC);
    out.extend_from_slice(&u32::try_from(label.len()).unwrap_or(u32::MAX).to_be_bytes());
    out.extend_from_slice(label.as_bytes());
    out.extend_from_slice(&root.hash);
    out.extend_from_slice(&root.count.to_be_bytes());
    out
}

fn decode_checkpoint(bytes: &[u8]) -> Result<(String, Root), StorageError> {
    if bytes.get(..4) != Some(CHECKPOINT_MAGIC.as_slice()) {
        return Err(corrupt("checkpoint magic"));
    }
    let label_len = u32::from_be_bytes(
        bytes
            .get(4..8)
            .ok_or_else(|| corrupt("checkpoint label length"))?
            .try_into()
            .map_err(|_| corrupt("checkpoint label length"))?,
    );
    let label_end = 8_usize
        .checked_add(usize::try_from(label_len).map_err(|_| corrupt("checkpoint label"))?)
        .ok_or_else(|| corrupt("checkpoint label length"))?;
    let label = String::from_utf8(
        bytes
            .get(8..label_end)
            .ok_or_else(|| corrupt("checkpoint label"))?
            .to_vec(),
    )
    .map_err(|_| corrupt("checkpoint label UTF-8"))?;
    let rest = bytes
        .get(label_end..)
        .ok_or_else(|| corrupt("checkpoint root"))?;
    if rest.len() != 40 {
        return Err(corrupt("checkpoint root length"));
    }
    let mut hash = [0_u8; 32];
    hash.copy_from_slice(&rest[..32]);
    let count = u64::from_be_bytes(
        rest[32..40]
            .try_into()
            .map_err(|_| corrupt("checkpoint count"))?,
    );
    Ok((label, Root { hash, count }))
}

/// A persistent causal-trie store scoped to one room or collection scope.
#[derive(Debug, Clone, Copy)]
pub struct CausalTrieStore {
    pool: ShardType,
    scope: [u8; 16],
    encoding: LeafEncoding,
}

impl CausalTrieStore {
    /// Address the causal-trie store of `scope` with full-key leaf records.
    #[must_use]
    pub fn new(pool: ShardType, scope: [u8; 16]) -> Self {
        Self {
            pool,
            scope,
            encoding: LeafEncoding::FullKey,
        }
    }

    /// Address a causal-trie store whose leaves reference existing event
    /// records by `event_record_id` instead of storing the 32-byte root.
    ///
    /// The referenced event record collection must hold encoded
    /// [`crate::event_record::EventRecord`] values keyed by
    /// [`crate::interop::event_record_id`] over the canonical `$...` event ID.
    /// Reads resolve the record, verify the ID hash and recover the full root
    /// before recomputing the canonical leaf hash and node ID.
    #[must_use]
    pub fn with_event_record_references(
        pool: ShardType,
        scope: [u8; 16],
        event_pool: ShardType,
        event_collection: [u8; 16],
    ) -> Self {
        Self {
            pool,
            scope,
            encoding: LeafEncoding::EventRecordReference(LeafReferenceConfig {
                pool: event_pool,
                collection: event_collection,
            }),
        }
    }

    fn node_collection(&self) -> [u8; 16] {
        let mut canonical = b"causal-trie-nodes:".to_vec();
        canonical.extend_from_slice(&self.scope);
        derive_collection_id(Some(MEMBER_NAMESPACE_INTL), &canonical)
    }

    fn meta_collection(&self) -> [u8; 16] {
        let mut canonical = b"causal-trie-meta:".to_vec();
        canonical.extend_from_slice(&self.scope);
        derive_collection_id(Some(MEMBER_NAMESPACE_INTL), &canonical)
    }

    /// The node collection id.
    #[must_use]
    pub fn collection_id(&self) -> [u8; 16] {
        self.node_collection()
    }

    fn stage_root(
        &self,
        txn: &DatabaseTransaction<'_>,
        root: Root,
        pin: bool,
    ) -> Result<(), StorageError> {
        let id = root_id(&root.hash);
        let records = txn.get(self.pool, &self.meta_collection(), &[id])?;
        let pinned = if let Some(record) = records.into_iter().next().flatten() {
            let existing = decode_root_record(&record.bytes)?;
            if existing.root != root {
                return Err(corrupt("root metadata id collision"));
            }
            existing.pinned || pin
        } else {
            pin
        };
        txn.put(
            self.pool,
            self.meta_collection(),
            id,
            &NodeData::new(Bytes::from(encode_root_record(&root, pinned))),
        )?;
        Ok(())
    }

    /// Attach leaves to `root` and atomically publish the resulting trie.
    ///
    /// `entries` must have valid depths and no duplicate key with conflicting
    /// depths. Only nodes reachable from the final root and not already stored
    /// are written; nodes, root metadata and pin update share one transaction.
    ///
    /// # Errors
    /// Returns an error for an invalid depth, conflicting depth, corrupt
    /// existing node, or transaction failure.
    #[allow(clippy::too_many_lines)]
    pub fn insert_many(
        &self,
        db: &Database,
        root: Root,
        entries: &[(Hash, u64)],
        pin: bool,
    ) -> Result<InsertResult, StorageError> {
        for &(_, depth) in entries {
            if depth == 0 || depth > MAX_EVENT_DEPTH {
                return Err(CausalTrieError::InvalidDepth(depth).into());
            }
        }
        let txn = db.begin_transaction();
        let node_coll = self.node_collection();
        let empty = root.count == 0 && root.hash == causal_empty_hash();
        if !empty && root.count == 0 {
            return Err(corrupt("nonempty hash with zero count"));
        }
        let mut work = if empty {
            None
        } else {
            Some(WorkNode::from_stored(load_node(
                &txn,
                self.pool,
                node_coll,
                self.encoding,
                &root.hash,
            )?))
        };
        for &(key, depth) in entries {
            work = Some(match work {
                None => WorkNode::Leaf { key, depth },
                Some(node) => {
                    insert_work(&txn, self.pool, node_coll, self.encoding, node, key, depth)?
                }
            });
        }
        let (new_root, written_nodes, written_bytes) = match work {
            None => (
                Root {
                    hash: causal_empty_hash(),
                    count: 0,
                },
                0_usize,
                0_usize,
            ),
            Some(node) => {
                let mut nodes = BTreeMap::new();
                let (hash, count) = materialize(node, &mut nodes, self.encoding)?;
                let mut written_nodes = 0_usize;
                let mut written_bytes = 0_usize;
                for (hash, bytes) in nodes {
                    let existing = txn.get(self.pool, &node_coll, &[node_id(&hash)])?;
                    if existing.into_iter().next().flatten().is_some() {
                        continue;
                    }
                    written_nodes += 1;
                    written_bytes += bytes.len();
                    txn.put(
                        self.pool,
                        node_coll,
                        node_id(&hash),
                        &NodeData::new(Bytes::from(bytes)),
                    )?;
                }
                (Root { hash, count }, written_nodes, written_bytes)
            }
        };
        self.stage_root(&txn, new_root, pin)?;
        txn.commit()?;
        Ok(InsertResult {
            root: new_root,
            written_nodes,
            written_bytes,
        })
    }

    /// Read one root metadata record.
    ///
    /// # Errors
    /// Returns an error for a corrupt record or read failure.
    pub fn root_record(
        &self,
        db: &Database,
        root: Root,
    ) -> Result<Option<RootRecord>, StorageError> {
        let txn = db.begin_transaction();
        let records = txn.get(self.pool, &self.meta_collection(), &[root_id(&root.hash)])?;
        match records.into_iter().next().flatten() {
            Some(record) => {
                let decoded = decode_root_record(&record.bytes)?;
                if decoded.root != root {
                    return Err(corrupt("root metadata id collision"));
                }
                Ok(Some(decoded))
            }
            None => Ok(None),
        }
    }

    /// Mark an existing root pinned or unpinned.
    ///
    /// # Errors
    /// Returns an error when the root metadata record is absent or the
    /// transaction fails.
    pub fn set_pinned(
        &self,
        db: &Database,
        root: Root,
        pinned: bool,
    ) -> Result<RootRecord, StorageError> {
        let txn = db.begin_transaction();
        let id = root_id(&root.hash);
        let records = txn.get(self.pool, &self.meta_collection(), &[id])?;
        let Some(record) = records.into_iter().next().flatten() else {
            return Err(corrupt("cannot pin absent root"));
        };
        let existing = decode_root_record(&record.bytes)?;
        if existing.root != root {
            return Err(corrupt("root metadata id collision"));
        }
        let updated = RootRecord { root, pinned };
        txn.put(
            self.pool,
            self.meta_collection(),
            id,
            &NodeData::new(Bytes::from(encode_root_record(&updated.root, pinned))),
        )?;
        txn.commit()?;
        Ok(updated)
    }

    /// All root metadata records marked pinned, sorted by root hash.
    ///
    /// # Errors
    /// Returns an error for corrupt metadata or enumeration failure.
    pub fn pinned_roots(&self, db: &Database) -> Result<Vec<RootRecord>, StorageError> {
        let ids = db
            .pool(self.pool)
            .collection_record_ids(&self.meta_collection())?;
        let txn = db.begin_transaction();
        let records = txn.get(self.pool, &self.meta_collection(), &ids)?;
        let mut out = Vec::new();
        for record in records.into_iter().flatten() {
            if record.bytes.get(..4) != Some(ROOT_MAGIC.as_slice()) {
                continue;
            }
            let decoded = decode_root_record(&record.bytes)?;
            if decoded.pinned {
                out.push(decoded);
            }
        }
        out.sort_by_key(|record| record.root.hash);
        Ok(out)
    }

    /// Publish a named checkpoint retaining `root`.
    ///
    /// # Errors
    /// Returns an error for an empty/overlong label, an absent root metadata
    /// record, or a transaction failure.
    pub fn checkpoint(&self, db: &Database, label: &str, root: Root) -> Result<(), StorageError> {
        if label.is_empty() || label.len() > 1024 {
            return Err(CausalTrieError::InvalidLabel.into());
        }
        if self.root_record(db, root)?.is_none() {
            return Err(corrupt("checkpoint root is absent"));
        }
        let txn = db.begin_transaction();
        let id = checkpoint_id(label);
        let existing = txn.get(self.pool, &self.meta_collection(), &[id])?;
        if let Some(record) = existing.into_iter().next().flatten() {
            let (old_label, _) = decode_checkpoint(&record.bytes)?;
            if old_label != label {
                return Err(corrupt("checkpoint id collision"));
            }
        }
        txn.put(
            self.pool,
            self.meta_collection(),
            id,
            &NodeData::new(Bytes::from(encode_checkpoint(label, &root))),
        )?;
        txn.commit()
    }

    /// Read the root retained under `label`.
    ///
    /// # Errors
    /// Returns an error for corrupt metadata or read failure.
    pub fn checkpoint_root(
        &self,
        db: &Database,
        label: &str,
    ) -> Result<Option<Root>, StorageError> {
        let txn = db.begin_transaction();
        let records = txn.get(self.pool, &self.meta_collection(), &[checkpoint_id(label)])?;
        match records.into_iter().next().flatten() {
            Some(record) => {
                let (stored_label, root) = decode_checkpoint(&record.bytes)?;
                if stored_label != label {
                    return Err(corrupt("checkpoint id collision"));
                }
                Ok(Some(root))
            }
            None => Ok(None),
        }
    }

    /// Remove a checkpoint. Returns whether one existed.
    ///
    /// # Errors
    /// Returns an error for a corrupt record or transaction failure.
    pub fn remove_checkpoint(&self, db: &Database, label: &str) -> Result<bool, StorageError> {
        let txn = db.begin_transaction();
        let id = checkpoint_id(label);
        let records = txn.get(self.pool, &self.meta_collection(), &[id])?;
        let Some(record) = records.into_iter().next().flatten() else {
            return Ok(false);
        };
        let (stored_label, _) = decode_checkpoint(&record.bytes)?;
        if stored_label != label {
            return Err(corrupt("checkpoint id collision"));
        }
        txn.remove(self.pool, self.meta_collection(), id)?;
        txn.commit()?;
        Ok(true)
    }

    /// Walk the persistent trie directly and build one canonical proof.
    ///
    /// # Errors
    /// Returns an error when the root is absent, a node is missing or corrupt,
    /// or the stored counts do not match the root.
    pub fn prove(
        &self,
        db: &Database,
        root: Root,
        key: &Hash,
    ) -> Result<CausalProof, StorageError> {
        let txn = db.begin_transaction();
        if root.count == 0 {
            if root.hash != causal_empty_hash() {
                return Err(corrupt("empty root hash mismatch"));
            }
            return Ok(CausalProof {
                steps: Vec::new(),
                terminal: ProofTerminal::Empty,
            });
        }
        let mut cursor = root;
        let mut steps = Vec::new();
        let terminal = loop {
            let node = load_node(
                &txn,
                self.pool,
                self.node_collection(),
                self.encoding,
                &cursor.hash,
            )?;
            if node.count != cursor.count {
                return Err(corrupt("node count does not match parent/root"));
            }
            match node.kind {
                NodeKindRef::Leaf {
                    key: leaf_key,
                    depth,
                } => {
                    break if leaf_key == *key {
                        ProofTerminal::Leaf {
                            key: leaf_key,
                            depth,
                        }
                    } else {
                        ProofTerminal::ForeignLeaf {
                            key: leaf_key,
                            depth,
                        }
                    };
                }
                NodeKindRef::Branch {
                    depth,
                    prefix,
                    left,
                    right,
                } => {
                    let depth_bits = usize::from(depth);
                    if !prefix_matches(key, &prefix, depth_bits) {
                        break ProofTerminal::DivergedBranch {
                            depth,
                            prefix,
                            left_hash: left.0,
                            left_count: left.1,
                            right_hash: right.0,
                            right_count: right.1,
                        };
                    }
                    let go_left = bit(key, depth_bits) == 0;
                    let sibling = if go_left { right } else { left };
                    steps.push(ProofStep {
                        depth,
                        sibling_hash: sibling.0,
                        sibling_count: sibling.1,
                    });
                    let next = if go_left { left } else { right };
                    cursor = Root {
                        hash: next.0,
                        count: next.1,
                    };
                }
            }
        };
        Ok(CausalProof { steps, terminal })
    }

    /// Generate a canonical v1 single-key proof byte string directly from
    /// stored nodes.
    ///
    /// # Errors
    /// Returns an error for storage corruption or an invalid proof encoding.
    pub fn prove_v1(
        &self,
        db: &Database,
        root: Root,
        key: &Hash,
    ) -> Result<(CausalQueryKind, Vec<u8>), StorageError> {
        let proof = self.prove(db, root, key)?;
        let kind = match proof.terminal {
            ProofTerminal::Leaf { .. } => CausalQueryKind::Inclusion,
            _ => CausalQueryKind::NonInclusion,
        };
        let bytes = proof
            .encode_v1(key, kind)
            .map_err(|_| corrupt("causal proof encoding"))?;
        Ok((kind, bytes))
    }

    /// Sweep nodes and root metadata not reachable from a pinned root or a
    /// checkpoint.
    ///
    /// # Errors
    /// Returns an error for corrupt metadata or nodes, or transaction failure.
    pub fn gc(&self, db: &Database) -> Result<GcReport, StorageError> {
        let meta_coll = self.meta_collection();
        let node_coll = self.node_collection();
        let txn = db.begin_transaction();
        // Read the metadata collection clock before enumerating publication
        // records. Any concurrent publication changes this version, so the
        // conditional commit below fails instead of deleting a just-published
        // root's dependencies.
        let (_, meta_version) = txn.get_with_collection_version(self.pool, &meta_coll, &[])?;
        let meta_ids = db.pool(self.pool).collection_record_ids(&meta_coll)?;
        let node_ids = db.pool(self.pool).collection_record_ids(&node_coll)?;
        let meta_records = txn.get(self.pool, &meta_coll, &meta_ids)?;
        let mut retained_roots = BTreeSet::new();
        let mut checkpoint_roots = BTreeSet::new();
        let mut root_meta_ids = Vec::new();
        let mut removable_roots = Vec::new();
        for (id, record) in meta_ids.iter().zip(meta_records) {
            let Some(record) = record else {
                continue;
            };
            if record.bytes.get(..4) == Some(ROOT_MAGIC.as_slice()) {
                let decoded = decode_root_record(&record.bytes)?;
                if decoded.pinned {
                    retained_roots.insert(decoded.root);
                }
                root_meta_ids.push((*id, decoded.root));
            } else if record.bytes.get(..4) == Some(CHECKPOINT_MAGIC.as_slice()) {
                let (_, root) = decode_checkpoint(&record.bytes)?;
                retained_roots.insert(root);
                checkpoint_roots.insert(root);
            }
        }
        for (id, root) in root_meta_ids {
            if !retained_roots.contains(&root) && !checkpoint_roots.contains(&root) {
                removable_roots.push(id);
            }
        }
        let mut marked = BTreeSet::new();
        let mut stack: Vec<Root> = retained_roots.iter().copied().collect();
        while let Some(current) = stack.pop() {
            if current.count == 0 {
                if current.hash != causal_empty_hash() {
                    return Err(corrupt("empty retained root hash mismatch"));
                }
                continue;
            }
            let id = node_id(&current.hash);
            if !marked.insert(id) {
                continue;
            }
            let node = load_node(&txn, self.pool, node_coll, self.encoding, &current.hash)?;
            if node.count != current.count {
                return Err(corrupt("retained node count mismatch"));
            }
            if let NodeKindRef::Branch { left, right, .. } = node.kind {
                stack.push(Root {
                    hash: left.0,
                    count: left.1,
                });
                stack.push(Root {
                    hash: right.0,
                    count: right.1,
                });
            }
        }
        let unreachable_nodes: Vec<NodeId> = node_ids
            .into_iter()
            .filter(|id| !marked.contains(id))
            .collect();
        if !unreachable_nodes.is_empty() {
            txn.remove_many(self.pool, node_coll, &unreachable_nodes)?;
        }
        if !removable_roots.is_empty() {
            txn.remove_many(self.pool, meta_coll, &removable_roots)?;
        }
        txn.expect_collection_version(self.pool, meta_coll, meta_version)?;
        txn.commit()?;
        Ok(GcReport {
            retained_nodes: marked.len(),
            removed_nodes: unreachable_nodes.len(),
            removed_roots: removable_roots.len(),
        })
    }
}
