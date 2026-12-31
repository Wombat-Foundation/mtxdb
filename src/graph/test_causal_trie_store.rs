#![allow(clippy::arithmetic_side_effects)]

use super::causal_trie_store::*;
use crate::database::Database;
use crate::layout::ShardType;
use crate::storage::{StorageEngine, StorageError};
use rezzy::unstable::msc4511::merkle::causal::{CausalQueryKind, CausalSet, ProofTerminal};
use std::path::PathBuf;

const POOL: ShardType = ShardType::ServerInfo;
const SCOPE: [u8; 16] = [0xC7; 16];

fn test_root(name: &str) -> PathBuf {
    let path = crate::test_scratch::root()
        .join(format!("mtxdb-causal-trie-{name}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&path);
    path
}

fn key(number: u32) -> Hash {
    let mut out = [0_u8; 32];
    out[..4].copy_from_slice(&number.to_le_bytes());
    out[4..8].copy_from_slice(&number.wrapping_mul(37).to_le_bytes());
    out[28..32].copy_from_slice(&(number.wrapping_mul(91) ^ 0x5A).to_le_bytes());
    out
}

fn entries(count: u32) -> Vec<(Hash, u64)> {
    (1..=count)
        .map(|number| (key(number), u64::from(number) + 1))
        .collect()
}

fn open(root: &std::path::Path) -> Database {
    Database::open(root.to_path_buf()).expect("open database")
}

fn store() -> CausalTrieStore {
    CausalTrieStore::new(POOL, SCOPE)
}

fn in_memory(entries: &[(Hash, u64)]) -> CausalSet {
    CausalSet::from_predecessors_v1(&[], entries).expect("in-memory causal trie")
}

#[test]
fn roots_and_direct_proofs_match_the_in_memory_reference() {
    for count in [0_u32, 1, 2, 3, 17, 200] {
        let root_dir = test_root(&format!("parity-{count}"));
        let db = open(&root_dir);
        let store = store();
        let input = entries(count);
        let empty = Root {
            hash: in_memory(&[]).root(),
            count: 0,
        };
        let result = store.insert_many(&db, empty, &input, true).unwrap();
        let reference = in_memory(&input);
        assert_eq!(result.root.hash, reference.root(), "{count}: root hash");
        assert_eq!(result.root.count, reference.count(), "{count}: root count");
        assert!(result.written_nodes <= input.len().saturating_mul(33));

        let probes = [key(1), key(count.saturating_add(1)), key(999_999)];
        for probe in probes {
            let query = store.prove(&db, result.root, &probe).unwrap();
            let reference_proof = reference.prove(&probe);
            let expected_kind = match reference_proof.terminal {
                ProofTerminal::Leaf { .. } => CausalQueryKind::Inclusion,
                _ => CausalQueryKind::NonInclusion,
            };
            let expected = reference_proof.encode_v1(&probe, expected_kind);
            let (kind, bytes) = store.prove_v1(&db, result.root, &probe).unwrap();
            assert_eq!(kind, expected_kind, "{count}: proof kind");
            assert_eq!(Ok(bytes), expected, "{count}: proof bytes");
            assert_eq!(query, reference_proof, "{count}: proof struct");
        }

        // A second insertion preserving the first root shares every unchanged
        // subtree and writes only the new path.
        let extra = (key(count + 1), 42);
        let second = store
            .insert_many(&db, result.root, &[extra], false)
            .unwrap();
        let mut all = input.clone();
        all.push(extra);
        let reference_all = in_memory(&all);
        assert_eq!(second.root.hash, reference_all.root());
        assert_eq!(second.root.count, reference_all.count());
        assert!(
            second.written_nodes <= 33,
            "{count}: path copy wrote {} nodes",
            second.written_nodes
        );
        // The old root remains readable after the second publication.
        let old_probe = key(1);
        let old_reference = reference.prove(&old_probe);
        let old_kind = match old_reference.terminal {
            ProofTerminal::Leaf { .. } => CausalQueryKind::Inclusion,
            _ => CausalQueryKind::NonInclusion,
        };
        assert_eq!(
            store.prove_v1(&db, result.root, &old_probe).unwrap().1,
            old_reference.encode_v1(&old_probe, old_kind).unwrap()
        );
        // Re-inserting the same key/depth is idempotent and writes nothing.
        let duplicate = store
            .insert_many(&db, second.root, &[extra], false)
            .unwrap();
        assert_eq!(duplicate.root, second.root);
        assert_eq!(duplicate.written_nodes, 0);
        drop(db);
        let _ = std::fs::remove_dir_all(root_dir);
    }
}

#[test]
fn incremental_batch_writes_only_final_reachable_nodes() {
    let root_dir = test_root("batch-write");
    let db = open(&root_dir);
    let store = store();
    let empty = Root {
        hash: in_memory(&[]).root(),
        count: 0,
    };
    let first_batch = entries(120);
    let first = store.insert_many(&db, empty, &first_batch, false).unwrap();
    let after_first = db
        .pool(POOL)
        .collection_record_ids(&store.collection_id())
        .unwrap()
        .len();
    assert_eq!(after_first, first.written_nodes);

    let second_batch = entries(160);
    let second = store
        .insert_many(&db, first.root, &second_batch[120..], false)
        .unwrap();
    let after_second = db
        .pool(POOL)
        .collection_record_ids(&store.collection_id())
        .unwrap()
        .len();
    assert_eq!(after_second, after_first + second.written_nodes);
    assert_eq!(second.root.hash, in_memory(&second_batch).root());
    // The batch did not write obsolete intermediate roots.
    assert!(second.written_nodes < 40 * 33);
    drop(db);
    let _ = std::fs::remove_dir_all(root_dir);
}

#[test]
fn uncommitted_publication_is_invisible_and_reopen_preserves_committed_root() {
    let root_dir = test_root("crash");
    let root = {
        let db = open(&root_dir);
        let store = store();
        let empty = Root {
            hash: in_memory(&[]).root(),
            count: 0,
        };
        let committed = store
            .insert_many(&db, empty, &entries(40), true)
            .unwrap()
            .root;
        // Stage an unreachable node and drop the transaction without commit.
        let txn = db.begin_transaction();
        txn.put(
            POOL,
            store.collection_id(),
            [0xFE; 16],
            &crate::storage::NodeData::new(bytes::Bytes::from_static(b"uncommitted node")),
        )
        .unwrap();
        drop(txn);
        committed
    };
    let db = open(&root_dir);
    let store = store();
    assert_eq!(store.root_record(&db, root).unwrap().unwrap().root, root);
    assert!(!store.prove(&db, root, &key(1)).unwrap().steps.is_empty());
    assert_eq!(store.pinned_roots(&db).unwrap().len(), 1);
    drop(db);
    let _ = std::fs::remove_dir_all(root_dir);
}

#[test]
fn pinned_roots_checkpoints_and_gc_retain_only_reachable_nodes() {
    let root_dir = test_root("gc");
    let db = open(&root_dir);
    let store = store();
    let empty = Root {
        hash: in_memory(&[]).root(),
        count: 0,
    };
    let base_entries = entries(30);
    let base = store
        .insert_many(&db, empty, &base_entries, true)
        .unwrap()
        .root;
    let pinned_branch = store
        .insert_many(&db, base, &[(key(1_000), 7)], true)
        .unwrap()
        .root;
    let checkpoint_branch = store
        .insert_many(&db, base, &[(key(2_000), 8)], false)
        .unwrap()
        .root;
    store
        .checkpoint(&db, "snapshot-2000", checkpoint_branch)
        .unwrap();
    let evicted = store
        .insert_many(&db, base, &[(key(3_000), 9)], false)
        .unwrap()
        .root;

    let report = store.gc(&db).unwrap();
    assert_eq!(
        report.removed_roots, 1,
        "only the unpinned branch root goes"
    );
    assert!(report.retained_nodes >= 31);
    assert_eq!(
        store.root_record(&db, evicted).unwrap(),
        None,
        "evicted root metadata is swept"
    );
    // Retained roots and checkpoints still prove directly.
    for (root, probe) in [
        (base, key(1)),
        (pinned_branch, key(1_000)),
        (checkpoint_branch, key(2_000)),
    ] {
        assert!(
            store.prove(&db, root, &probe).is_ok(),
            "retained root {probe:?}"
        );
    }
    // The evicted branch's unique leaf path is gone.
    assert!(matches!(
        store.prove(&db, evicted, &key(3_000)),
        Err(StorageError::Corrupt(_))
    ));

    store.set_pinned(&db, base, false).unwrap();
    let report = store.gc(&db).unwrap();
    assert_eq!(report.removed_roots, 1, "unpinned base metadata goes");
    assert_eq!(store.root_record(&db, base).unwrap(), None);
    // Base nodes remain reachable through the still-retained child branches.
    assert!(store.prove(&db, base, &key(1)).is_ok());
    assert!(store.prove(&db, checkpoint_branch, &key(2_000)).is_ok());

    assert!(store.remove_checkpoint(&db, "snapshot-2000").unwrap());
    let report = store.gc(&db).unwrap();
    assert_eq!(
        report.removed_roots, 1,
        "checkpoint branch root metadata goes"
    );
    assert_eq!(store.pinned_roots(&db).unwrap().len(), 1);
    assert!(store.prove(&db, checkpoint_branch, &key(2_000)).is_err());
    drop(db);
    let _ = std::fs::remove_dir_all(root_dir);
}

#[test]
fn corrupt_node_bytes_are_rejected_on_read_and_proof() {
    let root_dir = test_root("corrupt");
    let db = open(&root_dir);
    let store = store();
    let empty = Root {
        hash: in_memory(&[]).root(),
        count: 0,
    };
    let root = store
        .insert_many(&db, empty, &[(key(1), 2)], true)
        .unwrap()
        .root;
    let hash = root.hash;
    let mut id = [0_u8; 16];
    id.copy_from_slice(&hash[..16]);
    let txn = db.begin_transaction();
    txn.put(
        POOL,
        store.collection_id(),
        id,
        &crate::storage::NodeData::new(bytes::Bytes::from_static(b"bad node")),
    )
    .unwrap();
    txn.commit().unwrap();
    assert!(matches!(
        store.prove(&db, root, &key(1)),
        Err(StorageError::Corrupt(_))
    ));
    drop(db);
    let _ = std::fs::remove_dir_all(root_dir);
}

#[test]
fn leaf_records_use_full_keys_and_lebs_encoded_depths() {
    let root_dir = test_root("leaf-encoding");
    let db = open(&root_dir);
    let store = store();
    let empty = Root {
        hash: in_memory(&[]).root(),
        count: 0,
    };
    let shallow = key(10);
    let deep = key(20);
    let result = store
        .insert_many(&db, empty, &[(shallow, 1), (deep, 200)], true)
        .unwrap();
    let collection = store.collection_id();
    let ids = db.pool(POOL).collection_record_ids(&collection).unwrap();
    let txn = db.begin_transaction();
    let records = txn.get(POOL, &collection, &ids).unwrap();
    let mut leaf_sizes = Vec::new();
    for (id, record) in ids.into_iter().zip(records) {
        let bytes = record.unwrap().bytes;
        if bytes.get(..4) == Some(b"CTN1".as_slice()) && bytes.get(4) == Some(&1) {
            leaf_sizes.push(bytes.len());
            // The database ID is the first 16 bytes of the full canonical hash.
            let mut hasher = blake3::Hasher::new();
            hasher.update(b"msc4511:causal-leaf:blake3:v1");
            if bytes.get(5..37) == Some(shallow.as_slice()) {
                hasher.update(&shallow);
                hasher.update(&1_u64.to_be_bytes());
            } else {
                hasher.update(&deep);
                hasher.update(&200_u64.to_be_bytes());
            }
            let digest = hasher.finalize();
            assert_eq!(id.as_slice(), &digest.as_bytes()[..16]);
        }
    }
    leaf_sizes.sort_unstable();
    assert_eq!(
        leaf_sizes,
        vec![4 + 1 + 32 + 1, 4 + 1 + 32 + 2],
        "depth 1 and 200 must use 1- and 2-byte LEB128 encodings"
    );
    assert_eq!(result.written_nodes, 3);
    drop(txn);
    drop(db);
    let _ = std::fs::remove_dir_all(root_dir);
}
