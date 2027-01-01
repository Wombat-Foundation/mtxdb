use super::causal_trie_store::{CausalTrieStore, Root};
use super::relationship_index::*;
use crate::database::Database;
use crate::layout::ShardType;
use crate::storage::StorageEngine;
use rezzy::unstable::msc4511::merkle::causal::{CausalQueryKind, CausalSet};
use std::path::PathBuf;

const POOL: ShardType = ShardType::ServerInfo;
const SCOPE: [u8; 16] = [0xE1; 16];

fn test_root(name: &str) -> PathBuf {
    let path = crate::test_scratch::root()
        .join(format!("mtxdb-reverse-rel-{name}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&path);
    path
}

fn root(byte: u8) -> [u8; 32] {
    [byte; 32]
}

fn edge(predicate: &str, source: u8, qualifier: &[u8]) -> ReverseEdge {
    ReverseEdge {
        predicate: predicate.to_owned(),
        source: root(source),
        qualifier: qualifier.to_vec(),
    }
}

#[test]
fn reverse_lookup_is_scoped_to_target_and_filters_predicates() {
    let dir = test_root("lookup");
    let db = Database::open(dir.clone()).unwrap();
    let index = ReverseRelationshipIndex::new(POOL, SCOPE);
    index
        .put_many(
            &db,
            &root(9),
            &[
                edge("replies_to", 1, b""),
                edge("reacts_to", 2, b"ok"),
                edge("replaces", 3, b""),
            ],
        )
        .unwrap();
    index
        .put_many(&db, &root(8), &[edge("replies_to", 4, b"")])
        .unwrap();

    let all = index.lookup(&db, &root(9), None).unwrap();
    assert_eq!(all.len(), 3);
    assert_eq!(
        all.iter().map(|e| e.predicate.as_str()).collect::<Vec<_>>(),
        vec!["reacts_to", "replaces", "replies_to"]
    );
    let reactions = index.lookup(&db, &root(9), Some("reacts_to")).unwrap();
    assert_eq!(reactions, vec![edge("reacts_to", 2, b"ok")]);
    assert_eq!(index.lookup(&db, &root(8), None).unwrap().len(), 1);
    assert!(index.lookup(&db, &root(7), None).unwrap().is_empty());

    // Replacing a predicate qualifier updates one entry without duplicating it.
    index
        .put_many(&db, &root(9), &[edge("reacts_to", 2, b"new")])
        .unwrap();
    assert_eq!(
        index.lookup(&db, &root(9), Some("reacts_to")).unwrap(),
        vec![edge("reacts_to", 2, b"new")]
    );
    assert!(index.remove(&db, &root(9), "reacts_to", &root(2)).unwrap());
    assert!(!index.remove(&db, &root(9), "reacts_to", &root(2)).unwrap());
    assert!(index
        .lookup(&db, &root(9), Some("reacts_to"))
        .unwrap()
        .is_empty());
    drop(db);
    let _ = std::fs::remove_dir_all(dir);
}

#[test]
fn corrupt_reverse_records_are_rejected() {
    let dir = test_root("corrupt");
    let db = Database::open(dir.clone()).unwrap();
    let index = ReverseRelationshipIndex::new(POOL, SCOPE);
    index
        .put_many(&db, &root(1), &[edge("replies_to", 2, b"")])
        .unwrap();
    let mut canonical = b"causal-reverse:".to_vec();
    canonical.extend_from_slice(&SCOPE);
    canonical.extend_from_slice(&root(1));
    let collection = crate::template::derive_collection_id(
        Some(crate::template::MEMBER_NAMESPACE_INTL),
        &canonical,
    );
    let ids = db.pool(POOL).collection_record_ids(&collection).unwrap();
    let txn = db.begin_transaction();
    txn.put(
        POOL,
        collection,
        ids[0],
        &crate::storage::NodeData::new(bytes::Bytes::from_static(b"corrupt")),
    )
    .unwrap();
    txn.commit().unwrap();
    assert!(index.lookup(&db, &root(1), None).is_err());
    drop(db);
    let _ = std::fs::remove_dir_all(dir);
}

#[test]
fn reverse_query_proves_sources_against_persistent_causal_root() {
    let dir = test_root("root-proofs");
    let db = Database::open(dir.clone()).unwrap();
    let index = ReverseRelationshipIndex::new(POOL, SCOPE);
    let trie = CausalTrieStore::new(POOL, [0xC8; 16]);
    let empty_set = CausalSet::from_predecessors_v1(&[], &[]).unwrap();
    let empty = Root {
        hash: empty_set.root(),
        count: 0,
    };
    let trie_root = trie
        .insert_many(&db, empty, &[(root(1), 2), (root(3), 4)], true)
        .unwrap()
        .root;
    index
        .put_many(
            &db,
            &root(9),
            &[
                edge("replies_to", 1, b""),
                edge("reacts_to", 2, b"ok"),
                edge("replaces", 3, b""),
            ],
        )
        .unwrap();

    let results = index
        .lookup_with_root_proofs(&db, &root(9), None, &trie, trie_root)
        .unwrap();
    assert_eq!(results.len(), 3);
    for result in &results {
        let expected = trie.prove_v1(&db, trie_root, &result.edge.source).unwrap();
        assert_eq!((result.kind, result.proof.clone()), expected);
        match result.edge.source {
            source if source == root(1) || source == root(3) => {
                assert!(result.present);
                assert_eq!(result.kind, CausalQueryKind::Inclusion);
            }
            source if source == root(2) => {
                assert!(!result.present);
                assert_eq!(result.kind, CausalQueryKind::NonInclusion);
            }
            _ => panic!("unexpected source"),
        }
    }
    let filtered = index
        .lookup_with_root_proofs(&db, &root(9), Some("reacts_to"), &trie, trie_root)
        .unwrap();
    assert_eq!(filtered.len(), 1);
    assert!(!filtered[0].present);
    assert_eq!(filtered[0].edge.predicate, "reacts_to");
    drop(db);
    let _ = std::fs::remove_dir_all(dir);
}

#[test]
fn reverse_query_reflects_redaction_removal_and_pruned_retention_root() {
    let dir = test_root("redaction-retention");
    let db = Database::open(dir.clone()).unwrap();
    let index = ReverseRelationshipIndex::new(POOL, SCOPE);
    let trie = CausalTrieStore::new(POOL, [0xC9; 16]);
    let empty = Root {
        hash: CausalSet::from_predecessors_v1(&[], &[]).unwrap().root(),
        count: 0,
    };
    let base = trie
        .insert_many(&db, empty, &[(root(1), 2), (root(2), 3)], true)
        .unwrap()
        .root;
    index
        .put_many(
            &db,
            &root(9),
            &[
                edge("replies_to", 1, b""),
                edge("redacts", 2, b"removed-content"),
                edge("replaces", 3, b""),
            ],
        )
        .unwrap();
    let before = index
        .lookup_with_root_proofs(&db, &root(9), None, &trie, base)
        .unwrap();
    assert_eq!(before.len(), 3);
    assert_eq!(before.iter().filter(|row| row.present).count(), 2);
    // A disposal/redaction removes only the local reverse edge; proof evidence
    // for other edges is unchanged and the removed edge is not reported.
    assert!(index.remove(&db, &root(9), "redacts", &root(2)).unwrap());
    let after = index
        .lookup_with_root_proofs(&db, &root(9), None, &trie, base)
        .unwrap();
    assert_eq!(after.len(), 2);
    assert!(after.iter().all(|row| row.edge.predicate != "redacts"));
    // An unpinned branch root is pruned by GC; the stale local edge must make
    // proof generation fail instead of silently omitting or fabricating proof.
    let branch = trie
        .insert_many(&db, base, &[(root(3), 4)], false)
        .unwrap()
        .root;
    let with_branch = index
        .lookup_with_root_proofs(&db, &root(9), Some("replaces"), &trie, branch)
        .unwrap();
    assert_eq!(with_branch.len(), 1);
    let report = trie.gc(&db).unwrap();
    assert_eq!(report.removed_roots, 1);
    assert!(index
        .lookup_with_root_proofs(&db, &root(9), Some("replaces"), &trie, branch)
        .is_err());
    // The retained base root still proves the remaining outgoing edge.
    let retained = index
        .lookup_with_root_proofs(&db, &root(9), Some("replies_to"), &trie, base)
        .unwrap();
    assert_eq!(retained.len(), 1);
    assert!(retained[0].present);
    drop(db);
    let _ = std::fs::remove_dir_all(dir);
}
