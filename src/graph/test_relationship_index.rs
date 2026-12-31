use super::relationship_index::*;
use crate::database::Database;
use crate::layout::ShardType;
use crate::storage::StorageEngine;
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
