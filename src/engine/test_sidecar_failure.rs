use super::Database;
use crate::layout::ShardType;
use crate::storage::{NodeData, StorageEngine, StorageError};
use std::path::PathBuf;

fn test_root(name: &str) -> PathBuf {
    let path =
        crate::test_scratch::root().join(format!("mtxdb-sidecar-{name}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&path);
    path
}

/// Two deletes in one transaction share one deletion-ledger write. Allow one
/// directory sync for the ledger; a second write would fail the commit.
#[test]
fn a_transaction_writes_the_deletion_ledger_once_for_many_deletes() {
    let root = test_root("batch");
    let db = Database::open(root.clone()).unwrap();
    let first = [0x61; 16];
    let second = [0x62; 16];
    let pool_dir = root.join("mtpl-state");
    crate::shard::fail_directory_sync_after(&pool_dir, 4);
    let txn = db.begin_transaction();
    txn.delete_collection(ShardType::State, first).unwrap();
    txn.delete_collection(ShardType::State, second).unwrap();
    let result = txn.commit();
    crate::shard::clear_directory_sync_failure(&pool_dir);
    result.expect("one batched ledger write should fit in one directory sync");
    drop(db);
    let reopened = Database::open(root.clone()).unwrap();
    assert!(reopened
        .pool(ShardType::State)
        .get(&first, &[1; 16])
        .unwrap()
        .is_none());
    assert!(reopened
        .pool(ShardType::State)
        .get(&second, &[1; 16])
        .unwrap()
        .is_none());
    drop(reopened);
    let _ = std::fs::remove_dir_all(&root);
}

/// A deletion-ledger write that fails after the WAL sync must poison apply:
/// a retry in this process cannot silently finish without the ledger write.
#[test]
fn a_sidecar_failure_after_the_wal_sync_fails_the_database() {
    let root = test_root("poison");
    let db = Database::open(root.clone()).unwrap();
    let collection = [0x63; 16];
    let pool_dir = root.join("mtpl-state");
    db.pool(ShardType::State)
        .put(
            &[0x60; 16],
            &[1; 16],
            &NodeData::new(bytes::Bytes::from_static(b"seed")),
        )
        .unwrap();
    db.pool(ShardType::State).sync_all().unwrap();
    crate::shard::fail_directory_sync_after(&pool_dir, 0);
    let txn = db.begin_transaction();
    txn.delete_collection(ShardType::State, collection).unwrap();
    let error = txn.commit().unwrap_err();
    crate::shard::clear_directory_sync_failure(&pool_dir);
    assert!(
        matches!(error, StorageError::Internal(ref message) if message.contains("published but not yet materialized")),
        "{error:?}: {error}"
    );
    assert!(
        db.coordinator().apply_failure().is_some(),
        "the sidecar failure must poison apply"
    );

    // Retrying or publishing a later transaction must not complete while the
    // failed group is still pending.
    assert!(txn.commit().is_err());
    let later = db.begin_transaction();
    later
        .put(
            ShardType::State,
            [0x64; 16],
            [1; 16],
            &NodeData::new(bytes::Bytes::from_static(b"later")),
        )
        .unwrap();
    assert!(later.commit().is_err());

    drop(db);
    let reopened = Database::open(root.clone()).unwrap();
    assert!(reopened.coordinator().apply_failure().is_none());
    assert!(reopened
        .pool(ShardType::State)
        .get(&collection, &[1; 16])
        .unwrap()
        .is_none());
    drop(reopened);
    let _ = std::fs::remove_dir_all(&root);
}

/// A deferred delete followed by recreation in the same group must retain
/// the new record and never recover records from the old generation.
#[test]
fn a_batched_delete_and_recreate_keeps_only_the_new_generation() {
    let root = test_root("delete-recreate");
    let collection = [0x65; 16];
    let old_id = [1; 16];
    let new_id = [2; 16];
    let db = Database::open(root.clone()).unwrap();
    let pool = db.pool(ShardType::State);
    pool.put(
        &collection,
        &old_id,
        &NodeData::new(bytes::Bytes::from_static(b"old")),
    )
    .unwrap();
    pool.sync_all().unwrap();

    let txn = db.begin_transaction();
    txn.delete_collection(ShardType::State, collection).unwrap();
    txn.put(
        ShardType::State,
        collection,
        new_id,
        &NodeData::new(bytes::Bytes::from_static(b"new")),
    )
    .unwrap();
    txn.commit().unwrap();
    drop(txn);
    drop(db);

    let reopened = Database::open(root.clone()).unwrap();
    let pool = reopened.pool(ShardType::State);
    assert!(pool.get(&collection, &old_id).unwrap().is_none());
    assert_eq!(
        pool.get(&collection, &new_id).unwrap().unwrap().bytes,
        "new"
    );
    pool.sync_all().unwrap();
    drop(reopened);
    let snapshot =
        crate::packfile::storage::PackfileStorage::open_read_only(root.join("mtpl-state")).unwrap();
    assert!(snapshot.get(&collection, &old_id).unwrap().is_none());
    assert_eq!(
        snapshot.get(&collection, &new_id).unwrap().unwrap().bytes,
        "new"
    );
    drop(snapshot);
    let _ = std::fs::remove_dir_all(&root);
}

/// A later pool can fail after an earlier pool's batched ledger is durable.
/// Reopening must replay the whole published group, not expose half a delete.
#[test]
fn a_later_pool_ledger_failure_recovers_all_transaction_deletes() {
    let root = test_root("cross-pool-failure");
    let state_collection = [0x66; 16];
    let event_collection = [0x67; 16];
    let node = [1; 16];
    let db = Database::open(root.clone()).unwrap();
    for (pool, collection) in [
        (ShardType::State, state_collection),
        (ShardType::EventDag, event_collection),
    ] {
        db.pool(pool)
            .put(
                &collection,
                &node,
                &NodeData::new(bytes::Bytes::from_static(b"old")),
            )
            .unwrap();
        db.pool(pool).sync_all().unwrap();
    }

    let event_dir = root.join("mtpl-event");
    crate::shard::fail_directory_sync_after(&event_dir, 0);
    let txn = db.begin_transaction();
    txn.delete_collection(ShardType::State, state_collection)
        .unwrap();
    txn.delete_collection(ShardType::EventDag, event_collection)
        .unwrap();
    let result = txn.commit();
    crate::shard::clear_directory_sync_failure(&event_dir);
    assert!(result.is_err(), "the second pool's ledger write must fail");
    assert!(db.coordinator().apply_failure().is_some());
    let state_lifecycle = crate::lifecycle::load(&root.join("mtpl-state"))
        .unwrap()
        .expect("the first pool's lifecycle file must have been written");
    assert!(
        crate::lifecycle::deleted_ids(&state_lifecycle).contains(&state_collection),
        "the first pool's lifecycle must mark its delete before the failure"
    );
    drop(txn);
    drop(db);

    let reopened = Database::open(root.clone()).unwrap();
    for (pool, collection) in [
        (ShardType::State, state_collection),
        (ShardType::EventDag, event_collection),
    ] {
        assert!(reopened
            .pool(pool)
            .get(&collection, &node)
            .unwrap()
            .is_none());
    }
    drop(reopened);
    let _ = std::fs::remove_dir_all(&root);
}

/// A shared pool is created by its first write. Threads that write to it and
/// delete from it at that moment must not lose the delete: the empty lifecycle
/// file a creator writes must never land over the deleter's.
#[test]
fn a_first_write_racing_a_delete_keeps_the_delete() {
    let root = test_root("lazy-pool-race");
    let pool = ShardType::State;
    let deleted = [0x65; 16];
    for round in 0..50 {
        let root = root.join(round.to_string());
        let db = Database::open(root.clone()).unwrap();
        assert!(!root.join("mtpl-state").exists(), "the pool is lazy");
        let start = std::sync::Barrier::new(4);
        std::thread::scope(|scope| {
            for writer in 1..4_u8 {
                let (db, start) = (&db, &start);
                scope.spawn(move || {
                    let data = NodeData::new(bytes::Bytes::from_static(b"record"));
                    start.wait();
                    db.pool(pool).put(&[writer; 16], &[1; 16], &data).unwrap();
                });
            }
            start.wait();
            db.pool(pool).delete_collection(&deleted).unwrap();
        });
        let saved = crate::lifecycle::load(&root.join("mtpl-state"))
            .unwrap()
            .unwrap();
        assert_eq!(
            saved.get(&deleted).map(|entry| entry.state),
            Some(crate::lifecycle::LifecycleState::Deleted),
            "round {round}"
        );
    }
    let _ = std::fs::remove_dir_all(&root);
}

/// A direct delete on a WAL-less pool persists the lifecycle entry before it
/// hides anything in memory. A failed ledger write must leave the collection
/// visible and must not leave a dirty delete that a later delete flushes.
#[test]
fn a_failed_direct_delete_keeps_the_collection_visible_and_unmarked() {
    let root = test_root("direct-delete-failure");
    let dir = root.join("pool");
    let store = crate::PackfileStorage::open(dir.clone()).unwrap();
    let deleted = [0x68; 16];
    let other = [0x69; 16];
    let node = [1; 16];
    for collection in [deleted, other] {
        store
            .put(
                &collection,
                &node,
                &NodeData::new(bytes::Bytes::from_static(b"kept")),
            )
            .unwrap();
    }
    store.sync_all().unwrap();

    crate::shard::fail_directory_sync_after(&dir, 0);
    let error = store.delete_collection(&deleted).unwrap_err();
    crate::shard::clear_directory_sync_failure(&dir);
    assert!(matches!(error, StorageError::Io(_)), "{error:?}: {error}");
    assert!(
        store.collection_exists(&deleted),
        "a failed delete must not hide the collection"
    );
    assert_eq!(
        store.get(&deleted, &node).unwrap().unwrap().bytes,
        "kept",
        "a failed delete must keep its records readable"
    );
    let saved = crate::lifecycle::load(&dir).unwrap().unwrap_or_default();
    assert!(
        !crate::lifecycle::deleted_ids(&saved).contains(&deleted),
        "a failed delete must not be persisted as deleted"
    );

    // Another successful delete must not flush the failed one from a dirty
    // in-memory lifecycle table.
    store.delete_collection(&other).unwrap();
    let saved = crate::lifecycle::load(&dir).unwrap().unwrap();
    assert!(
        crate::lifecycle::deleted_ids(&saved).contains(&other),
        "the successful delete must be persisted"
    );
    assert!(
        !crate::lifecycle::deleted_ids(&saved).contains(&deleted),
        "the failed delete must not resurface in a later flush"
    );
    assert!(
        store.get(&deleted, &node).unwrap().is_some(),
        "the failed delete must not hide records after another delete"
    );
    drop(store);
    let reopened = crate::PackfileStorage::open(dir).unwrap();
    assert!(reopened.get(&deleted, &node).unwrap().is_some());
    let _ = std::fs::remove_dir_all(&root);
}

/// If the delete's lifecycle write leaves its new bytes on disk and the
/// rollback write also fails, the table stays dirty and the next sync writes
/// the last committed state back over the file.
#[test]
fn a_failed_lifecycle_rollback_is_repaired_by_the_next_sync() {
    use crate::lifecycle::LifecycleWriteFailure;

    let root = test_root("lifecycle-double-failure");
    let dir = root.join("pool");
    let store = crate::PackfileStorage::open(dir.clone()).unwrap();
    let deleted = [0x6A; 16];
    let node = [1; 16];
    store
        .put(
            &deleted,
            &node,
            &NodeData::new(bytes::Bytes::from_static(b"kept")),
        )
        .unwrap();
    store.sync_all().unwrap();

    crate::lifecycle::fail_lifecycle_writes_for_test(&[
        LifecycleWriteFailure::AfterRename,
        LifecycleWriteFailure::BeforeRename,
    ]);
    let error = store.delete_collection(&deleted).unwrap_err();
    crate::lifecycle::clear_lifecycle_write_failures_for_test();
    assert!(matches!(error, StorageError::Io(_)), "{error:?}: {error}");
    let on_disk = crate::lifecycle::load(&dir).unwrap().unwrap_or_default();
    assert!(
        crate::lifecycle::deleted_ids(&on_disk).contains(&deleted),
        "the failed write left the uncommitted delete on disk"
    );
    assert!(
        store.get(&deleted, &node).unwrap().is_some(),
        "the failed delete must still be visible in memory"
    );

    store.sync_all().unwrap();
    let repaired = crate::lifecycle::load(&dir).unwrap().unwrap_or_default();
    assert!(
        !crate::lifecycle::deleted_ids(&repaired).contains(&deleted),
        "the next sync must reconcile the file with the committed table"
    );
    drop(store);
    let reopened = crate::PackfileStorage::open(dir).unwrap();
    assert!(reopened.get(&deleted, &node).unwrap().is_some());
    let _ = std::fs::remove_dir_all(&root);
}

/// Both the save of a delete and the write that undoes it fail, and the file is
/// left naming the refused delete. The next sync must repair it.
#[test]
fn a_sync_repairs_a_lifecycle_file_whose_rollback_failed() {
    use crate::lifecycle::{load, write_atomic, LifecycleEntry, LifecycleState};

    let root = test_root("lifecycle-rollback-failure");
    let dir = root.join("pool");
    let store = crate::PackfileStorage::open(dir.clone()).unwrap();
    let collection = [0x6a; 16];
    let node = [1; 16];
    let data = NodeData::new(bytes::Bytes::from_static(b"kept"));
    store.put(&collection, &node, &data).unwrap();
    store.sync_all().unwrap();
    let kept = load(&dir).unwrap().unwrap();

    crate::shard::fail_directory_sync_after(&dir, 0);
    store.delete_collection(&collection).unwrap_err();
    crate::shard::clear_directory_sync_failure(&dir);
    let mut refused = kept.clone();
    refused.insert(
        collection,
        LifecycleEntry {
            floor_seq: 9,
            state: LifecycleState::Deleted,
        },
    );
    write_atomic(&dir, &refused).unwrap();

    store.sync_all().unwrap();
    assert_eq!(load(&dir).unwrap().unwrap(), kept);
    drop(store);
    let reopened = crate::PackfileStorage::open(dir).unwrap();
    let found = reopened.get(&collection, &node).unwrap().unwrap();
    assert_eq!(found.bytes, data.bytes);
    let _ = std::fs::remove_dir_all(&root);
}

/// Reads of the lifecycle table must not wait for its file. A pipe in place of
/// the temporary file holds the save open until this test reads from it.
#[cfg(unix)]
#[test]
fn lifecycle_reads_do_not_wait_for_a_save() {
    use crate::lifecycle::{LifecycleEntry, LifecycleMap, LifecycleState, PoolLifecycle};

    let root = test_root("lifecycle-read-during-save");
    std::fs::create_dir_all(&root).unwrap();
    let pipe = root.join("collection.lifecycle.tmp");
    let made = std::process::Command::new("mkfifo").arg(&pipe).status();
    assert!(made.unwrap().success());
    let lifecycle = PoolLifecycle::new(root.clone(), true, LifecycleMap::new());
    let deleted = LifecycleEntry {
        floor_seq: 1,
        state: LifecycleState::Deleted,
    };
    std::thread::scope(|scope| {
        let save = scope.spawn(|| lifecycle.set_entry_writer(&[1; 16], deleted));
        let (sent, received) = std::sync::mpsc::channel();
        let lifecycle = &lifecycle;
        scope.spawn(move || {
            std::thread::sleep(std::time::Duration::from_millis(200));
            sent.send(lifecycle.floor(&[1; 16])).unwrap();
        });
        let read = received.recv_timeout(std::time::Duration::from_secs(5));
        assert!(!save.is_finished(), "the save was still waiting");
        let release = std::fs::File::open(&pipe).unwrap();
        save.join().unwrap().unwrap_err();
        drop(release);
        assert_eq!(read, Ok(None), "the read waited for the save");
    });
    let _ = std::fs::remove_dir_all(&root);
}
