use super::Database;
use crate::config::RuntimeConfig;
use crate::layout::ShardType;
use crate::storage::{NodeData, StorageEngine};
use std::path::PathBuf;
use std::time::{Duration, Instant};

fn test_root(name: &str) -> PathBuf {
    let path = crate::test_scratch::root()
        .join(format!("mtxdb-maintenance-{name}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&path);
    path
}

fn wait_until(mut condition: impl FnMut() -> bool) {
    let started = Instant::now();
    while started.elapsed() < Duration::from_secs(10) {
        if condition() {
            return;
        }
        std::thread::sleep(Duration::from_millis(5));
    }
    panic!("condition was not met before the deadline");
}

#[test]
fn maintenance_syncs_dirty_pools_without_embedder_timers() {
    let root = test_root("periodic");
    let config = RuntimeConfig {
        maintenance_interval_ms: 10,
        ..RuntimeConfig::default()
    };
    let db = Database::open_with_config(root.clone(), config).unwrap();
    let collection = [0x71; 16];
    let txn = db.begin_transaction();
    txn.put(
        ShardType::State,
        collection,
        [0x01; 16],
        &NodeData::new(bytes::Bytes::from_static(b"payload")),
    )
    .unwrap();
    txn.commit().unwrap();
    let pool = db.pool(ShardType::State);
    wait_until(|| pool.stats().sync_totals.calls > 0 && pool.durable_coverage() > 0);
    drop(db);
    let _ = std::fs::remove_dir_all(root);
}

#[test]
fn maintenance_reclaims_a_shared_wal_past_its_trigger() {
    let root = test_root("reclaim");
    let config = RuntimeConfig {
        reclaim_trigger_bytes: Some(1),
        maintenance_interval_ms: 10,
        ..RuntimeConfig::default()
    };
    let db = Database::open_with_config(root.clone(), config).unwrap();
    let collection = [0x72; 16];
    let txn = db.begin_transaction();
    for index in 1_u8..=8 {
        txn.put(
            ShardType::State,
            collection,
            [index; 16],
            &NodeData::new(bytes::Bytes::from_static(b"payload")),
        )
        .unwrap();
    }
    txn.commit().unwrap();
    wait_until(|| {
        db.coordinator().reclaimed_history_through(ShardType::State) > 0
            && db.pool(ShardType::State).durable_coverage() > 0
    });
    drop(db);
    let _ = std::fs::remove_dir_all(root);
}

/// An idle database must sleep between checks, not poll without waiting.
#[test]
fn an_idle_database_does_not_spin() {
    let root = test_root("idle");
    let config = RuntimeConfig {
        maintenance_interval_ms: 100,
        ..RuntimeConfig::default()
    };
    let db = Database::open_with_config(root.clone(), config).unwrap();
    std::thread::sleep(Duration::from_secs(1));
    let checks = db.maintenance_checks_for_test();
    assert!(
        (1..=20).contains(&checks),
        "{checks} checks in a second at a 100 ms interval"
    );
    drop(db);
    let _ = std::fs::remove_dir_all(root);
}

/// Run `body` on its own thread and fail, instead of hanging the suite, if it
/// does not finish.
fn finishes(what: &str, body: impl FnOnce() + Send + 'static) {
    let (done, finished) = std::sync::mpsc::channel();
    let worker = std::thread::spawn(move || {
        body();
        let _ = done.send(());
    });
    match finished.recv_timeout(Duration::from_secs(30)) {
        Err(std::sync::mpsc::RecvTimeoutError::Timeout) => panic!("{what} deadlocked"),
        // Finished, or panicked: joining reports which.
        _ => worker.join().unwrap(),
    }
}

/// A batch refused because the WAL is full used to checkpoint while still
/// holding its own collection's put lock, which the checkpoint takes: the
/// writer hung, and maintenance, the only thing that could shrink the WAL,
/// hung behind it. The checkpoint now runs unlocked and frees the WAL, so the
/// batch goes through. No maintenance thread runs here, so nothing else can.
#[test]
fn batches_that_fill_the_wal_checkpoint_and_continue() {
    finishes("a batch write at the WAL cap", || {
        let root = test_root("full-wal-batches");
        let config = RuntimeConfig {
            maintenance_interval_ms: 0,
            ..RuntimeConfig::default()
        };
        let db = Database::open_with_config(root.clone(), config).unwrap();
        db.coordinator().set_segment_cap(1 << 20);
        let pool = db.pool(ShardType::EventDag);
        let collection = [0x74; 16];
        let id = |round: u8, slot: u8| {
            let mut id = [slot; 16];
            id[0] = round;
            id
        };
        for round in 0..24 {
            let batch = [0, 1].map(|slot| {
                (
                    id(round, slot),
                    NodeData::new(bytes::Bytes::from(vec![round; 64 << 10])),
                )
            });
            pool.put_many(&collection, &batch).unwrap();
        }
        assert!(db.coordinator().segment_len() <= 1 << 20);
        drop(db);
        let db = Database::open(root.clone()).unwrap();
        for round in 0..24 {
            for slot in [0, 1] {
                let found = db
                    .pool(ShardType::EventDag)
                    .get(&collection, &id(round, slot))
                    .unwrap()
                    .expect("an accepted record is gone after reopening");
                assert_eq!(found.bytes, vec![round; 64 << 10]);
            }
        }
        drop(db);
        let _ = std::fs::remove_dir_all(root);
    });
}

/// When another pool is what keeps the WAL full and cannot be made to report,
/// the batch is refused with a retryable error, not retried forever, and the
/// pool is still usable.
#[test]
fn a_batch_the_wal_cannot_take_is_refused_without_hanging() {
    finishes("a batch write at a blocked WAL cap", || {
        let root = test_root("full-wal-refused");
        let config = RuntimeConfig {
            maintenance_interval_ms: 0,
            ..RuntimeConfig::default()
        };
        let db = Database::open_with_config(root.clone(), config).unwrap();
        db.coordinator().set_segment_cap(1 << 20);
        db.coordinator().set_blocker_remediation(|_| {});
        db.disable_wal_space_wait_for_test();
        let record = |id: u8| {
            [(
                [id; 16],
                NodeData::new(bytes::Bytes::from(vec![id; 64 << 10])),
            )]
        };
        db.pool(ShardType::State)
            .put_many(&[0x75; 16], &record(0))
            .unwrap();
        let pool = db.pool(ShardType::EventDag);
        let collection = [0x76; 16];
        let mut accepted = 0;
        let error = loop {
            match pool.put_many(&collection, &record(accepted)) {
                Ok(_) => accepted += 1,
                Err(error) => break error,
            }
            assert!(accepted < 64, "the WAL never filled");
        };
        assert!(error.to_string().contains("segment is full"), "{error}");
        assert!(pool.get(&collection, &[accepted; 16]).unwrap().is_none());
        db.pool(ShardType::State).force_index_checkpoint().unwrap();
        pool.put_many(&collection, &record(accepted)).unwrap();
        assert!(pool.get(&collection, &[accepted; 16]).unwrap().is_some());
        drop(db);
        let _ = std::fs::remove_dir_all(root);
    });
}

/// The same lock mistake, reached by a write that fails after appending.
#[test]
fn a_batch_that_fails_after_appending_rolls_back_without_hanging() {
    finishes("a failed batch write", || {
        let root = test_root("failed-append");
        let store = crate::PackfileStorage::open(root.clone()).unwrap();
        let collection = [0x77; 16];
        let record =
            |id: u8, len: usize| ([id; 16], NodeData::new(bytes::Bytes::from(vec![id; len])));
        store.put_many(&collection, &[record(1, 16)]).unwrap();
        for (_, shard) in store.shards_for_test() {
            shard
                .fail_next_flush
                .store(true, std::sync::atomic::Ordering::Release);
        }
        // Large enough that the append flushes, and so hits the failure.
        store
            .put_many(&collection, &[record(2, 16), record(3, 32 << 20)])
            .unwrap_err();
        assert!(store.get(&collection, &[1; 16]).unwrap().is_some());
        assert!(store.get(&collection, &[2; 16]).unwrap().is_none());
        store.put_many(&collection, &[record(2, 16)]).unwrap();
        drop(store);
        let store = crate::PackfileStorage::open(root.clone()).unwrap();
        assert!(store.get(&collection, &[2; 16]).unwrap().is_some());
        assert!(store.get(&collection, &[3; 16]).unwrap().is_none());
        drop(store);
        let _ = std::fs::remove_dir_all(root);
    });
}

/// A batch that is in the WAL but failed to apply is not covered by the
/// checkpoint its failure takes, nor by a later one, so reopening replays it.
#[test]
fn a_logged_batch_that_fails_to_apply_is_replayed_on_reopen() {
    finishes("a logged batch that fails to apply", || {
        let root = test_root("failed-apply");
        let config = RuntimeConfig {
            maintenance_interval_ms: 0,
            ..RuntimeConfig::default()
        };
        let db = Database::open_with_config(root.clone(), config).unwrap();
        let pool = db.pool(ShardType::EventDag);
        let collection = [0x78; 16];
        let record =
            |id: u8, len: usize| ([id; 16], NodeData::new(bytes::Bytes::from(vec![id; len])));
        pool.put_many(&collection, &[record(1, 16)]).unwrap();
        for (_, shard) in pool.shards_for_test() {
            shard
                .fail_next_flush
                .store(true, std::sync::atomic::Ordering::Release);
        }
        pool.put_many(&collection, &[record(2, 16), record(3, 32 << 20)])
            .unwrap_err();
        assert!(db.coordinator().apply_failure().is_some());
        pool.force_index_checkpoint().unwrap();
        assert_eq!(pool.durable_coverage(), 1, "only the first batch applied");
        drop(db);
        let db = Database::open(root.clone()).unwrap();
        for id in [1, 2, 3] {
            let found = db.pool(ShardType::EventDag).get(&collection, &[id; 16]);
            assert!(found.unwrap().is_some(), "record {id} was not replayed");
        }
        drop(db);
        let _ = std::fs::remove_dir_all(root);
    });
}

/// A full-WAL writer must wait for maintenance (or checkpoint directly when
/// maintenance is off) instead of handing a raw `WouldBlock` to the caller.
fn writes_across_a_small_wal_cap(maintenance_interval_ms: u64) {
    let root = test_root(&format!("full-wal-writes-{maintenance_interval_ms}"));
    let config = RuntimeConfig {
        maintenance_interval_ms,
        ..RuntimeConfig::default()
    };
    let db = Database::open_with_config(root.clone(), config).unwrap();
    db.coordinator().set_segment_cap(1 << 20);
    let pool = db.pool(ShardType::State);
    let collection = [0x79; 16];

    for index in 0..6_u8 {
        pool.put(
            &collection,
            &[index; 16],
            &NodeData::new(bytes::Bytes::from(vec![index; 256 << 10])),
        )
        .unwrap();
    }
    for round in 0..8_u8 {
        let batch = [0_u8, 1].map(|slot| {
            let mut id = [round; 16];
            id[0] = slot;
            (
                id,
                NodeData::new(bytes::Bytes::from(vec![round; 128 << 10])),
            )
        });
        assert_eq!(pool.put_many(&collection, &batch).unwrap(), 2);
    }
    for round in 0..5_u8 {
        let txn = db.begin_transaction();
        for slot in 0..3_u8 {
            let mut id = [round; 16];
            id[0] = 0x80_u8.wrapping_add(slot);
            txn.put(
                ShardType::State,
                collection,
                id,
                &NodeData::new(bytes::Bytes::from(vec![round; 128 << 10])),
            )
            .unwrap();
        }
        txn.commit().unwrap();
    }

    assert!(
        db.coordinator().segment_len() <= 1 << 20,
        "the WAL grew past its cap: {} bytes",
        db.coordinator().segment_len()
    );
    for index in 0..6_u8 {
        assert!(pool.get(&collection, &[index; 16]).unwrap().is_some());
    }
    drop(db);
    let db = Database::open(root.clone()).unwrap();
    assert!(db
        .pool(ShardType::State)
        .get(&collection, &[5; 16])
        .unwrap()
        .is_some());
    drop(db);
    let _ = std::fs::remove_dir_all(root);
}

#[test]
fn put_waits_for_wal_space_with_and_without_maintenance() {
    finishes("put at a small WAL cap", || {
        writes_across_a_small_wal_cap(3_600_000);
        writes_across_a_small_wal_cap(0);
    });
}

/// A batch larger than the 64 MiB single-group limit must be published and
/// applied in bounded chunks, reclaiming the WAL between them. It must never
/// leave a published-but-unapplied group that poisons the database.
#[test]
fn a_batch_larger_than_the_group_limit_reclaims_between_chunks() {
    finishes("a >64 MiB batch at the WAL cap", || {
        let root = test_root("full-wal-oversized-batch");
        let config = RuntimeConfig {
            maintenance_interval_ms: 0,
            ..RuntimeConfig::default()
        };
        let db = Database::open_with_config(root.clone(), config).unwrap();
        let cap = (64 << 20) + (256 << 10);
        db.coordinator().set_segment_cap(cap);
        let collection = [0x7a; 16];
        let entries: Vec<_> = (0..66_u8)
            .map(|index| {
                let mut id = [index; 16];
                id[0] = index;
                (id, NodeData::new(bytes::Bytes::from(vec![index; 1 << 20])))
            })
            .collect();
        let pool = db.pool(ShardType::EventDag);
        assert_eq!(pool.put_many(&collection, &entries).unwrap(), entries.len());
        assert!(
            db.coordinator().segment_len() <= cap,
            "the WAL grew past its cap after the batch"
        );
        for (id, _) in &entries {
            assert!(pool.get(&collection, id).unwrap().is_some());
        }
        drop(db);
        let db = Database::open(root.clone()).unwrap();
        assert!(db
            .pool(ShardType::EventDag)
            .get(&collection, &entries[65].0)
            .unwrap()
            .is_some());
        drop(db);
        let _ = std::fs::remove_dir_all(root);
    });
}

/// A write too large for the WAL is refused before publication, and the
/// database remains usable without reopening.
#[test]
fn a_wal_refusal_leaves_the_database_usable() {
    finishes("a refused full-WAL write", || {
        let root = test_root("full-wal-refusal-usable");
        let config = RuntimeConfig {
            maintenance_interval_ms: 0,
            ..RuntimeConfig::default()
        };
        let db = Database::open_with_config(root.clone(), config).unwrap();
        db.coordinator().set_segment_cap(1 << 20);
        let collection = [0x7b; 16];
        let pool = db.pool(ShardType::State);

        let error = pool
            .put(
                &collection,
                &[0x01; 16],
                &NodeData::new(bytes::Bytes::from(vec![0x01; 1 << 20])),
            )
            .unwrap_err();
        assert!(error.is_wal_full(), "expected a WalFull error, got {error}");
        assert!(matches!(error, crate::storage::StorageError::WalFull(_)));
        assert!(error.to_string().contains("segment is full"), "{error}");

        let txn = db.begin_transaction();
        for index in 0..2_u8 {
            txn.put(
                ShardType::State,
                collection,
                [0x10 + index; 16],
                &NodeData::new(bytes::Bytes::from(vec![index; 512 << 10])),
            )
            .unwrap();
        }
        let error = txn.commit().unwrap_err();
        assert!(error.is_wal_full(), "expected a WalFull error, got {error}");
        assert!(matches!(error, crate::storage::StorageError::WalFull(_)));
        assert!(error.to_string().contains("segment is full"), "{error}");
        drop(txn);

        // The refusals wrote nothing, and later small writes still work.
        pool.put(
            &collection,
            &[0x20; 16],
            &NodeData::new(bytes::Bytes::from_static(b"still usable")),
        )
        .unwrap();
        let txn = db.begin_transaction();
        txn.put(
            ShardType::State,
            collection,
            [0x21; 16],
            &NodeData::new(bytes::Bytes::from_static(b"also usable")),
        )
        .unwrap();
        txn.commit().unwrap();
        assert!(pool.get(&collection, &[0x20; 16]).unwrap().is_some());
        assert!(pool.get(&collection, &[0x21; 16]).unwrap().is_some());
        drop(db);
        let db = Database::open(root.clone()).unwrap();
        assert!(db
            .pool(ShardType::State)
            .get(&collection, &[0x21; 16])
            .unwrap()
            .is_some());
        drop(db);
        let _ = std::fs::remove_dir_all(root);
    });
}

#[allow(clippy::too_many_lines)]
fn run_concurrent_full_wal_case(maintenance_interval_ms: u64, operation: &str) {
    use std::sync::{Arc, Barrier};

    let root = test_root(&format!(
        "concurrent-wal-{operation}-{maintenance_interval_ms}"
    ));
    let config = RuntimeConfig {
        maintenance_interval_ms,
        ..RuntimeConfig::default()
    };
    let db = Arc::new(Database::open_with_config(root.clone(), config).unwrap());
    let cap = 2 << 20;
    db.coordinator().set_segment_cap(cap);
    let collection = [0x7d; 16];
    let payload = 280 << 10;
    for index in 0..6_u8 {
        db.pool(ShardType::State)
            .put(
                &collection,
                &{
                    let mut id = [0_u8; 16];
                    id[0] = index;
                    id[15] = 0xEE;
                    id
                },
                &NodeData::new(bytes::Bytes::from(vec![index; payload])),
            )
            .unwrap();
    }

    let arrivals = Arc::new((
        parking_lot::Mutex::new(0_usize),
        parking_lot::Condvar::new(),
    ));
    let hook_arrivals = Arc::clone(&arrivals);
    db.set_post_wal_wait_hook_for_test(Some(Arc::new(move || {
        let mut count = hook_arrivals.0.lock();
        *count = count.saturating_add(1);
        if *count <= 2 {
            if *count < 2 {
                let deadline = Instant::now()
                    .checked_add(Duration::from_secs(10))
                    .expect("deadline fits in Instant");
                while *count < 2 {
                    let result = hook_arrivals.1.wait_until(&mut count, deadline);
                    assert!(
                        !result.timed_out(),
                        "the peer writer never reached the WAL wait"
                    );
                }
            } else {
                hook_arrivals.1.notify_all();
            }
        }
    })));

    let barrier = Arc::new(Barrier::new(3));
    std::thread::scope(|scope| {
        for slot in 0..2_u8 {
            let db = Arc::clone(&db);
            let barrier = Arc::clone(&barrier);
            scope.spawn(move || {
                barrier.wait();
                match operation {
                    "put" => {
                        db.pool(ShardType::State)
                            .put(
                                &collection,
                                &[slot; 16],
                                &NodeData::new(bytes::Bytes::from(vec![slot; payload])),
                            )
                            .unwrap();
                    }
                    "put_many" => {
                        let batch = [0_u8, 1].map(|index| {
                            let mut id = [slot; 16];
                            id[0] = index;
                            (id, NodeData::new(bytes::Bytes::from(vec![slot; 140 << 10])))
                        });
                        assert_eq!(
                            db.pool(ShardType::State)
                                .put_many(&collection, &batch)
                                .unwrap(),
                            2
                        );
                    }
                    "commit" => {
                        let txn = db.begin_transaction();
                        for index in 0..2_u8 {
                            let mut id = [slot; 16];
                            id[0] = index;
                            txn.put(
                                ShardType::State,
                                collection,
                                id,
                                &NodeData::new(bytes::Bytes::from(vec![slot; 140 << 10])),
                            )
                            .unwrap();
                        }
                        txn.commit().unwrap();
                    }
                    other => panic!("unknown operation {other}"),
                }
            });
        }
        barrier.wait();
    });

    let waits = *arrivals.0.lock();
    assert!(
        waits >= 3,
        "{operation} ({maintenance_interval_ms}ms): expected a retry after WAL-full, saw {waits} waits"
    );
    assert!(
        db.coordinator().segment_len() <= cap,
        "{operation}: the WAL grew past its cap"
    );
    let expected = if operation == "put" { 8 } else { 10 };
    assert_eq!(
        db.pool(ShardType::State)
            .collection_len(&collection)
            .unwrap(),
        Some(expected),
        "{operation}: a concurrent write was lost"
    );
    drop(db);
    let db = Database::open(root.clone()).unwrap();
    assert_eq!(
        db.pool(ShardType::State)
            .collection_len(&collection)
            .unwrap(),
        Some(expected),
        "{operation}: a concurrent write was lost after reopen"
    );
    drop(db);
    let _ = std::fs::remove_dir_all(root);
}

/// Two writers can both see space before either publishes; the loser must
/// release its locks, reclaim space, and retry rather than returning a
/// WAL-full refusal.
#[test]
fn concurrent_publishers_retry_when_the_wal_fills_between_check_and_publish() {
    finishes("concurrent full-WAL publishers", || {
        for maintenance_interval_ms in [0, 3_600_000] {
            for operation in ["put", "put_many", "commit"] {
                run_concurrent_full_wal_case(maintenance_interval_ms, operation);
            }
        }
    });
}
