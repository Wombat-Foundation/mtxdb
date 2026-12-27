use super::Database;
use crate::config::RuntimeConfig;
use crate::layout::ShardType;
use crate::storage::NodeData;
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
