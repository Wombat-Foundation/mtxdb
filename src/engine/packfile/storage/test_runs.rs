use super::*;
use std::sync::atomic::AtomicU32;

const CONFIG: RunCollectionConfig = RunCollectionConfig {
    collection_id: [7; 16],
    value_len: 8,
};

struct Pool(PathBuf);

impl Pool {
    fn new() -> Self {
        static NEXT: AtomicU32 = AtomicU32::new(0);
        let path = std::env::temp_dir().join(format!(
            "mtxdb-run-readiness-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        let _ = fs::remove_dir_all(&path);
        fs::create_dir_all(&path).expect("create pool directory");
        Self(path)
    }
}

impl Drop for Pool {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

#[test]
fn a_run_directory_without_its_configuration_is_refused() {
    let pool = Pool::new();
    refuse_unconfigured(&pool.0).expect("no runs yet");
    let dir = run_collection_dir(&pool.0, CONFIG.collection_id);
    let proof = PackDerivedProof {
        collection_id: CONFIG.collection_id,
        converted_through_lsn: 0,
    };
    RunStore::replace_with_stream(
        &dir,
        CONFIG.collection_id,
        CONFIG.value_len,
        0,
        RunSource::pack_derived(proof),
        0,
        |_| Ok(()),
    )
    .expect("create derived run");
    assert!(refuse_unconfigured(&pool.0).is_err());
}

#[test]
fn a_lagging_run_attaches_only_when_the_wal_spans_the_whole_gap() {
    let pool = Pool::new();
    let dir = run_collection_dir(&pool.0, CONFIG.collection_id);
    let proof = PackDerivedProof {
        collection_id: CONFIG.collection_id,
        converted_through_lsn: 1,
    };
    RunStore::replace_with_stream(
        &dir,
        CONFIG.collection_id,
        CONFIG.value_len,
        1,
        RunSource::pack_derived(proof),
        0,
        |_| Ok(()),
    )
    .expect("write a pack-derived manifest at LSN 1");

    assert!(matches!(
        inspect_run_store(&pool.0, CONFIG, 2, Some(1), Some(2)).expect("inspect"),
        RunReadiness::Attach(_)
    ));
    assert!(matches!(
        inspect_run_store(&pool.0, CONFIG, 2, Some(1), Some(1)).expect("inspect"),
        RunReadiness::Rebuild(Some(1))
    ));
}

#[test]
fn a_legacy_authoritative_manifest_is_refused_without_modifying_its_files() {
    let pool = Pool::new();
    let dir = run_collection_dir(&pool.0, CONFIG.collection_id);
    crate::index::run_store::test_util::create_legacy_authoritative_for_test(
        &dir,
        CONFIG.collection_id,
        CONFIG.value_len,
    )
    .expect("create legacy fixture");
    let before: Vec<_> = fs::read_dir(&dir)
        .unwrap()
        .map(|entry| {
            let path = entry.unwrap().path();
            (
                path.file_name().unwrap().to_owned(),
                fs::read(&path).unwrap(),
            )
        })
        .collect();

    assert!(inspect_run_store(&pool.0, CONFIG, 0, None, None).is_err());
    let after: Vec<_> = fs::read_dir(&dir)
        .unwrap()
        .map(|entry| {
            let path = entry.unwrap().path();
            (
                path.file_name().unwrap().to_owned(),
                fs::read(&path).unwrap(),
            )
        })
        .collect();
    assert_eq!(after, before);
}

#[test]
fn read_only_run_binding_hides_deleted_collection_until_recreated() {
    use crate::database::{Database, PoolPolicies, PoolPolicy};
    use crate::layout::ShardType;
    use crate::storage::{NodeData, StorageEngine};

    let root = crate::test_scratch::root().join(format!("mtxdb-run-delete-{}", std::process::id()));
    let _ = fs::remove_dir_all(&root);
    let collection = [0x74; 16];
    let run = RunCollectionConfig {
        collection_id: collection,
        value_len: 8,
    };
    let policies = PoolPolicies::default().with(
        ShardType::State,
        PoolPolicy {
            run_collection: Some(run),
            ..PoolPolicy::default()
        },
    );
    let db = Database::open_with_policies(root.clone(), policies).unwrap();
    let node = [0x01; 16];
    let put = |node_id: [u8; 16], value: &'static [u8]| {
        let txn = db.begin_transaction();
        txn.put(
            ShardType::State,
            collection,
            node_id,
            &NodeData::new(bytes::Bytes::from_static(value)),
        )
        .unwrap();
        txn.commit().unwrap();
    };
    put(node, b"deleted1");
    db.pool(ShardType::State).sync_all().unwrap();
    db.pool(ShardType::State).wait_for_checkpoint();

    let pool_dir = root.join("mtpl-state");
    let reader = PackfileStorage::open_with(
        pool_dir,
        crate::OpenOptions::read_only().run_collection(run),
    )
    .unwrap();
    assert!(reader.get(&collection, &node).unwrap().is_some());

    // A reader opened before the delete must stop serving the stale run once
    // refresh sees the tombstone, even before the writer flushes the clear.
    let txn = db.begin_transaction();
    txn.delete_collection(ShardType::State, collection).unwrap();
    txn.commit().unwrap();
    reader.refresh_collection(&collection).unwrap();
    assert!(reader.get(&collection, &node).unwrap().is_none());
    assert!(
        reader
            .get_many(&collection, &[node])
            .unwrap()
            .into_iter()
            .all(|record| record.is_none()),
        "batch reads hide the deleted runs too"
    );

    // A fresh read-only open sees the tombstone without replaying the WAL.
    let fresh = PackfileStorage::open_with(
        root.join("mtpl-state"),
        crate::OpenOptions::read_only().run_collection(run),
    )
    .unwrap();
    assert!(fresh.get(&collection, &node).unwrap().is_none());
    assert_eq!(
        fresh.scan_collection(&collection).unwrap().count(),
        0,
        "scans hide the deleted runs"
    );
    drop(fresh);
    drop(reader);
    drop(db);
    let _ = fs::remove_dir_all(root);
}

/// A worker that reads a recreated collection's live lifecycle entry must not
/// expose the runs from the previous incarnation before the run store reloads.
#[test]
fn a_worker_hides_runs_loaded_under_an_old_floor_until_they_reload() {
    use crate::database::{Database, PoolPolicies, PoolPolicy};
    use crate::layout::ShardType;
    use crate::storage::{NodeData, StorageEngine};

    let root = crate::test_scratch::root().join(format!("mtxdb-run-floor-{}", std::process::id()));
    let _ = fs::remove_dir_all(&root);
    let collection = [0x76; 16];
    let run = RunCollectionConfig {
        collection_id: collection,
        value_len: 8,
    };
    let policies = PoolPolicies::default().with(
        ShardType::State,
        PoolPolicy {
            run_collection: Some(run),
            ..PoolPolicy::default()
        },
    );
    let db = Database::open_with_policies(root.clone(), policies).unwrap();
    let old_node = [0x01; 16];
    let new_node = [0x02; 16];
    let writer = db.pool(ShardType::State);
    let old = db.begin_transaction();
    old.put(
        ShardType::State,
        collection,
        old_node,
        &NodeData::new(bytes::Bytes::from_static(b"oldvalue")),
    )
    .unwrap();
    old.commit().unwrap();
    writer.sync_all().unwrap();
    writer.wait_for_checkpoint();

    let pool_dir = root.join("mtpl-state");
    let reader = PackfileStorage::open_with(
        pool_dir,
        crate::OpenOptions::read_only().run_collection(run),
    )
    .unwrap();
    assert!(reader.get(&collection, &old_node).unwrap().is_some());

    let recreate = db.begin_transaction();
    recreate
        .delete_collection(ShardType::State, collection)
        .unwrap();
    recreate
        .put(
            ShardType::State,
            collection,
            new_node,
            &NodeData::new(bytes::Bytes::from_static(b"newvalue")),
        )
        .unwrap();
    recreate.commit().unwrap();

    // Adopt the writer's live lifecycle entry and floor without reloading the
    // run store. The old runs belong to the previous floor and stay hidden.
    reader.lifecycle.reload_reader().unwrap();
    assert!(!reader.lifecycle.is_deleted(&collection));
    assert!(
        reader.get(&collection, &old_node).unwrap().is_none(),
        "old runs must stay hidden under the new floor before reload"
    );
    assert!(
        reader.get(&collection, &new_node).unwrap().is_none(),
        "the new incarnation is not visible before the runs reload"
    );
    writer.sync_all().unwrap();
    writer.wait_for_checkpoint();
    reader.run_binding(&collection).unwrap().reload().unwrap();
    assert!(reader.get(&collection, &old_node).unwrap().is_none());
    assert_eq!(
        reader
            .get(&collection, &new_node)
            .unwrap()
            .unwrap()
            .bytes
            .as_ref(),
        b"newvalue"
    );
    drop(reader);
    drop(db);
    let _ = fs::remove_dir_all(root);
}

/// A sync logs which packs hold the run collection's records. A worker must
/// still read that log: looking up a missing key in any of the pool's
/// collections checks where the log ends.
#[test]
fn a_worker_reads_past_the_pack_ownership_of_a_run_collection() {
    use crate::database::{Database, PoolPolicies, PoolPolicy};
    use crate::layout::ShardType;
    use crate::storage::NodeData;

    let root = crate::test_scratch::root().join(format!("mtxdb-run-owner-{}", std::process::id()));
    let _ = fs::remove_dir_all(&root);
    let run = RunCollectionConfig {
        collection_id: [0x75; 16],
        value_len: 8,
    };
    let packed = [0x76; 16];
    let policies = PoolPolicies::default().with(
        ShardType::State,
        PoolPolicy {
            run_collection: Some(run),
            ..PoolPolicy::default()
        },
    );
    let db = Database::open_with_policies(root.clone(), policies).unwrap();
    let pool = db.pool(ShardType::State);
    let put = |node: u8| {
        let txn = db.begin_transaction();
        for collection in [run.collection_id, packed] {
            txn.put(
                ShardType::State,
                collection,
                [node; 16],
                &NodeData::new(bytes::Bytes::from(vec![node; 8])),
            )
            .unwrap();
        }
        txn.commit().unwrap();
        pool.sync_all().unwrap();
        pool.wait_for_checkpoint();
    };
    // The first sync writes a checkpoint, the later ones append to its log.
    put(1);
    let worker = PackfileStorage::open_with(
        db.layout().pool_path(ShardType::State),
        crate::OpenOptions::read_committed(db.layout().shared_wal_path(), ShardType::State)
            .run_collection(run),
    )
    .unwrap();
    for node in 2..=4_u8 {
        put(node);
        let missing = worker.get_read_committed(&packed, &[[0xFF; 16]]);
        assert!(missing.unwrap()[0].is_none(), "after sync {node}");
        for collection in [run.collection_id, packed] {
            let found = worker.get_read_committed(&collection, &[[node; 16]]);
            let found = found.unwrap()[0].clone().expect("the new record");
            assert_eq!(found.bytes.as_ref(), [node; 8]);
        }
    }
    drop(worker);
    drop(db);
    let _ = fs::remove_dir_all(root);
}

/// A pool with one run-backed collection holding record 1, saved.
fn run_pool(
    name: &str,
) -> (
    PathBuf,
    crate::database::Database,
    RunCollectionConfig,
    PackfileStorage,
) {
    use crate::database::{Database, PoolPolicies, PoolPolicy};
    use crate::layout::ShardType;

    let root = crate::test_scratch::root().join(format!("mtxdb-{name}-{}", std::process::id()));
    let _ = fs::remove_dir_all(&root);
    let run = RunCollectionConfig {
        collection_id: [0x77; 16],
        value_len: 8,
    };
    let policies = PoolPolicies::default().with(
        ShardType::State,
        PoolPolicy {
            run_collection: Some(run),
            ..PoolPolicy::default()
        },
    );
    let db = Database::open_with_policies(root.clone(), policies).unwrap();
    put_run(&db, run, 1, false);
    sync_state(&db);
    let reader = PackfileStorage::open_with(
        db.layout().pool_path(ShardType::State),
        crate::OpenOptions::read_only().run_collection(run),
    )
    .unwrap();
    (root, db, run, reader)
}

fn put_run(db: &crate::database::Database, run: RunCollectionConfig, id: u8, recreate: bool) {
    use crate::layout::ShardType;
    let txn = db.begin_transaction();
    if recreate {
        txn.delete_collection(ShardType::State, run.collection_id)
            .unwrap();
    }
    let data = crate::storage::NodeData::new(bytes::Bytes::from(vec![id; 8]));
    txn.put(ShardType::State, run.collection_id, [id; 16], &data)
        .unwrap();
    txn.commit().unwrap();
}

fn sync_state(db: &crate::database::Database) {
    let pool = db.pool(crate::layout::ShardType::State);
    pool.sync_all().unwrap();
    pool.wait_for_checkpoint();
}

fn holds(reader: &PackfileStorage, run: RunCollectionConfig, id: u8) -> bool {
    use crate::storage::StorageEngine;
    reader.get(&run.collection_id, &[id; 16]).unwrap().is_some()
}

/// A reader can load the recreated collection's runs before it rereads the
/// lifecycle file. The next refresh then finds no newer manifest, and must
/// still show the live records.
#[test]
fn a_reader_keeps_recreated_runs_it_loaded_before_their_floor() {
    let (root, db, run, reader) = run_pool("runs-before-floor");
    put_run(&db, run, 2, true);
    sync_state(&db);
    reader
        .run_binding(&run.collection_id)
        .unwrap()
        .reload()
        .unwrap();
    for refresh in 0..2 {
        reader.refresh_collection(&run.collection_id).unwrap();
        assert!(!holds(&reader, run, 1), "refresh {refresh}");
        assert!(holds(&reader, run, 2), "refresh {refresh}");
    }
    drop((reader, db));
    let _ = fs::remove_dir_all(root);
}

/// The collection is recreated, and another thread adopts its floor, after this
/// reload read the old runs. They must not be marked with the new floor.
#[test]
fn a_reload_racing_a_recreation_loads_the_runs_again() {
    let (root, db, run, reader) = run_pool("reload-race");
    let db = std::sync::Arc::new(db);
    let binding = reader.run_binding(&run.collection_id).unwrap();
    let (writer, lifecycle) = (
        std::sync::Arc::clone(&db),
        std::sync::Arc::clone(&reader.lifecycle),
    );
    *binding.reload_hook.lock() = Some(Box::new(move || {
        put_run(&writer, run, 2, true);
        sync_state(&writer);
        lifecycle.reload_reader().unwrap();
    }));
    binding.reload().unwrap();
    assert!(!holds(&reader, run, 1), "the old runs took the new floor");
    assert!(holds(&reader, run, 2), "the live runs stayed hidden");
    drop((binding, reader, db));
    let _ = fs::remove_dir_all(root);
}

/// A floor moved after a reload loaded new live runs must still show them on
/// the next reload instead of hiding the collection until another flush.
#[test]
fn a_reload_with_a_moved_floor_shows_live_runs_on_the_next_reload() {
    let (root, db, run, reader) = run_pool("reload-floor-moved");
    put_run(&db, run, 2, true);
    sync_state(&db);
    let binding = reader.run_binding(&run.collection_id).unwrap();
    let lifecycle = std::sync::Arc::clone(&reader.lifecycle);
    *binding.reload_hook.lock() = Some(Box::new(move || {
        lifecycle.reload_reader().unwrap();
    }));
    binding.reload().unwrap();
    binding.reload().unwrap();
    assert!(!holds(&reader, run, 1), "old runs stayed visible");
    assert!(holds(&reader, run, 2), "live runs stayed hidden");
    drop((binding, reader, db));
    let _ = fs::remove_dir_all(root);
}

/// A manifest flushed before a delete belongs to the deleted incarnation. A
/// refreshed or fresh reader must not show its records after a recreation
/// until the writer publishes a manifest under the new floor.
#[test]
fn a_reader_hides_a_manifest_from_the_deleted_incarnation() {
    let (root, db, run, reader) = run_pool("manifest-old-floor");
    put_run(&db, run, 2, false);
    sync_state(&db);
    put_run(&db, run, 3, true);
    // The transaction updated collection.lifecycle but did not flush runs.
    reader.refresh_collection(&run.collection_id).unwrap();
    for id in [1, 2, 3] {
        assert!(
            !holds(&reader, run, id),
            "refreshed reader showed record {id} from the deleted incarnation"
        );
    }
    let fresh = PackfileStorage::open_with(
        db.layout().pool_path(crate::layout::ShardType::State),
        crate::OpenOptions::read_only().run_collection(run),
    )
    .unwrap();
    for id in [1, 2, 3] {
        assert!(
            !holds(&fresh, run, id),
            "fresh reader showed record {id} from the deleted incarnation"
        );
    }

    sync_state(&db);
    reader.refresh_collection(&run.collection_id).unwrap();
    for id in [1, 2] {
        assert!(!holds(&reader, run, id), "old record {id} returned");
        assert!(!holds(&fresh, run, id), "old record {id} returned to fresh");
    }
    assert!(holds(&reader, run, 3), "new record missing after run flush");
    drop(fresh);
    let fresh = PackfileStorage::open_with(
        db.layout().pool_path(crate::layout::ShardType::State),
        crate::OpenOptions::read_only().run_collection(run),
    )
    .unwrap();
    assert!(holds(&fresh, run, 3), "new record missing on fresh open");
    drop((fresh, reader, db));
    let _ = fs::remove_dir_all(root);
}

/// A run manifest without lifecycle provenance is rebuilt from the packs so
/// its records cannot be mistaken for the current incarnation.
#[test]
fn a_manifest_without_a_floor_is_rebuilt_from_the_packs() {
    use crate::database::{Database, PoolPolicies, PoolPolicy};
    use crate::layout::ShardType;
    use crate::storage::StorageEngine;

    let root =
        crate::test_scratch::root().join(format!("mtxdb-run-old-manifest-{}", std::process::id()));
    let _ = fs::remove_dir_all(&root);
    let collection = [0x78; 16];
    let run = RunCollectionConfig {
        collection_id: collection,
        value_len: 8,
    };
    let policies = PoolPolicies::default().with(
        ShardType::State,
        PoolPolicy {
            run_collection: Some(run),
            ..PoolPolicy::default()
        },
    );
    let db = Database::open_with_policies(root.clone(), policies).unwrap();
    let txn = db.begin_transaction();
    txn.put(
        ShardType::State,
        collection,
        [1; 16],
        &crate::storage::NodeData::new(bytes::Bytes::from_static(b"oldvalue")),
    )
    .unwrap();
    txn.commit().unwrap();
    let pool = db.pool(ShardType::State);
    pool.sync_all().unwrap();
    pool.wait_for_checkpoint();
    drop(txn);
    drop(db);

    let run_dir = root
        .join("mtpl-state")
        .join("runs")
        .join(format!("{:032x}", u128::from_be_bytes(collection)));
    let manifest_path = fs::read_dir(&run_dir)
        .unwrap()
        .map(|entry| entry.unwrap().path())
        .find(|path| {
            path.file_name()
                .and_then(|name| name.to_str())
                .is_some_and(|name| name.starts_with("manifest-"))
        })
        .expect("run manifest");
    let mut manifest = fs::read(&manifest_path).unwrap();
    manifest[8..12].copy_from_slice(&2_u32.to_le_bytes());
    manifest[68..72].copy_from_slice(&[0; 4]);
    let body_len = manifest.len() - 4;
    let crc = crc32fast::hash(&manifest[..body_len]);
    manifest[body_len..].copy_from_slice(&crc.to_le_bytes());
    fs::write(&manifest_path, &manifest).unwrap();

    let reopened = Database::open_with_policies(root.clone(), policies).unwrap();
    assert!(
        reopened
            .pool(ShardType::State)
            .get(&collection, &[1; 16])
            .unwrap()
            .is_some(),
        "the rebuilt manifest must expose the pack-backed record"
    );
    let repaired = fs::read_dir(&run_dir)
        .unwrap()
        .map(|entry| entry.unwrap().path())
        .filter(|path| {
            path.file_name()
                .and_then(|name| name.to_str())
                .is_some_and(|name| name.starts_with("manifest-"))
        })
        .max()
        .map(|path| fs::read(path).unwrap())
        .expect("rebuilt manifest");
    assert_eq!(
        u32::from_le_bytes(repaired[8..12].try_into().unwrap()),
        3,
        "the manifest must be rebuilt in the current format"
    );
    drop(reopened);
    let _ = fs::remove_dir_all(root);
}

/// A floor adopted while a reload still sees the old manifest keeps that
/// manifest's runs hidden, and the next reload after a run flush shows the
/// live incarnation.
#[test]
fn a_reload_that_races_a_floor_change_keeps_old_runs_hidden() {
    let (root, db, run, reader) = run_pool("reload-floor-race");
    put_run(&db, run, 2, true);
    let binding = reader.run_binding(&run.collection_id).unwrap();
    let lifecycle = std::sync::Arc::clone(&reader.lifecycle);
    *binding.reload_hook.lock() = Some(Box::new(move || {
        lifecycle.reload_reader().unwrap();
    }));
    binding.reload().unwrap();
    assert!(!holds(&reader, run, 1), "old runs took the new floor");
    assert!(!holds(&reader, run, 2), "unflushed runs became visible");

    sync_state(&db);
    binding.reload().unwrap();
    assert!(
        !holds(&reader, run, 1),
        "old runs returned after the run flush"
    );
    assert!(holds(&reader, run, 2), "live runs stayed hidden");
    drop((binding, reader, db));
    let _ = fs::remove_dir_all(root);
}
