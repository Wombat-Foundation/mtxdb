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
        RunSource::pack_derived(proof, 0),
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
        RunSource::pack_derived(proof, 0),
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
    // Reloading a manifest that predates the recreation changes nothing.
    reader.run_binding(&collection).unwrap().reload().unwrap();
    assert!(reader.get(&collection, &old_node).unwrap().is_none());
    assert!(reader.get(&collection, &new_node).unwrap().is_none());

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

/// The conditional upsert is a direct write like the others: on a run-backed
/// collection it would change the packs without updating the runs.
#[test]
fn a_run_backed_collection_rejects_a_conditional_upsert() {
    use crate::storage::DigestAlgorithm;
    use crate::storage::{NodeData, StorageEngine};
    use crate::template::{
        derive_collection_id, CollectionMetadata, FrameIdPolicy, PayloadPolicy, RecordIdentityRule,
        MEMBER_NAMESPACE_INTL,
    };

    let root = crate::test_scratch::root().join(format!("mtxdb-run-upsert-{}", std::process::id()));
    let _ = fs::remove_dir_all(&root);
    let canonical_id = b"sys:run-upsert";
    let run = RunCollectionConfig {
        collection_id: derive_collection_id(Some(MEMBER_NAMESPACE_INTL), canonical_id),
        value_len: 8,
    };
    let metadata = CollectionMetadata {
        member_namespace: Some(MEMBER_NAMESPACE_INTL),
        collection_canonical_id: canonical_id.to_vec(),
        record_id_rule: RecordIdentityRule {
            policy: FrameIdPolicy::Key,
            digest_algorithm: DigestAlgorithm::Blake3,
        },
        payload: PayloadPolicy::Source,
        extension: None,
        role: Some("system_auxiliary".to_owned()),
        schema: None,
    };
    let db = open_run_db(&root, run);
    let error = db
        .pool(crate::layout::ShardType::State)
        .create_or_upsert_established_validated(
            &run.collection_id,
            &metadata,
            &[1; 16],
            &NodeData::from_slice(b"12345678"),
            &mut |_| Ok(()),
        )
        .unwrap_err();
    assert!(matches!(error, StorageError::Unsupported(_)), "{error}");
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
    use crate::layout::ShardType;

    let root = crate::test_scratch::root().join(format!("mtxdb-{name}-{}", std::process::id()));
    let _ = fs::remove_dir_all(&root);
    let run = RunCollectionConfig {
        collection_id: [0x77; 16],
        value_len: 8,
    };
    let db = open_run_db(&root, run);
    put_run(&db, run, 1, false);
    sync_state(&db);
    let reader = PackfileStorage::open_with(
        db.layout().pool_path(ShardType::State),
        crate::OpenOptions::read_only().run_collection(run),
    )
    .unwrap();
    (root, db, run, reader)
}

fn open_run_db(root: &std::path::Path, run: RunCollectionConfig) -> crate::database::Database {
    try_open_run_db(root, run).unwrap()
}

fn try_open_run_db(
    root: &std::path::Path,
    run: RunCollectionConfig,
) -> Result<crate::database::Database, StorageError> {
    use crate::database::{Database, PoolPolicies, PoolPolicy};
    let policy = PoolPolicy {
        run_collection: Some(run),
        ..PoolPolicy::default()
    };
    let policies = PoolPolicies::default().with(crate::layout::ShardType::State, policy);
    Database::open_with_policies(root.to_path_buf(), policies)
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

/// The lifecycle floor can move between any two steps of a refresh. Whichever
/// of the two files a reader loads first, it shows no deleted record, and the
/// next load of the other one shows the live records.
#[test]
fn a_floor_that_moves_around_a_reload_neither_hides_nor_leaks_runs() {
    for floor_first in [true, false] {
        let (root, db, run, reader) = run_pool(&format!("floor-moves-{floor_first}"));
        let binding = reader.run_binding(&run.collection_id).unwrap();
        binding.reload().unwrap();
        put_run(&db, run, 2, true);
        if floor_first {
            reader.lifecycle.reload_reader().unwrap();
            assert!(!holds(&reader, run, 1), "the old runs took the new floor");
        }
        sync_state(&db);
        for _ in 0..2 {
            binding.reload().unwrap();
            assert!(!holds(&reader, run, 1), "floor first: {floor_first}");
            assert!(holds(&reader, run, 2), "floor first: {floor_first}");
            reader.lifecycle.reload_reader().unwrap();
        }
        drop((binding, reader, db));
        let _ = fs::remove_dir_all(root);
    }
}

/// The newest manifest of `run`. A rebuild leaves the manifest it replaced
/// until the next open.
fn newest_manifest(pool: &std::path::Path, run: RunCollectionConfig) -> PathBuf {
    fs::read_dir(super::run_collection_dir(pool, run.collection_id))
        .unwrap()
        .map(|entry| entry.unwrap().path())
        .filter(|path| {
            path.file_name()
                .and_then(|name| name.to_str())
                .is_some_and(|name| name.starts_with("manifest-"))
        })
        .max()
        .unwrap()
}

/// Turn a current manifest into the previous format, which has no floor.
fn rewrite_manifest_as_version_2(path: &std::path::Path) {
    let mut bytes = fs::read(path).unwrap();
    assert_eq!(
        u32::from_le_bytes(bytes[8..12].try_into().unwrap()),
        3,
        "the current manifest format"
    );
    bytes[8..12].copy_from_slice(&2_u32.to_le_bytes());
    bytes[68..72].fill(0);
    let (body, crc) = bytes.split_last_chunk_mut::<4>().unwrap();
    *crc = crc32fast::hash(body).to_le_bytes();
    fs::write(path, bytes).unwrap();
}

/// A crash can leave writes that no full checkpoint covers. If the run
/// manifest is unusable too, the open must rebuild it from the packs with
/// those writes included, whether they were only logged or had also been
/// saved by a sync that appended an index delta.
#[test]
fn an_unusable_manifest_is_rebuilt_after_a_crash_past_the_last_checkpoint() {
    use crate::layout::ShardType;
    use crate::storage::{NodeData, StorageEngine};

    let mut failures = Vec::new();
    for synced in [false, true] {
        for damage in ["missing", "corrupt", "old version"] {
            let case = format!("{damage} manifest, writes synced: {synced}");
            let (root, db, run, reader) = run_pool("crash-rebuild");
            let state = db.pool(ShardType::State);
            let checkpointed = state.pack_durable_coverage();
            for id in 2..=5 {
                put_run(&db, run, id, false);
            }
            // A pending index entry is what makes a sync append a delta
            // instead of writing a full checkpoint.
            state
                .put(&[0x78; 16], &[1; 16], &NodeData::from_slice(b"indexed"))
                .unwrap();
            if synced {
                sync_state(&db);
            }
            assert_eq!(
                state.pack_durable_coverage(),
                checkpointed,
                "{case}: the writes must be past the checkpoint"
            );
            let image = root.with_extension("image");
            crate::database::tests::crash_image(&db, &root, &image);
            let pool = image.join(
                db.layout()
                    .pool_path(ShardType::State)
                    .strip_prefix(&root)
                    .unwrap(),
            );
            drop((reader, db));

            let manifest = newest_manifest(&pool, run);
            match damage {
                "missing" => {
                    let dir = super::run_collection_dir(&pool, run.collection_id);
                    for entry in fs::read_dir(dir).unwrap() {
                        let path = entry.unwrap().path();
                        if path
                            .file_name()
                            .unwrap()
                            .as_encoded_bytes()
                            .starts_with(b"manifest-")
                        {
                            fs::remove_file(path).unwrap();
                        }
                    }
                }
                "corrupt" => fs::write(&manifest, b"damaged").unwrap(),
                _ => rewrite_manifest_as_version_2(&manifest),
            }

            match try_open_run_db(&image, run) {
                Err(error) => failures.push(format!("{case}: {error}")),
                Ok(db) => {
                    let state = db.pool(ShardType::State);
                    assert!(state.pack_durable_coverage() > checkpointed, "{case}");
                    let reader = PackfileStorage::open_with(
                        pool.clone(),
                        crate::OpenOptions::read_only().run_collection(run),
                    )
                    .unwrap();
                    for id in 1..=5 {
                        assert!(holds(state, run, id), "{case}: record {id}");
                        assert!(holds(&reader, run, id), "{case}: reader, record {id}");
                    }
                    drop((reader, db));
                    let rebuilt = newest_manifest(&pool, run);
                    let db = open_run_db(&image, run);
                    let state = db.pool(ShardType::State);
                    let indexed = state.get(&[0x78; 16], &[1; 16]).unwrap();
                    assert!(indexed.is_some(), "{case}: indexed record");
                    assert_eq!(
                        newest_manifest(&pool, run),
                        rebuilt,
                        "{case}: rebuilt again"
                    );
                    assert!(holds(state, run, 5), "{case}: reopened");
                }
            }
            let _ = fs::remove_dir_all(&root);
            let _ = fs::remove_dir_all(&image);
        }
    }
    assert!(failures.is_empty(), "\n{}", failures.join("\n"));
}

/// A manifest in the previous format has no incarnation floor. It is rejected
/// and rebuilt from the packs in the current format so its records cannot be
/// mistaken for the current incarnation.
#[test]
fn a_manifest_without_a_floor_is_rebuilt_from_the_packs() {
    for recreated in [false, true] {
        let (root, db, run, reader) = run_pool(&format!("old-manifest-{recreated}"));
        put_run(&db, run, 2, recreated);
        sync_state(&db);
        let pool = db.layout().pool_path(crate::layout::ShardType::State);
        drop((reader, db));

        let before = newest_manifest(&pool, run);
        rewrite_manifest_as_version_2(&before);

        let db = open_run_db(&root, run);
        assert!(newest_manifest(&pool, run) != before, "rebuilt");
        let state = db.pool(crate::layout::ShardType::State);
        assert_eq!(holds(state, run, 1), !recreated);
        assert!(holds(state, run, 2));
        let repaired = newest_manifest(&pool, run);
        let repaired = fs::read(&repaired).unwrap();
        assert_eq!(
            u32::from_le_bytes(repaired[8..12].try_into().unwrap()),
            3,
            "the manifest must be rebuilt in the current format"
        );
        drop(db);
        let _ = fs::remove_dir_all(root);
    }
}

/// A crash can leave a recreation in the log only. Replay restores the floor
/// each delete set, so the reopened writer shows only the last incarnation.
#[test]
fn replayed_deletes_leave_the_last_incarnation_visible() {
    let (root, db, run, reader) = run_pool("replayed-floors");
    put_run(&db, run, 2, true);
    put_run(&db, run, 3, true);
    drop((reader, db));
    let db = open_run_db(&root, run);
    let state = db.pool(crate::layout::ShardType::State);
    for round in 0..2 {
        assert!(!holds(state, run, 1), "round {round}");
        assert!(!holds(state, run, 2), "round {round}");
        assert!(holds(state, run, 3), "round {round}");
        sync_state(&db);
    }
    drop(db);
    let _ = fs::remove_dir_all(root);
}

/// The writer publishes newer runs of the old incarnation, then deletes and
/// recreates the collection without flushing. A manifest that is new to the
/// reader is still the old incarnation's, for a live reader and a fresh open.
#[test]
fn runs_published_before_a_delete_stay_hidden_after_the_recreation() {
    let (root, db, run, reader) = run_pool("runs-before-delete");
    put_run(&db, run, 2, false);
    sync_state(&db);
    put_run(&db, run, 3, true);
    reader.refresh_collection(&run.collection_id).unwrap();
    let fresh = PackfileStorage::open_with(
        db.layout().pool_path(crate::layout::ShardType::State),
        crate::OpenOptions::read_only().run_collection(run),
    )
    .unwrap();
    for view in [&reader, &fresh] {
        assert!(!holds(view, run, 1), "a deleted record came back");
        assert!(!holds(view, run, 2), "a deleted record came back");
    }
    sync_state(&db);
    for view in [&reader, &fresh] {
        view.refresh_collection(&run.collection_id).unwrap();
        assert!(!holds(view, run, 2));
        assert!(holds(view, run, 3), "the live runs stayed hidden");
    }
    drop((reader, fresh, db));
    let _ = fs::remove_dir_all(root);
}

/// A sync picks its flush boundary, then a transaction deletes and recreates
/// the collection before the flush runs. The flushed runs hold only deleted
/// records, so a reader must not take them for the new incarnation's.
#[test]
fn a_flush_overtaken_by_a_delete_does_not_expose_deleted_records() {
    let (root, db, run, reader) = run_pool("flush-overtaken");
    put_run(&db, run, 2, false);
    let binding = db
        .pool(crate::layout::ShardType::State)
        .run_binding(&run.collection_id)
        .unwrap();
    let boundary = binding.record_version(&[2; 16]).unwrap().unwrap();
    put_run(&db, run, 3, true);
    binding.flush(boundary).unwrap();
    let fresh = PackfileStorage::open_with(
        db.layout().pool_path(crate::layout::ShardType::State),
        crate::OpenOptions::read_only().run_collection(run),
    )
    .unwrap();
    reader.refresh_collection(&run.collection_id).unwrap();
    for view in [&reader, &fresh] {
        assert!(!holds(view, run, 1), "a deleted record came back");
        assert!(!holds(view, run, 2), "a deleted record came back");
    }
    sync_state(&db);
    for view in [&reader, &fresh] {
        view.refresh_collection(&run.collection_id).unwrap();
        assert!(!holds(view, run, 2));
        assert!(holds(view, run, 3), "the live runs stayed hidden");
    }
    drop((binding, reader, fresh, db));
    let _ = fs::remove_dir_all(root);
}
