//! Read the live source store without the index checkpoint.
//!
//! The production store's checkpoint is a rebuildable acceleration file. Its
//! on-disk format changes, so a converter cannot rely on decoding it: instead
//! it scans the authoritative packfiles and replays the committed frames in the
//! shared write-ahead log above the checkpoint coverage. Nothing here writes.

use std::collections::BTreeMap;
use std::fs;
use std::path::Path;

use anyhow::Context as _;
use mtxdb::index::checkpoint::{read_checkpoint, INDEX_CHECKPOINT_FILE};
use mtxdb::interop::homeserver_runs_on_disk;
use mtxdb::journal::{Journal, Mutation};
use mtxdb::layout::{DatabaseLayout, ShardType};
use mtxdb::packfile::storage::PackfileStorage;
use mtxdb::NodeId;

use super::steps::Steps;

type CollectionMap = BTreeMap<[u8; 16], BTreeMap<NodeId, Vec<u8>>>;

/// Every live record of one pool, including committed WAL frames not yet in a
/// checkpoint.
pub(crate) fn scan_pool(root: &Path, pool: ShardType) -> anyhow::Result<CollectionMap> {
    let mut steps = Steps::start();
    let layout = DatabaseLayout::open_read_only(root.to_path_buf())
        .with_context(|| format!("opening source root {}", root.display()))?;
    let pool_path = layout.pool_path(pool);
    if !pool_path.is_dir() {
        return Ok(BTreeMap::new());
    }
    let runs = homeserver_runs_on_disk(&pool_path)?;
    let store = match runs {
        Some(runs) => PackfileStorage::open_with(
            pool_path.clone(),
            mtxdb::OpenOptions::read_only()
                .config(*crate::runtime_config())
                .run_collection(runs),
        )
        .with_context(|| format!("opening {pool:?} pool of {} read-only", root.display()))?,
        None => PackfileStorage::open_read_only(pool_path.clone())
            .with_context(|| format!("opening {pool:?} pool of {} read-only", root.display()))?,
    };
    steps.done(&format!(
        "{pool:?} pool: open, rebuilding its index if needed"
    ));
    let covered = checkpoint_covered_lsn(&pool_path);
    let mut collections: CollectionMap = BTreeMap::new();
    let mut ids = store.collection_ids();
    ids.extend(runs.map(|runs| runs.collection_id));
    // One walk over the packs for all collections: a walk each is far too slow.
    let scans = store.scan_collections(&ids)?;
    steps.done(&format!(
        "{pool:?} pool: find the records of {} collections",
        scans.len()
    ));
    let (mut count, mut size) = (0_usize, 0_usize);
    for (collection, scan) in scans {
        let mut records = BTreeMap::new();
        for entry in scan {
            let (node, data) = entry?;
            if node == mtxdb::COLLECTION_METADATA_RECORD_ID || data.bytes.is_empty() {
                continue;
            }
            count = count.saturating_add(1);
            size = size.saturating_add(data.bytes.len());
            records.insert(node, data.bytes.to_vec());
        }
        if !records.is_empty() {
            collections.insert(collection, records);
        }
    }
    drop(store);
    steps.done(&format!(
        "{pool:?} pool: read {count} records, {} MB",
        size / 1_000_000
    ));

    let scan = Journal::scan_read_only(layout.shared_wal_path())
        .with_context(|| format!("scanning shared WAL of {}", root.display()))?;
    for group in scan.groups {
        if group.last_lsn <= covered {
            continue;
        }
        for entry in group.entries {
            if entry.lsn <= covered || entry.pool != pool {
                continue;
            }
            match entry.mutation {
                Mutation::Put {
                    collection_id,
                    node_id,
                    payload,
                } => {
                    if payload.is_empty() {
                        remove_record(&mut collections, collection_id, node_id);
                    } else {
                        collections
                            .entry(collection_id)
                            .or_default()
                            .insert(node_id, payload);
                    }
                }
                Mutation::RemoveRecord {
                    collection_id,
                    node_id,
                } => remove_record(&mut collections, collection_id, node_id),
                Mutation::DeleteCollection { collection_id } => {
                    collections.remove(&collection_id);
                }
            }
        }
    }
    collections.retain(|_, records| !records.is_empty());
    steps.done(&format!("{pool:?} pool: apply the write-ahead log"));
    Ok(collections)
}

fn remove_record(collections: &mut CollectionMap, collection_id: [u8; 16], node_id: NodeId) {
    let Some(records) = collections.get_mut(&collection_id) else {
        return;
    };
    records.remove(&node_id);
    if records.is_empty() {
        collections.remove(&collection_id);
    }
}

/// Coverage recorded by the pool's checkpoint, in either the live format or the
/// previous `MTXI0001` layout whose header kept `covered_lsn` at byte 60.
fn checkpoint_covered_lsn(pool_path: &Path) -> u64 {
    let path = pool_path.join(INDEX_CHECKPOINT_FILE);
    if let Some(checkpoint) = read_checkpoint(&path) {
        return checkpoint.covered_lsn;
    }
    let Ok(bytes) = fs::read(&path) else {
        return 0;
    };
    if bytes.len() >= 68
        && &bytes[..8] == b"MTXI0001"
        && u32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]) == 1
    {
        u64::from_le_bytes(bytes[60..68].try_into().expect("eight bytes"))
    } else {
        0
    }
}
