//! Read the live source store without the index checkpoint.
//!
//! The production store's checkpoint is a rebuildable acceleration file. Its
//! on-disk format changes, so a converter cannot rely on decoding it: instead
//! it scans the authoritative packfiles and replays the committed frames in the
//! shared write-ahead log above the checkpoint coverage. Nothing here writes.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::fs;
use std::path::Path;

use anyhow::{bail, Context as _};
use mtxdb::index::checkpoint::{read_checkpoint, INDEX_CHECKPOINT_FILE};
use mtxdb::interop::homeserver_runs_on_disk;
use mtxdb::journal::{Journal, Mutation};
use mtxdb::layout::{DatabaseLayout, ShardType};
use mtxdb::lifecycle::{LifecycleEntry, LifecycleMap, LifecycleState};
use mtxdb::packfile::storage::PackfileStorage;
use mtxdb::NodeId;

use super::steps::Steps;

type CollectionMap = BTreeMap<[u8; 16], BTreeMap<NodeId, Vec<u8>>>;

/// Every live record of one pool, including committed WAL frames not yet in a
/// checkpoint. A pool that lost its deletion ledger is refused.
pub(crate) fn scan_pool(root: &Path, pool: ShardType) -> anyhow::Result<CollectionMap> {
    scan_pool_with_options(root, pool, false)
}

/// Like [`scan_pool`], but `allow_missing_legacy_ledger` lets a legacy pool
/// that predates `collection.lifecycle` proceed when its old
/// `deleted.collections` or `collection.generations` file is absent. Only an
/// operator who has verified the pool never deleted or recreated a collection
/// may set this.
pub(crate) fn scan_pool_with_options(
    root: &Path,
    pool: ShardType,
    allow_missing_legacy_ledger: bool,
) -> anyhow::Result<CollectionMap> {
    let mut steps = Steps::start();
    let layout = DatabaseLayout::open_read_only(root.to_path_buf())
        .with_context(|| format!("opening source root {}", root.display()))?;
    let pool_path = layout.pool_path(pool);
    if !pool_path.is_dir() {
        return Ok(BTreeMap::new());
    }
    let legacy_lifecycle = read_legacy_lifecycle(&pool_path, allow_missing_legacy_ledger)?;
    let runs = homeserver_runs_on_disk(&pool_path)?;
    let mut options = mtxdb::OpenOptions::read_only().config(*crate::runtime_config());
    if let Some(lifecycle) = legacy_lifecycle {
        options = options.legacy_lifecycle(lifecycle);
    }
    if let Some(runs) = runs {
        options = options.run_collection(runs);
    }
    let store = PackfileStorage::open_with(pool_path.clone(), options)
        .with_context(|| format!("opening {pool:?} pool of {} read-only", root.display()))?;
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

/// Translate a pre-lifecycle source pool's legacy sidecars into a lifecycle
/// map for a read-only open. `Ok(None)` means the pool already has a lifecycle
/// file (or no history), so the normal open validates it.
fn read_legacy_lifecycle(
    pool_path: &Path,
    allow_missing_legacy_ledger: bool,
) -> anyhow::Result<Option<LifecycleMap>> {
    let lifecycle_path = mtxdb::lifecycle::path(pool_path);
    if lifecycle_path.exists() || !mtxdb::shard::pool_has_history(pool_path)? {
        return Ok(None);
    }
    let deleted_path = pool_path.join("deleted.collections");
    let fences_path = pool_path.join("collection.generations");
    let has_deleted = deleted_path.try_exists()?;
    let has_fences = fences_path.try_exists()?;
    if !has_deleted && !has_fences {
        if !allow_missing_legacy_ledger {
            bail!(
                "{} (a legacy source pool predating it uses deleted.collections and \
                 collection.generations instead, and both are missing here; pass \
                 --allow-missing-source-ledger only after verifying the pool never deleted \
                 or recreated a collection)",
                mtxdb::lifecycle::missing_message(&lifecycle_path)
            );
        }
        return Ok(Some(LifecycleMap::new()));
    }
    let deleted = match fs::read(&deleted_path) {
        Ok(bytes) => parse_deleted_collections(&deleted_path, &bytes)?,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
            if !allow_missing_legacy_ledger {
                bail!(
                    "{} is missing. This pool holds data, so its deletion ledger must exist: \
                     restore it from a matched backup. Only if you have verified that this pool \
                     never deleted a collection may you create an empty file at that path, or \
                     pass --allow-missing-source-ledger after that review; an empty ledger would \
                     make deleted collections visible again",
                    deleted_path.display()
                );
            }
            HashSet::new()
        }
        Err(error) => {
            bail!(
                "cannot read {}: {error}. Restore it from a matched backup",
                deleted_path.display()
            );
        }
    };
    let fences = match fs::read(&fences_path) {
        Ok(bytes) => parse_generation_fences(&fences_path, &bytes)?,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
            if !allow_missing_legacy_ledger {
                bail!(
                    "{} is missing. This pool holds data, so its collection-generation ledger must \
                     exist: restore it from a matched backup. Only if you have verified that this \
                     pool never deleted and recreated a collection may you create an empty file at \
                     that path, or pass --allow-missing-source-ledger after that review; an empty \
                     fence table would let old records come back after a recreation",
                    fences_path.display()
                );
            }
            HashMap::new()
        }
        Err(error) => {
            bail!(
                "cannot read {}: {error}. Restore it from a matched backup",
                fences_path.display()
            );
        }
    };
    let mut lifecycle = LifecycleMap::new();
    for collection_id in deleted {
        lifecycle.insert(
            collection_id,
            LifecycleEntry {
                floor_seq: fences.get(&collection_id).copied().unwrap_or(1).max(1),
                state: LifecycleState::Deleted,
            },
        );
    }
    for (collection_id, floor_seq) in fences {
        lifecycle.entry(collection_id).or_insert(LifecycleEntry {
            floor_seq,
            state: LifecycleState::Live,
        });
    }
    Ok(Some(lifecycle))
}

fn parse_deleted_collections(path: &Path, bytes: &[u8]) -> anyhow::Result<HashSet<[u8; 16]>> {
    let (ids, partial) = bytes.as_chunks::<16>();
    if !partial.is_empty() {
        bail!(
            "{} is damaged: its length, {} bytes, is not a multiple of 16. Restore it from a matched backup",
            path.display(),
            bytes.len()
        );
    }
    Ok(ids.iter().copied().collect())
}

fn parse_generation_fences(path: &Path, bytes: &[u8]) -> anyhow::Result<HashMap<[u8; 16], u32>> {
    const HEADER_LEN: usize = 12;
    const ENTRY_LEN: usize = 20;
    if bytes.is_empty() {
        return Ok(HashMap::new());
    }
    let damaged = |detail: &str| -> anyhow::Error {
        anyhow::anyhow!(
            "{} is damaged: {detail}. Restore it from a matched backup",
            path.display()
        )
    };
    if bytes.len() < HEADER_LEN + 4 || &bytes[..8] != b"MTXGEN1\0" {
        return Err(damaged("invalid collection-generation header"));
    }
    let count = usize::try_from(u32::from_le_bytes(
        bytes[8..12]
            .try_into()
            .map_err(|_| damaged("invalid collection-generation entry count"))?,
    ))
    .map_err(|_| damaged("collection-generation entry count overflow"))?;
    let entries_len = count
        .checked_mul(ENTRY_LEN)
        .ok_or_else(|| damaged("collection-generation entry count overflow"))?;
    let expected_len = HEADER_LEN
        .checked_add(entries_len)
        .and_then(|len| len.checked_add(4))
        .ok_or_else(|| damaged("collection-generation file length overflow"))?;
    if bytes.len() != expected_len {
        return Err(damaged("invalid collection-generation length"));
    }
    let crc_offset = bytes.len().saturating_sub(4);
    let stored_crc = u32::from_le_bytes(
        bytes[crc_offset..]
            .try_into()
            .map_err(|_| damaged("invalid collection-generation checksum"))?,
    );
    if crc32fast::hash(&bytes[..crc_offset]) != stored_crc {
        return Err(damaged("invalid collection-generation checksum"));
    }
    let mut fences = HashMap::with_capacity(count);
    for entry in bytes[HEADER_LEN..crc_offset].chunks_exact(ENTRY_LEN) {
        let collection_id: [u8; 16] = entry[..16]
            .try_into()
            .map_err(|_| damaged("invalid collection-generation id"))?;
        let floor_seq = u32::from_le_bytes(
            entry[16..20]
                .try_into()
                .map_err(|_| damaged("invalid collection-generation floor"))?,
        );
        if floor_seq == 0 || fences.insert(collection_id, floor_seq).is_some() {
            return Err(damaged("invalid or duplicate collection-generation entry"));
        }
    }
    Ok(fences)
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
