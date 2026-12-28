//! The required per-pool collection lifecycle file.
//!
//! Each pool keeps one checksummed file, `collection.lifecycle`, with an entry
//! for every collection that has ever been deleted or recreated. An entry names
//! the collection, the first pack creation sequence of its current incarnation
//! (its floor), and whether the collection is live or deleted. Frames in packs
//! whose creation sequence is below the floor belong to an older incarnation
//! and are never indexed.
//!
//! The file is written whole through a temporary file, `sync_data`, rename and
//! directory sync. Only the pool's writer may write it; read-only handles only
//! read it. Even an empty table has a header and checksum, so a truncated file
//! cannot be mistaken for a pool with no deletion history.

use std::collections::{HashMap, HashSet};
use std::fs;
use std::io::Write as _;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
#[cfg(test)]
use std::sync::Arc;

use parking_lot::{Mutex, RwLock};

use crate::storage::StorageError;

/// File name of a pool's collection lifecycle table.
pub const FILE_NAME: &str = "collection.lifecycle";

const MAGIC: &[u8; 8] = b"MTXLIFE1";
const HEADER_LEN: usize = 12;
const ENTRY_LEN: usize = 21;
const CRC_LEN: usize = 4;

/// Whether a collection is live or deleted.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LifecycleState {
    /// The collection is visible.
    Live,
    /// The collection was deleted and its old frames are hidden.
    Deleted,
}

impl LifecycleState {
    fn byte(self) -> u8 {
        match self {
            Self::Live => 0,
            Self::Deleted => 1,
        }
    }

    fn from_byte(byte: u8) -> Option<Self> {
        match byte {
            0 => Some(Self::Live),
            1 => Some(Self::Deleted),
            _ => None,
        }
    }
}

/// One collection's durable lifecycle entry.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LifecycleEntry {
    /// First pack creation sequence that belongs to the collection's current
    /// incarnation. Frames in older packs are ignored.
    pub floor_seq: u32,
    /// Whether the collection is currently live or deleted.
    pub state: LifecycleState,
}

/// Durable lifecycle state of one pool, keyed by collection id.
pub type LifecycleMap = HashMap<[u8; 16], LifecycleEntry>;

/// Path of a pool's collection lifecycle file.
#[must_use]
pub fn path(base_dir: &Path) -> PathBuf {
    base_dir.join(FILE_NAME)
}

/// The refusal shown when an initialized pool has lost its lifecycle file.
#[must_use]
pub fn missing_message(path: &Path) -> String {
    format!(
        "{} is missing. This pool holds data, so its collection lifecycle file must exist: restore \
         it from a matched backup. Treating a missing lifecycle file as empty could make deleted \
         collections visible again and let old records return after a recreation",
        path.display()
    )
}

/// Encode a lifecycle table in its deterministic on-disk form.
#[must_use]
pub fn encode(table: &LifecycleMap) -> Vec<u8> {
    let entries_len = table.len().saturating_mul(ENTRY_LEN);
    let mut bytes = Vec::with_capacity(
        HEADER_LEN
            .saturating_add(entries_len)
            .saturating_add(CRC_LEN),
    );
    bytes.extend_from_slice(MAGIC);
    let count = u32::try_from(table.len()).unwrap_or(u32::MAX);
    bytes.extend_from_slice(&count.to_le_bytes());
    let mut entries: Vec<_> = table.iter().collect();
    entries.sort_unstable_by_key(|(collection_id, _)| **collection_id);
    for (collection_id, entry) in entries {
        bytes.extend_from_slice(collection_id);
        bytes.extend_from_slice(&entry.floor_seq.to_le_bytes());
        bytes.push(entry.state.byte());
    }
    let crc = crc32fast::hash(&bytes);
    bytes.extend_from_slice(&crc.to_le_bytes());
    bytes
}

/// The canonical empty lifecycle table.
#[cfg(test)]
#[must_use]
pub(crate) fn empty_bytes() -> Vec<u8> {
    encode(&HashMap::new())
}

/// Decode a checksummed lifecycle table.
///
/// # Errors
/// Returns [`StorageError::Corrupt`] for a malformed, truncated or
/// checksum-mismatched file.
pub fn decode(path: &Path, bytes: &[u8]) -> Result<LifecycleMap, StorageError> {
    let damaged = |detail: &str| {
        StorageError::Corrupt(format!(
            "{} is damaged: {detail}. Restore it from a matched backup",
            path.display()
        ))
    };
    if bytes.len() < HEADER_LEN + CRC_LEN || &bytes[..MAGIC.len()] != MAGIC {
        return Err(damaged("invalid collection lifecycle header"));
    }
    let body_len = bytes.len().saturating_sub(CRC_LEN);
    let stored_crc = u32::from_le_bytes(
        bytes[body_len..]
            .try_into()
            .map_err(|_| damaged("invalid collection lifecycle checksum width"))?,
    );
    if crc32fast::hash(&bytes[..body_len]) != stored_crc {
        return Err(damaged("invalid collection lifecycle checksum"));
    }
    let count = usize::try_from(u32::from_le_bytes(
        bytes[8..12]
            .try_into()
            .map_err(|_| damaged("invalid collection lifecycle entry count"))?,
    ))
    .map_err(|_| damaged("collection lifecycle entry count overflow"))?;
    let entries_len = count
        .checked_mul(ENTRY_LEN)
        .ok_or_else(|| damaged("collection lifecycle entry count overflow"))?;
    let expected_len = HEADER_LEN
        .checked_add(entries_len)
        .and_then(|len| len.checked_add(CRC_LEN))
        .ok_or_else(|| damaged("collection lifecycle file length overflow"))?;
    if bytes.len() != expected_len {
        return Err(damaged("invalid collection lifecycle length"));
    }
    let mut table = HashMap::with_capacity(count);
    for entry in bytes[HEADER_LEN..body_len].as_chunks::<ENTRY_LEN>().0 {
        let collection_id: [u8; 16] = entry[..16]
            .try_into()
            .map_err(|_| damaged("invalid collection lifecycle id"))?;
        let floor_seq = u32::from_le_bytes(
            entry[16..20]
                .try_into()
                .map_err(|_| damaged("invalid collection lifecycle floor"))?,
        );
        let state = LifecycleState::from_byte(entry[20])
            .ok_or_else(|| damaged("invalid collection lifecycle state"))?;
        if floor_seq == 0 {
            return Err(damaged("invalid collection lifecycle floor"));
        }
        if table
            .insert(collection_id, LifecycleEntry { floor_seq, state })
            .is_some()
        {
            return Err(damaged("duplicate collection lifecycle entry"));
        }
    }
    Ok(table)
}

/// Load a pool's lifecycle table. `Ok(None)` means the file does not exist; the
/// caller decides whether the pool is pristine or the file was lost.
///
/// # Errors
/// Returns an I/O error if the file cannot be read, or [`StorageError::Corrupt`]
/// if it is malformed.
pub fn load(base_dir: &Path) -> Result<Option<LifecycleMap>, StorageError> {
    let path = path(base_dir);
    let bytes = match fs::read(&path) {
        Ok(bytes) => bytes,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(error) => {
            return Err(StorageError::Io(std::io::Error::new(
                error.kind(),
                format!(
                    "cannot read {}: {error}. Restore it from a matched backup",
                    path.display()
                ),
            )));
        }
    };
    decode(&path, &bytes).map(Some)
}

/// Test-only failure points for lifecycle writes, ordered by call.
#[cfg(test)]
#[derive(Clone, Copy, Debug)]
pub(crate) enum LifecycleWriteFailure {
    BeforeRename,
    AfterRename,
}

#[cfg(test)]
thread_local! {
    static LIFECYCLE_WRITE_FAILURES: std::cell::RefCell<std::collections::VecDeque<LifecycleWriteFailure>> =
        const { std::cell::RefCell::new(std::collections::VecDeque::new()) };
}

#[cfg(test)]
pub(crate) fn fail_lifecycle_writes_for_test(failures: &[LifecycleWriteFailure]) {
    LIFECYCLE_WRITE_FAILURES.with(|slot| {
        *slot.borrow_mut() = failures.iter().copied().collect();
    });
}

#[cfg(test)]
pub(crate) fn clear_lifecycle_write_failures_for_test() {
    LIFECYCLE_WRITE_FAILURES.with(|slot| slot.borrow_mut().clear());
}

#[cfg(test)]
fn next_lifecycle_write_failure() -> Option<LifecycleWriteFailure> {
    LIFECYCLE_WRITE_FAILURES.with(|slot| slot.borrow_mut().pop_front())
}

/// Atomically replace a pool's lifecycle table.
///
/// # Errors
/// Returns an I/O error if the temporary file, sync or rename fails.
pub fn write_atomic(base_dir: &Path, table: &LifecycleMap) -> Result<(), StorageError> {
    let bytes = encode(table);
    crate::shard::create_dir_all_durable(base_dir).map_err(StorageError::Io)?;
    let path = path(base_dir);
    let temp_path = path.with_extension("lifecycle.tmp");
    #[cfg(test)]
    let failure = next_lifecycle_write_failure();
    let result = (|| -> std::io::Result<()> {
        let mut temp = fs::File::create(&temp_path)?;
        temp.write_all(&bytes)?;
        temp.sync_data()?;
        #[cfg(test)]
        if matches!(failure, Some(LifecycleWriteFailure::BeforeRename)) {
            return Err(std::io::Error::other(
                "injected lifecycle failure before rename",
            ));
        }
        fs::rename(&temp_path, &path)?;
        #[cfg(test)]
        if matches!(failure, Some(LifecycleWriteFailure::AfterRename)) {
            return Err(std::io::Error::other(
                "injected lifecycle failure after rename",
            ));
        }
        crate::shard::sync_directory(base_dir)
    })();
    result.map_err(StorageError::Io)
}

/// Identifies one version of the ledger file: length, modification time and,
/// on Unix, inode. Each rewrite renames a new file into place, and two tables
/// of the same length can be written within one second.
type LedgerStamp = (u64, Option<std::time::SystemTime>, u64);

/// Test-only pause invoked while a persist lock is held and before the file
/// write runs, so a test can prove readers do not wait on persistence.
#[cfg(test)]
#[derive(Clone)]
pub(crate) struct LifecyclePersistHook(Arc<dyn Fn() + Send + Sync>);

#[cfg(test)]
impl std::fmt::Debug for LifecyclePersistHook {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("LifecyclePersistHook(..)")
    }
}

/// The shared lifecycle state for one pool. The writer's table is
/// authoritative in memory; readers reload it from disk. Shards read floors
/// here, and run bindings compare their loaded floor against the current one.
#[derive(Debug)]
pub(crate) struct PoolLifecycle {
    base_dir: PathBuf,
    writable: bool,
    table: RwLock<LifecycleMap>,
    /// Serializes durable transitions without blocking readers of `table` on
    /// the lifecycle file's fsync and directory sync.
    persist_lock: Mutex<()>,
    /// Set while the file may differ from `table`: a delete is not saved yet,
    /// or a save failed partway.
    dirty: AtomicBool,
    /// The file version a reader last merged into `table`. Held across the
    /// load and the merge, so an older version is never merged last.
    merged: Mutex<Option<LedgerStamp>>,
    #[cfg(test)]
    persist_hook: Mutex<Option<LifecyclePersistHook>>,
}

impl PoolLifecycle {
    pub(crate) fn new(base_dir: PathBuf, writable: bool, table: LifecycleMap) -> Self {
        Self {
            base_dir,
            writable,
            table: RwLock::new(table),
            persist_lock: Mutex::new(()),
            dirty: AtomicBool::new(false),
            merged: Mutex::new(None),
            #[cfg(test)]
            persist_hook: Mutex::new(None),
        }
    }

    #[cfg(test)]
    pub(crate) fn set_persist_hook_for_test(&self, hook: Option<Arc<dyn Fn() + Send + Sync>>) {
        *self.persist_hook.lock() = hook.map(LifecyclePersistHook);
    }

    #[cfg(test)]
    fn run_persist_hook(&self) {
        let hook = self.persist_hook.lock().clone();
        if let Some(hook) = hook {
            (hook.0)();
        }
    }

    fn ensure_writable(&self) -> Result<(), StorageError> {
        if self.writable {
            return Ok(());
        }
        Err(StorageError::Io(std::io::Error::new(
            std::io::ErrorKind::PermissionDenied,
            "this pool was opened read-only",
        )))
    }

    fn entry(&self, collection_id: &[u8; 16]) -> Option<LifecycleEntry> {
        self.table.read().get(collection_id).copied()
    }

    pub(crate) fn floor(&self, collection_id: &[u8; 16]) -> Option<u32> {
        self.entry(collection_id).map(|entry| entry.floor_seq)
    }

    pub(crate) fn is_deleted(&self, collection_id: &[u8; 16]) -> bool {
        self.entry(collection_id)
            .is_some_and(|entry| entry.state == LifecycleState::Deleted)
    }

    pub(crate) fn deleted_ids(&self) -> HashSet<[u8; 16]> {
        deleted_ids(&self.table.read())
    }

    pub(crate) fn max_floor(&self) -> Option<u32> {
        self.table
            .read()
            .values()
            .map(|entry| entry.floor_seq)
            .max()
    }

    /// Save one transition before it takes effect in memory: a direct delete,
    /// or a recreation before its first frame.
    ///
    /// A failed save can already have replaced the file, for example when only
    /// the directory sync failed. The old table is then written back at once;
    /// if that fails too, the table stays dirty and the next sync repeats it
    /// before reporting anything durable.
    pub(crate) fn set_entry_writer(
        &self,
        collection_id: &[u8; 16],
        entry: LifecycleEntry,
    ) -> Result<(), StorageError> {
        self.ensure_writable()?;
        let _persist = self.persist_lock.lock();
        #[cfg(test)]
        self.run_persist_hook();
        let mut next = self.table.read().clone();
        next.insert(*collection_id, entry);
        if let Err(error) = write_atomic(&self.base_dir, &next) {
            self.dirty.store(true, Ordering::Release);
            if write_atomic(&self.base_dir, &self.table.read().clone()).is_ok() {
                self.dirty.store(false, Ordering::Release);
            }
            return Err(error);
        }
        *self.table.write() = next;
        self.dirty.store(false, Ordering::Release);
        Ok(())
    }

    /// Update the writer's table and dirty it; the group flushes once at end.
    pub(crate) fn mark_entry(
        &self,
        collection_id: &[u8; 16],
        entry: LifecycleEntry,
    ) -> Result<(), StorageError> {
        self.ensure_writable()?;
        let _persist = self.persist_lock.lock();
        let mut table = self.table.write();
        table.insert(*collection_id, entry);
        self.dirty.store(true, Ordering::Release);
        Ok(())
    }

    /// Write the table if any mutation since the last flush left it dirty.
    pub(crate) fn flush_dirty(&self) -> Result<(), StorageError> {
        if !self.dirty.load(Ordering::Acquire) {
            return Ok(());
        }
        self.ensure_writable()?;
        let _persist = self.persist_lock.lock();
        if !self.dirty.load(Ordering::Acquire) {
            return Ok(());
        }
        #[cfg(test)]
        self.run_persist_hook();
        let table = self.table.read().clone();
        write_atomic(&self.base_dir, &table)?;
        self.dirty.store(false, Ordering::Release);
        Ok(())
    }

    /// The version of the lifecycle file on disk, or `None` for a pool nothing
    /// has written yet.
    fn file_stamp(&self) -> Result<Option<LedgerStamp>, StorageError> {
        let path = path(&self.base_dir);
        let mut retried = false;
        let metadata = loop {
            match fs::metadata(&path) {
                Ok(metadata) => break metadata,
                Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
                    // A reader can be attached to a pool nothing has written
                    // yet. With history, a missing lifecycle file was lost. A
                    // writer racing initialization may create it just before
                    // its first history file, so re-check once before refusing.
                    if !crate::shard::pool_has_history(&self.base_dir).map_err(StorageError::Io)? {
                        return Ok(None);
                    }
                    if !retried {
                        retried = true;
                        continue;
                    }
                    return Err(StorageError::Corrupt(missing_message(&path)));
                }
                Err(error) => return Err(StorageError::Io(error)),
            }
        };
        #[cfg(unix)]
        let inode = std::os::unix::fs::MetadataExt::ino(&metadata);
        #[cfg(not(unix))]
        let inode = 0;
        Ok(Some((metadata.len(), metadata.modified().ok(), inode)))
    }

    /// Merge the durable table into a reader's copy. Floors only rise, so the
    /// maximum wins; the durable state byte is authoritative. The writer keeps
    /// its own copy because its table can be ahead of the file.
    pub(crate) fn reload_reader(&self) -> Result<(), StorageError> {
        if self.writable {
            return Ok(());
        }
        let mut merged = self.merged.lock();
        let stamp = self.file_stamp()?;
        if stamp.is_none() || *merged == stamp {
            return Ok(());
        }
        let Some(disk) = load(&self.base_dir)? else {
            return Err(StorageError::Corrupt(missing_message(&path(
                &self.base_dir,
            ))));
        };
        let mut table = self.table.write();
        for (collection_id, disk_entry) in disk {
            table
                .entry(collection_id)
                .and_modify(|entry| {
                    entry.floor_seq = entry.floor_seq.max(disk_entry.floor_seq);
                    entry.state = disk_entry.state;
                })
                .or_insert(disk_entry);
        }
        *merged = stamp;
        Ok(())
    }
}

/// Collection ids currently marked deleted in `table`.
#[must_use]
pub fn deleted_ids(table: &LifecycleMap) -> HashSet<[u8; 16]> {
    table
        .iter()
        .filter(|(_, entry)| entry.state == LifecycleState::Deleted)
        .map(|(collection_id, _)| *collection_id)
        .collect()
}

/// Floors of live entries, in the shape checkpoint/delta recovery expects.
#[must_use]
pub(crate) fn live_floors(table: &LifecycleMap) -> HashMap<[u8; 16], u32> {
    table
        .iter()
        .filter(|(_, entry)| entry.state == LifecycleState::Live)
        .map(|(collection_id, entry)| (*collection_id, entry.floor_seq))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::{
        decode, empty_bytes, encode, LifecycleEntry, LifecycleMap, LifecycleState, PoolLifecycle,
    };
    use std::path::Path;
    use std::sync::Arc;

    #[test]
    fn truncated_empty_file_is_not_an_empty_lifecycle_table() {
        let path = Path::new("collection.lifecycle");
        assert!(decode(path, &[]).is_err(), "a truncated file is corrupt");
        assert!(
            decode(path, &empty_bytes()).unwrap().is_empty(),
            "a checksummed empty table is valid"
        );
    }

    #[test]
    fn lifecycle_rejects_every_truncation_and_single_byte_corruption() {
        let path = Path::new("collection.lifecycle");
        let mut table = LifecycleMap::new();
        table.insert(
            [1; 16],
            LifecycleEntry {
                floor_seq: 4,
                state: LifecycleState::Live,
            },
        );
        table.insert(
            [2; 16],
            LifecycleEntry {
                floor_seq: 9,
                state: LifecycleState::Deleted,
            },
        );
        let bytes = encode(&table);
        assert_eq!(decode(path, &bytes).unwrap(), table);
        for end in 0..bytes.len() {
            assert!(decode(path, &bytes[..end]).is_err(), "truncation at {end}");
        }
        for index in 0..bytes.len() {
            let mut corrupt = bytes.clone();
            corrupt[index] ^= 1;
            assert!(decode(path, &corrupt).is_err(), "corruption at {index}");
        }
    }

    #[test]
    fn lifecycle_reads_do_not_block_on_a_persist_fsync() {
        let dir = crate::test_scratch::root().join(format!(
            "mtxdb-lifecycle-read-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let lifecycle = Arc::new(PoolLifecycle::new(dir.clone(), true, LifecycleMap::new()));
        let (entered_tx, entered_rx) = std::sync::mpsc::channel();
        let (release_tx, release_rx) = std::sync::mpsc::channel();
        let release_rx = parking_lot::Mutex::new(release_rx);
        lifecycle.set_persist_hook_for_test(Some(Arc::new(move || {
            entered_tx.send(()).unwrap();
            release_rx
                .lock()
                .recv_timeout(std::time::Duration::from_secs(5))
                .expect("the test must release the paused persist");
        })));

        let writer_lifecycle = Arc::clone(&lifecycle);
        let writer = std::thread::spawn(move || {
            writer_lifecycle
                .set_entry_writer(
                    &[1; 16],
                    LifecycleEntry {
                        floor_seq: 1,
                        state: LifecycleState::Deleted,
                    },
                )
                .unwrap();
        });
        entered_rx
            .recv_timeout(std::time::Duration::from_secs(5))
            .expect("the lifecycle persist started");

        let reader_lifecycle = Arc::clone(&lifecycle);
        let (floor_tx, floor_rx) = std::sync::mpsc::channel();
        let reader = std::thread::spawn(move || {
            floor_tx
                .send((
                    reader_lifecycle.floor(&[1; 16]),
                    reader_lifecycle.is_deleted(&[1; 16]),
                ))
                .unwrap();
        });
        let read = floor_rx.recv_timeout(std::time::Duration::from_millis(500));
        release_tx.send(()).unwrap();
        writer.join().unwrap();
        reader.join().unwrap();
        lifecycle.set_persist_hook_for_test(None);
        assert_eq!(
            read.expect("a lifecycle read must not wait for the persistence fsync"),
            (None, false),
            "readers see the committed snapshot, not a half-applied transition"
        );
        let _ = std::fs::remove_dir_all(&dir);
    }
}
