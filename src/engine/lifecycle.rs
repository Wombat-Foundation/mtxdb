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
    for entry in bytes[HEADER_LEN..body_len].chunks_exact(ENTRY_LEN) {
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

/// Atomically replace a pool's lifecycle table.
///
/// # Errors
/// Returns an I/O error if the temporary file, sync or rename fails.
pub fn write_atomic(base_dir: &Path, table: &LifecycleMap) -> Result<(), StorageError> {
    let bytes = encode(table);
    crate::shard::create_dir_all_durable(base_dir).map_err(StorageError::Io)?;
    let path = path(base_dir);
    let temp_path = path.with_extension("lifecycle.tmp");
    let result = (|| -> std::io::Result<()> {
        let mut temp = fs::File::create(&temp_path)?;
        temp.write_all(&bytes)?;
        temp.sync_data()?;
        fs::rename(&temp_path, &path)?;
        crate::shard::sync_directory(base_dir)
    })();
    result.map_err(StorageError::Io)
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
    use super::{decode, empty_bytes, encode, LifecycleEntry, LifecycleMap, LifecycleState};
    use std::path::Path;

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
}
