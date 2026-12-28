//! Room-scoped dense `u32` short ids.
//!
//! This is the generic substrate for graph workloads that need compact integer
//! ids (auth-chain closure bitmaps, relation walks). It knows nothing about
//! Matrix: a *scope* (one collection, e.g. a room) maps opaque key bytes to
//! sequentially allocated `u32` ids. Adjacency is not stored here; it lives in
//! the CSR store (see [`crate::csr`]) keyed by these ids.
//!
//! Records, all in one collection so a scope purges with one
//! `delete_collection`:
//!
//! - **counter** (`SIDC`): the next id to allocate;
//! - **forward** (`SIDF`): `hash(key) -> id + key bytes`. The node id is a
//!   truncated hash, so the stored key is compared on every hit and a mismatch
//!   is reported as a collision, never silently used;
//! - **reverse** (`SIDR`): `id -> key bytes`.
//!
//! Allocation commits in one [`DatabaseTransaction`] guarded by the engine's
//! per-record compare-and-swap (the counter and every forward record that was
//! absent). A lost race surfaces as `StorageError::StaleRead` and the
//! operation re-reads and retries, finding the winner's state. There is no
//! partial state to repair: counter, forward and reverse records publish
//! together or not at all.
//!
//! Ids start at 1 and never wrap; exhausting `u32` is a checked error. The
//! CAS is atomic within the single writer process, through the transaction layer
//! in [`crate::database`].

use std::collections::HashMap;

use bytes::Bytes;

use crate::database::{Database, DatabaseTransaction};
use crate::layout::DatabaseLayout;
use crate::layout::ShardType;
use crate::packfile::storage::PackfileStorage;
use crate::storage::{DigestAlgorithm, NodeData, NodeId, StorageError};
use std::sync::Arc;

/// Wire version shared by every short-id record. Version 2 intentionally
/// rejects the pre-CSR format, whose `SIDE` adjacency records are no longer
/// read or migrated.
pub const SHORT_ID_FORMAT_VERSION: u8 = 2;
/// Largest id that may be allocated.
pub const SHORT_ID_MAX: u32 = u32::MAX - 1;

const COUNTER_MAGIC: [u8; 4] = *b"SIDC";
const FORWARD_MAGIC: [u8; 4] = *b"SIDF";
const REVERSE_MAGIC: [u8; 4] = *b"SIDR";

pub(crate) const COUNTER_ID: NodeId = *b"MTXD-SID-CNTR-v1";
const REVERSE_PREFIX: [u8; 8] = *b"MTXSIDR\0";

/// The forward record's flag byte. No release ever set a flag.
const FORWARD_FLAGS: u8 = 0;

/// Maximum optimistic-retry rounds before a stale read is returned.
pub(crate) const MAX_ATTEMPTS: usize = 64;

fn forward_id(key: &[u8]) -> NodeId {
    let digest = DigestAlgorithm::Blake3.digest(key);
    let mut id = [0u8; 16];
    id.copy_from_slice(&digest[..16]);
    id
}

/// A record id derived from a prefix, a short id and a discriminator.
///
/// The id is a hash, not a layout. The engine's hash index picks a record's
/// bucket from the first 8 bytes of its id and its tag from the next 4, and
/// assumes ids are uniformly distributed. An id with a constant prefix there
/// puts every such record in one bucket and gives them all one tag, which turns
/// each insert into a scan of the whole chain: ingesting a 60,000-event room took
/// about a minute that way. Hashing spreads both fields.
pub(crate) fn derived_id(prefix: [u8; 8], short_id: u32, discriminator: u16) -> NodeId {
    let mut input = [0u8; 14];
    input[..8].copy_from_slice(&prefix);
    input[8..12].copy_from_slice(&short_id.to_be_bytes());
    input[12..14].copy_from_slice(&discriminator.to_be_bytes());
    let digest = DigestAlgorithm::Blake3.digest(&input);
    let mut id = [0u8; 16];
    id.copy_from_slice(&digest[..16]);
    id
}

fn indexed_id(prefix: [u8; 8], short_id: u32) -> NodeId {
    derived_id(prefix, short_id, 0)
}

/// The id of the reverse record for `short_id`, exposed so a test can check the
/// ids the index will see are spread.
#[cfg(test)]
pub(crate) fn reverse_record_id_for_test(short_id: u32) -> NodeId {
    indexed_id(REVERSE_PREFIX, short_id)
}

pub(crate) fn header(magic: [u8; 4]) -> Vec<u8> {
    let mut out = Vec::with_capacity(16);
    out.extend_from_slice(&magic);
    out.push(SHORT_ID_FORMAT_VERSION);
    out
}

pub(crate) fn check_header<'a>(
    bytes: &'a [u8],
    magic: [u8; 4],
    what: &str,
) -> Result<&'a [u8], StorageError> {
    if bytes.len() < 5 || bytes[..4] != magic || bytes[4] != SHORT_ID_FORMAT_VERSION {
        return Err(StorageError::Corrupt(format!("short-id {what} header")));
    }
    Ok(&bytes[5..])
}

pub(crate) fn read_u32(bytes: &[u8], what: &str) -> Result<u32, StorageError> {
    <[u8; 4]>::try_from(bytes)
        .map(u32::from_be_bytes)
        .map_err(|_| StorageError::Corrupt(format!("short-id {what} length")))
}

/// The four counter fields after the next id. They belonged to an owner log that
/// no release wrote to, so every stored counter holds these values.
const COUNTER_RESERVED: [u32; 4] = [1, 0, 1, 0];

/// The first short id of a scope.
const FIRST_ID: u32 = 1;

pub(crate) fn encode_counter(next_id: u32) -> Vec<u8> {
    let mut out = header(COUNTER_MAGIC);
    out.extend_from_slice(&next_id.to_be_bytes());
    for value in COUNTER_RESERVED {
        out.extend_from_slice(&value.to_be_bytes());
    }
    out
}

fn decode_counter(bytes: &[u8]) -> Result<u32, StorageError> {
    let body = check_header(bytes, COUNTER_MAGIC, "counter")?;
    if body.len() != 20 {
        return Err(StorageError::Corrupt("short-id counter length".to_owned()));
    }
    let next_id = read_u32(&body[..4], "counter")?;
    // Ids start at 1, so a counter naming 0 would allocate a number the scope
    // never hands out and `verify` never visits.
    if next_id == 0 {
        return Err(StorageError::Corrupt(
            "short-id counter names a zero id".to_owned(),
        ));
    }
    if !body[4..]
        .as_chunks::<4>()
        .0
        .iter()
        .copied()
        .eq(COUNTER_RESERVED.map(u32::to_be_bytes))
    {
        return Err(StorageError::Corrupt(
            "short-id counter reserved fields".to_owned(),
        ));
    }
    Ok(next_id)
}

fn encode_forward(short_id: u32, key: &[u8]) -> Vec<u8> {
    let mut out = header(FORWARD_MAGIC);
    out.push(FORWARD_FLAGS);
    out.extend_from_slice(&short_id.to_be_bytes());
    out.extend_from_slice(key);
    out
}

/// A decoded forward record.
struct Forward<'a> {
    short_id: u32,
    key: &'a [u8],
}

fn decode_forward(bytes: &[u8]) -> Result<Forward<'_>, StorageError> {
    let body = check_header(bytes, FORWARD_MAGIC, "forward")?;
    if body.len() < 5 || body[0] != FORWARD_FLAGS {
        return Err(StorageError::Corrupt("short-id forward length".to_owned()));
    }
    Ok(Forward {
        short_id: read_u32(&body[1..5], "forward")?,
        key: &body[5..],
    })
}

fn encode_reverse(key: &[u8]) -> Vec<u8> {
    let mut out = header(REVERSE_MAGIC);
    out.extend_from_slice(key);
    out
}

/// Result of [`ShortIdIndex::verify`].
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ShortIdVerifyReport {
    /// Ids below the counter that have a reverse record.
    pub ids_checked: u32,
    /// Human-readable invariant violations; empty means consistent.
    pub problems: Vec<String>,
}

impl ShortIdVerifyReport {
    /// Whether every invariant held.
    #[must_use]
    pub fn is_consistent(&self) -> bool {
        self.problems.is_empty()
    }
}

/// A source of committed point reads: the part of a database that graph
/// lookups ([`ShortIdIndex::lookup`], [`ShortIdIndex::resolve`] and the CSR
/// readers built on them) need.
///
/// [`Database`] implements it for the writer. [`ReadOnlyGraph`] implements it
/// for a process that opened the pools read-only and holds no `Database`.
pub trait GraphReader {
    /// The database layout, which locates the graph stores.
    fn layout(&self) -> &DatabaseLayout;

    /// Committed records `ids` of `collection` in `pool`; `None` for a miss.
    ///
    /// # Errors
    /// Returns an error on a read failure.
    fn read_nodes(
        &self,
        pool: ShardType,
        collection: &[u8; 16],
        ids: &[NodeId],
    ) -> Result<Vec<Option<NodeData>>, StorageError>;
}

impl GraphReader for Database {
    fn layout(&self) -> &DatabaseLayout {
        Database::layout(self)
    }

    fn read_nodes(
        &self,
        pool: ShardType,
        collection: &[u8; 16],
        ids: &[NodeId],
    ) -> Result<Vec<Option<NodeData>>, StorageError> {
        let txn = self.begin_transaction();
        txn.get(pool, collection, ids)
    }
}

/// Read-only graph access over pools opened with `open_read_only`.
///
/// Reads overlay the writer's committed journal groups
/// (`PackfileStorage::get_read_committed`), so a reader sees what the writer
/// has committed without holding the writer lock.
pub struct ReadOnlyGraph {
    layout: DatabaseLayout,
    pools: [Arc<PackfileStorage>; ShardType::ALL.len()],
}

impl ReadOnlyGraph {
    /// Wrap a read-only layout and its pools, indexed by [`ShardType::index`].
    #[must_use]
    pub fn new(
        layout: DatabaseLayout,
        pools: [Arc<PackfileStorage>; ShardType::ALL.len()],
    ) -> Self {
        Self { layout, pools }
    }
}

impl GraphReader for ReadOnlyGraph {
    fn layout(&self) -> &DatabaseLayout {
        &self.layout
    }

    fn read_nodes(
        &self,
        pool: ShardType,
        collection: &[u8; 16],
        ids: &[NodeId],
    ) -> Result<Vec<Option<NodeData>>, StorageError> {
        self.pools[pool.index()].get_read_committed(collection, ids)
    }
}

/// One short-id scope (a collection inside one pool).
#[derive(Debug, Clone, Copy)]
pub struct ShortIdIndex {
    pub(crate) pool: ShardType,
    pub(crate) collection_id: [u8; 16],
    max_id: u32,
}

impl ShortIdIndex {
    /// Address the scope stored in `collection_id` of `pool`.
    #[must_use]
    pub fn new(pool: ShardType, collection_id: [u8; 16]) -> Self {
        Self {
            pool,
            collection_id,
            max_id: SHORT_ID_MAX,
        }
    }

    /// Lower the largest id this scope may allocate (at most [`SHORT_ID_MAX`]),
    /// for consumers whose ids must fit a narrower type. Reaching it is a hard
    /// error inside the allocation transaction, so nothing is published.
    #[must_use]
    pub fn with_max_id(mut self, max_id: u32) -> Self {
        self.max_id = max_id.min(SHORT_ID_MAX);
        self
    }

    /// The pool and collection this scope addresses.
    #[must_use]
    pub const fn scope(&self) -> (ShardType, [u8; 16]) {
        (self.pool, self.collection_id)
    }

    /// The next id this scope will allocate; ids `1..next` are assigned.
    ///
    /// # Errors
    /// Returns an error on a read failure or a corrupt counter.
    pub fn counter<R: GraphReader + ?Sized>(&self, db: &R) -> Result<u32, StorageError> {
        let records = db.read_nodes(self.pool, &self.collection_id, &[COUNTER_ID])?;
        match records.into_iter().next().flatten() {
            Some(record) => decode_counter(&record.bytes),
            None => Ok(FIRST_ID),
        }
    }

    /// The next id and the counter record's version.
    fn read_counter(&self, txn: &DatabaseTransaction<'_>) -> Result<(u32, u64), StorageError> {
        let (records, tokens) =
            txn.get_with_record_versions(self.pool, &self.collection_id, &[COUNTER_ID])?;
        match records.into_iter().next().flatten() {
            Some(record) => Ok((decode_counter(&record.bytes)?, tokens[0])),
            None => Ok((FIRST_ID, tokens[0])),
        }
    }

    /// Look up or allocate the short id of every key, in order.
    ///
    /// # Errors
    /// Returns an error on a hash collision between different keys, on
    /// corruption, when the `u32` id space is exhausted, or when the retry
    /// budget is spent on a contended counter.
    pub fn get_or_create(&self, db: &Database, keys: &[&[u8]]) -> Result<Vec<u32>, StorageError> {
        if keys.is_empty() {
            return Ok(Vec::new());
        }
        self.write_with_retry(db, keys)
    }

    /// The short id of `key` if it has one; never allocates.
    ///
    /// # Errors
    /// Returns an error on a read failure, a corrupt record, or a hash collision
    /// with a different key.
    pub fn lookup<R: GraphReader + ?Sized>(
        &self,
        db: &R,
        key: &[u8],
    ) -> Result<Option<u32>, StorageError> {
        Ok(self.lookup_batch(db, &[key])?.pop().flatten())
    }

    /// [`Self::lookup`] for several keys in one read, in order.
    ///
    /// # Errors
    /// As [`Self::lookup`].
    pub fn lookup_batch<R: GraphReader + ?Sized>(
        &self,
        db: &R,
        keys: &[&[u8]],
    ) -> Result<Vec<Option<u32>>, StorageError> {
        let ids: Vec<NodeId> = keys.iter().map(|key| forward_id(key)).collect();
        db.read_nodes(self.pool, &self.collection_id, &ids)?
            .into_iter()
            .zip(keys)
            .map(|(record, key)| {
                let Some(record) = record else {
                    return Ok(None);
                };
                let forward = decode_forward(&record.bytes)?;
                if forward.key == *key {
                    Ok(Some(forward.short_id))
                } else {
                    Err(StorageError::Collision(
                        "short-id key hash collision between different keys".to_owned(),
                    ))
                }
            })
            .collect()
    }

    /// Resolve short ids back to their key bytes; `None` for an unknown id.
    ///
    /// # Errors
    /// Returns an error on a read failure or a corrupt record.
    pub fn resolve<R: GraphReader + ?Sized>(
        &self,
        db: &R,
        short_ids: &[u32],
    ) -> Result<Vec<Option<Vec<u8>>>, StorageError> {
        let ids: Vec<NodeId> = short_ids
            .iter()
            .map(|id| indexed_id(REVERSE_PREFIX, *id))
            .collect();
        let records = db.read_nodes(self.pool, &self.collection_id, &ids)?;
        records
            .into_iter()
            .map(|record| {
                record
                    .map(|data| {
                        check_header(&data.bytes, REVERSE_MAGIC, "reverse").map(<[u8]>::to_vec)
                    })
                    .transpose()
            })
            .collect()
    }

    /// Overwrite the counter so tests can exercise the allocation ceiling.
    #[cfg(test)]
    pub(crate) fn set_counter_for_test(
        &self,
        db: &Database,
        next: u32,
    ) -> Result<(), StorageError> {
        let txn = db.begin_transaction();
        txn.put(
            self.pool,
            self.collection_id,
            COUNTER_ID,
            &NodeData::new(Bytes::from(encode_counter(next))),
        )?;
        txn.commit()
    }

    /// Remove the scope's counter and id mappings in one commit.
    ///
    /// Adjacency is stored separately; callers that own the graph must also
    /// tombstone its rows with `CsrAdjacency::purge_graph`.
    ///
    /// # Errors
    /// Returns an error if the delete cannot be staged or committed.
    pub fn purge(&self, db: &Database) -> Result<(), StorageError> {
        let txn = db.begin_transaction();
        self.stage_purge(&txn)?;
        txn.commit()
    }

    /// Stage removal of this index's counter and id mappings into `txn`. CSR adjacency rows are tombstoned separately by
    /// `CsrAdjacency::purge_graph`.
    ///
    /// # Errors
    /// Returns an error if the delete cannot be staged.
    pub fn stage_purge(&self, txn: &DatabaseTransaction<'_>) -> Result<(), StorageError> {
        txn.delete_collection(self.pool, self.collection_id)?;
        Ok(())
    }

    /// Check the scope's invariants: every id below the counter has a reverse
    /// record whose key maps forward to the same id.
    ///
    /// # Errors
    /// Returns an error only if a record cannot be read; invariant violations
    /// are reported in the returned report.
    pub fn verify(&self, db: &Database) -> Result<ShortIdVerifyReport, StorageError> {
        // A transaction reads the live store, not a snapshot, so a writer
        // committing mid-pass can make a healthy store look inconsistent.
        // Every write moves the counter record, so a pass is trusted only if the
        // counter's version is unchanged when it ends.
        for _ in 0..MAX_ATTEMPTS {
            let txn = db.begin_transaction();
            let (_, before) = self.read_counter(&txn)?;
            let report = self.verify_pass(&txn)?;
            let (_, after) = self.read_counter(&txn)?;
            if before == after {
                return Ok(report);
            }
        }
        Err(StorageError::Internal(
            "short-id verify: store changed on every pass".to_owned(),
        ))
    }

    fn verify_pass(
        &self,
        txn: &DatabaseTransaction<'_>,
    ) -> Result<ShortIdVerifyReport, StorageError> {
        let (next, _) = self.read_counter(txn)?;
        let mut report = ShortIdVerifyReport::default();
        let get = |id: NodeId| -> Result<Option<NodeData>, StorageError> {
            let records = txn.get(self.pool, &self.collection_id, &[id])?;
            Ok(records.into_iter().next().flatten())
        };
        for short_id in FIRST_ID..next {
            let Some(reverse) = get(indexed_id(REVERSE_PREFIX, short_id))? else {
                report
                    .problems
                    .push(format!("id {short_id} below counter has no reverse record"));
                continue;
            };
            report.ids_checked = report.ids_checked.saturating_add(1);
            let key = check_header(&reverse.bytes, REVERSE_MAGIC, "reverse")?;
            match get(forward_id(key))? {
                Some(forward) => {
                    let stored = decode_forward(&forward.bytes)?;
                    if stored.short_id != short_id || stored.key != key {
                        report.problems.push(format!(
                            "id {short_id}: forward record disagrees (id {})",
                            stored.short_id
                        ));
                    }
                }
                None => report
                    .problems
                    .push(format!("id {short_id}: reverse has no forward record")),
            }
        }
        Ok(report)
    }

    /// Allocate every key in one transaction, retrying a stale read.
    fn write_with_retry(&self, db: &Database, keys: &[&[u8]]) -> Result<Vec<u32>, StorageError> {
        let mut last = None;
        for _ in 0..MAX_ATTEMPTS {
            let txn = db.begin_transaction();
            match self.attempt(&txn, keys) {
                Ok((ids, false)) => return Ok(ids),
                Ok((ids, true)) => match txn.commit() {
                    Ok(()) => return Ok(ids),
                    Err(error) if error.is_stale_read() => last = Some(error),
                    Err(error) => return Err(error),
                },
                Err(error)
                    if error.is_stale_read() || matches!(error, StorageError::WouldBlock(_)) =>
                {
                    last = Some(error);
                }
                Err(error) => return Err(error),
            }
        }
        Err(last.unwrap_or_else(|| StorageError::Internal("short-id retry budget".to_owned())))
    }

    /// Resolve every key to an id, allocating for keys absent from the store.
    fn allocate(
        &self,
        txn: &DatabaseTransaction<'_>,
        keys: &[&[u8]],
    ) -> Result<Allocation, StorageError> {
        // Read the counter and every forward record together, and make the
        // commit depend on all of them.
        let mut read_ids: Vec<NodeId> = Vec::with_capacity(keys.len().saturating_add(1));
        read_ids.push(COUNTER_ID);
        read_ids.extend(keys.iter().map(|key| forward_id(key)));
        let records = txn.get_for_update(self.pool, &self.collection_id, &read_ids)?;
        let next_id = match &records[0] {
            Some(record) => decode_counter(&record.bytes)?,
            None => FIRST_ID,
        };
        let mut allocation = Allocation {
            ids: Vec::with_capacity(keys.len()),
            staged: Vec::new(),
            next_id,
        };
        let mut seen: HashMap<&[u8], u32> = HashMap::new();
        for (index, key) in keys.iter().enumerate() {
            let slot = index.saturating_add(1);
            if let Some(record) = &records[slot] {
                let forward = decode_forward(&record.bytes)?;
                if forward.key != *key {
                    return Err(StorageError::Collision(
                        "short-id key hash collision between different keys".to_owned(),
                    ));
                }
                allocation.ids.push(forward.short_id);
            } else if let Some(short_id) = seen.get(key) {
                allocation.ids.push(*short_id);
            } else {
                if allocation.next_id > self.max_id {
                    return Err(StorageError::Exhausted(
                        "short-id space exhausted for this scope".to_owned(),
                    ));
                }
                let short_id = allocation.next_id;
                allocation.next_id = short_id.saturating_add(1);
                seen.insert(key, short_id);
                allocation.ids.push(short_id);
                allocation
                    .staged
                    .push((forward_id(key), encode_forward(short_id, key)));
                allocation
                    .staged
                    .push((indexed_id(REVERSE_PREFIX, short_id), encode_reverse(key)));
            }
        }
        Ok(allocation)
    }

    /// Stage the counter bump and every record.
    fn stage_allocation(
        &self,
        txn: &DatabaseTransaction<'_>,
        allocation: Allocation,
    ) -> Result<(), StorageError> {
        txn.put(
            self.pool,
            self.collection_id,
            COUNTER_ID,
            &NodeData::new(Bytes::from(encode_counter(allocation.next_id))),
        )?;
        for (id, payload) in allocation.staged {
            txn.put(
                self.pool,
                self.collection_id,
                id,
                &NodeData::new(Bytes::from(payload)),
            )?;
        }
        Ok(())
    }

    /// One attempt: allocate every key, then stage the counter and records.
    /// Returns the ids and whether anything needs committing.
    fn attempt(
        &self,
        txn: &DatabaseTransaction<'_>,
        keys: &[&[u8]],
    ) -> Result<(Vec<u32>, bool), StorageError> {
        let allocation = self.allocate(txn, keys)?;
        let ids = allocation.ids.clone();
        if allocation.staged.is_empty() {
            return Ok((ids, false));
        }
        self.stage_allocation(txn, allocation)?;
        Ok((ids, true))
    }
}

struct Allocation {
    /// Short id of each input key, in order.
    ids: Vec<u32>,
    /// Forward and reverse records to write, by record id.
    staged: Vec<(NodeId, Vec<u8>)>,
    /// The next id to allocate after this attempt.
    next_id: u32,
}

#[cfg(test)]
mod counter_tests {
    use super::*;

    #[test]
    fn only_a_counter_as_every_release_wrote_it_decodes() {
        // The stored bytes are a format: magic, version, next id, reserved.
        let valid = encode_counter(7);
        assert_eq!(
            valid,
            [
                b"SIDC".as_slice(),
                &[2],
                &7_u32.to_be_bytes(),
                &1_u32.to_be_bytes(),
                &0_u32.to_be_bytes(),
                &1_u32.to_be_bytes(),
                &0_u32.to_be_bytes(),
            ]
            .concat()
        );
        assert_eq!(decode_counter(&valid).unwrap(), 7);
        let is_corrupt =
            |bytes: &[u8]| matches!(decode_counter(bytes), Err(StorageError::Corrupt(_)));
        assert!(is_corrupt(&encode_counter(0)));
        for reserved in [12, 16, 20, 24] {
            let mut broken = valid.clone();
            broken[reserved] ^= 2;
            assert!(is_corrupt(&broken), "byte {reserved}");
        }
    }

    #[test]
    fn a_forward_record_with_a_flag_set_is_corrupt() {
        let mut record = encode_forward(3, b"key");
        assert_eq!(decode_forward(&record).unwrap().short_id, 3);
        record[5] = 1;
        assert!(matches!(
            decode_forward(&record),
            Err(StorageError::Corrupt(_))
        ));
    }
}
