//! Consistent collection scans over pinned packfiles and the journal overlay.
//!
//! These are the multi-shard read paths used by point lookups, collection
//! iteration, and the shard-compaction preflight.

use std::collections::BTreeSet;

use super::read_journal::ReadJournal;
use super::runs::RunBinding;
#[cfg(test)]
use super::TestScannedRecord;
use super::{
    packfile, Arc, CollectionGeneration, CollectionScan, HashMap, HashSet, MutexGuard, NodeData,
    NodeId, PackfileStorage, ScanWork, ScannedRepackShard, Shard, StorageError,
};

/// Overlay puts, removed ids, and whether the collection was deleted.
pub(super) type ScanOverlay = (HashMap<NodeId, NodeData>, HashSet<NodeId>, bool);

impl PackfileStorage {
    /// Stream every live record of one collection from a single consistent
    /// snapshot.
    ///
    /// The scan captures a generation and pack-file lengths, resolving keys
    /// found within those lengths through the generation's index. Candidate
    /// locators and open shard handles are retained for lazy payload reads, so
    /// a concurrent repack may retire those shards while they remain readable.
    ///
    /// When a read-committed journal overlay is installed, its committed puts
    /// are merged in and win over the durable index (matching
    /// `get_read_committed`), and a collection delete the durable index does not
    /// yet reflect suppresses durable records entirely, so a live multi-reader
    /// store is scanned completely.
    ///
    /// The pack scan covers the captured file lengths without flushing or
    /// syncing them. Writes still buffered in this process are excluded unless
    /// supplied by the journal overlay; file-visible bytes need not be fsynced.
    /// Records are yielded as `(NodeId, NodeData)` with no guaranteed ordering.
    ///
    /// A run-backed collection is read from its runs, unflushed writes
    /// included, under the same overlay rules. Its records are all collected
    /// before this returns.
    ///
    /// # Errors
    /// Propagates run, pack metadata-scan and journal-refresh errors, including
    /// [`StorageError::Io`] with `WouldBlock` when a read-journal reload must
    /// be retried. Payload-read errors are yielded by the returned iterator.
    pub fn scan_collection(
        &self,
        collection_id: &[u8; 16],
    ) -> Result<CollectionScan<'_>, StorageError> {
        // Puts update a non-mmap index in place without replacing its
        // generation. Serialize snapshot construction with those updates so
        // every locator we resolve belongs to the captured pack-length
        // boundary. Shard handles are opened before the guard is released;
        // the full metadata scan and lazy payload reads do not block later puts.
        let put_lock = self.put_mutex(collection_id);
        let mut put_guard = Some(put_lock.lock());
        if let Some(binding) = self.run_binding(collection_id) {
            return self.scan_run_locked(collection_id, &binding);
        }
        self.scan_collection_locked(collection_id, &mut put_guard)
    }

    /// Scan several collections, walking each packfile's frames once.
    ///
    /// [`Self::scan_collection`] walks every frame of the pool, so calling it for
    /// each of a pool's collections repeats that walk once per collection. The
    /// scans are returned sorted by collection id, one per distinct id, and see
    /// one common pack boundary.
    ///
    /// # Errors
    /// As [`Self::scan_collection`].
    pub fn scan_collections(
        &self,
        collection_ids: &[[u8; 16]],
    ) -> Result<Vec<([u8; 16], CollectionScan<'_>)>, StorageError> {
        let ids: BTreeSet<[u8; 16]> = collection_ids.iter().copied().collect();
        // Run-backed, unindexed and deleted collections do not read frames
        // through an index, so they take the single-collection path.
        let mut separate = Vec::new();
        let mut captured = Vec::new();
        // Lock in sorted order, as every multi-collection operation does.
        let put_locks: Vec<_> = ids.iter().map(|id| (*id, self.put_mutex(id))).collect();
        let mut put_guards = Vec::with_capacity(put_locks.len());
        for (id, lock) in &put_locks {
            let guard = lock.lock();
            if self.run_binding(id).is_some() {
                separate.push(*id);
                continue;
            }
            let overlay = self.scan_overlay(id, 0)?;
            match self.captured_generation(id) {
                Some(generation) if !overlay.2 => {
                    captured.push((*id, generation, overlay));
                    put_guards.push(guard);
                }
                _ => separate.push(*id),
            }
        }
        let shards = self.shards.all_shards();
        let scanners = if captured.is_empty() {
            Vec::new()
        } else {
            Self::open_collection_scan_shards(&shards)?
        };
        drop(put_guards);

        let mut keys: HashMap<[u8; 16], (Vec<NodeId>, HashSet<NodeId>)> = captured
            .iter()
            .map(|(id, _, _)| (*id, <(Vec<NodeId>, HashSet<NodeId>)>::default()))
            .collect();
        for (end, scanner) in scanners {
            for entry in scanner {
                let (collection, node, offset) = entry?;
                if offset >= end {
                    break;
                }
                if let Some((order, seen)) = keys.get_mut(&collection) {
                    if seen.insert(node) {
                        order.push(node);
                    }
                }
            }
        }

        let mut scans = Vec::with_capacity(ids.len());
        for (id, generation, (puts, removes, _)) in captured {
            let (order, _) = keys.remove(&id).unwrap_or_default();
            let mut pinned = HashMap::new();
            let mut work = Vec::new();
            Self::append_collection_locator_work(
                order,
                &generation,
                &puts,
                &removes,
                &shards,
                &mut pinned,
                &mut work,
            );
            work.extend(
                puts.into_iter()
                    .map(|(node, data)| ScanWork::Data(node, data)),
            );
            scans.push((
                id,
                CollectionScan {
                    store: self,
                    pinned,
                    pending: work.into_iter(),
                },
            ));
        }
        for id in separate {
            scans.push((id, self.scan_collection(&id)?));
        }
        scans.sort_unstable_by_key(|(id, _)| *id);
        Ok(scans)
    }

    /// The collection's index as it is now. A non-mmap index is updated in place
    /// by puts, so it is copied; the caller holds the collection's put mutex.
    fn captured_generation(&self, collection_id: &[u8; 16]) -> Option<Arc<CollectionGeneration>> {
        self.generation(collection_id).map(|guard| {
            let generation = Arc::clone(&*guard);
            if generation.index.is_mmap_backed() {
                generation
            } else {
                Arc::new(CollectionGeneration {
                    index: generation.index.clone(),
                    cache: Arc::clone(&generation.cache),
                    generation: generation.generation,
                })
            }
        })
    }

    /// Scan a run-backed collection. It has no pack frames, so the runs and
    /// the overlay are the whole answer. The caller holds its put mutex.
    fn scan_run_locked(
        &self,
        collection_id: &[u8; 16],
        binding: &RunBinding,
    ) -> Result<CollectionScan<'_>, StorageError> {
        // Only overlay entries newer than the runs' coverage may
        // override them: a reader's overlay starts at its pack checkpoint,
        // which can lag the runs, so older entries there already live in the
        // runs and may precede a newer run record for the same id.
        //
        // A refresh can reload the runs, so it comes first and its guard is
        // held until both have been read. On a writer the put mutex already
        // keeps a group from reaching the runs in between.
        let guard = self.refresh_read_journal()?;
        if let Some(overlay) = guard.as_ref() {
            overlay.check_runs_complete()?;
        }
        let (durable, covered_lsn) = binding.live_entries()?;
        let (puts, removes, deleted) =
            Self::overlay_entries(guard.as_ref(), collection_id, covered_lsn);
        drop(guard);
        let mut work: Vec<ScanWork> = if deleted {
            Vec::new()
        } else {
            durable
                .into_iter()
                .filter(|(id, _)| !puts.contains_key(id) && !removes.contains(id))
                .map(|(id, value)| ScanWork::Data(id, NodeData::new(value.into())))
                .collect()
        };
        work.extend(puts.into_iter().map(|(id, data)| ScanWork::Data(id, data)));
        Ok(CollectionScan {
            store: self,
            pinned: HashMap::new(),
            pending: work.into_iter(),
        })
    }

    /// Snapshot the read-committed overlay once: committed-but-unflushed puts
    /// and removes, plus the per-collection delete boundary a reader's stale
    /// state may not yet cover.
    ///
    /// Entries at or below `above_lsn` are dropped. A read-only handle's
    /// overlay starts at its pack checkpoint, which can lag the runs, so those
    /// entries are already in the runs and must not shadow a newer run record.
    pub(super) fn scan_overlay(
        &self,
        collection_id: &[u8; 16],
        above_lsn: u64,
    ) -> Result<ScanOverlay, StorageError> {
        let guard = self.refresh_read_journal()?;
        Ok(Self::overlay_entries(
            guard.as_ref(),
            collection_id,
            above_lsn,
        ))
    }

    /// One collection's entries above `above_lsn` in an already refreshed
    /// overlay.
    fn overlay_entries(
        overlay: Option<&ReadJournal>,
        collection_id: &[u8; 16],
        above_lsn: u64,
    ) -> ScanOverlay {
        match overlay {
            Some(journal) => {
                let deleted = journal
                    .delete_lsn
                    .get(collection_id)
                    .is_some_and(|lsn| *lsn > above_lsn);
                let puts: HashMap<NodeId, NodeData> = journal
                    .puts
                    .get(collection_id)
                    .map(|committed| {
                        committed
                            .iter()
                            .filter(|(_, (_, lsn))| *lsn > above_lsn)
                            .map(|(id, (payload, _))| (*id, NodeData::new(payload.clone())))
                            .collect()
                    })
                    .unwrap_or_default();
                let removes: HashSet<NodeId> = journal
                    .removes
                    .get(collection_id)
                    .map(|entries| {
                        entries
                            .iter()
                            .filter(|(_, lsn)| **lsn > above_lsn)
                            .map(|(id, _)| *id)
                            .collect()
                    })
                    .unwrap_or_default();
                (puts, removes, deleted)
            }
            None => (HashMap::new(), HashSet::new(), false),
        }
    }

    /// Build the pinned scan while the caller's collection put mutex remains
    /// held. The shared scan helper releases it after opening the snapshot's
    /// shard handles.
    fn scan_collection_locked(
        &self,
        collection_id: &[u8; 16],
        put_guard: &mut Option<MutexGuard<'_, ()>>,
    ) -> Result<CollectionScan<'_>, StorageError> {
        // A pack-backed collection has no run coverage to clamp against; the
        // overlay's own checkpoint pruning is the only bound.
        let (overlay_puts, overlay_removes, overlay_deletes) =
            self.scan_overlay(collection_id, 0)?;

        self.scan_collection_with_overlay(
            collection_id,
            &overlay_puts,
            &overlay_removes,
            overlay_deletes,
            put_guard,
        )
    }

    /// Build lazy scan work, letting `overlay_puts` replace pack values.
    ///
    /// `overlay_deletes` suppresses all pack records for this collection. The
    /// caller holds its put mutex in `put_guard`; this releases the guard after
    /// capturing the generation, file lengths, and open handles. Pack-open and
    /// metadata-scan errors propagate.
    fn scan_collection_with_overlay(
        &self,
        collection_id: &[u8; 16],
        overlay_puts: &HashMap<NodeId, NodeData>,
        overlay_removes: &HashSet<NodeId>,
        overlay_deletes: bool,
        put_guard: &mut Option<MutexGuard<'_, ()>>,
    ) -> Result<CollectionScan<'_>, StorageError> {
        // ArcSwap keeps the generation itself stable, but its index may not be.
        // Capture it while the put lock is held so locator resolution after the
        // unlock still uses this boundary.
        let generation = self.captured_generation(collection_id);
        let shards = self.shards.all_shards();

        // A delete visible only in the overlay means the reader's durable
        // index may still hold pre-delete records, so it cannot be trusted
        // for this collection; the overlay puts are the whole answer.
        let omitted = generation.is_none() && self.omits_collection_index(collection_id);
        let durable_deleted =
            overlay_deletes || (omitted && self.is_deleted_collection(collection_id));
        let scanners = if !durable_deleted && generation.is_some() {
            Self::open_collection_scan_shards(&shards)?
        } else {
            Vec::new()
        };
        // A derived-run collection has no index; capture frame scans with the
        // same boundary as an indexed scan so a concurrent append cannot leak
        // into this snapshot.
        let mut omitted_scanners = Vec::new();
        if !durable_deleted && omitted {
            let floor = self.collection_generation_floor(collection_id);
            for (slot, shard) in &shards {
                if floor.is_some_and(|floor| shard.creation_seq < floor) {
                    continue;
                }
                let file = shard.open_data_file()?;
                let end = shard.file_len();
                let scanner = packfile::scan_packfile_iter_from_file(file, false)?;
                omitted_scanners.push((*slot, shard.creation_seq, end, scanner));
            }
        }

        // The generation, file lengths, and open file handles now pin the
        // snapshot boundary. Releasing the collection lock here lets writers
        // proceed while the metadata scan walks every shard; retained handles
        // remain readable if repack unlinks a shard.
        drop(put_guard.take());

        let keys = Self::scan_collection_keys(scanners, collection_id)?;
        let mut pinned = HashMap::new();
        let mut work = Vec::new();
        if let Some(generation) = generation.as_deref() {
            Self::append_collection_locator_work(
                keys,
                generation,
                overlay_puts,
                overlay_removes,
                &shards,
                &mut pinned,
                &mut work,
            );
        } else if omitted {
            // Latest physical frame per key, honoring the generation fence.
            // Slot numbers are only meaningful against this captured shard
            // list, which the scan keeps pinned below.
            let mut latest: HashMap<NodeId, (u32, u64, u16, bool)> = HashMap::new();
            for (slot, creation_seq, end, mut scanner) in omitted_scanners {
                while let Some(entry) = scanner.next_with_removal() {
                    let entry = entry?;
                    if entry.offset >= end {
                        break;
                    }
                    if entry.collection_id != *collection_id {
                        continue;
                    }
                    let position = (creation_seq, entry.offset);
                    let replace = latest
                        .get(&entry.hash)
                        .is_none_or(|(seq, offset, _, _)| position >= (*seq, *offset));
                    if replace {
                        latest.insert(
                            entry.hash,
                            (creation_seq, entry.offset, slot, entry.removed),
                        );
                    }
                }
            }
            let shard_by_slot: HashMap<u16, Arc<Shard>> = shards
                .iter()
                .map(|(slot, shard)| (*slot, Arc::clone(shard)))
                .collect();
            let mut ids: Vec<_> = latest.into_iter().collect();
            ids.sort_unstable_by_key(|(id, _)| *id);
            for (id, (_, offset, slot, removed)) in ids {
                if removed || overlay_puts.contains_key(&id) || overlay_removes.contains(&id) {
                    continue;
                }
                if let Some(shard) = shard_by_slot.get(&slot) {
                    pinned.entry(slot).or_insert_with(|| Arc::clone(shard));
                }
                work.push(ScanWork::Locators(id, vec![(slot, offset)]));
            }
        }

        // Durable keys shadowed by the overlay were skipped above, so each
        // overlay put is appended once.
        work.extend(
            overlay_puts
                .iter()
                .map(|(id, data)| ScanWork::Data(*id, data.clone())),
        );

        Ok(CollectionScan {
            store: self,
            pinned,
            pending: work.into_iter(),
        })
    }

    /// Open metadata scanners paired with each shard's captured byte length.
    /// Open, metadata, and header-validation errors propagate.
    pub(super) fn open_collection_scan_shards(
        shards: &[(u16, Arc<Shard>)],
    ) -> Result<Vec<(u64, packfile::PackfileScanner)>, StorageError> {
        shards
            .iter()
            .map(|(_, shard)| {
                // Scan the physical file: a newly created pack may still be
                // staged until its first durability barrier publishes it.
                let file = shard.open_data_file()?;
                let end = shard.file_len();
                let scanner = packfile::scan_packfile_iter_from_file(file, false)?;
                Ok((end, scanner))
            })
            .collect()
    }

    /// Collect distinct hashes for `collection_id` before each captured byte
    /// length, in first-seen order. Scanner errors propagate.
    pub(super) fn scan_collection_keys(
        scanners: Vec<(u64, packfile::PackfileScanner)>,
        collection_id: &[u8; 16],
    ) -> Result<Vec<NodeId>, StorageError> {
        let mut keys = Vec::new();
        let mut seen = HashSet::new();
        for (end, scanner) in scanners {
            for entry in scanner {
                let (record_collection, hash, offset) = entry?;
                // The scanner streams in file order, so crossing the captured
                // length means every later entry is post-boundary.
                if offset >= end {
                    break;
                }
                if record_collection != *collection_id {
                    continue;
                }
                if seen.insert(hash) {
                    keys.push(hash);
                }
            }
        }
        Ok(keys)
    }

    /// Append indexed candidates for keys not shadowed by `overlay_puts`,
    /// pinning available shard handles. Keys without candidates are skipped.
    #[allow(
        clippy::too_many_arguments,
        reason = "one scan snapshot: collection, keys, generation, overlay, shards, and outputs"
    )]
    fn append_collection_locator_work(
        keys: Vec<NodeId>,
        generation: &CollectionGeneration,
        overlay_puts: &HashMap<NodeId, NodeData>,
        overlay_removes: &HashSet<NodeId>,
        shards: &[(u16, Arc<Shard>)],
        pinned: &mut HashMap<u16, Arc<Shard>>,
        work: &mut Vec<ScanWork>,
    ) {
        for id in keys {
            if overlay_puts.contains_key(&id) || overlay_removes.contains(&id) {
                // An overlay mutation is newer than the durable one.
                continue;
            }
            let candidates = generation.candidates(&id);
            if candidates.is_empty() {
                continue;
            }
            for &(slot, _) in &candidates {
                if let Some((_, shard)) = shards.iter().find(|(s, _)| *s == slot) {
                    pinned.entry(slot).or_insert_with(|| Arc::clone(shard));
                }
            }
            work.push(ScanWork::Locators(id, candidates));
        }
    }

    /// Materialized scan of one collection, kept for tests that assert on
    /// the raw frame list; `rebuild_index` streams instead.
    #[cfg(test)]
    pub(super) fn scan_collection_records(
        &self,
        collection_id: &[u8; 16],
    ) -> Result<Vec<TestScannedRecord>, StorageError> {
        let mut scanned = Vec::new();
        for (slot, shard) in self.shards.all_shards() {
            for entry in shard.scan_data_path(|path| {
                packfile::scan_packfile_with_removal(
                    path,
                    self.shards.checksum_policy().verifies_reads(),
                )
            })? {
                if entry.collection_id == *collection_id {
                    scanned.push((slot, entry.hash, entry.offset, shard.pack_id, entry.removed));
                }
            }
        }
        Ok(scanned)
    }

    pub(super) fn scan_collection_repack_records(
        &self,
        collection_id: &[u8; 16],
    ) -> Result<Vec<ScannedRepackShard>, StorageError> {
        let mut scanned = Vec::new();
        for (slot, shard) in self.shards.all_shards() {
            let entries = shard
                .scan_data_path(|path| {
                    packfile::scan_packfile_with_removal(
                        path,
                        self.shards.checksum_policy().verifies_reads(),
                    )
                })?
                .into_iter()
                .filter(|entry| entry.collection_id == *collection_id)
                .map(|entry| (entry.hash, entry.offset, entry.removed))
                .collect::<Vec<_>>();
            if !entries.is_empty() {
                scanned.push((slot, entries));
            }
        }
        Ok(scanned)
    }
}
