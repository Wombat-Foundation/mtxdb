use std::collections::{HashMap, HashSet};
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Arc;

use parking_lot::RwLock;

use crate::cache::PinnedNodes;
use crate::config::RuntimeConfig;
use crate::packfile::{self, PackId};
use crate::shard::ShardPool;
use crate::storage::StorageError;

use super::{
    pack_backing, persisted_collection_order, CheckpointReject, CollectionScanOutput,
    DeltaLogState, IndexTables, OpenPath, OpenTimings, OperationTimings, PackfileStorage,
    ReadPlanPolicy, ReloadMode, RunCollectionConfig, ScanInsertConfig, StreamingOpenScan,
    SyncDiagnostics, SyncTotals, DEFAULT_DELTA_FSYNC_BUDGET_BYTES, DEFAULT_PACK_FSYNC_BUDGET_BYTES,
};

/// How a handle uses the pool directory.
#[derive(Debug, Clone, PartialEq, Eq)]
enum Access {
    Write,
    ReadOnly,
    ReadCommitted {
        wal: PathBuf,
        pool: crate::layout::ShardType,
    },
}

/// Settings for [`PackfileStorage::open_with`]. The default is a writer with
/// the default [`RuntimeConfig`].
///
/// ```no_run
/// use mtxdb::{OpenOptions, PackfileStorage, ShardType};
///
/// let worker = PackfileStorage::open_with(
///     "db/mtpl-event".into(),
///     OpenOptions::read_committed("db/wal.bin", ShardType::EventDag),
/// )?;
/// # Ok::<_, mtxdb::storage::StorageError>(())
/// ```
#[derive(Debug, Clone, PartialEq, Eq)]
#[must_use]
pub struct OpenOptions {
    access: Access,
    config: RuntimeConfig,
    checksum_policy: packfile::ChecksumPolicy,
    max_shard_bytes: Option<u64>,
    run_collection: Option<RunCollectionConfig>,
    lifecycle_override: Option<crate::lifecycle::LifecycleMap>,
}

impl Default for OpenOptions {
    fn default() -> Self {
        Self {
            access: Access::Write,
            config: RuntimeConfig::default(),
            checksum_policy: packfile::ChecksumPolicy::Full,
            max_shard_bytes: None,
            run_collection: None,
            lifecycle_override: None,
        }
    }
}

impl OpenOptions {
    /// A durable snapshot, next to a live writer or not. It never writes,
    /// repairs or creates anything, and hides what the writer has not
    /// checkpointed yet.
    pub fn read_only() -> Self {
        Self {
            access: Access::ReadOnly,
            ..Self::default()
        }
    }

    /// [`Self::read_only`], plus [`PackfileStorage::get_read_committed`], which
    /// also sees what the writer has committed to the database's shared WAL.
    ///
    /// `wal` is the database root's `wal.bin`. It holds every pool's records,
    /// so `pool` names the one in this directory.
    pub fn read_committed(wal: impl Into<PathBuf>, pool: crate::layout::ShardType) -> Self {
        Self {
            access: Access::ReadCommitted {
                wal: wal.into(),
                pool,
            },
            ..Self::default()
        }
    }

    /// Runtime settings, for example [`RuntimeConfig::from_env`].
    pub fn config(mut self, config: RuntimeConfig) -> Self {
        self.config = config;
        self
    }

    /// See [`packfile::ChecksumPolicy`] for what giving up read-time
    /// verification costs.
    pub fn checksum_policy(mut self, policy: packfile::ChecksumPolicy) -> Self {
        self.checksum_policy = policy;
        self
    }

    /// Start a new pack at this size instead of the default ceiling. At most
    /// [`crate::shard::MAX_SHARD_BYTES`]; only a writer uses it.
    pub fn max_shard_bytes(mut self, bytes: u64) -> Self {
        self.max_shard_bytes = Some(bytes);
        self
    }

    /// The collection the pool's policy keeps in sorted runs
    /// ([`crate::PoolPolicy::run_collection`]). A reader must name the same one
    /// as the writer, or the open is refused. Only [`crate::Database`] can
    /// write such a pool.
    pub fn run_collection(mut self, run: RunCollectionConfig) -> Self {
        self.run_collection = Some(run);
        self
    }

    /// Supply the collection lifecycle table explicitly instead of reading the
    /// pool's lifecycle file. Only a read-only open accepts this; used by
    /// migration for stores that predate the lifecycle file and still carry the
    /// legacy sidecars. The caller must derive this table from the matching
    /// sidecars of a stopped store: an incorrect table can expose deleted
    /// collections or records from an earlier incarnation.
    pub fn legacy_lifecycle(mut self, lifecycle: crate::lifecycle::LifecycleMap) -> Self {
        self.lifecycle_override = Some(lifecycle);
        self
    }
}

impl PackfileStorage {
    /// Open a pool as its writer, with default settings.
    ///
    /// # Errors
    /// Returns `io::Error` if the base directory cannot be created or read, or
    /// if another writer holds it.
    pub fn open(base_dir: PathBuf) -> Result<Self, std::io::Error> {
        Self::open_with(base_dir, OpenOptions::default()).map_err(Into::into)
    }

    /// Open a pool as a read-only observer, with default settings. It coexists
    /// with a live writer; see [`OpenOptions::read_only`].
    ///
    /// # Errors
    /// Returns `io::Error` if the directory can't be read or has no shards yet.
    pub fn open_read_only(base_dir: PathBuf) -> Result<Self, std::io::Error> {
        Self::open_with(base_dir, OpenOptions::read_only()).map_err(Into::into)
    }

    /// Open a pool on its own, outside a [`crate::Database`].
    ///
    /// # Errors
    /// Returns [`StorageError`] for invalid settings, if the directory cannot
    /// be opened, if another writer holds it, if the runs are missing, damaged
    /// or not the ones named, or if the WAL is unreadable or has a gap that
    /// reloading the checkpoint does not close.
    pub fn open_with(base_dir: PathBuf, options: OpenOptions) -> Result<Self, StorageError> {
        let OpenOptions {
            access,
            config,
            checksum_policy,
            max_shard_bytes,
            run_collection,
            lifecycle_override,
        } = options;
        config.validate().map_err(std::io::Error::from)?;
        let writable = access == Access::Write;
        if writable && run_collection.is_some() {
            return Err(StorageError::Io(std::io::Error::new(
                std::io::ErrorKind::Unsupported,
                "only a Database can write a pool that keeps a collection in sorted runs",
            )));
        }
        if access != Access::ReadOnly && lifecycle_override.is_some() {
            return Err(StorageError::Io(std::io::Error::new(
                std::io::ErrorKind::Unsupported,
                "only an offline read-only open can use a legacy lifecycle table",
            )));
        }
        if lifecycle_override.is_some() {
            match fs::symlink_metadata(crate::lifecycle::path(&base_dir)) {
                Ok(_) => {
                    return Err(StorageError::Io(std::io::Error::new(
                        std::io::ErrorKind::InvalidInput,
                        "a legacy lifecycle table cannot override an existing lifecycle file",
                    )));
                }
                Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
                Err(error) => return Err(StorageError::Io(error)),
            }
        }
        let store = Self::open_locked(
            base_dir,
            config.cache_capacity,
            config
                .cache_bytes
                .map(|bytes| Arc::new(crate::cache::CacheBudget::new(bytes))),
            writable,
            max_shard_bytes,
            config.compress.unwrap_or(true),
            checksum_policy,
            true,
            run_collection.iter().map(|run| run.collection_id).collect(),
            lifecycle_override,
        )?;
        store.set_stats_enabled(config.stats_enabled);
        store.set_point_random_mmap(config.point_random_mmap);
        store.set_point_random_mmap_index(config.ordered_index_point_random_mmap);
        // The runs attach before the overlay is built, so the overlay keeps
        // every log entry these runs do not cover.
        if let Some(run) = run_collection {
            store.configure_run_collection(run);
            store.attach_run_binding(super::runs::RunBinding::open_read_only(
                &store.base_dir,
                run,
            )?);
        }
        if let Access::ReadCommitted { wal, pool } = access {
            store.enable_read_journal(wal, pool)?;
        }
        Ok(store)
    }

    /// Read and validate which collections a previous session left out of its
    /// index. A checkpoint written without such a collection would otherwise
    /// make it look absent. Returns the saved set without changing it.
    fn validate_omitted_setting(
        base_dir: &Path,
        configured: &HashSet<[u8; 16]>,
    ) -> Result<HashSet<[u8; 16]>, std::io::Error> {
        let path = base_dir.join("index.omitted");
        let saved = match fs::read(&path) {
            Ok(bytes) => bytes,
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => Vec::new(),
            Err(error) => return Err(error),
        };
        let (saved_ids, remainder) = saved.as_chunks::<16>();
        let saved_set: HashSet<[u8; 16]> = saved_ids.iter().copied().collect();
        // A duplicate entry could match the configured length while hiding a
        // newly omitted collection, so compare the actual set.
        if !remainder.is_empty()
            || saved_set.len() != saved_ids.len()
            || !saved_set.is_subset(configured)
        {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                format!(
                    "{} is damaged or names a collection this open does not leave out of its index",
                    path.display()
                ),
            ));
        }
        Ok(saved_set)
    }

    /// Check the durable omission record before a caller replaces a run from
    /// packs. An in-memory open option alone is not provenance.
    pub(crate) fn persisted_omits_collection(
        base_dir: &Path,
        collection_id: &[u8; 16],
    ) -> Result<bool, std::io::Error> {
        let path = base_dir.join("index.omitted");
        let bytes = match fs::read(&path) {
            Ok(bytes) => bytes,
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(false),
            Err(error) => return Err(error),
        };
        let (ids, remainder) = bytes.as_chunks::<16>();
        let unique: HashSet<[u8; 16]> = ids.iter().copied().collect();
        if !remainder.is_empty() || unique.len() != ids.len() {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                format!("{} is damaged", path.display()),
            ));
        }
        Ok(unique.contains(collection_id))
    }

    /// Record the configured index-omitted set durably before the handle can
    /// write.
    fn write_omitted_setting(
        base_dir: &Path,
        configured: &HashSet<[u8; 16]>,
    ) -> Result<(), std::io::Error> {
        let path = base_dir.join("index.omitted");
        let mut ids: Vec<_> = configured.iter().copied().collect();
        ids.sort_unstable();
        crate::shard::create_pool_dir(base_dir)?;
        let temp = path.with_extension("omitted.tmp");
        fs::write(&temp, ids.concat())?;
        fs::OpenOptions::new().write(true).open(&temp)?.sync_all()?;
        fs::rename(&temp, &path)?;
        crate::shard::sync_directory(base_dir)
    }

    /// Require durable proof that the packs can rebuild every index-omitted
    /// collection, and create it only for a provably empty pool.
    ///
    /// `index.omitted` records configuration. This record records that a
    /// checked copy of the collection is in the packs, so a damaged run
    /// manifest cannot be read as permission to replace the only copy.
    fn require_pack_backing(
        base_dir: &Path,
        configured: &HashSet<[u8; 16]>,
        writable: bool,
        pool_empty: bool,
        pack_coverage: u64,
    ) -> Result<(), std::io::Error> {
        let path = base_dir.join("pack.backing");
        let Some(backing) = pack_backing::read(base_dir)? else {
            if configured.is_empty() {
                return Ok(());
            }
            if !writable {
                return Err(std::io::Error::new(
                    std::io::ErrorKind::InvalidData,
                    format!(
                        "{} is missing while this read-only open leaves collections out of its index",
                        path.display()
                    ),
                ));
            }
            if !pool_empty {
                return Err(std::io::Error::new(
                    std::io::ErrorKind::InvalidData,
                    format!(
                        "{} is missing and this pool already holds data; only a checked migration may make a collection pack-backed",
                        path.display()
                    ),
                ));
            }
            let mut backing = pack_backing::PackBacking::default();
            for collection_id in configured {
                // A provably empty pool has no records to lose, so the packs
                // are complete through LSN 0.
                backing.insert(*collection_id, 0);
            }
            return pack_backing::write(base_dir, &backing);
        };
        for collection_id in configured {
            let Some(proof) = backing.get(collection_id) else {
                return Err(std::io::Error::new(
                    std::io::ErrorKind::InvalidData,
                    format!(
                        "{} does not prove the packs back collection {collection_id:?}; refusing to treat its runs as derived",
                        path.display()
                    ),
                ));
            };
            if proof.converted_through_lsn > pack_coverage {
                return Err(std::io::Error::new(
                    std::io::ErrorKind::InvalidData,
                    format!(
                        "{} proves collection {collection_id:?} through {}, but packs cover only {pack_coverage}",
                        path.display(),
                        proof.converted_through_lsn
                    ),
                ));
            }
        }
        Ok(())
    }

    /// Test-only entry point for the derived-run open path.
    #[cfg(test)]
    pub(crate) fn open_with_omitted_index_collections(
        base_dir: PathBuf,
        max_shard_bytes: Option<u64>,
        omitted_index_collections: HashSet<[u8; 16]>,
    ) -> Result<Self, std::io::Error> {
        Self::open_locked(
            base_dir,
            super::DEFAULT_CACHE_CAPACITY,
            None,
            true,
            max_shard_bytes,
            true,
            packfile::ChecksumPolicy::Full,
            true,
            omitted_index_collections,
            None,
        )
    }

    /// Open a writable pool that belongs to a shared database. The database
    /// root's writer lock covers it, so the pool creates no `.mtxdb.lock`.
    pub(crate) fn open_shared_member(
        base_dir: PathBuf,
        cache_capacity: usize,
        cache_budget: Option<Arc<crate::cache::CacheBudget>>,
        max_shard_bytes: Option<u64>,
        compress: bool,
        checksum_policy: packfile::ChecksumPolicy,
        omitted_index_collections: HashSet<[u8; 16]>,
    ) -> Result<Self, std::io::Error> {
        Self::open_locked(
            base_dir,
            cache_capacity,
            cache_budget,
            true,
            max_shard_bytes,
            compress,
            checksum_policy,
            false,
            omitted_index_collections,
            None,
        )
    }

    #[allow(clippy::too_many_arguments)]
    #[allow(clippy::too_many_lines)]
    /// Open the pool with the collections in `omitted_index_collections` kept
    /// out of the in-memory index. Their packs stay authoritative, and the set
    /// is fixed for the handle's lifetime.
    pub(super) fn open_locked(
        base_dir: PathBuf,
        cache_capacity: usize,
        cache_budget: Option<Arc<crate::cache::CacheBudget>>,
        writable: bool,
        max_shard_bytes: Option<u64>,
        compress: bool,
        checksum_policy: packfile::ChecksumPolicy,
        take_writer_lock: bool,
        omitted_index_collections: HashSet<[u8; 16]>,
        lifecycle_override: Option<crate::lifecycle::LifecycleMap>,
    ) -> Result<Self, std::io::Error> {
        // A standalone writer creates its directory here. Shared members
        // create theirs with their first pack; readers never create anything.
        if writable && take_writer_lock {
            fs::create_dir_all(&base_dir)?;
        }
        let started = std::time::Instant::now();
        let mut timings = OpenTimings::default();

        let shard_open_started = std::time::Instant::now();
        let shards = if writable && !take_writer_lock {
            ShardPool::open_shared_member(
                base_dir.clone(),
                max_shard_bytes,
                compress,
                checksum_policy,
            )?
        } else if writable {
            match max_shard_bytes {
                // Custom rotation thresholds are only used by benchmarks/
                // tests today, none of which also need to disable
                // compression, so this combination just keeps the default.
                Some(max_shard_bytes) => ShardPool::open_with_policies(
                    base_dir.clone(),
                    compress,
                    checksum_policy,
                    Some(max_shard_bytes),
                )?,
                None => ShardPool::open_with_policies(
                    base_dir.clone(),
                    compress,
                    checksum_policy,
                    None,
                )?,
            }
        } else {
            ShardPool::open_read_only_with_policies(base_dir.clone(), checksum_policy)?
        };
        let shard_open_time = shard_open_started.elapsed();
        timings.shard_open = shard_open_time;
        let index_config = crate::index::IndexConfig {
            seed: shards.bucket_seed(),
            ..Default::default()
        };
        if let Some(shard_timings) = shards.open_timings() {
            timings.shard_open = shard_timings.total;
            timings.shard_discovery = shard_timings.discovery;
            timings.writer_lock = shard_timings.writer_lock;
            timings.packfile_recovery = shard_timings.packfile_recovery;
            timings.packfile_recovery_calls = shard_timings.packfile_recovery_calls;
            timings.packfile_open = shard_timings.packfile_open;
            timings.packfile_open_calls = shard_timings.packfile_open_calls;
            timings.metadata_restore = shard_timings.metadata_restore;
            timings.pool_meta_restore = shard_timings.pool_meta_restore;
            timings.persisted_stats_restore = shard_timings.persisted_stats_restore;
            timings.pool_meta_persist = shard_timings.pool_meta_persist;
            timings.metadata_unattributed = shard_timings.metadata_unattributed;
            timings.shard_open_unattributed = shard_timings.unattributed;
        }

        // Keep the persisted order before scanning. New collections are
        // appended on first physical sight in the chronological scan below.
        let metadata_started = std::time::Instant::now();
        // Seed logical insertion order before scanning. A newly written collection
        // cannot appear in the sidecar until the next flush, so append it at
        // first physical sight below. A missing or unreadable sidecar yields no order and
        // therefore uses the same first-seen fallback for every collection.
        let collection_order = persisted_collection_order(&base_dir).unwrap_or_default();

        // Collect open shard info (slot, pack_id, path, length) before the scan
        // loop so we don't hold the shards read-lock across the I/O-heavy scan.
        // The lengths feed the checkpoint fingerprint (see `index::checkpoint`).
        let open_shards: Vec<(u16, PackId, PathBuf, u64)> = shards
            .all_shards()
            .into_iter()
            .map(|(id, shard)| (id, shard.pack_id, shard.path.clone(), shard.file_len()))
            .collect();

        let saved_omitted = Self::validate_omitted_setting(&base_dir, &omitted_index_collections)?;

        // A checkpoint from the previous session's last sync lets us skip the
        // rescan and index rebuild entirely. It is only trusted when every
        // pack on disk still matches the fingerprint it was written against.
        let lifecycle_ledger = match lifecycle_override {
            Some(table) => Some(table),
            None => Self::load_lifecycle(&base_dir)?,
        };
        let mut lifecycle = lifecycle_ledger.clone().unwrap_or_default();
        // Capture the journal coverage *before* loading the index, so the bound
        // can never be newer than the index this handle builds. A writer writes
        // `journal.lsn` only after its covering checkpoint, so reading it first
        // always yields a bound <= the coverage of the checkpoint/scan below.
        let durable_state = Self::durable_index_state(&base_dir);
        let read_covered = Self::journal_lsn_with(&base_dir, durable_state.covered_lsn);
        let runs_empty = match fs::read_dir(base_dir.join("runs")) {
            Ok(mut entries) => entries.next().is_none(),
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => true,
            Err(error) => return Err(error),
        };
        let has_delta_history = match fs::read_dir(&base_dir) {
            Ok(entries) => entries.filter_map(Result::ok).any(|entry| {
                entry
                    .file_name()
                    .to_str()
                    .is_some_and(|name| name == "index.delta" || name.starts_with("index.delta."))
            }),
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => false,
            Err(error) => return Err(error),
        };
        // Only a pool that has never held this collection may be granted a
        // fresh proof. Everything else needs an explicit checked migration.
        let pool_empty = open_shards.is_empty()
            && lifecycle.is_empty()
            && read_covered == 0
            && !Self::journal_required_path(&base_dir).exists()
            && !base_dir.join("journal.lsn").exists()
            && !Self::index_versions_path(&base_dir).exists()
            && !Self::index_checkpoint_path(&base_dir).exists()
            && !base_dir.join("index.omitted").exists()
            && !base_dir.join("pack.backing").exists()
            && !base_dir.join(crate::lifecycle::FILE_NAME).exists()
            && !has_delta_history
            && runs_empty;
        // The lifecycle file is required for any initialized pool. Decide this
        // before `promote_delta_versions`, which can write. A pristine writable
        // pool whose directory already exists gets the empty file now; a lazy
        // shared pool gets it in `create_pool_dir` on its first write. An
        // initialized pool that lost the file is refused, never silently
        // treated as empty. Re-read once first, in case a writer is finishing
        // initialization concurrently.
        if lifecycle_ledger.is_none() {
            if !pool_empty {
                if let Some(table) = Self::load_lifecycle(&base_dir)? {
                    lifecycle = table;
                } else {
                    return Err(std::io::Error::new(
                        std::io::ErrorKind::InvalidData,
                        crate::lifecycle::missing_message(&Self::lifecycle_path(&base_dir)),
                    ));
                }
            } else if writable && base_dir.is_dir() {
                crate::shard::create_pool_dir(&base_dir)?;
            }
        }
        let deleted_collections = crate::lifecycle::deleted_ids(&lifecycle);
        let collection_generation_fences = crate::lifecycle::live_floors(&lifecycle);
        // Every writable open that can delete a delta log (the pack-set and
        // fingerprint gates, and the rescan below) must first make the log's
        // version table durable elsewhere. Do it once, up front, so no
        // deletion site can run ahead of it.
        if writable {
            Self::promote_delta_versions(&base_dir)?;
        }
        // Re-read durable state after the promotion: a promoted versions file
        // carries coverage the later replay and index load must see.
        let durable_state = Self::durable_index_state(&base_dir);
        let read_covered = Self::journal_lsn_with(&base_dir, durable_state.covered_lsn);
        Self::require_pack_backing(
            &base_dir,
            &omitted_index_collections,
            writable,
            pool_empty,
            read_covered,
        )?;
        if writable && saved_omitted != omitted_index_collections {
            Self::write_omitted_setting(&base_dir, &omitted_index_collections)?;
        }
        // A writable open restores collection versions from the versions file
        // or a checkpoint's logical-version section. If neither exists while
        // the WAL still claims coverage, opening would report version 0 for
        // reclaimed groups, so a conditional commit expecting 0 could pass
        // against non-empty data. Fail closed instead.
        if writable
            && read_covered > 0
            // With no pack data there is nothing whose version could be lost.
            && !open_shards.is_empty()
            && crate::index::versions::read_versions(&Self::index_versions_path(&base_dir))
                .is_none()
            && crate::index::checkpoint::read_checkpoint(&Self::index_checkpoint_path(&base_dir))
                .is_none()
        {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                format!(
                    "no readable version baseline ({} or a checkpoint) while durable WAL coverage is {read_covered}; refusing to open a writable store with an empty version baseline",
                    Self::index_versions_path(&base_dir).display()
                ),
            ));
        }
        timings.metadata_load = metadata_started.elapsed();
        let checkpoint = Self::checkpoint_scan_out(
            &base_dir,
            cache_capacity,
            cache_budget.as_ref(),
            &shards,
            &open_shards,
            &deleted_collections,
            &collection_generation_fences,
            writable,
            ReloadMode::Strict,
            index_config,
            &omitted_index_collections,
            &mut timings,
        );
        if let Some((scan_out, collection_order, delta_state, checkpoint_covered)) = checkpoint {
            timings.path = OpenPath::Checkpoint;
            let assemble_started = std::time::Instant::now();
            let store = Self::assemble(
                shards,
                scan_out,
                collection_order,
                lifecycle,
                base_dir,
                cache_capacity,
                cache_budget,
                delta_state,
                checkpoint_covered,
                read_covered,
                durable_state.fingerprint,
                omitted_index_collections,
            );
            timings.assemble = assemble_started.elapsed();
            timings.total = started.elapsed();
            *store.last_open_timings.lock() = Some(timings);
            return Ok(store);
        }
        timings.path = OpenPath::FullScan;
        let fresh_store = timings.checkpoint_reject == Some(CheckpointReject::MissingOrMalformed)
            && !Self::index_checkpoint_path(&base_dir).exists()
            && open_shards.is_empty();
        if !fresh_store {
            let reject = timings
                .checkpoint_reject
                .map_or("checkpoint unavailable", CheckpointReject::description);
            crate::diagnostics::warn!("opening {} with a full scan: {reject}", base_dir.display());
        }
        // The checkpoint/log gates rejected the persisted index state, but do
        // not sweep the delta epochs here: this open returns to the caller,
        // and a shared-WAL caller runs `enable_shared_journal` only afterwards.
        // That check reads a matching delta epoch as the pool's durable
        // collection-version baseline for history the WAL has already
        // reclaimed. Deleting it first would destroy the only bridge between
        // an old checkpoint and the reclaimed LSN and turn a recoverable open
        // into a permanent refusal, even though the epoch was valid. The
        // epoch is inert for the rescanned index; the first successful
        // checkpoint rotates a fresh one and sweeps the old epochs.

        let scan_started = std::time::Instant::now();
        let mut scan_state = StreamingOpenScan::new(collection_order, &omitted_index_collections);
        // The index must see physical versions in order so inserts naturally
        // replace older values and removal markers. The open_shards snapshot
        // remains slot ordered for fingerprinting; sort a separate list here.
        let mut scan_shards = shards.all_shards();
        scan_shards.sort_by_key(|(_, shard)| shard.creation_seq);
        for (slot, shard) in scan_shards {
            let tail_started = std::time::Instant::now();
            if writable {
                // Recovery can safely truncate only a torn final frame. The
                // visitor keeps no per-shard entry vector while preserving
                // that repair behavior. A semantic insert error stops this
                // scan immediately.
                packfile::try_recover_packfile_with::<StorageError, _>(&shard.path, |entry| {
                    scan_state.insert(
                        entry,
                        &shards,
                        slot,
                        shard.pack_id,
                        shard.creation_seq,
                        &ScanInsertConfig {
                            deleted_collections: &deleted_collections,
                            generation_fences: &collection_generation_fences,
                            index_config,
                        },
                    )
                })
                .map_err(|error| {
                    std::io::Error::other(format!(
                        "recovery scan failed for pack {}: {error}",
                        shard.path.display()
                    ))
                })?;
            } else {
                // Read-only mode must not truncate a possibly in-flight tail.
                let mut scan_error = None;
                {
                    let mut visit = |entry| {
                        if scan_error.is_none() {
                            if let Err(error) = scan_state.insert(
                                entry,
                                &shards,
                                slot,
                                shard.pack_id,
                                shard.creation_seq,
                                &ScanInsertConfig {
                                    deleted_collections: &deleted_collections,
                                    generation_fences: &collection_generation_fences,
                                    index_config,
                                },
                            ) {
                                scan_error = Some(error);
                            }
                        }
                    };
                    packfile::scan_packfile_from_with_removal_visit(
                        &shard.path,
                        0,
                        true,
                        &mut visit,
                    )
                    .map_err(|error| {
                        std::io::Error::new(
                            error.kind(),
                            format!(
                                "read-only scan failed for shard {slot:02x} ({}): {error}",
                                shard.path.display()
                            ),
                        )
                    })?;
                }
                if let Some(error) = scan_error {
                    return Err(error.into());
                }
            }
            timings.tail_scan = timings.tail_scan.saturating_add(tail_started.elapsed());
        }
        timings.full_scan = scan_started.elapsed();

        // The frames themselves built the indexes; this final pass only turns
        // them into the shared generation and shard-accounting structures.
        let materialization_started = std::time::Instant::now();
        let (scan_out, collection_order) =
            scan_state.finish(&shards, cache_capacity, cache_budget.as_ref());
        timings.index_materialization = materialization_started.elapsed();

        let store = Self::assemble(
            shards,
            scan_out,
            collection_order,
            lifecycle,
            base_dir,
            cache_capacity,
            cache_budget,
            // A full rescan re-cooks every index from scratch, so no delta log
            // can continue anything the checkpoint recorded; force the next
            // dirty sync into a full checkpoint rewrite that re-bases the log.
            DeltaLogState::default(),
            read_covered,
            read_covered,
            durable_state.fingerprint,
            omitted_index_collections,
        );
        // A writer that had to rescan has no checkpoint describing this pack
        // set. Mark it dirty so the next sync persists one; otherwise a store
        // opened and synced without further writes (e.g. after an aborted
        // import) would rescan every packfile on every open forever.
        if writable {
            store.index_checkpoint_dirty.store(true, Ordering::Relaxed);
        }
        timings.total = started.elapsed();
        *store.last_open_timings.lock() = Some(timings);
        Ok(store)
    }

    /// Assemble a fully constructed store from the per-collection state both
    /// the rescan path and the checkpoint fast path produce, so the two share
    /// one field-for-field constructor.
    #[allow(
        clippy::too_many_arguments,
        clippy::too_many_lines,
        reason = "one field-for-field constructor shared by both open paths"
    )]
    fn assemble(
        shards: ShardPool,
        scan_out: CollectionScanOutput,
        collection_order: Vec<[u8; 16]>,
        lifecycle: crate::lifecycle::LifecycleMap,
        base_dir: PathBuf,
        cache_capacity: usize,
        cache_budget: Option<Arc<crate::cache::CacheBudget>>,
        delta_state: DeltaLogState,
        read_covered: u64,
        durable_coverage: u64,
        initial_durable_fp: u64,
        omitted_index_collections: HashSet<[u8; 16]>,
    ) -> Self {
        for (collection_id, entry) in &lifecycle {
            shards.set_collection_floor(collection_id, entry.floor_seq);
        }
        let initial_index_identity_reads = scan_out.index_identity_reads;
        let index_config = crate::index::IndexConfig {
            seed: shards.bucket_seed(),
            ..Default::default()
        };
        // Seed the per-collection refresh fingerprint from the persisted
        // checkpoint/delta state so the first miss for each collection can
        // skip refresh when nothing durable changed.
        let initial_fingerprints: HashMap<[u8; 16], u64> = collection_order
            .iter()
            .map(|&cid| (cid, initial_durable_fp))
            .collect();
        // The checkpoint coverage this open's index corresponds to, captured
        // before the index was loaded. Bound to the loaded index, never
        // re-read from disk by the overlay.
        let read_covered_lsn = AtomicU64::new(read_covered);
        // A damaged file counts as saved history: it cannot be shown to be
        // empty. Coverage without version entries is not versioned history, so
        // only the entry count or a damaged header blocks a direct write.
        let has_versions_sidecar = match crate::index::versions::read_versions_strict(
            &Self::index_versions_path(&base_dir),
        ) {
            Ok(Some(snapshot)) => !snapshot.versions.is_empty(),
            Err(_) => true,
            Ok(None) => false,
        };
        let has_saved_versions = has_versions_sidecar || Self::checkpoint_has_versions(&base_dir);
        let requires_journal =
            Self::journal_required_path(&base_dir).exists() || has_saved_versions;
        // This cache tracks the raw file, not the broader recovered coverage
        // which may also come from the versions file.
        let persisted_journal_lsn = Self::read_journal_lsn_file(&base_dir);
        Self {
            shards,
            index_tables: RwLock::new(IndexTables {
                collections: scan_out.collections,
                collection_order,
                shard_collections: scan_out.shard_collections,
                collection_shards: scan_out.collection_shards,
                collection_disk_bytes: scan_out.collection_disk_bytes,
            }),
            pinned: PinnedNodes::new(),
            base_dir,
            put_locks: parking_lot::Mutex::new(HashMap::new()),
            refresh_locks: parking_lot::Mutex::new(HashMap::new()),
            last_refresh_fingerprint: parking_lot::Mutex::new(initial_fingerprints),
            initial_durable_fingerprint: initial_durable_fp,
            collection_creation: parking_lot::RwLock::new(()),
            lifecycle: parking_lot::Mutex::new(lifecycle),
            lifecycle_cache: parking_lot::Mutex::new(None),
            lifecycle_dirty: AtomicBool::new(false),
            live_roots: RwLock::new(HashMap::new()),
            cache_capacity,
            cache_budget,
            index_config,
            read_plan: RwLock::new(ReadPlanPolicy::default()),
            index_collections: RwLock::new(std::collections::HashSet::new()),
            omitted_index_collections,
            dirty_omitted_shards: parking_lot::Mutex::new(HashSet::new()),
            run_value_lens: parking_lot::RwLock::new(HashMap::new()),
            repack_count: AtomicU64::new(0),
            repack_kept_total: AtomicU64::new(0),
            repack_dropped_total: AtomicU64::new(0),
            repack_counts_by_collection: RwLock::new(HashMap::new()),
            repack_incremental: RwLock::new(HashMap::new()),
            index_checkpoint_dirty: AtomicBool::new(false),
            shard_collections_dirty: AtomicBool::new(scan_out.sidecar_missing),
            shard_collections_stale: AtomicBool::new(false),
            shard_collections_recovery_failed: AtomicBool::new(scan_out.sidecar_recovery_failed),
            shard_collections_failure_logged: AtomicBool::new(false),
            #[cfg(test)]
            recovery_pause_hook: parking_lot::Mutex::new(None),
            #[cfg(test)]
            omitted_append_hook: parking_lot::Mutex::new(None),
            #[cfg(test)]
            delta_snapshot_lock_hook: parking_lot::Mutex::new(None),
            journal: parking_lot::Mutex::new(None),
            wal_space_waiter: parking_lot::Mutex::new(None),
            requires_journal,
            journal_marker_durable: AtomicBool::new(false),
            has_saved_versions,
            journal_recovery: parking_lot::Mutex::new(Vec::new()),
            run_bindings: Arc::new(parking_lot::RwLock::new(HashMap::new())),
            read_journal: Arc::new(parking_lot::Mutex::new(None)),
            read_snapshot_gate: Arc::new(parking_lot::Mutex::new(())),
            parked_transaction_overlay: parking_lot::Mutex::new(None),
            transaction_overlay_lifecycle: parking_lot::Mutex::new(()),
            transaction_overlay_users: AtomicU64::new(0),
            follows_wal: AtomicBool::new(false),
            #[cfg(test)]
            transaction_overlay_scanned: AtomicU64::new(0),
            read_covered_lsn,
            materialized_lsn: AtomicU64::new(read_covered),
            durable_coverage: Arc::new(AtomicU64::new(durable_coverage)),
            persisted_journal_lsn: Arc::new(AtomicU64::new(persisted_journal_lsn)),
            journal_lsn_lock: Arc::new(parking_lot::Mutex::new(())),
            checkpoint_worker: parking_lot::Mutex::new(None),
            background_checkpoint: AtomicBool::new(false),
            #[cfg(test)]
            checkpoint_tail_hook: parking_lot::Mutex::new(None),
            #[cfg(test)]
            checkpoint_prepare_fail: AtomicBool::new(false),
            read_reloads: AtomicU64::new(0),
            read_reload_failures: AtomicU64::new(0),
            read_refreshes: AtomicU64::new(0),
            read_refresh_bytes: AtomicU64::new(0),
            read_refresh_sleeps: AtomicU64::new(0),
            read_refresh_sleep_micros: AtomicU64::new(0),
            last_open_timings: parking_lot::Mutex::new(None),
            last_sync_timings: parking_lot::Mutex::new(None),
            #[cfg(test)]
            delta_log_cap_override: AtomicU64::new(0),
            last_checkpoint_breakdown: parking_lot::Mutex::new(None),
            sync_totals: SyncTotals::default(),
            sync_diagnostics: parking_lot::Mutex::new(SyncDiagnostics::default()),
            publish_calls: AtomicU64::new(0),
            publish_time_ns: AtomicU64::new(0),
            pending_publish_since: parking_lot::Mutex::new(None),
            publish_generation: AtomicU64::new(0),
            checkpoint_rewrite_min_interval_ns: AtomicU64::new(0),
            pack_fsync_budget_bytes: AtomicU64::new(DEFAULT_PACK_FSYNC_BUDGET_BYTES),
            delta_fsync_budget_bytes: AtomicU64::new(DEFAULT_DELTA_FSYNC_BUDGET_BYTES),
            checkpoint_rewrite_max_bytes: AtomicU64::new(0),
            last_checkpoint_rewrite_at: parking_lot::Mutex::new(None),
            checkpoint_bytes_at_last_rewrite: AtomicU64::new(0),
            checkpoint_skips: AtomicU64::new(0),
            stats_enabled: AtomicBool::new(false),
            operation_timings: OperationTimings::default(),
            refresh_on_miss: AtomicBool::new(true),
            open_count: AtomicU64::new(1),
            get_calls: AtomicU64::new(0),
            get_misses: AtomicU64::new(0),
            get_many_calls: AtomicU64::new(0),
            get_many_records: AtomicU64::new(0),
            get_many_misses: AtomicU64::new(0),
            miss_refreshes: AtomicU64::new(0),
            miss_refresh_skips: AtomicU64::new(0),
            miss_refresh_recovered: AtomicU64::new(0),
            miss_refresh_retry_ids: AtomicU64::new(0),
            miss_refresh_fp_errors: AtomicU64::new(0),
            index_candidates: AtomicU64::new(0),
            candidate_reads: AtomicU64::new(0),
            candidate_hash_mismatches: AtomicU64::new(0),
            get_many_shards_touched: AtomicU64::new(0),
            candidate_frame_bytes: AtomicU64::new(0),
            read_many_runs: AtomicU64::new(0),
            read_many_span_bytes: AtomicU64::new(0),
            read_plan_extents: AtomicU64::new(0),
            read_plan_prefetch_bytes: AtomicU64::new(0),
            read_plan_skipped_extents: AtomicU64::new(0),
            put_calls: AtomicU64::new(0),
            put_bytes: AtomicU64::new(0),
            put_many_calls: AtomicU64::new(0),
            put_many_records: AtomicU64::new(0),
            put_many_bytes: AtomicU64::new(0),
            put_many_fast_path_calls: AtomicU64::new(0),
            put_many_clone_path_calls: AtomicU64::new(0),
            index_clone_time_ns: AtomicU64::new(0),
            index_grow_count: AtomicU64::new(0),
            index_rebuild_count: AtomicU64::new(0),
            index_identity_reads: AtomicU64::new(initial_index_identity_reads),
            delta_invalidations: AtomicU64::new(0),
            sync_calls: AtomicU64::new(0),
            checkpoint_writes: AtomicU64::new(0),
            checkpoint_tails_started: AtomicU64::new(0),
            syncs_with_tail_in_flight: AtomicU64::new(0),
            syncs_waited_for_tail: AtomicU64::new(0),
            delta_appends: AtomicU64::new(0),
            sidecar_writes: AtomicU64::new(0),
            delta_state: parking_lot::Mutex::new(delta_state),
            index_persist_lock: parking_lot::Mutex::new(()),
        }
    }
}

#[cfg(test)]
mod legacy_override_tests {
    use super::{OpenOptions, PackfileStorage};
    use crate::layout::ShardType;
    use crate::storage::StorageError;
    use std::collections::HashMap;
    use std::io::ErrorKind;

    #[test]
    fn legacy_lifecycle_override_rejects_writers_and_live_followers() {
        let path = crate::test_scratch::root().join("legacy-override-must-not-create");
        let options = [
            OpenOptions::default().legacy_lifecycle(HashMap::new()),
            OpenOptions::read_committed(path.join("wal.bin"), ShardType::State)
                .legacy_lifecycle(HashMap::new()),
        ];
        for option in options {
            let error = PackfileStorage::open_with(path.clone(), option)
                .err()
                .unwrap();
            assert!(
                matches!(error, StorageError::Io(error) if error.kind() == ErrorKind::Unsupported),
                "legacy lifecycle overrides must be limited to read-only snapshots"
            );
        }
        assert!(!path.exists(), "rejected opens must not create the pool");
    }

    #[test]
    fn legacy_lifecycle_override_cannot_hide_an_existing_file() {
        let path = crate::test_scratch::root().join("legacy-override-existing-lifecycle");
        std::fs::create_dir_all(&path).unwrap();
        let lifecycle = path.join("collection.lifecycle");
        std::fs::write(&lifecycle, b"damaged").unwrap();
        let error = PackfileStorage::open_with(
            path.clone(),
            OpenOptions::read_only().legacy_lifecycle(HashMap::new()),
        )
        .err()
        .unwrap();
        assert!(
            matches!(error, StorageError::Io(error) if error.kind() == ErrorKind::InvalidInput),
            "a legacy override must not hide an existing lifecycle file"
        );
        assert_eq!(
            std::fs::read(lifecycle).unwrap(),
            b"damaged",
            "rejected opens must not change the lifecycle file"
        );
        std::fs::remove_dir_all(path).unwrap();
    }
}
