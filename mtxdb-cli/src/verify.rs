//! Read-only whole-store verification.
//!
//! `mtxdb verify` checks every durable artifact a database needs to reopen
//! without silently losing or resurrecting data: the root descriptor, the
//! shared WAL, each pool's required `collection.lifecycle` table, pack headers
//! and every frame (including payload checksums and decompression), index
//! checkpoints, version baselines, delta epochs, run stores, a read-only open
//! that scans every live collection, and the graph stores (`mtgr-*`). Nothing
//! here writes, repairs, locks, or truncates a file.

use std::collections::{HashMap, HashSet};
use std::fmt::Write as _;
use std::fs::{self, File};
use std::io::{self, BufReader, Seek};
use std::path::Path;

use anyhow::Context as _;
use mtxdb::csr::store::{CsrStore, CsrVerify};
use mtxdb::index::checkpoint::{
    read_checkpoint_with_policy, CheckpointChecksumPolicy, INDEX_CHECKPOINT_FILE,
};
use mtxdb::index::delta;
use mtxdb::index::versions::{read_versions_strict, INDEX_VERSIONS_FILE};
use mtxdb::interop::homeserver_runs_on_disk;
use mtxdb::journal::Journal;
use mtxdb::layout::{DatabaseLayout, ShardType};
use mtxdb::lifecycle::{self, LifecycleState};
use mtxdb::packfile::{self, PackId};
use mtxdb::shard::pool_has_history;
use mtxdb::OpenOptions;

#[derive(Debug, Default)]
struct PackVerify {
    files: usize,
    frames: u64,
    bytes: u64,
    collections: usize,
}

#[derive(Debug)]
struct LifecycleVerify {
    live: usize,
    deleted: usize,
}

#[derive(Debug)]
struct CheckpointVerify {
    covered_lsn: u64,
    collections: usize,
    packs: usize,
}

#[derive(Debug)]
struct VersionsVerify {
    covered_lsn: u64,
    collections: usize,
}

#[derive(Debug)]
struct PoolVerify {
    name: &'static str,
    present: bool,
    journal_required: bool,
    journal_lsn: u64,
    lifecycle: Option<LifecycleVerify>,
    packs: PackVerify,
    checkpoint: Option<CheckpointVerify>,
    versions: Option<VersionsVerify>,
    delta_epochs: usize,
    opened_collections: usize,
    live_records: u64,
    /// The pool's graph store, if it has one.
    graph: Option<CsrVerify>,
    /// Worth knowing, but the store reopens without losing anything.
    warnings: Vec<String>,
    errors: Vec<String>,
}

#[derive(Debug, Default)]
struct WalVerify {
    exists: bool,
    bytes: u64,
    groups: usize,
    last_lsn: Option<u64>,
    base_lsn: u64,
    truncated_tail: bool,
    errors: Vec<String>,
}

#[derive(Debug)]
pub(crate) struct VerifyReport {
    root: std::path::PathBuf,
    wal: WalVerify,
    pools: Vec<PoolVerify>,
}

impl PoolVerify {
    fn error(&mut self, message: impl Into<String>) {
        self.errors.push(message.into());
    }

    fn ok(&self) -> bool {
        self.errors.is_empty()
    }

    fn render(&self, out: &mut String) {
        let _ = writeln!(
            out,
            "  {}: {}",
            self.name,
            if !self.ok() {
                format!("FAILED ({} error(s))", self.errors.len())
            } else if self.present {
                "ok".to_owned()
            } else {
                "absent (empty)".to_owned()
            }
        );
        if self.present {
            self.render_pool(out);
        }
        if let Some(graph) = &self.graph {
            let _ = writeln!(
                out,
                "    graph: {} segment(s), {} row(s)",
                graph.segments, graph.rows
            );
        }
        for warning in &self.warnings {
            let _ = writeln!(out, "    warning: {warning}");
        }
        for error in &self.errors {
            let _ = writeln!(out, "    error: {error}");
        }
    }

    fn render_pool(&self, out: &mut String) {
        if let Some(lifecycle) = &self.lifecycle {
            let _ = writeln!(
                out,
                "    lifecycle: {} live, {} deleted",
                lifecycle.live, lifecycle.deleted
            );
        } else {
            let _ = writeln!(out, "    lifecycle: none");
        }
        let _ = writeln!(
            out,
            "    packs: {} file(s), {} frame(s), {} byte(s), {} collection(s)",
            self.packs.files, self.packs.frames, self.packs.bytes, self.packs.collections
        );
        if let Some(checkpoint) = &self.checkpoint {
            let _ = writeln!(
                out,
                "    checkpoint: ok (covered_lsn={}, collections={}, packs={})",
                checkpoint.covered_lsn, checkpoint.collections, checkpoint.packs
            );
        } else {
            let _ = writeln!(out, "    checkpoint: none");
        }
        if let Some(versions) = &self.versions {
            let _ = writeln!(
                out,
                "    versions: ok (covered_lsn={}, collections={})",
                versions.covered_lsn, versions.collections
            );
        } else {
            let _ = writeln!(out, "    versions: none");
        }
        let _ = writeln!(out, "    delta epochs: {}", self.delta_epochs);
        if self.journal_required || self.journal_lsn > 0 {
            let _ = writeln!(
                out,
                "    journal: required={}, covered_lsn={}",
                self.journal_required, self.journal_lsn
            );
        }
        let _ = writeln!(
            out,
            "    read-only scan: {} collection(s), {} live record(s)",
            self.opened_collections, self.live_records
        );
    }
}

impl WalVerify {
    fn error(&mut self, message: impl Into<String>) {
        self.errors.push(message.into());
    }

    fn ok(&self) -> bool {
        self.errors.is_empty()
    }

    /// Highest LSN that the WAL still accounts for. A header-only segment
    /// accounts for `base_lsn - 1`, the reclaimed prefix it replaced.
    fn accounted_through(&self) -> u64 {
        self.last_lsn
            .unwrap_or_else(|| self.base_lsn.saturating_sub(1))
    }
}

impl VerifyReport {
    pub(crate) fn error_count(&self) -> usize {
        let mut count = self.wal.errors.len();
        for pool in &self.pools {
            count = count.saturating_add(pool.errors.len());
        }
        count
    }

    pub(crate) fn ok(&self) -> bool {
        self.error_count() == 0
    }

    pub(crate) fn render(&self) -> String {
        let mut out = String::new();
        let status = if self.ok() { "ok" } else { "FAILED" };
        let _ = writeln!(out, "database: {} ({status})", self.root.display());
        if self.wal.exists {
            let groups = self.wal.groups;
            let bytes = self.wal.bytes;
            let last = self
                .wal
                .last_lsn
                .map_or_else(|| "none".to_owned(), |lsn| lsn.to_string());
            let _ = writeln!(
                out,
                "  wal.bin: {} ({groups} group(s), {bytes} bytes, last_lsn={last})",
                if self.wal.ok() { "ok" } else { "FAILED" }
            );
            if self.wal.truncated_tail {
                let _ = writeln!(out, "    note: incomplete trailing group");
            }
        } else {
            let _ = writeln!(
                out,
                "  wal.bin: {}",
                if self.wal.ok() {
                    "absent (ok)"
                } else {
                    "absent (FAILED)"
                }
            );
        }
        for error in &self.wal.errors {
            let _ = writeln!(out, "    error: {error}");
        }
        for pool in &self.pools {
            pool.render(&mut out);
        }
        if self.ok() {
            let _ = writeln!(out, "verify: ok");
        } else {
            let _ = writeln!(out, "verify: FAILED ({} error(s))", self.error_count());
        }
        out
    }
}

pub(crate) fn cmd_verify(cli: &crate::Cli) -> anyhow::Result<()> {
    cli.require_single_dir("verify")?;
    let report = verify_database(cli.single_dir())?;
    print!("{}", report.render());
    if !report.ok() {
        anyhow::bail!("verification failed with {} error(s)", report.error_count());
    }
    Ok(())
}

/// Verify `root` without changing it.
///
/// # Errors
/// Returns an error only when the database root itself cannot be opened. Every
/// pool or artifact problem is recorded in the returned report so one command
/// can show all of them.
pub(crate) fn verify_database(root: &Path) -> anyhow::Result<VerifyReport> {
    let layout = DatabaseLayout::open_read_only(root.to_path_buf())
        .with_context(|| format!("opening database root {}", root.display()))?;
    let wal_path = layout.shared_wal_path();
    let wal = verify_wal(&wal_path);
    let mut pools = Vec::with_capacity(ShardType::ALL.len());
    for pool in ShardType::ALL {
        let mut result = verify_pool(pool, &layout.pool_path(pool));
        verify_graph(&layout, pool, &mut result);
        pools.push(result);
    }
    let mut report = VerifyReport {
        root: layout.root().to_path_buf(),
        wal,
        pools,
    };
    verify_wal_coverage(&mut report);
    Ok(report)
}

fn verify_wal(path: &Path) -> WalVerify {
    let mut result = WalVerify::default();
    let metadata = match fs::metadata(path) {
        Ok(metadata) => metadata,
        Err(error) if error.kind() == io::ErrorKind::NotFound => return result,
        Err(error) => {
            result.error(format!("{}: {error}", path.display()));
            return result;
        }
    };
    if !metadata.is_file() {
        result.error(format!("{} is not a file", path.display()));
        return result;
    }
    result.exists = true;
    result.bytes = metadata.len();
    if result.bytes == 0 {
        result.error(format!("{} is empty (truncated header)", path.display()));
        return result;
    }
    match Journal::scan_read_only(path) {
        Ok(scan) => {
            result.groups = scan.groups.len();
            result.last_lsn = scan.groups.last().map(|group| group.last_lsn);
            result.base_lsn = scan.base_lsn;
            result.truncated_tail = scan.truncated_tail;
            if scan.valid_len == 0 && scan.groups.is_empty() {
                result.error(format!(
                    "{} is shorter than a journal header ({} bytes)",
                    path.display(),
                    result.bytes
                ));
            }
            if scan.truncated_tail {
                result.error(format!(
                    "{} ends in an incomplete group at byte {}",
                    path.display(),
                    scan.valid_len
                ));
            }
        }
        Err(error) => result.error(format!("{}: {error}", path.display())),
    }
    result
}

fn verify_wal_coverage(report: &mut VerifyReport) {
    let missing_journal = report
        .pools
        .iter()
        .filter(|pool| pool.journal_required || pool.journal_lsn > 0)
        .map(|pool| pool.name)
        .collect::<Vec<_>>();
    if !report.wal.exists && !missing_journal.is_empty() {
        report.wal.error(format!(
            "wal.bin is missing but {} pool(s) record journal coverage",
            missing_journal.len()
        ));
        return;
    }
    if !report.wal.exists || !report.wal.ok() {
        return;
    }
    let accounted = report.wal.accounted_through();
    for pool in &mut report.pools {
        if pool.journal_lsn > accounted {
            pool.error(format!(
                "journal.lsn {} is ahead of the shared WAL's accounted LSN {accounted}",
                pool.journal_lsn
            ));
        }
    }
}

fn verify_pool(pool: ShardType, dir: &Path) -> PoolVerify {
    let mut result = PoolVerify {
        name: pool.as_str(),
        present: false,
        journal_required: false,
        journal_lsn: 0,
        lifecycle: None,
        packs: PackVerify::default(),
        checkpoint: None,
        versions: None,
        delta_epochs: 0,
        opened_collections: 0,
        live_records: 0,
        graph: None,
        warnings: Vec::new(),
        errors: Vec::new(),
    };
    match fs::metadata(dir) {
        Ok(metadata) if metadata.is_dir() => {}
        Ok(_) => {
            result.error(format!("{} is not a directory", dir.display()));
            return result;
        }
        Err(error) if error.kind() == io::ErrorKind::NotFound => return result,
        Err(error) => {
            result.error(format!("{}: {error}", dir.display()));
            return result;
        }
    }
    result.present = true;
    result.journal_required = dir.join("journal.required").is_file();
    result.journal_lsn = mtxdb::PackfileStorage::read_journal_lsn(dir);
    let journal_lsn_path = dir.join("journal.lsn");
    if journal_lsn_path.exists() {
        match fs::read(&journal_lsn_path) {
            Ok(bytes) if bytes.len() == 8 => {}
            Ok(bytes) => result.error(format!(
                "{} is {} bytes; expected an 8-byte LSN",
                journal_lsn_path.display(),
                bytes.len()
            )),
            Err(error) => result.error(format!("{}: {error}", journal_lsn_path.display())),
        }
    }

    let has_history = match pool_has_history(dir) {
        Ok(has_history) => has_history,
        Err(error) => {
            result.error(format!("inspecting {}: {error}", dir.display()));
            false
        }
    };
    let lifecycle_ok = match lifecycle::load(dir) {
        Ok(Some(table)) => {
            let live = table
                .values()
                .filter(|entry| entry.state == LifecycleState::Live)
                .count();
            let deleted = table
                .values()
                .filter(|entry| entry.state == LifecycleState::Deleted)
                .count();
            result.lifecycle = Some(LifecycleVerify { live, deleted });
            true
        }
        Ok(None) => {
            if has_history {
                result.error(lifecycle::missing_message(&lifecycle::path(dir)));
                false
            } else {
                true
            }
        }
        Err(error) => {
            result.error(error.to_string());
            false
        }
    };

    verify_packs(dir, &mut result);
    verify_index_artifacts(dir, &mut result);
    verify_runs(pool, dir, &mut result);
    if lifecycle_ok {
        verify_read_only_open(dir, &mut result);
    }
    result
}

/// Edges live only in the graph store, and no command rebuilds it.
fn verify_graph(layout: &DatabaseLayout, pool: ShardType, out: &mut PoolVerify) {
    let dir = layout.graph_path(pool);
    match fs::metadata(&dir) {
        Ok(metadata) if metadata.is_dir() => {}
        Ok(_) => {
            out.error(format!("{} is not a directory", dir.display()));
            return;
        }
        Err(error) if error.kind() == io::ErrorKind::NotFound => return,
        Err(error) => {
            out.error(format!("{}: {error}", dir.display()));
            return;
        }
    }
    match CsrStore::open(layout, pool).verify() {
        Ok(mut graph) => {
            out.errors.append(&mut graph.errors);
            out.graph = Some(graph);
        }
        Err(error) => out.error(format!("{}: {error}", dir.display())),
    }
}

fn pack_name_prefix(path: &Path) -> Result<Option<String>, String> {
    let Some(stem) = path.file_stem().and_then(|value| value.to_str()) else {
        return Ok(None);
    };
    if stem.starts_with("shard_") {
        return Err(format!(
            "found unsupported shard_ pack file {}; expected pack_<hex>.pack",
            path.display()
        ));
    }
    let Some((prefix_bytes, _prefix_digits)) = PackId::parse_filename_prefix(stem) else {
        if stem.starts_with("pack_") {
            return Err(format!(
                "invalid pack filename {}; expected pack_<lowercase hex digits>.pack",
                path.display()
            ));
        }
        // Another application's `.pack` file is ignored by pool discovery.
        return Ok(None);
    };
    Ok(Some(packfile::hex_lower(&prefix_bytes)))
}

fn verify_packs(dir: &Path, out: &mut PoolVerify) {
    let entries = match fs::read_dir(dir) {
        Ok(entries) => entries,
        Err(error) => {
            out.error(format!("reading {}: {error}", dir.display()));
            return;
        }
    };
    let mut pack_paths = Vec::new();
    for entry in entries {
        match entry {
            Ok(entry) => {
                let path = entry.path();
                if path.extension().is_none_or(|extension| extension != "pack") {
                    continue;
                }
                pack_paths.push(path);
            }
            Err(error) => out.error(format!("reading {}: {error}", dir.display())),
        }
    }
    pack_paths.sort();
    let mut seen_pack_ids = HashMap::new();
    let mut seen_creation_seqs = HashMap::new();
    let mut collections = HashSet::new();
    for path in pack_paths {
        let prefix = match pack_name_prefix(&path) {
            Ok(Some(prefix)) => prefix,
            Ok(None) => continue,
            Err(error) => {
                out.error(error);
                continue;
            }
        };
        verify_pack_file(
            &path,
            &prefix,
            &mut seen_pack_ids,
            &mut seen_creation_seqs,
            &mut collections,
            out,
        );
    }
    out.packs.collections = collections.len();
}

fn verify_pack_file(
    path: &Path,
    prefix: &str,
    seen_pack_ids: &mut HashMap<PackId, std::path::PathBuf>,
    seen_creation_seqs: &mut HashMap<u32, std::path::PathBuf>,
    collections: &mut HashSet<[u8; 16]>,
    out: &mut PoolVerify,
) {
    let metadata = match fs::metadata(path) {
        Ok(metadata) => metadata,
        Err(error) => {
            out.error(format!("{}: {error}", path.display()));
            return;
        }
    };
    out.packs.files = out.packs.files.saturating_add(1);
    out.packs.bytes = out.packs.bytes.saturating_add(metadata.len());
    let file = match File::open(path) {
        Ok(file) => file,
        Err(error) => {
            out.error(format!("{}: {error}", path.display()));
            return;
        }
    };
    let mut reader = BufReader::new(file);
    let header = match packfile::read_header(&mut reader) {
        Ok(Some(header)) => header,
        Ok(None) => {
            out.error(format!("{}: missing pack header", path.display()));
            return;
        }
        Err(error) => {
            out.error(format!("{}: {error}", path.display()));
            return;
        }
    };
    if !header.pack_id.as_hex().starts_with(prefix) {
        out.error(format!(
            "{} identifies itself as {} but its filename prefix is {prefix}",
            path.display(),
            header.pack_id
        ));
    }
    if let Some(previous) = seen_pack_ids.insert(header.pack_id, path.to_path_buf()) {
        out.error(format!(
            "duplicate pack address {} in {} and {}",
            header.pack_id,
            previous.display(),
            path.display()
        ));
    }
    if let Some(previous) = seen_creation_seqs.insert(header.creation_seq, path.to_path_buf()) {
        out.error(format!(
            "duplicate pack creation_seq {} in {} and {}",
            header.creation_seq,
            previous.display(),
            path.display()
        ));
    }
    loop {
        let offset = match reader.stream_position() {
            Ok(offset) => offset,
            Err(error) => {
                out.error(format!("{}: {error}", path.display()));
                break;
            }
        };
        match packfile::read_record(&mut reader) {
            Ok(Some(record)) => {
                out.packs.frames = out.packs.frames.saturating_add(1);
                collections.insert(record.collection_id);
            }
            Ok(None) => break,
            Err(error) if error.kind() == io::ErrorKind::UnexpectedEof => {
                out.error(format!(
                    "{}: torn or truncated frame at offset {offset}: {error}",
                    path.display()
                ));
                break;
            }
            Err(error) => {
                out.error(format!(
                    "{}: frame at offset {offset}: {error}",
                    path.display()
                ));
                break;
            }
        }
    }
}

fn verify_index_artifacts(dir: &Path, out: &mut PoolVerify) {
    let checkpoint_path = dir.join(INDEX_CHECKPOINT_FILE);
    match read_checkpoint_with_policy(&checkpoint_path, CheckpointChecksumPolicy::Full) {
        Some(checkpoint) => {
            out.checkpoint = Some(CheckpointVerify {
                covered_lsn: checkpoint.covered_lsn,
                collections: checkpoint.collections.len(),
                packs: checkpoint.pack_table.len(),
            });
        }
        None => {
            if checkpoint_path.exists() {
                out.error(format!(
                    "{}: invalid, corrupt, or unsupported checkpoint",
                    checkpoint_path.display()
                ));
            }
        }
    }

    let versions_path = dir.join(INDEX_VERSIONS_FILE);
    match read_versions_strict(&versions_path) {
        Ok(Some(versions)) => {
            out.versions = Some(VersionsVerify {
                covered_lsn: versions.covered_lsn,
                collections: versions.versions.len(),
            });
        }
        Ok(None) => {}
        Err(error) => out.error(format!("{}: {error}", versions_path.display())),
    }

    let epochs = match delta::list_epochs(dir) {
        Ok(epochs) => epochs,
        Err(error) => {
            out.error(format!("{}: {error}", dir.display()));
            return;
        }
    };
    out.delta_epochs = epochs.len();
    for (fingerprint, path) in &epochs {
        match delta::read_delta_log(path) {
            Some(log) => {
                if log.torn_tail {
                    out.error(format!(
                        "{} (epoch {fingerprint:#016x}): torn or invalid trailing batch",
                        path.display()
                    ));
                }
            }
            None => out.error(format!(
                "{} (epoch {fingerprint:#016x}): invalid, corrupt, or unsupported delta log",
                path.display()
            )),
        }
    }
}

fn verify_runs(pool: ShardType, dir: &Path, out: &mut PoolVerify) {
    let runs_dir = dir.join("runs");
    let entries = match fs::read_dir(&runs_dir) {
        Ok(entries) => entries,
        Err(error) if error.kind() == io::ErrorKind::NotFound => return,
        Err(error) => {
            out.error(format!("{}: {error}", runs_dir.display()));
            return;
        }
    };
    let config = match homeserver_runs_on_disk(dir) {
        Ok(config) => config,
        Err(error) => {
            out.error(format!("reading run configuration: {error}"));
            return;
        }
    };
    for entry in entries {
        match entry {
            Ok(entry) => {
                let path = entry.path();
                if !path.is_dir() {
                    out.error(format!(
                        "unexpected non-directory entry {} in runs directory",
                        path.display()
                    ));
                    continue;
                }
                let Some(config) = config else {
                    out.error(format!(
                        "run directory {} exists but no run collection is recorded in index.omitted",
                        path.display()
                    ));
                    continue;
                };
                if pool != ShardType::State {
                    out.error(format!(
                        "run directory {} exists in {} pool, where runs are not configured",
                        path.display(),
                        pool.as_str()
                    ));
                    continue;
                }
                let expected = format!("{:032x}", u128::from_be_bytes(config.collection_id));
                if entry.file_name().to_str() != Some(expected.as_str()) {
                    out.error(format!(
                        "unexpected run directory {}; expected collection {expected}",
                        path.display()
                    ));
                }
            }
            Err(error) => out.error(format!("reading {}: {error}", runs_dir.display())),
        }
    }
    if let Some(config) = config {
        if pool != ShardType::State {
            out.error(format!(
                "persisted run collection {} is configured in {} pool",
                hex::encode(config.collection_id),
                pool.as_str()
            ));
        }
    }
}

fn verify_read_only_open(dir: &Path, out: &mut PoolVerify) {
    let runs = match homeserver_runs_on_disk(dir) {
        Ok(runs) => runs,
        Err(error) => {
            out.error(format!("reading run configuration: {error}"));
            return;
        }
    };
    let mut options = OpenOptions::read_only().config(*crate::runtime_config());
    if let Some(runs) = runs {
        options = options.run_collection(runs);
    }
    let store = match mtxdb::PackfileStorage::open_with(dir.to_path_buf(), options) {
        Ok(store) => store,
        Err(error) => {
            out.error(format!("read-only open failed: {error}"));
            return;
        }
    };
    // A damaged checkpoint file is already an error. This one is readable, but
    // the open could not use it. A crash can leave that, and a rescan is safe.
    if out.checkpoint.is_some() {
        if let Some(reject) = store
            .open_timings()
            .and_then(|timings| timings.checkpoint_reject)
        {
            out.warnings.push(format!(
                "index.checkpoint was not used ({}); the next open rescans every pack",
                reject.description()
            ));
        }
    }
    let mut ids = store.collection_ids();
    if let Some(runs) = runs {
        ids.push(runs.collection_id);
    }
    ids.sort_unstable();
    ids.dedup();
    let scans = match store.scan_collections(&ids) {
        Ok(scans) => scans,
        Err(error) => {
            out.error(format!("read-only scan failed: {error}"));
            return;
        }
    };
    out.opened_collections = scans.len();
    for (collection_id, scan) in scans {
        for entry in scan {
            match entry {
                Ok((_node, _data)) => {
                    out.live_records = out.live_records.saturating_add(1);
                }
                Err(error) => {
                    out.error(format!(
                        "reading collection 0x{}: {error}",
                        hex::encode(collection_id)
                    ));
                    break;
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use mtxdb::packfile::HEADER_LEN;
    use mtxdb::storage::{NodeData, StorageEngine};
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicUsize, Ordering};

    fn temp_root(name: &str) -> PathBuf {
        static NEXT: AtomicUsize = AtomicUsize::new(0);
        crate::sweep_stale_test_dirs();
        let root = crate::test_scratch::root().join(format!(
            "mtxdb-verify-{name}-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        let _ = fs::remove_dir_all(&root);
        root
    }

    fn write_pool(root: &Path, pool: ShardType) -> PathBuf {
        let layout = DatabaseLayout::open(root.to_path_buf()).unwrap();
        let dir = layout.pool_dir(pool).unwrap();
        let store = mtxdb::PackfileStorage::open(dir.clone()).unwrap();
        store
            .put(&[0x11; 16], &[0x22; 16], &NodeData::from_slice(b"payload"))
            .unwrap();
        store.sync().unwrap();
        drop(store);
        dir
    }

    #[test]
    fn verify_accepts_an_empty_database() {
        let root = temp_root("empty");
        DatabaseLayout::open(root.clone()).unwrap();
        let report = verify_database(&root).unwrap();
        assert!(report.ok(), "{}", report.render());
        assert!(report.pools.iter().all(|pool| !pool.present));
        fs::remove_dir_all(&root).ok();
    }

    #[test]
    fn verify_accepts_a_written_database() {
        let root = temp_root("written");
        write_pool(&root, ShardType::EventDag);
        let report = verify_database(&root).unwrap();
        assert!(report.ok(), "{}", report.render());
        let pool = report
            .pools
            .iter()
            .find(|pool| pool.name == "mtpl-event")
            .unwrap();
        assert_eq!(pool.packs.files, 1);
        assert_eq!(pool.packs.frames, 1);
        assert_eq!(pool.live_records, 1);
        assert_eq!(pool.lifecycle.as_ref().unwrap().live, 0);
        fs::remove_dir_all(&root).ok();
    }

    #[test]
    fn verify_accepts_a_database_with_a_shared_wal() {
        let root = temp_root("database");
        let db = mtxdb::Database::open(root.clone()).unwrap();
        db.pool(ShardType::EventDag)
            .put(
                &[0x33; 16],
                &[0x44; 16],
                &NodeData::from_slice(b"journaled"),
            )
            .unwrap();
        db.pool(ShardType::EventDag).sync_all().unwrap();
        drop(db);
        let report = verify_database(&root).unwrap();
        assert!(report.ok(), "{}", report.render());
        assert!(
            report.pools.iter().any(|pool| pool.journal_lsn > 0),
            "{}",
            report.render()
        );

        let wal = root.join("wal.bin");
        assert!(wal.is_file());
        fs::remove_file(&wal).unwrap();
        let report = verify_database(&root).unwrap();
        assert!(!report.ok(), "{}", report.render());
        assert!(
            report.render().contains("wal.bin is missing"),
            "{}",
            report.render()
        );
        fs::remove_dir_all(&root).ok();
    }

    /// Deleted, recreated, not yet synced, and synced with the WAL reclaimed:
    /// all are healthy states a stopped server can leave.
    #[test]
    fn verify_accepts_deleted_and_recreated_collections_and_a_reclaimed_wal() {
        let root = temp_root("lifecycle-reclaim");
        let db = mtxdb::Database::open(root.clone()).unwrap();
        let event = ShardType::EventDag;
        let record = NodeData::from_slice(b"record");
        for collection in [[0x61; 16], [0x62; 16]] {
            db.pool(event).put(&collection, &[1; 16], &record).unwrap();
            db.pool(event).delete_collection(&collection).unwrap();
        }
        db.pool(event).put(&[0x62; 16], &[2; 16], &record).unwrap();
        db.coordinator().flush_durable().unwrap();
        drop(db);
        let report = verify_database(&root).unwrap();
        assert!(report.ok(), "not synced: {}", report.render());

        let db = mtxdb::Database::open(root.clone()).unwrap();
        for pool in ShardType::ALL {
            db.pool(pool).sync_all().unwrap();
        }
        db.coordinator().reclaim_shared().unwrap();
        drop(db);
        let report = verify_database(&root).unwrap();
        assert!(report.ok(), "reclaimed: {}", report.render());
        assert_eq!(report.wal.groups, 0, "{}", report.render());
        let pool = report
            .pools
            .iter()
            .find(|pool| pool.name == event.as_str())
            .unwrap();
        let lifecycle = pool.lifecycle.as_ref().unwrap();
        assert_eq!((lifecycle.live, lifecycle.deleted), (1, 1));
        assert_eq!(pool.live_records, 1, "{}", report.render());
        fs::remove_dir_all(&root).ok();
    }

    #[test]
    fn verify_accepts_a_homeserver_database_with_runs() {
        let root = temp_root("homeserver");
        let db = mtxdb::Database::open_with_policies(
            root.clone(),
            mtxdb::interop::homeserver_pool_policies(),
        )
        .unwrap();
        let runs = mtxdb::interop::event_state_group_runs();
        let txn = db.begin_transaction();
        txn.put(
            ShardType::State,
            runs.collection_id,
            [0x55; 16],
            &NodeData::from_slice(&7_i64.to_be_bytes()),
        )
        .unwrap();
        txn.commit().unwrap();
        db.pool(ShardType::State).sync_all().unwrap();
        drop(db);
        let report = verify_database(&root).unwrap();
        assert!(report.ok(), "{}", report.render());
        let state = report
            .pools
            .iter()
            .find(|pool| pool.name == "mtpl-state")
            .unwrap();
        assert_eq!(state.live_records, 1, "{}", report.render());
        fs::remove_dir_all(&root).ok();
    }

    #[test]
    fn verify_reports_a_damaged_graph_store() {
        let root = temp_root("graph");
        let db = mtxdb::Database::open(root.clone()).unwrap();
        let store = CsrStore::open(db.layout(), ShardType::State);
        let row = |target| mtxdb::csr::store::RowRecord {
            family: mtxdb::csr::EdgeFamily::plain(1),
            owner: 1,
            edges: vec![mtxdb::csr::Edge { target, kind: 0 }],
        };
        let scope = mtxdb::csr::store::ScopeId([0x71; 16]);
        let writer = store.writer(&db).unwrap();
        writer.append_rows(scope, &[row(2)]).unwrap();
        writer.seal().unwrap();
        writer.append_rows(scope, &[row(3)]).unwrap();
        drop(db);
        let report = verify_database(&root).unwrap();
        assert!(report.ok(), "{}", report.render());
        assert!(
            report.render().contains("graph: 1 segment(s), 2 row(s)"),
            "{}",
            report.render()
        );

        // The last row byte of a segment sits before its trailing checksum.
        for (file, from_end) in [("seg-000000000000.csr", 4), ("tail.log", 0)] {
            let path = store.dir().join(file);
            let bytes = fs::read(&path).unwrap();
            let mut damaged = bytes.clone();
            *damaged.iter_mut().nth_back(from_end).unwrap() ^= 1;
            fs::write(&path, damaged).unwrap();
            let report = verify_database(&root).unwrap();
            assert_eq!(report.error_count(), 1, "{}", report.render());
            assert!(report.render().contains(file), "{}", report.render());
            fs::write(&path, bytes).unwrap();
        }
        fs::remove_dir_all(&root).ok();
    }

    /// The open falls back to a full scan and loses nothing, so this is a
    /// warning and not a failure.
    #[test]
    fn verify_warns_about_a_checkpoint_the_open_rejected() {
        let root = temp_root("rejected-checkpoint");
        let dir = write_pool(&root, ShardType::EventDag);
        let checkpoint = dir.join(INDEX_CHECKPOINT_FILE);
        let old = fs::read(&checkpoint).unwrap();
        let store = mtxdb::PackfileStorage::open(dir.clone()).unwrap();
        store
            .put(&[0x11; 16], &[0x23; 16], &NodeData::from_slice(b"later"))
            .unwrap();
        store.sync_all().unwrap();
        drop(store);
        let report = verify_database(&root).unwrap();
        assert!(!report.render().contains("warning"), "{}", report.render());

        for entry in fs::read_dir(&dir).unwrap() {
            let path = entry.unwrap().path();
            let name = path.file_name().unwrap().to_str().unwrap();
            if name.starts_with("index.delta") {
                fs::remove_file(path).unwrap();
            }
        }
        fs::write(&checkpoint, old).unwrap();
        let report = verify_database(&root).unwrap();
        assert!(report.ok(), "{}", report.render());
        assert!(
            report.render().contains("index.checkpoint was not used"),
            "{}",
            report.render()
        );
        fs::remove_dir_all(&root).ok();
    }

    /// Every entry of every run is read, not only the headers: the newest run
    /// hides the older one's record, and damage to either is found.
    #[test]
    fn verify_reads_every_run_entry() {
        let root = temp_root("run-entries");
        let db = mtxdb::Database::open_with_policies(
            root.clone(),
            mtxdb::interop::homeserver_pool_policies(),
        )
        .unwrap();
        let runs = mtxdb::interop::event_state_group_runs();
        for value in [7_i64, 8] {
            let txn = db.begin_transaction();
            txn.put(
                ShardType::State,
                runs.collection_id,
                [0x55; 16],
                &NodeData::from_slice(&value.to_be_bytes()),
            )
            .unwrap();
            txn.commit().unwrap();
            db.pool(ShardType::State).sync_all().unwrap();
        }
        drop(db);
        let runs_dir = fs::read_dir(root.join("mtpl-state/runs"))
            .unwrap()
            .next()
            .unwrap()
            .unwrap()
            .path();
        let files: Vec<PathBuf> = fs::read_dir(runs_dir)
            .unwrap()
            .map(|entry| entry.unwrap().path())
            .filter(|path| path.extension().is_some_and(|ext| ext == "run"))
            .collect();
        assert_eq!(files.len(), 2);
        assert!(verify_database(&root).unwrap().ok());
        for path in files {
            let bytes = fs::read(&path).unwrap();
            // The 64-byte header is followed by the entries, whose checksum
            // is separate from the one the open checks.
            let mut damaged = bytes.clone();
            damaged[64 + 14] ^= 1;
            fs::write(&path, damaged).unwrap();
            let report = verify_database(&root).unwrap();
            assert!(!report.ok(), "{}: {}", path.display(), report.render());
            fs::write(&path, bytes).unwrap();
        }
        fs::remove_dir_all(&root).ok();
    }

    #[test]
    fn verify_refuses_a_missing_lifecycle_on_an_initialized_pool() {
        let root = temp_root("missing-lifecycle");
        let dir = write_pool(&root, ShardType::EventDag);
        fs::remove_file(lifecycle::path(&dir)).unwrap();
        let report = verify_database(&root).unwrap();
        assert!(!report.ok());
        assert!(
            report.render().contains("collection.lifecycle is missing"),
            "{}",
            report.render()
        );
        fs::remove_dir_all(&root).ok();
    }

    #[test]
    fn verify_reports_pack_frame_corruption() {
        let root = temp_root("corrupt-frame");
        let dir = write_pool(&root, ShardType::EventDag);
        let pack = fs::read_dir(&dir)
            .unwrap()
            .map(Result::unwrap)
            .map(|entry| entry.path())
            .find(|path| path.extension().is_some_and(|ext| ext == "pack"))
            .unwrap();
        let mut bytes = fs::read(&pack).unwrap();
        assert!(bytes.len() > HEADER_LEN);
        bytes[HEADER_LEN] ^= 1;
        fs::write(&pack, bytes).unwrap();
        let report = verify_database(&root).unwrap();
        assert!(!report.ok());
        let rendered = report.render();
        assert!(
            rendered.contains("CRC") || rendered.contains("frame"),
            "{rendered}"
        );
        fs::remove_dir_all(&root).ok();
    }

    #[test]
    fn verify_reports_a_torn_pack_tail() {
        let root = temp_root("torn-tail");
        let dir = write_pool(&root, ShardType::EventDag);
        let pack = fs::read_dir(&dir)
            .unwrap()
            .map(Result::unwrap)
            .map(|entry| entry.path())
            .find(|path| path.extension().is_some_and(|ext| ext == "pack"))
            .unwrap();
        let mut file = fs::OpenOptions::new().append(true).open(&pack).unwrap();
        std::io::Write::write_all(&mut file, &[0x01, 0x02]).unwrap();
        let report = verify_database(&root).unwrap();
        assert!(!report.ok());
        assert!(
            report.render().contains("torn or truncated"),
            "{}",
            report.render()
        );
        fs::remove_dir_all(&root).ok();
    }

    #[test]
    fn verify_reports_a_corrupt_checkpoint_and_delta_epoch() {
        let root = temp_root("corrupt-index");
        let dir = write_pool(&root, ShardType::EventDag);
        fs::write(dir.join(INDEX_CHECKPOINT_FILE), b"bad checkpoint").unwrap();
        fs::write(dir.join("index.delta.0123456789abcdef"), b"bad delta").unwrap();
        let report = verify_database(&root).unwrap();
        assert!(!report.ok());
        let rendered = report.render();
        assert!(rendered.contains("index.checkpoint"), "{rendered}");
        assert!(
            rendered.contains("index.delta.0123456789abcdef"),
            "{rendered}"
        );
        fs::remove_dir_all(&root).ok();
    }

    #[test]
    fn verify_cli_parses_with_one_directory() {
        let matches = crate::build_cli()
            .try_get_matches_from(["mtxdb", "verify", "-d", "root"])
            .unwrap();
        assert_eq!(matches.subcommand_name(), Some("verify"));
        assert_eq!(
            matches
                .subcommand_matches("verify")
                .unwrap()
                .get_one::<String>("dir")
                .map(String::as_str),
            Some("root")
        );
    }

    #[test]
    fn verify_reports_a_corrupt_wal_without_writing() {
        let root = temp_root("corrupt-wal");
        DatabaseLayout::open(root.clone()).unwrap();
        let wal = root.join("wal.bin");
        fs::write(&wal, b"not a journal segment").unwrap();
        let before = fs::read(&wal).unwrap();
        let report = verify_database(&root).unwrap();
        assert!(!report.ok());
        assert!(report.render().contains("wal.bin"), "{}", report.render());
        assert_eq!(fs::read(&wal).unwrap(), before);
        fs::remove_dir_all(&root).ok();
    }
}
