//! Cold-read measurement for the Synapse point-read path and CSR auth rows.
//!
//! Builds scratch data under `MTXDB_BENCH_ROOT` (put it on the drive under
//! test), then measures, with the page cache evicted before every sample:
//!
//! 1. a scattered `get_many` batch through the writable "main" open and the
//!    read-only "worker" open, with `point_random_mmap` off and on;
//! 2. a scattered batch of `AUTH` rows read from a sealed CSR segment.
//!
//! Each sample reports `/proc/self/io` `read_bytes` (actual storage reads),
//! major faults, wall time, and the bytes the caller needed.
//!
//! ```text
//! MTXDB_BENCH_ROOT=/run/media/.../mtxdb-bench-scratch \
//!   cargo bench --manifest-path ../mtxdb/benches/Cargo.toml --bench cold_read_measure
//! ```
//!
//! Eviction uses `posix_fadvise(DONTNEED)` on every scratch file while the
//! store is closed; no root is required.
#![allow(
    clippy::arithmetic_side_effects,
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::pedantic,
    clippy::print_stdout,
    clippy::uninlined_format_args
)]

use std::fs::{self, File};
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use bytes::Bytes;
use mtxdb::csr::store::{CsrStore, RowRecord, ScopeId};
use mtxdb::csr::{Edge, EdgeFamily};
use mtxdb::layout::ShardType;
use mtxdb::storage::{NodeData, NodeId, StorageEngine};
use mtxdb::{Database, DatabaseLayout, PackfileStorage};
use rustix::fs::{fadvise, Advice};

const COLLECTION: [u8; 16] = [0x5A; 16];

fn env_usize(name: &str, default: usize) -> usize {
    std::env::var(name)
        .ok()
        .and_then(|value| value.parse().ok())
        .unwrap_or(default)
}

fn env_u64(name: &str, default: u64) -> u64 {
    std::env::var(name)
        .ok()
        .and_then(|value| value.parse().ok())
        .unwrap_or(default)
}

fn splitmix64(mut value: u64) -> u64 {
    value = value.wrapping_add(0x9E37_79B9_7F4A_7C15);
    value = (value ^ (value >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    value = (value ^ (value >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    value ^ (value >> 31)
}

fn node_id(sequence: u64) -> NodeId {
    let mut id = [0u8; 16];
    id[..8].copy_from_slice(&splitmix64(sequence).to_be_bytes());
    id[8..].copy_from_slice(&splitmix64(sequence ^ 0x9E37_79B9_7F4A_7C15).to_be_bytes());
    id
}

/// Deterministic sample of record indices spread across the collection.
fn sample_indices(total: usize, count: usize) -> Vec<usize> {
    let mut out: Vec<usize> = (0..count)
        .map(|i| {
            let spread = ((i as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)
                ^ splitmix64(i as u64 + 0xC0FFEE))
                % total as u64;
            spread as usize
        })
        .collect();
    out.sort_unstable();
    out.dedup();
    out
}

#[derive(Debug, Clone, Copy, Default)]
struct IoSnapshot {
    read_bytes: u64,
    syscr: u64,
    rchar: u64,
    majflt: u64,
}

impl IoSnapshot {
    fn read() -> Self {
        let io = fs::read_to_string("/proc/self/io").unwrap_or_default();
        let field = |prefix: &str| -> u64 {
            io.lines()
                .find_map(|line| line.strip_prefix(prefix))
                .and_then(|value| value.trim().parse().ok())
                .unwrap_or(0)
        };
        let stat = fs::read_to_string("/proc/self/stat").unwrap_or_default();
        let majflt = stat
            .rsplit_once(')')
            .and_then(|(_, rest)| rest.split_whitespace().nth(9))
            .and_then(|value| value.parse().ok())
            .unwrap_or(0);
        Self {
            read_bytes: field("read_bytes:"),
            syscr: field("syscr:"),
            rchar: field("rchar:"),
            majflt,
        }
    }

    fn delta(self, earlier: Self) -> Self {
        Self {
            read_bytes: self.read_bytes.saturating_sub(earlier.read_bytes),
            syscr: self.syscr.saturating_sub(earlier.syscr),
            rchar: self.rchar.saturating_sub(earlier.rchar),
            majflt: self.majflt.saturating_sub(earlier.majflt),
        }
    }
}

fn walk_files(dir: &Path, out: &mut Vec<PathBuf>) {
    if let Ok(entries) = fs::read_dir(dir) {
        for entry in entries.flatten() {
            let path = entry.path();
            if path.is_dir() {
                walk_files(&path, out);
            } else if path.is_file() {
                out.push(path);
            }
        }
    }
}

fn evict_dir(dir: &Path) -> usize {
    let mut files = Vec::new();
    walk_files(dir, &mut files);
    let mut evicted = 0usize;
    for path in &files {
        if let Ok(file) = File::open(path) {
            if fadvise(&file, 0, None, Advice::DontNeed).is_ok() {
                evicted += 1;
            }
        }
    }
    evicted
}

fn dir_bytes(dir: &Path) -> u64 {
    let mut files = Vec::new();
    walk_files(dir, &mut files);
    files
        .into_iter()
        .filter_map(|path| fs::metadata(path).ok())
        .map(|meta| meta.len())
        .sum()
}

fn payload(sequence: u64, len: usize) -> NodeData {
    let mut bytes = vec![0u8; len];
    let seed = splitmix64(sequence);
    for (index, chunk) in bytes.chunks_mut(8).enumerate() {
        let value = splitmix64(seed ^ index as u64);
        let copy = chunk.len().min(8);
        chunk[..copy].copy_from_slice(&value.to_le_bytes()[..copy]);
    }
    NodeData::new(Bytes::from(bytes))
}

fn measure_pack(
    root: &Path,
    collection: &[u8; 16],
    ids: &[NodeId],
    needed: u64,
    batch: usize,
    passes: usize,
) {
    for path_kind in ["main", "worker"] {
        for policy_name in ["off", "on"] {
            let mut samples = Vec::new();
            let mut last_needed = 0u64;
            let mut found_last = 0usize;
            for _ in 0..passes {
                evict_dir(root);
                let db = Database::open(root.to_path_buf()).expect("open db");
                let (result, elapsed, io, needed_bytes) = if path_kind == "main" {
                    let store = db.pool(ShardType::State);
                    store.set_point_random_mmap(policy_name == "on");
                    evict_dir(root);
                    let before = IoSnapshot::read();
                    let started = Instant::now();
                    let result = store.get_many(collection, ids).expect("main get_many");
                    let elapsed = started.elapsed();
                    let io = IoSnapshot::read().delta(before);
                    (result, elapsed, io, needed)
                } else {
                    let layout = DatabaseLayout::open(root.to_path_buf()).expect("layout");
                    let pool_dir = layout.pool_path(ShardType::State);
                    let store = PackfileStorage::open_read_committed_shared(
                        pool_dir,
                        layout.shared_wal_path(),
                        ShardType::State,
                    )
                    .expect("worker open");
                    store.set_point_random_mmap(policy_name == "on");
                    evict_dir(root);
                    let before = IoSnapshot::read();
                    let started = Instant::now();
                    let result = store.get_many(collection, ids).expect("worker get_many");
                    let elapsed = started.elapsed();
                    let io = IoSnapshot::read().delta(before);
                    (result, elapsed, io, needed)
                };
                found_last = result.iter().filter(|value| value.is_some()).count();
                last_needed = needed_bytes;
                samples.push((elapsed, io));
            }
            let median_us = median_us(
                &mut samples
                    .iter()
                    .map(|(elapsed, _)| *elapsed)
                    .collect::<Vec<_>>(),
            );
            let best = samples.iter().min_by_key(|(elapsed, _)| *elapsed).unwrap();
            let last_io = samples.last().map(|(_, io)| *io).unwrap_or_default();
            println!(
                "PACK path={path_kind} policy={policy_name} batch={batch} found={found_last} needed_bytes={last_needed} median_us={median_us:.1} best_us={:.1} best_disk_read_bytes={} best_majflt={} last_disk_read_bytes={} last_syscr={} last_rchar={}",
                best.0.as_secs_f64() * 1e6,
                best.1.read_bytes,
                best.1.majflt,
                last_io.read_bytes,
                last_io.syscr,
                last_io.rchar,
            );
        }
    }
}

fn median_us(samples: &mut [Duration]) -> f64 {
    samples.sort_unstable();
    samples
        .get(samples.len() / 2)
        .copied()
        .unwrap_or(Duration::ZERO)
        .as_secs_f64()
        * 1e6
}

fn build_pack(root: &Path, records: usize, payload_len: usize) -> (Vec<NodeId>, u64, u64) {
    let db = Database::open(root.to_path_buf()).expect("open db");
    let store = db.pool(ShardType::State);
    let chunk = 2_000usize;
    let mut written = 0usize;
    while written < records {
        let end = (written + chunk).min(records);
        let pairs: Vec<(NodeId, NodeData)> = (written..end)
            .map(|sequence| {
                (
                    node_id(sequence as u64),
                    payload(sequence as u64, payload_len),
                )
            })
            .collect();
        store
            .put_many(&COLLECTION, &pairs)
            .expect("put_many pack records");
        written = end;
    }
    store.sync_all().expect("sync pack");
    let sizes: u64 = dir_bytes(root);
    drop(db);
    let all_ids: Vec<NodeId> = (0..records)
        .map(|sequence| node_id(sequence as u64))
        .collect();
    let needed = records as u64 * payload_len as u64;
    (all_ids, sizes, needed)
}

fn measure_csr(root: &Path, rows: usize, edges_per_row: usize, batch: usize, passes: usize) {
    let store = CsrStore::open(
        &DatabaseLayout::open(root.to_path_buf()).expect("layout"),
        ShardType::State,
    );
    {
        let db = Database::open(root.to_path_buf()).expect("open db");
        let writer = store.writer(&db).expect("csr writer");
        let scope = ScopeId(COLLECTION);
        let family = EdgeFamily::plain(2);
        let chunk = 1_000usize;
        let mut written = 0usize;
        while written < rows {
            let end = (written + chunk).min(rows);
            let records: Vec<RowRecord> = (written..end)
                .map(|owner| RowRecord {
                    family,
                    owner: owner as u32,
                    edges: (0..edges_per_row)
                        .map(|k| Edge {
                            target: ((owner * 7 + k * 13 + 1) % rows) as u32,
                            kind: 0,
                        })
                        .collect(),
                })
                .collect();
            writer
                .append_rows(scope, &records)
                .expect("append csr rows");
            written = end;
        }
        writer.seal().expect("seal csr");
        drop(db);
    }
    let scope = ScopeId(COLLECTION);
    let family = EdgeFamily::plain(2);
    let indices = sample_indices(rows, batch);
    let keys: Vec<(EdgeFamily, u32)> = indices
        .iter()
        .map(|&owner| (family, owner as u32))
        .collect();
    let row_needed = rows_batch_needed(edges_per_row, keys.len());

    // One cold whole-family read for context.
    {
        evict_dir(root);
        let db = Database::open(root.to_path_buf()).expect("open db");
        let store = CsrStore::open(db.layout(), ShardType::State);
        evict_dir(root);
        let before = IoSnapshot::read();
        let started = Instant::now();
        let read = store.read_family(scope, family).expect("read_family");
        let elapsed = started.elapsed();
        let io = IoSnapshot::read().delta(before);
        assert_eq!(
            read.len(),
            rows,
            "read_family must return one row per requested row"
        );
        println!(
            "CSR whole_family rows={} needed_bytes={} us={:.1} disk_read_bytes={} majflt={} syscr={}",
            read.len(),
            rows as u64 * edges_per_row as u64 * 6,
            elapsed.as_secs_f64() * 1e6,
            io.read_bytes,
            io.majflt,
            io.syscr
        );
        drop(db);
    }

    let mut samples = Vec::new();
    for _ in 0..passes {
        evict_dir(root);
        let db = Database::open(root.to_path_buf()).expect("open db");
        let store = CsrStore::open(db.layout(), ShardType::State);
        evict_dir(root);
        let before = IoSnapshot::read();
        let started = Instant::now();
        let found = store.read_rows(scope, &keys).expect("read_rows");
        let elapsed = started.elapsed();
        let io = IoSnapshot::read().delta(before);
        assert_eq!(
            found.len(),
            keys.len(),
            "read_rows must return one result per requested key"
        );
        assert!(
            found.iter().all(Option::is_some),
            "every requested row must be present"
        );
        samples.push((elapsed, io));
        drop(db);
    }
    let mut durations: Vec<Duration> = samples.iter().map(|(elapsed, _)| *elapsed).collect();
    let median_us = median_us(&mut durations);
    let best = samples.iter().min_by_key(|(elapsed, _)| *elapsed).unwrap();
    let last_io = samples.last().map(|(_, io)| *io).unwrap_or_default();
    println!(
        "CSR batch rows={} batch={} needed_edge_bytes={} median_us={median_us:.1} best_us={:.1} best_disk_read_bytes={} best_majflt={} last_disk_read_bytes={} last_syscr={} last_rchar={}",
        rows,
        keys.len(),
        row_needed,
        best.0.as_secs_f64() * 1e6,
        best.1.read_bytes,
        best.1.majflt,
        last_io.read_bytes,
        last_io.syscr,
        last_io.rchar,
    );
}

fn rows_batch_needed(edges_per_row: usize, rows: usize) -> u64 {
    // Per-row payload: 16-byte record header, 4-byte edge count, then 6-byte
    // edges. Directory and scope index overhead are not counted.
    rows as u64 * (20 + edges_per_row as u64 * 6)
}

fn main() {
    let base = std::env::var_os("MTXDB_BENCH_ROOT")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("/tmp"));
    fs::create_dir_all(&base).expect("bench root");
    let stamp = format!("cold-read-measure-{}", std::process::id());
    let pack_root = base.join(format!("{stamp}-pack"));
    let csr_root = base.join(format!("{stamp}-csr"));
    let _ = fs::remove_dir_all(&pack_root);
    let _ = fs::remove_dir_all(&csr_root);
    fs::create_dir_all(&pack_root).expect("pack root");
    fs::create_dir_all(&csr_root).expect("csr root");

    let records = env_usize("MTXDB_COLD_RECORDS", 40_000);
    let payload_len = env_usize("MTXDB_COLD_PAYLOAD", 4096);
    let batch = env_usize("MTXDB_COLD_BATCH", 64);
    let passes = env_usize("MTXDB_COLD_PASSES", 5).max(1);

    println!(
        "ENV root={} records={records} payload={payload_len} batch={batch} passes={passes}",
        base.display()
    );
    let (all_ids, pack_bytes, record_bytes) = build_pack(&pack_root, records, payload_len);
    println!("PACK built files_bytes={pack_bytes} record_payload_bytes={record_bytes}");
    let indices = sample_indices(records, batch);
    let ids: Vec<NodeId> = indices.iter().map(|&index| all_ids[index]).collect();
    let needed = ids.len() as u64 * payload_len as u64;
    measure_pack(&pack_root, &COLLECTION, &ids, needed, ids.len(), passes);

    let csr_rows = env_u64("MTXDB_COLD_CSR_ROWS", 100_000) as usize;
    let csr_edges = env_usize("MTXDB_COLD_CSR_EDGES", 10);
    {
        let db = Database::open(csr_root.clone()).expect("open csr root");
        drop(db);
    }
    println!(
        "CSR building rows={csr_rows} edges_per_row={csr_edges} files_before={}",
        dir_bytes(&csr_root)
    );
    measure_csr(&csr_root, csr_rows, csr_edges, batch, passes);
    println!("CSR files_after={}", dir_bytes(&csr_root));

    if std::env::var_os("MTXDB_COLD_KEEP").is_none() {
        let _ = fs::remove_dir_all(&pack_root);
        let _ = fs::remove_dir_all(&csr_root);
    }
}
