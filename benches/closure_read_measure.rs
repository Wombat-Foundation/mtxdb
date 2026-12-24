//! Inline auth-closure read path versus CSR walk for one synthetic room.
//!
//! For each requested room size N, builds a synthetic room of N state events
//! (create, an interleaved power-levels chain, join-rules chain, and member
//! events citing the latest create/PL/join-rules plus the sender's previous
//! membership), writes:
//!
//! 1. one event record per event into the EventDag pool with its complete
//!    `BitmapSet` closure stored under metadata tag `0x12`; and
//! 2. the same room's AUTH rows into the State-pool CSR store.
//!
//! It then measures, with `point_random_mmap` enabled:
//!
//! - loading and decoding the inline closure from each event's pack record;
//! - reading the room's CSR AUTH rows and unioning bitmaps in memory.
//!
//! Both paths run cold (scratch files evicted with `posix_fadvise(DONTNEED)`
//! before each sample and a fresh open) and warm (after one unmeasured warm-up
//! pass on the same open).
//!
//! ```text
//! MTXDB_BENCH_ROOT=/path/on/the/drive/under/test \
//!   cargo bench --manifest-path ../mtxdb/benches/Cargo.toml --bench closure_read_measure
//! ```
//!
//! `MTXDB_CLOSURE_SIZES` overrides the room sizes (default `64,1000,5000`),
//! `MTXDB_CLOSURE_COLD_PASSES` / `MTXDB_CLOSURE_WARM_PASSES` the sample counts,
//! and `MTXDB_CLOSURE_BODY_BYTES` the synthetic event body size.
#![allow(
    clippy::arithmetic_side_effects,
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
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
use mtxdb::{BitmapSet, Database, DomainTag, PackfileStorage};
use rustix::fs::{fadvise, Advice};

const RECORD_COLLECTION: [u8; 16] = [0x5C; 16];
/// The synthetic room's CSR events scope, and therefore its closure domain.
const EVENT_SCOPE: [u8; 16] = [0x42; 16];
const AUTH_FAMILY: EdgeFamily = EdgeFamily::plain(2);
const FORMAT_VERSION: i32 = 10;
const EVENT_SCOPE_HEX: &str = "42424242424242424242424242424242";
const TAG_APPLICATION: u8 = 0x10;
const TAG_EVENT_ID: u8 = 0x11;
const TAG_AUTH_CLOSURE: u8 = 0x12;
const BASE64_URL: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-_";

fn env_usize(name: &str, default: usize) -> usize {
    std::env::var(name)
        .ok()
        .and_then(|value| value.parse().ok())
        .unwrap_or(default)
}

fn env_sizes(name: &str, default: &[usize]) -> Vec<usize> {
    std::env::var(name).map_or_else(
        |_| default.to_vec(),
        |value| {
            let sizes: Vec<usize> = value
                .split(',')
                .filter_map(|part| part.trim().parse().ok())
                .collect();
            if sizes.is_empty() {
                default.to_vec()
            } else {
                sizes
            }
        },
    )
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

fn open_db(root: &Path) -> Database {
    Database::open_with_policies(root.to_path_buf(), mtxdb::matrix_pool_policies())
        .expect("open benchmark database")
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum EventKind {
    Create,
    PowerLevels,
    JoinRules,
    Member,
}

#[derive(Debug)]
struct SizeStats {
    encoded_min: usize,
    encoded_median: usize,
    encoded_mean: f64,
    encoded_max: usize,
    added_min: usize,
    added_median: usize,
    added_mean: f64,
    added_max: usize,
    added_total: u64,
    bits_min: u64,
    bits_median: u64,
    bits_mean: f64,
    bits_max: u64,
    record_min: usize,
    record_median: usize,
    record_mean: f64,
    record_max: usize,
}

#[derive(Debug)]
struct RoomData {
    node_ids: Vec<NodeId>,
    expected: Vec<BitmapSet>,
    domain: DomainTag,
    pl_count: usize,
    jr_count: usize,
    sender_count: usize,
    stats: SizeStats,
}

fn median_usize(values: &mut [usize]) -> usize {
    values.sort_unstable();
    values.get(values.len() / 2).copied().unwrap_or(0)
}

fn median_u64(values: &mut [u64]) -> u64 {
    values.sort_unstable();
    values.get(values.len() / 2).copied().unwrap_or(0)
}

fn place_slot(
    preferred: usize,
    kinds: &mut [EventKind],
    used: &mut [bool],
    kind: EventKind,
) -> usize {
    let n = kinds.len();
    let mut pos = preferred.min(n - 1);
    while used[pos] {
        pos += 1;
    }
    if pos >= n {
        pos = preferred.min(n - 1);
        while used[pos] {
            pos -= 1;
        }
    }
    used[pos] = true;
    kinds[pos] = kind;
    pos
}

/// Build the synthetic state-event graph. Short ids are 1..=N in event order.
fn build_graph(n: usize) -> (Vec<EventKind>, Vec<Vec<u32>>, usize, usize, usize) {
    assert!(n >= 8, "synthetic room needs at least 8 events");
    let pl_count = (n / 20).clamp(2, 256).min(n.saturating_sub(2));
    let jr_count = (n / 200)
        .clamp(1, 8)
        .min(n.saturating_sub(pl_count + 1).max(1));
    let sender_count = (n / 16).clamp(4, 32);

    let mut kinds = vec![EventKind::Member; n];
    let mut used = vec![false; n];
    kinds[0] = EventKind::Create;
    used[0] = true;
    place_slot(1, &mut kinds, &mut used, EventKind::PowerLevels);
    for k in 1..pl_count {
        let preferred = 1 + (k * (n - 2)) / pl_count;
        place_slot(preferred, &mut kinds, &mut used, EventKind::PowerLevels);
    }
    for k in 0..jr_count {
        let preferred = if k == 0 {
            2
        } else {
            2 + (k * (n - 3)) / jr_count
        };
        place_slot(preferred, &mut kinds, &mut used, EventKind::JoinRules);
    }

    let mut auth: Vec<Vec<u32>> = vec![Vec::new(); n];
    let mut prev_pl: Option<u32> = None;
    let mut prev_jr: Option<u32> = None;
    let mut prev_member: Vec<Option<u32>> = vec![None; sender_count];
    let mut member_index = 0usize;

    for (index, kind) in kinds.iter().enumerate() {
        let short_id = (index + 1) as u32;
        if *kind == EventKind::Create {
            continue;
        }
        let mut targets = vec![1u32];
        match kind {
            EventKind::Create => {}
            EventKind::PowerLevels => {
                if let Some(parent) = prev_pl {
                    targets.push(parent);
                }
                if let Some(join_rules) = prev_jr {
                    targets.push(join_rules);
                }
                prev_pl = Some(short_id);
            }
            EventKind::JoinRules => {
                if let Some(parent) = prev_pl {
                    targets.push(parent);
                }
                if let Some(previous) = prev_jr {
                    targets.push(previous);
                }
                prev_jr = Some(short_id);
            }
            EventKind::Member => {
                let sender = member_index % sender_count;
                member_index += 1;
                if let Some(parent) = prev_pl {
                    targets.push(parent);
                }
                if let Some(join_rules) = prev_jr {
                    targets.push(join_rules);
                }
                if let Some(previous) = prev_member[sender] {
                    targets.push(previous);
                }
                prev_member[sender] = Some(short_id);
            }
        }
        targets.sort_unstable();
        targets.dedup();
        debug_assert!(
            targets.iter().all(|target| *target < short_id),
            "each auth target must precede its event"
        );
        auth[index] = targets;
    }
    (kinds, auth, pl_count, jr_count, sender_count)
}

/// Compute every event's closure from the in-memory AUTH adjacency, sharing a
/// memo across roots like a batch closure walk would.
fn compute_closures(auth: &[Vec<u32>], domain: DomainTag) -> Vec<BitmapSet> {
    let n = auth.len();
    let mut memo: Vec<Option<BitmapSet>> = vec![None; n];
    let mut out = Vec::with_capacity(n);
    for root in 1..=n as u32 {
        let root_index = (root - 1) as usize;
        if memo[root_index].is_none() {
            let mut stack: Vec<(u32, bool)> = vec![(root, false)];
            while let Some((id, finish)) = stack.pop() {
                let index = (id - 1) as usize;
                if finish {
                    if memo[index].is_some() {
                        continue;
                    }
                    let mut set = BitmapSet::new(domain);
                    for &target in &auth[index] {
                        set.insert(target);
                        let child = memo[(target - 1) as usize]
                            .as_ref()
                            .expect("target closure must be computed first");
                        set = set.union(child).expect("closure union");
                    }
                    memo[index] = Some(set);
                } else {
                    if memo[index].is_some() {
                        continue;
                    }
                    stack.push((id, true));
                    for &target in auth[index].iter().rev() {
                        if memo[(target - 1) as usize].is_none() {
                            stack.push((target, false));
                        }
                    }
                }
            }
        }
        out.push(
            memo[root_index]
                .as_ref()
                .expect("root closure computed")
                .clone(),
        );
    }
    out
}

fn synthetic_body(sequence: usize, target_len: usize) -> Vec<u8> {
    let event_id = format!("$e{sequence:06}:closure.example");
    let prefix = format!(
        "{{\"type\":\"m.room.member\",\"room_id\":\"!closure:example.org\",\"event_id\":\"{event_id}\",\"padding\":\""
    );
    let suffix = b"\"}";
    let fill = target_len.saturating_sub(prefix.len() + suffix.len());
    let mut body = Vec::with_capacity(prefix.len() + fill + suffix.len());
    body.extend_from_slice(prefix.as_bytes());
    let mut state = splitmix64(sequence as u64 ^ 0xA076_1D64_78BD_642F);
    for _ in 0..fill {
        state = splitmix64(state);
        body.push(BASE64_URL[(state & 63) as usize]);
    }
    body.extend_from_slice(suffix);
    body
}

fn encode_event_record(
    event_id: &str,
    application: &[u8],
    closure_bytes: &[u8],
    body: &[u8],
) -> Vec<u8> {
    let mut entries: Vec<(u8, &[u8])> = vec![
        (TAG_APPLICATION, application),
        (TAG_EVENT_ID, event_id.as_bytes()),
        (TAG_AUTH_CLOSURE, closure_bytes),
    ];
    entries.sort_by_key(|(tag, _)| *tag);
    let mut metadata = vec![1u8];
    for (tag, value) in entries {
        metadata.push(tag);
        metadata.extend_from_slice(&(value.len() as u32).to_be_bytes());
        metadata.extend_from_slice(value);
    }
    let mut out = Vec::with_capacity(8 + metadata.len() + body.len());
    out.extend_from_slice(&FORMAT_VERSION.to_be_bytes());
    out.extend_from_slice(&(metadata.len() as u32).to_be_bytes());
    out.extend_from_slice(&metadata);
    out.extend_from_slice(body);
    out
}

/// Locate tag 0x12 in an event record and decode its `BitmapSet` closure.
fn decode_closure_from_record(record: &[u8], domain: DomainTag) -> Result<BitmapSet, String> {
    if record.len() < 8 {
        return Err("truncated event record header".to_owned());
    }
    let format_version = i32::from_be_bytes(record[0..4].try_into().expect("fixed header"));
    if format_version < 0 {
        return Err("negative event record format version".to_owned());
    }
    let metadata_len = u32::from_be_bytes(record[4..8].try_into().expect("fixed header")) as usize;
    let metadata_end = 8usize
        .checked_add(metadata_len)
        .ok_or_else(|| "metadata length overflow".to_owned())?;
    if metadata_end > record.len() {
        return Err("truncated event record metadata".to_owned());
    }
    let metadata = &record[8..metadata_end];
    if metadata.first() != Some(&1) {
        return Err("unsupported metadata version".to_owned());
    }
    let mut offset = 1usize;
    let mut previous = None;
    let mut closure = None;
    while offset < metadata.len() {
        if offset + 5 > metadata.len() {
            return Err("truncated metadata entry header".to_owned());
        }
        let tag = metadata[offset];
        let length = u32::from_be_bytes(metadata[offset + 1..offset + 5].try_into().expect("fixed"))
            as usize;
        offset += 5;
        let value_end = offset
            .checked_add(length)
            .ok_or_else(|| "metadata value length overflow".to_owned())?;
        if value_end > metadata.len() {
            return Err("truncated metadata entry value".to_owned());
        }
        if previous.is_some_and(|previous| previous >= tag) {
            return Err("metadata tags out of order".to_owned());
        }
        previous = Some(tag);
        if tag == TAG_AUTH_CLOSURE {
            closure = Some(&metadata[offset..value_end]);
        }
        offset = value_end;
    }
    let bytes = closure.ok_or_else(|| "event record has no closure tag".to_owned())?;
    BitmapSet::decode_in_domain(bytes, domain).map_err(|error| error.to_string())
}

fn build_room(root: &Path, n: usize, body_bytes: usize) -> RoomData {
    let domain = DomainTag::for_scope(ShardType::State, &EVENT_SCOPE);
    let (_kinds, auth, pl_count, jr_count, sender_count) = build_graph(n);
    let expected = compute_closures(&auth, domain);
    let encoded: Vec<Vec<u8>> = expected
        .iter()
        .map(|closure| closure.encode().expect("encode closure"))
        .collect();

    let _ = fs::remove_dir_all(root);
    fs::create_dir_all(root).expect("create room scratch root");
    let db = open_db(root);

    let csr = CsrStore::open(db.layout(), ShardType::State);
    let rows: Vec<RowRecord> = auth
        .iter()
        .enumerate()
        .map(|(index, targets)| RowRecord {
            family: AUTH_FAMILY,
            owner: (index + 1) as u32,
            edges: targets
                .iter()
                .map(|target| Edge {
                    target: *target,
                    kind: 0,
                })
                .collect(),
        })
        .collect();
    {
        let writer = csr.writer(&db).expect("csr writer");
        for chunk in rows.chunks(1_000) {
            writer
                .append_rows(ScopeId(EVENT_SCOPE), chunk)
                .expect("append CSR auth rows");
        }
        writer.seal().expect("seal CSR auth rows");
    }

    let mut node_ids = Vec::with_capacity(n);
    let mut record_sizes = Vec::with_capacity(n);
    let mut bits: Vec<u64> = expected.iter().map(BitmapSet::len).collect();
    let encoded_sizes: Vec<usize> = encoded.iter().map(Vec::len).collect();
    let added_sizes: Vec<usize> = encoded.iter().map(|bytes| bytes.len() + 5).collect();
    let pack_store = db.pool(ShardType::EventDag);
    let mut batch = Vec::with_capacity(1_000);
    for (index, encoded_bytes) in encoded.iter().enumerate() {
        let event_id = format!("$e{index:06}:closure.example");
        let application = format!(
            "{{\"room_id\":\"!closure:example.org\",\"origin_server_ts\":{}}}",
            1_700_000_000_000u64 + index as u64
        )
        .into_bytes();
        let body = synthetic_body(index, body_bytes);
        let record = encode_event_record(&event_id, &application, encoded_bytes, &body);
        record_sizes.push(record.len());
        let node = node_id(index as u64);
        node_ids.push(node);
        batch.push((node, NodeData::new(Bytes::from(record))));
        if batch.len() == 1_000 || index + 1 == n {
            pack_store
                .put_many(&RECORD_COLLECTION, &batch)
                .expect("put event record pack batch");
            batch.clear();
        }
    }
    pack_store.sync_all().expect("sync event record packs");
    drop(db);

    let mean = |values: &[usize]| -> f64 {
        if values.is_empty() {
            0.0
        } else {
            values.iter().map(|value| *value as f64).sum::<f64>() / values.len() as f64
        }
    };
    let bits_mean = if bits.is_empty() {
        0.0
    } else {
        bits.iter().map(|value| *value as f64).sum::<f64>() / bits.len() as f64
    };
    let bits_max = bits.iter().copied().max().unwrap_or(0);
    let bits_min = bits.iter().copied().min().unwrap_or(0);
    let bits_median = median_u64(&mut bits);
    let stats = SizeStats {
        encoded_min: encoded_sizes.iter().copied().min().unwrap_or(0),
        encoded_median: median_usize(&mut encoded_sizes.clone()),
        encoded_mean: mean(&encoded_sizes),
        encoded_max: encoded_sizes.iter().copied().max().unwrap_or(0),
        added_min: added_sizes.iter().copied().min().unwrap_or(0),
        added_median: median_usize(&mut added_sizes.clone()),
        added_mean: mean(&added_sizes),
        added_max: added_sizes.iter().copied().max().unwrap_or(0),
        added_total: added_sizes.iter().map(|value| *value as u64).sum(),
        bits_min,
        bits_median,
        bits_mean,
        bits_max,
        record_min: record_sizes.iter().copied().min().unwrap_or(0),
        record_median: median_usize(&mut record_sizes.clone()),
        record_mean: mean(&record_sizes),
        record_max: record_sizes.iter().copied().max().unwrap_or(0),
    };

    RoomData {
        node_ids,
        expected,
        domain,
        pl_count,
        jr_count,
        sender_count,
        stats,
    }
}

#[derive(Debug, Clone, Copy)]
struct Sample {
    total: Duration,
    read: Duration,
    second: Duration,
    io: IoSnapshot,
}

struct MethodSummary {
    median_total_us: f64,
    best_total_us: f64,
    median_read_us: f64,
    median_second_us: f64,
    median_io_read: u64,
    best_io_read: u64,
    best_majflt: u64,
}

fn median_duration_us(samples: &[Sample], field: impl Fn(&Sample) -> Duration) -> f64 {
    let mut values: Vec<Duration> = samples.iter().map(field).collect();
    values.sort_unstable();
    values
        .get(values.len() / 2)
        .copied()
        .unwrap_or(Duration::ZERO)
        .as_secs_f64()
        * 1e6
}

fn summarize(samples: &[Sample]) -> MethodSummary {
    let median_total_us = median_duration_us(samples, |sample| sample.total);
    let best = samples
        .iter()
        .min_by_key(|sample| sample.total)
        .copied()
        .expect("at least one sample");
    let mut io_values: Vec<u64> = samples.iter().map(|sample| sample.io.read_bytes).collect();
    MethodSummary {
        median_total_us,
        best_total_us: best.total.as_secs_f64() * 1e6,
        median_read_us: median_duration_us(samples, |sample| sample.read),
        median_second_us: median_duration_us(samples, |sample| sample.second),
        median_io_read: median_u64(&mut io_values),
        best_io_read: best.io.read_bytes,
        best_majflt: best.io.majflt,
    }
}

fn pack_operation(
    store: &PackfileStorage,
    ids: &[NodeId],
    domain: DomainTag,
) -> (Vec<BitmapSet>, Duration, Duration, Duration) {
    let started = Instant::now();
    let records = store
        .get_many(&RECORD_COLLECTION, ids)
        .expect("read event record pack batch");
    let read = started.elapsed();
    let decode_started = Instant::now();
    let mut closures = Vec::with_capacity(records.len());
    for record in records {
        let record = record.expect("benchmark event record present");
        closures.push(
            decode_closure_from_record(&record.bytes, domain)
                .expect("decode inline closure from event record"),
        );
    }
    let decode = decode_started.elapsed();
    let total = started.elapsed();
    (closures, read, decode, total)
}

fn csr_operation(
    csr: &CsrStore,
    keys: &[(EdgeFamily, u32)],
    domain: DomainTag,
) -> (Vec<BitmapSet>, Duration, Duration, Duration) {
    let started = Instant::now();
    let rows = csr
        .read_rows(ScopeId(EVENT_SCOPE), keys)
        .expect("read CSR auth rows");
    let adjacency: Vec<Vec<u32>> = rows
        .into_iter()
        .map(|row| {
            row.expect("benchmark CSR auth row present")
                .into_iter()
                .map(|edge| edge.target)
                .collect()
        })
        .collect();
    let read = started.elapsed();
    let walk_started = Instant::now();
    let closures = compute_closures(&adjacency, domain);
    let walk = walk_started.elapsed();
    let total = started.elapsed();
    (closures, read, walk, total)
}

fn measure_pack(
    root: &Path,
    ids: &[NodeId],
    expected: &[BitmapSet],
    domain: DomainTag,
    passes: usize,
    warm: bool,
) -> MethodSummary {
    let mut samples = Vec::with_capacity(passes);
    if warm {
        evict_dir(root);
        let db = open_db(root);
        let store = db.pool(ShardType::EventDag);
        store.set_point_random_mmap(true);
        let (warm_closures, _, _, _) = pack_operation(store, ids, domain);
        assert!(
            warm_closures == expected,
            "warm-up inline closures must match the CSR walk"
        );
        for _ in 0..passes {
            let before = IoSnapshot::read();
            let (closures, read, decode, total) = pack_operation(store, ids, domain);
            let io = IoSnapshot::read().delta(before);
            assert!(
                closures == expected,
                "inline closures must match the CSR walk"
            );
            samples.push(Sample {
                total,
                read,
                second: decode,
                io,
            });
        }
        drop(db);
    } else {
        for _ in 0..passes {
            evict_dir(root);
            let db = open_db(root);
            let store = db.pool(ShardType::EventDag);
            store.set_point_random_mmap(true);
            evict_dir(root);
            let before = IoSnapshot::read();
            let (closures, read, decode, total) = pack_operation(store, ids, domain);
            let io = IoSnapshot::read().delta(before);
            assert!(
                closures == expected,
                "inline closures must match the CSR walk"
            );
            samples.push(Sample {
                total,
                read,
                second: decode,
                io,
            });
            drop(db);
        }
    }
    summarize(&samples)
}

fn measure_csr(
    root: &Path,
    keys: &[(EdgeFamily, u32)],
    expected: &[BitmapSet],
    domain: DomainTag,
    passes: usize,
    warm: bool,
) -> MethodSummary {
    let mut samples = Vec::with_capacity(passes);
    if warm {
        evict_dir(root);
        let db = open_db(root);
        let csr = CsrStore::open(db.layout(), ShardType::State);
        let (warm_closures, _, _, _) = csr_operation(&csr, keys, domain);
        assert!(
            warm_closures == expected,
            "warm-up CSR closures must match the inline closures"
        );
        for _ in 0..passes {
            let before = IoSnapshot::read();
            let (closures, read, walk, total) = csr_operation(&csr, keys, domain);
            let io = IoSnapshot::read().delta(before);
            assert!(
                closures == expected,
                "CSR closures must match the inline closures"
            );
            samples.push(Sample {
                total,
                read,
                second: walk,
                io,
            });
        }
        drop(db);
    } else {
        for _ in 0..passes {
            evict_dir(root);
            let db = open_db(root);
            db.pool(ShardType::State).set_point_random_mmap(true);
            let csr = CsrStore::open(db.layout(), ShardType::State);
            evict_dir(root);
            let before = IoSnapshot::read();
            let (closures, read, walk, total) = csr_operation(&csr, keys, domain);
            let io = IoSnapshot::read().delta(before);
            assert!(
                closures == expected,
                "CSR closures must match the inline closures"
            );
            samples.push(Sample {
                total,
                read,
                second: walk,
                io,
            });
            drop(db);
        }
    }
    summarize(&samples)
}

fn print_summary(label: &str, n: usize, mode: &str, passes: usize, summary: &MethodSummary) {
    let per_event = summary.median_total_us / n as f64;
    println!(
        "{label} n={n} mode={mode} passes={passes} median_total_us={:.1} best_total_us={:.1} per_event_us={per_event:.3} median_read_us={:.1} median_second_us={:.1} median_disk_read_bytes={} best_disk_read_bytes={} best_majflt={}",
        summary.median_total_us,
        summary.best_total_us,
        summary.median_read_us,
        summary.median_second_us,
        summary.median_io_read,
        summary.best_io_read,
        summary.best_majflt,
    );
}

fn main() {
    let base = std::env::var_os("MTXDB_BENCH_ROOT")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("/tmp"));
    fs::create_dir_all(&base).expect("create bench root");
    let run_root = base.join(format!("closure-read-measure-{}", std::process::id()));
    let _ = fs::remove_dir_all(&run_root);
    fs::create_dir_all(&run_root).expect("create closure bench scratch root");

    let sizes = env_sizes("MTXDB_CLOSURE_SIZES", &[64, 1000, 5000]);
    let cold_passes = env_usize("MTXDB_CLOSURE_COLD_PASSES", 3).max(1);
    let warm_passes = env_usize("MTXDB_CLOSURE_WARM_PASSES", 5).max(1);
    let body_bytes = env_usize("MTXDB_CLOSURE_BODY_BYTES", 768);

    println!(
        "ENV root={} run={} sizes={:?} cold_passes={} warm_passes={} body_bytes={} point_random_mmap=on",
        base.display(),
        run_root.display(),
        sizes,
        cold_passes,
        warm_passes,
        body_bytes
    );

    for n in sizes {
        let root = run_root.join(format!("n{n}"));
        let room = build_room(&root, n, body_bytes);
        println!(
            "SIZE n={} format_version={} pl={} join_rules={} members={} senders={} domain_scope={} closure_bits_min={} closure_bits_median={} closure_bits_mean={:.1} closure_bits_max={} encoded_min={} encoded_median={} encoded_mean={:.1} encoded_max={} added_min={} added_median={} added_mean={:.1} added_max={} added_total={} record_min={} record_median={} record_mean={:.1} record_max={}",
            n,
            FORMAT_VERSION,
            room.pl_count,
            room.jr_count,
            n - 1 - room.pl_count - room.jr_count,
            room.sender_count,
            EVENT_SCOPE_HEX,
            room.stats.bits_min,
            room.stats.bits_median,
            room.stats.bits_mean,
            room.stats.bits_max,
            room.stats.encoded_min,
            room.stats.encoded_median,
            room.stats.encoded_mean,
            room.stats.encoded_max,
            room.stats.added_min,
            room.stats.added_median,
            room.stats.added_mean,
            room.stats.added_max,
            room.stats.added_total,
            room.stats.record_min,
            room.stats.record_median,
            room.stats.record_mean,
            room.stats.record_max,
        );

        let keys: Vec<(EdgeFamily, u32)> =
            (1..=n as u32).map(|owner| (AUTH_FAMILY, owner)).collect();

        let pack_cold = measure_pack(
            &root,
            &room.node_ids,
            &room.expected,
            room.domain,
            cold_passes,
            false,
        );
        print_summary("PACK", n, "cold", cold_passes, &pack_cold);
        let csr_cold = measure_csr(
            &root,
            &keys,
            &room.expected,
            room.domain,
            cold_passes,
            false,
        );
        print_summary("CSR", n, "cold", cold_passes, &csr_cold);
        println!(
            "COMPARE n={n} mode=cold pack_median_us={:.1} csr_median_us={:.1} csr_over_pack={:.2} pack_over_csr={:.2}",
            pack_cold.median_total_us,
            csr_cold.median_total_us,
            csr_cold.median_total_us / pack_cold.median_total_us.max(1e-9),
            pack_cold.median_total_us / csr_cold.median_total_us.max(1e-9)
        );

        let pack_warm = measure_pack(
            &root,
            &room.node_ids,
            &room.expected,
            room.domain,
            warm_passes,
            true,
        );
        print_summary("PACK", n, "warm", warm_passes, &pack_warm);
        let csr_warm = measure_csr(&root, &keys, &room.expected, room.domain, warm_passes, true);
        print_summary("CSR", n, "warm", warm_passes, &csr_warm);
        println!(
            "COMPARE n={n} mode=warm pack_median_us={:.1} csr_median_us={:.1} csr_over_pack={:.2} pack_over_csr={:.2}",
            pack_warm.median_total_us,
            csr_warm.median_total_us,
            csr_warm.median_total_us / pack_warm.median_total_us.max(1e-9),
            pack_warm.median_total_us / csr_warm.median_total_us.max(1e-9)
        );
    }

    if std::env::var_os("MTXDB_CLOSURE_KEEP").is_none() {
        let _ = fs::remove_dir_all(&run_root);
    }
}
