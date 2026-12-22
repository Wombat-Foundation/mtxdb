//! A/B storage-layout benchmark for the state-overlay decision.
//!
//! Compares two ways to persist the mutation overlay above a materialized
//! state root:
//!
//! - `ordered-log`: one payload record per commit, plus one entry in an
//!   `OrderedIndex` keyed `(base_root, branch, seq)`. A read pages the branch
//!   prefix and fetches the payload records with `get_many`.
//! - `delta-chain`: one record per commit carrying its previous delta id and
//!   the changes inline. A read walks the chain back to the base and applies
//!   the records oldest-first.
//!
//! The base CHAMP itself is not written here. It is common to both layouts and
//! is only named by id, so the numbers isolate the overlay write/read cost.
//! Cache is warm; these are layout and call-count measurements, not cold-disk
//! byte measurements.
//!
//! Run with:
//!
//! ```text
//! cargo bench --manifest-path benches/Cargo.toml --bench state_overlay
//! ```
//!
//! Environment:
//! - `MTXDB_OVERLAY_COMMITS` (default 256)
//! - `MTXDB_OVERLAY_MUTATIONS` (default 16)
//! - `MTXDB_OVERLAY_BASE_KEYS` (default 10000)
//! - `MTXDB_OVERLAY_READS` (default 20)
//! - `MTXDB_BENCH_ROOT` (scratch root override)

#![allow(
    clippy::arithmetic_side_effects,
    clippy::cast_precision_loss,
    clippy::pedantic
)]

use std::collections::BTreeMap;
use std::fs;
use std::hint::black_box;
use std::ops::Bound;
use std::path::PathBuf;
use std::time::Instant;

use bytes::Bytes;
use mtxdb::ordered_index::{OrderedIndex, ScopedSeqKey};
use mtxdb::packfile::storage::RuntimeStats;
use mtxdb::storage::{NodeData, NodeId, StorageEngine};
use mtxdb::{Database, PackfileStorage, ShardType};

const DELTAS: [u8; 16] = *b"state-overlay-dl";
const INDEX_NAME: &str = "state-overlay-log";
const BASE_ROOT: [u8; 16] = [0x42; 16];
const PAGE_LIMIT: usize = 256;

type Overlay = BTreeMap<u64, Option<u64>>;
type BenchResult<T> = Result<T, Box<dyn std::error::Error>>;

fn env_usize(name: &str, default: usize) -> usize {
    std::env::var(name)
        .ok()
        .and_then(|value| value.parse().ok())
        .unwrap_or(default)
}

fn node_id(seed: u64) -> NodeId {
    let mut id = [0; 16];
    id[..8].copy_from_slice(&seed.to_be_bytes());
    id[8..].copy_from_slice(&seed.wrapping_mul(0x9E37_79B9_7F4A_7C15).to_be_bytes());
    id
}

fn branch_scope(branch: u16) -> [u8; 16] {
    let mut scope = BASE_ROOT;
    scope[..2].copy_from_slice(&branch.to_be_bytes());
    scope
}

fn end_key(seq: u64, branch: u16) -> ScopedSeqKey {
    ScopedSeqKey::new(
        branch_scope(branch),
        i64::try_from(seq).expect("sequence fits i64"),
        i64::MAX,
        [0xff; 16],
        [0xff; 32],
    )
}

fn key_for(seq: u64, branch: u16, payload: NodeId) -> ScopedSeqKey {
    ScopedSeqKey::new(
        branch_scope(branch),
        i64::try_from(seq).expect("sequence fits i64"),
        0,
        payload,
        [0; 32],
    )
}

fn encode_changes(changes: &[(u64, Option<u64>)]) -> Vec<u8> {
    let mut out = Vec::with_capacity(4 + changes.len().saturating_mul(17));
    out.extend_from_slice(
        &u32::try_from(changes.len())
            .expect("change count fits u32")
            .to_be_bytes(),
    );
    for (key, value) in changes {
        out.push(u8::from(value.is_some()));
        out.extend_from_slice(&key.to_be_bytes());
        out.extend_from_slice(&value.unwrap_or(0).to_be_bytes());
    }
    out
}

fn decode_changes(bytes: &[u8]) -> Overlay {
    assert!(bytes.len() >= 4, "change payload has a length prefix");
    let count = u32::from_be_bytes(bytes[..4].try_into().expect("four-byte count")) as usize;
    let mut changes = BTreeMap::new();
    let mut offset = 4;
    for _ in 0..count {
        let present = bytes[offset] != 0;
        offset += 1;
        let key = u64::from_be_bytes(bytes[offset..offset + 8].try_into().expect("key"));
        offset += 8;
        let value = u64::from_be_bytes(bytes[offset..offset + 8].try_into().expect("value"));
        offset += 8;
        changes.insert(key, present.then_some(value));
    }
    assert_eq!(offset, bytes.len(), "change payload has no trailing bytes");
    changes
}

fn encode_chain_record(previous: NodeId, changes: &[(u64, Option<u64>)]) -> Vec<u8> {
    let encoded = encode_changes(changes);
    let mut out = Vec::with_capacity(16 + encoded.len());
    out.extend_from_slice(&previous);
    out.extend_from_slice(&encoded);
    out
}

fn decode_chain_record(bytes: &[u8]) -> (NodeId, Overlay) {
    assert!(bytes.len() >= 16, "chain record carries a predecessor");
    let mut previous = [0; 16];
    previous.copy_from_slice(&bytes[..16]);
    (previous, decode_changes(&bytes[16..]))
}

#[derive(Clone, Copy, Default)]
struct Counter {
    get_calls: u64,
    get_many_calls: u64,
    get_many_records: u64,
    candidate_reads: u64,
    candidate_frame_bytes: u64,
    span_bytes: u64,
    put_records: u64,
    put_bytes: u64,
}

impl Counter {
    fn from_stats(stats: &RuntimeStats) -> Self {
        Self {
            get_calls: stats.get_calls,
            get_many_calls: stats.get_many_calls,
            get_many_records: stats.get_many_records,
            candidate_reads: stats.candidate_reads,
            candidate_frame_bytes: stats.candidate_frame_bytes,
            span_bytes: stats.read_many_span_bytes,
            put_records: stats.put_calls.saturating_add(stats.put_many_records),
            put_bytes: stats.put_bytes.saturating_add(stats.put_many_bytes),
        }
    }

    fn since(self, before: Self) -> Self {
        Self {
            get_calls: self.get_calls - before.get_calls,
            get_many_calls: self.get_many_calls - before.get_many_calls,
            get_many_records: self.get_many_records - before.get_many_records,
            candidate_reads: self.candidate_reads - before.candidate_reads,
            candidate_frame_bytes: self.candidate_frame_bytes - before.candidate_frame_bytes,
            span_bytes: self.span_bytes - before.span_bytes,
            put_records: self.put_records - before.put_records,
            put_bytes: self.put_bytes - before.put_bytes,
        }
    }

    fn read_records(self) -> u64 {
        self.get_calls.saturating_add(self.get_many_records)
    }

    fn read_calls(self) -> u64 {
        self.get_calls.saturating_add(self.get_many_calls)
    }
}

fn snapshot(store: &PackfileStorage) -> Counter {
    Counter::from_stats(&store.stats())
}

fn duration_stats(samples: &mut [u128]) -> (u128, u128) {
    samples.sort_unstable();
    let n = samples.len();
    if n == 0 {
        return (0, 0);
    }
    let p50 = samples[n / 2];
    let p95 = samples[(n.saturating_sub(1)).saturating_mul(95) / 100];
    (p50, p95)
}

fn workload(base_keys: usize, commits: usize, mutations: usize) -> Vec<Vec<(u64, Option<u64>)>> {
    let mut out = Vec::with_capacity(commits);
    let base = u64::try_from(base_keys.max(1)).expect("base key count fits u64");
    for commit in 0..commits {
        let mut changes = Vec::with_capacity(mutations);
        for offset in 0..mutations {
            let key = (u64::try_from(commit)
                .expect("commit fits u64")
                .saturating_mul(7919)
                .saturating_add(u64::try_from(offset).expect("offset fits u64")))
                % base;
            let value = u64::try_from(commit)
                .expect("commit fits u64")
                .saturating_mul(1_000_000)
                .saturating_add(u64::try_from(offset).expect("offset fits u64"));
            let deleted = commit % 17 == 0 && offset % 5 == 0;
            changes.push((key, (!deleted).then_some(value)));
        }
        out.push(changes);
    }
    out
}

fn write_ordered(
    db: &Database,
    branch: u16,
    seq: u64,
    changes: &[(u64, Option<u64>)],
) -> BenchResult<NodeId> {
    let store = db.pool(ShardType::State);
    let payload = node_id(seq.saturating_add(1).saturating_mul(2));
    let txn = db.begin_transaction();
    txn.put(
        ShardType::State,
        DELTAS,
        payload,
        &NodeData::new(Bytes::from(encode_changes(changes))),
    )?;
    let index = OrderedIndex::<_, ScopedSeqKey>::open(store.as_ref(), INDEX_NAME);
    index.stage_append(&txn, ShardType::State, &[key_for(seq, branch, payload)])?;
    txn.commit()?;
    Ok(payload)
}

fn read_ordered(
    db: &Database,
    branch: u16,
    through: u64,
) -> BenchResult<(Overlay, u64)> {
    let store = db.pool(ShardType::State);
    let index = OrderedIndex::<_, ScopedSeqKey>::open(store.as_ref(), INDEX_NAME);
    let prefix = branch_scope(branch);
    let end = end_key(through, branch);
    let mut ids = Vec::new();
    let mut cursor = None;
    loop {
        let page = index.page_range(
            &prefix,
            cursor.as_ref(),
            true,
            PAGE_LIMIT,
            Bound::Included(end),
        )?;
        if page.entries.is_empty() {
            break;
        }
        ids.extend(page.entries.iter().map(|entry| entry.id));
        match page.next_cursor {
            Some(next) => cursor = Some(next),
            None => break,
        }
    }
    let records = store.get_many_bytes(&DELTAS, &ids)?;
    let mut state = BTreeMap::new();
    let mut payload_bytes = 0_u64;
    for record in records {
        let bytes = record.ok_or("ordered-log payload disappeared")?;
        payload_bytes = payload_bytes.saturating_add(u64::try_from(bytes.len()).unwrap_or(u64::MAX));
        for (key, value) in decode_changes(&bytes) {
            state.insert(key, value);
        }
    }
    Ok((state, payload_bytes))
}

fn write_chain(
    db: &Database,
    seq: u64,
    previous: NodeId,
    changes: &[(u64, Option<u64>)],
) -> BenchResult<NodeId> {
    let id = node_id(seq.saturating_add(1).saturating_mul(2).saturating_add(1));
    let txn = db.begin_transaction();
    txn.put(
        ShardType::State,
        DELTAS,
        id,
        &NodeData::new(Bytes::from(encode_chain_record(previous, changes))),
    )?;
    txn.commit()?;
    Ok(id)
}

fn read_chain(
    db: &Database,
    tail: NodeId,
    base: NodeId,
) -> BenchResult<(Overlay, u64)> {
    let store = db.pool(ShardType::State);
    let mut records = Vec::new();
    let mut payload_bytes = 0_u64;
    let mut current = tail;
    while current != base {
        let record = store
            .get(&DELTAS, &current)?
            .ok_or("delta-chain record disappeared")?;
        payload_bytes = payload_bytes
            .saturating_add(u64::try_from(record.bytes.len()).unwrap_or(u64::MAX));
        let (previous, changes) = decode_chain_record(&record.bytes);
        records.push(changes);
        current = previous;
    }
    let mut state = BTreeMap::new();
    for changes in records.into_iter().rev() {
        for (key, value) in changes {
            state.insert(key, value);
        }
    }
    Ok((state, payload_bytes))
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let commits = env_usize("MTXDB_OVERLAY_COMMITS", 256).max(1);
    let mutations = env_usize("MTXDB_OVERLAY_MUTATIONS", 16).max(1);
    let base_keys = env_usize("MTXDB_OVERLAY_BASE_KEYS", 10_000).max(1);
    let reads = env_usize("MTXDB_OVERLAY_READS", 20).max(1);
    let root = std::env::var("MTXDB_BENCH_ROOT")
        .map(PathBuf::from)
        .unwrap_or_else(|_| PathBuf::from("/tmp/mtxdb-state-overlay"));
    let ordered_dir = root.join("ordered");
    let chain_dir = root.join("chain");
    let _ = fs::remove_dir_all(&root);
    fs::create_dir_all(&ordered_dir)?;
    fs::create_dir_all(&chain_dir)?;

    let changes = workload(base_keys, commits, mutations);
    let through = u64::try_from(commits.saturating_sub(1)).expect("commit count fits u64");
    let base = node_id(0);

    println!(
        "BENCH state-overlay commits={commits} mutations={mutations} base_keys={base_keys} reads={reads}"
    );

    // Ordered snapshot log.
    let ordered_db = Database::open(ordered_dir)?;
    let ordered_store = ordered_db.pool(ShardType::State);
    ordered_store.set_stats_enabled(true);
    let mut ordered_write_samples = Vec::with_capacity(commits);
    let mut ordered_ids = Vec::with_capacity(commits);
    let ordered_before = snapshot(ordered_store);
    for (seq, commit) in changes.iter().enumerate() {
        let seq = u64::try_from(seq).expect("sequence fits u64");
        let start = Instant::now();
        ordered_ids.push(write_ordered(&ordered_db, 1, seq, commit)?);
        ordered_write_samples.push(start.elapsed().as_nanos());
    }
    let ordered_write = snapshot(ordered_store).since(ordered_before);
    let (ordered_write_p50, ordered_write_p95) = duration_stats(&mut ordered_write_samples);

    let (ordered_expected, _) = read_ordered(&ordered_db, 1, through)?;
    assert!(!ordered_expected.is_empty(), "ordered-log read is empty");
    let mut ordered_read_samples = Vec::with_capacity(reads);
    let ordered_read_before = snapshot(ordered_store);
    let mut ordered_payload_bytes = 0_u64;
    for _ in 0..reads {
        let start = Instant::now();
        let (state, payload_bytes) = read_ordered(&ordered_db, 1, through)?;
        black_box(state.len());
        ordered_payload_bytes = ordered_payload_bytes.saturating_add(payload_bytes);
        ordered_read_samples.push(start.elapsed().as_nanos());
    }
    let ordered_read = snapshot(ordered_store).since(ordered_read_before);
    let (ordered_read_p50, ordered_read_p95) = duration_stats(&mut ordered_read_samples);

    // Immutable delta chain.
    let chain_db = Database::open(chain_dir)?;
    let chain_store = chain_db.pool(ShardType::State);
    chain_store.set_stats_enabled(true);
    let mut chain_write_samples = Vec::with_capacity(commits);
    let mut chain_tails = Vec::with_capacity(commits);
    let chain_before = snapshot(chain_store);
    let mut tail = base;
    for (seq, commit) in changes.iter().enumerate() {
        let seq = u64::try_from(seq).expect("sequence fits u64");
        let start = Instant::now();
        tail = write_chain(&chain_db, seq, tail, commit)?;
        chain_tails.push(tail);
        chain_write_samples.push(start.elapsed().as_nanos());
    }
    let chain_write = snapshot(chain_store).since(chain_before);
    let (chain_write_p50, chain_write_p95) = duration_stats(&mut chain_write_samples);

    let (chain_expected, _) = read_chain(&chain_db, tail, base)?;
    assert_eq!(
        ordered_expected, chain_expected,
        "the two layouts must reconstruct the same overlay"
    );
    let mut chain_read_samples = Vec::with_capacity(reads);
    let chain_read_before = snapshot(chain_store);
    let mut chain_payload_bytes = 0_u64;
    for _ in 0..reads {
        let start = Instant::now();
        let (state, payload_bytes) = read_chain(&chain_db, tail, base)?;
        black_box(state.len());
        chain_payload_bytes = chain_payload_bytes.saturating_add(payload_bytes);
        chain_read_samples.push(start.elapsed().as_nanos());
    }
    let chain_read = snapshot(chain_store).since(chain_read_before);
    let (chain_read_p50, chain_read_p95) = duration_stats(&mut chain_read_samples);

    // Fork: branch 2 continues from branch 1 at the midpoint with different
    // values. The ordered log keeps each branch under its own index prefix, so
    // a fork read must scan the parent prefix and the child prefix. The delta
    // chain links the child's first record back into the parent's tail, so one
    // walk reconstructs the fork.
    let fork = commits / 2;
    let fork_seq = u64::try_from(fork).expect("fork sequence fits u64");
    let fork_changes = changes
        .iter()
        .enumerate()
        .map(|(seq, changes)| {
            if seq > fork {
                changes
                    .iter()
                    .map(|(key, value)| (*key, value.map(|value| value ^ 0x5a5a)))
                    .collect()
            } else {
                changes.clone()
            }
        })
        .collect::<Vec<_>>();

    let ordered_fork_before = snapshot(ordered_store);
    for (seq, changes) in fork_changes.iter().enumerate().skip(fork.saturating_add(1)) {
        let seq_u64 = u64::try_from(seq).expect("sequence fits u64");
        write_ordered(&ordered_db, 2, seq_u64, changes)?;
    }
    let ordered_fork_write = snapshot(ordered_store).since(ordered_fork_before);
    let ordered_fork_expected = {
        let (mut state, _) = read_ordered(&ordered_db, 1, fork_seq)?;
        let (child, _) = read_ordered(&ordered_db, 2, through)?;
        state.extend(child);
        state
    };
    let ordered_fork_before = snapshot(ordered_store);
    let mut ordered_fork_samples = Vec::with_capacity(reads);
    let mut ordered_fork_bytes = 0_u64;
    for _ in 0..reads {
        let start = Instant::now();
        let (mut state, bytes) = read_ordered(&ordered_db, 1, fork_seq)?;
        let (child, child_bytes) = read_ordered(&ordered_db, 2, through)?;
        state.extend(child);
        black_box(state.len());
        ordered_fork_bytes = ordered_fork_bytes
            .saturating_add(bytes)
            .saturating_add(child_bytes);
        ordered_fork_samples.push(start.elapsed().as_nanos());
    }
    let ordered_fork_read = snapshot(ordered_store).since(ordered_fork_before);
    let (ordered_fork_p50, ordered_fork_p95) = duration_stats(&mut ordered_fork_samples);

    let chain_fork_before = snapshot(chain_store);
    let mut fork_tail = chain_tails[fork];
    for (seq, changes) in fork_changes.iter().enumerate().skip(fork.saturating_add(1)) {
        let seq_u64 = u64::try_from(seq).expect("sequence fits u64");
        fork_tail = write_chain(&chain_db, seq_u64, fork_tail, changes)?;
    }
    let chain_fork_write = snapshot(chain_store).since(chain_fork_before);
    let (chain_fork_expected, _) = read_chain(&chain_db, fork_tail, base)?;
    assert_eq!(
        ordered_fork_expected, chain_fork_expected,
        "fork reads must reconstruct the same overlay"
    );
    let chain_fork_before = snapshot(chain_store);
    let mut chain_fork_samples = Vec::with_capacity(reads);
    let mut chain_fork_bytes = 0_u64;
    for _ in 0..reads {
        let start = Instant::now();
        let (state, bytes) = read_chain(&chain_db, fork_tail, base)?;
        black_box(state.len());
        chain_fork_bytes = chain_fork_bytes.saturating_add(bytes);
        chain_fork_samples.push(start.elapsed().as_nanos());
    }
    let chain_fork_read = snapshot(chain_store).since(chain_fork_before);
    let (chain_fork_p50, chain_fork_p95) = duration_stats(&mut chain_fork_samples);

    for (layout, write, read, read_p50, read_p95, payload_bytes) in [
        (
            "ordered-log",
            ordered_fork_write,
            ordered_fork_read,
            ordered_fork_p50,
            ordered_fork_p95,
            ordered_fork_bytes,
        ),
        (
            "delta-chain",
            chain_fork_write,
            chain_fork_read,
            chain_fork_p50,
            chain_fork_p95,
            chain_fork_bytes,
        ),
    ] {
        println!(
            "BENCH fork      layout={layout:<12} write_records={:<7} write_bytes={:<9}              read_calls={:<6} read_records={:<7} read_bytes={:<9}              read_p50_us={:<8.1} read_p95_us={:<8.1}",
            write.put_records,
            write.put_bytes,
            read.read_calls(),
            read.read_records(),
            payload_bytes,
            read_p50 as f64 / 1000.0,
            read_p95 as f64 / 1000.0,
        );
    }

    for (layout, write, write_p50, write_p95, read, read_p50, read_p95, payload_bytes) in [
        (
            "ordered-log",
            ordered_write,
            ordered_write_p50,
            ordered_write_p95,
            ordered_read,
            ordered_read_p50,
            ordered_read_p95,
            ordered_payload_bytes,
        ),
        (
            "delta-chain",
            chain_write,
            chain_write_p50,
            chain_write_p95,
            chain_read,
            chain_read_p50,
            chain_read_p95,
            chain_payload_bytes,
        ),
    ] {
        println!(
            "BENCH layout={layout:<12} write_records={:<7} write_bytes={:<9} \
             write_p50_us={:<9.1} write_p95_us={:<9.1} \
             read_calls={:<6} read_records={:<7} read_bytes={:<9}              read_p50_us={:<8.1} read_p95_us={:<8.1}",
            write.put_records,
            write.put_bytes,
            write_p50 as f64 / 1000.0,
            write_p95 as f64 / 1000.0,
            read.read_calls(),
            read.read_records(),
            payload_bytes,
            read_p50 as f64 / 1000.0,
            read_p95 as f64 / 1000.0,
        );
    }

    Ok(())
}
