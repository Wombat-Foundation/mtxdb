#![allow(clippy::arithmetic_side_effects, clippy::missing_assert_message)]
//! Compare full-key leaves with existing event-record-ID reference leaves.
//!
//! Run with: `cargo run --release --example causal_trie_ref_bench`

use std::path::{Path, PathBuf};
use std::time::Instant;

use mtxdb::causal_trie_store::{event_id_from_root, CausalTrieStore, Hash, Root};
use mtxdb::event_record::{encode_event_record, EventRecord};
use mtxdb::interop::event_record_id;
use mtxdb::layout::ShardType;
use mtxdb::Database;
use rezzy::unstable::msc4511::merkle::causal::CausalSet;

const POOL: ShardType = ShardType::ServerInfo;
const EVENTS: [u8; 16] = [0xE7; 16];
const FULL_SCOPE: [u8; 16] = [0xF1; 16];
const REF_SCOPE: [u8; 16] = [0xF2; 16];

fn key(number: u32) -> Hash {
    let mut out = [0_u8; 32];
    out[..4].copy_from_slice(&number.to_le_bytes());
    out[4..8].copy_from_slice(&number.wrapping_mul(37).to_le_bytes());
    out[8..12].copy_from_slice(&number.wrapping_mul(101).to_le_bytes());
    out[28..32].copy_from_slice(&(number.wrapping_mul(17) ^ 0xA5A5_5A5A).to_le_bytes());
    out
}

fn directory_bytes(path: &Path) -> u64 {
    let mut total = 0_u64;
    let mut stack = vec![path.to_path_buf()];
    while let Some(current) = stack.pop() {
        let Ok(entries) = std::fs::read_dir(current) else {
            continue;
        };
        for entry in entries.flatten() {
            let Ok(meta) = entry.metadata() else {
                continue;
            };
            if meta.is_dir() {
                stack.push(entry.path());
            } else {
                total = total.saturating_add(meta.len());
            }
        }
    }
    total
}

fn write_event_records(db: &Database, entries: &[(Hash, u64)]) {
    let txn = db.begin_transaction();
    for &(hash, _) in entries {
        let event_id = event_id_from_root(&hash).into_bytes();
        let record = EventRecord {
            event_id: event_id.clone(),
            body: b"event-body".to_vec(),
            ..EventRecord::default()
        };
        let bytes = encode_event_record(&record).expect("encode event record");
        txn.put(
            POOL,
            EVENTS,
            event_record_id(&event_id),
            &mtxdb::storage::NodeData::new(bytes::Bytes::from(bytes)),
        )
        .expect("put event record");
    }
    txn.commit().expect("commit event records");
}

fn run(
    store: &CausalTrieStore,
    db: &Database,
    entries: &[(Hash, u64)],
) -> (Root, usize, usize, u128) {
    let empty = Root {
        hash: CausalSet::from_predecessors_v1(&[], &[]).unwrap().root(),
        count: 0,
    };
    let start = Instant::now();
    let mut result = store.insert_many(db, empty, &entries[..1], true).unwrap();
    let mut root = result.root;
    let mut written_nodes = result.written_nodes;
    let mut written_bytes = result.written_bytes;
    for chunk in entries[1..].chunks(100) {
        result = store.insert_many(db, root, chunk, true).unwrap();
        root = result.root;
        written_nodes += result.written_nodes;
        written_bytes += result.written_bytes;
    }
    let elapsed = start.elapsed().as_micros();
    (root, written_nodes, written_bytes, elapsed)
}

fn proof_bench(store: &CausalTrieStore, db: &Database, root: Root, count: u32) -> (usize, u128) {
    let mut bytes_total = 0_usize;
    let start = Instant::now();
    for number in (1..=count).step_by(97) {
        let (_, bytes) = store.prove_v1(db, root, &key(number)).unwrap();
        bytes_total += bytes.len();
    }
    let elapsed = start.elapsed().as_micros();
    (bytes_total, elapsed)
}

fn main() {
    let base = PathBuf::from("/tmp/opencode/mtxdb-causal-ref-bench");
    let _ = std::fs::remove_dir_all(&base);
    let full_dir = base.join("full");
    let ref_dir = base.join("ref");
    let count = 10_000_u32;
    let entries: Vec<(Hash, u64)> = (1..=count)
        .map(|number| (key(number), u64::from(number) + 1))
        .collect();
    let (full_root, full_nodes, full_written, full_us) = {
        let db = Database::open(full_dir.clone()).expect("open full db");
        write_event_records(&db, &entries);
        let store = CausalTrieStore::new(POOL, FULL_SCOPE);
        let result = run(&store, &db, &entries);
        (result.0, result.1, result.2, result.3)
    };
    let (ref_root, ref_nodes, ref_written, ref_us) = {
        let db = Database::open(ref_dir.clone()).expect("open ref db");
        write_event_records(&db, &entries);
        let store = CausalTrieStore::with_event_record_references(POOL, REF_SCOPE, POOL, EVENTS);
        let result = run(&store, &db, &entries);
        (result.0, result.1, result.2, result.3)
    };
    assert_eq!(full_root, ref_root);
    assert_eq!(full_nodes, ref_nodes);
    assert_eq!(ref_written, full_written - 16 * entries.len());

    let (full_proof_bytes, full_proof_us) = {
        let db = Database::open(full_dir.clone()).expect("reopen full db");
        let store = CausalTrieStore::new(POOL, FULL_SCOPE);
        proof_bench(&store, &db, full_root, count)
    };
    let (ref_proof_bytes, ref_proof_us) = {
        let db = Database::open(ref_dir.clone()).expect("reopen ref db");
        let parity_db = Database::open(full_dir.clone()).expect("open parity full db");
        let store = CausalTrieStore::with_event_record_references(POOL, REF_SCOPE, POOL, EVENTS);
        let full_store = CausalTrieStore::new(POOL, FULL_SCOPE);
        // Verify byte-for-byte proof parity before timing.
        for number in [1_u32, 97, 4_999, count] {
            assert_eq!(
                store.prove_v1(&db, ref_root, &key(number)).unwrap(),
                full_store
                    .prove_v1(&parity_db, full_root, &key(number))
                    .unwrap()
            );
        }
        drop(parity_db);
        proof_bench(&store, &db, ref_root, count)
    };
    assert_eq!(full_proof_bytes, ref_proof_bytes);
    let full_disk = directory_bytes(&full_dir);
    let ref_disk = directory_bytes(&ref_dir);
    println!(
        "events={count} nodes={full_nodes} full_written_bytes={full_written} ref_written_bytes={ref_written}"
    );
    println!(
        "payload_saved_bytes={} full_disk_bytes={full_disk} ref_disk_bytes={ref_disk} disk_saved_bytes={}",
        full_written - ref_written,
        full_disk.saturating_sub(ref_disk)
    );
    println!("full_write_us={full_us} ref_write_us={ref_us}");
    println!(
        "proofs={} proof_bytes={full_proof_bytes} full_proof_us={full_proof_us} ref_proof_us={ref_proof_us}",
        (1..=count).step_by(97).count()
    );
    let _ = std::fs::remove_dir_all(base);
}
