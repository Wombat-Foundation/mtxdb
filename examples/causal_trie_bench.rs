#![allow(clippy::arithmetic_side_effects, clippy::missing_assert_message)]
//! Measure persistent causal-trie storage, write work, and direct proofs.
//!
//! Run with: `cargo run --release --example causal_trie_bench`

use std::path::PathBuf;
use std::time::Instant;

use mtxdb::causal_trie_store::{CausalTrieStore, Hash, Root};
use mtxdb::layout::ShardType;
use mtxdb::{Database, StorageEngine};
use rezzy::unstable::msc4511::merkle::causal::CausalSet;

const POOL: ShardType = ShardType::ServerInfo;
const SCOPE: [u8; 16] = [0xB7; 16];

fn key(number: u32) -> Hash {
    let mut out = [0_u8; 32];
    out[..4].copy_from_slice(&number.to_le_bytes());
    out[4..8].copy_from_slice(&number.wrapping_mul(37).to_le_bytes());
    out[8..12].copy_from_slice(&number.wrapping_mul(101).to_le_bytes());
    out[28..32].copy_from_slice(&(number.wrapping_mul(17) ^ 0xA5A5_5A5A).to_le_bytes());
    out
}

fn empty(root: Hash) -> Root {
    Root {
        hash: root,
        count: 0,
    }
}

fn main() {
    let root_dir = PathBuf::from("/tmp/opencode/mtxdb-causal-trie-bench");
    let _ = std::fs::remove_dir_all(&root_dir);
    let db = Database::open(root_dir.clone()).expect("open database");
    let store = CausalTrieStore::new(POOL, SCOPE);
    let empty = empty(CausalSet::from_predecessors_v1(&[], &[]).unwrap().root());

    let count = 10_000_u32;
    let entries: Vec<(Hash, u64)> = (1..=count)
        .map(|number| (key(number), u64::from(number) + 1))
        .collect();
    let start = Instant::now();
    let result = store.insert_many(&db, empty, &entries[..1], true).unwrap();
    let mut root = result.root;
    let mut written_nodes = result.written_nodes;
    let mut written_bytes = result.written_bytes;
    // Publish one growing branch every 100 events, like a timeline head.
    for chunk in entries[1..].chunks(100) {
        let result = store.insert_many(&db, root, chunk, true).unwrap();
        root = result.root;
        written_nodes += result.written_nodes;
        written_bytes += result.written_bytes;
    }
    let elapsed = start.elapsed();
    let node_count = db
        .pool(POOL)
        .collection_record_ids(&store.collection_id())
        .unwrap()
        .len();

    let reference = CausalSet::from_predecessors_v1(&[], &entries).unwrap();
    assert_eq!(root.hash, reference.root());
    assert_eq!(root.count, reference.count());

    let start = Instant::now();
    let mut total_proof_bytes = 0_usize;
    for number in (1..=count).step_by(97) {
        let probe = key(number);
        let (_, bytes) = store.prove_v1(&db, root, &probe).unwrap();
        total_proof_bytes += bytes.len();
    }
    let proofs = (0..count).step_by(97).count();
    let proof_elapsed = start.elapsed();

    let gc = store.gc(&db).unwrap();
    println!("events={count} nodes={node_count} written_nodes={written_nodes}");
    println!(
        "written_bytes={written_bytes} write_elapsed_us={}",
        elapsed.as_micros()
    );
    println!(
        "proofs={proofs} proof_bytes={total_proof_bytes} proof_elapsed_us={}",
        proof_elapsed.as_micros()
    );
    println!(
        "gc_retained_nodes={} gc_removed_nodes={}",
        gc.retained_nodes, gc.removed_nodes
    );
    drop(db);
    let _ = std::fs::remove_dir_all(root_dir);
}
