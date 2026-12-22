//! A/B measurement for the room-state overlay storage decision
//! (`docs/docs/2026-12-01-state-overlay-storage-decision.md`).
//!
//! Both designs store the same logical thing: for each state snapshot, the
//! `key -> Option<value>` overlay accumulated since the snapshot's base CHAMP
//! root. The base root itself is not built here; both designs share it, so only
//! overlay write and reconstruction cost is measured. Nothing in this file is a
//! library API: the encodings, snapshot records and chain rules below are
//! bench-local so the decision stays open.
//!
//! **A, ordered snapshot log.** One `OrderedIndex<ScopedSeqKey>` entry per
//! commit: `scope = h(base_root, branch)`, `primary = seq`, `id = payload id`.
//! The payload is that commit's delta in its own record. A snapshot record
//! names the ancestor segments `[(scope, visible_seq)]`, so a fork opens a new
//! branch scope and follows only its own ancestors (a bare
//! `(base_root, seq <= visible)` range would leak siblings; see the doc). A read
//! pages each segment up to its `visible_seq`, then fetches payloads with one
//! `get_many`.
//!
//! **B, immutable delta blobs with a stated checkpoint rule.** One immutable
//! delta record per commit. A snapshot record lists `checkpoint (optional) +
//! tail delta ids`. Once the tail reaches `MTXDB_OVL_TAIL` records, the commit
//! writes a *cumulative* checkpoint (the whole overlay since the base) in place
//! of its delta, and the tail restarts empty. A read is one `get_many` of
//! `[checkpoint] + tails`. Write cost grows with checkpoint size; read cost is
//! bounded by the tail length. This is the doc's option B with the cumulative
//! variant of C spelled out.
//!
//! **Common rules.** Both designs rebase identically: a commit whose parent
//! with the most accumulated mutations reaches `MTXDB_OVL_REBASE`, or whose
//! parents have different bases, is "materialized" into a new base root. The
//! CHAMP node writes are identical for A and B, so they are counted as rebases
//! but not written. Every commit also writes a snapshot record, and every read
//! begins by reading it.
//!
//! **Correctness gate.** A `BTreeMap` model gives the expected overlay for each
//! snapshot. Every read in both designs must equal it exactly, tombstones
//! included. Fork workloads additionally assert that a sibling's keys never
//! appear in another sibling's read.
//!
//! **Joins.** A commit may name several parents. A+ckpt snapshots union the
//! parents' ancestor segments in parent order, keeping one entry per scope at
//! its furthest visible sequence (such as a branch that continued the trunk
//! scope), then append the join's own delta in a fresh scope. A+ckpt and B
//! materialize a merged cumulative checkpoint at the join: concatenating two
//! cumulative checkpoints would replay inherited base values over the other
//! branch's changes, and B's single checkpoint+tail chain cannot name two
//! parents without a multi-chain encoding. The model merges
//! each branch's changes since the parents' lowest common ancestor, with the
//! later parent winning on conflicting keys.
//!
//! **GC/reachability.** After building, payload records (deltas, checkpoints,
//! windows) reachable from the live leaf snapshots are compared against all
//! payload records written. This excludes snapshot records and A's index
//! entries, and assumes old snapshots below the retention horizon are dropped.
//!
//! Counters come first; timings are warm and noisy. Not covered yet: concurrent
//! head contention and cold-device confirmation of the window hop. `OrderedIndex`
//! is a prototype and this uses one shared index for the whole database, as a
//! per-room index would.
//!
//! ```text
//! RUSTUP_TOOLCHAIN=1.90.0 MTXDB_BENCH_ROOT=/path/on/ext4 \
//!   cargo bench --manifest-path benches/Cargo.toml --bench state_overlay_ab
//! ```
//!
//! Environment: `MTXDB_OVL_COMMITS` (256), `MTXDB_OVL_REBASE` (512 mutations),
//! `MTXDB_OVL_TAIL` (16), `MTXDB_OVL_BIG` (20000-mutation event), `MTXDB_OVL_READS`
//! (300 sampled snapshots), `MTXDB_OVL_COLD=1` (cold reads via `vmtouch -e`),
//! `MTXDB_OVL_COLD_SAMPLES` (25), `MTXDB_OVL_GC=1` (payload mark/sweep after
//! reads), `MTXDB_BENCH_ROOT`.

#![allow(
    clippy::arithmetic_side_effects,
    clippy::cast_precision_loss,
    clippy::pedantic
)]

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::ops::Bound;
use std::path::{Path, PathBuf};
use std::time::Instant;

use bytes::Bytes;
use mtxdb::ordered_index::{OrderedIndex, ScopedSeqKey};
use mtxdb::storage::{NodeData, NodeId, StorageEngine};
use mtxdb::{Database, PackfileStorage, ShardType};

#[path = "support/bench_evict.rs"]
mod bench_evict;

const PAYLOADS: [u8; 16] = *b"ovl-ab-payloads!";
const SNAPSHOTS: [u8; 16] = *b"ovl-ab-snapshots";
const LOG_NAME: &str = "ovl-ab-log";
const PAGE_LIMIT: usize = 1024;
const FORK_STRIDE: u64 = 1_000_000;
const SIBLINGS: usize = 8;
/// Delta ids per sealed window record in the B+win design.
const WINDOW: usize = 16;

type Overlay = BTreeMap<u64, Option<Vec<u8>>>;
type Mutation = (u64, Option<Vec<u8>>);

fn env_usize(name: &str, default: usize) -> usize {
    std::env::var(name)
        .ok()
        .and_then(|value| value.parse().ok())
        .unwrap_or(default)
}

#[derive(Clone, Copy)]
struct Params {
    commits: usize,
    rebase: usize,
    tail: usize,
    big: usize,
    reads: usize,
}

// --- deterministic generator -------------------------------------------------

struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn below(&mut self, bound: u64) -> u64 {
        self.next() % bound.max(1)
    }

    fn value(&mut self) -> Vec<u8> {
        let mut bytes = Vec::with_capacity(32);
        for _ in 0..4 {
            bytes.extend_from_slice(&self.next().to_be_bytes());
        }
        bytes
    }

    /// `n` mutations over `base..base + universe`; about one in ten is a
    /// tombstone.
    fn mutations(&mut self, n: usize, base: u64, universe: u64) -> Vec<Mutation> {
        self.mutations_one_in(n, base, universe, 10)
    }

    /// `n` mutations over `base..base + universe`; one in `tombstone_one_in`
    /// is a tombstone.
    fn mutations_one_in(
        &mut self,
        n: usize,
        base: u64,
        universe: u64,
        tombstone_one_in: u64,
    ) -> Vec<Mutation> {
        (0..n)
            .map(|_| {
                let key = base + self.below(universe);
                let value = if self.below(tombstone_one_in) == 0 {
                    None
                } else {
                    Some(self.value())
                };
                (key, value)
            })
            .collect()
    }
}

fn hash16(parts: &[&[u8]]) -> [u8; 16] {
    let mut hasher = blake3::Hasher::new();
    for part in parts {
        hasher.update(&(part.len() as u64).to_be_bytes());
        hasher.update(part);
    }
    let mut out = [0; 16];
    out.copy_from_slice(&hasher.finalize().as_bytes()[..16]);
    out
}

// --- workloads ---------------------------------------------------------------

struct Commit {
    parents: Vec<usize>,
    mutations: Vec<Mutation>,
    /// `0` for trunk commits, `1..=SIBLINGS` for a fork's commits.
    tag: usize,
}

struct Workload {
    name: &'static str,
    commits: Vec<Commit>,
}

fn small(rng: &mut Rng) -> Vec<Mutation> {
    let n = 1 + usize::try_from(rng.below(8)).expect("small count");
    rng.mutations(n, 0, 65_536)
}

fn chain(rng: &mut Rng, count: usize) -> Vec<Commit> {
    (0..count)
        .map(|i| Commit {
            parents: i.checked_sub(1).into_iter().collect(),
            mutations: small(rng),
            tag: 0,
        })
        .collect()
}

fn fork_workload(
    name: &'static str,
    rng: &mut Rng,
    trunk: usize,
    fork_at: usize,
    each: usize,
) -> Workload {
    let mut commits = chain(rng, trunk);
    for sibling in 0..SIBLINGS {
        let tag = sibling + 1;
        let key_base = FORK_STRIDE * u64::try_from(tag).expect("tag");
        let mut parent = fork_at;
        for _ in 0..each {
            let n = 1 + usize::try_from(rng.below(8)).expect("count");
            commits.push(Commit {
                parents: vec![parent],
                mutations: rng.mutations(n, key_base, 1024),
                tag,
            });
            parent = commits.len() - 1;
        }
    }
    Workload { name, commits }
}

/// Two branches diverge from the trunk, overlap on the same key space, then a
/// two-parent join merges them and the trunk continues. Later parent wins on
/// conflicting keys.
fn join_workload(name: &'static str, rng: &mut Rng, total: usize) -> Workload {
    let branch_len = (total / 8).max(2);
    // Offset the join point so it does not coincide with a checkpoint boundary
    // for any of the tails we sweep.
    let max_trunk = total.saturating_sub(2 * branch_len + 1).max(1);
    let trunk = (total / 2 + 7).min(max_trunk).max(1);
    let mut commits = chain(rng, trunk);
    let mut ends = Vec::new();
    for b in 0..2 {
        let mut parent = trunk - 1;
        for _ in 0..branch_len {
            let n = 1 + usize::try_from(rng.below(4)).expect("count");
            commits.push(Commit {
                parents: vec![parent],
                mutations: rng.mutations(n, 0, 256),
                tag: b + 1,
            });
            parent = commits.len() - 1;
        }
        ends.push(parent);
    }
    commits.push(Commit {
        parents: ends,
        mutations: rng.mutations(3, 0, 256),
        tag: 0,
    });
    let mut parent = commits.len() - 1;
    for _ in commits.len()..total {
        let n = 1 + usize::try_from(rng.below(8)).expect("count");
        commits.push(Commit {
            parents: vec![parent],
            mutations: rng.mutations(n, 0, 256),
            tag: 0,
        });
        parent = commits.len() - 1;
    }
    Workload { name, commits }
}

fn workloads(p: Params) -> Vec<Workload> {
    let mut rng = Rng(0x5EED_0001);
    let linear = Workload {
        name: "linear",
        commits: chain(&mut rng, p.commits),
    };
    let hot = Workload {
        name: "hot-key",
        commits: (0..p.commits)
            .map(|i| Commit {
                parents: i.checked_sub(1).into_iter().collect(),
                mutations: rng.mutations(4, 0, 4),
                tag: 0,
            })
            .collect(),
    };
    let each = (p.commits / SIBLINGS).max(1);
    let shallow = fork_workload("fork-shallow", &mut rng, p.commits, 3, each);
    let deep = fork_workload("fork-deep", &mut rng, p.commits, p.commits - 4, each);
    let mut big_commits = chain(&mut rng, 32);
    big_commits.push(Commit {
        parents: vec![31],
        mutations: rng.mutations(p.big, 0, 1_000_000),
        tag: 0,
    });
    for i in 0..8 {
        let mutations = small(&mut rng);
        big_commits.push(Commit {
            parents: vec![32 + i],
            mutations,
            tag: 0,
        });
    }
    let big = Workload {
        name: "oversized-event",
        commits: big_commits,
    };
    let delete_heavy = Workload {
        name: "delete-heavy",
        commits: (0..p.commits)
            .map(|i| Commit {
                parents: i.checked_sub(1).into_iter().collect(),
                mutations: rng.mutations_one_in(6, 0, 4096, 2),
                tag: 0,
            })
            .collect(),
    };
    let join = join_workload("join", &mut rng, p.commits);
    vec![linear, hot, shallow, deep, big, delete_heavy, join]
}

// --- encodings (bench-local) ---------------------------------------------------

fn encode_overlay(overlay: &Overlay) -> Vec<u8> {
    let mut out = Vec::with_capacity(4 + overlay.len() * 42);
    out.extend_from_slice(&(overlay.len() as u32).to_be_bytes());
    for (key, value) in overlay {
        out.extend_from_slice(&key.to_be_bytes());
        match value {
            None => out.push(0),
            Some(bytes) => {
                out.push(1);
                out.push(u8::try_from(bytes.len()).expect("value fits u8"));
                out.extend_from_slice(bytes);
            }
        }
    }
    out
}

fn decode_overlay_into(bytes: &[u8], into: &mut Overlay) {
    let count = u32::from_be_bytes(bytes[..4].try_into().expect("count")) as usize;
    let mut at = 4;
    for _ in 0..count {
        let key = u64::from_be_bytes(bytes[at..at + 8].try_into().expect("key"));
        at += 8;
        let present = bytes[at];
        at += 1;
        if present == 0 {
            into.insert(key, None);
        } else {
            let len = usize::from(bytes[at]);
            at += 1;
            into.insert(key, Some(bytes[at..at + len].to_vec()));
            at += len;
        }
    }
}

fn delta_of(mutations: &[Mutation]) -> Overlay {
    mutations.iter().cloned().collect()
}

// --- snapshot records ------------------------------------------------------------

/// A's snapshot record: base root and the ancestor segments to follow.
fn encode_a_snapshot(base: &NodeId, segments: &[([u8; 16], i64)]) -> Vec<u8> {
    let mut out = base.to_vec();
    out.extend_from_slice(&(segments.len() as u32).to_be_bytes());
    for (scope, seq) in segments {
        out.extend_from_slice(scope);
        out.extend_from_slice(&seq.to_be_bytes());
    }
    out
}

fn decode_a_snapshot(bytes: &[u8]) -> Vec<([u8; 16], i64)> {
    let count = u32::from_be_bytes(bytes[16..20].try_into().expect("count")) as usize;
    (0..count)
        .map(|i| {
            let at = 20 + i * 24;
            (
                bytes[at..at + 16].try_into().expect("scope"),
                i64::from_be_bytes(bytes[at + 16..at + 24].try_into().expect("seq")),
            )
        })
        .collect()
}

/// B's snapshot record: base root, optional checkpoint, tail delta ids.
fn encode_b_snapshot(base: &NodeId, checkpoint: Option<NodeId>, tails: &[NodeId]) -> Vec<u8> {
    let mut out = base.to_vec();
    match checkpoint {
        Some(id) => {
            out.push(1);
            out.extend_from_slice(&id);
        }
        None => out.push(0),
    }
    out.extend_from_slice(&(tails.len() as u32).to_be_bytes());
    for id in tails {
        out.extend_from_slice(id);
    }
    out
}

/// B+win snapshot record: base, optional checkpoint, sealed window ids, open
/// tail ids.
fn encode_bwin_snapshot(
    base: &NodeId,
    checkpoint: Option<NodeId>,
    windows: &[NodeId],
    tails: &[NodeId],
) -> Vec<u8> {
    let mut out = base.to_vec();
    match checkpoint {
        Some(id) => {
            out.push(1);
            out.extend_from_slice(&id);
        }
        None => out.push(0),
    }
    for list in [windows, tails] {
        out.extend_from_slice(&(list.len() as u32).to_be_bytes());
        for id in list {
            out.extend_from_slice(id);
        }
    }
    out
}

fn decode_bwin_snapshot(bytes: &[u8]) -> (Option<NodeId>, Vec<NodeId>, Vec<NodeId>) {
    let mut at = 16;
    let checkpoint = if bytes[at] == 1 {
        at += 17;
        Some(bytes[at - 16..at].try_into().expect("checkpoint"))
    } else {
        at += 1;
        None
    };
    let mut lists = [Vec::new(), Vec::new()];
    for list in &mut lists {
        let count = u32::from_be_bytes(bytes[at..at + 4].try_into().expect("count")) as usize;
        at += 4;
        for _ in 0..count {
            list.push(bytes[at..at + 16].try_into().expect("id"));
            at += 16;
        }
    }
    let [windows, tails] = lists;
    (checkpoint, windows, tails)
}

fn decode_b_snapshot(bytes: &[u8]) -> Vec<NodeId> {
    let mut at = 16;
    let mut ids = Vec::new();
    if bytes[at] == 1 {
        ids.push(bytes[at + 1..at + 17].try_into().expect("checkpoint"));
        at += 17;
    } else {
        at += 1;
    }
    let count = u32::from_be_bytes(bytes[at..at + 4].try_into().expect("count")) as usize;
    at += 4;
    for i in 0..count {
        ids.push(
            bytes[at + i * 16..at + i * 16 + 16]
                .try_into()
                .expect("tail"),
        );
    }
    ids
}

// --- building ----------------------------------------------------------------------

#[derive(Clone, Copy, PartialEq, Eq)]
enum Design {
    A,
    /// A with B's fold rule: a cumulative checkpoint opens a fresh log scope.
    AFold,
    B,
    /// B with a compact tail: sealed windows of ids replace a flat id list.
    BWin,
}

impl Design {
    fn label(self) -> &'static str {
        match self {
            Self::A => "A ordered-log",
            Self::AFold => "A+ckpt log",
            Self::B => "B delta-blobs",
            Self::BWin => "B+win blobs",
        }
    }
}

struct Snap {
    id: NodeId,
    /// Model overlay since this snapshot's base root.
    overlay: Overlay,
    cumulative: usize,
    tag: usize,
    base: NodeId,
    // Design A bookkeeping.
    segments: Vec<([u8; 16], i64)>,
    /// Entries since the last checkpoint scope (A+ckpt only).
    a_tail: usize,
    // Design B bookkeeping.
    checkpoint: Option<NodeId>,
    tails: Vec<NodeId>,
    /// Sealed window records (B+win only); each lists `WINDOW` delta ids.
    windows: Vec<NodeId>,
}

#[derive(Default, Clone, Copy)]
struct WriteTotals {
    commits: u64,
    rebases: u64,
    records: u64,
    bytes: u64,
    logical_bytes: u64,
    checkpoints: u64,
    branches: u64,
}

struct Built {
    snaps: Vec<Snap>,
    writes: WriteTotals,
    /// Every payload record written (id -> encoded bytes), for reachability.
    payloads: BTreeMap<NodeId, u64>,
    /// B+win window record -> sealed delta ids.
    window_members: BTreeMap<NodeId, Vec<NodeId>>,
}

fn stored(store: &PackfileStorage) -> (u64, u64) {
    let stats = store.stats();
    (
        stats.put_calls + stats.put_many_records,
        stats.put_bytes + stats.put_many_bytes,
    )
}

/// Lowest common ancestor of two commits, using the fact that every parent
/// index is smaller than its child's index.
fn lowest_common_ancestor(workload: &Workload, a: usize, b: usize) -> Option<usize> {
    let mut ancestors = BTreeSet::new();
    let mut stack = vec![a];
    while let Some(node) = stack.pop() {
        if ancestors.insert(node) {
            stack.extend(workload.commits[node].parents.iter().copied());
        }
    }
    let mut seen = BTreeSet::new();
    let mut stack = vec![b];
    let mut best: Option<usize> = None;
    while let Some(node) = stack.pop() {
        if !seen.insert(node) {
            continue;
        }
        if ancestors.contains(&node) {
            best = Some(best.map_or(node, |current| current.max(node)));
        }
        stack.extend(workload.commits[node].parents.iter().copied());
    }
    best
}

fn build(
    db: &Database,
    design: Design,
    workload: &Workload,
    params: Params,
) -> Result<Built, Box<dyn std::error::Error>> {
    let store = db.pool(ShardType::State);
    store.set_stats_enabled(true);
    let index = OrderedIndex::<PackfileStorage, ScopedSeqKey>::open(&**store, LOG_NAME);
    let mut snaps: Vec<Snap> = Vec::with_capacity(workload.commits.len());
    let mut writes = WriteTotals::default();
    let mut branch_tip: BTreeMap<[u8; 16], i64> = BTreeMap::new();
    let mut branch_counter = 0_u64;
    let mut payloads: BTreeMap<NodeId, u64> = BTreeMap::new();
    let mut window_members: BTreeMap<NodeId, Vec<NodeId>> = BTreeMap::new();

    for (n, commit) in workload.commits.iter().enumerate() {
        let id = hash16(&[workload.name.as_bytes(), &(n as u64).to_be_bytes(), b"snap"]);
        let parent_refs: Vec<&Snap> = commit.parents.iter().map(|p| &snaps[*p]).collect();
        let single_parent = parent_refs.len() == 1;
        let first_parent = parent_refs.first().copied();
        let parent_cum = parent_refs.iter().map(|p| p.cumulative).max().unwrap_or(0);
        let bases_differ = parent_refs
            .windows(2)
            .any(|pair| pair[0].base != pair[1].base);
        let rebased = !parent_refs.is_empty()
            && (parent_refs.iter().any(|p| p.cumulative >= params.rebase) || bases_differ);
        let base = if parent_refs.is_empty() {
            [0; 16]
        } else if rebased {
            hash16(&[&id, b"base"])
        } else {
            parent_refs[0].base
        };
        let mut overlay = if rebased || parent_refs.is_empty() {
            Overlay::new()
        } else if single_parent {
            parent_refs[0].overlay.clone()
        } else {
            // Merge each branch's changes since the parents' LCA; the later
            // parent wins on conflicting keys. Falling back to a full overlay
            // merge is only for a base change that skipped the rebase rule.
            let lca_idx = commit
                .parents
                .iter()
                .copied()
                .reduce(|a, b| lowest_common_ancestor(workload, a, b).unwrap_or(a));
            match lca_idx.and_then(|i| snaps.get(i)).filter(|s| s.base == base) {
                Some(lca) => {
                    let mut merged = lca.overlay.clone();
                    for parent in &parent_refs {
                        for (key, value) in &parent.overlay {
                            if lca.overlay.get(key) != Some(value) {
                                merged.insert(*key, value.clone());
                            }
                        }
                    }
                    merged
                }
                None => {
                    let mut merged = Overlay::new();
                    for parent in &parent_refs {
                        merged.extend(parent.overlay.clone());
                    }
                    merged
                }
            }
        };
        let delta = delta_of(&commit.mutations);
        if !rebased {
            overlay.extend(delta.clone());
        }
        let cumulative = if rebased {
            0
        } else {
            parent_cum + commit.mutations.len()
        };

        let before = stored(store);
        let txn = db.begin_transaction();
        let mut logical = 0_u64;
        let mut segments = Vec::new();
        let mut checkpoint = None;
        let mut tails = Vec::new();
        let mut windows: Vec<NodeId> = Vec::new();
        let mut a_tail = 0;

        if !rebased {
            let delta_bytes = encode_overlay(&delta);
            match design {
                Design::A | Design::AFold => {
                    let parent_tail = parent_refs.iter().map(|p| p.a_tail).max().unwrap_or(0);
                    let fold = design == Design::AFold
                        && (parent_refs.len() > 1 || parent_tail + 1 >= params.tail);
                    let mut parent_segments: Vec<([u8; 16], i64)> = Vec::new();
                    for parent in &parent_refs {
                        for &(scope, seq) in &parent.segments {
                            if let Some((_, visible)) =
                                parent_segments.iter_mut().find(|(s, _)| *s == scope)
                            {
                                // Same scope seen through two parents: cover the
                                // union up to its furthest visible sequence.
                                *visible = (*visible).max(seq);
                            } else {
                                parent_segments.push((scope, seq));
                            }
                        }
                    }
                    let continues = !fold
                        && single_parent
                        && parent_segments
                            .last()
                            .is_some_and(|(scope, seq)| branch_tip.get(scope) == Some(seq))
                        && first_parent.is_some_and(|p| p.base == base);
                    let (scope, seq) = if fold {
                        // Cumulative checkpoint: a fresh scope supersedes every
                        // ancestor segment, so reads need no start bound.
                        branch_counter += 1;
                        writes.checkpoints += 1;
                        (hash16(&[&base, &branch_counter.to_be_bytes()]), 1)
                    } else if continues {
                        let (scope, seq) = *parent_segments.last().expect("segment");
                        segments = parent_segments[..parent_segments.len() - 1].to_vec();
                        (scope, seq + 1)
                    } else {
                        branch_counter += 1;
                        writes.branches += 1;
                        segments = parent_segments;
                        (hash16(&[&base, &branch_counter.to_be_bytes()]), 1)
                    };
                    segments.push((scope, seq));
                    branch_tip.insert(scope, seq);
                    a_tail = if fold { 0 } else { parent_tail + 1 };
                    let delta_bytes = if fold {
                        encode_overlay(&overlay)
                    } else {
                        delta_bytes
                    };
                    let payload_id = hash16(&[&scope, &seq.to_be_bytes()]);
                    payloads.insert(payload_id, delta_bytes.len() as u64);
                    txn.put(
                        ShardType::State,
                        PAYLOADS,
                        payload_id,
                        &NodeData::new(Bytes::from(delta_bytes.clone())),
                    )?;
                    index.stage_append(
                        &txn,
                        ShardType::State,
                        &[ScopedSeqKey::new(scope, seq, 0, payload_id, [0; 32])],
                    )?;
                    logical += delta_bytes.len() as u64;
                }
                Design::B | Design::BWin => {
                    let (parent_checkpoint, parent_tails, parent_windows) = if single_parent {
                        let parent = first_parent.expect("single parent");
                        (
                            parent.checkpoint,
                            parent.tails.clone(),
                            parent.windows.clone(),
                        )
                    } else {
                        (None, Vec::new(), Vec::new())
                    };
                    let since = parent_windows.len() * WINDOW + parent_tails.len();
                    // A join has no single chain to inherit from in this
                    // encoding, so it materializes a cumulative checkpoint.
                    let join_checkpoint = parent_refs.len() > 1;
                    if join_checkpoint || since + 1 >= params.tail {
                        // Cumulative checkpoint replaces this commit's delta.
                        let bytes = encode_overlay(&overlay);
                        let checkpoint_id = hash16(&[&id, b"ckpt"]);
                        payloads.insert(checkpoint_id, bytes.len() as u64);
                        txn.put(
                            ShardType::State,
                            PAYLOADS,
                            checkpoint_id,
                            &NodeData::new(Bytes::from(bytes.clone())),
                        )?;
                        logical += bytes.len() as u64;
                        writes.checkpoints += 1;
                        checkpoint = Some(checkpoint_id);
                    } else {
                        let delta_id = hash16(&[&id, b"delta"]);
                        payloads.insert(delta_id, delta_bytes.len() as u64);
                        txn.put(
                            ShardType::State,
                            PAYLOADS,
                            delta_id,
                            &NodeData::new(Bytes::from(delta_bytes.clone())),
                        )?;
                        logical += delta_bytes.len() as u64;
                        checkpoint = parent_checkpoint;
                        tails = parent_tails;
                        tails.push(delta_id);
                        windows = parent_windows;
                        if design == Design::BWin && tails.len() == WINDOW {
                            // Seal the full tail into one immutable window record.
                            let record: Vec<u8> = tails.iter().flatten().copied().collect();
                            let window_id = hash16(&[&id, b"win"]);
                            payloads.insert(window_id, record.len() as u64);
                            window_members.insert(window_id, tails.clone());
                            txn.put(
                                ShardType::State,
                                PAYLOADS,
                                window_id,
                                &NodeData::new(Bytes::from(record.clone())),
                            )?;
                            logical += record.len() as u64;
                            windows.push(window_id);
                            tails.clear();
                        }
                    }
                }
            }
        } else {
            writes.rebases += 1;
        }

        let record = match design {
            Design::A | Design::AFold => encode_a_snapshot(&base, &segments),
            Design::B => encode_b_snapshot(&base, checkpoint, &tails),
            Design::BWin => encode_bwin_snapshot(&base, checkpoint, &windows, &tails),
        };
        logical += record.len() as u64;
        txn.put(
            ShardType::State,
            SNAPSHOTS,
            id,
            &NodeData::new(Bytes::from(record)),
        )?;
        txn.commit()?;
        let after = stored(store);

        writes.commits += 1;
        writes.records += after.0 - before.0;
        writes.bytes += after.1 - before.1;
        writes.logical_bytes += logical;
        snaps.push(Snap {
            id,
            overlay,
            cumulative,
            tag: commit.tag,
            base,
            segments,
            a_tail,
            checkpoint,
            tails,
            windows,
        });
    }
    Ok(Built {
        snaps,
        writes,
        payloads,
        window_members,
    })
}

// --- reading -------------------------------------------------------------------------

#[derive(Default, Clone, Copy)]
struct ReadCounters {
    get_calls: u64,
    get_many_calls: u64,
    get_many_records: u64,
    shards: u64,
    runs: u64,
    frame_bytes: u64,
}

fn counters(store: &PackfileStorage) -> ReadCounters {
    let stats = store.stats();
    ReadCounters {
        get_calls: stats.get_calls,
        get_many_calls: stats.get_many_calls,
        get_many_records: stats.get_many_records,
        shards: stats.get_many_shards_touched,
        runs: stats.read_many_runs,
        frame_bytes: stats.candidate_frame_bytes,
    }
}

fn read_overlay(
    store: &PackfileStorage,
    index: &OrderedIndex<'_, PackfileStorage, ScopedSeqKey>,
    design: Design,
    id: &NodeId,
) -> Overlay {
    let record = store
        .get(&SNAPSHOTS, id)
        .expect("read snapshot")
        .expect("snapshot present");
    let ids: Vec<NodeId> = match design {
        Design::A | Design::AFold => {
            let mut ids = Vec::new();
            for (scope, up_to) in decode_a_snapshot(&record.bytes) {
                let end = ScopedSeqKey::new(scope, up_to, i64::MAX, [0xFF; 16], [0xFF; 32]);
                let mut cursor = None;
                loop {
                    let page = index
                        .page_range(
                            &scope,
                            cursor.as_ref(),
                            true,
                            PAGE_LIMIT,
                            Bound::Included(end),
                        )
                        .expect("page overlay log");
                    ids.extend(page.entries.iter().map(|entry| entry.id));
                    cursor = page.next_cursor;
                    if cursor.is_none() {
                        break;
                    }
                }
            }
            ids
        }
        Design::B => decode_b_snapshot(&record.bytes),
        Design::BWin => {
            let (checkpoint, windows, tails) = decode_bwin_snapshot(&record.bytes);
            let mut ids: Vec<NodeId> = checkpoint.into_iter().collect();
            if !windows.is_empty() {
                // First hop: window records name the sealed deltas.
                for window in store.get_many(&PAYLOADS, &windows).expect("read windows") {
                    let bytes = window.expect("window present").bytes;
                    ids.extend(
                        bytes
                            .chunks_exact(16)
                            .map(|id| <NodeId>::try_from(id).expect("window id")),
                    );
                }
            }
            ids.extend(tails);
            ids
        }
    };
    let mut overlay = Overlay::new();
    if ids.is_empty() {
        return overlay;
    }
    for payload in store.get_many(&PAYLOADS, &ids).expect("read payloads") {
        decode_overlay_into(&payload.expect("payload present").bytes, &mut overlay);
    }
    overlay
}

fn check(design: Design, snap: &Snap, got: &Overlay, index: usize) {
    if got != &snap.overlay {
        let keys: BTreeSet<u64> = got.keys().chain(snap.overlay.keys()).copied().collect();
        let mismatches: Vec<_> = keys
            .into_iter()
            .filter(|key| got.get(key) != snap.overlay.get(key))
            .take(8)
            .map(|key| (key, got.get(&key), snap.overlay.get(&key)))
            .collect();
        panic!(
            "{} snapshot {} {:?} differs from model (got {} keys, expected {}); first differences: {mismatches:?}",
            design.label(),
            index,
            snap.id,
            got.len(),
            snap.overlay.len(),
        );
    }
    if snap.tag > 0 {
        let tag = u64::try_from(snap.tag).expect("tag");
        assert!(
            got.keys()
                .all(|key| *key < FORK_STRIDE || key / FORK_STRIDE == tag),
            "a sibling's keys leaked into fork {tag}"
        );
    }
}

struct ReadStats {
    samples: usize,
    mean: ReadCounters,
    mean_entries: f64,
    p50_us: f64,
    p95_us: f64,
}

fn sample_ids(snaps: &[Snap], limit: usize) -> Vec<usize> {
    let live: Vec<usize> = (0..snaps.len())
        .filter(|i| !snaps[*i].overlay.is_empty())
        .collect();
    if live.len() <= limit {
        return live;
    }
    (0..limit).map(|k| live[k * live.len() / limit]).collect()
}

fn measure_reads(db: &Database, design: Design, built: &Built, limit: usize) -> ReadStats {
    let store = db.pool(ShardType::State);
    let index = OrderedIndex::<PackfileStorage, ScopedSeqKey>::open(&**store, LOG_NAME);
    let picks = sample_ids(&built.snaps, limit);
    let mut times = Vec::new();
    let mut total = ReadCounters::default();
    let mut entries = 0_usize;
    for pick in &picks {
        let snap = &built.snaps[*pick];
        store.evict_resident_caches();
        store.reset_stats();
        let start = Instant::now();
        let got = read_overlay(store, &index, design, &snap.id);
        times.push(start.elapsed().as_secs_f64() * 1e6);
        let c = counters(store);
        total.get_calls += c.get_calls;
        total.get_many_calls += c.get_many_calls;
        total.get_many_records += c.get_many_records;
        total.shards += c.shards;
        total.runs += c.runs;
        total.frame_bytes += c.frame_bytes;
        entries += got.len();
        check(design, snap, &got, *pick);
    }
    let n = picks.len().max(1) as u64;
    times.sort_by(|a, b| a.partial_cmp(b).expect("finite"));
    let pct = |q: f64| {
        times
            .get(((times.len() as f64 - 1.0) * q) as usize)
            .copied()
            .unwrap_or(0.0)
    };
    ReadStats {
        samples: picks.len(),
        mean: ReadCounters {
            get_calls: total.get_calls / n,
            get_many_calls: total.get_many_calls / n,
            get_many_records: total.get_many_records / n,
            shards: total.shards / n,
            runs: total.runs / n,
            frame_bytes: total.frame_bytes / n,
        },
        mean_entries: entries as f64 / n as f64,
        p50_us: pct(0.5),
        p95_us: pct(0.95),
    }
}

fn cold_read(dir: &Path, design: Design, built: &Built, samples: usize) -> Option<(f64, f64)> {
    // Spread deterministic pseudo-random picks across the history. A fixed
    // permutation makes runs comparable without adding a benchmark RNG dep.
    let mut picks = sample_ids(&built.snaps, usize::MAX);
    picks.sort_by_key(|pick| {
        let mut x = u64::try_from(*pick)
            .expect("snapshot index fits u64")
            .wrapping_add(0x9E37_79B9_7F4A_7C15);
        x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        x ^ (x >> 31)
    });
    picks.truncate(samples.min(picks.len()));
    let mut times = Vec::with_capacity(picks.len());
    for pick in picks {
        if !bench_evict::evict_dir(dir) {
            eprintln!("vmtouch -e failed; skipping cold sample");
            return None;
        }
        let db = Database::open(dir.to_path_buf()).expect("reopen");
        let store = db.pool(ShardType::State);
        let index = OrderedIndex::<PackfileStorage, ScopedSeqKey>::open(&**store, LOG_NAME);
        let start = Instant::now();
        let got = read_overlay(store, &index, design, &built.snaps[pick].id);
        times.push(start.elapsed().as_secs_f64() * 1e6);
        check(design, &built.snaps[pick], &got, pick);
    }
    times.sort_by(|a, b| a.partial_cmp(b).expect("finite"));
    let percentile = |q: f64| {
        times
            .get(((times.len().saturating_sub(1) as f64) * q) as usize)
            .copied()
            .unwrap_or(0.0)
    };
    Some((percentile(0.5), percentile(0.95)))
}

struct Reachability {
    written_records: u64,
    written_bytes: u64,
    reachable_records: u64,
    reachable_bytes: u64,
}

/// Live leaf commits (commits with no child), which define the retained state.
fn live_leaves(workload: &Workload) -> Vec<usize> {
    let mut has_child = vec![false; workload.commits.len()];
    for commit in &workload.commits {
        for &parent in &commit.parents {
            has_child[parent] = true;
        }
    }
    (0..workload.commits.len())
        .filter(|i| !has_child[*i])
        .collect()
}

/// Payload records reachable from the live leaf snapshots (commits with no
/// children) against every payload record written.
fn reachability(design: Design, built: &Built, workload: &Workload) -> Reachability {
    let mut reachable: BTreeSet<NodeId> = BTreeSet::new();
    for i in live_leaves(workload) {
        let snap = &built.snaps[i];
        match design {
            Design::A | Design::AFold => {
                for (scope, seq) in &snap.segments {
                    for visible in 1..=*seq {
                        reachable.insert(hash16(&[scope.as_slice(), &visible.to_be_bytes()]));
                    }
                }
            }
            Design::B => {
                if let Some(checkpoint) = snap.checkpoint {
                    reachable.insert(checkpoint);
                }
                reachable.extend(snap.tails.iter().copied());
            }
            Design::BWin => {
                if let Some(checkpoint) = snap.checkpoint {
                    reachable.insert(checkpoint);
                }
                reachable.extend(snap.tails.iter().copied());
                for window in &snap.windows {
                    reachable.insert(*window);
                    let members = built
                        .window_members
                        .get(window)
                        .expect("window record was written");
                    reachable.extend(members.iter().copied());
                }
            }
        }
    }
    let mut reachable_bytes = 0_u64;
    for id in &reachable {
        reachable_bytes += built
            .payloads
            .get(id)
            .copied()
            .expect("reachable payload was written");
    }
    Reachability {
        written_records: built.payloads.len() as u64,
        written_bytes: built.payloads.values().sum(),
        reachable_records: reachable.len() as u64,
        reachable_bytes,
    }
}

struct GcStats {
    reachable_records: u64,
    mark_us: f64,
    mark_reads: ReadCounters,
    scanned_records: u64,
    removed_records: u64,
    removed_bytes: u64,
    sweep_us: f64,
}

/// Mark payloads reachable from live heads through real storage reads, scan the
/// payload collection, remove everything unmarked, and re-check the live heads
/// against the model. Snapshot records and A's index entries are not swept.
fn gc_sweep(
    db: &Database,
    design: Design,
    built: &Built,
    workload: &Workload,
) -> Result<GcStats, Box<dyn std::error::Error>> {
    let store = db.pool(ShardType::State);
    let index = OrderedIndex::<PackfileStorage, ScopedSeqKey>::open(&**store, LOG_NAME);
    let leaves = live_leaves(workload);
    store.reset_stats();
    let start = Instant::now();
    let mut reachable: BTreeSet<NodeId> = BTreeSet::new();
    for &leaf in &leaves {
        let snap = &built.snaps[leaf];
        let record = store
            .get(&SNAPSHOTS, &snap.id)?
            .expect("live head snapshot present");
        match design {
            Design::A | Design::AFold => {
                for (scope, up_to) in decode_a_snapshot(&record.bytes) {
                    let end =
                        ScopedSeqKey::new(scope, up_to, i64::MAX, [0xFF; 16], [0xFF; 32]);
                    let mut cursor = None;
                    loop {
                        let page = index.page_range(
                            &scope,
                            cursor.as_ref(),
                            true,
                            PAGE_LIMIT,
                            Bound::Included(end),
                        )?;
                        reachable.extend(page.entries.iter().map(|entry| entry.id));
                        cursor = page.next_cursor;
                        if cursor.is_none() {
                            break;
                        }
                    }
                }
            }
            Design::B => {
                reachable.extend(decode_b_snapshot(&record.bytes));
            }
            Design::BWin => {
                let (checkpoint, windows, tails) = decode_bwin_snapshot(&record.bytes);
                if let Some(checkpoint) = checkpoint {
                    reachable.insert(checkpoint);
                }
                if !windows.is_empty() {
                    for window in store.get_many(&PAYLOADS, &windows)? {
                        let bytes = window.expect("window present").bytes;
                        reachable.extend(
                            bytes
                                .chunks_exact(16)
                                .map(|id| <NodeId>::try_from(id).expect("window id")),
                        );
                    }
                }
                reachable.extend(windows);
                reachable.extend(tails);
            }
        }
    }
    let mark_us = start.elapsed().as_secs_f64() * 1e6;
    let mark_reads = counters(store);

    let expected = reachability(design, built, workload);
    assert_eq!(
        reachable.len() as u64, expected.reachable_records,
        "{} mark phase disagrees with reachability model",
        design.label()
    );

    let start = Instant::now();
    let mut scanned_records = 0_u64;
    let mut found_reachable = 0_u64;
    let mut to_remove: Vec<(NodeId, u64)> = Vec::new();
    for item in store.scan_collection(&PAYLOADS)? {
        let (id, data) = item?;
        scanned_records += 1;
        if reachable.contains(&id) {
            found_reachable += 1;
        } else {
            to_remove.push((id, data.bytes.len() as u64));
        }
    }
    assert_eq!(
        scanned_records,
        built.payloads.len() as u64,
        "{} scan saw a different payload count",
        design.label()
    );
    assert_eq!(
        found_reachable,
        reachable.len() as u64,
        "{} marked payload missing from scan",
        design.label()
    );
    let removed_records = to_remove.len() as u64;
    let removed_bytes: u64 = to_remove.iter().map(|(_, bytes)| *bytes).sum();
    for (id, _) in &to_remove {
        let removed = store.remove(&PAYLOADS, id)?;
        assert!(removed, "{} removing unreachable payload", design.label());
    }
    let sweep_us = start.elapsed().as_secs_f64() * 1e6;

    // The sweep must leave every live head readable and equal to the model.
    for &leaf in &leaves {
        let snap = &built.snaps[leaf];
        let got = read_overlay(store, &index, design, &snap.id);
        check(design, snap, &got, leaf);
    }

    Ok(GcStats {
        reachable_records: reachable.len() as u64,
        mark_us,
        mark_reads,
        scanned_records,
        removed_records,
        removed_bytes,
        sweep_us,
    })
}

fn print_gc(stats: &GcStats) {
    println!(
        "{:<14} payload GC sweep: mark {} rec in {:.0} us (get {} + get_many {} calls / {} recs), scan {} rec, remove {} rec {} B in {:.0} us",
        "",
        stats.reachable_records,
        stats.mark_us,
        stats.mark_reads.get_calls,
        stats.mark_reads.get_many_calls,
        stats.mark_reads.get_many_records,
        stats.scanned_records,
        stats.removed_records,
        stats.removed_bytes,
        stats.sweep_us,
    );
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let params = Params {
        commits: env_usize("MTXDB_OVL_COMMITS", 256).max(16),
        rebase: env_usize("MTXDB_OVL_REBASE", 512),
        tail: env_usize("MTXDB_OVL_TAIL", 16).max(2),
        big: env_usize("MTXDB_OVL_BIG", 20_000),
        reads: env_usize("MTXDB_OVL_READS", 300),
    };
    let cold = std::env::var_os("MTXDB_OVL_COLD").is_some_and(|v| v == "1");
    let cold_samples = env_usize("MTXDB_OVL_COLD_SAMPLES", 25);
    let gc = std::env::var_os("MTXDB_OVL_GC").is_some_and(|v| v == "1");
    let root = std::env::var_os("MTXDB_BENCH_ROOT")
        .map_or_else(std::env::temp_dir, PathBuf::from)
        .join(format!("mtxdb-state-overlay-ab-{}", std::process::id()));
    let _ = fs::remove_dir_all(&root);
    fs::create_dir_all(&root)?;

    println!(
        "commits={} rebase_at={} mutations tail={} big={}  (counters per read are means over sampled snapshots)",
        params.commits, params.rebase, params.tail, params.big
    );
    for workload in workloads(params) {
        println!(
            "\n== {} ({} commits)",
            workload.name,
            workload.commits.len()
        );
        for design in [Design::A, Design::AFold, Design::B, Design::BWin] {
            let dir = root.join(format!(
                "{}-{}",
                workload.name,
                design.label().replace([' ', '+'], "_")
            ));
            let db = Database::open(dir.clone())?;
            let built = build(&db, design, &workload, params)?;
            let w = built.writes;
            let reads = measure_reads(&db, design, &built, params.reads);
            println!(
                "{:<14} write/commit: {:>5.1} rec {:>8.0} B (logical {:>7.0} B; rebases {}, checkpoints {}, branches {})",
                design.label(),
                w.records as f64 / w.commits as f64,
                w.bytes as f64 / w.commits as f64,
                w.logical_bytes as f64 / w.commits as f64,
                w.rebases,
                w.checkpoints,
                w.branches,
            );
            println!(
                "{:<14} read(n={}): entries {:>6.1}  get {} + get_many {} calls / {} recs, shards {}, runs {}, frame {} B  p50 {:.0} us p95 {:.0} us",
                "",
                reads.samples,
                reads.mean_entries,
                reads.mean.get_calls,
                reads.mean.get_many_calls,
                reads.mean.get_many_records,
                reads.mean.shards,
                reads.mean.runs,
                reads.mean.frame_bytes,
                reads.p50_us,
                reads.p95_us,
            );
            let reach = reachability(design, &built, &workload);
            let reclaim = if reach.written_bytes == 0 {
                0.0
            } else {
                100.0 * (reach.written_bytes - reach.reachable_bytes) as f64
                    / reach.written_bytes as f64
            };
            println!(
                "{:<14} payload GC (live heads): written {} rec {} B, reachable {} rec {} B ({reclaim:.1}% bytes reclaimable)",
                "",
                reach.written_records,
                reach.written_bytes,
                reach.reachable_records,
                reach.reachable_bytes,
            );
            if cold {
                drop(db);
                if let Some((p50, p95)) = cold_read(&dir, design, &built, cold_samples) {
                    println!(
                        "{:<14} cold random reads (n={}): p50 {p50:.0} us p95 {p95:.0} us",
                        "",
                        cold_samples.min(built.snaps.len())
                    );
                }
                if gc {
                    let db = Database::open(dir.clone())?;
                    let stats = gc_sweep(&db, design, &built, &workload)?;
                    print_gc(&stats);
                }
            } else if gc {
                let stats = gc_sweep(&db, design, &built, &workload)?;
                print_gc(&stats);
            }
        }
    }
    let _ = fs::remove_dir_all(root);
    Ok(())
}
