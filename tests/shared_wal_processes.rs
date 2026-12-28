//! Two real OS processes, one shared WAL.
//!
//! The parent test is the writer: it opens a [`Database`] (which holds
//! the root writer lock for the process's lifetime) and commits a record to
//! the shared segment. It then re-executes this test binary as a *separate*
//! process whose only job is to open the same root read-only and read the
//! committed record through the shared read-committed overlay.
//!
//! This is the cross-process half of the shared durability fence: the reader
//! takes no writer lock, never touches the writer's handle, and must observe
//! a committed record the writer produced in another process.

// Integration tests are test code by construction; this file has no non-test
// items to wrap in a `#[cfg(test)]` module.
#![allow(clippy::tests_outside_test_module)]

#[path = "../src/test_scratch.rs"]
mod test_scratch;

use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use mtxdb::packfile::storage::RunCollectionConfig;
use mtxdb::{
    Database, NodeData, PackfileStorage, PoolPolicies, PoolPolicy, ShardType, StorageEngine,
};

const COLLECTION: [u8; 16] = [0x5a; 16];
const NODE: [u8; 16] = [0x33; 16];
const PAYLOAD: &[u8] = b"committed by the writer process";
const READER_ENV: &str = "MTXDB_SHARED_READER_ROOT";
const STALE_READER_ENV: &str = "MTXDB_SHARED_STALE_READER_ROOT";
const TRANSACTION_READER_ENV: &str = "MTXDB_SHARED_TRANSACTION_READER_ROOT";
const READER_TIMEOUT: Duration = Duration::from_secs(30);

/// The reader-process entry point. Runs only when re-executed with
/// [`READER_ENV`] set; a normal test run (no env) returns immediately.
#[test]
fn reader_process_enters_and_reads() {
    let Ok(root) = std::env::var(READER_ENV) else {
        return;
    };
    let root = PathBuf::from(root);
    let pool_dir = root.join(ShardType::State.as_str());
    let wal_path = root.join("wal.bin");

    let reader = PackfileStorage::open_with(
        pool_dir,
        mtxdb::OpenOptions::read_committed(wal_path, ShardType::State),
    )
    .expect("reader process must open the shared WAL read-only");
    let got = reader
        .get_read_committed(&COLLECTION, &[NODE])
        .expect("read-committed lookup must succeed");
    let got = got[0]
        .as_ref()
        .expect("the writer's committed record must be visible to another process");
    assert_eq!(&got.bytes[..], PAYLOAD);
}

/// A reader that must already be open, with a stale index, before the writer
/// publishes. It establishes its durable baseline with a miss, signals the
/// writer, then re-reads the same key after the writer says it has published.
///
/// This models a long-lived read-only worker: a freshly opened reader can
/// discover an eagerly written frame during its open-time rescan, so only a
/// reader whose index predates the write exercises the read-committed overlay.
#[test]
fn stale_reader_process_baselines_then_rereads_after_publish() {
    let Ok(root) = std::env::var(STALE_READER_ENV) else {
        return;
    };
    let root = PathBuf::from(root);
    let pool_dir = root.join(ShardType::State.as_str());
    let wal_path = root.join("wal.bin");
    let baseline_done = root.join("baseline.done");
    let published = root.join("published.done");
    let result = root.join("reader.result");

    let reader = PackfileStorage::open_with(
        pool_dir,
        mtxdb::OpenOptions::read_committed(wal_path, ShardType::State),
    )
    .expect("reader process must open the shared WAL read-only");
    // Establish the durable baseline before the writer writes. The key is
    // absent, and the reader keeps this index snapshot (and its last-seen
    // durable fingerprint) for the rest of the test.
    let before = reader
        .get_read_committed(&COLLECTION, &[NODE])
        .expect("baseline lookup must succeed");
    assert!(
        before[0].is_none(),
        "baseline read must miss before the writer writes"
    );
    std::fs::write(&baseline_done, b"1").expect("signal baseline ready");

    wait_for(&published, Duration::from_secs(30));
    let after = reader
        .get_read_committed(&COLLECTION, &[NODE])
        .expect("re-read must succeed");
    let saw_it = after[0]
        .as_ref()
        .is_some_and(|data| data.bytes.as_ref() == PAYLOAD);
    let outcome: &[u8] = if saw_it { b"ok" } else { b"miss" };
    std::fs::write(&result, outcome).expect("write reader result");
}

/// Read before, during, and after a transaction. The staged-window read is
/// the cross-process rollback-invisibility check.
#[test]
fn transaction_reader_process_reads_before_during_and_after_commit() {
    let Ok(root) = std::env::var(TRANSACTION_READER_ENV) else {
        return;
    };
    let root = PathBuf::from(root);
    let pool_dir = root.join(ShardType::State.as_str());
    let wal_path = root.join("wal.bin");
    let reader = PackfileStorage::open_with(
        pool_dir,
        mtxdb::OpenOptions::read_committed(wal_path, ShardType::State),
    )
    .expect("reader process must open the shared WAL read-only");
    let sees = |label: &str| {
        let values = reader
            .get_read_committed(&COLLECTION, &[NODE])
            .unwrap_or_else(|error| panic!("{label} lookup failed: {error}"));
        values[0]
            .as_ref()
            .is_some_and(|data| data.bytes.as_ref() == PAYLOAD)
    };
    assert!(!sees("baseline"));
    std::fs::write(root.join("transaction-baseline.done"), b"1").unwrap();
    wait_for(&root.join("transaction-staged.done"), READER_TIMEOUT);
    let staged = sees("staged");
    let staged_result: &[u8] = if staged { b"visible" } else { b"absent" };
    std::fs::write(root.join("transaction-staged.result"), staged_result).unwrap();
    std::fs::write(root.join("transaction-staged-read.done"), b"1").unwrap();
    wait_for(&root.join("transaction-committed.done"), READER_TIMEOUT);
    let committed = sees("committed");
    let committed_result: &[u8] = if committed { b"visible" } else { b"absent" };
    std::fs::write(root.join("transaction-committed.result"), committed_result).unwrap();
}

/// A test temp root that removes itself on drop, including when an assertion
/// panics, so failed runs do not leak stores into the temp directory.
struct TempRoot(PathBuf);

impl TempRoot {
    fn new(tag: &str) -> Self {
        let root = crate::test_scratch::root()
            .join(format!("mtxdb-shared-wal-{tag}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        Self(root)
    }

    fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for TempRoot {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

/// A spawned reader process that kills and reaps itself on drop, so a failed
/// handshake (for example, a panic in [`wait_for`]) cannot strand a reader.
struct ChildGuard(std::process::Child);

impl ChildGuard {
    /// Wait for the child with a deadline, returning its exit status.
    ///
    /// A plain `Child::wait()` can block forever, and this guard's `Drop`
    /// cannot run while the parent is parked inside it, so the bound has to
    /// live here: poll `try_wait`, and on timeout kill and reap before
    /// panicking.
    fn wait_bounded(&mut self, what: &str, timeout: Duration) -> std::process::ExitStatus {
        let started = Instant::now();
        loop {
            if let Some(status) = self.0.try_wait().expect("poll the reader process") {
                return status;
            }
            if started.elapsed() >= timeout {
                let _ = self.0.kill();
                let _ = self.0.wait();
                panic!("{what} did not exit within {timeout:?}");
            }
            std::thread::sleep(Duration::from_millis(5));
        }
    }
}

impl Drop for ChildGuard {
    fn drop(&mut self) {
        let _ = self.0.kill();
        let _ = self.0.wait();
    }
}

/// Spawn `entry` as a separate process with its root-directory env var set.
fn spawn_reader_entry(entry: &str, env_var: &str, root: &Path) -> ChildGuard {
    let exe = std::env::current_exe().expect("current test executable");
    let child = std::process::Command::new(exe)
        .args(["--exact", entry, "--nocapture", "--test-threads=1"])
        .env(env_var, root)
        .spawn()
        .expect("spawn the reader process");
    ChildGuard(child)
}

/// Re-execute this test binary to run only [`reader_process_enters_and_reads`]
/// against `root`, returning whether that process succeeded.
fn spawn_reader(root: &Path) -> bool {
    let mut reader = spawn_reader_entry("reader_process_enters_and_reads", READER_ENV, root);
    reader
        .wait_bounded("reader_process_enters_and_reads", READER_TIMEOUT)
        .success()
}

/// Block until `path` exists, panicking on timeout.
fn wait_for(path: &Path, timeout: Duration) {
    let started = Instant::now();
    while !path.exists() {
        assert!(
            started.elapsed() < timeout,
            "timed out waiting for {}",
            path.display()
        );
        std::thread::sleep(Duration::from_millis(1));
    }
}

#[test]
fn a_reader_process_sees_a_live_writers_committed_record() {
    let root = TempRoot::new("procs");
    let db = Database::open(root.path().to_path_buf()).expect("writer opens the shared root");
    let state = db.pool(ShardType::State);
    state
        .put(
            &COLLECTION,
            &NODE,
            &NodeData::new(bytes::Bytes::from_static(PAYLOAD)),
        )
        .expect("writer commits a record");
    state.sync_all().expect("writer makes it durable");

    assert!(
        spawn_reader(root.path()),
        "the reader process must succeed after a durable write"
    );
}

/// The same cross-process read, but the writer never makes the record durable:
/// it publishes the group without making it durable (`no sync_all`). The
/// worker's index predates the write, so the *only* way it can observe the
/// record is the shared read-committed overlay. This is the guarantee the
/// worker-mode publish path depends on: visibility is not gated on durability,
/// and a stale worker's next read sees a committed-but-unfsynced write as soon
/// as it is published.
#[test]
fn a_stale_worker_sees_a_published_but_not_yet_durable_record() {
    let root = TempRoot::new("published");
    let db = Database::open(root.path().to_path_buf()).expect("writer opens the shared root");
    let state = db.pool(ShardType::State);

    // Start the worker while the store is still empty, so its index snapshot
    // is stale by the time the writer publishes.
    let mut reader = spawn_reader_entry(
        "stale_reader_process_baselines_then_rereads_after_publish",
        STALE_READER_ENV,
        root.path(),
    );
    let baseline_done = root.path().join("baseline.done");
    wait_for(&baseline_done, READER_TIMEOUT);

    state
        .put(
            &COLLECTION,
            &NODE,
            &NodeData::new(bytes::Bytes::from_static(PAYLOAD)),
        )
        .expect("writer commits a record");
    // Publication must advance the read-committed boundary without advancing
    // the durable boundary. This distinguishes a visibility success from an
    // accidental synchronous commit before the reader is allowed to proceed.
    let journal = state.journal().expect("the shared WAL must be available");
    assert!(
        journal.visible_lsn() > journal.committed_lsn(),
        "publication must make the group visible before it is durable"
    );
    std::fs::write(root.path().join("published.done"), b"1").expect("signal publish");

    let status = reader.wait_bounded(
        "stale_reader_process_baselines_then_rereads_after_publish",
        READER_TIMEOUT,
    );
    assert!(status.success(), "the reader process must succeed");
    assert_eq!(
        std::fs::read(root.path().join("reader.result")).expect("reader result"),
        b"ok",
        "the stale worker must see the published-but-unsynced record"
    );

    // Make "published but not durable" explicit rather than inferred: the
    // writer never synced, so the stale worker's visibility came from the
    // journal overlay alone.
    let fsyncs: u64 = ShardType::ALL
        .iter()
        .map(|shard| db.pool(*shard).stats().sync_totals.calls)
        .sum();
    assert_eq!(fsyncs, 0, "the published record must not have been fsynced");
}

#[test]
fn a_reader_process_sees_a_transaction_only_after_commit() {
    let root = TempRoot::new("transaction-visibility");
    let db = Database::open(root.path().to_path_buf()).unwrap();
    let mut reader = spawn_reader_entry(
        "transaction_reader_process_reads_before_during_and_after_commit",
        TRANSACTION_READER_ENV,
        root.path(),
    );
    wait_for(
        &root.path().join("transaction-baseline.done"),
        READER_TIMEOUT,
    );

    let transaction = db.begin_transaction();
    transaction
        .put(
            ShardType::State,
            COLLECTION,
            NODE,
            &NodeData::new(bytes::Bytes::from_static(PAYLOAD)),
        )
        .unwrap();
    std::fs::write(root.path().join("transaction-staged.done"), b"1").unwrap();
    wait_for(
        &root.path().join("transaction-staged-read.done"),
        READER_TIMEOUT,
    );
    assert_eq!(
        std::fs::read(root.path().join("transaction-staged.result")).unwrap(),
        b"absent"
    );
    transaction.commit().unwrap();
    std::fs::write(root.path().join("transaction-committed.done"), b"1").unwrap();

    assert!(reader
        .wait_bounded(
            "transaction_reader_process_reads_before_during_and_after_commit",
            READER_TIMEOUT,
        )
        .success());
    assert_eq!(
        std::fs::read(root.path().join("transaction-committed.result")).unwrap(),
        b"visible"
    );
}

const RUN_COLLECTION: [u8; 16] = [0x42; 16];
const PACKED_COLLECTION: [u8; 16] = [0x43; 16];
const RUN_READER_ENV: &str = "MTXDB_SHARED_RUN_READER_ROOT";
/// The run-backed collection as both the writer and the worker configure it.
const RUN_CONFIG: RunCollectionConfig = RunCollectionConfig {
    collection_id: RUN_COLLECTION,
    value_len: 8,
};

fn run_node(id: u8) -> [u8; 16] {
    [id; 16]
}

fn open_run_database(root: &Path) -> Database {
    let policies = PoolPolicies::default().with(
        ShardType::State,
        PoolPolicy {
            run_collection: Some(RUN_CONFIG),
            ..PoolPolicy::default()
        },
    );
    Database::open_with_policies(root.to_path_buf(), policies).expect("open the writer")
}

fn commit_run(db: &Database, id: u8, value: u64) {
    let txn = db.begin_transaction();
    txn.put(
        ShardType::State,
        RUN_COLLECTION,
        run_node(id),
        &NodeData::new(value.to_be_bytes().to_vec().into()),
    )
    .expect("stage a run write");
    txn.commit().expect("commit a run write");
}

fn commit_other_pool(db: &Database, id: u8) {
    let txn = db.begin_transaction();
    txn.put(
        ShardType::EventDag,
        PACKED_COLLECTION,
        run_node(id),
        &NodeData::new(vec![id; 32].into()),
    )
    .expect("stage another pool's write");
    txn.commit().expect("commit another pool's write");
}

/// The last value [`a_worker_process_reads_while_the_writer_runs`] commits.
const CLIMB_TO: u64 = 600;

/// Read a counter the writer keeps raising, and a record it never changes,
/// until the counter arrives. Neither may ever go back in time; a retryable
/// refusal is allowed. How long the whole climb takes is up to the disk the
/// writer syncs to, so only a counter that stops moving counts as stuck.
fn climb(reader: &PackfileStorage) -> String {
    let mut progressed = Instant::now();
    let (mut last, mut steps, mut reads, mut refused) = (0, 0_u64, 0_u64, 0_u64);
    while last < CLIMB_TO {
        if progressed.elapsed() > READER_TIMEOUT {
            return format!("stuck at {last} after {reads} reads, {refused} refused");
        }
        match reader.get_read_committed(&RUN_COLLECTION, &[run_node(1), run_node(2)]) {
            Ok(got) => {
                let value = |index: usize| {
                    got[index].as_ref().map(|data: &NodeData| {
                        u64::from_be_bytes(data.bytes.as_ref().try_into().expect("8-byte value"))
                    })
                };
                let (Some(counter), Some(20)) = (value(0), value(1)) else {
                    return format!("lost a record at {last}: {:?} {:?}", value(0), value(1));
                };
                if counter < last {
                    return format!("went back from {last} to {counter}");
                }
                if counter > last {
                    steps = steps.saturating_add(1);
                    progressed = Instant::now();
                }
                last = counter;
                reads = reads.saturating_add(1);
            }
            Err(mtxdb::storage::StorageError::WouldBlock(_)) => {
                refused = refused.saturating_add(1);
            }
            Err(error) => return format!("failed at {last}: {error}"),
        }
    }
    format!("arrived after {steps} different values, {reads} reads, {refused} refused")
}

/// A long-lived worker process: answers one command per input line until its
/// input closes. Runs only when re-executed with [`RUN_READER_ENV`] set.
#[test]
fn run_reader_process_serves_commands() {
    let Ok(root) = std::env::var(RUN_READER_ENV) else {
        return;
    };
    let root = PathBuf::from(root);
    let reader = std::sync::Arc::new(
        PackfileStorage::open_with(
            root.join(ShardType::State.as_str()),
            mtxdb::OpenOptions::read_committed(root.join("wal.bin"), ShardType::State)
                .run_collection(RUN_CONFIG),
        )
        .expect("the worker must open the run-backed pool"),
    );
    let number = |data: &NodeData| {
        u64::from_be_bytes(data.bytes.as_ref().try_into().expect("8-byte value")).to_string()
    };
    println!("\nREPLY ready");
    for line in std::io::stdin().lines() {
        let line = line.expect("read a command");
        let mut words = line.split(' ');
        let command = words.next().expect("a command");
        let id = words
            .next()
            .map(|id| run_node(id.parse().expect("a key number")));
        let reply = match command {
            "get" => reader
                .get_read_committed(&RUN_COLLECTION, &[id.expect("a key")])
                .map(|got| got[0].as_ref().map_or("none".to_owned(), number)),
            "token" => reader
                .read_snapshot()
                .and_then(|snapshot| {
                    snapshot.get_with_record_versions(&RUN_COLLECTION, &[id.expect("a key")])
                })
                .map(|(_, versions)| versions[0].to_string()),
            "scan" => reader
                .scan_collection(&RUN_COLLECTION)
                .and_then(Iterator::collect::<Result<Vec<_>, _>>)
                .map(|mut rows| {
                    rows.sort_unstable_by_key(|(id, _)| *id);
                    rows.iter()
                        .map(|(id, data)| format!("{}={}", id[0], number(data)))
                        .collect::<Vec<_>>()
                        .join(",")
                }),
            "climb" => Ok(climb(&reader)),
            "reloads" => Ok(reader.stats().read_reloads.to_string()),
            other => panic!("unknown command {other}"),
        };
        match reply {
            Ok(reply) => println!("\nREPLY {reply}"),
            Err(error) => println!("\nREPLY error: {error}"),
        }
    }
}

struct RunReader {
    child: ChildGuard,
    input: Option<std::process::ChildStdin>,
    replies: std::sync::mpsc::Receiver<String>,
}

impl RunReader {
    fn spawn(root: &Path) -> Self {
        use std::io::BufRead as _;
        let exe = std::env::current_exe().expect("current test executable");
        let mut child = std::process::Command::new(exe)
            .args([
                "--exact",
                "run_reader_process_serves_commands",
                "--nocapture",
                "--test-threads=1",
            ])
            .env(RUN_READER_ENV, root)
            .stdin(std::process::Stdio::piped())
            .stdout(std::process::Stdio::piped())
            .spawn()
            .expect("spawn the run reader");
        let input = child.stdin.take();
        let output = child.stdout.take().expect("piped output");
        let (sender, replies) = std::sync::mpsc::channel();
        std::thread::spawn(move || {
            for line in std::io::BufReader::new(output).lines() {
                let Ok(line) = line else { return };
                if let Some(reply) = line.strip_prefix("REPLY ") {
                    if sender.send(reply.to_owned()).is_err() {
                        return;
                    }
                }
            }
        });
        let reader = Self {
            child: ChildGuard(child),
            input,
            replies,
        };
        assert_eq!(reader.reply(), "ready", "the worker must open");
        reader
    }

    fn reply(&self) -> String {
        self.replies
            .recv_timeout(READER_TIMEOUT)
            .expect("the worker process must answer")
    }

    fn send(&mut self, command: &str) {
        use std::io::Write as _;
        writeln!(self.input.as_mut().expect("open input"), "{command}").expect("send a command");
    }

    fn ask(&mut self, command: &str) -> String {
        self.send(command);
        self.reply()
    }

    fn finish(mut self) {
        self.input = None;
        let status = self.child.wait_bounded("the run reader", READER_TIMEOUT);
        assert!(status.success(), "the run reader failed");
    }
}

/// Every read the worker makes, across commit, flush, overwrite, delete,
/// compaction and reclaim, must match what the writer has committed.
#[test]
fn a_worker_process_follows_a_run_collection() {
    let root = TempRoot::new("run-follow");
    let db = open_run_database(root.path());
    let state = db.pool(ShardType::State);
    commit_run(&db, 1, 10);
    state.sync_all().expect("sync");
    let mut worker = RunReader::spawn(root.path());
    assert_eq!(worker.ask("get 1"), "10", "a flushed record");

    commit_run(&db, 2, 20);
    assert_eq!(worker.ask("get 2"), "20", "committed, not flushed");
    commit_run(&db, 1, 11);
    assert_eq!(worker.ask("get 1"), "11", "overwritten in the log");
    let overwrite = worker.ask("token 1");
    state.sync_all().expect("sync");
    assert_eq!(worker.ask("get 1"), "11", "overwritten in the runs");
    assert_eq!(worker.ask("token 1"), overwrite, "same write, same version");
    assert_eq!(worker.ask("scan"), "1=11,2=20");

    let txn = db.begin_transaction();
    txn.remove(ShardType::State, RUN_COLLECTION, run_node(1))
        .expect("stage a removal");
    txn.commit().expect("commit a removal");
    assert_eq!(worker.ask("get 1"), "none", "removed in the log");
    state.sync_all().expect("sync");
    assert_eq!(worker.ask("get 1"), "none", "removed in the runs");

    // Enough flushes to merge runs, which unlinks files this worker has open.
    for round in 0..24_u8 {
        commit_run(&db, 3 + round, u64::from(round));
        state.sync_all().expect("sync");
        state.compact_runs().expect("compact");
        if round % 5 == 0 {
            assert_eq!(worker.ask("get 2"), "20", "round {round}");
            assert_eq!(worker.ask("get 1"), "none", "round {round}: no old value");
        }
    }
    for round in 0..24_u8 {
        assert_eq!(
            worker.ask(&format!("get {}", 3 + round)),
            round.to_string(),
            "written while the worker was idle"
        );
    }
    let mut fresh = RunReader::spawn(root.path());
    assert_eq!(fresh.ask("scan"), worker.ask("scan"));
    fresh.finish();
    worker.finish();
}

/// The packs can cover a write the runs do not hold yet. The worker must keep
/// serving it from the log, and another pool's reclaim must cost one reload,
/// not one per read.
#[test]
fn a_worker_process_keeps_writes_its_lagging_runs_lack() {
    let root = TempRoot::new("run-lag");
    let db = open_run_database(root.path());
    let state = db.pool(ShardType::State);
    commit_run(&db, 1, 10);
    state.sync_all().expect("sync");
    let mut worker = RunReader::spawn(root.path());
    assert_eq!(worker.ask("get 1"), "10");

    commit_other_pool(&db, 1);
    commit_run(&db, 1, 11);
    commit_run(&db, 2, 20);
    // Checkpoints the packs without flushing the runs.
    state.force_index_checkpoint().expect("checkpoint");
    assert!(
        state.durable_coverage() < state.pack_durable_coverage(),
        "the runs must lag the packs"
    );
    db.pool(ShardType::EventDag).sync_all().expect("sync");

    let before: u64 = worker.ask("reloads").parse().expect("a count");
    assert_eq!(worker.ask("get 1"), "11");
    assert_eq!(worker.ask("get 2"), "20");
    assert_eq!(worker.ask("scan"), "1=11,2=20");
    let after: u64 = worker.ask("reloads").parse().expect("a count");
    assert_eq!(
        after,
        before + 1,
        "the reclaim must force exactly one reload"
    );
    // A worker that starts in this state must see the same.
    let mut fresh = RunReader::spawn(root.path());
    assert_eq!(fresh.ask("scan"), "1=11,2=20");
    fresh.finish();
    worker.finish();
}

/// The same guarantees while the writer commits, flushes, merges and reclaims
/// under the worker, including the window where packs are ahead of runs.
#[test]
fn a_worker_process_reads_while_the_writer_runs() {
    let root = TempRoot::new("run-race");
    let db = open_run_database(root.path());
    let state = db.pool(ShardType::State);
    commit_run(&db, 1, 0);
    commit_run(&db, 2, 20);
    state.sync_all().expect("sync");
    let mut worker = RunReader::spawn(root.path());
    worker.send("climb");
    for value in 1..=CLIMB_TO {
        commit_run(&db, 1, value);
        if value % 3 == 0 {
            commit_other_pool(&db, 1);
        }
        match value % 12 {
            4 => state.force_index_checkpoint().expect("checkpoint"),
            7 => db.pool(ShardType::EventDag).sync_all().expect("sync"),
            11 => {
                state.sync_all().expect("sync");
                state.compact_runs().expect("compact");
            }
            _ => {}
        }
    }
    let outcome = worker.reply();
    println!("{outcome}");
    assert!(outcome.starts_with("arrived"), "{outcome}");
    worker.finish();
}

/// Merging runs unlinks files a worker has open. Its view must keep working
/// until it has a reason to reload.
#[test]
fn a_worker_process_outlives_the_run_files_it_opened() {
    let root = TempRoot::new("run-unlink");
    let db = open_run_database(root.path());
    let state = db.pool(ShardType::State);
    for id in 1..=6 {
        commit_run(&db, id, u64::from(id) * 10);
        state.sync_all().expect("sync");
    }
    let run_files = || {
        let runs = root.path().join(ShardType::State.as_str()).join("runs");
        std::fs::read_dir(runs)
            .expect("list the run stores")
            .flat_map(|store| std::fs::read_dir(store.expect("a store").path()).expect("list runs"))
            .map(|file| file.expect("a file").file_name())
            .filter(|name| name.to_string_lossy().ends_with(".run"))
            .collect::<std::collections::BTreeSet<_>>()
    };
    let mut worker = RunReader::spawn(root.path());
    assert_eq!(worker.ask("get 1"), "10", "before the merge");
    let (files, reloads) = (run_files(), worker.ask("reloads"));
    state.compact_runs().expect("compact");
    assert!(
        files.is_disjoint(&run_files()),
        "the merge must unlink every run the worker opened"
    );
    for id in 1..=6_u64 {
        assert_eq!(worker.ask(&format!("get {id}")), (id * 10).to_string());
    }
    assert_eq!(worker.ask("reloads"), reloads, "it read its old view");
    worker.finish();
}

/// A worker that does not name the run collection must not open the pool: it
/// would read the collection as empty.
#[test]
fn a_worker_without_the_run_collection_is_refused() {
    let root = TempRoot::new("run-unconfigured");
    let db = open_run_database(root.path());
    commit_run(&db, 1, 10);
    db.pool(ShardType::State).sync_all().expect("sync");
    let open = |run: Option<RunCollectionConfig>| {
        let (pool_dir, wal) = (
            root.path().join(ShardType::State.as_str()),
            root.path().join("wal.bin"),
        );
        match run {
            None => PackfileStorage::open_with(
                pool_dir,
                mtxdb::OpenOptions::read_committed(wal, ShardType::State),
            ),
            Some(run) => PackfileStorage::open_with(
                pool_dir,
                mtxdb::OpenOptions::read_committed(wal, ShardType::State).run_collection(run),
            ),
        }
    };
    assert!(open(None).is_err());
    assert!(open(Some(RunCollectionConfig {
        value_len: 16,
        ..RUN_CONFIG
    }))
    .is_err());
    assert!(open(Some(RUN_CONFIG)).is_ok());
}
