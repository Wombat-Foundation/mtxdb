use crate::journal::Journal;
use std::fs;

use super::super::*;

fn fresh_dir(path: PathBuf) -> PathBuf {
    let _ = fs::remove_dir_all(&path);
    fs::create_dir_all(&path).unwrap();
    path
}

/// A deployed `MTXI0001` checkpoint beside a reclaimed shared WAL: a
/// read-only handle cannot rebuild it, so the reload fails. The error must
/// name the unsupported format and the writable-open remedy instead of
/// the generic "retry the read" text, which can never succeed here.
#[test]
fn read_committed_reload_names_unsupported_checkpoint_format() {
    let dir = fresh_dir(
        crate::test_scratch::root().join(format!("mtxdb_legacy_checkpoint_{}", std::process::id())),
    );
    let wal = dir.join("wal.bin");
    let collection = [0x4Eu8; 16];
    let node = [0x0fu8; 16];

    let seed = PackfileStorage::open(dir.clone()).unwrap();
    seed.put(
        &[0x98u8; 16],
        &[0x98u8; 16],
        &NodeData::new(bytes::Bytes::from_static(b"seed")),
    )
    .unwrap();
    seed.sync().unwrap();
    drop(seed);

    let (mut journal, _) = Journal::open(&wal).unwrap();
    journal
        .append_group(&[JournalMutation::Put {
            collection_id: collection,
            node_id: node,
            payload: b"first".to_vec(),
        }])
        .unwrap();
    drop(journal);

    let store = PackfileStorage::open_read_only(dir.clone()).unwrap();
    store
        .enable_read_journal(&wal, crate::ShardType::State)
        .unwrap();

    let (mut journal, _) = Journal::open(&wal).unwrap();
    journal.reclaim_through(1).unwrap();
    drop(journal);

    // Downgrade the on-disk checkpoint to the deployed magic.
    let path = PackfileStorage::index_checkpoint_path(&dir);
    let mut bytes = fs::read(&path).unwrap();
    bytes[..8].copy_from_slice(b"MTXI0001");
    fs::write(&path, bytes).unwrap();

    let error = store
        .get_read_committed(&collection, &[node])
        .expect_err("an unreadable checkpoint cannot close the gap");
    let StorageError::WouldBlock(message) = &error else {
        panic!("expected WouldBlock, got {error:?}");
    };
    assert!(message.contains("MTXI0001"), "{message}");
    assert!(message.contains("writable open"), "{message}");
}
