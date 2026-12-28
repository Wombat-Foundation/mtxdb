//! `migrate-synapse --check` against a small store in the old key format.

use std::collections::BTreeMap;

use super::*;
use crate::migrations::blake3_format::{
    check, cmd_check, old_event_node_id, recover_event_id, split_metadata_node_id,
};
use crate::migrations::blake3_migrate::{migrate, migrate_with_options};
use crate::migrations::old_room_prefix;
use sha2::{Digest as _, Sha256};

const SERVER: &str = "old.example";

/// The metadata of an invite or the like that came from outside its room: an
/// outlier that is never rejected, whatever its auth events.
const OUTSIDE: &str = r#"{"out_of_band_membership":true}"#;

fn event_collection(canonical_id: &str) -> [u8; 16] {
    derive_collection_id(Some(mtxdb::MEMBER_NAMESPACE_EVNT), canonical_id.as_bytes())
}

fn old_record(metadata: &str, body: &str) -> Vec<u8> {
    let mut record = 3i32.to_be_bytes().to_vec();
    record.extend_from_slice(&u32::try_from(metadata.len()).unwrap().to_be_bytes());
    record.extend_from_slice(metadata.as_bytes());
    record.extend_from_slice(body.as_bytes());
    record
}

/// Store one event the way the old server did: body, then a bare room locator.
/// The collection that holds the locator of the event with this key.
fn locator_bucket(node: [u8; 16]) -> [u8; 16] {
    let bucket = u32::from_le_bytes([node[0], node[1], node[2], node[3]]) % 256;
    event_collection(&format!("sys:event-locator:{bucket}"))
}

fn put_old_event(db: &Database, room: &str, event_id: &str, metadata: &str, body: &str) {
    let node = old_event_node_id(SERVER, event_id);
    let room = event_collection(room);
    let pool = db.pool(ShardType::EventDag);
    pool.put(
        &room,
        &node,
        &NodeData::from_slice(&old_record(metadata, body)),
    )
    .unwrap();
    pool.put(&locator_bucket(node), &node, &NodeData::from_slice(&room))
        .unwrap();
}

fn hashed_id(body: &str, version: &str) -> String {
    format!(
        "${}",
        rezzy::reference_hash(&owned_value(body), version).unwrap()
    )
}

/// One room each of version 1, 11 and 12; five events in all.
fn write_old_store(dir: &Path) {
    let db = Database::open(dir.to_path_buf()).unwrap();

    let v1 = r#"{"type":"m.room.create","state_key":"","event_id":"$one:old.example","room_id":"!v1:old.example","sender":"@a:old.example","content":{"creator":"@a:old.example"},"depth":1,"origin_server_ts":1,"auth_events":[],"prev_events":[]}"#;
    put_old_event(&db, "!v1:old.example", "$one:old.example", "{}", v1);

    let create = r#"{"type":"m.room.create","state_key":"","room_id":"!v11:old.example","sender":"@a:old.example","content":{"room_version":"11"},"depth":1,"origin_server_ts":1,"auth_events":[],"prev_events":[]}"#;
    let member = r#"{"type":"m.room.member","state_key":"@b:old.example","room_id":"!v11:old.example","sender":"@b:old.example","content":{"membership":"join","displayname":"b"},"depth":2,"origin_server_ts":2,"auth_events":[],"prev_events":[]}"#;
    let message = r#"{"type":"m.room.message","room_id":"!v11:old.example","sender":"@a:old.example","content":{"body":"hi"},"depth":3,"origin_server_ts":3,"auth_events":[],"prev_events":[],"unsigned":{"age":5}}"#;
    for (body, metadata) in [
        (create, "{}"),
        (member, r#"{"outlier":true}"#),
        (message, r#"{"soft_failed":true}"#),
    ] {
        put_old_event(
            &db,
            "!v11:old.example",
            &hashed_id(body, "11"),
            metadata,
            body,
        );
    }

    // A v12 create event names no room: the room is named after the event.
    let v12 = r#"{"type":"m.room.create","state_key":"","sender":"@a:old.example","content":{"room_version":"12"},"depth":1,"origin_server_ts":1,"auth_events":[],"prev_events":[]}"#;
    let id = hashed_id(v12, "12");
    put_old_event(&db, &id.replacen('$', "!", 1), &id, "{}", v12);

    db.pool(ShardType::EventDag).sync().unwrap();
}

/// Every file under `dir` with its contents.
fn snapshot(dir: &Path) -> BTreeMap<PathBuf, Vec<u8>> {
    let mut files = BTreeMap::new();
    let mut pending = vec![dir.to_path_buf()];
    while let Some(next) = pending.pop() {
        for entry in std::fs::read_dir(next).unwrap() {
            let path = entry.unwrap().path();
            if path.is_dir() {
                pending.push(path);
            } else {
                let bytes = std::fs::read(&path).unwrap();
                files.insert(path, bytes);
            }
        }
    }
    files
}

/// `mtxdb verify` accepts the store and leaves every file as it was.
fn assert_verified(store: &Path) {
    let before = snapshot(store);
    let report = crate::verify::verify_database(store).unwrap();
    assert!(report.ok(), "{}", report.render());
    assert_eq!(snapshot(store), before, "verify changed the store");
}

#[test]
fn check_recovers_every_event_id_and_leaves_the_store_alone() {
    let dir = unique_temp_dir();
    write_old_store(&dir);
    let before = snapshot(&dir);

    let report = check(&dir, SERVER).unwrap();
    assert_eq!(report.examples, Vec::<String>::new());
    assert!(report.passed());
    assert_eq!(report.recovered, 5);
    assert_eq!(report.rooms, 3);
    assert_eq!(report.soft_failed, 1);
    assert_eq!(report.locators, 5);
    assert_eq!(report.locators_without_event, 0);
    assert_eq!(report.events_without_locator, 0);

    assert!(snapshot(&dir) == before, "the check changed the store");
    let _ = std::fs::remove_dir_all(dir);
}

#[test]
fn check_fails_for_the_wrong_server_name() {
    let dir = unique_temp_dir();
    write_old_store(&dir);
    let report = check(&dir, "other.example").unwrap();
    assert_eq!((report.recovered, report.unrecovered), (0, 5));
    assert!(cmd_check(&dir, "other.example").is_err());
    let _ = std::fs::remove_dir_all(dir);
}

#[test]
fn check_fails_on_a_changed_or_damaged_or_misplaced_event() {
    let dir = unique_temp_dir();
    write_old_store(&dir);
    let db = Database::open(dir.clone()).unwrap();
    let pool = db.pool(ShardType::EventDag);
    let body = r#"{"type":"m.room.topic","state_key":"","room_id":"!v11:old.example","sender":"@a:old.example","content":{},"depth":9,"origin_server_ts":9,"auth_events":[],"prev_events":[]}"#;
    let id = hashed_id(body, "11");
    let room = event_collection("!v11:old.example");
    // The body no longer hashes to the id it is stored under.
    let changed = body.replace("\"depth\":9", "\"depth\":8");
    pool.put(
        &room,
        &old_event_node_id(SERVER, &id),
        &NodeData::from_slice(&old_record("{}", &changed)),
    )
    .unwrap();
    // Not an event record at all.
    pool.put(&room, &[7; 16], &NodeData::from_slice(b"junk"))
        .unwrap();
    // A sound event in another room's collection.
    pool.put(
        &event_collection("!v1:old.example"),
        &old_event_node_id(SERVER, &id),
        &NodeData::from_slice(&old_record("{}", body)),
    )
    .unwrap();
    db.pool(ShardType::EventDag).sync().unwrap();
    drop(db);

    let report = check(&dir, SERVER).unwrap();
    assert_eq!((report.recovered, report.unrecovered), (5, 3));
    assert!(!report.passed());
    let _ = std::fs::remove_dir_all(dir);
}

#[test]
fn a_redacted_event_keeps_its_id() {
    let body = r#"{"type":"m.room.message","room_id":"!v11:old.example","sender":"@a:old.example","content":{"body":"secret"},"depth":3,"origin_server_ts":3,"auth_events":[],"prev_events":[]}"#;
    let id = hashed_id(body, "11");
    let redacted = body.replace(r#""body":"secret""#, "");
    let node = old_event_node_id(SERVER, &id);
    assert_eq!(
        recover_event_id(SERVER, &node, &owned_value(&redacted)),
        Some(id)
    );
}

fn blake3_node(parts: &[&[u8]]) -> [u8; 16] {
    let mut hasher = mtxdb::DigestAlgorithm::Blake3.hasher();
    for part in parts {
        hasher.update(part);
    }
    let digest = hasher.finalize();
    let mut node = [0u8; 16];
    node.copy_from_slice(&digest[..16]);
    node
}

fn old_flat_node(key: &[u8]) -> [u8; 16] {
    let digest = Sha256::digest(key);
    let mut node = [0u8; 16];
    node.copy_from_slice(&digest[..16]);
    node
}

fn namespace_hex(namespace: &str) -> String {
    let digest = Sha256::digest(namespace.as_bytes());
    hex::encode(&digest[..16])
}

fn put_old_flat(db: &Database, key: &[u8], value: &[u8]) {
    let collection = derive_collection_id(Some(mtxdb::MEMBER_NAMESPACE_INTL), b"sys:flat-kv");
    db.pool(ShardType::State)
        .put(
            &collection,
            &old_flat_node(key),
            &NodeData::from_slice(value),
        )
        .unwrap();
}

/// Store a room's state the way the live server does, under one state group.
fn put_old_state(store: &Path, room: &str, group: i64, state: &[(&str, &str, &str)]) {
    let mut lattice = rezzy::incremental::LtHash::default();
    for (event_type, state_key, event_id) in state {
        lattice.insert(event_type, state_key, event_id);
    }
    let entries = state.iter().map(|(event_type, state_key, event_id)| {
        let key = format!("[\"{event_type}\",\"{state_key}\"]");
        (key, (*event_id).to_owned())
    });
    let tree = mtxdb::hamt::build_hamt(room.as_bytes(), entries);
    let id = rezzy::hamt::state_group_id_from_lthash(&lattice);
    let prefix = old_room_prefix(room);
    let encoded_root =
        mtxdb::state_hamt::encode_state_hamt_root(&prefix, room, &tree.structural_hash, &lattice);
    let mut records = vec![
        (old_pointer_node(SERVER, group), id.to_vec()),
        (old_state_root_node(SERVER, &id), encoded_root),
        (
            old_state_refcount_node(SERVER, &id),
            1_u64.to_be_bytes().to_vec(),
        ),
    ];
    for (hash, bytes) in mtxdb::hamt_store::encode_nodes(&tree) {
        records.push((mtxdb::state_hamt_node_id(&hash), bytes));
    }
    let collection = blake3_node(&[b"mtxdb/member/v1", b"STAT", &prefix]);
    let db = Database::open(store.to_path_buf()).unwrap();
    for (node, bytes) in records {
        db.pool(ShardType::State)
            .put(&collection, &node, &NodeData::from_slice(&bytes))
            .unwrap();
    }
    db.pool(ShardType::State).sync().unwrap();
    drop(db);
    put_old_room_index(store, group, prefix);
}

fn put_old_room_index(store: &Path, group: i64, prefix: [u8; 8]) {
    use std::io::Write as _;

    let digest = Sha256::digest(SERVER.as_bytes());
    let dir = store.join("room_index");
    std::fs::create_dir_all(&dir).unwrap();
    let entry = [
        &b"MTRI"[..],
        &digest[..16],
        &group.to_be_bytes(),
        prefix.as_slice(),
    ]
    .concat();
    let mut file = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(dir.join(format!("index-{:02x}.bin", digest[0] % 64)))
        .unwrap();
    file.write_all(&entry).unwrap();
}

fn put_old_state_group(db: &Database, event_id: &str, group: i64) {
    let key = format!("event_to_state_group:{}:{event_id}", namespace_hex(SERVER));
    put_old_flat(db, key.as_bytes(), &group.to_be_bytes());
}

#[test]
#[allow(clippy::too_many_lines)]
fn migrate_converts_events_locators_and_flat_kv_into_a_fresh_store() {
    let root = unique_temp_dir();
    std::fs::create_dir_all(&root).unwrap();
    let source = root.join("source");
    write_old_store(&source);
    let v1_id = "$one:old.example".to_owned();
    let create_id = hashed_id(
        r#"{"type":"m.room.create","state_key":"","room_id":"!v11:old.example","sender":"@a:old.example","content":{"room_version":"11"},"depth":1,"origin_server_ts":1,"auth_events":[],"prev_events":[]}"#,
        "11",
    );
    let message_id = hashed_id(
        r#"{"type":"m.room.message","room_id":"!v11:old.example","sender":"@a:old.example","content":{"body":"hi"},"depth":3,"origin_server_ts":3,"auth_events":[],"prev_events":[],"unsigned":{"age":5}}"#,
        "11",
    );
    let v12_body = r#"{"type":"m.room.create","state_key":"","sender":"@a:old.example","content":{"room_version":"12"},"depth":1,"origin_server_ts":1,"auth_events":[],"prev_events":[]}"#;
    let create_v12_id = hashed_id(v12_body, "12");

    let db = Database::open(source.clone()).unwrap();
    let ns_hex = namespace_hex(SERVER);
    for (index, event_id) in [&v1_id, &create_id, &message_id, &create_v12_id]
        .into_iter()
        .enumerate()
    {
        let state_group = 10 + i64::try_from(index).expect("test index fits i64");
        let key = format!("event_to_state_group:{ns_hex}:{event_id}").into_bytes();
        put_old_flat(&db, &key, &state_group.to_be_bytes());
        let mut refcount_key = format!("state_group_refcount:{ns_hex}:").into_bytes();
        refcount_key.extend_from_slice(&state_group.to_be_bytes());
        put_old_flat(&db, &refcount_key, &1_i64.to_be_bytes());
    }
    let mut v11_refcount = format!("state_group_refcount:{ns_hex}:").into_bytes();
    v11_refcount.extend_from_slice(&12_i64.to_be_bytes());
    // A count the old server got wrong.
    put_old_flat(&db, &v11_refcount, &5_i64.to_be_bytes());
    db.pool(ShardType::State).sync().unwrap();
    drop(db);
    let create = |id: &str| [("m.room.create", "", id.to_owned())];
    let v12_room = create_v12_id.replacen('$', "!", 1);
    // Nobody has joined, so the message was rejected.
    for (room, group, state) in [
        ("!v1:old.example", 10, create(&v1_id)),
        ("!v11:old.example", 11, create(&create_id)),
        ("!v11:old.example", 12, create(&create_id)),
        (v12_room.as_str(), 13, create(&create_v12_id)),
    ] {
        let state = state
            .each_ref()
            .map(|(kind, key, id)| (*kind, *key, id.as_str()));
        put_old_state(&source, room, group, &state);
    }

    let before = snapshot(&source);
    let dest = root.join("dest");
    migrate(&source, &dest, SERVER, SERVER).unwrap();
    assert_verified(&dest);
    assert!(snapshot(&source) == before, "migration modified the source");

    let layout = DatabaseLayout::open_read_only(dest.clone()).unwrap();
    let dag = PackfileStorage::open_with(
        layout.pool_path(ShardType::EventDag),
        mtxdb::OpenOptions::read_committed(layout.shared_wal_path(), ShardType::EventDag),
    )
    .unwrap();
    let runs = mtxdb::interop::event_state_group_runs();
    let state = PackfileStorage::open_with(
        layout.pool_path(ShardType::State),
        mtxdb::OpenOptions::read_committed(layout.shared_wal_path(), ShardType::State)
            .config(*crate::runtime_config())
            .run_collection(runs),
    )
    .unwrap();

    let message_node = mtxdb::event_record_id(message_id.as_bytes());
    let message_room = event_collection("!v11:old.example");
    let record_bytes = dag
        .get_read_committed(&message_room, &[message_node])
        .unwrap()
        .pop()
        .unwrap()
        .unwrap()
        .bytes
        .to_vec();
    let record =
        mtxdb::event_record::decode_event_record_for(message_id.as_bytes(), &record_bytes).unwrap();
    assert_eq!(record.format_version, Some(3));
    assert_eq!(record.status.rejection, Some(1));
    assert_eq!(record.status.soft_fail, Some(0));
    assert!(!record.status.outlier);
    assert!(std::str::from_utf8(&record.application)
        .unwrap()
        .contains("soft_failed"));

    let bucket = u32::from_le_bytes([
        message_node[0],
        message_node[1],
        message_node[2],
        message_node[3],
    ]) % 256;
    let locator_collection = event_collection(&format!("sys:event-locator:{bucket}"));
    let locator = state
        .get_read_committed(&locator_collection, &[message_node])
        .unwrap()
        .pop()
        .unwrap()
        .unwrap();
    assert_eq!(locator.bytes.as_ref(), message_room.as_slice());

    let flat_collection = derive_collection_id(Some(mtxdb::MEMBER_NAMESPACE_INTL), b"sys:flat-kv");
    let mapping = state
        .get_read_committed(&runs.collection_id, &[message_node])
        .unwrap()
        .pop()
        .unwrap()
        .unwrap();
    assert_eq!(mapping.bytes.as_ref(), 12_i64.to_be_bytes());
    let count = state
        .get_read_committed(
            &flat_collection,
            &[mtxdb::interop::state_group_refcount_id(12)],
        )
        .unwrap()
        .pop()
        .unwrap()
        .unwrap();
    assert_eq!(
        mtxdb::interop::decode_state_group_refcount(12, &count.bytes).unwrap(),
        1,
        "the count comes from the mappings"
    );

    let marker_node = blake3_node(&[b"mtxdb:format"]);
    let marker = state
        .get_read_committed(&flat_collection, &[marker_node])
        .unwrap()
        .pop()
        .unwrap()
        .unwrap();
    assert_eq!(marker.bytes.as_ref(), b"blake3-event-record-v2");

    let _ = std::fs::remove_dir_all(root);
}

fn old_state_root_node(namespace: &str, state_group_id: &[u8; 32]) -> [u8; 16] {
    let len = u32::try_from(namespace.len()).unwrap();
    let mut hasher = Sha256::new();
    hasher.update(b"hamt:root-id:v1:");
    hasher.update(len.to_be_bytes());
    hasher.update(namespace.as_bytes());
    hasher.update(state_group_id);
    let digest = hasher.finalize();
    let mut node = [0u8; 16];
    node.copy_from_slice(&digest[..16]);
    node
}

fn old_state_refcount_node(namespace: &str, state_group_id: &[u8; 32]) -> [u8; 16] {
    let len = u32::try_from(namespace.len()).unwrap();
    let mut hasher = Sha256::new();
    hasher.update(b"hamt:root-refcount:v1:");
    hasher.update(len.to_be_bytes());
    hasher.update(namespace.as_bytes());
    hasher.update(state_group_id);
    let digest = hasher.finalize();
    let mut node = [0u8; 16];
    node.copy_from_slice(&digest[..16]);
    node
}

fn old_pointer_node(namespace: &str, state_group: i64) -> [u8; 16] {
    let mut hasher = Sha256::new();
    hasher.update(b"hamt:root:");
    hasher.update(namespace.as_bytes());
    hasher.update(state_group.to_be_bytes());
    let digest = hasher.finalize();
    let mut node = [0u8; 16];
    node.copy_from_slice(&digest[..16]);
    node
}

fn old_auth_node(parts: &[&[u8]]) -> [u8; 16] {
    let mut hasher = Sha256::new();
    for part in parts {
        hasher.update(part);
    }
    let digest = hasher.finalize();
    let mut node = [0u8; 16];
    node.copy_from_slice(&digest[..16]);
    node
}

#[test]
#[allow(clippy::too_many_lines)]
fn migrate_converts_state_roots_auth_and_room_index() {
    let root = unique_temp_dir();
    std::fs::create_dir_all(&root).unwrap();
    let source = root.join("source");
    let db = Database::open(source.clone()).unwrap();
    let state_room = "!state-room:old.example";
    let prefix = old_room_prefix(state_room);
    let new_prefix = mtxdb::state_hamt::room_hamt_prefix(state_room);
    assert_ne!(prefix, new_prefix);
    let entries = [(
        "m.room.create".to_owned(),
        String::new(),
        "$create:old.example".to_owned(),
    )];
    let build = |prefix: &[u8; 8]| {
        mtxdb::state_hamt::build_state_hamt(state_room, prefix, &entries).unwrap()
    };
    let state_tree = build(&prefix);
    // As production's `room_id_from_prefix` derives it.
    let stat = blake3_node(&[b"mtxdb/member/v1", b"STAT", &prefix]);
    let state_pool = db.pool(ShardType::State);
    let root_node = old_state_root_node(SERVER, &state_tree.state_group_id);
    state_pool
        .put(
            &stat,
            &root_node,
            &NodeData::from_slice(&state_tree.root_record),
        )
        .unwrap();
    let refcount_node = old_state_refcount_node(SERVER, &state_tree.state_group_id);
    state_pool
        .put(
            &stat,
            &refcount_node,
            &NodeData::from_slice(&2_u64.to_be_bytes()),
        )
        .unwrap();
    let pointer_node = old_pointer_node(SERVER, 42);
    state_pool
        .put(
            &stat,
            &pointer_node,
            &NodeData::from_slice(&state_tree.state_group_id),
        )
        .unwrap();
    for (hash, bytes) in &state_tree.nodes {
        let mut node = [0u8; 16];
        node.copy_from_slice(&hash[..16]);
        state_pool
            .put(&stat, &node, &NodeData::from_slice(bytes))
            .unwrap();
    }

    let auth = mtxdb::derive_member_collection_id_from_group(
        mtxdb::MEMBER_NAMESPACE_AUTH,
        mtxdb::derive_group_full_id(state_room.as_bytes()),
    )
    .unwrap();
    let counter = old_auth_node(&[b"authchain:counter"]);
    state_pool
        .put(&auth, &counter, &NodeData::from_slice(&1_u64.to_be_bytes()))
        .unwrap();
    let fwd = old_auth_node(&[b"authchain:fwd:", b"$auth"]);
    state_pool
        .put(&auth, &fwd, &NodeData::from_slice(&1_u32.to_be_bytes()))
        .unwrap();
    let rev = old_auth_node(&[b"authchain:rev:", &1_u32.to_be_bytes()]);
    state_pool
        .put(&auth, &rev, &NodeData::from_slice(b"$auth"))
        .unwrap();
    let edge = old_auth_node(&[b"authchain:edges:", &1_u32.to_be_bytes()]);
    state_pool
        .put(&auth, &edge, &NodeData::from_slice(&[1, 0, 0, 0, 0]))
        .unwrap();
    let child = old_auth_node(&[b"authchain:children:", &1_u32.to_be_bytes()]);
    state_pool
        .put(&auth, &child, &NodeData::from_slice(&[1, 0, 0, 0, 0]))
        .unwrap();

    state_pool.sync().unwrap();
    drop(db);

    put_old_room_index(&source, 42, prefix);

    let dest = root.join("dest");
    let report = crate::migrations::state_check::check_state_side(&source, SERVER, SERVER).unwrap();
    assert!(report.problems.is_empty(), "{:?}", report.problems);
    assert_eq!(report.counts["state roots"], 1);
    assert_eq!(report.counts["state root counts"], 1);
    assert_eq!(report.counts["state group pointers"], 1);
    assert_eq!(report.counts["state tree nodes"], state_tree.nodes.len());
    migrate(&source, &dest, SERVER, SERVER).unwrap();
    assert_verified(&dest);
    let new_stat = blake3_node(&[b"mtxdb/member/v1", b"STAT", &new_prefix]);

    let layout = DatabaseLayout::open_read_only(dest.clone()).unwrap();
    let runs = mtxdb::interop::event_state_group_runs();
    let state = PackfileStorage::open_with(
        layout.pool_path(ShardType::State),
        mtxdb::OpenOptions::read_committed(layout.shared_wal_path(), ShardType::State)
            .config(*crate::runtime_config())
            .run_collection(runs),
    )
    .unwrap();
    assert_eq!(
        state
            .get_read_committed(
                &new_stat,
                &[mtxdb::interop::hamt_root_id(&state_tree.state_group_id)],
            )
            .unwrap()[0]
            .as_ref()
            .unwrap()
            .bytes
            .as_ref(),
        build(&new_prefix).root_record.as_slice()
    );
    assert_eq!(
        state
            .get_read_committed(
                &new_stat,
                &[mtxdb::interop::hamt_root_refcount_id(
                    &state_tree.state_group_id
                )],
            )
            .unwrap()[0]
            .as_ref()
            .unwrap()
            .bytes
            .as_ref(),
        2_u64.to_be_bytes()
    );
    assert_eq!(
        state
            .get_read_committed(&new_stat, &[mtxdb::interop::hamt_root_pointer_id(42)])
            .unwrap()[0]
            .as_ref()
            .unwrap()
            .bytes
            .as_ref(),
        &state_tree.state_group_id
    );
    for (hash, bytes) in &state_tree.nodes {
        let mut node = [0u8; 16];
        node.copy_from_slice(&hash[..16]);
        assert_eq!(
            state.get_read_committed(&new_stat, &[node]).unwrap()[0]
                .as_ref()
                .unwrap()
                .bytes
                .as_ref(),
            bytes.as_slice()
        );
    }
    assert!(state
        .collection_ids()
        .iter()
        .all(|collection| *collection != auth && *collection != stat));

    let index_bytes = std::fs::read(
        dest.join("room_index")
            .join(format!("index-{:02x}.bin", 42)),
    )
    .unwrap();
    assert_eq!(index_bytes.len(), 20);
    assert_eq!(&index_bytes[..4], b"MTRI");
    assert_eq!(
        i64::from_be_bytes(index_bytes[4..12].try_into().unwrap()),
        42
    );
    assert_eq!(&index_bytes[12..20], new_prefix.as_slice());

    let _ = std::fs::remove_dir_all(root);
}

/// The converted adjacency holds each event's full auth list. In a v12 room that
/// includes the create event, which the room id implies and the body leaves out.
#[test]
fn converted_events_keep_their_auth_edges() {
    let root = unique_temp_dir();
    std::fs::create_dir_all(&root).unwrap();
    let source = root.join("source");
    let v1 = r#"{"type":"m.room.message","event_id":"$out:old.example","room_id":"!v1:old.example","sender":"@a:old.example","content":{"body":"hi"},"depth":2,"origin_server_ts":2,"auth_events":[["$create:old.example",{"sha256":"x"}]],"prev_events":[["$one:old.example",{"sha256":"x"}]]}"#;
    let v12 = r#"{"type":"m.room.message","room_id":"!createhash","sender":"@a:old.example","content":{"body":"hi"},"depth":2,"origin_server_ts":2,"auth_events":["$member"],"prev_events":["$member"]}"#;
    let v12_id = hashed_id(v12, "12");
    let outlier = OUTSIDE;
    let db = Database::open(source.clone()).unwrap();
    put_old_event(&db, "!v1:old.example", "$out:old.example", outlier, v1);
    put_old_event(&db, "!createhash", &v12_id, outlier, v12);
    db.pool(ShardType::EventDag).sync().unwrap();
    drop(db);

    let dest = root.join("dest");
    migrate(&source, &dest, SERVER, SERVER).unwrap();
    assert_verified(&dest);

    let db =
        Database::open_with_policies(dest, mtxdb::interop::homeserver_pool_policies()).unwrap();
    let record = |room: &str, event_id: &str, prev: &[&str], auth: &[&str]| {
        mtxdb::csr_adjacency::CsrAdjacency::for_collection(&event_collection(room)).record_events(
            &db,
            &[mtxdb::csr_adjacency::EventRecord {
                event_id,
                prev,
                auth,
                relation: None,
            }],
        )
    };
    // Recording an event again succeeds only if every edge matches.
    for (room, event_id, prev, auth) in [
        (
            "!v1:old.example",
            "$out:old.example",
            "$one:old.example",
            &["$create:old.example"][..],
        ),
        (
            "!createhash",
            v12_id.as_str(),
            "$member",
            &["$member", "$createhash"][..],
        ),
    ] {
        record(room, event_id, &[prev], auth).unwrap();
        assert!(record(room, event_id, &[prev], &[]).is_err());
        assert!(record(room, event_id, &["$other"], auth).is_err());
    }
    drop(db);
    let _ = std::fs::remove_dir_all(root);
}

/// Store an old AUTH collection for `room`: each event with its auth events.
fn put_old_auth(db: &Database, room: &str, events: &[(&str, &[&str])]) {
    let auth = mtxdb::derive_member_collection_id_from_group(
        mtxdb::MEMBER_NAMESPACE_AUTH,
        mtxdb::derive_group_full_id(room.as_bytes()),
    )
    .unwrap();
    let mut shorts: Vec<&str> = Vec::new();
    for (event_id, auth_ids) in events {
        for id in std::iter::once(event_id).chain(*auth_ids) {
            if !shorts.contains(id) {
                shorts.push(id);
            }
        }
    }
    let short = |id: &str| {
        u32::try_from(shorts.iter().position(|s| *s == id).unwrap())
            .unwrap()
            .saturating_add(1)
    };
    let list = |ids: &[u32]| {
        let mut out = vec![1];
        out.extend(u32::try_from(ids.len()).unwrap().to_be_bytes());
        out.extend(ids.iter().flat_map(|id| id.to_be_bytes()));
        out
    };
    let mut records: Vec<([u8; 16], Vec<u8>)> = vec![(
        old_auth_node(&[b"authchain:counter"]),
        (shorts.len() as u64).to_be_bytes().to_vec(),
    )];
    for id in &shorts {
        let number = short(id).to_be_bytes();
        records.push((
            old_auth_node(&[b"authchain:fwd:", id.as_bytes()]),
            number.to_vec(),
        ));
        records.push((
            old_auth_node(&[b"authchain:rev:", &number]),
            id.as_bytes().to_vec(),
        ));
        let children: Vec<u32> = events
            .iter()
            .filter(|(_, auth_ids)| auth_ids.contains(id))
            .map(|(child, _)| short(child))
            .collect();
        if !children.is_empty() {
            records.push((
                old_auth_node(&[b"authchain:children:", &number]),
                list(&children),
            ));
        }
    }
    for (event_id, auth_ids) in events {
        let auth_ids: Vec<u32> = auth_ids.iter().map(|id| short(id)).collect();
        records.push((
            old_auth_node(&[b"authchain:edges:", &short(event_id).to_be_bytes()]),
            list(&auth_ids),
        ));
    }
    for (node, value) in records {
        db.pool(ShardType::State)
            .put(&auth, &node, &NodeData::from_slice(&value))
            .unwrap();
    }
    db.pool(ShardType::State).sync().unwrap();
}

/// A rejected event keeps its auth edges, and gets no `prev` row that would stop
/// it being accepted later. Old AUTH records that contradict a body are refused.
#[test]
fn rejected_events_convert_and_old_auth_is_checked() {
    let canonical_room = "!v1:old.example";
    // The server rejects an event with a field this long.
    let long = "k".repeat(300);
    let event = |id: &str, auth: &str| {
        format!(
            r#"{{"type":"m.room.topic","state_key":"{long}","event_id":"{id}","room_id":"{canonical_room}","sender":"@a:old.example","content":{{}},"depth":2,"origin_server_ts":2,"auth_events":[{auth}],"prev_events":[["$create:x",{{"sha256":"x"}}]]}}"#
        )
    };
    let create = r#"["$create:x",{"sha256":"x"}]"#;
    let run = |old_auth: &[(&str, &[&str])]| {
        let root = unique_temp_dir();
        std::fs::create_dir_all(&root).unwrap();
        let source = root.join("source");
        let db = Database::open(source.clone()).unwrap();
        put_old_event(
            &db,
            canonical_room,
            "$bad:x",
            "{}",
            &event("$bad:x", create),
        );
        put_old_auth(&db, canonical_room, old_auth);
        db.pool(ShardType::EventDag).sync().unwrap();
        drop(db);
        let dest = root.join("dest");
        let result = migrate(&source, &dest, SERVER, SERVER);
        (root, dest, result)
    };

    let (root, dest, result) = run(&[("$create:x", &[]), ("$bad:x", &["$create:x"])]);
    result.unwrap();
    let db =
        Database::open_with_policies(dest, mtxdb::interop::homeserver_pool_policies()).unwrap();
    let adjacency =
        mtxdb::csr_adjacency::CsrAdjacency::for_collection(&event_collection(canonical_room));
    assert_eq!(
        adjacency.auth_of(&db, "$bad:x").unwrap(),
        Some(vec!["$create:x".to_owned()])
    );
    assert_eq!(adjacency.prev_of(&db, "$bad:x").unwrap(), None);
    drop(db);
    let _ = std::fs::remove_dir_all(root);

    // `$gone:x` has edges but no body to check them against.
    let (root, dest, result) = run(&[("$bad:x", &["$create:x"]), ("$gone:x", &["$create:x"])]);
    let error = result.unwrap_err().to_string();
    assert!(error.contains("$gone:x"), "{error}");
    assert!(!dest.exists());
    let _ = std::fs::remove_dir_all(root);

    let (root, dest, result) = run(&[("$create:x", &[]), ("$bad:x", &["$create:x", "$extra:x"])]);
    let error = result.unwrap_err().to_string();
    assert!(error.contains("differ from their bodies"), "{error}");
    assert!(error.contains("$bad:x"), "{error}");
    assert!(!dest.exists());
    let _ = std::fs::remove_dir_all(root);
}

#[test]
fn state_dag_events_take_their_auth_events_from_the_metadata() {
    use crate::migrations::blake3_migrate::event_auth_ids;
    use rezzy::json::Value;

    let body =
        Value::parse_bytes(br#"{"type":"m.room.message","prev_state_events":["$s"]}"#).unwrap();
    let metadata = Value::parse_bytes(br#"{"calculated_auth_event_ids":["$a","$b"]}"#).unwrap();
    assert_eq!(
        event_auth_ids(5, Some(&metadata), &body, "!room").unwrap(),
        Some(vec!["$a".to_owned(), "$b".to_owned()])
    );
    // Never calculated is not the same as having no auth events.
    assert_eq!(event_auth_ids(5, None, &body, "!room").unwrap(), None);

    // Other formats read the body, plus the create event it leaves out.
    let body = Value::parse_bytes(
        br#"{"type":"m.room.message","room_id":"!create","auth_events":["$a"]}"#,
    )
    .unwrap();
    assert_eq!(
        event_auth_ids(4, None, &body, "!create").unwrap(),
        Some(vec!["$a".to_owned(), "$create".to_owned()])
    );
}

/// State events carry their whole auth chain. Messages do not, and neither does a
/// state event with an auth event that is not in the store.
#[test]
fn converted_state_events_carry_their_auth_closure() {
    let root = unique_temp_dir();
    std::fs::create_dir_all(&root).unwrap();
    let source = root.join("source");
    let room_id = "!v1:old.example";
    let db = Database::open(source.clone()).unwrap();
    let auth_of = |id: &str, state: bool, auth: &[&str]| {
        let auth: Vec<String> = auth
            .iter()
            .map(|id| format!(r#"["{id}",{{"sha256":"x"}}]"#))
            .collect();
        let rejected = id == "$rejected:x";
        // The server rejects an event with a field this long.
        let key = "k".repeat(if rejected { 300 } else { 1 });
        let state = if state {
            format!(r#""state_key":"{key}","#)
        } else {
            String::new()
        };
        let body = format!(
            r#"{{"type":"x",{state}"event_id":"{id}","room_id":"{room_id}","sender":"@a:old.example","content":{{}},"depth":2,"origin_server_ts":2,"auth_events":[{}],"prev_events":[]}}"#,
            auth.join(",")
        );
        put_old_event(
            &db,
            room_id,
            id,
            if rejected { "{}" } else { OUTSIDE },
            &body,
        );
    };
    auth_of("$create:x", true, &[]);
    auth_of("$member:x", true, &["$create:x"]);
    auth_of("$power:x", true, &["$create:x", "$member:x"]);
    auth_of("$rejected:x", true, &["$power:x"]);
    auth_of("$message:x", false, &["$power:x"]);
    auth_of("$gap:x", true, &["$create:x", "$never-stored:x"]);
    auth_of("$after-gap:x", true, &["$gap:x"]);
    db.pool(ShardType::EventDag).sync().unwrap();
    drop(db);
    let dest = root.join("dest");
    migrate(&source, &dest, SERVER, SERVER).unwrap();
    assert_verified(&dest);

    let db =
        Database::open_with_policies(dest, mtxdb::interop::homeserver_pool_policies()).unwrap();
    let collection = event_collection(room_id);
    let adjacency = mtxdb::csr_adjacency::CsrAdjacency::for_collection(&collection);
    let closure = |id: &str| {
        let record = db
            .pool(ShardType::EventDag)
            .get(&collection, &mtxdb::event_record_id(id.as_bytes()))
            .unwrap()
            .unwrap();
        let bytes = mtxdb::event_record::decode_event_record_for(id.as_bytes(), &record.bytes)
            .unwrap()
            .auth_closure?;
        let set = mtxdb::BitmapSet::decode_in_domain(&bytes, adjacency.closure_domain()).unwrap();
        let ids: Vec<u32> = set.iter().collect();
        let mut names: Vec<String> = adjacency
            .resolve_event_ids(&db, &ids)
            .unwrap()
            .into_iter()
            .map(Option::unwrap)
            .collect();
        names.sort();
        Some(names)
    };
    let names = |ids: &[&str]| Some(ids.iter().map(|id| (*id).to_owned()).collect::<Vec<_>>());
    assert_eq!(closure("$create:x"), names(&[]));
    assert_eq!(closure("$member:x"), names(&["$create:x"]));
    assert_eq!(
        closure("$rejected:x"),
        names(&["$create:x", "$member:x", "$power:x"])
    );
    assert_eq!(closure("$message:x"), None);
    assert_eq!(closure("$gap:x"), None);
    assert_eq!(closure("$after-gap:x"), None);
    drop(db);
    let _ = std::fs::remove_dir_all(root);
}

/// Backfill looks up the events after a gap through the missing event's locator.
#[test]
fn a_missing_previous_event_gets_a_locator() {
    let root = unique_temp_dir();
    std::fs::create_dir_all(&root).unwrap();
    let source = root.join("source");
    let room_id = "!v1:old.example";
    let db = Database::open(source.clone()).unwrap();
    // The server rejects an event with a field this long.
    let long = "x".repeat(300);
    for (id, prev, kind, metadata) in [
        ("$after-gap:x", "$purged:x", "x", OUTSIDE),
        ("$refused:x", "$unknown:x", long.as_str(), "{}"),
    ] {
        let body = format!(
            r#"{{"type":"{kind}","event_id":"{id}","room_id":"{room_id}","sender":"@a:old.example","content":{{}},"depth":2,"origin_server_ts":2,"auth_events":[],"prev_events":[["{prev}",{{"sha256":"x"}}]]}}"#
        );
        put_old_event(&db, room_id, id, metadata, &body);
    }
    db.pool(ShardType::EventDag).sync().unwrap();
    drop(db);
    let dest = root.join("dest");
    migrate(&source, &dest, SERVER, SERVER).unwrap();
    assert_verified(&dest);

    let db =
        Database::open_with_policies(dest, mtxdb::interop::homeserver_pool_policies()).unwrap();
    let locator = |id: &str| {
        let node = mtxdb::event_record_id(id.as_bytes());
        db.pool(ShardType::State)
            .get(&locator_bucket(node), &node)
            .unwrap()
            .map(|record| record.bytes.to_vec())
    };
    let collection = event_collection(room_id);
    assert_eq!(locator("$after-gap:x"), Some(collection.to_vec()));
    assert_eq!(locator("$purged:x"), Some(collection.to_vec()));
    // A rejected event's previous events are not recorded.
    assert_eq!(locator("$unknown:x"), None);
    drop(db);
    std::fs::remove_dir_all(&root).unwrap();
}

/// Builds before 2026-11-20 kept an event's metadata in a record of its own.
#[test]
fn check_tells_leftover_metadata_from_unknown_records() {
    let dir = unique_temp_dir();
    write_old_store(&dir);
    let room = event_collection("!v1:old.example");
    let put = |node: [u8; 16], value: &[u8]| {
        let db = Database::open(dir.clone()).unwrap();
        let pool = db.pool(ShardType::EventDag);
        pool.put(&room, &node, &NodeData::from_slice(value))
            .unwrap();
        pool.sync().unwrap();
    };

    // The event's own record holds `{}`, so the second write differs from it.
    let leftover = split_metadata_node_id(SERVER, "$one:old.example");
    put(leftover, b"{}");
    let report = check(&dir, SERVER).unwrap();
    assert!(report.passed(), "{:?}", report.examples);
    assert_eq!((report.leftover_metadata, report.leftover_differs), (1, 0));
    put(leftover, br#"{"soft_failed":true}"#);
    let report = check(&dir, SERVER).unwrap();
    assert_eq!((report.leftover_metadata, report.leftover_differs), (1, 1));
    assert_eq!(report.differing_fields.get("soft_failed"), Some(&1));

    // An event still in the split layout is a real event nobody can read.
    let mut split = 1i32.to_be_bytes().to_vec();
    split.extend_from_slice(
        br#"{"type":"x","event_id":"$two:old.example","room_id":"!v1:old.example"}"#,
    );
    put(old_event_node_id(SERVER, "$two:old.example"), &split);
    // Metadata of an event that is not stored.
    put(split_metadata_node_id(SERVER, "$gone:old.example"), b"{}");
    let report = check(&dir, SERVER).unwrap();
    assert!(!report.passed());
    assert_eq!((report.leftover_metadata, report.unrecovered), (1, 2));
    let examples = report.examples.join("; ");
    assert!(
        examples.contains("the body of $two:old.example"),
        "{examples}"
    );
    assert!(examples.contains("(2 bytes): a JSON object"), "{examples}");
    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn migrate_merges_separate_metadata_into_the_event() {
    let root = unique_temp_dir();
    std::fs::create_dir_all(&root).unwrap();
    let source = root.join("source");
    let (room_id, id) = ("!v1:old.example", "$one:old.example");
    let metadata = r#"{"out_of_band_membership":true,"send_on_behalf_of":"other"}"#;
    let body = r#"{"type":"x","event_id":"$one:old.example","room_id":"!v1:old.example","sender":"@a:old.example","content":{},"depth":1,"origin_server_ts":1,"auth_events":[],"prev_events":[]}"#;
    let put_metadata = |event_id: &str, value: &str| {
        let db = Database::open(source.clone()).unwrap();
        let pool = db.pool(ShardType::EventDag);
        let node = split_metadata_node_id(SERVER, event_id);
        pool.put(
            &event_collection(room_id),
            &node,
            &NodeData::from_slice(value.as_bytes()),
        )
        .unwrap();
        pool.sync().unwrap();
    };
    let db = Database::open(source.clone()).unwrap();
    put_old_event(&db, room_id, id, metadata, body);
    db.pool(ShardType::EventDag).sync().unwrap();
    drop(db);
    let run = |name: &str| migrate(&source, &root.join(name), SERVER, SERVER);

    // The same fields in another order are the same metadata.
    put_metadata(
        id,
        r#"{"send_on_behalf_of":"other","out_of_band_membership":true}"#,
    );
    run("same").unwrap();
    let db = Database::open_with_policies(
        root.join("same"),
        mtxdb::interop::homeserver_pool_policies(),
    )
    .unwrap();
    let pool = db.pool(ShardType::EventDag);
    let node = mtxdb::event_record_id(id.as_bytes());
    let record = pool
        .get(&event_collection(room_id), &node)
        .unwrap()
        .unwrap();
    let record =
        mtxdb::event_record::decode_event_record_for(id.as_bytes(), &record.bytes).unwrap();
    assert_eq!(record.application, metadata.as_bytes());
    assert_eq!(record.body, body.as_bytes());
    // One record, so one index entry, for the event and its metadata.
    let stored = pool
        .scan_collection(&event_collection(room_id))
        .unwrap()
        .filter(|entry| entry.as_ref().unwrap().0 != mtxdb::COLLECTION_METADATA_RECORD_ID)
        .count();
    assert_eq!(stored, 1);
    drop(db);

    put_metadata(id, OUTSIDE);
    let error = format!("{:#}", run("differs").unwrap_err());
    assert!(error.contains("send_on_behalf_of"), "{error}");
    put_metadata(id, metadata);
    put_metadata("$gone:old.example", "{}");
    let error = format!("{:#}", run("unknown").unwrap_err());
    assert!(error.contains("any stored event"), "{error}");
    std::fs::remove_dir_all(&root).unwrap();
}

/// One event id as production's edge records hold it.
fn old_identity(event_id: &str) -> Vec<u8> {
    use base64::Engine as _;
    let hash = base64::engine::general_purpose::URL_SAFE_NO_PAD
        .decode(event_id.trim_start_matches('$'))
        .ok()
        .filter(|hash| hash.len() == 32);
    if let Some(hash) = hash {
        return [&[1_u8][..], &hash].concat();
    }
    let len = u16::try_from(event_id.len()).unwrap().to_be_bytes();
    [&[2_u8][..], &len, event_id.as_bytes()].concat()
}

fn put_old_prev(db: &Database, room: &str, node: [u8; 16], value: &[u8]) {
    let collection = mtxdb::derive_member_collection_id_from_group(
        mtxdb::MEMBER_NAMESPACE_PREV,
        mtxdb::derive_group_full_id(room.as_bytes()),
    )
    .unwrap();
    db.pool(ShardType::State)
        .put(&collection, &node, &NodeData::from_slice(value))
        .unwrap();
}

fn old_backward(event_id: &str, previous: &[&str]) -> Vec<u8> {
    let mut value = vec![1_u8];
    value.extend(old_identity(event_id));
    value.extend(u16::try_from(previous.len()).unwrap().to_be_bytes());
    for id in previous {
        value.push(0);
        value.extend(old_identity(id));
    }
    value
}

fn old_forward(children: &[&str]) -> Vec<u8> {
    let mut value = vec![1_u8];
    value.extend(u32::try_from(children.len()).unwrap().to_be_bytes());
    for id in children {
        value.extend(old_identity(id));
    }
    value
}

/// A locator as production's edge writes put it in the State pool.
fn put_old_edge_locator(db: &Database, room: &str, event_id: &str, live: bool) {
    let node = old_event_node_id(SERVER, event_id);
    let prev = mtxdb::derive_member_collection_id_from_group(
        mtxdb::MEMBER_NAMESPACE_PREV,
        mtxdb::derive_group_full_id(room.as_bytes()),
    )
    .unwrap();
    let value = if live { &prev[..] } else { b"" };
    db.pool(ShardType::State)
        .put(&locator_bucket(node), &node, &NodeData::from_slice(value))
        .unwrap();
}

/// Every record of the state side must have a mapping, and the edges must say
/// what the event bodies say.
#[test]
#[allow(clippy::too_many_lines)]
fn state_side_records_are_all_accounted_for() {
    use crate::migrations::old_edges::{backward_node_id, forward_node_id};
    use crate::migrations::state_check::check_state_side;

    let work_dir = unique_temp_dir();
    std::fs::create_dir_all(&work_dir).unwrap();
    let store = work_dir.join("store");
    let room_id = "!v1:old.example";
    let (one, two) = ("$one:old.example", "$two:old.example");
    let by_hash = format!("${}", "A".repeat(43));
    let body = |id: &str, prev: &str| {
        format!(
            r#"{{"type":"x","state_key":"{id}","event_id":"{id}","room_id":"{room_id}","sender":"@a:old.example","content":{{}},"depth":1,"origin_server_ts":1,"auth_events":[],"prev_events":[{prev}]}}"#
        )
    };
    let db = Database::open(store.clone()).unwrap();
    put_old_event(&db, room_id, one, "{}", &body(one, ""));
    let previous_ids = format!(r#"["{one}",{{}}],["{by_hash}",{{}}]"#);
    put_old_event(&db, room_id, two, "{}", &body(two, &previous_ids));
    for id in [one, two] {
        put_old_state_group(&db, id, 7);
    }
    put_old_auth(&db, room_id, &[(one, &[]), (two, &[])]);
    for id in [one, two, by_hash.as_str()] {
        put_old_edge_locator(&db, room_id, id, true);
    }
    let edges_node = backward_node_id(SERVER, two);
    put_old_prev(
        &db,
        room_id,
        edges_node,
        &old_backward(two, &[one, &by_hash]),
    );
    for id in [one, by_hash.as_str()] {
        put_old_prev(
            &db,
            room_id,
            forward_node_id(SERVER, id),
            &old_forward(&[two]),
        );
    }
    db.pool(ShardType::EventDag).sync().unwrap();
    db.pool(ShardType::State).sync().unwrap();
    drop(db);
    put_old_state(&store, room_id, 7, &[("x", one, one), ("x", two, two)]);

    let convert = |name: &str| migrate(&store, &work_dir.join(name), SERVER, SERVER);
    let before = snapshot(&store);
    let report = check_state_side(&store, SERVER, SERVER).unwrap();
    assert!(report.problems.is_empty(), "{:?}", report.problems);
    assert_eq!(report.counts["previous-event records matching"], 1);
    assert_eq!(report.counts["events with no previous-event record"], 0);
    assert_eq!(report.counts["previous-event child lists"], 2);
    assert_eq!(report.counts["events with a state group"], 2);
    assert_eq!(report.counts["edge locators"], 3);
    assert_eq!(snapshot(&store), before);
    // An empty destination directory is fine; one with anything in it is not.
    std::fs::create_dir(work_dir.join("good")).unwrap();
    convert("good").unwrap();
    let error = convert("good").unwrap_err().to_string();
    assert!(error.contains("not empty"), "{error}");

    // Each change below must be reported by the check and stop the migration.
    let put = |write: &dyn Fn(&Database)| {
        let db = Database::open(store.clone()).unwrap();
        write(&db);
        db.pool(ShardType::EventDag).sync().unwrap();
        db.pool(ShardType::State).sync().unwrap();
    };
    let expect = |name: &str, kind: &str| {
        let report = check_state_side(&store, SERVER, SERVER).unwrap();
        let kinds: Vec<_> = report.problems.keys().collect();
        assert_eq!(kinds, [&kind], "{:?}", report.problems);
        convert(name).unwrap_err();
    };
    let locator_kind = "edge locators cannot be verified";
    put(&|db| put_old_edge_locator(db, "!other:old.example", one, true));
    expect("wrong-room", locator_kind);
    put(&|db| {
        put_old_edge_locator(db, room_id, one, true);
        put_old_edge_locator(db, room_id, "$unknown:old.example", true);
    });
    expect("unknown-event", locator_kind);
    put(&|db| put_old_edge_locator(db, room_id, "$unknown:old.example", false));
    let redaction_key = format!("redaction:{}:{one}", namespace_hex(SERVER));
    let redaction = |id: &[u8]| [&14_u32.to_be_bytes()[..], id, &[1]].concat();
    let cut_short = redaction(b"$r:old");
    put(&|db| put_old_flat(db, redaction_key.as_bytes(), &cut_short));
    expect("redaction", "damaged redaction record");
    let whole = redaction(b"$r:old.example");
    put(&|db| put_old_flat(db, redaction_key.as_bytes(), &whole));
    let prev_kind = "previous events cannot be verified";
    put(&|db| put_old_prev(db, room_id, edges_node, &old_backward(two, &[one])));
    expect("differs", prev_kind);
    put(&|db| {
        put_old_prev(
            db,
            room_id,
            edges_node,
            &old_backward(two, &[one, &by_hash]),
        );
        put_old_prev(db, room_id, [9; 16], b"legacy-prev");
    });
    expect("garbage", prev_kind);
    put(&|db| {
        let gone = "$gone:old.example";
        let node = backward_node_id(SERVER, gone);
        put_old_prev(db, room_id, [9; 16], b"");
        put_old_prev(db, room_id, node, &old_backward(gone, &[]));
    });
    expect("gone", prev_kind);
    put(&|db| {
        put_old_prev(
            db,
            room_id,
            backward_node_id(SERVER, "$gone:old.example"),
            b"",
        );
        put_old_flat(db, b"something else", b"value");
    });
    expect("flat", "flat record not understood");
    std::fs::remove_dir_all(&work_dir).unwrap();
}

/// The live server's purges leave edges behind. They are not converted, but the
/// edges of an event that only lost its body still stop the migration.
#[test]
fn what_purges_leave_behind_is_told_apart_from_damage() {
    use crate::migrations::old_edges::{backward_node_id, forward_node_id};
    use crate::migrations::state_check::check_state_side;

    let work_dir = unique_temp_dir();
    std::fs::create_dir_all(&work_dir).unwrap();
    let store = work_dir.join("store");
    let (room, deleted) = ("!v1:old.example", "!deleted:old.example");
    let [kept, gone, later, bye] = ["$kept:x", "$gone:x", "$later:x", "$bye:x"];
    let body = format!(
        r#"{{"type":"x","state_key":"","event_id":"{kept}","room_id":"{room}","sender":"@a:x","content":{{}},"auth_events":[],"prev_events":[]}}"#
    );
    let db = Database::open(store.clone()).unwrap();
    put_old_event(&db, room, kept, "{}", &body);
    put_old_state_group(&db, kept, 7);
    put_old_auth(&db, room, &[(kept, &[])]);
    put_old_prev(
        &db,
        room,
        backward_node_id(SERVER, kept),
        &old_backward(kept, &[]),
    );
    put_old_edge_locator(&db, room, kept, true);
    // `gone` and then `later` followed `kept`; history was purged since.
    let child_list = |db: &Database, room: &str, parent: &str, child: &str| {
        let node = forward_node_id(SERVER, parent);
        put_old_prev(db, room, node, &old_forward(&[child]));
        put_old_edge_locator(db, room, child, true);
    };
    child_list(&db, room, kept, gone);
    child_list(&db, room, gone, later);
    // A deleted room keeps its edges, its room index entry and state tree nodes.
    child_list(&db, deleted, "$first:x", bye);
    put_old_edge_locator(&db, deleted, "$first:x", true);
    put_old_auth(&db, deleted, &[("$first:x", &[]), (bye, &["$first:x"])]);
    let deleted_prefix = old_room_prefix(deleted);
    let deleted_state = blake3_node(&[b"mtxdb/member/v1", b"STAT", &deleted_prefix]);
    let tree_node = NodeData::from_slice(b"MTHN tree node");
    db.pool(ShardType::State)
        .put(&deleted_state, &[7; 16], &tree_node)
        .unwrap();
    db.pool(ShardType::EventDag).sync().unwrap();
    db.pool(ShardType::State).sync().unwrap();
    drop(db);
    put_old_state(&store, room, 7, &[("x", "", kept)]);
    put_old_room_index(&store, 42, deleted_prefix);

    let convert = |name: &str| migrate(&store, &work_dir.join(name), SERVER, SERVER);
    let report = check_state_side(&store, SERVER, SERVER).unwrap();
    assert!(report.problems.is_empty(), "{:?}", report.problems);
    assert_eq!(report.counts["purged events still named by edges"], 3);
    assert_eq!(report.counts["state groups of deleted rooms"], 1);
    convert("good").unwrap();
    let index = std::fs::read_dir(work_dir.join("good/room_index")).unwrap();
    let files: Vec<_> = index.map(|file| file.unwrap().file_name()).collect();
    assert_eq!(
        files,
        ["index-07.bin"],
        "the deleted room's entry is left out"
    );

    let problems_with = |write: &dyn Fn(&Database)| {
        let db = Database::open(store.clone()).unwrap();
        write(&db);
        db.pool(ShardType::State).sync().unwrap();
        drop(db);
        let report = check_state_side(&store, SERVER, SERVER).unwrap();
        report.problems.keys().copied().collect::<Vec<_>>()
    };
    // `bye` still has its edge record, so its room was not deleted.
    let node = backward_node_id(SERVER, bye);
    let found = problems_with(&|db| {
        put_old_prev(db, deleted, node, &old_backward(bye, &["$first:x"]));
    });
    assert!(
        found.contains(&"state collection not understood"),
        "{found:?}"
    );
    convert("room").unwrap_err();
    problems_with(&|db| put_old_prev(db, deleted, node, b""));
    // `gone` still has its event locator, so it was not purged but lost.
    let put_locator = |value: &[u8]| {
        let node = old_event_node_id(SERVER, gone);
        let db = Database::open(store.clone()).unwrap();
        let pool = db.pool(ShardType::EventDag);
        pool.put(&locator_bucket(node), &node, &NodeData::from_slice(value))
            .unwrap();
        pool.sync().unwrap();
    };
    cmd_check(&store, SERVER).unwrap();
    put_locator(&event_collection(room));
    let error = cmd_check(&store, SERVER).unwrap_err().to_string();
    assert!(error.starts_with("1 locator(s)"), "{error}");
    let error = convert("lost").unwrap_err().to_string();
    assert!(error.contains("names no event record"), "{error}");
    put_locator(b"");
    convert("found").unwrap();
    // `later` still has its edge record, so it was not purged.
    let node = backward_node_id(SERVER, later);
    let found = problems_with(&|db| put_old_prev(db, room, node, &old_backward(later, &[gone])));
    assert!(
        found.contains(&"previous events cannot be verified"),
        "{found:?}"
    );
    convert("event").unwrap_err();
    std::fs::remove_dir_all(&work_dir).unwrap();
}

/// A converted store has no flag index: its events' own records answer.
#[test]
fn flags_are_listed_for_every_room_of_a_converted_store() {
    use mtxdb::room_flag::Flag;

    let root = unique_temp_dir();
    std::fs::create_dir_all(&root).unwrap();
    let source = root.join("source");
    let db = Database::open(source.clone()).unwrap();
    let redacts = |id: &str| format!(r#""type":"m.room.redaction","redacts":"{id}""#);
    let plain = || r#""type":"x""#.to_owned();
    let soft_failed = r#"{"soft_failed":true,"out_of_band_membership":true}"#;
    let recheck = r#"{"recheck_redaction":true,"out_of_band_membership":true}"#;
    // The server rejects an event with a field this long.
    let long = format!("@{}:x", "a".repeat(300));
    for (room, id, sender, fields, metadata) in [
        ("!a:x", "$1:x", "@a:x", plain(), soft_failed),
        ("!a:x", "$2:x", "@a:x", plain(), OUTSIDE),
        // The first redaction of `$2:x` is from a server that may not redact it.
        ("!a:x", "$3:x", "@a:y", redacts("$2:x"), recheck),
        ("!a:x", "$4:x", "@b:x", redacts("$2:x"), recheck),
        ("!a:x", "$5:x", long.as_str(), redacts("$1:x"), "{}"),
        ("!b:x", "$6:x", "@a:x", plain(), soft_failed),
    ] {
        let body = format!(
            r#"{{{fields},"event_id":"{id}","room_id":"{room}","sender":"{sender}","content":{{}},"depth":1,"origin_server_ts":1,"auth_events":[],"prev_events":[]}}"#
        );
        put_old_event(&db, room, id, metadata, &body);
    }
    let namespace = namespace_hex(SERVER);
    let recorded = [&4_u32.to_be_bytes()[..], b"$3:x", &[0]].concat();
    put_old_flat(
        &db,
        format!("redaction:{namespace}:$2:x").as_bytes(),
        &recorded,
    );
    db.pool(ShardType::EventDag).sync().unwrap();
    db.pool(ShardType::State).sync().unwrap();
    drop(db);
    let dest = root.join("dest");
    migrate(&source, &dest, SERVER, SERVER).unwrap();
    assert_verified(&dest);

    let db =
        Database::open_with_policies(dest, mtxdb::interop::homeserver_pool_policies()).unwrap();
    let rooms = crate::event_flags::read_statuses(&db, None).unwrap();
    assert!(rooms
        .iter()
        .all(|room| room.unreadable == 0 && !room.has_timeline));
    let listed = |flag: Flag| -> Vec<(&str, &str)> {
        rooms
            .iter()
            .flat_map(|room| {
                room.events
                    .iter()
                    .map(|event| (room.room_id.as_str(), event))
            })
            .filter(|(_, event)| super::super::has_flag(event, flag))
            .map(|(room, event)| (room, event.id.as_str()))
            .collect()
    };
    assert_eq!(
        listed(Flag::SoftFailed),
        [("!a:x", "$1:x"), ("!b:x", "$6:x")]
    );
    assert_eq!(listed(Flag::Rejected), [("!a:x", "$5:x")]);
    assert_eq!(listed(Flag::Redacted), [("!a:x", "$2:x")]);
    let redacted = rooms[0].events.iter().find(|event| event.id == "$2:x");
    assert_eq!(
        redacted.unwrap().status.redacted_by.as_deref(),
        Some(&b"$4:x"[..])
    );
}

/// Which events are outliers and which were rejected comes from the store alone.
#[test]
#[allow(clippy::too_many_lines)]
fn statuses_are_worked_out_from_the_store() {
    let root = unique_temp_dir();
    std::fs::create_dir_all(&root).unwrap();
    let source = root.join("source");
    let room_id = "!v1:old.example";
    let (a, b) = ("@a:old.example", "@b:old.example");
    let (create, join) = ("$create:x", "$join:x");
    let creator = format!(r#"{{"creator":"{a}"}}"#);
    let joined = r#"{"membership":"join"}"#;
    let db = Database::open(source.clone()).unwrap();
    let mut depth = 0;
    let mut put = |id: &str,
                   kind: &str,
                   key: Option<&str>,
                   sender: &str,
                   content: &str,
                   auth: &[&str]| {
        depth += 1;
        let key = key.map_or_else(String::new, |key| format!(r#""state_key":"{key}","#));
        let list = |ids: &[&str]| {
            let ids: Vec<_> = ids.iter().map(|id| format!(r#"["{id}",{{}}]"#)).collect();
            ids.join(",")
        };
        let prev = if id == create { vec![] } else { vec![create] };
        let body = format!(
            r#"{{"type":"{kind}",{key}"event_id":"{id}","room_id":"{room_id}","sender":"{sender}","content":{content},"depth":{depth},"origin_server_ts":{depth},"auth_events":[{}],"prev_events":[{}]}}"#,
            list(auth),
            list(&prev),
        );
        put_old_event(&db, room_id, id, "{}", &body);
    };
    let auth = [create, join];
    put(create, "m.room.create", Some(""), a, &creator, &[]);
    put(join, "m.room.member", Some(a), a, joined, &[create]);
    put("$topic:x", "m.room.topic", Some(""), a, "{}", &auth);
    put("$no-topic:x", "m.room.topic", Some(""), b, "{}", &[create]);
    put("$hello:x", "m.room.message", None, a, "{}", &auth);
    put("$stranger:x", "m.room.message", None, b, "{}", &[create]);
    put("$seen:x", "m.room.topic", Some(""), a, "{}", &auth);
    put("$seen-bad:x", "m.room.topic", Some(""), b, "{}", &[create]);
    for (id, group) in [
        (create, 1),
        (join, 2),
        ("$topic:x", 3),
        ("$no-topic:x", 3),
        ("$hello:x", 3),
        ("$stranger:x", 3),
    ] {
        put_old_state_group(&db, id, group);
    }
    db.pool(ShardType::EventDag).sync().unwrap();
    db.pool(ShardType::State).sync().unwrap();
    drop(db);
    let state = [
        ("m.room.create", "", create),
        ("m.room.member", a, join),
        ("m.room.topic", "", "$topic:x"),
    ];
    put_old_state(&source, room_id, 1, &state[..1]);
    put_old_state(&source, room_id, 2, &state[..2]);

    // Group 3 is not stored, so nothing shows what became of its events.
    let error = migrate(&source, &root.join("no-state"), SERVER, SERVER)
        .unwrap_err()
        .to_string();
    assert!(error.contains("cannot tell whether 4 event(s)"), "{error}");
    for id in ["$topic:x", "$no-topic:x", "$hello:x", "$stranger:x"] {
        assert!(
            error.contains(&format!("{id}: its state group 3")),
            "{error}"
        );
    }
    let report = crate::migrations::state_check::check_state_side(&source, SERVER, SERVER).unwrap();
    assert!(report
        .problems
        .contains_key("outlier or rejected status cannot be told"));

    put_old_state(&source, room_id, 3, &state);
    let report = crate::migrations::state_check::check_state_side(&source, SERVER, SERVER).unwrap();
    assert_eq!(report.counts["outliers"], 2);
    assert_eq!(report.counts["rejected events"], 3);
    let dest = root.join("dest");
    migrate(&source, &dest, SERVER, SERVER).unwrap();
    assert_verified(&dest);
    let db =
        Database::open_with_policies(dest, mtxdb::interop::homeserver_pool_policies()).unwrap();
    let rooms = crate::event_flags::read_statuses(&db, None).unwrap();
    let ids = |wanted: &dyn Fn(&mtxdb::interop::Verdict) -> bool| {
        let events = rooms[0].events.iter();
        let mut ids: Vec<_> = events
            .filter(|event| wanted(&event.status))
            .map(|event| event.id.as_str())
            .collect();
        ids.sort_unstable();
        ids
    };
    assert_eq!(ids(&|status| status.outlier), ["$seen-bad:x", "$seen:x"]);
    assert_eq!(
        ids(&|status| status.rejection == Some(1)),
        ["$no-topic:x", "$seen-bad:x", "$stranger:x"]
    );
    drop(db);
    std::fs::remove_dir_all(&root).unwrap();
}

/// `migrate-synapse` must refuse a source whose initialized pool lost its
/// lifecycle file, succeed once the file is restored, and create a lifecycle
/// file in every destination pool.
#[test]
fn migration_requires_a_source_lifecycle_and_initializes_every_destination_pool() {
    let root = unique_temp_dir();
    std::fs::create_dir_all(&root).unwrap();
    let source = root.join("source");
    write_old_store(&source);

    let source_lifecycle = source.join("mtpl-event/collection.lifecycle");
    assert!(
        source_lifecycle.is_file(),
        "writing the source pool creates its lifecycle file"
    );
    std::fs::remove_file(&source_lifecycle).unwrap();

    let dest = root.join("dest");
    let error = migrate(&source, &dest, SERVER, SERVER).unwrap_err();
    let error = format!("{error:#}");
    assert!(
        error.contains("collection.lifecycle") && error.contains("matched backup"),
        "{error}"
    );

    // The source never deleted a collection, so an operator-reviewed empty
    // lifecycle table lets the migration proceed.
    std::fs::write(
        &source_lifecycle,
        mtxdb::lifecycle::encode(&mtxdb::lifecycle::LifecycleMap::new()),
    )
    .unwrap();
    migrate(&source, &dest, SERVER, SERVER).unwrap();
    assert_verified(&dest);

    let layout = DatabaseLayout::open_read_only(dest).unwrap();
    for pool in ShardType::ALL {
        let lifecycle = layout.pool_path(pool).join("collection.lifecycle");
        assert!(
            lifecycle.is_file(),
            "{pool:?} destination pool lacks a lifecycle file"
        );
    }
    std::fs::remove_dir_all(&root).unwrap();
}

/// Turn one source pool into the legacy two-sidecar layout the new lifecycle
/// file replaced. `deleted` is written raw; the caller may remove a file again
/// to exercise the missing-legacy-file gates.
fn write_legacy_source_pool(pool: &Path, deleted: &[[u8; 16]]) {
    let lifecycle = mtxdb::lifecycle::path(pool);
    if lifecycle.exists() {
        std::fs::remove_file(&lifecycle).unwrap();
    }
    let ids: Vec<u8> = deleted.iter().flatten().copied().collect();
    std::fs::write(pool.join("deleted.collections"), ids).unwrap();
    std::fs::write(pool.join("collection.generations"), []).unwrap();
}

/// Losing the legacy generation fence is not equivalent to an empty fence: an
/// old collection incarnation could otherwise be read again during a pack scan.
#[test]
fn migration_refuses_a_legacy_source_with_a_missing_generation_fence() {
    let root = unique_temp_dir();
    std::fs::create_dir_all(&root).unwrap();
    let source = root.join("source");
    write_old_store(&source);
    let pool = source.join("mtpl-event");
    write_legacy_source_pool(&pool, &[]);
    let fence = pool.join("collection.generations");
    std::fs::remove_file(&fence).unwrap();

    let error = migrate(&source, &root.join("dest"), SERVER, SERVER).unwrap_err();
    assert!(
        format!("{error:#}").contains("collection.generations"),
        "{error:#}"
    );
    assert!(
        !fence.exists(),
        "the source must not be repaired implicitly"
    );

    // The explicit operator-review flag permits the missing legacy files.
    migrate_with_options(&source, &root.join("dest-flag"), SERVER, SERVER, true).unwrap();
    std::fs::remove_dir_all(&root).unwrap();
}

/// A legacy source missing both sidecars is refused by default and allowed
/// only with the operator-review flag; a legacy deleted collection stays out
/// of the converted store.
#[test]
fn migration_handles_a_legacy_source_without_sidecars_and_skips_deleted_collections() {
    use mtxdb::lifecycle::{LifecycleEntry, LifecycleState};

    let root = unique_temp_dir();
    std::fs::create_dir_all(&root).unwrap();
    let source = root.join("source");
    write_old_store(&source);

    let pool = source.join("mtpl-event");
    let lifecycle = mtxdb::lifecycle::load(&pool).unwrap().unwrap();
    assert!(lifecycle.is_empty(), "the fresh source has no deletes");
    write_legacy_source_pool(&pool, &[]);
    std::fs::remove_file(pool.join("deleted.collections")).unwrap();
    std::fs::remove_file(pool.join("collection.generations")).unwrap();

    let error = migrate(&source, &root.join("dest-missing"), SERVER, SERVER).unwrap_err();
    assert!(
        format!("{error:#}").contains("deleted.collections"),
        "{error:#}"
    );
    migrate_with_options(&source, &root.join("dest-flag"), SERVER, SERVER, true).unwrap();
    for sidecar in [
        "collection.lifecycle",
        "deleted.collections",
        "collection.generations",
    ] {
        assert!(
            !pool.join(sidecar).exists(),
            "migration must not create {sidecar} in the source"
        );
    }

    // Mark one event collection deleted in both the new lifecycle file and the
    // legacy sidecars, and confirm the source scan omits it.
    let deleted_collection = event_collection("!v1:old.example");
    let mut lifecycle = mtxdb::lifecycle::LifecycleMap::new();
    lifecycle.insert(
        deleted_collection,
        LifecycleEntry {
            floor_seq: 1,
            state: LifecycleState::Deleted,
        },
    );
    mtxdb::lifecycle::write_atomic(&pool, &lifecycle).unwrap();
    write_legacy_source_pool(&pool, &[deleted_collection]);
    let converted =
        crate::migrations::source_scan::scan_pool(&source, ShardType::EventDag).unwrap();
    assert!(
        !converted.contains_key(&deleted_collection),
        "the deleted legacy collection must not be scanned"
    );
    assert!(
        converted.contains_key(&event_collection("!v11:old.example")),
        "the live legacy collections must still be scanned"
    );
    std::fs::remove_dir_all(&root).unwrap();
}
