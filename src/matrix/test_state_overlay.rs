use std::collections::BTreeMap;
use std::path::PathBuf;

use bytes::Bytes;

use super::*;
use crate::state_group::{
    state_group_collection_id, StateGroupDerivation, StateGroupId, StateGroupInstance,
    StateGroupResolver, StateGroupTrust, StateOverlayRef, StateRepresentation,
};
use crate::state_hamt::{
    build_state_hamt, extract_state_edges, load_state_group_entries, load_state_group_entry,
    room_hamt_prefix, state_entries_lthash, state_hamt_collection_id, state_hamt_root_node_id,
    StateEntry,
};
use crate::state_hamt_node_id;
use crate::storage::{NodeData, NodeId};
use crate::{Database, ShardType};

const ROOM: &str = "!overlay:example.org";
const DERIVATION: StateGroupDerivation =
    StateGroupDerivation::new(StateGroupResolver::V2, StateGroupTrust::TrustedImport);

fn test_root(name: &str) -> PathBuf {
    crate::test_scratch::root().join(format!("mtxdb-state-overlay-{name}-{}", std::process::id()))
}

fn state(entries: &[(&str, &str, &str)]) -> Vec<StateEntry> {
    entries
        .iter()
        .map(|(event_type, state_key, event_id)| {
            (
                (*event_type).to_owned(),
                (*state_key).to_owned(),
                (*event_id).to_owned(),
            )
        })
        .collect()
}

fn overlay(entries: Vec<((&str, &str), Option<&str>)>) -> StateOverlay {
    entries
        .into_iter()
        .map(|((event_type, state_key), value)| {
            (
                ((*event_type).to_owned(), (*state_key).to_owned()),
                value.map(str::to_owned),
            )
        })
        .collect()
}

fn apply(state: &mut BTreeMap<(String, String), String>, mutation: &StateOverlay) {
    for (key, value) in mutation {
        match value {
            Some(event_id) => {
                state.insert(key.clone(), event_id.clone());
            }
            None => {
                state.remove(key);
            }
        }
    }
}

fn state_vec(state: &BTreeMap<(String, String), String>) -> Vec<StateEntry> {
    state
        .iter()
        .map(|((event_type, state_key), event_id)| {
            (event_type.clone(), state_key.clone(), event_id.clone())
        })
        .collect()
}

fn install_base(db: &Database, entries: &[StateEntry]) -> NodeId {
    let built =
        build_state_hamt(ROOM, &room_hamt_prefix(ROOM), entries).expect("build base state HAMT");
    let collection = state_hamt_collection_id(ROOM).expect("STAT collection");
    let root_id = state_hamt_root_node_id(&built.state_group_id);
    let txn = db.begin_transaction();
    for (structural_hash, payload) in &built.nodes {
        txn.put(
            ShardType::State,
            collection,
            state_hamt_node_id(structural_hash),
            &NodeData::new(Bytes::from(payload.clone())),
        )
        .expect("stage base HAMT node");
    }
    txn.put(
        ShardType::State,
        collection,
        root_id,
        &NodeData::new(Bytes::from(built.root_record)),
    )
    .expect("stage base HAMT root");
    txn.commit().expect("commit base HAMT");
    root_id
}

fn publish(
    db: &Database,
    parents: Vec<crate::StateGroupId>,
    lthash: [u8; 32],
    prepared: &PreparedStateOverlay,
) -> crate::StateGroupId {
    let instance = StateGroupInstance {
        parents,
        lthash,
        representation: StateRepresentation::Overlay(prepared.reference.clone()),
        derivation: DERIVATION,
    };
    let id = commit_state_overlay_snapshot(db, ROOM, &instance, prepared)
        .expect("publish overlay snapshot");
    assert_eq!(id, instance.id(ROOM), "published snapshot id");
    id
}

fn stored_instance(db: &Database, id: &crate::StateGroupId) -> StateGroupInstance {
    let store = db.pool(ShardType::State);
    let collection = state_group_collection_id(ROOM).expect("STGP collection");
    let record = store
        .get(&collection, id)
        .expect("read STGP")
        .expect("STGP present");
    crate::decode_state_group_record(&record.bytes).expect("decode STGP")
}

#[test]
fn overlay_records_round_trip_and_reject_malformed() {
    let map = overlay(vec![
        (("m.room.name", ""), Some("$name")),
        (("m.room.member", "@a:x"), None),
        (("m.room.member", "@b:x"), Some("$b")),
    ]);
    let delta = encode_state_overlay_delta(&map);
    assert_eq!(decode_state_overlay_delta(&delta).expect("delta"), map);
    let checkpoint = encode_state_overlay_checkpoint(&map);
    assert_eq!(
        decode_state_overlay_checkpoint(&checkpoint).expect("checkpoint"),
        map
    );
    assert!(decode_state_overlay_checkpoint(&delta).is_err());
    assert!(decode_state_overlay_delta(&checkpoint).is_err());
    let mut trailing = delta.clone();
    trailing.push(0);
    assert!(decode_state_overlay_delta(&trailing).is_err());
    assert!(decode_state_overlay_delta(&delta[..delta.len() - 1]).is_err());
    let mut bad_tag = delta.clone();
    let tag_at = bad_tag.len() - 60;
    bad_tag[tag_at] = 0xff;
    assert!(decode_state_overlay_delta(&bad_tag).is_err());

    let ids: Vec<NodeId> = (0..STATE_OVERLAY_WINDOW_SIZE)
        .map(|index| {
            let mut id = [0xaa; 16];
            id[0] = u8::try_from(index).expect("index");
            id
        })
        .collect();
    let window = encode_state_overlay_window(&ids);
    assert_eq!(decode_state_overlay_window(&window).expect("window"), ids);
    assert_eq!(extract_state_overlay_edges(&window), Some(ids));
    assert_eq!(
        extract_state_overlay_edges(&delta),
        Some(Vec::<NodeId>::new())
    );
    assert_eq!(
        extract_state_overlay_edges(&checkpoint),
        Some(Vec::<NodeId>::new())
    );
    assert!(extract_state_overlay_edges(b"other").is_none());
    let mut short = window.clone();
    short[5] = 0;
    short[6] = 15;
    assert!(decode_state_overlay_window(&short).is_err());
    let mut bad_magic = window;
    bad_magic[0] = b'X';
    assert!(decode_state_overlay_window(&bad_magic).is_err());
}

#[test]
#[allow(clippy::too_many_lines, reason = "full scenario in one model test")]
fn linear_history_seals_windows_checkpoints_and_applies_tombstones() {
    let root = test_root("linear");
    let _ = std::fs::remove_dir_all(&root);
    let db = Database::open(root.clone()).expect("open db");
    let base_entries = state(&[
        ("m.room.create", "", "$create"),
        ("m.room.name", "", "$name-0"),
        ("m.room.topic", "", "$topic-0"),
        ("m.room.member", "@a:x", "$join-a"),
    ]);
    let base_root_id = install_base(&db, &base_entries);
    let mut expected: BTreeMap<(String, String), String> = base_entries
        .into_iter()
        .map(|(event_type, state_key, event_id)| ((event_type, state_key), event_id))
        .collect();
    let mut parent_id = None;
    let mut reference = StateOverlayRef::new(base_root_id);
    let mut last_id = None;
    let mut history = Vec::new();

    for index in 0..70_usize {
        let mutation = match index {
            0 => overlay(vec![
                (("m.room.name", ""), Some("$name-1")),
                (("m.room.topic", ""), None),
                (("m.room.member", "@b:x"), Some("$join-b")),
            ]),
            5 => overlay(vec![(("m.room.member", "@a:x"), None)]),
            15 => overlay(vec![(("m.room.member", "@a:x"), Some("$rejoin-a"))]),
            _ if index % 3 == 0 => overlay(vec![(
                ("m.room.name", ""),
                Some(Box::leak(format!("$name-{index}").into_boxed_str())),
            )]),
            _ if index % 5 == 0 => overlay(vec![(
                ("m.room.topic", ""),
                Some(Box::leak(format!("$topic-{index}").into_boxed_str())),
            )]),
            _ => overlay(vec![(
                ("m.room.power_levels", ""),
                Some(Box::leak(format!("$pl-{index}").into_boxed_str())),
            )]),
        };
        apply(&mut expected, &mutation);
        let mut parents = Vec::new();
        if let Some(parent) = parent_id {
            parents.push(parent);
        }
        let store = db.pool(ShardType::State);
        let prepared = prepare_state_overlay_commit(&**store, ROOM, &reference, &mutation)
            .expect("prepare overlay commit");
        assert_eq!(prepared.reference.base_root_id, base_root_id);
        let id = publish(
            &db,
            parents,
            state_entries_lthash(&state_vec(&expected)),
            &prepared,
        );
        reference = prepared.reference;
        parent_id = Some(id);
        last_id = Some(id);
        history.push(id);

        if index == 15 {
            assert_eq!(reference.window_ids.len(), 1, "16th delta seals a window");
            assert_eq!(
                reference.tail_delta_ids,
                Vec::<StateGroupId>::new(),
                "tail deltas must be empty"
            );
            assert!(reference.checkpoint_id.is_none());
        }
        if index == 47 {
            assert_eq!(reference.window_ids.len(), 3, "three sealed windows");
            assert_eq!(
                reference.tail_delta_ids,
                Vec::<StateGroupId>::new(),
                "tail deltas must be empty"
            );
        }
        if index == 50 {
            assert_eq!(reference.window_ids.len(), 3);
            assert_eq!(reference.tail_delta_ids.len(), 3);
        }
        if index == 63 {
            assert!(reference.checkpoint_id.is_some(), "64th delta folds");
            assert_eq!(reference.window_ids, Vec::<StateGroupId>::new());
            assert_eq!(
                reference.tail_delta_ids,
                Vec::<StateGroupId>::new(),
                "tail deltas must be empty"
            );
        }
        if matches!(index, 0 | 5 | 15 | 16 | 31 | 32 | 50 | 63 | 64 | 69) {
            let store = db.pool(ShardType::State);
            let loaded = load_state_group_entries(store, ROOM, &id)
                .expect("load overlay group")
                .expect("group present");
            assert_eq!(loaded, state_vec(&expected), "state at commit {index}");
        }
    }

    let final_id = last_id.expect("at least one commit");
    let instance = stored_instance(&db, &final_id);
    assert!(instance
        .overlay()
        .is_some_and(|overlay| overlay.checkpoint_id.is_some()));
    assert_eq!(instance.parents, vec![history[history.len() - 2]]);
    let store = db.pool(ShardType::State);
    assert_eq!(
        load_state_group_entry(store, ROOM, &final_id, "m.room.member", "@a:x")
            .expect("point read"),
        Some(Some("$rejoin-a".to_owned()))
    );
    assert_eq!(
        load_state_group_entry(store, ROOM, &final_id, "m.room.missing", "key")
            .expect("point read missing"),
        Some(None)
    );

    // A missing base entry is a tombstone at commit 5; verify it directly.
    let tombstone_id = history[5];
    assert_eq!(
        load_state_group_entry(store, ROOM, &tombstone_id, "m.room.member", "@a:x")
            .expect("point read tombstone"),
        Some(None)
    );

    drop(db);
    let reopened = Database::open(root.clone()).expect("reopen db");
    let store = reopened.pool(ShardType::State);
    let loaded = load_state_group_entries(store, ROOM, &final_id)
        .expect("load after reopen")
        .expect("group present");
    assert_eq!(loaded, state_vec(&expected));
    drop(reopened);
    let _ = std::fs::remove_dir_all(&root);
}

#[test]
#[allow(clippy::too_many_lines, reason = "full scenario in one model test")]
fn forks_are_isolated_and_join_checkpoint_merges() {
    let root = test_root("forks");
    let _ = std::fs::remove_dir_all(&root);
    let db = Database::open(root.clone()).expect("open db");
    let base_entries = state(&[
        ("m.room.create", "", "$create"),
        ("m.room.name", "", "$name-0"),
        ("m.room.topic", "", "$topic-0"),
    ]);
    let base_root_id = install_base(&db, &base_entries);
    let initial: BTreeMap<(String, String), String> = base_entries
        .iter()
        .map(|(event_type, state_key, event_id)| {
            ((event_type.clone(), state_key.clone()), event_id.clone())
        })
        .collect();

    let store = db.pool(ShardType::State);
    let root_parent = StateOverlayRef::new(base_root_id);
    let first_mutation = overlay(vec![
        (("m.room.name", ""), Some("$name-1")),
        (("m.room.topic", ""), None),
        (("m.room.member", "@a:x"), Some("$join-a")),
    ]);
    let first_prepared =
        prepare_state_overlay_commit(&**store, ROOM, &root_parent, &first_mutation)
            .expect("prepare shared parent");
    let mut first_expected = initial.clone();
    apply(&mut first_expected, &first_mutation);
    let parent_id = publish(
        &db,
        Vec::new(),
        state_entries_lthash(&state_vec(&first_expected)),
        &first_prepared,
    );

    let member_branch = overlay(vec![
        (("m.room.name", ""), Some("$name-a")),
        (("m.room.member", "@b:x"), Some("$join-b")),
    ]);
    let rename_branch = overlay(vec![(("m.room.name", ""), Some("$name-b"))]);
    let member_prepared =
        prepare_state_overlay_commit(&**store, ROOM, &first_prepared.reference, &member_branch)
            .expect("prepare fork A");
    let rename_prepared =
        prepare_state_overlay_commit(&**store, ROOM, &first_prepared.reference, &rename_branch)
            .expect("prepare fork B");
    let mut member_state = first_expected.clone();
    apply(&mut member_state, &member_branch);
    let mut rename_state = first_expected.clone();
    apply(&mut rename_state, &rename_branch);
    let member_id = publish(
        &db,
        vec![parent_id],
        state_entries_lthash(&state_vec(&member_state)),
        &member_prepared,
    );
    let rename_id = publish(
        &db,
        vec![parent_id],
        state_entries_lthash(&state_vec(&rename_state)),
        &rename_prepared,
    );
    assert_ne!(member_id, rename_id);
    assert_eq!(
        load_state_group_entries(store, ROOM, &member_id)
            .expect("load fork A")
            .expect("group present"),
        state_vec(&member_state)
    );
    assert_eq!(
        load_state_group_entries(store, ROOM, &rename_id)
            .expect("load fork B")
            .expect("group present"),
        state_vec(&rename_state)
    );

    // Materialize a merged checkpoint: fork B wins the name conflict, the
    // tombstone removes the base topic, and fork A's member survives.
    let merged_mutation = overlay(vec![
        (("m.room.name", ""), Some("$name-b")),
        (("m.room.topic", ""), None),
        (("m.room.member", "@a:x"), Some("$join-a")),
        (("m.room.member", "@b:x"), Some("$join-b")),
    ]);
    let mut merged_expected = initial.clone();
    apply(&mut merged_expected, &merged_mutation);
    let merged_overlay: StateOverlay = merged_mutation;
    let merged_prepared = prepare_state_overlay_checkpoint(base_root_id, &merged_overlay);
    assert!(merged_prepared.reference.checkpoint_id.is_some());
    assert_eq!(
        merged_prepared.reference.window_ids,
        Vec::<StateGroupId>::new()
    );
    assert_eq!(
        merged_prepared.reference.tail_delta_ids,
        Vec::<StateGroupId>::new()
    );
    let join_id = publish(
        &db,
        vec![member_id, rename_id],
        state_entries_lthash(&state_vec(&merged_expected)),
        &merged_prepared,
    );
    assert_eq!(
        load_state_group_entries(store, ROOM, &join_id)
            .expect("load join")
            .expect("group present"),
        state_vec(&merged_expected)
    );
    assert_eq!(
        load_state_group_entry(store, ROOM, &join_id, "m.room.topic", "")
            .expect("point read tombstone"),
        Some(None)
    );
    assert_eq!(
        load_state_group_entry(store, ROOM, &join_id, "m.room.member", "@a:x")
            .expect("point read inherited"),
        Some(Some("$join-a".to_owned()))
    );

    // GC edges include the base root, checkpoint, windows, and tail deltas.
    let instance = stored_instance(&db, &join_id);
    let bytes = crate::encode_state_group_record(&instance);
    let edges = extract_state_edges(&bytes).expect("STGP edges");
    assert!(edges.contains(&base_root_id));
    let checkpoint_id = instance
        .overlay()
        .and_then(|overlay| overlay.checkpoint_id)
        .expect("join checkpoint");
    assert!(edges.contains(&checkpoint_id));
    assert!(edges.contains(&member_id));
    assert!(edges.contains(&rename_id));
    drop(db);
    let _ = std::fs::remove_dir_all(&root);
}

#[test]
#[allow(clippy::too_many_lines, reason = "full scenario in one model test")]
fn first_committed_representation_wins_and_bad_snapshots_fail() {
    let root = test_root("first-wins");
    let _ = std::fs::remove_dir_all(&root);
    let db = Database::open(root.clone()).expect("open db");
    let base_entries = state(&[
        ("m.room.create", "", "$create"),
        ("m.room.name", "", "$name-0"),
    ]);
    let base_root_id = install_base(&db, &base_entries);
    let store = db.pool(ShardType::State);
    let mutation = overlay(vec![(("m.room.name", ""), Some("$name-1"))]);
    let empty = StateOverlayRef::new(base_root_id);
    let delta_prepared =
        prepare_state_overlay_commit(&**store, ROOM, &empty, &mutation).expect("prepare delta");
    let checkpoint_prepared = prepare_state_overlay_checkpoint(base_root_id, &mutation);
    let mut expected = base_entries
        .into_iter()
        .map(|(event_type, state_key, event_id)| ((event_type, state_key), event_id))
        .collect::<BTreeMap<_, _>>();
    apply(&mut expected, &mutation);
    let lthash = state_entries_lthash(&state_vec(&expected));

    let delta_id = publish(&db, Vec::new(), lthash, &delta_prepared);
    let checkpoint_id = publish(&db, Vec::new(), lthash, &checkpoint_prepared);
    assert_eq!(
        delta_id, checkpoint_id,
        "representation is not part of identity"
    );
    let stored = stored_instance(&db, &delta_id);
    let stored_overlay = stored.overlay().expect("overlay stored");
    assert!(
        stored_overlay.checkpoint_id.is_none() && stored_overlay.tail_delta_ids.len() == 1,
        "first publication must not be replaced by the later checkpoint representation"
    );

    // A snapshot whose final LtHash disagrees with its overlay is rejected.
    let bad_id = publish(&db, Vec::new(), [0x55; 32], &checkpoint_prepared);
    let error = load_state_group_entries(store, ROOM, &bad_id).expect_err("bad lattice");
    assert!(
        error.to_string().contains("lattice digest"),
        "unexpected error: {error}"
    );

    // Removing a referenced delta makes the snapshot unreadable.
    let delta_id_for_gc = delta_prepared.reference.tail_delta_ids[0];
    let collection = state_hamt_collection_id(ROOM).expect("STAT collection");
    let txn = db.begin_transaction();
    txn.remove(ShardType::State, collection, delta_id_for_gc)
        .expect("stage remove");
    txn.commit().expect("commit remove");
    let error = load_state_group_entries(store, ROOM, &delta_id).expect_err("missing delta");
    assert!(
        error.to_string().contains("missing overlay payload"),
        "unexpected error: {error}"
    );
    drop(db);
    let _ = std::fs::remove_dir_all(&root);
}

#[test]
fn overlay_payload_bytes_must_match_their_content_address() {
    let root = test_root("content-address");
    let _ = std::fs::remove_dir_all(&root);
    let db = Database::open(root.clone()).expect("open db");
    let base_entries = state(&[
        ("m.room.create", "", "$create"),
        ("m.room.name", "", "$name-0"),
    ]);
    let base_root_id = install_base(&db, &base_entries);
    let store = db.pool(ShardType::State);
    let mutation = overlay(vec![(("m.room.name", ""), Some("$name-1"))]);
    let mut prepared = prepare_state_overlay_commit(
        &**store,
        ROOM,
        &StateOverlayRef::new(base_root_id),
        &mutation,
    )
    .expect("prepare delta");
    // Keep the referenced delta id but store different bytes under it.
    prepared.records[0].1 =
        encode_state_overlay_delta(&overlay(vec![(("m.room.name", ""), Some("$tampered"))]));
    let mut expected = base_entries
        .into_iter()
        .map(|(event_type, state_key, event_id)| ((event_type, state_key), event_id))
        .collect::<BTreeMap<_, _>>();
    apply(&mut expected, &mutation);
    let id = publish(
        &db,
        Vec::new(),
        state_entries_lthash(&state_vec(&expected)),
        &prepared,
    );
    let error = load_state_group_entries(store, ROOM, &id).expect_err("mismatched payload");
    assert!(
        error.to_string().contains("content address mismatch"),
        "unexpected error: {error}"
    );
    let error = load_state_group_entry(store, ROOM, &id, "m.room.member", "@missing:x")
        .expect_err("mismatched payload point read");
    assert!(
        error.to_string().contains("content address mismatch"),
        "unexpected error: {error}"
    );
    drop(db);
    let _ = std::fs::remove_dir_all(&root);
}
