//! `room check --auth --legacy-auth` against a store whose CSR auth rows are empty.

use super::*;

#[test]
fn legacy_auth_reads_the_auth_collection_when_csr_auth_is_empty() {
    let dir = unique_temp_dir();
    let room = "!legacy-auth:test";
    let collection = matrix_room_collection_id(room);
    let (create_id, child_id) = write_homeserver_auth_check_events(&dir, room, &collection);

    let db = Database::open(dir.clone()).unwrap();
    // The real auth edges stay in the legacy AUTH collection.
    let auth_collection = derive_collection_id(Some(mtxdb::MEMBER_NAMESPACE_AUTH), room.as_bytes());
    let state = db.pool(ShardType::State);
    let put = |id: [u8; 16], bytes: &[u8]| {
        state
            .put(&auth_collection, &id, &NodeData::from_slice(bytes))
            .unwrap();
    };
    put(crate::auth_check::counter_node_id(), &2u64.to_be_bytes());
    put(
        crate::auth_check::forward_node_id(&create_id),
        &1u32.to_be_bytes(),
    );
    put(
        crate::auth_check::forward_node_id(&child_id),
        &2u32.to_be_bytes(),
    );
    put(crate::auth_check::edge_node_id(1), &auth_edge_record(&[]));
    put(crate::auth_check::edge_node_id(2), &auth_edge_record(&[1]));
    put(crate::auth_check::reverse_node_id(1), create_id.as_bytes());
    put(crate::auth_check::reverse_node_id(2), child_id.as_bytes());

    // The homeserver and the edge rebuild write CSR rows with empty auth lists.
    mtxdb::csr_adjacency::CsrAdjacency::for_collection(&collection)
        .record_events(
            &db,
            &[
                mtxdb::csr_adjacency::EventRecord {
                    event_id: &create_id,
                    prev: &[],
                    auth: &[],
                    relation: None,
                },
                mtxdb::csr_adjacency::EventRecord {
                    event_id: &child_id,
                    prev: &[],
                    auth: &[],
                    relation: None,
                },
            ],
        )
        .unwrap();
    for shard_type in ShardType::ALL {
        db.pool(shard_type).sync().unwrap();
    }
    let cli = state_cli(
        &dir,
        Commands::Info {
            selector: None,
            stats: false,
            tombstones: false,
            keys: false,
            detail: false,
            json: false,
        },
    );
    // Default: the CSR counter exists, so its empty auth rows are compared.
    let csr = cmd_auth_check(&cli, room, false, false, 0).unwrap();
    assert!(
        !csr.mismatched.is_empty(),
        "empty CSR auth rows must disagree with the child's auth list"
    );
    // --legacy-auth: the legacy AUTH collection agrees with the event bodies.
    let legacy = cmd_auth_check(&cli, room, false, true, 0).unwrap();
    assert_eq!(legacy.allocated, 2);
    assert_eq!(legacy.with_edges, 2);
    assert_eq!(legacy.mismatched.len(), 0);
    assert_eq!(legacy.no_record.len(), 0);
    assert_eq!(legacy.bad_records.len(), 0);
    drop(db);
    std::fs::remove_dir_all(dir).unwrap();
}
