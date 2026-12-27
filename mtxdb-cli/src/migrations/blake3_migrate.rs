//! `migrate-synapse`: convert a stopped homeserver's old SHA-256 store into the
//! target BLAKE3 event-record store.
//!
//! The source is opened read-only and never modified. All source records are
//! inventoried and validated before the destination is created; every target
//! record is read back and compared after syncing the destination.

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::fs::{self, File};
use std::io::Write as _;
use std::path::{Path, PathBuf};

use super::old_room_prefix;
use super::redactions::{decode_recorded_redaction, find_redactions, EventFacts, Redactions};
use super::source_scan;
use super::statuses::{self, StoredEvent};
use super::steps::Steps;
use anyhow::{anyhow, bail, Context as _};
use mtxdb::auth_closure::AuthClosure;
use mtxdb::csr_adjacency::{AppendDurability, CsrAdjacency, EventEdges};
use mtxdb::event_record::{
    decode_event_record_for, encode_event_record, EventRecord as StoredEventRecord,
    REASON_UNRECORDED,
};
use mtxdb::interop::{
    encode_state_group_refcount, event_state_group_runs, homeserver_pool_policies,
    state_group_refcount_id, Verdict,
};
use mtxdb::{
    BitmapSet, Database, DigestAlgorithm, NodeData, NodeId, ShardType, StorageEngine,
    MEMBER_NAMESPACE_AUTH, MEMBER_NAMESPACE_INTL, MEMBER_NAMESPACE_PREV, MEMBER_NAMESPACE_STAT,
};
use rezzy::json::Value;
use sha2::{Digest as _, Sha256};

use super::blake3_format::{
    differing_fields, event_collection_id, event_room_id, locator_collections, old_event_node_id,
    recover_event_id, split_metadata_node_id,
};
use super::leftovers::find_leftovers;
use super::old_edges::{check_edge_locators, check_prev_collection};

const FORMAT_MARKER_KEY: &[u8] = b"mtxdb:format";
const FORMAT_MARKER_VALUE: &[u8] = b"blake3-event-record-v2";
const OLD_INDEX_RECORD_LEN: usize = 36;
const NEW_INDEX_RECORD_LEN: usize = 20;
const INDEX_MAGIC: &[u8; 4] = b"MTRI";

type CollectionMap = BTreeMap<[u8; 16], BTreeMap<NodeId, Vec<u8>>>;
type Writes = HashMap<[u8; 16], Vec<(NodeId, NodeData)>>;
type MigrationOutput = (
    CollectionMap,
    CollectionMap,
    CollectionMap,
    BTreeMap<i64, Vec<u8>>,
    Vec<SourceEvent>,
    Writes,
);

pub(crate) fn sha_node(parts: &[&[u8]]) -> NodeId {
    let mut hasher = Sha256::new();
    for part in parts {
        hasher.update(part);
    }
    let digest = hasher.finalize();
    let mut id = [0u8; 16];
    id.copy_from_slice(&digest[..16]);
    id
}

fn blake_node(parts: &[&[u8]]) -> NodeId {
    let mut hasher = DigestAlgorithm::Blake3.hasher();
    for part in parts {
        hasher.update(part);
    }
    let digest = hasher.finalize();
    let mut id = [0u8; 16];
    id.copy_from_slice(&digest[..16]);
    id
}

pub(crate) fn namespace_digest(namespace: &str) -> [u8; 16] {
    let digest = Sha256::digest(namespace.as_bytes());
    let mut out = [0u8; 16];
    out.copy_from_slice(&digest[..16]);
    out
}

pub(crate) fn member_collection(namespace: [u8; 4], room_id: &str) -> [u8; 16] {
    mtxdb::derive_member_collection_id_from_group(
        namespace,
        mtxdb::derive_group_full_id(room_id.as_bytes()),
    )
    .expect("registered Matrix member namespace")
}

/// The collection a room's HAMT records live in: production derives it from the
/// room's 8-byte prefix, not from the room id. The live server reads the converted
/// records from the same collection.
pub(crate) fn state_collection(prefix: &[u8]) -> [u8; 16] {
    // The server takes a prefix that reads as a room id for one.
    if prefix.first() == Some(&b'!') {
        if let Ok(room_id) = std::str::from_utf8(prefix) {
            return member_collection(MEMBER_NAMESPACE_STAT, room_id);
        }
    }
    blake_node(&[b"mtxdb/member/v1", &MEMBER_NAMESPACE_STAT, prefix])
}

pub(crate) fn flat_kv_collection() -> [u8; 16] {
    mtxdb::derive_collection_id(Some(MEMBER_NAMESPACE_INTL), b"sys:flat-kv")
}

pub(crate) fn target_locator_collection(node: &NodeId) -> [u8; 16] {
    let bucket = u32::from_le_bytes([node[0], node[1], node[2], node[3]]) % 256;
    event_collection_id(format!("sys:event-locator:{bucket}").as_bytes())
        .expect("EVNT member namespace is registered")
}

pub(crate) fn old_root_node_id(namespace: &str, state_group: i64) -> NodeId {
    sha_node(&[
        b"hamt:root:",
        namespace.as_bytes(),
        &state_group.to_be_bytes(),
    ])
}

pub(crate) fn old_state_group_root_node_id(namespace: &str, state_group_id: &[u8; 32]) -> NodeId {
    let len = u32::try_from(namespace.len()).expect("namespace fits u32");
    sha_node(&[
        b"hamt:root-id:v1:",
        &len.to_be_bytes(),
        namespace.as_bytes(),
        state_group_id,
    ])
}

pub(crate) fn old_state_group_refcount_node_id(
    namespace: &str,
    state_group_id: &[u8; 32],
) -> NodeId {
    let len = u32::try_from(namespace.len()).expect("namespace fits u32");
    sha_node(&[
        b"hamt:root-refcount:v1:",
        &len.to_be_bytes(),
        namespace.as_bytes(),
        state_group_id,
    ])
}

fn old_auth_counter_node_id() -> NodeId {
    sha_node(&[b"authchain:counter"])
}

fn old_auth_forward_node_id(event_id: &str) -> NodeId {
    sha_node(&[b"authchain:fwd:", event_id.as_bytes()])
}

fn old_auth_reverse_node_id(short_id: u32) -> NodeId {
    sha_node(&[b"authchain:rev:", &short_id.to_be_bytes()])
}

fn old_auth_edges_node_id(short_id: u32) -> NodeId {
    sha_node(&[b"authchain:edges:", &short_id.to_be_bytes()])
}

fn old_auth_children_node_id(short_id: u32) -> NodeId {
    sha_node(&[b"authchain:children:", &short_id.to_be_bytes()])
}

/// Every live record of one pool, including committed WAL frames not yet in a
/// checkpoint.
fn scan_pool(root: &Path, pool: ShardType) -> anyhow::Result<CollectionMap> {
    source_scan::scan_pool(root, pool)
}

pub(crate) fn read_old_room_index(
    source: &Path,
    namespace: &str,
) -> anyhow::Result<BTreeMap<i64, Vec<u8>>> {
    let dir = source.join("room_index");
    let mut out = BTreeMap::new();
    if !dir.is_dir() {
        return Ok(out);
    }
    let want = namespace_digest(namespace);
    let mut files: Vec<PathBuf> = fs::read_dir(&dir)?
        .filter_map(std::result::Result::ok)
        .map(|entry| entry.path())
        .filter(|path| path.is_file())
        .collect();
    files.sort();
    for path in files {
        let bytes = fs::read(&path)?;
        if bytes.len() % OLD_INDEX_RECORD_LEN != 0 {
            bail!(
                "old room index {} has a partial record ({} bytes)",
                path.display(),
                bytes.len()
            );
        }
        for (record_no, chunk) in bytes
            .as_chunks::<OLD_INDEX_RECORD_LEN>()
            .0
            .iter()
            .enumerate()
        {
            if &chunk[..4] != INDEX_MAGIC {
                bail!(
                    "old room index {} record {} has bad magic",
                    path.display(),
                    record_no
                );
            }
            let digest = &chunk[4..20];
            if digest != want {
                bail!(
                    "room index {} record {} belongs to another namespace; --server-name/--namespace does not match the source store",
                    path.display(),
                    record_no
                );
            }
            let state_group = i64::from_be_bytes(chunk[20..28].try_into().unwrap());
            let prefix = chunk[28..36].to_vec();
            out.insert(state_group, prefix);
        }
    }
    Ok(out)
}

pub(crate) fn parse_old_root(value: &[u8]) -> anyhow::Result<(Vec<u8>, String, [u8; 32])> {
    if value.len() < 7 || &value[..4] != b"MTHR" || value[4] != 1 {
        bail!("invalid or unsupported HAMT root record");
    }
    let prefix_len = u16::from_be_bytes([value[5], value[6]]) as usize;
    let room_len_offset = 7usize
        .checked_add(prefix_len)
        .ok_or_else(|| anyhow!("HAMT root prefix length overflow"))?;
    let room_len_end = room_len_offset
        .checked_add(2)
        .ok_or_else(|| anyhow!("HAMT root room length overflow"))?;
    let room_len_bytes = value
        .get(room_len_offset..room_len_end)
        .ok_or_else(|| anyhow!("truncated HAMT root record"))?;
    let room_len = u16::from_be_bytes([room_len_bytes[0], room_len_bytes[1]]) as usize;
    let hash_start = room_len_end
        .checked_add(room_len)
        .ok_or_else(|| anyhow!("HAMT root length overflow"))?;
    let lattice_start = hash_start
        .checked_add(32)
        .ok_or_else(|| anyhow!("HAMT root hash length overflow"))?;
    let lattice_end = lattice_start
        .checked_add(2048)
        .ok_or_else(|| anyhow!("HAMT root lattice length overflow"))?;
    if value.len() != lattice_end {
        bail!("HAMT root record must contain one 2048-byte lattice");
    }
    let room_id = std::str::from_utf8(&value[room_len_end..hash_start])
        .context("HAMT root record room id is not UTF-8")?
        .to_owned();
    let lattice_bytes = &value[lattice_start..lattice_end];
    let mut lanes = [0u16; 1024];
    for (index, chunk) in lattice_bytes.as_chunks::<2>().0.iter().enumerate() {
        lanes[index] = u16::from_le_bytes(*chunk);
    }
    let lattice = rezzy::incremental::LtHash::from_lanes(lanes);
    let state_group_id = rezzy::hamt::state_group_id_from_lthash(&lattice);
    Ok((value[7..room_len_offset].to_vec(), room_id, state_group_id))
}

struct SourceEvent {
    event_id: String,
    room_id: String,
    room_collection: [u8; 16],
    new_node: NodeId,
    target_record: Vec<u8>,
    rejected: bool,
    is_state: bool,
    prev: Vec<String>,
    /// `None` for a rejected state DAG event whose auth events were never
    /// calculated. Synapse records no edges for it.
    auth: Option<Vec<String>>,
    redacts: Vec<String>,
}

pub(crate) fn read_body_field(value: &Value, field: &str) -> Vec<String> {
    crate::state_resolve::reference_list(value, field)
}

/// The event ids a redaction names, at the top level or in its content.
pub(crate) fn redacted_ids(body: &Value) -> Vec<String> {
    let mut ids: Vec<String> = Vec::new();
    for value in [Some(body), body.get("content")].into_iter().flatten() {
        if let Some(id) = value.get("redacts").and_then(Value::as_str) {
            if !ids.iter().any(|existing| existing == id) {
                ids.push(id.to_owned());
            }
        }
    }
    ids
}

#[allow(clippy::too_many_lines)]
fn build_migration(
    source: &Path,
    server_name: &str,
    namespace: &str,
    allow_missing_source_ledger: bool,
) -> anyhow::Result<MigrationOutput> {
    let source_event_pool = source_scan::scan_pool_with_options(
        source,
        ShardType::EventDag,
        allow_missing_source_ledger,
    )?;
    let source_state_pool =
        source_scan::scan_pool_with_options(source, ShardType::State, allow_missing_source_ledger)?;
    let source_server_pool = source_scan::scan_pool_with_options(
        source,
        ShardType::ServerInfo,
        allow_missing_source_ledger,
    )?;
    if !source_server_pool.is_empty() {
        bail!(
            "source has {} ServerInfo pool collection(s); this converter does not re-key server-info records",
            source_server_pool.len()
        );
    }
    let old_index = read_old_room_index(source, namespace)?;

    let locator_collections = locator_collections();

    let mut events = Vec::new();
    let mut contents = Vec::new();
    let mut old_nodes: HashMap<NodeId, usize> = HashMap::new();
    let mut new_nodes: HashMap<NodeId, String> = HashMap::new();
    let mut old_event_collection_ids = HashSet::new();
    let mut leftovers = 0_usize;

    // First read event bodies, so locator records can be checked in a second
    // pass regardless of collection iteration order.
    for (collection, records) in &source_event_pool {
        if locator_collections.contains(collection) {
            continue;
        }
        old_event_collection_ids.insert(*collection);
        let mut metadata_of: HashMap<NodeId, (String, Option<Value>)> = HashMap::new();
        let mut not_events = Vec::new();
        for (node, bytes) in records {
            let (format_version, metadata, body) =
                match crate::auth_check::event_record_parts(bytes) {
                    Ok(parts) => parts,
                    Err(error) => {
                        not_events.push((node, bytes, error));
                        continue;
                    }
                };
            let metadata_value = if metadata.is_empty() {
                None
            } else {
                Some(Value::parse_bytes(metadata).map_err(|error| {
                    anyhow!(
                        "event record {} metadata is not JSON: {error}",
                        hex::encode(node)
                    )
                })?)
            };
            if let Some(value) = metadata_value.as_ref() {
                if !matches!(value, Value::Object(_)) {
                    bail!(
                        "event record {} metadata is not a JSON object",
                        hex::encode(node)
                    );
                }
            }
            let body_value = Value::parse_bytes(body).map_err(|error| {
                anyhow!(
                    "event record {} body is not JSON: {error}",
                    hex::encode(node)
                )
            })?;
            let event_id = recover_event_id(namespace, node, &body_value).ok_or_else(|| {
                anyhow!(
                    "event record {} does not match any event id hashed with namespace {}",
                    hex::encode(node),
                    namespace
                )
            })?;
            let room_id = event_room_id(&body_value, &event_id)
                .ok_or_else(|| anyhow!("event {event_id} names no room"))?;
            if event_collection_id(room_id.as_bytes()) != Some(*collection) {
                bail!("event {event_id} is stored outside its room {room_id}");
            }
            let soft_failed = metadata_value
                .as_ref()
                .is_some_and(|value| matches!(value.get("soft_failed"), Some(Value::Bool(true))));
            let new_node = mtxdb::event_record_id(event_id.as_bytes());
            if let Some(existing) = new_nodes.insert(new_node, event_id.clone()) {
                bail!(
                    "event id key collision between {existing} and {event_id} at {}",
                    hex::encode(new_node)
                );
            }
            let mut record = StoredEventRecord {
                format_version: (format_version != -1).then_some(format_version),
                event_id: event_id.as_bytes().to_vec(),
                application: metadata.to_vec(),
                body: body.to_vec(),
                ..StoredEventRecord::default()
            };
            record.status = Verdict {
                soft_fail: soft_failed.then_some(REASON_UNRECORDED),
                ..Verdict::default()
            };
            let target_record = encode_event_record(&record)
                .map_err(|error| anyhow!("encoding event {event_id}: {error}"))?;
            let prev = read_body_field(&body_value, "prev_events");
            let auth = event_auth_ids(
                format_version,
                metadata_value.as_ref(),
                &body_value,
                &room_id,
            )
            .map_err(|error| anyhow!("event {event_id}: {error}"))?;
            let redacts = redacted_ids(&body_value);
            if old_nodes.insert(*node, events.len()).is_some() {
                bail!("duplicate old event node id {}", hex::encode(node));
            }
            metadata_of.insert(
                split_metadata_node_id(namespace, &event_id),
                (event_id.clone(), metadata_value.clone()),
            );
            events.push(SourceEvent {
                event_id,
                room_id,
                room_collection: *collection,
                new_node,
                target_record,
                rejected: false,
                is_state: body_value.get("state_key").is_some(),
                prev,
                auth,
                redacts,
            });
            contents.push((format_version, metadata_value, body_value));
        }
        for (node, bytes, error) in not_events {
            merge_split_metadata(&metadata_of, node, bytes).with_context(|| {
                format!(
                    "record {} in collection {} is not an event ({error})",
                    hex::encode(node),
                    hex::encode(collection)
                )
            })?;
            leftovers = leftovers.saturating_add(1);
        }
    }

    if leftovers > 0 {
        eprintln!("merged {leftovers} separate metadata record(s) into their events");
    }

    let facts = set_statuses(
        namespace,
        server_name,
        &source_state_pool,
        &mut events,
        &contents,
    )?;

    let mut located = HashSet::new();
    for (collection, records) in &source_event_pool {
        if !locator_collections.contains(collection) {
            continue;
        }
        for (node, value) in records {
            let Some(&index) = old_nodes.get(node) else {
                bail!(
                    "old event locator {} in collection {} names no event record",
                    hex::encode(node),
                    hex::encode(collection)
                );
            };
            let event = &events[index];
            if value.as_slice() != event.room_collection.as_slice() {
                bail!(
                    "old event locator for {} names the wrong room collection",
                    event.event_id
                );
            }
            if !located.insert(*node) {
                bail!("duplicate old event locator for {}", event.event_id);
            }
        }
    }
    for event in &events {
        let old_node = old_event_node_id(namespace, &event.event_id);
        if !located.contains(&old_node) {
            bail!("event {} has no old locator record", event.event_id);
        }
    }

    let mut state_writes: Writes = HashMap::new();
    for event in &events {
        let locator_collection = target_locator_collection(&event.new_node);
        state_writes
            .entry(locator_collection)
            .or_default()
            .push((event.new_node, NodeData::from_slice(&event.room_collection)));
    }
    for (node, room) in missing_prev_locators(&events) {
        state_writes
            .entry(target_locator_collection(&node))
            .or_default()
            .push((node, NodeData::from_slice(&room)));
    }

    // Old flat KV: event_to_state_group, state_group_refcount, redaction. The
    // mapping moves to its own sorted-run collection.
    let flat_collection = flat_kv_collection();
    let old_flat = source_state_pool
        .get(&flat_collection)
        .cloned()
        .unwrap_or_default();
    let mut accounted_flat: HashSet<NodeId> = HashSet::new();
    let ns_hex = hex::encode(namespace_digest(namespace));
    let mut state_groups: BTreeSet<i64> = old_index.keys().copied().collect();
    let mut new_flat_pairs: Vec<(NodeId, Vec<u8>)> = Vec::new();
    let mut mappings: Vec<(NodeId, NodeData)> = Vec::new();
    let mut references: BTreeMap<i64, i64> = BTreeMap::new();

    for event in &events {
        let old_key = format!("event_to_state_group:{ns_hex}:{}", event.event_id).into_bytes();
        let old_node = sha_node(&[&old_key]);
        if let Some(value) = old_flat.get(&old_node) {
            if value.len() != 8 {
                bail!(
                    "event_to_state_group value for {} is not 8 bytes",
                    event.event_id
                );
            }
            accounted_flat.insert(old_node);
            mappings.push((event.new_node, NodeData::from_slice(value)));
            let state_group = i64::from_be_bytes(value.as_slice().try_into().unwrap());
            let count = references.entry(state_group).or_default();
            *count = count.saturating_add(1);
            state_groups.insert(state_group);
        }
    }

    let redacts_ids: BTreeSet<String> = events
        .iter()
        // A redaction that was itself redacted may no longer name its event.
        .flat_map(|event| event.redacts.iter().chain([&event.event_id]).cloned())
        .collect();
    let mut recorded_redactions = HashMap::new();
    for redacts_id in redacts_ids {
        let old_key = format!("redaction:{ns_hex}:{redacts_id}").into_bytes();
        let old_node = sha_node(&[&old_key]);
        if let Some(value) = old_flat.get(&old_node) {
            accounted_flat.insert(old_node);
            let redaction_id = decode_recorded_redaction(value)
                .ok_or_else(|| anyhow!("damaged redaction record for {redacts_id}"))?;
            let new_key = format!("redaction:{redacts_id}").into_bytes();
            let new_node = blake_node(&[&new_key]);
            new_flat_pairs.push((new_node, value.clone()));
            recorded_redactions.insert(redacts_id, redaction_id);
        }
    }
    mark_redacted(&mut events, &find_redactions(&facts, &recorded_redactions))?;

    // The old server wrote a mapping and its count separately, so a crash could
    // leave a count wrong. The mappings are complete, so count them again.
    let mut wrong_counts = 0_usize;
    for state_group in &state_groups {
        let count = references.get(state_group).copied().unwrap_or(0);
        let mut old_count = 0;
        let mut old_key = format!("state_group_refcount:{ns_hex}:").into_bytes();
        old_key.extend_from_slice(&state_group.to_be_bytes());
        let old_node = sha_node(&[&old_key]);
        if let Some(value) = old_flat.get(&old_node) {
            if value.len() != 8 {
                bail!("state_group_refcount value for {state_group} is not 8 bytes");
            }
            accounted_flat.insert(old_node);
            old_count = i64::from_be_bytes(value.as_slice().try_into().unwrap());
        }
        if old_count != count {
            wrong_counts = wrong_counts.saturating_add(1);
        }
        if count > 0 {
            new_flat_pairs.push((
                state_group_refcount_id(*state_group),
                encode_state_group_refcount(*state_group, count).to_vec(),
            ));
        }
    }
    if wrong_counts > 0 {
        eprintln!("corrected the event count of {wrong_counts} state group(s)");
    }
    if !mappings.is_empty() {
        state_writes.insert(event_state_group_runs().collection_id, mappings);
    }
    for old_node in old_flat.keys() {
        if !accounted_flat.contains(old_node) {
            bail!(
                "unclassified flat-KV record {} ({} bytes) in collection {}",
                hex::encode(old_node),
                old_flat[old_node].len(),
                hex::encode(flat_collection)
            );
        }
    }
    if !new_flat_pairs.is_empty() {
        state_writes.entry(flat_collection).or_default().extend(
            new_flat_pairs
                .into_iter()
                .map(|(node, value)| (node, NodeData::from_slice(&value))),
        );
    }

    // Room state collections, auth-chain closures, legacy auth-chain links and
    // legacy previous-edge collections.
    let mut room_ids: BTreeSet<String> = events.iter().map(|event| event.room_id.clone()).collect();
    for (collection, records) in &source_state_pool {
        for value in records.values() {
            if value.starts_with(b"MTHR") {
                let (prefix, room_id, _) = parse_old_root(value)?;
                if state_collection(&prefix) != *collection {
                    bail!(
                        "HAMT root in collection {} names another room {room_id}",
                        hex::encode(collection)
                    );
                }
                room_ids.insert(room_id);
            }
        }
    }
    let mut prefix_to_room: HashMap<Vec<u8>, String> = HashMap::new();
    let mut stat_by_collection: HashMap<[u8; 16], String> = HashMap::new();
    let mut auth_by_collection: HashMap<[u8; 16], String> = HashMap::new();
    let mut prev_by_collection: HashMap<[u8; 16], String> = HashMap::new();
    for room_id in &room_ids {
        let prefix = old_room_prefix(room_id).to_vec();
        let stat = state_collection(&prefix);
        if let Some(existing) = prefix_to_room.insert(prefix, room_id.clone()) {
            if existing != *room_id {
                bail!("room prefix collision between {existing} and {room_id}");
            }
        }
        if let Some(existing) = stat_by_collection.insert(stat, room_id.clone()) {
            if existing != *room_id {
                bail!("STAT collection collision between {existing} and {room_id}");
            }
        }
        let auth = member_collection(MEMBER_NAMESPACE_AUTH, room_id);
        if let Some(existing) = auth_by_collection.insert(auth, room_id.clone()) {
            if existing != *room_id {
                bail!("AUTH collection collision between {existing} and {room_id}");
            }
        }
        let prev = member_collection(MEMBER_NAMESPACE_PREV, room_id);
        if let Some(existing) = prev_by_collection.insert(prev, room_id.clone()) {
            if existing != *room_id {
                bail!("PREV collection collision between {existing} and {room_id}");
            }
        }
    }
    let legacy_auth_links_collection = namespace_digest(namespace);
    let mut index_by_stat: HashMap<[u8; 16], Vec<(i64, Vec<u8>)>> = HashMap::new();
    let known: HashSet<[u8; 16]> = stat_by_collection
        .keys()
        .chain(auth_by_collection.keys())
        .chain(prev_by_collection.keys())
        .copied()
        .collect();
    let stored: HashSet<&str> = events.iter().map(|event| event.event_id.as_str()).collect();
    let leftovers = find_leftovers(namespace, &source_state_pool, &old_index, &known, &stored);
    if !leftovers.events.is_empty() || !leftovers.state_groups.is_empty() {
        eprintln!(
            "left out what purges left behind: edges naming {} event(s), {} state group(s)",
            leftovers.events.len(),
            leftovers.state_groups.len()
        );
    }
    for (&state_group, prefix) in &old_index {
        if leftovers.state_groups.contains(&state_group) {
            continue;
        }
        if !prefix_to_room.contains_key(prefix) {
            bail!(
                "room_index state group {state_group} has room prefix {} with no corresponding room",
                hex::encode(prefix)
            );
        }
        let stat = state_collection(prefix);
        index_by_stat
            .entry(stat)
            .or_default()
            .push((state_group, prefix.clone()));
    }

    // Edge writes published locators of their own in the State pool. Each must
    // name an event the converted store has a locator for.
    let named = events
        .iter()
        .filter(|event| !event.rejected)
        .flat_map(|event| {
            std::iter::once(&event.event_id)
                .chain(&event.prev)
                .map(|id| (event.room_id.as_str(), id.as_str()))
        });
    let locators = source_state_pool
        .iter()
        .filter(|(collection, _)| locator_collections.contains(*collection));
    let (_, problems) = check_edge_locators(namespace, locators, named, &leftovers);
    if let Some(problem) = problems.first() {
        bail!(
            "{} edge locator problem(s), first: {problem}",
            problems.len()
        );
    }

    for (collection, records) in &source_state_pool {
        if *collection == flat_collection
            || locator_collections.contains(collection)
            || leftovers.collections.contains(collection)
        {
            continue;
        }
        if let Some(room_id) = stat_by_collection.get(collection) {
            convert_state_collection(
                namespace,
                room_id,
                collection,
                records,
                index_by_stat.get(collection).map_or(&[], Vec::as_slice),
                &mut state_writes,
            )?;
        } else if let Some(room_id) = auth_by_collection.get(collection) {
            // Auth edges move to the CSR rows rebuilt from event bodies, so
            // the old copy is only checked against them, not carried over.
            let auth_of: Vec<(&str, Option<&[String]>)> = events
                .iter()
                .filter(|event| event.room_id == *room_id)
                .map(|event| (event.event_id.as_str(), event.auth.as_deref()))
                .collect();
            check_auth_collection(collection, records, room_id, &auth_of)?;
        } else if let Some(room_id) = prev_by_collection.get(collection) {
            // Previous-event edges move to the CSR rows rebuilt from event
            // bodies, so the old records must say the same as the bodies.
            let bodies: HashMap<&str, &[String]> = events
                .iter()
                .filter(|event| event.room_id == *room_id)
                .map(|event| (event.event_id.as_str(), event.prev.as_slice()))
                .collect();
            let report = check_prev_collection(namespace, records, &bodies);
            if let Some(problem) = report.problems.first() {
                bail!(
                    "{} previous-event problem(s) in {room_id}, first: {problem}",
                    report.problems.len()
                );
            }
        } else if *collection == legacy_auth_links_collection {
            // The adapter no longer reads the old auth-chain-links manifest
            // collection; validate its framing before dropping it.
            for (node, value) in records {
                if value.len() < 4 {
                    bail!(
                        "legacy auth-chain-links record {} is truncated",
                        hex::encode(node)
                    );
                }
                let count = u32::from_be_bytes(value[0..4].try_into().unwrap()) as usize;
                if count.checked_mul(24).and_then(|bytes| bytes.checked_add(4)) != Some(value.len())
                {
                    bail!(
                        "legacy auth-chain-links record {} has a bad length",
                        hex::encode(node)
                    );
                }
            }
        } else {
            bail!(
                "source State pool has unrecognized collection {}; refusing partial conversion",
                hex::encode(collection)
            );
        }
    }

    let mut target_index: BTreeMap<i64, Vec<u8>> = BTreeMap::new();
    for (&sg, prefix) in &old_index {
        if !leftovers.state_groups.contains(&sg) {
            let room_id = &prefix_to_room[prefix];
            let prefix = mtxdb::state_hamt::room_hamt_prefix(room_id).to_vec();
            target_index.insert(sg, prefix);
        }
    }

    Ok((
        source_event_pool,
        source_state_pool,
        source_server_pool,
        target_index,
        events,
        state_writes,
    ))
}

fn convert_state_collection(
    namespace: &str,
    room_id: &str,
    collection: &[u8; 16],
    records: &BTreeMap<NodeId, Vec<u8>>,
    index_entries: &[(i64, Vec<u8>)],
    writes: &mut Writes,
) -> anyhow::Result<()> {
    let new_prefix = mtxdb::state_hamt::room_hamt_prefix(room_id);
    let writes = writes.entry(state_collection(&new_prefix)).or_default();
    let mut handled: HashSet<NodeId> = HashSet::new();
    let mut semantic_ids: HashSet<[u8; 32]> = HashSet::new();

    for (node, value) in records {
        if !value.starts_with(b"MTHR") {
            continue;
        }
        let (prefix, record_room, state_group_id) = parse_old_root(value)?;
        if record_room != room_id {
            bail!(
                "HAMT root in collection {} names room {record_room}, expected {room_id}",
                hex::encode(collection)
            );
        }
        if prefix != old_room_prefix(room_id) {
            bail!("HAMT root room prefix does not match room {room_id}");
        }
        let old_node = old_state_group_root_node_id(namespace, &state_group_id);
        if old_node != *node {
            bail!(
                "HAMT root for room {room_id} is stored under {} not its old semantic id {}",
                hex::encode(node),
                hex::encode(old_node)
            );
        }
        semantic_ids.insert(state_group_id);
        handled.insert(*node);
        let new_node = mtxdb::interop::hamt_root_id(&state_group_id);
        let root = mtxdb::state_hamt::decode_state_hamt_root(value)
            .ok_or_else(|| anyhow!("HAMT root for room {room_id} cannot be read"))?;
        let new_root = mtxdb::state_hamt::encode_state_hamt_root(
            &new_prefix,
            room_id,
            &root.root_hash,
            &root.lattice,
        );
        writes.push((new_node, NodeData::from_slice(&new_root)));
        let old_refcount = old_state_group_refcount_node_id(namespace, &state_group_id);
        if let Some(refcount) = records.get(&old_refcount) {
            if refcount.len() != 8 {
                bail!("HAMT root refcount for room {room_id} is not 8 bytes");
            }
            handled.insert(old_refcount);
            writes.push((
                mtxdb::interop::hamt_root_refcount_id(&state_group_id),
                NodeData::from_slice(refcount),
            ));
        }
    }

    for (state_group, _) in index_entries {
        let old_node = old_root_node_id(namespace, *state_group);
        let Some(value) = records.get(&old_node) else {
            continue;
        };
        if value.len() != 32 {
            bail!("HAMT root pointer for state group {state_group} is not 32 bytes");
        }
        let state_group_id: [u8; 32] = value.as_slice().try_into().unwrap();
        if !semantic_ids.contains(&state_group_id) {
            bail!("HAMT root pointer for state group {state_group} names a missing semantic root");
        }
        handled.insert(old_node);
        writes.push((
            mtxdb::interop::hamt_root_pointer_id(*state_group),
            NodeData::from_slice(value),
        ));
    }

    for (node, value) in records {
        if handled.contains(node) {
            continue;
        }
        if value.len() == 8 || value.len() == 32 {
            bail!(
                "unclassified {}-byte STAT record {} in room {room_id}",
                value.len(),
                hex::encode(node)
            );
        }
        if !value.starts_with(b"MTHN") {
            bail!(
                "unrecognized STAT record {} in room {room_id}",
                hex::encode(node)
            );
        }
        writes.push((*node, NodeData::from_slice(value)));
    }
    Ok(())
}

/// The event's direct auth events, exactly as Synapse writes them. `None` if it is
/// a state DAG event whose auth events were never calculated.
pub(crate) fn event_auth_ids(
    format_version: i32,
    metadata: Option<&Value>,
    body: &Value,
    room_id: &str,
) -> anyhow::Result<Option<Vec<String>>> {
    if format_version == crate::auth_check::MSC4242_FORMAT_VERSION {
        // State DAG events name no auth events. Synapse calculates them when it
        // receives the event and keeps them in the metadata.
        let ids = match metadata.and_then(|value| value.get("calculated_auth_event_ids")) {
            None => return Ok(None),
            Some(Value::Array(ids)) => ids,
            Some(_) => bail!("calculated_auth_event_ids is not a list"),
        };
        return ids
            .iter()
            .map(|id| {
                id.as_str()
                    .map(str::to_owned)
                    .ok_or_else(|| anyhow!("a calculated auth event is not a string"))
            })
            .collect::<anyhow::Result<Vec<String>>>()
            .map(Some);
    }
    // Only rooms named after their create event have no server part. Their events
    // leave that auth event out of the body.
    let auth_version = if room_id.contains(':') { "11" } else { "12" };
    Ok(Some(crate::auth_check::authoritative_auth_ids(
        body,
        auth_version,
    )))
}

/// The short ids in an old auth-chain edge or children record.
fn decode_old_auth_list(value: &[u8]) -> Option<Vec<u32>> {
    let (&version, rest) = value.split_first()?;
    let (count, ids) = rest.split_at_checked(4)?;
    let count = u32::from_be_bytes(count.try_into().ok()?) as usize;
    let (ids, tail) = ids.as_chunks::<4>();
    (version == 1 && tail.is_empty() && ids.len() == count)
        .then(|| ids.iter().map(|id| u32::from_be_bytes(*id)).collect())
}

/// Check an old AUTH collection against the event bodies before it is dropped.
///
/// Every record must be recognised, every edge list must name the same events
/// as the body it came from, and the children lists must be the reverse of the
/// edge lists. Edges of an event that is not stored cannot be compared, so they
/// are an error too.
#[allow(clippy::too_many_lines)]
pub(crate) fn check_auth_collection(
    collection: &[u8; 16],
    records: &BTreeMap<NodeId, Vec<u8>>,
    room_id: &str,
    auth_of: &[(&str, Option<&[String]>)],
) -> anyhow::Result<()> {
    let old_auth = read_auth_collection(collection, records, room_id)?;
    let stored: HashSet<&str> = auth_of.iter().map(|(event_id, _)| *event_id).collect();
    let mut gone: Vec<&str> = old_auth
        .iter()
        .filter(|(event_id, auth)| !auth.is_empty() && !stored.contains(*event_id))
        .map(|(event_id, _)| *event_id)
        .collect();
    if !gone.is_empty() {
        gone.sort_unstable();
        bail!(
            "auth edges are stored for {} event(s) of {room_id} that are not, e.g. {:?}",
            gone.len(),
            &gone[..gone.len().min(5)]
        );
    }
    let mut wrong: Vec<&str> = Vec::new();
    for (event_id, auth) in auth_of {
        let Some(old) = old_auth.get(event_id) else {
            continue;
        };
        if *old != auth.iter().copied().flatten().map(String::as_str).collect() {
            wrong.push(event_id);
        }
    }
    if !wrong.is_empty() {
        bail!(
            "the auth edges stored for {} event(s) in {room_id} differ from their bodies, e.g. {:?}",
            wrong.len(),
            &wrong[..wrong.len().min(5)]
        );
    }
    Ok(())
}

/// Read an old AUTH collection: the auth events of each event it has edges for.
///
/// # Errors
/// Fails if a record is not recognised, or if the children lists are not the
/// reverse of the edge lists.
pub(crate) fn read_auth_collection<'a>(
    collection: &[u8; 16],
    records: &'a BTreeMap<NodeId, Vec<u8>>,
    room_id: &str,
) -> anyhow::Result<HashMap<&'a str, BTreeSet<&'a str>>> {
    let mut handled: HashSet<NodeId> = HashSet::new();
    let counter = old_auth_counter_node_id();
    if let Some(value) = records.get(&counter) {
        if value.len() != 8 {
            bail!(
                "auth-chain counter in {} is not 8 bytes",
                hex::encode(collection)
            );
        }
        handled.insert(counter);
    }

    // A reverse record holds the event id; its forward record must name the
    // short id the reverse record is stored under.
    let mut event_of: BTreeMap<u32, &str> = BTreeMap::new();
    for (node, value) in records {
        let Some(event_id) = std::str::from_utf8(value)
            .ok()
            .filter(|id| id.starts_with('$'))
        else {
            continue;
        };
        let forward = old_auth_forward_node_id(event_id);
        let Some(short_id) = records
            .get(&forward)
            .and_then(|value| <[u8; 4]>::try_from(value.as_slice()).ok())
            .map(u32::from_be_bytes)
        else {
            continue;
        };
        if old_auth_reverse_node_id(short_id) != *node {
            continue;
        }
        event_of.insert(short_id, event_id);
        handled.extend([*node, forward]);
    }

    let mut edges: BTreeSet<(u32, u32)> = BTreeSet::new();
    let mut children: BTreeSet<(u32, u32)> = BTreeSet::new();
    let mut old_auth: HashMap<&str, BTreeSet<&str>> = HashMap::new();
    let list = |node: &NodeId| -> anyhow::Result<Option<Vec<u32>>> {
        records
            .get(node)
            .map(|value| {
                decode_old_auth_list(value)
                    .ok_or_else(|| anyhow!("auth-chain list {} is malformed", hex::encode(node)))
            })
            .transpose()
    };
    for (&short_id, &event_id) in &event_of {
        let node = old_auth_edges_node_id(short_id);
        if let Some(auth_ids) = list(&node)? {
            handled.insert(node);
            let mut names = BTreeSet::new();
            for auth_id in auth_ids {
                edges.insert((short_id, auth_id));
                names.insert(*event_of.get(&auth_id).ok_or_else(|| {
                    anyhow!("auth edge of {event_id} names unknown short id {auth_id}")
                })?);
            }
            old_auth.insert(event_id, names);
        }
        let node = old_auth_children_node_id(short_id);
        if let Some(child_ids) = list(&node)? {
            handled.insert(node);
            children.extend(child_ids.into_iter().map(|child| (child, short_id)));
        }
    }

    for (node, value) in records {
        if !handled.contains(node) {
            bail!(
                "unclassified auth-chain record {} ({} bytes) in {}",
                hex::encode(node),
                value.len(),
                hex::encode(collection)
            );
        }
    }
    if let Some((child, parent)) = edges.symmetric_difference(&children).next() {
        bail!(
            "auth-chain edges and children of {room_id} disagree about {} -> {} ({} in all)",
            event_of.get(child).unwrap_or(&"an unknown event"),
            event_of.get(parent).unwrap_or(&"an unknown event"),
            edges.symmetric_difference(&children).count()
        );
    }
    Ok(old_auth)
}

fn write_writes(db: &Database, pool: ShardType, writes: &Writes) -> anyhow::Result<()> {
    let engine = db.pool(pool);
    for (collection, pairs) in writes {
        if pairs.is_empty() {
            continue;
        }
        let written = if *collection == event_state_group_runs().collection_id {
            put_in_transactions(db, pool, *collection, pairs)
        } else {
            engine
                .put_many(collection, pairs)
                .map(|_| ())
                .map_err(|error| anyhow!("{error}"))
        };
        written.map_err(|error| {
            anyhow!(
                "writing {:?} collection {}: {error}",
                pool,
                hex::encode(collection)
            )
        })?;
    }
    Ok(())
}

/// Write a sorted-run collection, which takes only transactional writes.
fn put_in_transactions(
    db: &Database,
    pool: ShardType,
    collection: [u8; 16],
    pairs: &[(NodeId, NodeData)],
) -> anyhow::Result<()> {
    for chunk in pairs.chunks(10_000) {
        let txn = db.begin_transaction();
        for (node, data) in chunk {
            txn.put(pool, collection, *node, data)?;
        }
        txn.commit().map_err(|error| anyhow!("{error}"))?;
    }
    Ok(())
}

fn write_room_index(root: &Path, index: &BTreeMap<i64, Vec<u8>>) -> anyhow::Result<()> {
    if index.is_empty() {
        return Ok(());
    }
    let dir = root.join("room_index");
    fs::create_dir_all(&dir)?;
    let mut by_shard: BTreeMap<u8, Vec<u8>> = BTreeMap::new();
    for (&state_group, prefix) in index {
        let shard = (state_group.cast_unsigned() % 64) as u8;
        let out = by_shard.entry(shard).or_default();
        out.extend_from_slice(INDEX_MAGIC);
        out.extend_from_slice(&state_group.to_be_bytes());
        let mut fixed = [0u8; 8];
        let n = prefix.len().min(8);
        fixed[..n].copy_from_slice(&prefix[..n]);
        out.extend_from_slice(&fixed);
    }
    for (shard, bytes) in by_shard {
        let path = dir.join(format!("index-{shard:02x}.bin"));
        if bytes.len() % NEW_INDEX_RECORD_LEN != 0 {
            bail!("internal room-index layout error");
        }
        let mut file = File::create(path)?;
        file.write_all(&bytes)?;
        file.sync_all()?;
    }
    let dir_file = File::open(&dir)?;
    dir_file.sync_all()?;
    Ok(())
}

/// Merge a separate metadata record into its event, whose own record already
/// holds newer metadata. Equal metadata needs no change. Anything else is an
/// error: copying the older value back could undo a later change.
fn merge_split_metadata(
    metadata_of: &HashMap<NodeId, (String, Option<Value>)>,
    node: &NodeId,
    bytes: &[u8],
) -> anyhow::Result<()> {
    let Some((event_id, current)) = metadata_of.get(node) else {
        bail!("it is not the metadata of any stored event either");
    };
    let leftover = Value::parse_bytes(bytes)
        .map_err(|error| anyhow!("the separate metadata of {event_id} is not JSON: {error}"))?;
    if !matches!(leftover, Value::Object(_)) {
        bail!("the separate metadata of {event_id} is not a JSON object");
    }
    let fields = current.as_ref().map_or_else(
        || vec!["(all)".to_owned()],
        |current| differing_fields(current, &leftover),
    );
    if !fields.is_empty() {
        bail!("the separate metadata of {event_id} differs from its record in {fields:?}");
    }
    Ok(())
}

/// The room of each previous event that is named but not stored, as when history
/// was purged or never fetched. Synapse finds the events after such a gap through
/// this locator, and backfills from there. If two rooms name one, the lower
/// collection id wins.
fn missing_prev_locators(events: &[SourceEvent]) -> BTreeMap<NodeId, [u8; 16]> {
    let stored: HashSet<NodeId> = events.iter().map(|event| event.new_node).collect();
    let mut missing: BTreeMap<NodeId, [u8; 16]> = BTreeMap::new();
    for event in events.iter().filter(|event| !event.rejected) {
        for prev in &event.prev {
            let node = mtxdb::event_record_id(prev.as_bytes());
            if !stored.contains(&node) {
                let room = missing.entry(node).or_insert(event.room_collection);
                *room = event.room_collection.min(*room);
            }
        }
    }
    missing
}

/// The events that have CSR rows, by room.
fn events_by_room(events: &[SourceEvent]) -> BTreeMap<[u8; 16], Vec<&SourceEvent>> {
    let mut rooms: BTreeMap<[u8; 16], Vec<&SourceEvent>> = BTreeMap::new();
    for event in events.iter().filter(|event| event.auth.is_some()) {
        rooms.entry(event.room_collection).or_default().push(event);
    }
    rooms
}

fn rebuild_csr(db: &Database, events: &[SourceEvent]) -> anyhow::Result<()> {
    for (collection, room_events) in events_by_room(events) {
        let prevs: Vec<Vec<&str>> = room_events
            .iter()
            .map(|event| event.prev.iter().map(String::as_str).collect())
            .collect();
        let auths: Vec<Vec<&str>> = room_events
            .iter()
            .map(|event| event.auth.iter().flatten().map(String::as_str).collect())
            .collect();
        // The live server writes the same rows: a rejected event has auth
        // edges but no `prev` row, which a later acceptance can still add.
        let records: Vec<EventEdges<'_>> = room_events
            .iter()
            .enumerate()
            .map(|(index, event)| EventEdges {
                event_id: &event.event_id,
                prev: (!event.rejected).then_some(prevs[index].as_slice()),
                auth: &auths[index],
                relation: None,
            })
            .collect();
        CsrAdjacency::for_collection(&collection)
            .record_edges(db, None, &records, AppendDurability::Durable)
            .map_err(|error| {
                anyhow!(
                    "rebuilding CSR adjacency for collection {}: {error}",
                    hex::encode(collection)
                )
            })?;
    }
    Ok(())
}

/// Work out which events are outliers and which were rejected, and save that in
/// their records. Returns what decides which events are redacted.
fn set_statuses(
    namespace: &str,
    server_name: &str,
    state: &CollectionMap,
    events: &mut [SourceEvent],
    contents: &[(i32, Option<Value>, Value)],
) -> anyhow::Result<Vec<EventFacts>> {
    let stored: Vec<StoredEvent<'_>> = events
        .iter()
        .zip(contents)
        .map(|(event, (format_version, metadata, body))| StoredEvent {
            id: &event.event_id,
            room_id: &event.room_id,
            format_version: *format_version,
            body,
            metadata: metadata.as_ref(),
            auth: event.auth.as_deref(),
        })
        .collect();
    let found = statuses::work_out(namespace, server_name, state, &stored)?;
    let unsettled = statuses::unsettled(stored.iter().map(|event| event.id), &found);
    if !unsettled.is_empty() {
        bail!(
            "cannot tell whether {} event(s) are outliers or were rejected:\n  {}",
            unsettled.len(),
            unsettled.join("\n  ")
        );
    }
    let mut facts = Vec::with_capacity(events.len());
    let (mut outliers, mut rejections) = (0_usize, 0_usize);
    for ((event, status), (_, metadata, body)) in events.iter_mut().zip(found).zip(contents) {
        let status = status.map_err(|error| anyhow!("{}: {error}", event.event_id))?;
        event.rejected = status.rejection.is_some();
        outliers = outliers.saturating_add(usize::from(status.outlier));
        rejections = rejections.saturating_add(usize::from(event.rejected));
        change_record(event, |record| {
            record.status.outlier = status.outlier;
            record.status.rejection = status.rejection;
        })?;
        facts.push(EventFacts::new(
            &event.event_id,
            &event.room_id,
            body,
            metadata.as_ref(),
            event.rejected,
        ));
    }
    eprintln!("outliers: {outliers}, rejected events: {rejections}");
    Ok(facts)
}

fn change_record(
    event: &mut SourceEvent,
    change: impl FnOnce(&mut StoredEventRecord),
) -> anyhow::Result<()> {
    let encode = || {
        let mut record = decode_event_record_for(event.event_id.as_bytes(), &event.target_record)?;
        change(&mut record);
        encode_event_record(&record)
    };
    event.target_record =
        encode().map_err(|error| anyhow!("record of {}: {error}", event.event_id))?;
    Ok(())
}

/// Name the redaction of every redacted event in its record.
fn mark_redacted(events: &mut [SourceEvent], redactions: &Redactions) -> anyhow::Result<()> {
    for event in events {
        let Some(redaction_id) = redactions.redacted_by.get(&event.event_id) else {
            continue;
        };
        change_record(event, |record| {
            record.status.redacted_by = Some(redaction_id.clone().into_bytes());
        })?;
    }
    eprintln!(
        "events marked as redacted: {}",
        redactions.redacted_by.len()
    );
    for (reason, count) in &redactions.not_applied {
        eprintln!("  redactions not applied, {reason}: {count}");
    }
    Ok(())
}

/// Add the auth closure of every state event to its record.
///
/// Closures are sets of the short ids that `rebuild_csr` assigned, so this must
/// follow it. A state event with an auth ancestor that is not in the store has
/// no complete closure, and is left without one.
fn add_auth_closures(db: &Database, events: &mut [SourceEvent]) -> anyhow::Result<usize> {
    let mut rooms: BTreeMap<[u8; 16], Vec<&mut SourceEvent>> = BTreeMap::new();
    for event in events
        .iter_mut()
        .filter(|event| event.is_state && event.auth.is_some())
    {
        rooms.entry(event.room_collection).or_default().push(event);
    }
    let mut stored = 0_usize;
    for (collection, room_events) in rooms {
        let graph = AuthClosure::from_adjacency(CsrAdjacency::for_collection(&collection))
            .graph(db)
            .map_err(|error| {
                anyhow!("reading auth edges of {}: {error}", hex::encode(collection))
            })?;
        let ids = room_events
            .iter()
            .map(|event| {
                graph
                    .short_id(&event.event_id)
                    .ok_or_else(|| anyhow!("event {} has no short id", event.event_id))
            })
            .collect::<anyhow::Result<Vec<u32>>>()?;
        let sets = graph
            .compute_many(&ids)
            .map_err(|error| anyhow!("auth closures of {}: {error}", hex::encode(collection)))?;
        for (event, set) in room_events.into_iter().zip(sets) {
            let Some(set) = set else { continue };
            let add = || {
                let mut record =
                    decode_event_record_for(event.event_id.as_bytes(), &event.target_record)?;
                record.auth_closure = Some(set.encode()?);
                encode_event_record(&record)
            };
            event.target_record = add().map_err(|error: mtxdb::storage::StorageError| {
                anyhow!("adding the auth closure of {}: {error}", event.event_id)
            })?;
            stored = stored.saturating_add(1);
        }
    }
    Ok(stored)
}

/// Check every stored closure against a walk of the auth events named by the
/// bodies, which uses neither the CSR rows nor the code that built the closures.
fn verify_auth_closures(db: &Database, events: &[SourceEvent]) -> anyhow::Result<()> {
    for (collection, room_events) in events_by_room(events) {
        let room = hex::encode(collection);
        let names: Vec<&str> = room_events
            .iter()
            .flat_map(|event| {
                std::iter::once(&event.event_id)
                    .chain(event.auth.iter().flatten())
                    .map(String::as_str)
            })
            .collect::<BTreeSet<_>>()
            .into_iter()
            .collect();
        let adjacency = CsrAdjacency::for_collection(&collection);
        let id_of: HashMap<&str, u32> = adjacency
            .short_ids(db, &names)
            .map_err(|error| anyhow!("reading the short ids of {room}: {error}"))?
            .into_iter()
            .zip(&names)
            .map(|(id, name)| Ok((*name, id.ok_or_else(|| anyhow!("{name} has no short id"))?)))
            .collect::<anyhow::Result<_>>()?;
        let auth: HashMap<u32, Vec<u32>> = room_events
            .iter()
            .map(|event| {
                let parents = event.auth.iter().flatten();
                let parents = parents.map(|id| id_of[id.as_str()]).collect();
                (id_of[event.event_id.as_str()], parents)
            })
            .collect();
        for events in room_events.chunks(1_000) {
            let nodes: Vec<NodeId> = events.iter().map(|event| event.new_node).collect();
            let records = db
                .pool(ShardType::EventDag)
                .get_many(&collection, &nodes)
                .map_err(|error| anyhow!("reading the events of {room}: {error}"))?;
            for (event, record) in events.iter().zip(records) {
                let event_id = &event.event_id;
                let record = record.ok_or_else(|| anyhow!("event {event_id} is missing"))?;
                let stored = decode_event_record_for(event_id.as_bytes(), &record.bytes)
                    .and_then(|record| {
                        record
                            .auth_closure
                            .map(|set| {
                                BitmapSet::decode_in_domain(&set, adjacency.closure_domain())
                            })
                            .transpose()
                    })
                    .map_err(|error| anyhow!("auth closure of {event_id}: {error}"))?;
                let expected = event
                    .is_state
                    .then(|| walk_auth(&auth, id_of[event_id.as_str()]))
                    .flatten();
                if stored.map(|set| set.iter().collect::<HashSet<u32>>()) != expected {
                    bail!("the auth closure stored for {event_id} differs from the bodies");
                }
            }
        }
    }
    Ok(())
}

/// All auth ancestors of `root`, or `None` if one of them is not stored.
fn walk_auth(auth: &HashMap<u32, Vec<u32>>, root: u32) -> Option<HashSet<u32>> {
    let mut found = HashSet::new();
    let mut pending = vec![root];
    while let Some(id) = pending.pop() {
        for &parent in auth.get(&id)? {
            if found.insert(parent) {
                pending.push(parent);
            }
        }
    }
    Some(found)
}

/// The event records to write, by room.
fn event_writes(events: &[SourceEvent]) -> Writes {
    let mut writes = Writes::new();
    for event in events {
        writes
            .entry(event.room_collection)
            .or_default()
            .push((event.new_node, NodeData::from_slice(&event.target_record)));
    }
    writes
}

/// Read every event's CSR rows back and compare them with its body.
fn verify_csr(db: &Database, events: &[SourceEvent]) -> anyhow::Result<()> {
    fn ids(list: &[String]) -> BTreeSet<String> {
        list.iter().cloned().collect()
    }
    for (collection, room_events) in events_by_room(events) {
        let adjacency = CsrAdjacency::for_collection(&collection);
        let report = adjacency.verify(db).map_err(|error| {
            anyhow!(
                "verifying CSR adjacency for {}: {error}",
                hex::encode(collection)
            )
        })?;
        if !report.is_consistent() {
            bail!(
                "CSR adjacency verification failed for {}: {:?}",
                hex::encode(collection),
                report.problems
            );
        }
        for event in room_events {
            let read = |error| anyhow!("reading CSR rows of {}: {error}", event.event_id);
            let prev = adjacency.prev_of(db, &event.event_id).map_err(read)?;
            let auth = adjacency.auth_of(db, &event.event_id).map_err(read)?;
            if prev.as_deref().map(ids) != (!event.rejected).then(|| ids(&event.prev))
                || auth.as_deref().map(ids) != event.auth.as_deref().map(ids)
            {
                bail!("the CSR rows of {} differ from its body", event.event_id);
            }
        }
    }
    Ok(())
}

fn digest_records(pools: &[(u8, CollectionMap)]) -> [u8; 32] {
    let mut hasher = DigestAlgorithm::Blake3.hasher();
    for (pool_index, collections) in pools {
        for (collection, records) in collections {
            for (node, value) in records {
                hasher.update(&[*pool_index]);
                hasher.update(collection);
                hasher.update(node);
                let len = u32::try_from(value.len()).expect("record fits u32");
                hasher.update(&len.to_be_bytes());
                hasher.update(value);
            }
        }
    }
    hasher.finalize()
}

#[allow(clippy::too_many_lines)]
fn verify_destination(
    dest: &Path,
    expected_dag: &Writes,
    expected_state: &Writes,
    expected_index: &BTreeMap<i64, Vec<u8>>,
    marker_node: NodeId,
) -> anyhow::Result<()> {
    let dag = scan_pool(dest, ShardType::EventDag)?;
    let state = scan_pool(dest, ShardType::State)?;
    let server = scan_pool(dest, ShardType::ServerInfo)?;
    if !server.is_empty() {
        bail!("destination unexpectedly has ServerInfo records");
    }
    let mut expected_dag_map: CollectionMap = BTreeMap::new();
    for (collection, pairs) in expected_dag {
        let records = expected_dag_map.entry(*collection).or_default();
        for (node, data) in pairs {
            records.insert(*node, data.bytes.to_vec());
        }
    }
    let mut expected_state_map: CollectionMap = BTreeMap::new();
    for (collection, pairs) in expected_state {
        let records = expected_state_map.entry(*collection).or_default();
        for (node, data) in pairs {
            records.insert(*node, data.bytes.to_vec());
        }
    }
    // Marker is written to flat KV and compared with the rest.
    let flat = flat_kv_collection();
    expected_state_map
        .entry(flat)
        .or_default()
        .insert(marker_node, FORMAT_MARKER_VALUE.to_vec());

    if dag != expected_dag_map {
        let first = dag
            .iter()
            .flat_map(|(c, records)| records.keys().map(move |n| (*c, *n)))
            .find(|(c, n)| {
                expected_dag_map
                    .get(c)
                    .and_then(|records| records.get(n))
                    .is_none()
            })
            .or_else(|| {
                expected_dag_map
                    .iter()
                    .flat_map(|(c, records)| records.keys().map(move |n| (*c, *n)))
                    .find(|(c, n)| dag.get(c).and_then(|records| records.get(n)).is_none())
            });
        bail!(
            "destination EventDag records differ from expected (first mismatch: {:?})",
            first.map(|(c, n)| (hex::encode(c), hex::encode(n)))
        );
    }
    for (collection, expected_records) in &expected_state_map {
        let actual_records = state.get(collection);
        for (node, value) in expected_records {
            let Some(actual) = actual_records.and_then(|records| records.get(node)) else {
                bail!(
                    "destination State record {} in {} is missing",
                    hex::encode(node),
                    hex::encode(collection)
                );
            };
            if actual != value {
                bail!(
                    "destination State record {} in {} differs from expected",
                    hex::encode(node),
                    hex::encode(collection)
                );
            }
        }
    }
    // The edge collections are not in the map: they are verified separately.
    for (collection, expected) in &expected_state_map {
        let mut nodes = state.get(collection).into_iter().flat_map(BTreeMap::keys);
        if let Some(node) = nodes.find(|node| !expected.contains_key(*node)) {
            bail!(
                "destination State record {} in {} was not expected",
                hex::encode(node),
                hex::encode(collection)
            );
        }
    }
    let marker_record = state
        .get(&flat)
        .and_then(|records| records.get(&marker_node))
        .ok_or_else(|| anyhow!("destination format marker is missing"))?;
    if marker_record.as_slice() != FORMAT_MARKER_VALUE {
        bail!("destination format marker has the wrong value");
    }

    let mut found_index = BTreeMap::new();
    let dir = dest.join("room_index");
    if !expected_index.is_empty() && !dir.is_dir() {
        bail!("destination room_index directory is missing");
    }
    if dir.is_dir() {
        let mut files: Vec<PathBuf> = fs::read_dir(&dir)?
            .filter_map(std::result::Result::ok)
            .map(|entry| entry.path())
            .filter(|path| path.is_file())
            .collect();
        files.sort();
        for path in files {
            let bytes = fs::read(&path)?;
            if bytes.len() % NEW_INDEX_RECORD_LEN != 0 {
                bail!(
                    "destination room index {} has a partial record",
                    path.display()
                );
            }
            for chunk in bytes.as_chunks::<NEW_INDEX_RECORD_LEN>().0 {
                if &chunk[..4] != INDEX_MAGIC {
                    bail!("destination room index {} has bad magic", path.display());
                }
                let state_group = i64::from_be_bytes(chunk[4..12].try_into().unwrap());
                found_index.insert(state_group, chunk[12..20].to_vec());
            }
        }
    }
    if found_index != *expected_index {
        bail!("destination room_index differs from expected");
    }
    Ok(())
}

/// Run the full offline conversion from `source` to a fresh `dest`.
#[cfg(test)]
pub(crate) fn migrate(
    source: &Path,
    dest: &Path,
    server_name: &str,
    namespace: &str,
) -> anyhow::Result<()> {
    migrate_with_options(source, dest, server_name, namespace, false)
}

#[allow(clippy::too_many_lines)]
pub(crate) fn migrate_with_options(
    source: &Path,
    dest: &Path,
    server_name: &str,
    namespace: &str,
    allow_missing_source_ledger: bool,
) -> anyhow::Result<()> {
    if source == dest {
        bail!("--from and --to must be different directories");
    }
    // An empty directory is replaced when the finished store is moved into place.
    if dest.exists() && !fs::read_dir(dest).is_ok_and(|mut entries| entries.next().is_none()) {
        bail!(
            "destination {} already exists and is not empty; pass a fresh path",
            dest.display()
        );
    }
    let parent = dest
        .parent()
        .filter(|path| !path.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    fs::create_dir_all(parent)?;
    let temp = parent.join(format!(
        ".{}.partial-{}",
        dest.file_name()
            .and_then(|name| name.to_str())
            .unwrap_or("mtxdb-migrate"),
        std::process::id()
    ));
    if temp.exists() {
        bail!("partial destination {} already exists", temp.display());
    }

    let mut steps = Steps::start();
    let result = (|| -> anyhow::Result<()> {
        let (source_dag, source_state, _source_server, index, mut events, state_writes) =
            build_migration(source, server_name, namespace, allow_missing_source_ledger)?;
        steps.done("read the source and convert its records");
        let source_digest = digest_records(&[(0, source_dag.clone()), (1, source_state.clone())]);
        let _ = source_dag;
        let _ = source_state;

        let db = Database::open_with_policies(temp.clone(), homeserver_pool_policies())
            .map_err(|error| anyhow!("creating destination {}: {error}", temp.display()))?;
        for pool in ShardType::ALL {
            db.pool(pool)
                .initialize_lifecycle()
                .map_err(|error| anyhow!("initializing destination {pool:?} pool: {error}"))?;
        }
        write_writes(&db, ShardType::State, &state_writes)?;
        steps.done("write the state pool");
        rebuild_csr(&db, &events)?;
        steps.done("build the edges");
        // Closures use the short ids the rebuild assigned, so bodies go last.
        let closures = add_auth_closures(&db, &mut events)?;
        steps.done("build the auth closures");
        let dag_writes = event_writes(&events);
        write_writes(&db, ShardType::EventDag, &dag_writes)?;
        steps.done("write the events");

        // Marker goes in last, after every body/locator/state/adjacency write.
        let marker_node = blake_node(&[FORMAT_MARKER_KEY]);
        let flat = flat_kv_collection();
        db.pool(ShardType::State)
            .put_many(
                &flat,
                &[(marker_node, NodeData::from_slice(FORMAT_MARKER_VALUE))],
            )
            .map_err(|error| anyhow!("writing destination format marker: {error}"))?;
        write_room_index(&temp, &index)?;
        for pool in ShardType::ALL {
            db.pool(pool)
                .sync_all()
                .map_err(|error| anyhow!("syncing destination {pool:?} pool: {error}"))?;
        }
        mtxdb::csr_adjacency::sync_all_tails(&db)
            .map_err(|error| anyhow!("syncing destination adjacency: {error}"))?;
        drop(db);
        steps.done("sync everything to disk");

        verify_destination(&temp, &dag_writes, &state_writes, &index, marker_node)?;
        steps.done("verify every record written");
        let verify_db = Database::open_with_policies(temp.clone(), homeserver_pool_policies())
            .map_err(|error| anyhow!("reopening destination for CSR verification: {error}"))?;
        verify_csr(&verify_db, &events)?;
        verify_auth_closures(&verify_db, &events)?;
        drop(verify_db);
        steps.done("verify the edges and auth closures");
        let dest_dag = scan_pool(&temp, ShardType::EventDag)?;
        let dest_state = scan_pool(&temp, ShardType::State)?;
        let dest_digest = digest_records(&[(0, dest_dag), (1, dest_state)]);

        println!(
            "{{\"events\":{},\"rooms\":{},\"state_groups\":{},\"auth_closures\":{closures},\"state_events\":{},\"source_digest\":\"{}\",\"destination_digest\":\"{}\"}}",
            events.len(),
            events
                .iter()
                .map(|event| event.room_id.as_str())
                .collect::<BTreeSet<_>>()
                .len(),
            index.len(),
            events.iter().filter(|event| event.is_state).count(),
            hex::encode(source_digest),
            hex::encode(dest_digest),
        );
        Ok(())
    })();

    match result {
        Ok(()) => {
            fs::rename(&temp, dest).with_context(|| {
                format!(
                    "publishing destination {} -> {}",
                    temp.display(),
                    dest.display()
                )
            })?;
            println!("Saved to {}", dest.display());
            Ok(())
        }
        Err(error) => {
            let _ = fs::remove_dir_all(&temp);
            Err(error)
        }
    }
}
