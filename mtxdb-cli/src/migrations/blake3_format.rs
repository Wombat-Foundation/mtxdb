//! `migrate-format`: move a homeserver store from the namespaced SHA-256 record
//! keys to the BLAKE3 format.
//!
//! Only the read-only `--check` exists so far. A BLAKE3 key is computed from the
//! event id, and the old store keeps no event ids, so each one has to be
//! recovered from the event body. The check proves that is possible: it derives
//! every event's id and confirms the id hashes, the old way, to the key the
//! record is stored under.

use std::collections::{BTreeMap, HashSet};
use std::path::Path;

use anyhow::Context as _;
use mtxdb::layout::{DatabaseLayout, ShardType};
use mtxdb::packfile::storage::PackfileStorage;
use rezzy::json::Value;
use sha2::{Digest as _, Sha256};

use crate::auth_check::event_record_parts;

/// Locator collections the old server spread its events over.
const EVENT_LOCATOR_BUCKETS: u32 = 256;

/// Room versions whose event ids are hashes, tried in turn. The room version is
/// not needed: only the right rules produce the id the record is keyed by.
const HASHED_ID_ROOM_VERSIONS: [&str; 11] = [
    "10",
    "11",
    "12",
    "9",
    "8",
    "6",
    "4",
    "3",
    "org.matrix.msc4242.12",
    "7",
    "5",
];

/// How many unreadable records to describe before only counting them.
const MAX_EXAMPLES: usize = 10;

/// The key the old server stored an event under.
pub(crate) fn old_event_node_id(server_name: &str, event_id: &str) -> [u8; 16] {
    let digest = Sha256::new()
        .chain_update(b"event_json:event:")
        .chain_update(server_name.as_bytes())
        .chain_update(b"\0")
        .chain_update(event_id.as_bytes())
        .finalize();
    let mut id = [0; 16];
    id.copy_from_slice(&digest[..16]);
    id
}

/// Recover the id of the event stored under `node`, or `None` when no id
/// derived from the body hashes to `node`.
pub(crate) fn recover_event_id(
    server_name: &str,
    node: &[u8; 16],
    event: &Value,
) -> Option<String> {
    let matches = |id: &String| old_event_node_id(server_name, id) == *node;
    // Room versions 1 and 2 carry the id in the event.
    if let Some(id) = event.get("event_id").and_then(Value::as_str) {
        let id = id.to_owned();
        if matches(&id) {
            return Some(id);
        }
    }
    HASHED_ID_ROOM_VERSIONS
        .iter()
        .filter_map(|version| rezzy::reference_hash(event, version).ok())
        .map(|hash| format!("${hash}"))
        .find(matches)
}

/// The room an event belongs to. A v12 create event has no `room_id`; its room
/// is named after the event itself.
pub(crate) fn event_room_id(event: &Value, event_id: &str) -> Option<String> {
    if let Some(room_id) = event.get("room_id").and_then(Value::as_str) {
        return Some(room_id.to_owned());
    }
    let is_create = event.get("type").and_then(Value::as_str) == Some("m.room.create");
    is_create
        .then(|| event_id.strip_prefix('$').map(|hash| format!("!{hash}")))
        .flatten()
}

pub(crate) fn event_collection_id(canonical_id: &[u8]) -> Option<[u8; 16]> {
    mtxdb::derive_member_collection_id_from_group(
        mtxdb::MEMBER_NAMESPACE_EVNT,
        mtxdb::derive_group_full_id(canonical_id),
    )
}

/// What `--check` found in the event pool.
#[derive(Debug, Default, Eq, PartialEq)]
pub(crate) struct CheckReport {
    /// Events whose id was recovered and matches their key and room.
    pub(crate) recovered: usize,
    /// Recovered events by the disposition their metadata records.
    pub(crate) outliers: usize,
    pub(crate) soft_failed: usize,
    /// Rooms those events belong to.
    pub(crate) rooms: usize,
    /// Event records that could not be tied to an id, with a reason.
    pub(crate) unrecovered: usize,
    pub(crate) examples: Vec<String>,
    /// Locator records, and how many name an event that has no body.
    pub(crate) locators: usize,
    pub(crate) locators_without_event: usize,
    /// Recovered events that no locator points at.
    pub(crate) events_without_locator: usize,
    /// Records in collections holding no events: collection id to count.
    pub(crate) other: BTreeMap<[u8; 16], usize>,
}

impl CheckReport {
    fn fail(&mut self, reason: String) {
        self.unrecovered = self.unrecovered.saturating_add(1);
        if self.examples.len() < MAX_EXAMPLES {
            self.examples.push(reason);
        }
    }

    pub(crate) fn passed(&self) -> bool {
        self.recovered > 0 && self.unrecovered == 0
    }
}

/// Classify one record of a non-locator collection.
fn check_record(
    server_name: &str,
    collection: &[u8; 16],
    node: &[u8; 16],
    bytes: &[u8],
) -> Option<Result<(String, Value), String>> {
    let (_, metadata, body) = event_record_parts(bytes).ok()?;
    let Ok(metadata @ Value::Object(_)) = Value::parse_bytes(metadata) else {
        return None;
    };
    let label = || format!("record {}", hex::encode(node));
    let event = match Value::parse_bytes(body) {
        Ok(event) => event,
        Err(error) => return Some(Err(format!("{}: body is not JSON: {error}", label()))),
    };
    let Some(event_id) = recover_event_id(server_name, node, &event) else {
        let kind = event.get("type").and_then(Value::as_str).unwrap_or("?");
        return Some(Err(format!(
            "{}: no event id matches this key (type {kind})",
            label()
        )));
    };
    let Some(room_id) = event_room_id(&event, &event_id) else {
        return Some(Err(format!("{event_id}: the event names no room")));
    };
    if event_collection_id(room_id.as_bytes()) != Some(*collection) {
        return Some(Err(format!(
            "{event_id}: stored outside its room {room_id}"
        )));
    }
    Some(Ok((room_id, metadata)))
}

/// Check every live record in the event pool of the store at `root`.
///
/// Opens the store read-only and writes nothing.
///
/// # Errors
/// Fails if the store cannot be opened or a record cannot be read.
pub(crate) fn check(root: &Path, server_name: &str) -> anyhow::Result<CheckReport> {
    let layout = DatabaseLayout::open_read_only(root.to_path_buf())?;
    let pool = PackfileStorage::open_read_committed_shared(
        layout.pool_path(ShardType::EventDag),
        layout.shared_wal_path(),
        ShardType::EventDag,
    )
    .context("opening the event pool read-only")?;

    let locator_collections: HashSet<[u8; 16]> = (0..EVENT_LOCATOR_BUCKETS)
        .filter_map(|bucket| event_collection_id(format!("sys:event-locator:{bucket}").as_bytes()))
        .collect();

    let mut report = CheckReport::default();
    let mut located = HashSet::new();
    let mut events = HashSet::new();
    let mut rooms = HashSet::new();
    for collection in pool.collection_ids() {
        let recovered_before = report.recovered;
        let mut other = Vec::new();
        for entry in pool.scan_collection(&collection)? {
            let (node, data) = entry?;
            // An empty value is the server's deletion marker.
            if node == mtxdb::COLLECTION_METADATA_RECORD_ID || data.bytes.is_empty() {
                continue;
            }
            if locator_collections.contains(&collection) {
                located.insert(node);
                continue;
            }
            match check_record(server_name, &collection, &node, &data.bytes) {
                None => other.push(node),
                Some(Err(reason)) => report.fail(reason),
                Some(Ok((room_id, metadata))) => {
                    let flag = |name| matches!(metadata.get(name), Some(Value::Bool(true)));
                    report.recovered = report.recovered.saturating_add(1);
                    report.outliers = report.outliers.saturating_add(usize::from(flag("outlier")));
                    report.soft_failed = report
                        .soft_failed
                        .saturating_add(usize::from(flag("soft_failed")));
                    events.insert(node);
                    rooms.insert(room_id);
                }
            }
        }
        // A room's event collection holds nothing but events, so anything else
        // in one is a damaged event, not some other kind of record.
        if report.recovered > recovered_before {
            for node in other {
                report.fail(format!("record {}: not an event record", hex::encode(node)));
            }
        } else if !other.is_empty() {
            report.other.insert(collection, other.len());
        }
    }
    report.rooms = rooms.len();
    report.locators = located.len();
    report.locators_without_event = located.difference(&events).count();
    report.events_without_locator = events.difference(&located).count();
    Ok(report)
}

/// Run `migrate-format --check` and print what it found.
///
/// # Errors
/// Fails if the store cannot be read or any event id cannot be recovered.
pub(crate) fn cmd_check(root: &Path, server_name: &str) -> anyhow::Result<()> {
    let report = check(root, server_name)?;
    println!("Event ids recovered:     {}", report.recovered);
    println!("  rooms:                 {}", report.rooms);
    println!("  outliers:              {}", report.outliers);
    println!("  soft-failed:           {}", report.soft_failed);
    println!("Event ids NOT recovered: {}", report.unrecovered);
    for example in &report.examples {
        println!("  {example}");
    }
    println!("Locators:                {}", report.locators);
    println!("  without an event:      {}", report.locators_without_event);
    println!("Events without locator:  {}", report.events_without_locator);
    println!(
        "Other records:           {} in {} collections",
        report.other.values().sum::<usize>(),
        report.other.len()
    );
    for (collection, count) in &report.other {
        println!("  {}: {count}", hex::encode(collection));
    }
    if !report.passed() {
        anyhow::bail!(
            "{} event ids could not be recovered and {} were; check --server-name is the live \
             server's name",
            report.unrecovered,
            report.recovered
        );
    }
    println!("Every event id was recovered. Nothing was written.");
    Ok(())
}
