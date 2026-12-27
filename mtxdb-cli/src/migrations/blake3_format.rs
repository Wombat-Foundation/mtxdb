//! `migrate-synapse`: move a homeserver store from the namespaced SHA-256 record
//! keys to the BLAKE3 format.
//!
//! This is the event half of the read-only `--check`. A BLAKE3 key is computed from the
//! event id, and the old store keeps no event ids, so each one has to be
//! recovered from the event body. The check proves that is possible: it derives
//! every event's id and confirms the id hashes, the old way, to the key the
//! record is stored under.

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::path::Path;

use super::source_scan;
use mtxdb::layout::ShardType;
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
const MAX_EXAMPLES: usize = 1000;

/// The key the old server stored an event under.
pub(crate) fn old_event_node_id(server_name: &str, event_id: &str) -> [u8; 16] {
    old_node_id(b"event_json:event:", server_name, event_id)
}

/// The key of an event's `internal_metadata` when that was a record of its own.
///
/// Builds before 2026-11-20 (sithnapse `3ce782b9dc`) stored it apart from the
/// event. Later builds keep both in the event's record, and neither read nor
/// delete the separate one.
pub(crate) fn split_metadata_node_id(server_name: &str, event_id: &str) -> [u8; 16] {
    old_node_id(b"event_json:meta:", server_name, event_id)
}

pub(crate) fn old_node_id(prefix: &[u8], server_name: &str, event_id: &str) -> [u8; 16] {
    let digest = Sha256::new()
        .chain_update(prefix)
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
    /// Recovered events that their metadata says soft-failed.
    pub(crate) soft_failed: usize,
    /// Rooms those events belong to.
    pub(crate) rooms: usize,
    /// Separate metadata records left over for recovered events, and how many
    /// say something else than the metadata in the event's own record.
    pub(crate) leftover_metadata: usize,
    pub(crate) leftover_differs: usize,
    /// The fields that differ, and in how many events.
    pub(crate) differing_fields: BTreeMap<String, usize>,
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
        self.recovered > 0
            && self.unrecovered == 0
            && self.locators_without_event == 0
            && self.events_without_locator == 0
    }
}

/// The collections that hold event locators, in the event and state pools alike.
pub(crate) fn locator_collections() -> HashSet<[u8; 16]> {
    (0..EVENT_LOCATOR_BUCKETS)
        .filter_map(|bucket| event_collection_id(format!("sys:event-locator:{bucket}").as_bytes()))
        .collect()
}

/// Classify one record of a non-locator collection.
fn check_record(
    server_name: &str,
    collection: &[u8; 16],
    node: &[u8; 16],
    bytes: &[u8],
) -> Option<Result<(String, String, Value), String>> {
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
    Some(Ok((event_id, room_id, metadata)))
}

/// The top-level fields on which two metadata objects differ.
pub(crate) fn differing_fields(current: &Value, leftover: &Value) -> Vec<String> {
    let mut fields = BTreeSet::new();
    for value in [current, leftover] {
        if let Value::Object(object) = value {
            fields.extend(object.keys().map(ToString::to_string));
        }
    }
    fields.retain(|name| current.get(name) != leftover.get(name));
    fields.into_iter().collect()
}

/// Say what a record that is neither an event nor a leftover looks like, without
/// showing its content.
fn describe_unknown(server_name: &str, node: &[u8; 16], bytes: &[u8]) -> String {
    let split_body = bytes
        .get(4..)
        .and_then(|body| Value::parse_bytes(body).ok())
        .and_then(|event| recover_event_id(server_name, node, &event));
    let kind = if let Some(event_id) = split_body {
        format!("the body of {event_id} in the layout used before 2026-11-20")
    } else if matches!(Value::parse_bytes(bytes), Ok(Value::Object(_))) {
        "a JSON object, perhaps the metadata of an event that is gone".to_owned()
    } else if let Err(error) = event_record_parts(bytes) {
        error
    } else {
        "event metadata is not a JSON object".to_owned()
    };
    format!(
        "record {} ({} bytes): {kind}",
        hex::encode(node),
        bytes.len()
    )
}

/// Check every live record in the event pool of the store at `root`.
///
/// Reads the live store's packfiles and committed WAL frames without writing to
/// it or relying on its index checkpoint layout.
///
/// # Errors
/// Fails if the store cannot be read or a record cannot be decoded.
#[cfg(test)]
pub(crate) fn check(root: &Path, server_name: &str) -> anyhow::Result<CheckReport> {
    check_with_options(root, server_name, false)
}

pub(crate) fn check_with_options(
    root: &Path,
    server_name: &str,
    allow_missing_source_ledger: bool,
) -> anyhow::Result<CheckReport> {
    let pool = source_scan::scan_pool_with_options(
        root,
        ShardType::EventDag,
        allow_missing_source_ledger,
    )?;

    let locator_collections = locator_collections();

    let mut report = CheckReport::default();
    let mut located = HashSet::new();
    let mut events = HashSet::new();
    let mut rooms = HashSet::new();
    for (collection, records) in pool {
        let recovered_before = report.recovered;
        let mut other = Vec::new();
        let mut metadata_of = HashMap::new();
        for (node, bytes) in records {
            if locator_collections.contains(&collection) {
                located.insert(node);
                continue;
            }
            match check_record(server_name, &collection, &node, &bytes) {
                None => other.push((node, bytes)),
                Some(Err(reason)) => report.fail(reason),
                Some(Ok((event_id, room_id, metadata))) => {
                    let flag = |name| matches!(metadata.get(name), Some(Value::Bool(true)));
                    report.recovered = report.recovered.saturating_add(1);
                    report.soft_failed = report
                        .soft_failed
                        .saturating_add(usize::from(flag("soft_failed")));
                    events.insert(node);
                    rooms.insert(room_id);
                    metadata_of.insert(split_metadata_node_id(server_name, &event_id), metadata);
                }
            }
        }
        // Besides events, a room's event collection can only hold the metadata
        // records of an earlier layout. Anything else is a damaged event.
        if report.recovered > recovered_before {
            for (node, bytes) in other {
                match (metadata_of.get(&node), Value::parse_bytes(&bytes)) {
                    (Some(current), Ok(leftover @ Value::Object(_))) => {
                        report.leftover_metadata = report.leftover_metadata.saturating_add(1);
                        let fields = differing_fields(current, &leftover);
                        report.leftover_differs = report
                            .leftover_differs
                            .saturating_add(usize::from(!fields.is_empty()));
                        for field in fields {
                            let count = report.differing_fields.entry(field).or_default();
                            *count = count.saturating_add(1);
                        }
                    }
                    _ => report.fail(describe_unknown(server_name, &node, &bytes)),
                }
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

/// Run `migrate-synapse --check` and print what it found.
///
/// # Errors
/// Fails if the store cannot be read, any event id cannot be recovered, or the
/// events and their locators do not match.
#[cfg(test)]
pub(crate) fn cmd_check(root: &Path, server_name: &str) -> anyhow::Result<()> {
    cmd_check_with_options(root, server_name, false)
}

pub(crate) fn cmd_check_with_options(
    root: &Path,
    server_name: &str,
    allow_missing_source_ledger: bool,
) -> anyhow::Result<()> {
    let report = check_with_options(root, server_name, allow_missing_source_ledger)?;
    println!("Event ids recovered:     {}", report.recovered);
    println!("  rooms:                 {}", report.rooms);
    println!("  soft-failed:           {}", report.soft_failed);
    println!("Leftover metadata:       {}", report.leftover_metadata);
    println!("  differs from event's:  {}", report.leftover_differs);
    for (field, count) in &report.differing_fields {
        println!("    {field}: {count}");
    }
    println!("Records not understood:  {}", report.unrecovered);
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
        if report.unrecovered == 0 && report.recovered > 0 {
            anyhow::bail!(
                "{} locator(s) name an event that is not there, and {} event(s) have no locator",
                report.locators_without_event,
                report.events_without_locator
            );
        }
        anyhow::bail!(
            "{} record(s) in the event pool were not understood, and {} events were recovered; \
             if none were, check that --server-name is the live server's name",
            report.unrecovered,
            report.recovered
        );
    }
    println!("Every event id was recovered. The store was not changed.");
    Ok(())
}
