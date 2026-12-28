//! Account for every record outside the event pool, without converting anything.
//!
//! The converter stops at the first record it does not expect. This lists all of
//! them in one read-only pass, by kind.

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::path::Path;

use mtxdb::layout::ShardType;
use mtxdb::{NodeId, MEMBER_NAMESPACE_AUTH, MEMBER_NAMESPACE_PREV, MEMBER_NAMESPACE_STAT};
use rezzy::json::Value;

use super::blake3_format::{event_room_id, locator_collections, recover_event_id};
use super::blake3_migrate::{
    check_auth_collection, event_auth_ids, flat_kv_collection, member_collection, namespace_digest,
    old_root_node_id, old_state_group_refcount_node_id, old_state_group_root_node_id,
    parse_old_root, read_body_field, read_old_room_index, redacted_ids, sha_node, state_collection,
};
use super::leftovers::find_leftovers;
use super::old_edges::{check_edge_locators, check_prev_collection};
use super::old_room_prefix;
use super::redactions::decode_recorded_redaction;
use super::source_scan::scan_pool_with_options;
use super::statuses::{self, StoredEvent};
use super::steps::Steps;

/// How many records of one kind of problem to list.
const MAX_LISTED: usize = 20;

struct Event {
    id: String,
    room_id: String,
    prev: Vec<String>,
    auth: Option<Vec<String>>,
    format_version: i32,
    metadata: Option<Value>,
    body: Value,
    redacts: Vec<String>,
}

/// Counts by kind of record, and the problems by kind.
#[derive(Debug, Default)]
pub(crate) struct StateReport {
    pub(crate) counts: BTreeMap<&'static str, usize>,
    pub(crate) problems: BTreeMap<&'static str, Vec<String>>,
}

impl StateReport {
    fn count(&mut self, kind: &'static str, more: usize) {
        let count = self.counts.entry(kind).or_default();
        *count = count.saturating_add(more);
    }

    fn problem(&mut self, kind: &'static str, detail: String) {
        self.problems.entry(kind).or_default().push(detail);
    }

    fn unknown(&mut self, kind: &'static str, node: &NodeId, bytes: &[u8]) {
        self.problem(
            kind,
            format!("record {} ({} bytes)", hex::encode(node), bytes.len()),
        );
    }

    pub(crate) fn print(&self) {
        for (kind, count) in &self.counts {
            println!("{kind}: {count}");
        }
        for (kind, details) in &self.problems {
            println!("PROBLEM {kind}: {}", details.len());
            for detail in details.iter().take(MAX_LISTED) {
                println!("  {detail}");
            }
        }
    }
}

fn read_events(
    root: &Path,
    namespace: &str,
    allow_missing_source_ledger: bool,
) -> anyhow::Result<Vec<Event>> {
    let mut events = Vec::new();
    for records in
        scan_pool_with_options(root, ShardType::EventDag, allow_missing_source_ledger)?.values()
    {
        for (node, bytes) in records {
            let Ok((version, metadata, body)) = crate::auth_check::event_record_parts(bytes) else {
                continue;
            };
            let Ok(body) = Value::parse_bytes(body) else {
                continue;
            };
            let Some(event_id) = recover_event_id(namespace, node, &body) else {
                continue;
            };
            let Some(room_id) = event_room_id(&body, &event_id) else {
                continue;
            };
            let metadata = Value::parse_bytes(metadata).ok();
            events.push(Event {
                auth: event_auth_ids(version, metadata.as_ref(), &body, &room_id)?,
                prev: read_body_field(&body, "prev_events"),
                redacts: redacted_ids(&body),
                id: event_id,
                room_id,
                format_version: version,
                metadata,
                body,
            });
        }
    }
    Ok(events)
}

/// Sort the flat records into mappings, redactions and counts. Returns the state
/// groups that are named.
fn check_flat(
    report: &mut StateReport,
    namespace: &str,
    records: &BTreeMap<NodeId, Vec<u8>>,
    events: &[Event],
    groups: &mut BTreeSet<i64>,
) {
    let ns = hex::encode(namespace_digest(namespace));
    let mut handled: HashSet<NodeId> = HashSet::new();
    for event in events {
        let node = sha_node(&[format!("event_to_state_group:{ns}:{}", event.id).as_bytes()]);
        let Some(value) = records.get(&node) else {
            report.count("events with no state group", 1);
            continue;
        };
        handled.insert(node);
        if let Ok(group) = <[u8; 8]>::try_from(value.as_slice()) {
            report.count("events with a state group", 1);
            groups.insert(i64::from_be_bytes(group));
        } else {
            report.problem("state group mapping is not 8 bytes", event.id.clone());
        }
    }
    // A redaction that was itself redacted may no longer name its event.
    for id in events
        .iter()
        .flat_map(|event| event.redacts.iter().chain([&event.id]))
    {
        let node = sha_node(&[format!("redaction:{ns}:{id}").as_bytes()]);
        let Some(value) = records.get(&node) else {
            continue;
        };
        if handled.insert(node) {
            if decode_recorded_redaction(value).is_some() {
                report.count("redactions", 1);
            } else {
                report.problem("damaged redaction record", id.clone());
            }
        }
    }
    for group in groups.iter() {
        let prefix = format!("state_group_refcount:{ns}:");
        let node = sha_node(&[prefix.as_bytes(), &group.to_be_bytes()]);
        if records.contains_key(&node) && handled.insert(node) {
            report.count("state group event counts", 1);
        }
    }
    for (node, bytes) in records {
        if !handled.contains(node) {
            report.unknown("flat record not understood", node, bytes);
        }
    }
}

/// Count the outliers and rejected events, and list those that cannot be told.
fn check_statuses(
    report: &mut StateReport,
    namespace: &str,
    server_name: &str,
    state: &BTreeMap<[u8; 16], BTreeMap<NodeId, Vec<u8>>>,
    events: &[Event],
) -> anyhow::Result<()> {
    let stored: Vec<StoredEvent<'_>> = events
        .iter()
        .map(|event| StoredEvent {
            id: &event.id,
            room_id: &event.room_id,
            format_version: event.format_version,
            body: &event.body,
            metadata: event.metadata.as_ref(),
            auth: event.auth.as_deref(),
        })
        .collect();
    let found = statuses::work_out(namespace, server_name, state, &stored)?;
    for status in found.iter().flatten() {
        report.count("outliers", usize::from(status.outlier));
        report.count("rejected events", usize::from(status.rejection.is_some()));
    }
    for problem in statuses::unsettled(stored.iter().map(|event| event.id), &found) {
        report.problem("outlier or rejected status cannot be told", problem);
    }
    Ok(())
}

/// Sort a room's state collection into roots, pointers, counts and tree nodes.
fn check_state(
    report: &mut StateReport,
    namespace: &str,
    records: &BTreeMap<NodeId, Vec<u8>>,
    index: &BTreeMap<i64, Vec<u8>>,
) {
    let mut handled: HashSet<NodeId> = HashSet::new();
    let mut roots: HashSet<[u8; 32]> = HashSet::new();
    for (node, bytes) in records {
        if !bytes.starts_with(b"MTHR") {
            continue;
        }
        let Ok((_, _, root)) = parse_old_root(bytes) else {
            continue;
        };
        if old_state_group_root_node_id(namespace, &root) != *node {
            continue;
        }
        handled.insert(*node);
        roots.insert(root);
        report.count("state roots", 1);
        let count = old_state_group_refcount_node_id(namespace, &root);
        if records.get(&count).is_some_and(|value| value.len() == 8) {
            handled.insert(count);
            report.count("state root counts", 1);
        }
    }
    for group in index.keys() {
        let node = old_root_node_id(namespace, *group);
        let Some(value) = records.get(&node) else {
            continue;
        };
        if <[u8; 32]>::try_from(value.as_slice()).is_ok_and(|root| roots.contains(&root)) {
            handled.insert(node);
            report.count("state group pointers", 1);
        }
    }
    for (node, bytes) in records {
        if handled.contains(node) {
            continue;
        }
        if bytes.starts_with(b"MTHN") {
            report.count("state tree nodes", 1);
        } else {
            report.unknown("state record not understood", node, bytes);
        }
    }
}

/// Account for every record in the state and server-info pools of `store`.
///
/// # Errors
/// Fails if the store cannot be read.
#[cfg(test)]
pub(crate) fn check_state_side(
    store: &Path,
    server_name: &str,
    namespace: &str,
) -> anyhow::Result<StateReport> {
    check_state_side_with_options(store, server_name, namespace, false)
}

#[allow(clippy::too_many_lines)]
pub(crate) fn check_state_side_with_options(
    store: &Path,
    server_name: &str,
    namespace: &str,
    allow_missing_source_ledger: bool,
) -> anyhow::Result<StateReport> {
    let mut steps = Steps::start();
    let events = read_events(store, namespace, allow_missing_source_ledger)?;
    steps.done("read the events and work out their ids");
    let state = scan_pool_with_options(store, ShardType::State, allow_missing_source_ledger)?;
    let index = read_old_room_index(store, namespace)?;
    steps.done("read the state pool and room index");
    let mut report = StateReport::default();

    for (collection, records) in
        scan_pool_with_options(store, ShardType::ServerInfo, allow_missing_source_ledger)?
    {
        for (node, bytes) in &records {
            report.problem(
                "server-info record has no mapping",
                format!(
                    "collection {} record {} ({} bytes)",
                    hex::encode(collection),
                    hex::encode(node),
                    bytes.len()
                ),
            );
        }
    }

    let mut rooms: BTreeSet<String> = events.iter().map(|event| event.room_id.clone()).collect();
    for (collection, records) in &state {
        for (node, bytes) in records {
            if !bytes.starts_with(b"MTHR") {
                continue;
            }
            match parse_old_root(bytes) {
                Ok((prefix, room, _)) if state_collection(&prefix) == *collection => {
                    rooms.insert(room);
                }
                _ => report.unknown("state root is damaged or misplaced", node, bytes),
            }
        }
    }
    steps.done("check where the state roots are stored");
    let mut known: HashMap<[u8; 16], ([u8; 4], &str)> = HashMap::new();
    for room in &rooms {
        let prefix = old_room_prefix(room);
        known.insert(state_collection(&prefix), (MEMBER_NAMESPACE_STAT, room));
        for member in [MEMBER_NAMESPACE_AUTH, MEMBER_NAMESPACE_PREV] {
            known.insert(member_collection(member, room), (member, room));
        }
    }
    let stored: HashSet<&str> = events.iter().map(|event| event.id.as_str()).collect();
    let known_ids: HashSet<[u8; 16]> = known.keys().copied().collect();
    let leftovers = find_leftovers(namespace, &state, &index, &known_ids, &stored);
    report.count("purged events still named by edges", leftovers.events.len());
    report.count(
        "state groups of deleted rooms",
        leftovers.state_groups.len(),
    );
    let prefixes: HashSet<Vec<u8>> = rooms
        .iter()
        .map(|room| old_room_prefix(room).to_vec())
        .collect();
    report.count("room index entries", index.len());
    for (group, prefix) in &index {
        if !prefixes.contains(prefix) && !leftovers.state_groups.contains(group) {
            report.problem(
                "room index entry names no known room",
                format!("state group {group}"),
            );
        }
    }

    let mut groups: BTreeSet<i64> = index.keys().copied().collect();
    let empty = BTreeMap::new();
    let flat = flat_kv_collection();
    check_flat(
        &mut report,
        namespace,
        state.get(&flat).unwrap_or(&empty),
        &events,
        &mut groups,
    );

    steps.done("check state group mappings and redactions");
    check_statuses(&mut report, namespace, server_name, &state, &events)?;
    steps.done("work out the outliers and rejected events");
    let locator_collections = locator_collections();
    let named = events.iter().flat_map(|event| {
        std::iter::once(&event.id)
            .chain(&event.prev)
            .map(|id| (event.room_id.as_str(), id.as_str()))
    });
    let buckets = state
        .iter()
        .filter(|(collection, _)| locator_collections.contains(*collection));
    let (matching, problems) = check_edge_locators(namespace, buckets, named, &leftovers);
    report.count("edge locators", matching);
    for problem in problems {
        report.problem("edge locators cannot be verified", problem);
    }
    steps.done("check edge locators");
    for (collection, records) in &state {
        if *collection == flat
            || locator_collections.contains(collection)
            || leftovers.collections.contains(collection)
        {
            continue;
        }
        match known.get(collection) {
            Some(&(MEMBER_NAMESPACE_STAT, _)) => {
                check_state(&mut report, namespace, records, &index);
            }
            Some(&(MEMBER_NAMESPACE_AUTH, room)) => {
                report.count("auth edge records", records.len());
                let auth_of: Vec<(&str, Option<&[String]>)> = events
                    .iter()
                    .filter(|event| event.room_id == room)
                    .map(|event| (event.id.as_str(), event.auth.as_deref()))
                    .collect();
                if let Err(error) = check_auth_collection(collection, records, room, &auth_of) {
                    report.problem("auth edges cannot be verified", format!("{error:#}"));
                }
            }
            Some(&(_, room)) => {
                let bodies: HashMap<&str, &[String]> = events
                    .iter()
                    .filter(|event| event.room_id == room)
                    .map(|event| (event.id.as_str(), event.prev.as_slice()))
                    .collect();
                let prev = check_prev_collection(namespace, records, &bodies);
                report.count("previous-event records matching", prev.matching);
                report.count("events with no previous-event record", prev.missing);
                report.count("previous-event child lists", prev.child_lists);
                for problem in prev.problems {
                    report.problem("previous events cannot be verified", problem);
                }
            }
            None if *collection == namespace_digest(namespace) => {
                report.count("old auth-chain link records", records.len());
            }
            None => report.problem(
                "state collection not understood",
                format!("{}: {} record(s)", hex::encode(collection), records.len()),
            ),
        }
    }
    steps.done("check state trees, auth edges and previous-event edges");
    Ok(report)
}

/// Print what [`check_state_side_with_options`] finds.
///
/// # Errors
/// Fails if the store cannot be read or a record has no verified mapping.
pub(crate) fn cmd_check_with_options(
    root: &Path,
    server_name: &str,
    namespace: &str,
    allow_missing_source_ledger: bool,
) -> anyhow::Result<()> {
    println!("\nState and server-info pools");
    let report =
        check_state_side_with_options(root, server_name, namespace, allow_missing_source_ledger)?;
    report.print();
    let problems: usize = report.problems.values().map(Vec::len).sum();
    if problems > 0 {
        anyhow::bail!("{problems} problem(s) in the state and server-info pools");
    }
    println!("Every state-side record has a mapping. The store was not changed.");
    Ok(())
}
