//! The previous-event records the live server keeps in each room's `PREV`
//! collection.
//!
//! The converted store holds these edges as adjacency rows built from the event
//! bodies, so the old records are compared with the bodies rather than copied.

use std::collections::{BTreeMap, BTreeSet, HashMap};

use base64::engine::general_purpose::{STANDARD_NO_PAD, URL_SAFE_NO_PAD};
use base64::Engine as _;
use mtxdb::{NodeId, MEMBER_NAMESPACE_PREV};

use super::blake3_format::{old_event_node_id, old_node_id};
use super::blake3_migrate::{member_collection, target_locator_collection};
use super::leftovers::{purged_events, Leftovers};

/// What a room's `PREV` collection holds, against the room's event bodies.
#[derive(Debug, Default)]
pub(crate) struct PrevReport {
    /// Events whose stored previous events equal their body's.
    pub(crate) matching: usize,
    /// Events whose body names previous events that no record repeats. The body
    /// has them, so converting loses nothing.
    pub(crate) missing: usize,
    /// Child lists, which repeat the records above in the other direction.
    pub(crate) child_lists: usize,
    /// Records that are not understood or do not say what the bodies say.
    pub(crate) problems: Vec<String>,
}

fn take<'a>(bytes: &mut &'a [u8], count: usize) -> Option<&'a [u8]> {
    let (head, tail) = bytes.split_at_checked(count)?;
    *bytes = tail;
    Some(head)
}

/// One event id: a tag, then a 32-byte hash or a length and the id itself.
fn decode_identity(bytes: &mut &[u8]) -> Option<String> {
    match take(bytes, 1)?[0] {
        0 => Some(format!("${}", STANDARD_NO_PAD.encode(take(bytes, 32)?))),
        1 => Some(format!("${}", URL_SAFE_NO_PAD.encode(take(bytes, 32)?))),
        2 => {
            let len = u16::from_be_bytes(take(bytes, 2)?.try_into().ok()?);
            String::from_utf8(take(bytes, usize::from(len))?.to_vec()).ok()
        }
        _ => None,
    }
}

/// An event and its previous events, each with its `is_state` flag.
pub(crate) fn decode_backward(mut bytes: &[u8]) -> Option<(String, Vec<(String, bool)>)> {
    let bytes = &mut bytes;
    if take(bytes, 1)?[0] != 1 {
        return None;
    }
    let event_id = decode_identity(bytes)?;
    let count = u16::from_be_bytes(take(bytes, 2)?.try_into().ok()?);
    let edges = (0..count)
        .map(|_| {
            let is_state = take(bytes, 1)?[0] != 0;
            Some((decode_identity(bytes)?, is_state))
        })
        .collect::<Option<Vec<_>>>()?;
    bytes.is_empty().then_some((event_id, edges))
}

/// The events that name one event as a previous event.
pub(crate) fn decode_forward(mut bytes: &[u8]) -> Option<Vec<String>> {
    let bytes = &mut bytes;
    if take(bytes, 1)?[0] != 1 {
        return None;
    }
    let count = u32::from_be_bytes(take(bytes, 4)?.try_into().ok()?);
    let children = (0..count)
        .map(|_| decode_identity(bytes))
        .collect::<Option<Vec<_>>>()?;
    bytes.is_empty().then_some(children)
}

pub(crate) fn backward_node_id(namespace: &str, event_id: &str) -> NodeId {
    old_node_id(b"event_edges:backward:", namespace, event_id)
}

pub(crate) fn forward_node_id(namespace: &str, event_id: &str) -> NodeId {
    old_node_id(b"event_edges:forward:", namespace, event_id)
}

/// Compare a `PREV` collection with the previous events named in the bodies of
/// the room's stored events.
pub(crate) fn check_prev_collection(
    namespace: &str,
    records: &BTreeMap<NodeId, Vec<u8>>,
    bodies: &HashMap<&str, &[String]>,
) -> PrevReport {
    let mut report = PrevReport::default();
    let mut children: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();
    let mut rest = Vec::new();
    let mut recorded: BTreeSet<String> = BTreeSet::new();
    for (node, bytes) in records {
        let Some((event_id, edges)) = decode_backward(bytes)
            .filter(|(event_id, _)| backward_node_id(namespace, event_id) == *node)
        else {
            rest.push((node, bytes));
            continue;
        };
        if edges.iter().any(|(_, is_state)| *is_state) {
            report
                .problems
                .push(format!("{event_id}: a previous event is marked as state"));
        }
        let stored: BTreeSet<&str> = edges.iter().map(|(id, _)| id.as_str()).collect();
        match bodies.get(event_id.as_str()) {
            None => report
                .problems
                .push(format!("{event_id}: has edges but no stored event")),
            Some(body) if stored == body.iter().map(String::as_str).collect() => {
                report.matching = report.matching.saturating_add(1);
            }
            Some(_) => report.problems.push(format!(
                "{event_id}: stored previous events differ from its body"
            )),
        }
        recorded.insert(event_id.clone());
        for (previous, _) in edges {
            children
                .entry(previous)
                .or_default()
                .insert(event_id.clone());
        }
    }
    report.missing = bodies
        .iter()
        .filter(|(event_id, body)| !body.is_empty() && !recorded.contains(**event_id))
        .count();
    let purged = purged_events(namespace, records, |id| bodies.contains_key(id));
    let parents: HashMap<NodeId, &String> = children
        .keys()
        .map(|id| (forward_node_id(namespace, id), id))
        .collect();
    for (node, bytes) in rest {
        let Some(listed) = decode_forward(bytes) else {
            report.problems.push(format!(
                "record {} ({} bytes) is not an edge record",
                hex::encode(node),
                bytes.len()
            ));
            continue;
        };
        report.child_lists = report.child_lists.saturating_add(1);
        let listed: BTreeSet<String> = listed
            .into_iter()
            .filter(|id| !purged.contains(id))
            .collect();
        match parents.get(node) {
            Some(parent) if children[*parent] == listed => {}
            Some(parent) => report.problems.push(format!(
                "{parent}: its child list and the events naming it disagree"
            )),
            None if listed.is_empty() => {}
            None => report.problems.push(format!(
                "child list {} names {} event(s) that do not name its event",
                hex::encode(node),
                listed.len()
            )),
        }
    }
    report
}

/// Check the locators that edge writes published in the State pool: one for each
/// event with previous events and one for each previous event it names, holding
/// the room's `PREV` collection. `named` yields those events with their rooms,
/// and `leftovers` holds the purged events and deleted rooms whose locators are
/// still there.
///
/// Returns how many locators are right, and what is wrong with the others.
pub(crate) fn check_edge_locators<'a>(
    namespace: &str,
    buckets: impl Iterator<Item = (&'a [u8; 16], &'a BTreeMap<NodeId, Vec<u8>>)>,
    named: impl Iterator<Item = (&'a str, &'a str)>,
    leftovers: &Leftovers,
) -> (usize, Vec<String>) {
    let mut room_collections: HashMap<&str, [u8; 16]> = HashMap::new();
    let mut expected: HashMap<NodeId, Vec<[u8; 16]>> = HashMap::new();
    for (room, event_id) in &leftovers.events {
        expected
            .entry(old_event_node_id(namespace, event_id))
            .or_default()
            .push(*room);
    }
    for (room_id, event_id) in named {
        let room = *room_collections
            .entry(room_id)
            .or_insert_with(|| member_collection(MEMBER_NAMESPACE_PREV, room_id));
        let rooms = expected
            .entry(old_event_node_id(namespace, event_id))
            .or_default();
        if !rooms.contains(&room) {
            rooms.push(room);
        }
    }
    let mut matching = 0_usize;
    let mut problems = Vec::new();
    for (collection, records) in buckets {
        for (node, value) in records {
            let label = hex::encode(node);
            if target_locator_collection(node) != *collection {
                problems.push(format!("edge locator {label} is in the wrong collection"));
            } else if let Some(rooms) = expected.get(node) {
                if rooms.iter().any(|room| room.as_slice() == value.as_slice()) {
                    matching = matching.saturating_add(1);
                } else {
                    problems.push(format!("edge locator {label} names the wrong room"));
                }
            } else if <[u8; 16]>::try_from(value.as_slice())
                .is_ok_and(|room| leftovers.collections.contains(&room))
            {
                matching = matching.saturating_add(1);
            } else {
                problems.push(format!("edge locator {label} is for an unknown event"));
            }
        }
    }
    (matching, problems)
}
