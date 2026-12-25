//! What a purge on the live server leaves behind.
//!
//! It deletes an event and the event's own edge record, but not the event's
//! mention in its previous events' child lists, nor its edge locator. Deleting a
//! room also leaves the room's auth edges, its room index entries and the tree
//! nodes of its state, whose roots are gone.
//!
//! None of it is converted, and how much was left out is printed. It is told apart
//! from damage by the event's own edge record, which a purge deletes from this
//! pool, and by its locator, which it deletes from the event pool. An event that
//! lost only its body still has both.

use std::collections::{BTreeMap, BTreeSet, HashSet};

use mtxdb::NodeId;

use super::blake3_migrate::{read_auth_collection, state_collection};
use super::old_edges::{backward_node_id, decode_backward, decode_forward};

type Records = BTreeMap<NodeId, Vec<u8>>;

/// The records left behind by purges.
#[derive(Debug, Default)]
pub(crate) struct Leftovers {
    /// Purged events that child lists still name, each with the `PREV`
    /// collection of its room.
    pub(crate) events: BTreeSet<([u8; 16], String)>,
    /// `PREV`, `AUTH` and `STAT` collections of deleted rooms.
    pub(crate) collections: BTreeSet<[u8; 16]>,
    /// State groups in the room index whose room was deleted.
    pub(crate) state_groups: BTreeSet<i64>,
}

/// Purged events that a `PREV` collection still names.
pub(crate) fn purged_events(
    namespace: &str,
    records: &Records,
    is_stored: impl Fn(&str) -> bool,
) -> BTreeSet<String> {
    records
        .values()
        .filter(|bytes| decode_backward(bytes).is_none())
        .filter_map(|bytes| decode_forward(bytes))
        .flatten()
        .filter(|id| !is_stored(id) && !records.contains_key(&backward_node_id(namespace, id)))
        .collect()
}

/// Whether this is the `PREV` collection of a deleted room: child lists only,
/// which name only purged events.
fn is_deleted_prev(records: &Records, purged: &BTreeSet<String>) -> bool {
    !purged.is_empty()
        && records.values().all(|bytes| {
            decode_backward(bytes).is_none()
                && decode_forward(bytes)
                    .is_some_and(|children| children.iter().all(|id| purged.contains(id)))
        })
}

/// Find what purges left in the state pool and the room index.
///
/// `known` holds the collections of rooms that still have events or state.
pub(crate) fn find_leftovers(
    namespace: &str,
    state: &BTreeMap<[u8; 16], Records>,
    index: &BTreeMap<i64, Vec<u8>>,
    known: &HashSet<[u8; 16]>,
    stored: &HashSet<&str>,
) -> Leftovers {
    let mut found = Leftovers::default();
    for (collection, records) in state {
        let purged = purged_events(namespace, records, |id| stored.contains(id));
        let deleted = !known.contains(collection)
            && (is_deleted_prev(records, &purged)
                || records.values().all(|bytes| bytes.starts_with(b"MTHN"))
                || read_auth_collection(collection, records, "a deleted room")
                    .is_ok_and(|auth| auth.keys().all(|id| !stored.contains(id))));
        if deleted {
            found.collections.insert(*collection);
        }
        if deleted || known.contains(collection) {
            found
                .events
                .extend(purged.into_iter().map(|id| (*collection, id)));
        }
    }
    found.state_groups = index
        .iter()
        .filter(|(_, prefix)| {
            let room = state_collection(prefix);
            !known.contains(&room)
                && (!state.contains_key(&room) || found.collections.contains(&room))
        })
        .map(|(group, _)| *group)
        .collect();
    found
}
