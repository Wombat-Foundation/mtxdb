//! Work out which events of the old store are outliers and which were rejected.
//!
//! The live server keeps both only in SQL, but the store shows them:
//!
//! - Every event is saved with its state group unless it is an outlier. A purge
//!   takes the state group from the events it keeps, and makes them outliers.
//! - A rejected event gets the state before it, so a state event is missing from
//!   its own state group exactly when it was rejected.
//! - Other events do not change the state, so the auth rules the server applied
//!   are applied again: against the auth events, then against the state.
//!
//! An event none of this settles is an error that names it, never a guess.

use std::collections::{BTreeMap, HashMap, HashSet};

use anyhow::anyhow;
use mtxdb::{NodeId, MEMBER_NAMESPACE_PREV};
use rezzy::auth::auth_types_for_event_ref;
use rezzy::hamt::{PersistedHamtReader, PersistedInternalNode, StructuralHash};
use rezzy::json::{Object, Value};
use rezzy::{LeanEvent, StateResVersion};

use super::blake3_migrate::{
    flat_kv_collection, member_collection, namespace_digest, old_root_node_id,
    old_state_group_root_node_id, sha_node, state_collection,
};
use super::leftovers::purged_events;
use super::old_room_prefix;
use crate::export_import::{judge_event_auth, lean_redacted_events, EventAuthOutcome};
use crate::interchange::RoomEvent;

type Records = BTreeMap<NodeId, Vec<u8>>;
type NodeLoader<'a> = Box<dyn FnMut(&StructuralHash) -> Result<Option<Vec<u8>>, String> + 'a>;

/// The server's numbers for why it rejected an event.
const AUTH_ERROR: u8 = 1;
const OVERSIZED_EVENT: u8 = 2;

/// The longest an event's ids and types may be, in bytes.
const MAX_FIELD_BYTES: usize = 255;

/// An event of the old store.
pub(crate) struct StoredEvent<'a> {
    pub(crate) id: &'a str,
    pub(crate) room_id: &'a str,
    pub(crate) format_version: i32,
    pub(crate) body: &'a Value,
    pub(crate) metadata: Option<&'a Value>,
    /// `None` for a state DAG event whose auth events were never calculated.
    pub(crate) auth: Option<&'a [String]>,
}

impl StoredEvent<'_> {
    fn text(&self, field: &str) -> &str {
        self.body
            .get(field)
            .and_then(Value::as_str)
            .unwrap_or_default()
    }

    fn state_key(&self) -> Option<&str> {
        self.body.get("state_key").and_then(Value::as_str)
    }

    fn is_state_dag(&self) -> bool {
        self.format_version == crate::auth_check::MSC4242_FORMAT_VERSION
    }

    /// Whether the server noted which client request created the event. Such
    /// notes are not sent to other servers.
    fn was_sent_by_client(&self) -> bool {
        let notes = ["token_id", "txn_id", "device_id", "delay_id"];
        self.metadata
            .is_some_and(|metadata| notes.iter().any(|name| metadata.get(name).is_some()))
    }

    fn has_flag(&self, name: &str) -> bool {
        self.metadata
            .is_some_and(|metadata| matches!(metadata.get(name), Some(Value::Bool(true))))
    }

    /// The server keeps an event with a field that is too long, as rejected.
    fn is_oversized(&self) -> bool {
        ["sender", "type", "state_key", "room_id"]
            .iter()
            .map(|field| self.text(field))
            .chain([self.id])
            .any(|value| value.len() > MAX_FIELD_BYTES)
    }
}

/// What the live server's SQL says about an event.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub(crate) struct Status {
    pub(crate) outlier: bool,
    /// The server's number for the reason.
    pub(crate) rejection: Option<u8>,
}

/// Work out the status of every event, in order. An error says why an event's
/// status is not known.
///
/// # Errors
/// Fails if a state tree cannot be read.
pub(crate) fn work_out(
    namespace: &str,
    server_name: &str,
    state: &BTreeMap<[u8; 16], Records>,
    events: &[StoredEvent<'_>],
) -> anyhow::Result<Vec<Result<Status, String>>> {
    let empty = Records::new();
    let flat = state.get(&flat_kv_collection()).unwrap_or(&empty);
    let namespace_hex = hex::encode(namespace_digest(namespace));
    let mut rooms: BTreeMap<&str, Vec<usize>> = BTreeMap::new();
    for (index, event) in events.iter().enumerate() {
        rooms.entry(event.room_id).or_default().push(index);
    }
    let mut found: Vec<Option<Result<Status, String>>> = events.iter().map(|_| None).collect();
    for (room_id, indexes) in rooms {
        let room_events: Vec<&StoredEvent<'_>> =
            indexes.iter().map(|&index| &events[index]).collect();
        let groups: Vec<Option<i64>> = room_events
            .iter()
            .map(|event| {
                let key = format!("event_to_state_group:{namespace_hex}:{}", event.id);
                flat.get(&sha_node(&[key.as_bytes()]))
                    .and_then(|value| <[u8; 8]>::try_from(value.as_slice()).ok())
                    .map(i64::from_be_bytes)
            })
            .collect();
        let records = state
            .get(&state_collection(&old_room_prefix(room_id)))
            .unwrap_or(&empty);
        let edges = state
            .get(&member_collection(MEMBER_NAMESPACE_PREV, room_id))
            .unwrap_or(&empty);
        let stored: HashSet<&str> = room_events.iter().map(|event| event.id).collect();
        let was_purged = !purged_events(namespace, edges, |id| stored.contains(id)).is_empty();
        let room = Room {
            namespace,
            server_name,
            events: &room_events,
            groups: &groups,
            state: records,
            // Only needed to tell apart the state events a purge kept.
            in_state: if was_purged {
                Some(state_event_ids(records)?)
            } else {
                None
            },
        };
        let statuses = room
            .statuses()
            .map_err(|error| anyhow!("room {room_id}: {error}"))?;
        for (index, status) in indexes.into_iter().zip(statuses) {
            found[index] = Some(status);
        }
    }
    Ok(found
        .into_iter()
        .map(|status| status.expect("every event is in a room"))
        .collect())
}

/// Every event that some state of the room contains.
fn state_event_ids(records: &Records) -> anyhow::Result<HashSet<String>> {
    let mut ids = HashSet::new();
    for bytes in records.values().filter(|bytes| bytes.starts_with(b"MTHN")) {
        let node = PersistedInternalNode::<String, String>::decode_v1_unverified(bytes)
            .map_err(|error| anyhow!("a state tree node cannot be read: {error}"))?;
        ids.extend(node.leaves.into_iter().map(|(_, event_id)| event_id));
    }
    Ok(ids)
}

/// The key of a state entry in the server's trees.
fn state_entry_key(event_type: &str, state_key: &str) -> String {
    format!(
        "[{},{}]",
        crate::cmd::json_string(event_type),
        crate::cmd::json_string(state_key)
    )
}

struct Room<'a> {
    namespace: &'a str,
    server_name: &'a str,
    events: &'a [&'a StoredEvent<'a>],
    /// The state group of each event.
    groups: &'a [Option<i64>],
    /// The room's old state collection.
    state: &'a Records,
    /// The events in any of the room's states, if history was purged.
    in_state: Option<HashSet<String>>,
}

/// The room's events in the form the auth rules take.
struct Judge {
    events: Vec<RoomEvent>,
    lean: Vec<Option<LeanEvent<String>>>,
    create: Option<usize>,
    room_version: String,
    rules: Option<StateResVersion>,
}

impl Judge {
    fn new(events: &[&StoredEvent<'_>], room_id: &str) -> Result<Self, String> {
        let mut converted = Vec::with_capacity(events.len());
        for event in events {
            let mut body = event.body.clone();
            if let Value::Object(fields) = &mut body {
                fields.insert("event_id".to_owned(), Value::String(event.id.to_owned()));
            }
            let mut room_event = RoomEvent::from_pdu(&body, room_id)
                .ok_or_else(|| format!("the references of {} are malformed", event.id))?;
            if event.is_state_dag() {
                let auth = event.auth.unwrap_or_default().iter();
                room_event.auth_events = Value::Array(auth.cloned().map(Value::String).collect());
            }
            converted.push(room_event);
        }
        let as_stored: Vec<_> = converted.iter().map(|_| None).collect();
        let lean = lean_redacted_events(&converted, &as_stored, room_id);
        let create = events.iter().position(|event| {
            event.text("type") == "m.room.create" && event.state_key() == Some("")
        });
        let room_version = create
            .and_then(|create| events[create].body.get("content")?.get("room_version"))
            .and_then(Value::as_str)
            .unwrap_or("1")
            .to_owned();
        Ok(Self {
            events: converted,
            lean,
            rules: create.and_then(|_| StateResVersion::from_room_version(&room_version)),
            create,
            room_version,
        })
    }

    /// Whether the auth rules allow an event, or `None` if that is not known.
    fn allows(
        &self,
        position: usize,
        index: &HashMap<&[u8], usize>,
        state: Option<&crate::export_import::AuthEntries>,
    ) -> Result<Option<bool>, String> {
        let Some(rules) = self.rules else {
            return Ok(None);
        };
        judge_event_auth(
            &self.events[position],
            self.lean[position].as_ref(),
            index,
            &self.lean,
            self.create.and_then(|create| self.lean[create].as_ref()),
            rules,
            state,
        )
        .map(|outcome| match outcome {
            EventAuthOutcome::Passed => Some(true),
            EventAuthOutcome::Refused { .. } => Some(false),
            EventAuthOutcome::Unchecked => None,
        })
        .map_err(|error| error.to_string())
    }
}

impl Room<'_> {
    /// The root of a state group's tree.
    fn root(&self, group: i64) -> Option<StructuralHash> {
        let pointer = self.state.get(&old_root_node_id(self.namespace, group))?;
        let id = <[u8; 32]>::try_from(pointer.as_slice()).ok()?;
        let record = self
            .state
            .get(&old_state_group_root_node_id(self.namespace, &id))?;
        Some(mtxdb::state_hamt::decode_state_hamt_root(record)?.root_hash)
    }

    fn statuses(&self) -> Result<Vec<Result<Status, String>>, String> {
        let Some(first) = self.events.first() else {
            return Ok(Vec::new());
        };
        let judge = Judge::new(self.events, first.room_id)?;
        let index: HashMap<&[u8], usize> = self
            .events
            .iter()
            .enumerate()
            .map(|(position, event)| (event.id.as_bytes(), position))
            .collect();
        let load: NodeLoader<'_> =
            Box::new(|hash| Ok(self.state.get(&mtxdb::state_hamt_node_id(hash)).cloned()));
        // The server hashes its tree nodes under the plain room id.
        let mut trees: PersistedHamtReader<'_, String, String, String, _> =
            PersistedHamtReader::new(first.room_id.as_bytes(), load);
        let mut state_of = |root: StructuralHash, event_type: &str, state_key: &str| {
            trees
                .get(root, &state_entry_key(event_type, state_key))
                .map_err(|error| format!("a state tree cannot be read: {error}"))
        };

        let mut statuses = Vec::with_capacity(self.events.len());
        for (position, event) in self.events.iter().enumerate() {
            statuses.push(match self.groups[position] {
                None => self.without_state(event, judge.allows(position, &index, None)?),
                Some(group) => match self.root(group) {
                    None => Err(format!("its state group {group} is not in the store")),
                    Some(root) => {
                        Self::with_state(event, root, &mut state_of, &judge, position, &index)?
                    }
                },
            });
        }
        self.reject_dependents(&mut statuses);
        Ok(statuses)
    }

    /// An event with no state group is an outlier. It was checked against its
    /// auth events only, except an invite or the like from outside the room,
    /// whose auth events the server does not have.
    fn without_state(
        &self,
        event: &StoredEvent<'_>,
        allowed: Option<bool>,
    ) -> Result<Status, String> {
        let status = |rejection| {
            Ok(Status {
                outlier: true,
                rejection,
            })
        };
        if event.has_flag("out_of_band_membership") {
            return status(None);
        }
        if event.is_oversized() {
            return status(Some(OVERSIZED_EVENT));
        }
        if event.auth.is_none() || allowed == Some(false) {
            return status(Some(AUTH_ERROR));
        }
        if allowed.is_none() {
            return Err("it has no state group, and its auth events are not all stored".to_owned());
        }
        // It may have been refused by a state it no longer has.
        if let Some(in_state) = &self.in_state {
            let is_local = event
                .text("sender")
                .split_once(':')
                .is_some_and(|(_, server)| server == self.server_name);
            // This server only saves an event it creates if the event is allowed.
            // An own event it got back from another server has no such mark.
            let was_created_here = is_local && event.was_sent_by_client();
            if !was_created_here && !in_state.contains(event.id) {
                return Err(
                    "history was purged from its room, and no state left there shows whether it was accepted"
                        .to_owned(),
                );
            }
        }
        status(None)
    }

    fn with_state(
        event: &StoredEvent<'_>,
        root: StructuralHash,
        state_of: &mut impl FnMut(StructuralHash, &str, &str) -> Result<Option<String>, String>,
        judge: &Judge,
        position: usize,
        index: &HashMap<&[u8], usize>,
    ) -> Result<Result<Status, String>, String> {
        let event_type = event.text("type");
        let outlier = event.has_flag("outlier") || event.has_flag("out_of_band_membership");
        let status = |rejection| Ok(Ok(Status { outlier, rejection }));
        let reason = if event.is_oversized() {
            OVERSIZED_EVENT
        } else {
            AUTH_ERROR
        };
        if event.is_state_dag() && !outlier {
            return Ok(Err(
                "it is a state DAG event, whose outliers have a state group too".to_owned(),
            ));
        }
        if let Some(state_key) = event.state_key() {
            let accepted = state_of(root, event_type, state_key)?.as_deref() == Some(event.id);
            return status((!accepted).then_some(reason));
        }
        if reason == OVERSIZED_EVENT || event.auth.is_none() {
            return status(Some(reason));
        }
        let no_content = Value::Object(Object::default());
        let mut entries = Vec::new();
        if let Some(rules) = judge.rules {
            for (event_type, state_key) in auth_types_for_event_ref(
                event_type,
                event.text("sender"),
                None,
                event.body.get("content").unwrap_or(&no_content),
                rules,
                &judge.room_version,
            ) {
                if let Some(id) = state_of(root, event_type, state_key)? {
                    entries.push((event_type.to_owned(), state_key.to_owned(), id));
                }
            }
        }
        match judge.allows(position, index, Some(&entries))? {
            Some(allowed) => status((!allowed).then_some(AUTH_ERROR)),
            None => Ok(Err(
                "the events that decide whether it was accepted are not all stored".to_owned(),
            )),
        }
    }

    /// An event that names a rejected auth event is rejected too. The state
    /// events with a state group are settled already.
    fn reject_dependents(&self, statuses: &mut [Result<Status, String>]) {
        let mut rejected: HashSet<&str> = HashSet::new();
        loop {
            let before = rejected.len();
            for (position, event) in self.events.iter().enumerate() {
                let Ok(status) = &mut statuses[position] else {
                    continue;
                };
                let is_settled = event.state_key().is_some() && self.groups[position].is_some()
                    || event.has_flag("out_of_band_membership");
                let depends = || {
                    let mut auth = event.auth.into_iter().flatten();
                    auth.any(|id| rejected.contains(id.as_str()))
                };
                if status.rejection.is_none() && !is_settled && depends() {
                    status.rejection = Some(AUTH_ERROR);
                }
                if status.rejection.is_some() {
                    rejected.insert(event.id);
                }
            }
            if rejected.len() == before {
                return;
            }
        }
    }
}

/// Say which events have no known status, for an error message.
pub(crate) fn unsettled<'a>(
    events: impl IntoIterator<Item = &'a str>,
    statuses: &[Result<Status, String>],
) -> Vec<String> {
    events
        .into_iter()
        .zip(statuses)
        .filter_map(|(id, status)| Some(format!("{id}: {}", status.as_ref().err()?)))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    const ROOM: &str = "!room:here.example";

    fn event<'a>(body: &'a Value, metadata: &'a Value, format_version: i32) -> StoredEvent<'a> {
        StoredEvent {
            id: "$event:here.example",
            room_id: ROOM,
            format_version,
            body,
            metadata: Some(metadata),
            auth: Some(&[]),
        }
    }

    fn parse(text: &str) -> Value {
        Value::parse_bytes(text.as_bytes()).unwrap()
    }

    /// A purge keeps this server's events but drops their state group. Without a
    /// sign that the event was created here, nothing shows it was accepted.
    #[test]
    fn a_purged_rooms_own_event_needs_a_sign_that_it_was_created_here() {
        let body = parse(r#"{"type":"m.room.message","sender":"@a:here.example","content":{}}"#);
        let state = Records::new();
        let room = Room {
            namespace: "here.example",
            server_name: "here.example",
            events: &[],
            groups: &[],
            state: &state,
            in_state: Some(HashSet::new()),
        };
        let (sent, returned) = (parse(r#"{"token_id":7}"#), parse("{}"));
        let accepted = Status {
            outlier: true,
            rejection: None,
        };
        assert_eq!(
            room.without_state(&event(&body, &sent, 1), Some(true)),
            Ok(accepted)
        );
        let unknown = room.without_state(&event(&body, &returned, 1), Some(true));
        assert!(unknown.unwrap_err().contains("history was purged"));
    }

    /// Outliers of a state DAG room have a state group, so having one does not
    /// show that an event is no outlier, whether or not it is a state event.
    #[test]
    fn state_dag_events_are_not_guessed() {
        let metadata = parse("{}");
        for key in ["", r#""state_key":"","#] {
            let body = parse(&format!(
                r#"{{"type":"m.x",{key}"sender":"@a:here.example","content":{{}}}}"#
            ));
            let dag = event(&body, &metadata, crate::auth_check::MSC4242_FORMAT_VERSION);
            let judge = Judge::new(&[], ROOM).unwrap();
            let mut state_of = |_: StructuralHash, _: &str, _: &str| Ok(None);
            let status =
                Room::with_state(&dag, [0; 32], &mut state_of, &judge, 0, &HashMap::new()).unwrap();
            assert!(status.unwrap_err().contains("state DAG"), "{key}");
        }
    }
}
