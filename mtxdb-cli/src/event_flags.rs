//! Status flags read from the stored events themselves.
//!
//! An event's outlier, rejected and soft-failed flags are stored with it, so
//! every room can be listed from the event pool alone, without an index that
//! would have to be kept up to date.

use std::collections::HashMap;

use anyhow::Context as _;
use mtxdb::event_record::decode_event_record;
use mtxdb::interop::{room_event_collection_id, Verdict};
use mtxdb::storage::{NodeId, StorageEngine as _};
use mtxdb::{decode_verdict, event_record_id, event_verdict_collection_id, PackfileStorage};
use rezzy::json::Value as OwnedValue;

/// The events stored for one room, sorted by event id.
pub(crate) struct RoomStatuses {
    pub(crate) room_id: String,
    pub(crate) events: Vec<(String, Verdict)>,
    /// Records in the room's collection that hold no readable event.
    pub(crate) unreadable: usize,
}

/// One event before its id and room are known.
struct RawEvent {
    node: NodeId,
    /// Absent when the record does not carry it.
    event_id: Option<String>,
    status: Verdict,
    body: OwnedValue,
}

/// Read the status of every event of `room`, or of every room, sorted by room.
pub(crate) fn read_statuses(
    store: &PackfileStorage,
    room: Option<&str>,
) -> anyhow::Result<Vec<RoomStatuses>> {
    let collections = room.map_or_else(
        || store.collection_ids(),
        |room| vec![room_event_collection_id(room.as_bytes())],
    );
    let mut rooms = Vec::new();
    for (collection, scan) in store.scan_collections(&collections)? {
        let mut found = CollectionEvents::default();
        for item in scan {
            let (node, data) = item.context("reading an event record")?;
            if node != mtxdb::COLLECTION_METADATA_RECORD_ID {
                found.add(store, node, &data.bytes)?;
            }
        }
        // Other collections of the pool hold no event of the room they are
        // named after.
        rooms.extend(found.into_room(&collection));
    }
    rooms.sort_unstable_by(|left, right| left.room_id.cmp(&right.room_id));
    Ok(rooms)
}

#[derive(Default)]
struct CollectionEvents {
    events: Vec<RawEvent>,
    unreadable: usize,
}

impl CollectionEvents {
    fn add(&mut self, store: &PackfileStorage, node: NodeId, bytes: &[u8]) -> anyhow::Result<()> {
        let event = if let Ok(record) = decode_event_record(bytes) {
            OwnedValue::parse_bytes(&record.body)
                .ok()
                .map(|body| RawEvent {
                    node,
                    event_id: Some(String::from_utf8_lossy(&record.event_id).into_owned()),
                    status: record.status,
                    body,
                })
        } else if let Ok(body @ OwnedValue::Object(_)) = OwnedValue::parse_bytes(bytes) {
            // `mtxdb import` keeps the status in a record beside the event.
            let status = store
                .get(&event_verdict_collection_id(&node), &node)?
                .map(|data| decode_verdict(&data.bytes).map(|(_, status)| status))
                .transpose()?
                .unwrap_or_default();
            let event_id = body.get("event_id").and_then(OwnedValue::as_str);
            Some(RawEvent {
                node,
                event_id: event_id.map(str::to_owned),
                status,
                body,
            })
        } else {
            None
        };
        match event {
            Some(event) => self.events.push(event),
            None => self.unreadable = self.unreadable.saturating_add(1),
        }
        Ok(())
    }

    /// The room these events belong to, or `None` if `collection` is not the
    /// event collection of the room its records name.
    fn into_room(self, collection: &[u8; 16]) -> Option<RoomStatuses> {
        let version = self.events.iter().find_map(|event| {
            (event.body.get("type").and_then(OwnedValue::as_str) == Some("m.room.create"))
                .then(|| event.body.get("content")?.get("room_version")?.as_str())
                .flatten()
                .map(str::to_owned)
        });
        let mut room_id = None;
        let mut statuses = HashMap::with_capacity(self.events.len());
        for event in self.events {
            let id = event
                .event_id
                .or_else(|| {
                    let hash = rezzy::reference_hash(&event.body, version.as_deref()?).ok()?;
                    Some(format!("${hash}"))
                })
                .filter(|id| event_record_id(id.as_bytes()) == event.node)
                .unwrap_or_else(|| format!("<record {}>", hex::encode(event.node)));
            if room_id.is_none() {
                room_id = room_of(&event.body, &id)
                    .filter(|room| room_event_collection_id(room.as_bytes()) == *collection);
            }
            statuses.insert(id, event.status);
        }
        let mut events: Vec<_> = statuses.into_iter().collect();
        events.sort_unstable_by(|left, right| left.0.cmp(&right.0));
        Some(RoomStatuses {
            room_id: room_id?,
            events,
            unreadable: self.unreadable,
        })
    }
}

/// The room an event names. From room version 12 a create event names none:
/// the room is named after the event.
fn room_of(body: &OwnedValue, event_id: &str) -> Option<String> {
    if let Some(room) = body.get("room_id").and_then(OwnedValue::as_str) {
        return Some(room.to_owned());
    }
    (body.get("type").and_then(OwnedValue::as_str) == Some("m.room.create"))
        .then(|| event_id.strip_prefix('$').map(|hash| format!("!{hash}")))
        .flatten()
}
