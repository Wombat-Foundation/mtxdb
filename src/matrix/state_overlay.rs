//! B+win immutable state-overlay records.
//!
//! A state-group snapshot whose [`StateRepresentation::Overlay`] names a base
//! `MTHR` root plus a chain of immutable payload records in the room's `STAT`
//! collection:
//!
//! - **delta** (`SOVD`): one commit's `(event_type, state_key) -> Option<event_id>`
//!   changes, including tombstones;
//! - **window** (`SOVW`): up to [`STATE_OVERLAY_WINDOW_SIZE`] delta ids sealed
//!   into one immutable record;
//! - **checkpoint** (`SOVC`): the cumulative overlay since the base root.
//!
//! A commit appends a delta. Every 16 deltas it seals a window, and once the
//! tail reaches [`STATE_OVERLAY_TAIL_LIMIT`] deltas the next commit writes a
//! cumulative checkpoint and clears the tail. Joins and rebases materialize a
//! merged checkpoint directly. Records are content-addressed in a dedicated
//! domain, so equal payloads deduplicate and no record is mutated.
//!
//! Reads fetch the snapshot's `STGP` record, resolve window records if any, and
//! fetch the checkpoint plus delta payloads in one batch. GC roots are the
//! snapshot references: base root, checkpoint, windows, and tail deltas, with
//! window records pointing at their sealed deltas.

#![allow(clippy::arithmetic_side_effects)]

use std::collections::BTreeMap;

use bytes::Bytes;

use crate::state_group::{
    state_group_collection_id, StateGroupId, StateGroupInstance, StateOverlayRef,
    StateRepresentation, STATE_OVERLAY_TAIL_LIMIT, STATE_OVERLAY_WINDOW_SIZE,
};
use crate::state_hamt::{hex, state_hamt_collection_id, StateHamtError};
use crate::storage::{DigestAlgorithm, NodeData, NodeId, StorageEngine, StorageError};
use crate::{Database, ShardType};

/// Magic prefix of an overlay delta record (`b"SOVD"`).
pub const STATE_OVERLAY_DELTA_MAGIC: [u8; 4] = *b"SOVD";
/// Magic prefix of an overlay cumulative checkpoint record (`b"SOVC"`).
pub const STATE_OVERLAY_CHECKPOINT_MAGIC: [u8; 4] = *b"SOVC";
/// Magic prefix of an overlay window record (`b"SOVW"`).
pub const STATE_OVERLAY_WINDOW_MAGIC: [u8; 4] = *b"SOVW";
/// Version byte of all overlay record formats.
pub const STATE_OVERLAY_RECORD_VERSION: u8 = 0x01;

/// One commit's state changes keyed by `(event_type, state_key)`.
///
/// `None` is a tombstone: it removes an entry inherited from the base or an
/// earlier delta. Keys absent from the map fall through to the base/earlier
/// state.
pub type StateOverlay = BTreeMap<(String, String), Option<String>>;

/// One encoded overlay payload record waiting for publication.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PreparedStateOverlay {
    /// The snapshot reference that names the newly written payload records.
    pub reference: StateOverlayRef,
    /// `(record id, encoded bytes)` pairs to store in the room's `STAT`
    /// collection.
    pub records: Vec<(NodeId, Vec<u8>)>,
}

fn overlay_record_id(magic: [u8; 4], bytes: &[u8]) -> NodeId {
    let mut hasher = DigestAlgorithm::Blake3.hasher();
    hasher.update(b"mtxdb/state-overlay/v1\0");
    hasher.update(&magic);
    hasher.update(&(bytes.len() as u64).to_be_bytes());
    hasher.update(bytes);
    let digest = hasher.finalize();
    let mut id = [0u8; 16];
    id.copy_from_slice(&digest[..16]);
    id
}

fn verify_record_id(
    expected: NodeId,
    magic: [u8; 4],
    bytes: &[u8],
    kind: &str,
    room_id: &str,
) -> Result<(), StateHamtError> {
    let actual = overlay_record_id(magic, bytes);
    if actual != expected {
        return Err(StateHamtError::InvalidRecord(format!(
            "{kind} {} content address mismatch: bytes hash to {} in room {room_id}",
            hex(&expected),
            hex(&actual)
        )));
    }
    Ok(())
}

fn write_str(out: &mut Vec<u8>, text: &str) {
    let len = u32::try_from(text.len()).expect("state overlay string length fits u32");
    out.extend_from_slice(&len.to_be_bytes());
    out.extend_from_slice(text.as_bytes());
}

fn encode_map_record(magic: [u8; 4], overlay: &StateOverlay) -> Vec<u8> {
    let mut out = Vec::with_capacity(9 + overlay.len() * 32);
    out.extend_from_slice(&magic);
    out.push(STATE_OVERLAY_RECORD_VERSION);
    let count = u32::try_from(overlay.len()).expect("state overlay entry count fits u32");
    out.extend_from_slice(&count.to_be_bytes());
    for ((event_type, state_key), value) in overlay {
        write_str(&mut out, event_type);
        write_str(&mut out, state_key);
        match value {
            None => out.push(0),
            Some(event_id) => {
                out.push(1);
                write_str(&mut out, event_id);
            }
        }
    }
    out
}

fn read_u32(bytes: &[u8], at: &mut usize) -> Result<u32, &'static str> {
    let slice = bytes
        .get(*at..*at + 4)
        .ok_or("truncated state-overlay record")?;
    *at += 4;
    Ok(u32::from_be_bytes(
        slice
            .try_into()
            .map_err(|_| "truncated state-overlay record")?,
    ))
}

fn read_str(bytes: &[u8], at: &mut usize) -> Result<String, &'static str> {
    let len = usize::try_from(read_u32(bytes, at)?).map_err(|_| "overlay string too long")?;
    let slice = bytes
        .get(*at..*at + len)
        .ok_or("truncated state-overlay string")?;
    *at += len;
    std::str::from_utf8(slice)
        .map(str::to_owned)
        .map_err(|_| "state-overlay string is not UTF-8")
}

fn decode_map_record(bytes: &[u8], magic: [u8; 4]) -> Result<StateOverlay, &'static str> {
    if bytes.get(..4) != Some(magic.as_slice()) {
        return Err("bad state-overlay record magic");
    }
    if bytes.get(4) != Some(&STATE_OVERLAY_RECORD_VERSION) {
        return Err("unsupported state-overlay record version");
    }
    let mut at = 5;
    let count = usize::try_from(read_u32(bytes, &mut at)?).map_err(|_| "overlay entry count")?;
    let mut overlay = StateOverlay::new();
    for _ in 0..count {
        let event_type = read_str(bytes, &mut at)?;
        let state_key = read_str(bytes, &mut at)?;
        let tag = *bytes.get(at).ok_or("truncated state-overlay value")?;
        at += 1;
        let value = match tag {
            0 => None,
            1 => Some(read_str(bytes, &mut at)?),
            _ => return Err("bad state-overlay value tag"),
        };
        overlay.insert((event_type, state_key), value);
    }
    if at != bytes.len() {
        return Err("state-overlay record length mismatch");
    }
    Ok(overlay)
}

/// Encode one commit's delta as a `SOVD\x01` record.
#[must_use]
pub fn encode_state_overlay_delta(overlay: &StateOverlay) -> Vec<u8> {
    encode_map_record(STATE_OVERLAY_DELTA_MAGIC, overlay)
}

/// Decode a `SOVD\x01` delta record.
///
/// # Errors
/// Returns a static description for bad magic, version, tags, or length.
pub fn decode_state_overlay_delta(bytes: &[u8]) -> Result<StateOverlay, &'static str> {
    decode_map_record(bytes, STATE_OVERLAY_DELTA_MAGIC)
}

/// Encode a cumulative overlay as a `SOVC\x01` record.
#[must_use]
pub fn encode_state_overlay_checkpoint(overlay: &StateOverlay) -> Vec<u8> {
    encode_map_record(STATE_OVERLAY_CHECKPOINT_MAGIC, overlay)
}

/// Decode a `SOVC\x01` checkpoint record.
///
/// # Errors
/// Returns a static description for bad magic, version, tags, or length.
pub fn decode_state_overlay_checkpoint(bytes: &[u8]) -> Result<StateOverlay, &'static str> {
    decode_map_record(bytes, STATE_OVERLAY_CHECKPOINT_MAGIC)
}

/// Encode sealed delta ids as an `SOVW\x01` window record.
///
/// # Panics
/// Panics unless `delta_ids.len() == STATE_OVERLAY_WINDOW_SIZE`.
#[must_use]
pub fn encode_state_overlay_window(delta_ids: &[NodeId]) -> Vec<u8> {
    assert_eq!(
        delta_ids.len(),
        STATE_OVERLAY_WINDOW_SIZE,
        "an overlay window must seal {STATE_OVERLAY_WINDOW_SIZE} delta ids"
    );
    let count = u16::try_from(delta_ids.len()).expect("window id count fits u16");
    let mut out = Vec::with_capacity(7 + delta_ids.len() * 16);
    out.extend_from_slice(&STATE_OVERLAY_WINDOW_MAGIC);
    out.push(STATE_OVERLAY_RECORD_VERSION);
    out.extend_from_slice(&count.to_be_bytes());
    for id in delta_ids {
        out.extend_from_slice(id);
    }
    out
}

/// Decode an `SOVW\x01` window record.
///
/// # Errors
/// Returns a static description for bad magic, version, count, or length.
pub fn decode_state_overlay_window(bytes: &[u8]) -> Result<Vec<NodeId>, &'static str> {
    if bytes.get(..4) != Some(STATE_OVERLAY_WINDOW_MAGIC.as_slice()) {
        return Err("bad state-overlay window magic");
    }
    if bytes.get(4) != Some(&STATE_OVERLAY_RECORD_VERSION) {
        return Err("unsupported state-overlay window version");
    }
    let count = usize::from(u16::from_be_bytes([
        *bytes.get(5).ok_or("truncated state-overlay window")?,
        *bytes.get(6).ok_or("truncated state-overlay window")?,
    ]));
    if count != STATE_OVERLAY_WINDOW_SIZE {
        return Err("overlay window does not contain the expected id count");
    }
    if bytes.len() != 7 + count * 16 {
        return Err("state-overlay window length mismatch");
    }
    let mut ids = Vec::with_capacity(count);
    for index in 0..count {
        let at = 7 + index * 16;
        let mut id = [0u8; 16];
        id.copy_from_slice(&bytes[at..at + 16]);
        ids.push(id);
    }
    Ok(ids)
}

/// Extraction hook for GC/adjoining scans: the delta ids referenced by an
/// overlay record, or an empty list for delta/checkpoint records.
///
/// Returns `None` when `data` is not an overlay record.
#[must_use]
pub fn extract_state_overlay_edges(data: &[u8]) -> Option<Vec<NodeId>> {
    match data.get(..4) {
        Some(magic) if magic == STATE_OVERLAY_WINDOW_MAGIC.as_slice() => {
            Some(decode_state_overlay_window(data).unwrap_or_default())
        }
        Some(magic)
            if magic == STATE_OVERLAY_DELTA_MAGIC.as_slice()
                || magic == STATE_OVERLAY_CHECKPOINT_MAGIC.as_slice() =>
        {
            Some(Vec::new())
        }
        _ => None,
    }
}

/// Reconstruct the cumulative overlay map referenced by `overlay`.
///
/// Windows are resolved first, then the checkpoint and all sealed/open deltas
/// are fetched in one batch and applied in chain order.
///
/// # Errors
/// Returns an error when a window or payload record is missing or malformed.
pub fn load_state_overlay_map(
    store: &impl StorageEngine,
    room_id: &str,
    overlay: &StateOverlayRef,
) -> Result<StateOverlay, StateHamtError> {
    let Some(collection) = state_hamt_collection_id(room_id) else {
        return Err(StateHamtError::InvalidRecord(format!(
            "room {room_id} has no STAT collection"
        )));
    };
    let mut delta_ids = Vec::new();
    if !overlay.window_ids.is_empty() {
        let windows = store.get_many(&collection, &overlay.window_ids)?;
        for (index, window) in windows.into_iter().enumerate() {
            let id = overlay.window_ids[index];
            let Some(window) = window else {
                return Err(StateHamtError::InvalidRecord(format!(
                    "missing overlay window {} in room {room_id}",
                    hex(&id)
                )));
            };
            verify_record_id(
                id,
                STATE_OVERLAY_WINDOW_MAGIC,
                &window.bytes,
                "overlay window",
                room_id,
            )?;
            let ids = decode_state_overlay_window(&window.bytes).map_err(|error| {
                StateHamtError::InvalidRecord(format!(
                    "invalid overlay window {}: {error}",
                    hex(&id)
                ))
            })?;
            delta_ids.extend(ids);
        }
    }
    delta_ids.extend(overlay.tail_delta_ids.iter().copied());
    let mut payload_ids =
        Vec::with_capacity(delta_ids.len() + usize::from(overlay.checkpoint_id.is_some()));
    if let Some(checkpoint) = overlay.checkpoint_id {
        payload_ids.push(checkpoint);
    }
    payload_ids.extend(delta_ids);
    if payload_ids.is_empty() {
        return Ok(StateOverlay::new());
    }
    let records = store.get_many(&collection, &payload_ids)?;
    let mut map = StateOverlay::new();
    let mut next_is_checkpoint = overlay.checkpoint_id.is_some();
    for (index, record) in records.into_iter().enumerate() {
        let id = payload_ids[index];
        let Some(record) = record else {
            return Err(StateHamtError::InvalidRecord(format!(
                "missing overlay payload {} in room {room_id}",
                hex(&id)
            )));
        };
        let decoded = if next_is_checkpoint {
            next_is_checkpoint = false;
            verify_record_id(
                id,
                STATE_OVERLAY_CHECKPOINT_MAGIC,
                &record.bytes,
                "overlay checkpoint",
                room_id,
            )?;
            decode_state_overlay_checkpoint(&record.bytes).map_err(|error| {
                StateHamtError::InvalidRecord(format!(
                    "invalid overlay checkpoint {}: {error}",
                    hex(&id)
                ))
            })?
        } else {
            verify_record_id(
                id,
                STATE_OVERLAY_DELTA_MAGIC,
                &record.bytes,
                "overlay delta",
                room_id,
            )?;
            decode_state_overlay_delta(&record.bytes).map_err(|error| {
                StateHamtError::InvalidRecord(format!(
                    "invalid overlay delta {}: {error}",
                    hex(&id)
                ))
            })?
        };
        map.extend(decoded);
    }
    Ok(map)
}

/// Prepare the next linear overlay commit against `parent`.
///
/// The first overlay over a materialized base passes
/// [`StateOverlayRef::new`]. `room_id` is needed only when the commit must
/// materialize a cumulative checkpoint and therefore reads the parent overlay.
///
/// # Errors
/// Returns an error when the parent tail is already full, the parent overlay is
/// needed but unreadable, or the derived snapshot record cannot be encoded.
pub fn prepare_state_overlay_commit(
    store: &impl StorageEngine,
    room_id: &str,
    parent: &StateOverlayRef,
    mutation: &StateOverlay,
) -> Result<PreparedStateOverlay, StateHamtError> {
    let since = parent.tail_len();
    if since >= STATE_OVERLAY_TAIL_LIMIT {
        return Err(StateHamtError::InvalidRecord(
            "overlay parent tail is at the checkpoint limit".to_owned(),
        ));
    }
    if since + 1 >= STATE_OVERLAY_TAIL_LIMIT {
        let mut cumulative = load_state_overlay_map(store, room_id, parent)?;
        cumulative.extend(mutation.clone());
        return Ok(prepare_state_overlay_checkpoint_inner(
            parent.base_root_id,
            &cumulative,
        ));
    }
    let delta_bytes = encode_state_overlay_delta(mutation);
    let delta_id = overlay_record_id(STATE_OVERLAY_DELTA_MAGIC, &delta_bytes);
    let mut reference = parent.clone();
    reference.tail_delta_ids.push(delta_id);
    let mut records = vec![(delta_id, delta_bytes)];
    if reference.tail_delta_ids.len() == STATE_OVERLAY_WINDOW_SIZE {
        let window_bytes = encode_state_overlay_window(&reference.tail_delta_ids);
        let window_id = overlay_record_id(STATE_OVERLAY_WINDOW_MAGIC, &window_bytes);
        reference.window_ids.push(window_id);
        reference.tail_delta_ids.clear();
        records.push((window_id, window_bytes));
    }
    Ok(PreparedStateOverlay { reference, records })
}

fn prepare_state_overlay_checkpoint_inner(
    base_root_id: StateGroupId,
    overlay: &StateOverlay,
) -> PreparedStateOverlay {
    let bytes = encode_state_overlay_checkpoint(overlay);
    let checkpoint_id = overlay_record_id(STATE_OVERLAY_CHECKPOINT_MAGIC, &bytes);
    PreparedStateOverlay {
        reference: StateOverlayRef {
            base_root_id,
            checkpoint_id: Some(checkpoint_id),
            window_ids: Vec::new(),
            tail_delta_ids: Vec::new(),
        },
        records: vec![(checkpoint_id, bytes)],
    }
}

/// Prepare a cumulative merged checkpoint, used by joins and rebases.
#[must_use]
pub fn prepare_state_overlay_checkpoint(
    base_root_id: StateGroupId,
    overlay: &StateOverlay,
) -> PreparedStateOverlay {
    prepare_state_overlay_checkpoint_inner(base_root_id, overlay)
}

/// Publish an overlay payload set and its `STGP` snapshot atomically.
///
/// The first committed record for the snapshot id wins: if the record already
/// exists, this returns the id without overwriting it. Concurrent publications
/// are resolved with the record-level write-token precondition on that id.
///
/// # Errors
/// Returns an error when the instance does not match the prepared overlay,
/// the room collections cannot be derived, or storage fails.
pub fn commit_state_overlay_snapshot(
    db: &Database,
    room_id: &str,
    instance: &StateGroupInstance,
    prepared: &PreparedStateOverlay,
) -> Result<StateGroupId, StateHamtError> {
    let StateRepresentation::Overlay(overlay) = &instance.representation else {
        return Err(StateHamtError::InvalidRecord(
            "overlay publication requires StateRepresentation::Overlay".to_owned(),
        ));
    };
    if overlay != &prepared.reference {
        return Err(StateHamtError::InvalidRecord(
            "state-group overlay reference does not match the prepared chain".to_owned(),
        ));
    }
    let Some(stat_collection) = state_hamt_collection_id(room_id) else {
        return Err(StateHamtError::InvalidRecord(format!(
            "room {room_id} has no STAT collection"
        )));
    };
    let Some(stgp_collection) = state_group_collection_id(room_id) else {
        return Err(StateHamtError::InvalidRecord(format!(
            "room {room_id} has no STGP collection"
        )));
    };
    let snapshot_id = instance.id(room_id);
    let snapshot_bytes = crate::encode_state_group_record(instance);
    for _ in 0..8 {
        let txn = db.begin_transaction();
        let (existing, versions) =
            txn.get_with_record_versions(ShardType::State, &stgp_collection, &[snapshot_id])?;
        if existing[0].is_some() {
            return Ok(snapshot_id);
        }
        txn.expect_record_version(ShardType::State, stgp_collection, snapshot_id, versions[0])?;
        for (record_id, bytes) in &prepared.records {
            txn.put(
                ShardType::State,
                stat_collection,
                *record_id,
                &NodeData::new(Bytes::from(bytes.clone())),
            )?;
        }
        txn.put(
            ShardType::State,
            stgp_collection,
            snapshot_id,
            &NodeData::new(Bytes::from(snapshot_bytes.clone())),
        )?;
        match txn.commit() {
            Ok(()) => return Ok(snapshot_id),
            Err(StorageError::StaleRead { .. }) => {}
            Err(error) => return Err(StateHamtError::Storage(error)),
        }
    }
    Err(StateHamtError::Storage(StorageError::WouldBlock(format!(
        "state-group overlay publication for room {room_id} raced repeatedly"
    ))))
}

#[cfg(test)]
#[path = "test_state_overlay.rs"]
mod tests;
