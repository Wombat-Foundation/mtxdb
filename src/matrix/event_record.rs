//! The homeserver's event record: status and body in one value.
//!
//! ```text
//! format_version  i32 BE    -1 means unknown
//! metadata_len    u32 BE
//! metadata        version byte, then `tag u8 | length u32 BE | value` entries
//! body            the event JSON, opaque here
//! ```
//!
//! Entries are in strictly ascending tag order. The event id is always present,
//! so a reader can detect a key collision and a store can be re-keyed from its
//! own contents.

use crate::interop::Verdict;
use crate::storage::StorageError;

const METADATA_VERSION: u8 = 1;
const HEADER_LEN: usize = 8;

const TAG_REJECTION: u8 = 0x01;
const TAG_SOFT_FAIL: u8 = 0x02;
const TAG_REDACTED_BY: u8 = 0x03;
const TAG_OUTLIER: u8 = 0x04;
const TAG_ARRIVAL_ORDERING: u8 = 0x05;
const TAG_EVENT_ID: u8 = 0x11;
const TAG_APPLICATION: u8 = 0x10;
const TAG_AUTH_CLOSURE: u8 = 0x12;

/// A rejection or soft-fail whose reason was not recorded.
pub const REASON_UNRECORDED: u8 = 0;
/// Rejected by the auth rules.
pub const REJECTION_AUTH_ERROR: u8 = 1;
/// Rejected for its size.
pub const REJECTION_OVERSIZED_EVENT: u8 = 2;
/// Rejected by the auth rules while the room had only partial state.
pub const REJECTION_PARTIAL_STATE_AUTH_ERROR: u8 = 3;

/// One event as the homeserver stores it.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct EventRecord {
    /// The event's format version, or `None` when unknown.
    pub format_version: Option<i32>,
    /// The full event id, including `$`.
    pub event_id: Vec<u8>,
    /// Rejection, soft-fail, redaction, outlier and arrival order.
    pub status: Verdict,
    /// Metadata owned by the application; empty when there is none.
    pub application: Vec<u8>,
    /// The event's transitive auth ancestors, an encoded [`BitmapSet`] over
    /// its room's event short ids. Only complete closures of state events are
    /// stored. The room is not known here, so a reader must decode it with
    /// [`BitmapSet::decode_in_domain`].
    ///
    /// [`BitmapSet`]: crate::bitmap_set::BitmapSet
    /// [`BitmapSet::decode_in_domain`]: crate::bitmap_set::BitmapSet::decode_in_domain
    pub auth_closure: Option<Vec<u8>>,
    /// Entries this version does not know, kept so a rewrite does not drop them.
    pub unknown: Vec<(u8, Vec<u8>)>,
    /// The event body.
    pub body: Vec<u8>,
}

fn corrupt(reason: &str) -> StorageError {
    StorageError::Corrupt(format!("event record: {reason}"))
}

fn is_known(tag: u8) -> bool {
    matches!(
        tag,
        TAG_REJECTION
            | TAG_SOFT_FAIL
            | TAG_REDACTED_BY
            | TAG_OUTLIER
            | TAG_ARRIVAL_ORDERING
            | TAG_APPLICATION
            | TAG_EVENT_ID
            | TAG_AUTH_CLOSURE
    )
}

/// Encode an event record.
///
/// # Errors
/// Returns [`StorageError::Corrupt`] if the event id is empty, the format
/// version is negative, a field exceeds its `u32` length, or `unknown` holds a
/// known or repeated tag.
pub fn encode_event_record(record: &EventRecord) -> Result<Vec<u8>, StorageError> {
    if record.event_id.is_empty() {
        return Err(corrupt("missing event id"));
    }
    let format_version = match record.format_version {
        None => -1,
        Some(version) if version >= 0 => version,
        Some(_) => return Err(corrupt("negative format version")),
    };

    let status = &record.status;
    let mut entries: Vec<(u8, Vec<u8>)> = Vec::new();
    entries.extend(status.rejection.map(|code| (TAG_REJECTION, vec![code])));
    entries.extend(status.soft_fail.map(|code| (TAG_SOFT_FAIL, vec![code])));
    entries.extend(status.redacted_by.clone().map(|id| (TAG_REDACTED_BY, id)));
    entries.extend(status.outlier.then(|| (TAG_OUTLIER, Vec::new())));
    entries.extend(
        status
            .arrival_ordering
            .map(|order| (TAG_ARRIVAL_ORDERING, order.to_be_bytes().to_vec())),
    );
    entries.push((TAG_APPLICATION, record.application.clone()));
    entries.push((TAG_EVENT_ID, record.event_id.clone()));
    entries.extend(
        record
            .auth_closure
            .clone()
            .map(|closure| (TAG_AUTH_CLOSURE, closure)),
    );
    if record.unknown.iter().any(|(tag, _)| is_known(*tag)) {
        return Err(corrupt("known tag passed as unknown"));
    }
    entries.extend(record.unknown.iter().cloned());
    entries.sort_by_key(|(tag, _)| *tag);
    if entries.windows(2).any(|pair| pair[0].0 == pair[1].0) {
        return Err(corrupt("repeated tag"));
    }

    let length =
        |bytes: &[u8]| u32::try_from(bytes.len()).map_err(|_| corrupt("field is too large"));
    let mut metadata = vec![METADATA_VERSION];
    for (tag, value) in &entries {
        metadata.push(*tag);
        metadata.extend_from_slice(&length(value)?.to_be_bytes());
        metadata.extend_from_slice(value);
    }
    let mut out = Vec::with_capacity(
        HEADER_LEN
            .saturating_add(metadata.len())
            .saturating_add(record.body.len()),
    );
    out.extend_from_slice(&format_version.to_be_bytes());
    out.extend_from_slice(&length(&metadata)?.to_be_bytes());
    out.extend_from_slice(&metadata);
    out.extend_from_slice(&record.body);
    Ok(out)
}

/// Decode an event record.
///
/// # Errors
/// Returns [`StorageError::Corrupt`] for a truncated record, an unknown
/// metadata version, out-of-order or repeated tags, a field of the wrong size,
/// or a missing event id.
pub fn decode_event_record(bytes: &[u8]) -> Result<EventRecord, StorageError> {
    let truncated = || corrupt("truncated");
    let (version, rest) = bytes.split_first_chunk::<4>().ok_or_else(truncated)?;
    let (metadata, body) = take_field(rest).ok_or_else(truncated)?;
    let format_version = match i32::from_be_bytes(*version) {
        -1 => None,
        version if version >= 0 => Some(version),
        _ => return Err(corrupt("negative format version")),
    };
    let (&metadata_version, mut rest) = metadata.split_first().ok_or_else(truncated)?;
    if metadata_version != METADATA_VERSION {
        return Err(corrupt("unknown metadata version"));
    }

    let mut record = EventRecord {
        format_version,
        body: body.to_vec(),
        ..EventRecord::default()
    };
    let mut previous = None;
    while let Some((&tag, tail)) = rest.split_first() {
        let (value, tail) = take_field(tail).ok_or_else(truncated)?;
        rest = tail;
        if previous.is_some_and(|previous| previous >= tag) {
            return Err(corrupt("tags out of order"));
        }
        previous = Some(tag);
        let status = &mut record.status;
        match tag {
            TAG_REJECTION => status.rejection = Some(code(value)?),
            TAG_SOFT_FAIL => status.soft_fail = Some(code(value)?),
            TAG_REDACTED_BY => status.redacted_by = Some(value.to_vec()),
            TAG_OUTLIER if value.is_empty() => status.outlier = true,
            TAG_OUTLIER => return Err(corrupt("outlier has a value")),
            TAG_ARRIVAL_ORDERING => {
                let order = value
                    .try_into()
                    .map_err(|_| corrupt("arrival ordering is not 8 bytes"))?;
                status.arrival_ordering = Some(u64::from_be_bytes(order));
            }
            TAG_EVENT_ID => record.event_id = value.to_vec(),
            TAG_APPLICATION => record.application = value.to_vec(),
            TAG_AUTH_CLOSURE => record.auth_closure = Some(value.to_vec()),
            _ => record.unknown.push((tag, value.to_vec())),
        }
    }
    if record.event_id.is_empty() {
        return Err(corrupt("missing event id"));
    }
    Ok(record)
}

/// Decode the record read for `event_id`, refusing one that belongs to another
/// event.
///
/// # Errors
/// As [`decode_event_record`], and [`StorageError::Corrupt`] on an id mismatch.
pub fn decode_event_record_for(event_id: &[u8], bytes: &[u8]) -> Result<EventRecord, StorageError> {
    let record = decode_event_record(bytes)?;
    if record.event_id != event_id {
        return Err(corrupt("belongs to a different event"));
    }
    Ok(record)
}

fn code(value: &[u8]) -> Result<u8, StorageError> {
    match value {
        [code] => Ok(*code),
        _ => Err(corrupt("status code is not one byte")),
    }
}

/// Split a `u32 BE` length and that many bytes off `bytes`.
fn take_field(bytes: &[u8]) -> Option<(&[u8], &[u8])> {
    let (length, rest) = bytes.split_first_chunk::<4>()?;
    rest.split_at_checked(usize::try_from(u32::from_be_bytes(*length)).ok()?)
}

#[cfg(test)]
#[path = "test_event_record.rs"]
mod tests;
