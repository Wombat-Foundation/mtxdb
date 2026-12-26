//! Matrix event timeline adapters over the protocol-neutral ordered index.
//!
//! The two key types are deliberately minimal projections of
//! [`EventTimelineEntry`](crate::event_timeline::EventTimelineEntry):
//!
//! - [`EventTopoKey`](crate::event_timeline::EventTopoKey) orders by `(room, depth, origin_server_ts, node id)`.
//! - [`EventStreamKey`](crate::event_timeline::EventStreamKey) orders by `(room, stream ordering, node id)`.
//!
//! A field that belongs only to the other projection is not duplicated in the
//! key; the node id completes each total order. Callers that need both
//! positions must keep the domain [`EventTimelineEntry`](crate::event_timeline::EventTimelineEntry) or fetch the event.
//! Their cursors are distinct Rust types, and their collections are shared
//! across rooms.

use crate::database::DatabaseTransaction;
use crate::define_ordered_key;
use crate::layout::ShardType;
use crate::ordered_index::{OrderedCursor, OrderedIndex, OrderedKey, OrderedPage};
use crate::storage::{NodeData, NodeId, StorageEngine, StorageError};

/// Stable logical name shared by both event-order key schemas.
pub const EVENT_TIMELINE_INDEX_NAME: &str = "event-timeline-v2";
type TimelineMutationRoots = ((NodeId, u64), (NodeId, u64));
const MIN_NODE_ID: NodeId = [0; 16];
const MAX_NODE_ID: NodeId = [0xff; 16];

/// Matrix event ordering and identity in domain terminology.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct EventTimelineEntry {
    /// Stable room scope used as the leading key prefix.
    pub room_scope: [u8; 16],
    /// Matrix topological ordering, also called depth.
    pub topological_ordering: i64,
    /// The event's `origin_server_ts`, or `0` when absent (Synapse's
    /// `COALESCE(origin_server_ts, 0)`). Orders events of equal depth.
    pub origin_server_ts: i64,
    /// Matrix stream ordering, signed to preserve backfill positions.
    pub stream_ordering: i64,
    /// Stored event node identifier.
    pub event_node_id: NodeId,
}

impl EventTimelineEntry {
    /// Create an event timeline entry.
    #[must_use]
    pub const fn new(
        room_scope: [u8; 16],
        topological_ordering: i64,
        origin_server_ts: i64,
        stream_ordering: i64,
        event_node_id: NodeId,
    ) -> Self {
        Self {
            room_scope,
            topological_ordering,
            origin_server_ts,
            stream_ordering,
            event_node_id,
        }
    }

    /// Project into topological-first key order.
    #[must_use]
    pub const fn topo_key(self) -> EventTopoKey {
        EventTopoKey {
            room_scope: self.room_scope,
            topological_ordering: self.topological_ordering,
            origin_server_ts: self.origin_server_ts,
            event_node_id: self.event_node_id,
        }
    }

    /// Project into stream-first key order.
    #[must_use]
    pub const fn stream_key(self) -> EventStreamKey {
        EventStreamKey {
            room_scope: self.room_scope,
            stream_ordering: self.stream_ordering,
            event_node_id: self.event_node_id,
        }
    }
}

define_ordered_key! {
    /// `(room, topological ordering, origin_server_ts, node id)` key.
    pub struct EventTopoKey(*b"ETP3") {
        prefix room_scope: [u8; 16],
        topological_ordering: i64,
        origin_server_ts: i64,
        event_node_id: NodeId,
    }
}

impl EventTopoKey {
    /// The greatest key at a `(topological, origin_server_ts)` position. Every
    /// key at or before that position sorts at or below it.
    #[must_use]
    pub const fn position_max(
        room_scope: [u8; 16],
        topological_ordering: i64,
        origin_server_ts: i64,
    ) -> Self {
        Self {
            room_scope,
            topological_ordering,
            origin_server_ts,
            event_node_id: MAX_NODE_ID,
        }
    }

    /// The least key at a `(topological, origin_server_ts)` position.
    #[must_use]
    pub const fn position_min(
        room_scope: [u8; 16],
        topological_ordering: i64,
        origin_server_ts: i64,
    ) -> Self {
        Self {
            room_scope,
            topological_ordering,
            origin_server_ts,
            event_node_id: MIN_NODE_ID,
        }
    }
}

define_ordered_key! {
    /// `(room, stream ordering, node id)` key.
    pub struct EventStreamKey(*b"ESR3") {
        prefix room_scope: [u8; 16],
        stream_ordering: i64,
        event_node_id: NodeId,
    }
}

impl EventStreamKey {
    /// The greatest key at a stream position.
    #[must_use]
    pub const fn position_max(room_scope: [u8; 16], stream_ordering: i64) -> Self {
        Self {
            room_scope,
            stream_ordering,
            event_node_id: MAX_NODE_ID,
        }
    }

    /// The least key at a stream position.
    #[must_use]
    pub const fn position_min(room_scope: [u8; 16], stream_ordering: i64) -> Self {
        Self {
            room_scope,
            stream_ordering,
            event_node_id: MIN_NODE_ID,
        }
    }
}

/// Topological-order index; its cursor cannot be passed to [`EventStreamIndex`].
pub type EventTopoIndex<'a, S> = OrderedIndex<'a, S, EventTopoKey>;
/// Stream-order index; its cursor cannot be passed to [`EventTopoIndex`].
pub type EventStreamIndex<'a, S> = OrderedIndex<'a, S, EventStreamKey>;
/// Cursor for [`EventTopoIndex`].
pub type EventTopoCursor = OrderedCursor<EventTopoKey>;
/// Cursor for [`EventStreamIndex`].
pub type EventStreamCursor = OrderedCursor<EventStreamKey>;

/// Open the two shared per-schema indexes over one storage pool.
#[must_use]
pub fn open_event_timeline_indexes<S: StorageEngine + ?Sized>(
    engine: &S,
) -> (EventTopoIndex<'_, S>, EventStreamIndex<'_, S>) {
    (
        EventTopoIndex::open(engine, EVENT_TIMELINE_INDEX_NAME),
        EventStreamIndex::open(engine, EVENT_TIMELINE_INDEX_NAME),
    )
}

/// Stage payload records and both ordering roots in one caller transaction.
///
/// The payloads use their existing event collection; the two ordered indexes
/// use separate ORDX collections derived from their key schema tags. A commit
/// publishes all three sets of records atomically.
///
/// # Errors
/// Propagates payload staging errors, malformed index records, pool mismatch,
/// or a capacity/entry-count error from either ordered index.
pub fn stage_event_timeline_batch<S: StorageEngine + ?Sized>(
    transaction: &DatabaseTransaction<'_>,
    pool: ShardType,
    payload_collection: [u8; 16],
    payloads: &[(NodeId, NodeData)],
    topo_index: &EventTopoIndex<'_, S>,
    stream_index: &EventStreamIndex<'_, S>,
    entries: &[EventTimelineEntry],
) -> Result<Option<(NodeId, NodeId)>, StorageError> {
    for (node_id, data) in payloads {
        transaction
            .put(pool, payload_collection, *node_id, data)
            .map_err(StorageError::Io)?;
    }
    if entries.is_empty() {
        return Ok(None);
    }
    let topo_entries: Vec<_> = entries
        .iter()
        .copied()
        .map(EventTimelineEntry::topo_key)
        .collect();
    let stream_entries: Vec<_> = entries
        .iter()
        .copied()
        .map(EventTimelineEntry::stream_key)
        .collect();
    let topo_root = topo_index.stage_append(transaction, pool, &topo_entries)?;
    let stream_root = stream_index.stage_append(transaction, pool, &stream_entries)?;
    Ok(Some((topo_root, stream_root)))
}

/// Read a stream-ordered page bounded by the contiguous visible watermark.
///
/// Reverse reads seek from a synthetic maximal key at the watermark. Forward
/// reads stop at the first greater stream position and rebuild the resume
/// cursor from the last retained entry so a later watermark advance cannot
/// skip entries. Returned cursors pin that read's root; callers resuming across
/// requests must rebind the last key to the current root.
///
/// # Errors
/// Propagates ordered-index read errors, including cursor domain/prefix
/// mismatches and missing referenced records.
pub fn page_stream_up_to<S: StorageEngine + ?Sized>(
    index: &EventStreamIndex<'_, S>,
    room_scope: &[u8; 16],
    cursor: Option<&EventStreamCursor>,
    forward: bool,
    limit: usize,
    persisted_up_to: i64,
) -> Result<OrderedPage<EventStreamKey>, StorageError> {
    let bounded_cursor = if forward {
        cursor.copied()
    } else {
        match cursor {
            Some(cursor)
                if cursor.domain() == index.domain()
                    && cursor.entry().room_scope == *room_scope
                    && cursor.entry().stream_ordering > persisted_up_to =>
            {
                Some(index.cursor(
                    cursor.root_id(),
                    max_stream_key(*room_scope, persisted_up_to),
                )?)
            }
            Some(cursor) => Some(*cursor),
            None => match index.head()? {
                Some((root_id, _)) => {
                    Some(index.cursor(root_id, max_stream_key(*room_scope, persisted_up_to))?)
                }
                None => {
                    return Ok(OrderedPage {
                        entries: Vec::new(),
                        next_cursor: None,
                    })
                }
            },
        }
    };
    let (mut page, snapshot_root) = index.page_with_snapshot(
        room_scope,
        bounded_cursor.as_ref(),
        forward,
        limit,
        std::ops::Bound::Unbounded,
    )?;
    if !forward {
        return Ok(page);
    }
    let visible_len = page
        .entries
        .iter()
        .position(|entry| entry.stream_ordering > persisted_up_to)
        .unwrap_or(page.entries.len());
    if visible_len == page.entries.len() {
        return Ok(page);
    }
    page.entries.truncate(visible_len);
    page.next_cursor = match (page.entries.last().copied(), snapshot_root) {
        (Some(last_visible), Some(root_id)) => Some(index.cursor(root_id, last_visible)?),
        _ => None,
    };
    Ok(page)
}

/// Re-anchor a stream cursor to the current index head for a new request.
///
/// # Errors
/// Returns an error if the cursor belongs to another index domain or room.
pub fn rebind_stream_cursor_to_head<S: StorageEngine + ?Sized>(
    index: &EventStreamIndex<'_, S>,
    room_scope: &[u8; 16],
    cursor: &EventStreamCursor,
) -> Result<Option<EventStreamCursor>, StorageError> {
    if cursor.domain() != index.domain() || cursor.entry().room_scope != *room_scope {
        return Err(StorageError::Corrupt(
            "event stream cursor domain or room mismatch".to_owned(),
        ));
    }
    index
        .head()?
        .map(|(root_id, _count)| index.cursor(root_id, cursor.entry()))
        .transpose()
}

/// Stage removal of event keys from both ordering indexes.
///
/// Missing keys are ignored. Payload and locator removal, if desired, stays in
/// the same caller transaction.
///
/// # Errors
/// Propagates ordered-index removal and validation errors.
pub fn stage_remove_event_timeline_batch<S: StorageEngine + ?Sized>(
    transaction: &DatabaseTransaction<'_>,
    pool: ShardType,
    topo_index: &EventTopoIndex<'_, S>,
    stream_index: &EventStreamIndex<'_, S>,
    entries: &[EventTimelineEntry],
) -> Result<Option<TimelineMutationRoots>, StorageError> {
    if entries.is_empty() {
        return Ok(None);
    }
    let topo_entries: Vec<_> = entries
        .iter()
        .copied()
        .map(EventTimelineEntry::topo_key)
        .collect();
    let stream_entries: Vec<_> = entries
        .iter()
        .copied()
        .map(EventTimelineEntry::stream_key)
        .collect();
    let topo = topo_index.stage_remove(transaction, pool, &topo_entries)?;
    let stream = stream_index.stage_remove(transaction, pool, &stream_entries)?;
    Ok(Some((topo, stream)))
}

/// Purge every event key in a room from both ordering indexes.
///
/// Covered subtrees are dropped from their span descriptors without reading
/// their records.
///
/// # Errors
/// Propagates ordered-index purge and validation errors.
pub fn stage_purge_room_timeline<S: StorageEngine + ?Sized>(
    transaction: &DatabaseTransaction<'_>,
    pool: ShardType,
    topo_index: &EventTopoIndex<'_, S>,
    stream_index: &EventStreamIndex<'_, S>,
    room_scope: &[u8; 16],
) -> Result<TimelineMutationRoots, StorageError> {
    let topo = topo_index.stage_purge_prefix(transaction, pool, *room_scope)?;
    let stream = stream_index.stage_purge_prefix(transaction, pool, *room_scope)?;
    Ok((topo, stream))
}

/// Stage the index half of an outlier-to-timeline promotion.
///
/// The caller must also update the room flags and any payload metadata in the
/// same transaction.
///
/// # Errors
/// Propagates ordered-index append and validation errors.
pub fn stage_promote_outlier_to_timeline<S: StorageEngine + ?Sized>(
    transaction: &DatabaseTransaction<'_>,
    pool: ShardType,
    payload_collection: [u8; 16],
    topo_index: &EventTopoIndex<'_, S>,
    stream_index: &EventStreamIndex<'_, S>,
    entries: &[EventTimelineEntry],
) -> Result<Option<(NodeId, NodeId)>, StorageError> {
    stage_event_timeline_batch(
        transaction,
        pool,
        payload_collection,
        &[],
        topo_index,
        stream_index,
        entries,
    )
}

/// Page a cursored read, re-anchoring an expired snapshot onto the head once.
///
/// Active cursors keep strict snapshot isolation. If the pinned root has been
/// reclaimed and the cursor's full key is still available, the read retries
/// from the current head at that key, degrading to keyset pagination instead
/// of surfacing a missing-root error.
///
/// # Errors
/// Propagates ordered-index read errors other than an expired cursor root, and
/// returns the retry error if re-anchored paging still fails.
pub fn page_with_rebind_fallback<S: StorageEngine + ?Sized, K: OrderedKey>(
    index: &OrderedIndex<'_, S, K>,
    prefix: &K::Prefix,
    cursor: Option<&OrderedCursor<K>>,
    forward: bool,
    limit: usize,
) -> Result<OrderedPage<K>, StorageError> {
    match index.page(prefix, cursor, forward, limit) {
        Ok(page) => Ok(page),
        Err(StorageError::NotFound(missing))
            if cursor.is_some_and(|cursor| cursor.root_id() == missing) =>
        {
            let Some(pinned) = cursor else {
                return Ok(OrderedPage {
                    entries: Vec::new(),
                    next_cursor: None,
                });
            };
            let Some((root_id, _count)) = index.head()? else {
                return Ok(OrderedPage {
                    entries: Vec::new(),
                    next_cursor: None,
                });
            };
            let rebased = index.cursor(root_id, pinned.entry())?;
            index.page(prefix, Some(&rebased), forward, limit)
        }
        Err(error) => Err(error),
    }
}

fn max_stream_key(room_scope: [u8; 16], persisted_up_to: i64) -> EventStreamKey {
    EventStreamKey::position_max(room_scope, persisted_up_to)
}

#[cfg(test)]
#[path = "test_event_timeline.rs"]
mod tests;
