//! Choosing where `room check --auth` reads auth edges from.
//!
//! A store produced by `migrate-synapse` has no legacy AUTH collection: every
//! event's auth edges are in the CSR adjacency, so the default CSR check is the
//! meaningful one there.
//!
//! Older stores (before `migrate-synapse`) may have homeserver or edge-rebuild
//! writes that placed empty auth lists in the CSR rows and kept the real edges
//! only in the legacy AUTH collection. For those, `--legacy-auth` is the
//! meaningful check.

use std::collections::HashMap;

use crate::auth_check::counter_node_id;

/// Whether the check should read auth edges from the CSR rows.
///
/// `graph_records` are the CSR-derived auth records for the room; `legacy_auth`
/// is the `--legacy-auth` request.
pub(crate) fn reads_csr_auth(
    legacy_auth: bool,
    graph_records: &HashMap<[u8; 16], Vec<u8>>,
) -> bool {
    !legacy_auth && graph_records.contains_key(&counter_node_id())
}
