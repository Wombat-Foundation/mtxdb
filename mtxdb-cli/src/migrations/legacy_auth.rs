//! Choosing where `room check --auth` reads auth edges from.
//!
//! Once a room has a CSR event counter, the check prefers the CSR auth rows.
//! The homeserver and the edge rebuild write those rows with empty auth lists
//! and keep the real auth edges in the legacy AUTH collection, so after a
//! rebuild or any later homeserver write the CSR rows describe nothing useful.
//! `--legacy-auth` forces the legacy AUTH collection, which is the only
//! meaningful auth check from that point on.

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
