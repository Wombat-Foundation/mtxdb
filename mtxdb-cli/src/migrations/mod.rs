//! Helpers that exist only because of the de-salt / edge-rebuild migration of a
//! homeserver store. Nothing here runs in normal operation; keeping it apart
//! keeps migration concerns out of the main command code.

pub(crate) mod blake3_format;
pub(crate) mod blake3_migrate;
pub(crate) mod leftovers;
pub(crate) mod legacy_auth;
pub(crate) mod old_edges;
pub(crate) mod redactions;
pub(crate) mod source_scan;
pub(crate) mod state_check;
pub(crate) mod steps;
