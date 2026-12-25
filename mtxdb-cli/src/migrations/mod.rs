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
pub(crate) mod statuses;
pub(crate) mod steps;

use sha2::{Digest as _, Sha256};

/// The prefix the live server files a room's state under. The converted store uses
/// [`mtxdb::state_hamt::room_hamt_prefix`], which differs for rooms whose id is
/// not itself a hash.
pub(crate) fn old_room_prefix(room_id: &str) -> [u8; 8] {
    use base64::engine::general_purpose::URL_SAFE_NO_PAD;
    use base64::Engine as _;

    let is_hash = room_id
        .strip_prefix('!')
        .and_then(|encoded| URL_SAFE_NO_PAD.decode(encoded).ok())
        .is_some_and(|hash| hash.len() == 32);
    if is_hash {
        return mtxdb::state_hamt::room_hamt_prefix(room_id);
    }
    let mut prefix = [0; 8];
    prefix.copy_from_slice(&Sha256::digest(room_id.as_bytes())[..8]);
    prefix
}
