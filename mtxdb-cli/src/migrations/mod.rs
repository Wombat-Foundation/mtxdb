//! Helpers that exist only because of the de-salt / edge-rebuild migration of a
//! homeserver store. Nothing here runs in normal operation; keeping it apart
//! keeps migration concerns out of the main command code.

pub(crate) mod legacy_auth;
