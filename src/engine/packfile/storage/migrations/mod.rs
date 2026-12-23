//! One-time upgrade handling for stores written by an older build.
//!
//! Everything that exists only to bridge a deployed on-disk format to the
//! current one lives under this folder, so it can be read, tested and deleted
//! as a unit once no such store remains.

use std::fs;
use std::io::Read;
use std::path::Path;

use super::PackfileStorage;

/// The magic of an on-disk index checkpoint this build cannot read, if the
/// file exists with a different magic (for example a deployed `MTXI0001`).
///
/// Used only to explain a failed read-only reload: a read-only handle cannot
/// rebuild the checkpoint, so the remedy is a writable open. `None` when the
/// file is missing, unreadable, or in the supported format.
pub(super) fn unsupported_checkpoint_magic(base_dir: &Path) -> Option<String> {
    let mut magic = [0_u8; 8];
    fs::File::open(PackfileStorage::index_checkpoint_path(base_dir))
        .ok()?
        .read_exact(&mut magic)
        .ok()?;
    (magic != crate::index::checkpoint::CHECKPOINT_MAGIC)
        .then(|| String::from_utf8_lossy(&magic).into_owned())
}

#[cfg(test)]
#[cfg_attr(coverage_nightly, coverage(off))]
#[path = "test_legacy_checkpoint.rs"]
mod tests;
