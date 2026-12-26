//! mtxdb's optional tracing API.
//!
//! With the `logging` feature, library diagnostics are emitted as `tracing`
//! events with targets beginning with `mtxdb`. The library never installs a
//! subscriber, so without one installed the events are dropped. Install the
//! subscriber before opening a database, because opening one can report
//! problems. Without the feature the same diagnostics are printed straight to
//! stderr.
//!
//! Events can fire while mtxdb holds internal locks. A subscriber must not
//! block on anything a thread waiting for mtxdb could be holding, and must not
//! call back into mtxdb.
//!
//! Embedding hosts should install their own subscriber and leave
//! `logging-stderr` off. The bundled stderr subscriber (`init`, behind the
//! `logging-stderr` feature) is for binaries such as the CLI.

pub use tracing::{debug, error, info, trace, warn};

/// Installs mtxdb's stderr subscriber, filtered by `RUST_LOG`.
///
/// When `RUST_LOG` is unset or invalid, the subscriber defaults to `info`.
/// Applications that already install a tracing subscriber can skip this and
/// use the macros directly.
///
/// Requires the `logging-stderr` feature.
///
/// # Errors
/// Returns an error if another global tracing subscriber is already installed.
#[cfg(feature = "logging-stderr")]
pub fn init() -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
    let filter = tracing_subscriber::EnvFilter::try_from_default_env()
        .unwrap_or_else(|_| tracing_subscriber::EnvFilter::new("info"));
    tracing_subscriber::fmt()
        .with_env_filter(filter)
        .with_writer(std::io::stderr)
        .try_init()
}
