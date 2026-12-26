//! Internal diagnostic macros used by the library.
//!
//! With the `logging` feature these call `tracing` at the call site's target,
//! which starts with `mtxdb`. Without it they print the same message to
//! stderr, adding the `mtxdb:` prefix and level here so call sites stay the
//! same in both builds.

/// Print one diagnostic to stderr. A failed write is ignored: these messages
/// also come from durability paths, which must not panic because stderr is gone.
#[cfg(not(feature = "logging"))]
pub(crate) fn print(level: &str, message: std::fmt::Arguments<'_>) {
    use std::io::Write as _;

    let _ = writeln!(std::io::stderr().lock(), "mtxdb: {level}: {message}");
}

macro_rules! error {
    ($($arg:tt)*) => {{
        #[cfg(feature = "logging")]
        tracing::error!($($arg)*);
        #[cfg(not(feature = "logging"))]
        $crate::diagnostics::print("error", format_args!($($arg)*));
    }};
}

// Not named `warn`: importing a macro by that name is ambiguous with the
// built-in `warn` attribute.
macro_rules! warning {
    ($($arg:tt)*) => {{
        #[cfg(feature = "logging")]
        tracing::warn!($($arg)*);
        #[cfg(not(feature = "logging"))]
        $crate::diagnostics::print("warning", format_args!($($arg)*));
    }};
}

macro_rules! info {
    ($($arg:tt)*) => {{
        #[cfg(feature = "logging")]
        tracing::info!($($arg)*);
        #[cfg(not(feature = "logging"))]
        $crate::diagnostics::print("info", format_args!($($arg)*));
    }};
}

pub(crate) use error;
pub(crate) use info;
pub(crate) use warning as warn;
