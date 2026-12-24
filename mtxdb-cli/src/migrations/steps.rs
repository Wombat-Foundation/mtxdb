//! Timings for the steps of a long migration, printed as each one finishes.

use std::time::Instant;

/// Prints each step with how long it took and the time since the start.
pub(crate) struct Steps {
    start: Instant,
    last: Instant,
}

impl Steps {
    pub(crate) fn start() -> Self {
        let now = Instant::now();
        Self {
            start: now,
            last: now,
        }
    }

    /// Report the step that just ended.
    pub(crate) fn done(&mut self, step: &str) {
        let now = Instant::now();
        eprintln!(
            "  {:6.1}s  {step}  (total {:.1}s)",
            now.duration_since(self.last).as_secs_f64(),
            now.duration_since(self.start).as_secs_f64(),
        );
        self.last = now;
    }
}
