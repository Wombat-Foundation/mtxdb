//! Thread-local tracing capture for tests that assert on library diagnostics.

use std::sync::{Arc, OnceLock};

use parking_lot::Mutex;
use tracing::field::{Field, Visit};
use tracing::span::{Attributes, Id, Record};
use tracing::{Dispatch, Event, Level, Metadata, Subscriber};

#[derive(Debug, Clone)]
pub(crate) struct CapturedEvent {
    pub(crate) level: Level,
    pub(crate) target: String,
    pub(crate) message: String,
}

#[derive(Clone, Default)]
struct Capture {
    events: Arc<Mutex<Vec<CapturedEvent>>>,
}

impl Capture {
    fn events(&self) -> Vec<CapturedEvent> {
        self.events.lock().clone()
    }
}

struct MessageVisitor {
    message: String,
}

impl Visit for MessageVisitor {
    fn record_debug(&mut self, field: &Field, value: &dyn std::fmt::Debug) {
        if field.name() == "message" {
            self.message = format!("{value:?}");
        }
    }

    fn record_str(&mut self, field: &Field, value: &str) {
        if field.name() == "message" {
            value.clone_into(&mut self.message);
        }
    }
}

impl Subscriber for Capture {
    fn enabled(&self, _metadata: &Metadata<'_>) -> bool {
        true
    }

    fn new_span(&self, _span: &Attributes<'_>) -> Id {
        Id::from_u64(1)
    }

    fn record(&self, _span: &Id, _values: &Record<'_>) {}

    fn record_follows_from(&self, _span: &Id, _follows: &Id) {}

    fn event(&self, event: &Event<'_>) {
        let mut visitor = MessageVisitor {
            message: String::new(),
        };
        event.record(&mut visitor);
        let metadata = event.metadata();
        self.events.lock().push(CapturedEvent {
            level: *metadata.level(),
            target: metadata.target().to_owned(),
            message: visitor.message,
        });
    }

    fn enter(&self, _span: &Id) {}

    fn exit(&self, _span: &Id) {}
}

/// Runs `f` with a subscriber installed for the current thread only and
/// returns its result together with every event recorded on that thread.
///
/// A second dispatcher stays alive for the whole process. With only one,
/// `tracing` asks just the thread that first reaches a message whether anyone
/// is listening, so a parallel test with no subscriber could turn that message
/// off for this one.
pub(crate) fn capture_events<T>(f: impl FnOnce() -> T) -> (T, Vec<CapturedEvent>) {
    static KEEP_ALIVE: OnceLock<Dispatch> = OnceLock::new();
    KEEP_ALIVE.get_or_init(|| Dispatch::new(Capture::default()));

    let capture = Capture::default();
    let result = tracing::subscriber::with_default(capture.clone(), f);
    (result, capture.events())
}

/// Asserts that exactly one captured event contains `text`, at `level` and
/// with an mtxdb target.
pub(crate) fn assert_logged_once(events: &[CapturedEvent], level: Level, text: &str) {
    let found: Vec<_> = events
        .iter()
        .filter(|event| event.message.contains(text))
        .collect();
    assert_eq!(found.len(), 1, "expected one {text:?}, got {events:?}");
    assert_eq!(found[0].level, level, "{events:?}");
    assert!(found[0].target.starts_with("mtxdb"), "{events:?}");
}
