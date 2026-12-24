//! Work out which stored events are redacted, and by which redaction.
//!
//! The live server does not store this with an event: it decides it on every
//! read (`_maybe_redact_event_row`). The converted event record names the
//! redaction, so the same rules are applied here once.

use std::collections::{BTreeMap, HashMap};

use rezzy::json::Value;

/// What an event contributes to the decision.
pub(crate) struct EventFacts {
    pub(crate) event_id: String,
    pub(crate) room_id: String,
    sender: String,
    rejected: bool,
    kind: Kind,
}

enum Kind {
    Create {
        room_version: String,
    },
    Redaction {
        /// `redacts` beside the content, as before room version 11.
        top_level: Option<String>,
        /// `redacts` in the content, as from room version 11.
        in_content: Option<String>,
        /// The server could not tell whether the sender may redact the event,
        /// so it compares their servers on every read.
        recheck: bool,
    },
    Other,
}

impl EventFacts {
    pub(crate) fn new(
        event_id: &str,
        room_id: &str,
        body: &Value,
        metadata: Option<&Value>,
        rejected: bool,
    ) -> Self {
        let string = |value: &Value, field: &str| {
            value.get(field).and_then(Value::as_str).map(str::to_owned)
        };
        let content = |field: &str| string(body.get("content")?, field);
        let kind = match body.get("type").and_then(Value::as_str) {
            Some("m.room.create") => Kind::Create {
                room_version: content("room_version").unwrap_or_else(|| "1".to_owned()),
            },
            Some("m.room.redaction") => Kind::Redaction {
                top_level: string(body, "redacts"),
                in_content: content("redacts"),
                recheck: metadata.is_some_and(|value| {
                    matches!(value.get("recheck_redaction"), Some(Value::Bool(true)))
                }),
            },
            _ => Kind::Other,
        };
        Self {
            event_id: event_id.to_owned(),
            room_id: room_id.to_owned(),
            sender: string(body, "sender").unwrap_or_default(),
            rejected,
            kind,
        }
    }
}

/// Which redaction redacted each event, and why other redactions did not apply.
#[derive(Debug, Default, Eq, PartialEq)]
pub(crate) struct Redactions {
    /// Redacted event id to the id of its redaction.
    pub(crate) redacted_by: HashMap<String, String>,
    /// Redactions that redact nothing, by reason.
    pub(crate) not_applied: BTreeMap<&'static str, usize>,
}

/// Decide which events are redacted.
///
/// `recorded` maps an event to the first redaction the live server stored for
/// it. That redaction is preferred when it is allowed, and it is also the only
/// trace of the target when the redaction was itself redacted and has lost its
/// `redacts`.
pub(crate) fn find_redactions(
    events: &[EventFacts],
    recorded: &HashMap<String, String>,
) -> Redactions {
    let by_id: HashMap<&str, &EventFacts> = events
        .iter()
        .map(|event| (event.event_id.as_str(), event))
        .collect();
    let versions: HashMap<&str, &str> = events
        .iter()
        .filter_map(|event| match &event.kind {
            Kind::Create { room_version } => Some((event.room_id.as_str(), room_version.as_str())),
            _ => None,
        })
        .collect();
    let mut recorded_targets: HashMap<&str, &str> = HashMap::new();
    for (target, redaction) in recorded {
        recorded_targets.insert(redaction, target);
    }

    let mut result = Redactions::default();
    let mut redactions: Vec<&EventFacts> = events
        .iter()
        .filter(|event| matches!(event.kind, Kind::Redaction { .. }))
        .collect();
    // Recorded redactions first, then in a fixed order.
    redactions.sort_unstable_by_key(|event| {
        let id = event.event_id.as_str();
        (!recorded_targets.contains_key(id), id)
    });
    for redaction in redactions {
        let id = redaction.event_id.as_str();
        let Kind::Redaction {
            top_level,
            in_content,
            recheck,
        } = &redaction.kind
        else {
            continue;
        };
        let named = if versions
            .get(redaction.room_id.as_str())
            .is_some_and(|version| redacts_is_in_content(version))
        {
            in_content
        } else {
            top_level
        };
        let target = named
            .as_deref()
            .or_else(|| recorded_targets.get(id).copied());
        let outcome = match target {
            _ if redaction.rejected => Err("rejected"),
            None => Err("names no event"),
            Some(target) => match by_id.get(target) {
                None => Err("its event is not stored"),
                Some(event) if event.room_id != redaction.room_id => {
                    Err("its event is in another room")
                }
                Some(event) if matches!(event.kind, Kind::Create { .. }) => {
                    Err("a create event cannot be redacted")
                }
                Some(event) if *recheck && server_of(event) != server_of(redaction) => {
                    Err("sent by another server")
                }
                Some(_) => Ok(target),
            },
        };
        match outcome {
            Ok(target) => {
                result
                    .redacted_by
                    .entry(target.to_owned())
                    .or_insert_with(|| id.to_owned());
            }
            Err(reason) => {
                let count = result.not_applied.entry(reason).or_default();
                *count = count.saturating_add(1);
            }
        }
    }
    result
}

/// The server part of an event's sender, as `get_domain_from_id` takes it.
fn server_of(event: &EventFacts) -> Option<&str> {
    event.sender.split_once(':').map(|(_, server)| server)
}

/// Whether redactions of this room version name their event in `content`.
fn redacts_is_in_content(room_version: &str) -> bool {
    matches!(
        rezzy::redaction_preserved_keys("m.room.redaction", room_version),
        rezzy::RedactionRule::Keys(keys) if keys.contains(&"redacts")
    )
}

/// The redaction id in a stored `redaction:` record:
/// `[u32 BE length][redaction event id][have_censored]`.
pub(crate) fn decode_recorded_redaction(value: &[u8]) -> Option<String> {
    let (length, rest) = value.split_first_chunk::<4>()?;
    let length = usize::try_from(u32::from_be_bytes(*length)).ok()?;
    let (id, censored) = rest.split_at_checked(length)?;
    (censored.len() == 1).then_some(())?;
    String::from_utf8(id.to_vec()).ok()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn event(room: &str, id: &str, sender: &str, body: &str, metadata: &str) -> EventFacts {
        let body = Value::parse_bytes(body.as_bytes()).unwrap();
        let metadata = Value::parse_bytes(metadata.as_bytes()).unwrap();
        let mut facts = EventFacts::new(id, room, &body, Some(&metadata), false);
        facts.sender = sender.to_owned();
        facts
    }

    fn create(room: &str, version: &str) -> EventFacts {
        let body =
            format!(r#"{{"type":"m.room.create","content":{{"room_version":"{version}"}}}}"#);
        event(room, &format!("$create{room}"), "@a:one", &body, "{}")
    }

    fn message(room: &str, id: &str) -> EventFacts {
        event(room, id, "@a:one", r#"{"type":"m.room.message"}"#, "{}")
    }

    /// A redaction naming `top` beside its content and `content` inside it.
    fn redaction(room: &str, id: &str, sender: &str, top: &str, content: &str) -> EventFacts {
        let body = format!(
            r#"{{"type":"m.room.redaction","redacts":"{top}","content":{{"redacts":"{content}"}}}}"#
        );
        event(room, id, sender, &body, r#"{"recheck_redaction":true}"#)
    }

    fn redacted(result: &Redactions) -> Vec<(&str, &str)> {
        let mut pairs: Vec<_> = result
            .redacted_by
            .iter()
            .map(|(target, id)| (target.as_str(), id.as_str()))
            .collect();
        pairs.sort_unstable();
        pairs
    }

    #[test]
    fn the_room_version_says_where_redacts_is() {
        for (version, expected) in [
            ("1", "$top"),
            ("10", "$top"),
            ("11", "$content"),
            ("12", "$content"),
        ] {
            let events = [
                create("!r", version),
                message("!r", "$top"),
                message("!r", "$content"),
                redaction("!r", "$x", "@b:one", "$top", "$content"),
            ];
            let result = find_redactions(&events, &HashMap::new());
            assert_eq!(redacted(&result), [(expected, "$x")], "{version}");
        }
    }

    #[test]
    fn redactions_that_are_not_allowed_are_skipped() {
        let mut rejected = redaction("!r", "$1", "@a:one", "$m", "");
        rejected.rejected = true;
        let events = [
            create("!r", "10"),
            message("!r", "$m"),
            message("!other", "$elsewhere"),
            rejected,
            redaction("!r", "$2", "@a:two", "$m", ""),
            redaction("!r", "$3", "@a:one", "$create!r", ""),
            redaction("!r", "$4", "@a:one", "$missing", ""),
            redaction("!r", "$5", "@a:one", "$elsewhere", ""),
        ];
        let result = find_redactions(&events, &HashMap::new());
        assert!(result.redacted_by.is_empty());
        assert_eq!(result.not_applied.len(), 5);
        assert!(result.not_applied.values().all(|count| *count == 1));
    }

    /// The server stores only the first redaction of an event. A later one can
    /// be the one that is allowed.
    #[test]
    fn a_later_redaction_applies_when_the_recorded_one_is_not_allowed() {
        let events = [
            create("!r", "10"),
            message("!r", "$m"),
            redaction("!r", "$1", "@a:two", "$m", ""),
            redaction("!r", "$2", "@a:one", "$m", ""),
            redaction("!r", "$3", "@a:one", "$m", ""),
        ];
        let recorded = |id: &str| HashMap::from([("$m".to_owned(), id.to_owned())]);
        let result = find_redactions(&events, &recorded("$1"));
        assert_eq!(redacted(&result), [("$m", "$2")]);
        let result = find_redactions(&events, &recorded("$3"));
        assert_eq!(redacted(&result), [("$m", "$3")]);
    }

    /// Redacting a redaction removes its `redacts`, but not its effect.
    #[test]
    fn a_redacted_redaction_still_applies() {
        let bare = event("!r", "$1", "@a:one", r#"{"type":"m.room.redaction"}"#, "{}");
        let events = [
            create("!r", "10"),
            message("!r", "$m"),
            bare,
            redaction("!r", "$2", "@a:one", "$1", ""),
        ];
        let recorded = HashMap::from([("$m".to_owned(), "$1".to_owned())]);
        let result = find_redactions(&events, &recorded);
        assert_eq!(redacted(&result), [("$1", "$2"), ("$m", "$1")]);
    }

    #[test]
    fn recorded_redactions_decode() {
        assert_eq!(
            decode_recorded_redaction(b"\0\0\0\x02$a\x01").as_deref(),
            Some("$a")
        );
        for damaged in [&b"\0\0"[..], b"\0\0\0\x02$a", b"\0\0\0\x09$a\x01"] {
            assert_eq!(decode_recorded_redaction(damaged), None);
        }
    }
}
