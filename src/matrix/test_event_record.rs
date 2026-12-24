use super::*;

fn full() -> EventRecord {
    EventRecord {
        format_version: Some(4),
        event_id: b"$event".to_vec(),
        status: Verdict {
            rejection: Some(REJECTION_AUTH_ERROR),
            soft_fail: Some(REASON_UNRECORDED),
            redacted_by: Some(b"$redaction".to_vec()),
            outlier: true,
            arrival_ordering: Some(7),
        },
        application: b"{\"txn_id\":\"t\"}".to_vec(),
        auth_closure: Some(b"closure".to_vec()),
        unknown: vec![(0x09, b"later".to_vec()), (0x20, Vec::new())],
        body: b"{\"type\":\"m.room.message\"}".to_vec(),
    }
}

#[test]
fn records_round_trip_including_unknown_tags() {
    let minimal = EventRecord {
        event_id: b"$event".to_vec(),
        ..EventRecord::default()
    };
    for record in [full(), minimal] {
        let bytes = encode_event_record(&record).unwrap();
        assert_eq!(decode_event_record(&bytes).unwrap(), record);
    }
}

#[test]
fn the_layout_is_fixed() {
    let record = EventRecord {
        event_id: b"$e".to_vec(),
        status: Verdict {
            outlier: true,
            ..Verdict::default()
        },
        body: b"{}".to_vec(),
        ..EventRecord::default()
    };
    let expected = [
        &[0xff, 0xff, 0xff, 0xff][..], // no format version
        &[0, 0, 0, 18],                // metadata length
        &[1],                          // metadata version
        &[0x04, 0, 0, 0, 0],           // outlier
        &[0x10, 0, 0, 0, 0],           // empty application metadata
        &[0x11, 0, 0, 0, 2, b'$', b'e'],
        b"{}",
    ]
    .concat();
    assert_eq!(encode_event_record(&record).unwrap(), expected);
}

#[test]
fn a_record_for_another_event_is_refused() {
    let bytes = encode_event_record(&full()).unwrap();
    assert!(decode_event_record_for(b"$event", &bytes).is_ok());
    assert!(decode_event_record_for(b"$other", &bytes).is_err());
}

#[test]
fn metadata_cut_short_is_refused() {
    let bytes = encode_event_record(&full()).unwrap();
    let body_start = bytes.len() - full().body.len();
    for end in 0..body_start {
        assert!(decode_event_record(&bytes[..end]).is_err(), "cut at {end}");
    }
}

#[test]
fn malformed_metadata_is_refused() {
    let with_metadata = |metadata: &[u8]| {
        let mut bytes = vec![0, 0, 0, 1];
        bytes.extend_from_slice(&u32::try_from(metadata.len()).unwrap().to_be_bytes());
        bytes.extend_from_slice(metadata);
        decode_event_record(&bytes)
    };
    let id = [0x11, 0, 0, 0, 1, b'$'];
    assert!(with_metadata(&[&[1][..], &id].concat()).is_ok());
    for (metadata, problem) in [
        (vec![1], "no event id"),
        ([&[2][..], &id].concat(), "unknown version"),
        ([&[1][..], &id, &id].concat(), "repeated tag"),
        (
            [&[1][..], &id, &[0x04, 0, 0, 0, 0]].concat(),
            "tags out of order",
        ),
        (
            [&[1][..], &[0x01, 0, 0, 0, 2, 1, 1], &id].concat(),
            "two-byte code",
        ),
        (
            [&[1][..], &[0x04, 0, 0, 0, 1, 1], &id].concat(),
            "outlier with a value",
        ),
    ] {
        assert!(with_metadata(&metadata).is_err(), "{problem}");
    }
}

#[test]
fn invalid_records_are_not_encoded() {
    let no_id = EventRecord::default();
    let mut known_as_unknown = full();
    known_as_unknown.unknown = vec![(TAG_OUTLIER, Vec::new())];
    let mut repeated = full();
    repeated.unknown = vec![(0x20, Vec::new()), (0x20, Vec::new())];
    for record in [no_id, known_as_unknown, repeated] {
        assert!(encode_event_record(&record).is_err());
    }
}
