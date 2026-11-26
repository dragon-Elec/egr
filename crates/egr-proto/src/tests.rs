//! Request/response codec tests for [`crate::proto`].
//!
//! Split out of `proto.rs` when the wire gained `Request::Score` (2026-11-20):
//! the codec file was at 33.9 KB against a 35,840 B cap and these tests were
//! half of it. A pure move — no assertion changed in the split commit.

use super::*;

fn roundtrip_request(req: &Request) -> Request {
    let body = encode_request(req);
    decode_request(body.as_bytes()).expect("decode own encoding")
}

#[test]
fn embed_request_roundtrips_with_awkward_text() {
    let texts = vec![
        "plain".to_string(),
        "quotes \" and \\ backslash".to_string(),
        "newline\nand\ttab\r".to_string(),
        "unicode: héllo→ 漢字 🎯".to_string(),
        "\u{1}control".to_string(),
    ];
    let req = Request::Embed {
        texts: texts.clone(),
        kind: EmbedKind::Document,
        model_id: Some("f2llm-80m-q8:aaa:bbb".to_string()),
        runtime: Some("ort".to_string()),
    };
    match roundtrip_request(&req) {
        Request::Embed {
            texts: got,
            kind,
            model_id,
            runtime,
        } => {
            assert_eq!(got, texts);
            assert_eq!(kind, EmbedKind::Document);
            assert_eq!(model_id.as_deref(), Some("f2llm-80m-q8:aaa:bbb"));
            // The runtime rides the wire so one daemon can hold the same
            // weights on both backends; a burn client must not land on an ort
            // resident.
            assert_eq!(runtime.as_deref(), Some("ort"));
        }
        other => panic!("wrong variant: {other:?}"),
    }
}

#[test]
fn every_op_and_response_roundtrips() {
    assert!(matches!(roundtrip_request(&Request::Ping), Request::Ping));
    assert!(matches!(roundtrip_request(&Request::Stats), Request::Stats));
    assert!(matches!(
        roundtrip_request(&Request::Shutdown),
        Request::Shutdown
    ));
    assert!(matches!(
        roundtrip_request(&Request::Embed {
            texts: vec![],
            kind: EmbedKind::Query,
            model_id: None,
            runtime: None,
        }),
        Request::Embed { .. }
    ));
    let responses = vec![
        Response::Ping {
            version: "0.5.2".into(),
            model_id: "stub-256".into(),
            pid: 42,
            uptime_s: 7,
            dim: 256,
            servable: vec![crate::ServableModel {
                model_id: "stub-256".into(),
                dim: 256,
                runtime: "ort",
            }],
            residents: vec![crate::ResidentInfo {
                label: "stub".into(),
                kind: "embedder",
                model_id: "stub-256".into(),
                runtime: "ort",
                idle_s: 1,
            }],
        },
        Response::Stats {
            pid: 42,
            uptime_s: 7,
            rss_mb: 290,
            requests_served: 3,
            model_id: "stub-256".into(),
            residents: vec![crate::ResidentInfo {
                label: "stub".into(),
                kind: "embedder",
                model_id: "stub-256".into(),
                runtime: "ort",
                idle_s: 1,
            }],
            // A number and an explicit null in one message: the pair is what
            // makes the round trip prove BOTH spellings, not just the easy one.
            vram_mb: Some(0),
            vram_peak_mb: None,
        },
        Response::Shutdown { ok: true },
        Response::error("boom \"x\"", "try again"),
    ];
    for r in responses {
        let body = encode_response(&r).unwrap();
        let back = decode_response(body.as_bytes()).unwrap();
        match (&r, &back) {
            (Response::Ping { pid: a, .. }, Response::Ping { pid: b, .. }) => assert_eq!(a, b),
            (Response::Stats { rss_mb: a, .. }, Response::Stats { rss_mb: b, .. }) => {
                assert_eq!(a, b)
            }
            (Response::Shutdown { ok: a }, Response::Shutdown { ok: b }) => assert_eq!(a, b),
            (Response::Error { message: a, .. }, Response::Error { message: b, .. }) => {
                assert_eq!(a, b)
            }
            _ => panic!("variant drift: {r:?} vs {back:?}"),
        }
    }
}

/// The `ping` reply must carry what the daemon can SERVE, not just the model it
/// was configured with. This is the field a second model attaches on: a daemon
/// defaulting to f2llm answered `model_id: f2llm…` alone, so a gemma client
/// concluded it could not attach and loaded gemma in-process (measured 2,428 ms).
///
/// Round-tripped rather than asserted at construction: the encoder and decoder
/// are separate halves, and the failure this pins is one of them dropping a
/// field the other expects.
#[test]
fn ping_reports_every_servable_model_and_the_residents_it_holds() {
    let ping = Response::Ping {
        version: "0.5.2".into(),
        // The configured default — a DIFFERENT model from the one below, which
        // is the whole point: `model_id` keeps its old single meaning and
        // `servable` is the multi-model answer beside it.
        model_id: "f2llm-80m-q8:aa:bb".into(),
        pid: 42,
        uptime_s: 7,
        dim: 768,
        servable: vec![
            crate::ServableModel {
                model_id: "f2llm-80m-q8:aa:bb".into(),
                dim: 768,
                runtime: "ort",
            },
            crate::ServableModel {
                model_id: "gemma-2-q8:cc:dd".into(),
                dim: 256,
                runtime: "ort",
            },
        ],
        residents: vec![crate::ResidentInfo {
            label: "f2llm-80m".into(),
            kind: "embedder",
            model_id: "f2llm-80m-q8:aa:bb".into(),
            runtime: "ort",
            idle_s: 3,
        }],
    };
    let body = encode_response(&ping).unwrap();
    let back = decode_response(body.as_bytes()).unwrap();
    match back {
        Response::Ping {
            model_id,
            dim,
            servable,
            residents,
            ..
        } => {
            // The old fields keep their exact meaning: `status`/`stop` read them.
            assert_eq!(model_id, "f2llm-80m-q8:aa:bb");
            assert_eq!(dim, 768);
            let ids: Vec<(&str, &str, u32)> = servable
                .iter()
                .map(|s| (s.model_id.as_str(), s.runtime, s.dim))
                .collect();
            assert_eq!(
                ids,
                vec![
                    ("f2llm-80m-q8:aa:bb", "ort", 768),
                    ("gemma-2-q8:cc:dd", "ort", 256),
                ],
                "every servable model must survive, with its own dim and runtime"
            );
            assert_eq!(residents.len(), 1);
            assert_eq!(residents[0].kind, "embedder");
        }
        other => panic!("expected ping, got {other:?}"),
    }
}

/// A daemon that predates `servable` omits the field entirely; that is EMPTY,
/// not an error and not a guess. `connect` then falls back to the old equality
/// rule, which is the truth for a single-model daemon.
#[test]
fn ping_without_the_servable_field_decodes_to_an_empty_list() {
    let old =
        b"{\"version\":\"0.4.0\",\"model_id\":\"stub-256\",\"pid\":1,\"uptime_s\":2,\"dim\":256}";
    match decode_response(old).unwrap() {
        Response::Ping {
            model_id,
            servable,
            residents,
            ..
        } => {
            assert_eq!(model_id, "stub-256");
            assert!(
                servable.is_empty(),
                "an absent field is empty, never invented"
            );
            assert!(residents.is_empty());
        }
        other => panic!("expected ping, got {other:?}"),
    }
}

/// A resident's `runtime` must survive the wire. It is the residency key: the
/// same `model_id` can be held on ort AND on burn in one daemon, so dropping
/// the field does not just lose a label — it makes two distinct residents
/// indistinguishable and, because the decoder defaults the missing field to
/// `"ort"`, mislabels the burn one.
///
/// Measured 2026-11-24: a daemon holding hs1 on both runtimes reported both as
/// `ort`, because the encoder omitted `runtime`. That is the failure this pins.
#[test]
fn resident_runtime_survives_the_stats_wire() {
    let stats = Response::Stats {
        pid: 1,
        uptime_s: 2,
        rss_mb: 3,
        requests_served: 4,
        model_id: "hs-rerank-1".into(),
        vram_mb: None,
        vram_peak_mb: None,
        residents: vec![
            crate::ResidentInfo {
                label: "hs-rerank-1".into(),
                kind: "scorer",
                model_id: "hs-rerank-1:aaa:bbb".into(),
                runtime: "ort",
                idle_s: 0,
            },
            crate::ResidentInfo {
                label: "hs-rerank-1".into(),
                kind: "scorer",
                model_id: "hs-rerank-1:aaa:bbb".into(),
                // The burn twin of the SAME model_id: only the runtime differs.
                runtime: "burn",
                idle_s: 0,
            },
        ],
    };
    let body = encode_response(&stats).unwrap();
    let Response::Stats { residents, .. } = decode_response(body.as_bytes()).unwrap() else {
        panic!("stats did not round-trip as stats");
    };
    assert_eq!(residents.len(), 2, "both residents must survive");
    let runtimes: Vec<&str> = residents.iter().map(|r| r.runtime).collect();
    assert_eq!(
        runtimes,
        vec!["ort", "burn"],
        "each resident must report the runtime it was loaded on; a missing field \
         defaults to `ort` and silently mislabels the burn resident"
    );
}

/// The payload that matters: a full 64-row page at the widest dim, with
/// values including negatives, tiny magnitudes and `-0.0`.
#[test]
fn large_vector_payload_roundtrips_exactly() {
    let dim = 768usize;
    let mut vectors = Vec::with_capacity(crate::MAX_VECTORS);
    for row in 0..crate::MAX_VECTORS {
        let mut v = Vec::with_capacity(dim);
        for d in 0..dim {
            // Deterministic, wide range, and exactly representable in f32.
            let x = ((row * 7919 + d * 104729) % 4096) as f32 / 2048.0 - 1.0;
            v.push(if d == 0 { -0.0 } else { x });
        }
        vectors.push(v);
    }
    let encoded = encode_response(&Response::Embed {
        vectors: vectors.clone(),
        dim: dim as u32,
        truncated: 0,
    })
    .expect("encode");
    assert!(
        encoded.len() > 400_000,
        "expected a large payload, got {} bytes",
        encoded.len()
    );
    // Fits comfortably inside the frame limit.
    assert!(encoded.len() < MAX_FRAME);
    match decode_response(encoded.as_bytes()).unwrap() {
        Response::Embed {
            vectors: got,
            dim: d,
            truncated,
        } => {
            assert_eq!(d as usize, dim);
            assert_eq!(got, vectors, "f32 values must survive JSON exactly");
            assert_eq!(truncated, 0, "key must round-trip even when zero");
        }
        other => panic!("wrong variant: {other:?}"),
    }
}

#[test]
fn framing_reports_truncation_and_oversize() {
    let body = encode_request(&Request::Ping);
    let mut framed = Vec::new();
    write_frame(&mut framed, body.as_bytes()).unwrap();
    assert_eq!(&framed[..4], &(body.len() as u32).to_be_bytes());
    let mut r = framed.as_slice();
    assert_eq!(read_frame(&mut r).unwrap(), body.as_bytes());

    // Truncated body.
    let mut r = &framed[..framed.len() - 1];
    assert!(read_frame(&mut r).is_err());

    // A length prefix that would allocate 4 GB is refused unread.
    let mut hostile = ((MAX_FRAME + 1) as u32).to_be_bytes().to_vec();
    hostile.extend_from_slice(b"{}");
    assert!(read_frame(&mut hostile.as_slice()).is_err());

    // Zero-length frame is a protocol violation, not an empty request.
    let mut zero = 0u32.to_be_bytes().to_vec();
    zero.push(0);
    assert!(read_frame(&mut zero.as_slice()).is_err());
}

#[test]
fn version_and_kind_mismatches_are_refused_with_a_reason() {
    let bad_v = br#"{"v":99,"op":"ping"}"#;
    let err = decode_request(bad_v).unwrap_err().to_string();
    assert!(err.contains("protocol version 99"), "{err}");
    let bad_kind = br#"{"v":1,"op":"embed","texts":["x"],"kind":"passage"}"#;
    let err = decode_request(bad_kind).unwrap_err().to_string();
    assert!(err.contains("kind must be"), "{err}");
    let no_op = br#"{"v":1}"#;
    assert!(decode_request(no_op).is_err());
    let not_json = b"GET / HTTP/1.1";
    assert!(decode_request(not_json).is_err());
    // Unknown ops must not be silently treated as ping.
    assert!(decode_request(br#"{"v":1,"op":"delete"}"#).is_err());
}

#[test]
fn text_cap_is_enforced_before_allocation() {
    let texts: Vec<String> = (0..=MAX_TEXTS).map(|i| i.to_string()).collect();
    let body = encode_request(&Request::Embed {
        texts,
        kind: EmbedKind::Document,
        model_id: None,
        runtime: None,
    });
    let err = decode_request(body.as_bytes()).unwrap_err().to_string();
    assert!(err.contains("too many entries in texts"), "{err}");
}

/// `Request::Score` is a different shape from `Embed` (N pairs → N scalars, not
/// N texts → N vectors), so it gets its own codec tests rather than riding on
/// the embed ones. The empty-documents refusal matters: a scorer asked for zero
/// pairs would otherwise return zero scores and look like a successful rerank.
#[test]
fn score_request_roundtrips_and_refuses_an_empty_pair_set() {
    let req = Request::Score {
        query: "quoted \" query".to_string(),
        documents: vec!["doc one".to_string(), "doc\ntwo".to_string()],
        model_id: Some("hs-rerank-1:abc:def".to_string()),
        runtime: Some("ort".to_string()),
    };
    match roundtrip_request(&req) {
        Request::Score {
            query,
            documents,
            model_id,
            runtime,
        } => {
            assert_eq!(query, "quoted \" query");
            assert_eq!(documents, vec!["doc one", "doc\ntwo"]);
            assert_eq!(model_id.as_deref(), Some("hs-rerank-1:abc:def"));
            assert_eq!(runtime.as_deref(), Some("ort"));
        }
        other => panic!("wrong variant: {other:?}"),
    }

    let empty = encode_request(&Request::Score {
        query: "q".into(),
        documents: vec![],
        model_id: None,
        runtime: None,
    });
    let err = decode_request(empty.as_bytes()).unwrap_err().to_string();
    assert!(err.contains("at least one pair"), "{err}");
}

/// Scores are raw logits and must survive the wire exactly — squashing them
/// would compress the gaps that do the ranking. `-8.7250` is a real hs1 value
/// from the pair-template probe.
#[test]
fn score_response_roundtrips_raw_logits() {
    let resp = Response::Score {
        scores: vec![-8.725, -8.8564, -12.2315],
        truncated: 0,
    };
    let body = encode_response(&resp).expect("encode");
    match decode_response(body.as_bytes()).expect("decode own encoding") {
        Response::Score { scores, truncated } => {
            assert_eq!(scores, vec![-8.725f32, -8.8564, -12.2315]);
            assert_eq!(truncated, 0);
        }
        other => panic!("wrong variant: {other:?}"),
    }
    // A non-finite score is refused, exactly as a non-finite vector component
    // is: writing 0 or null would produce a score that looks real.
    let bad = Response::Score {
        scores: vec![f32::NAN],
        truncated: 0,
    };
    assert!(encode_response(&bad).is_err(), "NaN must not encode");
}

#[test]
fn json_reader_handles_escapes_and_rejects_garbage() {
    assert_eq!(
        parse(r#"{"a":"\u00e9\ud83c\udfaf"}"#)
            .unwrap()
            .as_obj()
            .unwrap()[0]
            .1,
        Value::Str("é🎯".into())
    );
    assert!(parse(r#"{"a":"\ud800"}"#).is_err(), "lone high surrogate");
    assert!(parse("[1,2").is_err(), "unclosed array");
    assert!(parse("{} x").is_err(), "trailing garbage");
    assert!(parse(&"[".repeat(40)).is_err(), "depth must be bounded");
    assert_eq!(parse(" -1.5e3 ").unwrap(), Value::Num(-1500.0));
    assert_eq!(parse("null").unwrap(), Value::Null);
}

/// A response with a non-finite component cannot be represented in JSON;
/// the encoder must refuse rather than emit an unparseable frame.
#[test]
fn non_finite_vectors_are_refused_not_emitted() {
    let r = Response::Embed {
        vectors: vec![vec![1.0, f32::NAN]],
        dim: 2,
        truncated: 0,
    };
    assert!(encode_response(&r).is_err());
}

/// `vram_mb` distinguishes "holds no GPU memory" (0) from "could not read"
/// (null). Collapsing either into the other is the failure the field exists to
/// prevent: a null read as 0 makes an unreadable `/proc` look like a daemon that
/// holds nothing, and a 0 read as null makes a CPU-only daemon look unknown.
#[test]
fn vram_reports_zero_and_unknown_differently() {
    fn stats(vram: Option<u64>, peak: Option<u64>) -> Response {
        Response::Stats {
            pid: 9,
            uptime_s: 1,
            rss_mb: 2,
            requests_served: 0,
            model_id: "stub-256".into(),
            residents: vec![],
            vram_mb: vram,
            vram_peak_mb: peak,
        }
    }
    let body = encode_response(&stats(Some(0), None)).unwrap();
    assert!(body.contains("\"vram_mb\":0,"), "{body}");
    assert!(body.contains("\"vram_peak_mb\":null"), "{body}");
    let Response::Stats {
        vram_mb,
        vram_peak_mb,
        ..
    } = decode_response(body.as_bytes()).unwrap()
    else {
        panic!("stats did not round-trip as stats");
    };
    assert_eq!(vram_mb, Some(0), "0 MB must survive as a number");
    assert_eq!(vram_peak_mb, None, "null must survive as unknown");

    let body = encode_response(&stats(None, None)).unwrap();
    assert!(body.contains("\"vram_mb\":null"), "{body}");
    let Response::Stats { vram_mb, .. } = decode_response(body.as_bytes()).unwrap() else {
        panic!("stats did not round-trip as stats");
    };
    assert_eq!(vram_mb, None, "an unreadable /proc must not decode as 0 MB");
}
