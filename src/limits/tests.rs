//! Tests for `limits.rs`, split out when that file crossed the 35 KB cap
//! (the same seam `store`/`quick`/`remote` use). One behavioural edit rides
//! along, both stated in the tests themselves: the measured floors were
//! corrected (2.0/1.6 -> 1.0, see `floors_are_below_measured_ratios`) and the
//! overflow-evidence test no longer assumes one char == one token.

use super::*;
use crate::testlock::env;

#[test]
fn defaults_are_the_pre_limits_module_behaviour() {
    let _env = env();
    unsafe { std::env::remove_var(ENV_TOKEN_LIMIT) };
    let l = resolve(Kind::F2llm).unwrap().unwrap();
    assert_eq!(
        l.token_limit, 2048,
        "default must stay the old hardcoded cap"
    );
    let g = resolve(Kind::Gemma).unwrap().unwrap();
    assert_eq!(g.token_limit, 2048);
    // The stub hashes text: no tokenizer, no cap, no preflight.
    assert!(resolve(Kind::Stub).unwrap().is_none());
    assert!(preflight(&l, 20_000, false).is_err());
    assert_eq!(ceiling_for("stub"), 0);
}

#[test]
fn env_override_resolves_and_ceiling_is_refused_with_a_reason() {
    let _env = env();
    unsafe { std::env::set_var(ENV_TOKEN_LIMIT, "4096") };
    assert_eq!(resolve(Kind::F2llm).unwrap().unwrap().token_limit, 4096);
    // At the f2llm ceiling exactly: accepted.
    unsafe { std::env::set_var(ENV_TOKEN_LIMIT, "40960") };
    assert_eq!(resolve(Kind::F2llm).unwrap().unwrap().token_limit, 40960);
    // Above it: a reason, not a clamp.
    unsafe { std::env::set_var(ENV_TOKEN_LIMIT, "100000") };
    let err = format!("{:#}", resolve(Kind::F2llm).unwrap_err());
    assert!(err.contains("40960"), "{err}");
    assert!(
        err.contains("SQUARE"),
        "the quadratic cost must be stated: {err}"
    );
    assert!(err.contains("--attention-units"), "{err}");
    // Zero and junk are nonsense, not defaults.
    unsafe { std::env::set_var(ENV_TOKEN_LIMIT, "0") };
    assert!(resolve(Kind::F2llm).is_err());
    unsafe { std::env::set_var(ENV_TOKEN_LIMIT, "lots") };
    assert!(resolve(Kind::Gemma).is_err());
    unsafe { std::env::remove_var(ENV_TOKEN_LIMIT) };
}

#[test]
fn preflight_refuses_with_the_arithmetic_and_every_remedy() {
    let _env = env();
    unsafe { std::env::remove_var(ENV_ALLOW_TRUNCATION) };
    let l = fixed(Kind::F2llm, 2048).unwrap();
    // The default cap fits.
    assert!(preflight(&l, 2000, false).is_ok());
    assert_eq!(
        l.max_safe_chars(),
        2016,
        "(2048-32) * 1.0 chars/token; the floor is a compromise, see `table`"
    );
    // The advertised maximum does not — this is the reproduced defect.
    let err = format!("{:#}", preflight(&l, 20_000, false).unwrap_err());
    assert!(err.contains("20000 chars"), "arithmetic: {err}");
    assert!(err.contains("1.0 chars-per-token"), "{err}");
    assert!(err.contains("20000 tokens"), "{err}");
    assert!(err.contains("20032"), "ceremony must be added: {err}");
    assert!(err.contains("2048-token limit"), "{err}");
    // All three remedies, and the no-silent-raise promise.
    assert!(err.contains("--chunk-max-chars"), "{err}");
    assert!(err.contains("--max-tokens"), "{err}");
    assert!(err.contains("--allow-truncation"), "{err}");
    assert!(
        err.contains("never silently raises a model's budget"),
        "{err}"
    );
    assert!(err.contains("--attention-units"), "{err}");
    // The daemon arm names the daemon remedy.
    let d = format!("{:#}", preflight(&l, 20_000, true).unwrap_err());
    assert!(d.contains("egr serve --stop"), "{d}");
    // Explicit lossy embedding turns the refusal off: the count is then
    // the signal (and `index --json` reports it).
    unsafe { std::env::set_var(ENV_ALLOW_TRUNCATION, "1") };
    assert!(preflight(&l, 20_000, false).is_ok());
    unsafe { std::env::remove_var(ENV_ALLOW_TRUNCATION) };
}

#[test]
fn truncations_count_kept_plus_dropped_and_find_the_first_cut() {
    // Two rows, second one cut: kept 2048 + dropped 4352 = 6400 full.
    let t = count_truncations(2048, [(100, 0), (2048, 4352)].into_iter());
    assert_eq!(t.count, 1);
    assert_eq!(t.slots, 2);
    assert_eq!(t.first_row, 1);
    assert_eq!(t.first_tokens, 6400);
    assert_eq!(t.limit, 2048);
    assert!(!t.is_clean());
    // Clean batch: the zero value, so `truncated: 0` telemetry is honest.
    let c = count_truncations(2048, [(10, 0), (20, 0)].into_iter());
    assert!(c.is_clean());
    assert_eq!(c.slots, 2, "slots is the batch size even when clean");
    // Accumulation: counts add, detail keeps the WORST cut (D2).
    let mut total = t;
    accumulate(&mut total, c);
    assert_eq!(total.count, 1, "a clean batch must not disturb the total");
    // A later, SMALLER cut must not overwrite the detail: 2148 < 6400, so the
    // reported "worst" stays the 6400-token text of batch 1 (row 1 of 2).
    // The pre-fix `accumulate` took the most recent batch and reported
    // "the worst needs 2148" — a false number in the message that explains
    // the fix.
    accumulate(
        &mut total,
        count_truncations(2048, [(2048, 100)].into_iter()),
    );
    assert_eq!(total.count, 2, "every cut is counted");
    assert_eq!(
        total.first_tokens, 6400,
        "the worst cut wins, not the latest"
    );
    assert_eq!(total.first_row, 1, "row and tokens describe the SAME cut");
    assert_eq!(total.slots, 2, "and the same batch");
    // A LARGER cut later does take over, and the triple moves together.
    accumulate(
        &mut total,
        count_truncations(2048, [(2048, 5000)].into_iter()),
    );
    assert_eq!(total.count, 3);
    assert_eq!(total.first_tokens, 7048);
    assert_eq!(total.first_row, 0);
    assert_eq!(total.slots, 1);
}

#[test]
fn refusal_names_the_chunk_tokens_limit_and_remedies() {
    let t = Truncated {
        count: 2,
        slots: 8,
        first_row: 3,
        first_tokens: 6400,
        limit: 2048,
    };
    let base = TruncationRefusal {
        info: t,
        model: "f2llm-80m".into(),
        via_daemon: false,
        named: Some("chunk in src/x.rs".into()),
    };
    let m = format!("{base:#}");
    assert!(m.contains("chunk in src/x.rs"), "{m}");
    // Deliberately NOT "2 of 8": the count is this call's loss and `slots`
    // is one internal batch's size, so a ratio between them is a fiction —
    // real input produced "2 of 1 text(s) in that batch" with the previous
    // wording. The batch detail survives as a clause instead.
    assert!(m.contains("2 texts in this request exceed"), "{m}");
    assert!(!m.contains("2 of 8"), "the ratio must not come back: {m}");
    assert!(
        m.contains("in a batch of 8"),
        "batch detail must survive: {m}"
    );
    assert!(m.contains("6400 tokens"), "{m}");
    assert!(m.contains("2048-token limit"), "{m}");
    for remedy in ["--chunk-max-chars", "--max-tokens", "--allow-truncation"] {
        assert!(m.contains(remedy), "{remedy} missing from: {m}");
    }
    assert!(m.contains("\"truncated\""), "the reporting promise: {m}");
    // The daemon arm: only the count crossed the wire, so the message
    // must not quote `slots`/`first_tokens` (they are 0 there) as if the
    // client had tokenized anything.
    let daemon_refusal = TruncationRefusal {
        info: Truncated {
            count: 4,
            limit: 4096,
            ..Default::default()
        },
        model: "f2llm-80m".into(),
        via_daemon: true,
        named: Some("the query".into()),
    };
    let dm = format!("{daemon_refusal}");
    assert!(dm.contains("the daemon reported 4 texts"), "{dm}");
    assert!(!dm.contains("in a batch of 0"), "no invented batch: {dm}");
    assert!(!dm.contains("needs 0 tokens"), "no invented length: {dm}");
    assert!(dm.contains("egr serve --stop"), "daemon remedy: {dm}");

    // Without a label it still says which row was cut.
    let anonymous = TruncationRefusal {
        named: None,
        ..base
    };
    assert!(format!("{anonymous}").contains("an indexed chunk"));
    // Singular must not read "1 text ... exceed" (real output did).
    // Built independently: `anonymous` consumed `base` above.
    let one = TruncationRefusal {
        info: Truncated { count: 1, ..t },
        model: "f2llm-80m".into(),
        via_daemon: false,
        named: None,
    };
    assert!(
        format!("{one}").contains("1 text in this request exceeds"),
        "{one}"
    );
    // It must be a real error type, or the store's downcast cannot add
    // the offending file's path.
    let e: anyhow::Error = anonymous.into();
    assert!(e.downcast_ref::<TruncationRefusal>().is_some());
}

#[test]
fn cache_salt_is_empty_until_lossy_embedding_is_requested() {
    let _env = env();
    unsafe { std::env::remove_var(ENV_ALLOW_TRUNCATION) };
    assert_eq!(
        cache_salt("f2llm-80m-q8:aa:bb"),
        "",
        "no salt = no cache churn"
    );
    unsafe { std::env::set_var(ENV_ALLOW_TRUNCATION, "1") };
    assert_eq!(cache_salt("f2llm-80m-q8:aa:bb"), "egr-truncated@2048|");
    // A stub cannot truncate, so it never salts.
    assert_eq!(cache_salt("stub-256"), "");
    unsafe { std::env::remove_var(ENV_ALLOW_TRUNCATION) };
}

/// The floors must stay BELOW every ratio the shipped tokenizers actually
/// produce, or the preflight under-estimates tokens and stops being
/// conservative. Skipped (with a note) when the models are not staged.
#[test]
fn floors_are_below_measured_ratios() {
    for (kind, path) in [
        (
            Kind::F2llm,
            crate::models::registry::by_cli_name("f2llm")
                .expect("registry carries f2llm")
                .dir()
                .join("tokenizer.json"),
        ),
        (
            Kind::Gemma,
            crate::models::registry::by_cli_name("gemma")
                .expect("registry carries gemma")
                .dir()
                .join("tokenizer.json"),
        ),
    ] {
        if !path.is_file() {
            eprintln!(
                "floors_are_below_measured_ratios: {} absent, skipping",
                path.display()
            );
            continue;
        }
        let tok = match tokenizers::Tokenizer::from_file(&path) {
            Ok(t) => t,
            Err(e) => {
                eprintln!(
                    "floors_are_below_measured_ratios: cannot open {}: {e}",
                    path.display()
                );
                continue;
            }
        };
        let floor = table(kind).unwrap().2;
        // The classes the floor CLAIMS to cover — deliberately the dense
        // ones, not representative prose. This set is why an earlier
        // revision (floor 2.0/1.6 from code+prose+CJK) was wrong: dense
        // code measures 1.59 and emoji 1.0, both under those values.
        for (label, text) in [
            ("code", "fn f(a: u32) -> u32 { a * 2 }\n".repeat(300)),
            ("c_style", "if (x) { y[i] = z->w + 1; }".repeat(200)),
            ("json", "{\"a\":1,\"b\":[2,3]}".repeat(300)),
            ("minified", "var a=1;function f(b){return b*2}".repeat(150)),
            (
                "prose",
                "the quick brown fox jumps over the lazy dog. ".repeat(120),
            ),
            ("cjk", "汉字内容测试文本".repeat(200)),
            ("emoji", "🎯🚀🔥💡🎉🐛".repeat(300)),
            (
                "hex",
                (0..4000u32).map(|i| format!("{:08x}", i.wrapping_mul(2654435761))).collect(),
            ),
            (
                "base64",
                "QUJDREVGR0hJSktMTU5PUFFSU1RVVldYWVphYmNkZWZnaGlqa2xtbm9wcXJzdHV2d3h5ejAxMjM0NTY3ODkrLw==".repeat(60),
            ),
        ] {
            let chars = text.chars().count();
            let tokens = tok.encode(text.as_str(), false).unwrap().get_ids().len();
            let ratio = chars as f64 / tokens as f64;
            assert!(
                floor <= ratio,
                "{kind:?} floor {floor} is NOT at or below the measured {label} ratio \
                 {ratio:.3} — the preflight would under-estimate tokens"
            );
        }
        // ...and the default pairing must survive the floor, or every
        // default run would refuse itself — the constraint that sets 1.0.
        let l = fixed(kind, DEFAULT_TOKEN_LIMIT).unwrap();
        assert!(
            preflight(&l, crate::chunker::CHUNK_MAX_CHARS, false).is_ok(),
            "{kind:?}: floor {floor} makes the DEFAULT chunk cap fail its own preflight"
        );
        // The counterpart: the flag the module exists to fix must still be
        // refused, or the preflight has become decorative.
        assert!(
            preflight(&fixed(kind, DEFAULT_TOKEN_LIMIT).unwrap(), 20_000, false).is_err(),
            "{kind:?}: the advertised 20000-char cap must not pass"
        );
    }
}

/// The overflow evidence must distinguish a text that was CUT from one
/// that fits exactly — the old `ids.len() >= limit` heuristic could not.
#[test]
fn overflow_evidence_is_exact_not_a_length_heuristic() {
    let path = crate::models::registry::by_cli_name("f2llm")
        .expect("registry carries f2llm")
        .dir()
        .join("tokenizer.json");
    if !path.is_file() {
        eprintln!(
            "overflow_evidence_is_exact: {} absent, skipping",
            path.display()
        );
        return;
    }
    // A text whose tokenization is EXACTLY `limit` ids: the old check
    // flagged it as truncated although nothing was lost.
    //
    // The sample is a measured 1-token-per-char emoji cycle, not an
    // 'a'-run: BPE MERGES runs, so appending one 'a' to an 'a'-run can
    // leave the count where it was (measured 512 → 512), and a
    // "push until it grows" loop has no bound. With a 1:1 sample, one
    // char IS one token in both directions. The premise is asserted, so a
    // tokenizer change fails loudly here instead of silently weakening
    // the test.
    let mut tok = tokenizers::Tokenizer::from_file(&path).unwrap();
    tok.with_truncation(None).unwrap();
    let mut text: String = "🎯🚀🔥💡🎉🐛".chars().cycle().take(512).collect();
    let exact_len = tok.encode(text.as_str(), false).unwrap().get_ids().len();
    assert_eq!(
        exact_len, 512,
        "premise: this sample must tokenize 1:1 (measured); re-derive the \
         sample if the tokenizer changed"
    );
    let mut capped = tokenizers::Tokenizer::from_file(&path).unwrap();
    capped
        .with_truncation(Some(tokenizers::TruncationParams {
            max_length: exact_len,
            ..Default::default()
        }))
        .unwrap();
    let (kept, dropped) = row_evidence(&capped.encode(text.as_str(), false).unwrap());
    assert_eq!(kept, exact_len, "the text fits exactly, nothing is lost");
    assert_eq!(dropped, 0, "no overflow piece = not truncated");

    // One token over: the evidence must fire, and the full count must be
    // kept + dropped (the number the refusal message quotes).
    text.push('🎯');
    let full = tok.encode(text.as_str(), false).unwrap().get_ids().len();
    assert_eq!(full, exact_len + 1, "one char must be one token here");
    let (kept, dropped) = row_evidence(&capped.encode(text.as_str(), false).unwrap());
    assert_eq!(kept, exact_len);
    assert!(dropped > 0, "a cut text must leave overflow");
    assert_eq!(
        kept + dropped,
        full,
        "kept+dropped is the untruncated length"
    );
}

/// The floor's documented blind spot, proven closed one layer down: a
/// script denser than 1 char/token passes the preflight and is caught by
/// the per-text overflow evidence instead. Without this test the "the
/// evidence is the real gate" claim is a comment, not a property.
#[test]
fn scripts_below_the_floor_are_still_caught_by_overflow_evidence() {
    let path = crate::models::registry::by_cli_name("f2llm")
        .expect("registry carries f2llm")
        .dir()
        .join("tokenizer.json");
    if !path.is_file() {
        eprintln!(
            "scripts_below_the_floor: {} absent, skipping",
            path.display()
        );
        return;
    }
    // CJK Extension B: measured 0.33 chars/token for f2llm — 3 tokens per
    // char, so a 2000-char chunk is ~6000 tokens, far past the cap while
    // the preflight (floor 1.0) estimates 2000 and passes.
    let text: String = "\u{20000}\u{20001}\u{20002}".repeat(700);
    let l = fixed(Kind::F2llm, DEFAULT_TOKEN_LIMIT).unwrap();
    let mut uncapped = tokenizers::Tokenizer::from_file(&path).unwrap();
    uncapped.with_truncation(None).unwrap();
    let full = uncapped
        .encode(text.as_str(), false)
        .unwrap()
        .get_ids()
        .len();
    assert!(
        full > l.token_limit,
        "the sample must actually exceed the cap (got {full} tokens)"
    );
    assert!(
        preflight(&l, crate::chunker::CHUNK_MAX_CHARS, false).is_ok(),
        "premise: the preflight does NOT catch this text (that is the point)"
    );
    // The capped tokenizer the backend builds, and the evidence it reads.
    let mut capped = tokenizers::Tokenizer::from_file(&path).unwrap();
    capped
        .with_truncation(Some(tokenizers::TruncationParams {
            max_length: l.token_limit,
            ..Default::default()
        }))
        .unwrap();
    let (kept, dropped) = row_evidence(&capped.encode(text.as_str(), false).unwrap());
    assert_eq!(kept, l.token_limit, "kept ids are exactly the cap");
    assert!(dropped > 0, "the cut tail must be visible as overflow");
    assert_eq!(
        kept + dropped,
        full,
        "kept+dropped is the untruncated length"
    );
    let t = count_truncations(l.token_limit, [(kept, dropped)].into_iter());
    assert_eq!(t.count, 1);
    assert_eq!(t.first_tokens, full, "the refusal quotes the full length");
}

#[test]
fn potion_is_deliberately_outside_this_table() {
    // potion-code's graph is linear-attention and accepts any sequence
    // length; its tokenizer config ships max_length=512 but
    // `with_truncation(None)` is mandatory there (quick/potion.rs).
    // PotionEmbedder is not an `Embedder` and never consults this module:
    // adding it to `table` would reintroduce the silent 512 cut that
    // `potion_no_truncation_is_in_effect` guards.
    assert!(table(Kind::Stub).is_none());
    for kind in [Kind::F2llm, Kind::Gemma] {
        assert!(table(kind).unwrap().1 > 512, "no tiny accidental ceilings");
    }
}
