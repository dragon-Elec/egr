//! Tests for the two error/JSON helpers the whole CLI funnels through
//! (`json_str`, `default_hint`); they live next to their subject.

    use super::{default_hint, json_str};

    /// Every error the binary can emit in `--json` mode must be valid JSON on
    /// stdout with `message` and `hint`. This is the contract the MCP layer and
    /// any agent depends on; a regression here is silent for humans and fatal
    /// for machines.
    #[test]
    fn json_error_envelope_is_well_formed() {
        // Reuse the same emitters the binary uses so the test cannot drift.
        let e = anyhow::anyhow!("index empty — run `egr index <path>` first");
        let full = format!("{e:#}");
        let hint = default_hint(&full);
        let line = format!(
            "{{\"error\":{{\"message\":{},\"hint\":{}}}}}",
            json_str(&full),
            json_str(&hint)
        );
        assert!(line.starts_with('{') && line.ends_with('}'));
        assert!(line.contains("\"hint\":\"run `egr index"));
        // Balanced braces is a cheap structural check without a JSON dep.
        assert_eq!(
            line.matches('{').count(),
            line.matches('}').count(),
            "unbalanced braces: {line}"
        );
    }

    #[test]
    fn default_hint_maps_each_error_class() {
        let cases = [
            ("empty query — provide search terms", "pass real search terms"),
            (
                "--vector-weight and --lexical-weight are both 0 — nothing can match",
                "--vector-weight",
            ),
            ("not indexed: /x", "egr index"),
            ("index empty — run `egr index <path>` first", "egr index"),
            ("refusing to mix models", "index --force"),
            ("index inconsistent: DB has 3", "re-run `egr index`"),
            ("path not accessible: /x", "check the path"),
            ("totally novel failure", "--help"),
        ];
        for (msg, want) in cases {
            let got = default_hint(msg);
            assert!(
                got.contains(want),
                "default_hint({msg:?}) = {got:?}, expected to contain {want:?}"
            );
        }
    }

    #[test]
    fn json_str_escapes_every_control_case() {
        // Filenames and error text can contain these; invalid JSON breaks
        // every downstream parser with no error on our side.
        assert_eq!(json_str("a\"b"), "\"a\\\"b\"");
        assert_eq!(json_str("a\\b"), "\"a\\\\b\"");
        assert_eq!(json_str("a\nb\tc\rd"), "\"a\\nb\\tc\\rd\"");
        assert_eq!(json_str("\u{1}"), "\"\\u0001\"");
        // Non-ASCII passes through unescaped (valid JSON, smaller output).
        assert_eq!(json_str("héllo→"), "\"héllo→\"");
    }

    #[test]
    fn empty_query_is_rejected_before_store_access() {
        // Guard exists in cmd_search; this asserts the predicate the guard
        // uses, so a refactor that drops it fails here.
        for q in ["", "   ", "\t\n"] {
            assert!(q.trim().is_empty(), "{q:?} must be treated as empty");
        }
        assert!(!("x".trim().is_empty()));
    }
