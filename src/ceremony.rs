//! Input ceremony, in one place (SPEC §5: "ceremony lives in the backend, not
//! the call sites").
//!
//! There are two callers for the same string:
//!   1. the backends, when they embed (`GemmaEmbedder::query_input`, …);
//!   2. the daemon **client**, which must reproduce the exact string *without
//!      loading a model* — the §9.1 cache key is the blake3 of the embedded
//!      text, so a client that decorated differently would either miss the
//!      cache on every run or, worse, key a different vector under the same
//!      slot. Two implementations of this string would be a silent quality
//!      bug, so there is one function and both paths call it.
//!
//! Deliberately not in `embedder.rs`: that file is at the 35 KB cap, and this
//! table is the part a reader most needs to find without opening a backend.

use std::path::Path;

/// Which backend's template to apply. `Stub` is raw; the two real backends
/// have different training templates and must never share one.
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Kind {
    Stub,
    Gemma,
    F2llm,
}

/// `title:` component of a document input.
///
/// `doc_title` is the backend's already-resolved mode:
///   - `""`  → raw (only f2llm; the card's document default)
///   - `file` (or anything else) → basename
///   - `parent` → `dir/file`
///
/// gemma always prefixes (there is no raw mode in its card template), which is
/// why the raw branch is gated on `Kind::F2llm` rather than on `doc_title`.
fn document_title(path: &str, doc_title: &str) -> String {
    let p = Path::new(path);
    let name = p.file_name().and_then(|s| s.to_str()).unwrap_or(path);
    match (
        p.parent().and_then(|d| d.file_name()).and_then(|s| s.to_str()),
        p.file_name().and_then(|s| s.to_str()),
    ) {
        (Some(dir), Some(file)) if doc_title == "parent" => format!("{dir}/{file}"),
        _ => name.to_string(),
    }
}

/// The exact string handed to the model for one indexed chunk.
///
/// - stub: the raw body (it is a control arm; ceremony would change nothing).
/// - gemma: `title: <name> | text: <body>` (card template, always).
/// - f2llm: raw when `doc_title` is empty (card default), else the same
///   `title: … | text: …` prefix — measured 22/26 vs 18/26 vector recall on
///   the probe corpus, which is why the shipped default is `file`
///   (`SPEC.md` §5.3).
pub fn document(kind: Kind, doc_title: &str, path: &str, body: &str) -> String {
    match kind {
        Kind::Stub => body.to_string(),
        Kind::Gemma => format!(
            "title: {} | text: {body}",
            document_title(path, doc_title)
        ),
        Kind::F2llm if doc_title.is_empty() => body.to_string(),
        Kind::F2llm => format!(
            "title: {} | text: {body}",
            document_title(path, doc_title)
        ),
    }
}

/// The exact string handed to the model for one query.
///
/// - stub: raw.
/// - gemma: `task: <task> | query: <text>`.
/// - f2llm: `Instruct: <task>\nQuery: <text>` (the newline is part of the
///   card template; the space after `Query:` too).
pub fn query(kind: Kind, query_task: &str, text: &str) -> String {
    match kind {
        Kind::Stub => text.to_string(),
        Kind::Gemma => format!("task: {query_task} | query: {text}"),
        Kind::F2llm => format!("Instruct: {query_task}\nQuery: {text}"),
    }
}

/// Ceremony resolved from the process environment, for a client that is not
/// going to build a backend. Mirrors exactly what each backend reads in its
/// constructor (`EGR_DOC_TITLE`, `EGR_QUERY_TASK`), so a daemon-served run and
/// an in-process run produce the same strings for the same flags.
pub struct Ceremony {
    kind: Kind,
    doc_title: String,
    query_task: String,
}

impl Ceremony {
    pub fn from_env(kind: Kind) -> Self {
        Self {
            kind,
            // `build_embedder`'s defaults: f2llm documents get a filename
            // prefix (measured, §5.3) and both real backends default the task
            // to "code retrieval". `cfg.apply()` has already written the
            // resolved tiers into the environment before any command runs.
            doc_title: std::env::var("EGR_DOC_TITLE").unwrap_or_else(|_| "file".to_string()),
            query_task: std::env::var("EGR_QUERY_TASK")
                .unwrap_or_else(|_| "code retrieval".to_string()),
        }
    }

    pub fn document(&self, path: &str, body: &str) -> String {
        document(self.kind, &self.doc_title, path, body)
    }

    pub fn query(&self, text: &str) -> String {
        query(self.kind, &self.query_task, text)
    }

    /// Whether `text` carries this ceremony's query prefix. Only used to tag a
    /// request `kind` for the daemon's diagnostics — the daemon applies no
    /// ceremony, so a mis-tag cannot change a vector. Stub is raw both ways, so
    /// it answers `false` (a document) and the tag is inert.
    pub fn is_query(&self, text: &str) -> bool {
        match self.kind {
            Kind::Stub => false,
            Kind::Gemma => text.starts_with(&format!("task: {} | query: ", self.query_task)),
            Kind::F2llm => text.starts_with(&format!("Instruct: {}\nQuery: ", self.query_task)),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gemma_templates_match_the_backend_contract() {
        assert_eq!(
            query(Kind::Gemma, "code retrieval", "find auth"),
            "task: code retrieval | query: find auth"
        );
        assert_eq!(
            document(Kind::Gemma, "file", "/x/auth.rs", "fn main() {}"),
            "title: auth.rs | text: fn main() {}"
        );
        assert_eq!(
            document(Kind::Gemma, "parent", "/x/auth.rs", "body"),
            "title: x/auth.rs | text: body"
        );
    }

    #[test]
    fn f2llm_raw_mode_is_the_empty_doc_title_and_the_card_query() {
        assert_eq!(document(Kind::F2llm, "", "/x/a.rs", "body"), "body");
        assert_eq!(
            document(Kind::F2llm, "file", "/x/a.rs", "body"),
            "title: a.rs | text: body"
        );
        assert_eq!(
            document(Kind::F2llm, "parent", "/x/a.rs", "body"),
            "title: x/a.rs | text: body"
        );
        assert_eq!(
            query(Kind::F2llm, "code retrieval", "q"),
            "Instruct: code retrieval\nQuery: q"
        );
    }

    #[test]
    fn stub_is_raw_for_both_directions() {
        assert_eq!(document(Kind::Stub, "file", "/x/a.rs", "body"), "body");
        assert_eq!(query(Kind::Stub, "ignored", "q"), "q");
    }

    /// The client-side `Ceremony` and the free functions must be the same
    /// function: the §9.1 cache key is blake3 of this string, so a divergence
    /// would silently change vectors for the same body.
    #[test]
    fn ceremony_from_env_matches_the_backends() {
        let _env = crate::testlock::env();
        // SAFETY: the env lock above serializes every test that reads these.
        unsafe { std::env::set_var("EGR_DOC_TITLE", "parent") };
        unsafe { std::env::set_var("EGR_QUERY_TASK", "web search") };
        let c = Ceremony::from_env(Kind::F2llm);
        assert_eq!(
            c.document("/d/a.rs", "b"),
            document(Kind::F2llm, "parent", "/d/a.rs", "b")
        );
        assert_eq!(c.query("q"), query(Kind::F2llm, "web search", "q"));
        // `is_query` must recognize exactly the string `query` produces, and
        // must not light up on a document that happens to contain the words.
        assert!(c.is_query(&c.query("find auth")));
        assert!(!c.is_query(&c.document("/x/a.rs", "Instruct: web search\nQuery: x")));
        assert!(!Ceremony::from_env(Kind::Stub).is_query("anything"));
        unsafe { std::env::remove_var("EGR_DOC_TITLE") };
        unsafe { std::env::remove_var("EGR_QUERY_TASK") };
    }
}
