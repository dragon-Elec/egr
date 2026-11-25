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
/// `Judge` is the odd one out and is deliberately present: `quick`'s rerank
/// asks a cross-encoder `(query, document)` and the pair template is ceremony
/// in exactly the same sense, so it belongs in this table rather than in
/// `quick`. See [`pair`].
/// `Debug` is required by `limits::Limits` (the resolved policy is printed in
/// refusal messages during development) — a derive on the consumer cannot work
/// without it here.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Kind {
    Stub,
    Gemma,
    F2llm,
    /// A cross-encoder JUDGE (`hs-rerank-1`). Produces no vector, so it is
    /// never an index ceremony: [`from_model_id`] can return it, but the two
    /// EMBEDDER-side entry points ([`document`], [`query`]) refuse it loudly.
    Judge,
    /// A STATIC filter (`potion-code-16m-v2`): the model2vec-style table
    /// `quick`'s stage 1 scores every chunk with. RAW BOTH WAYS — the table was
    /// trained on bare text and its tokenizer has an empty special-token
    /// template, so any prefix is content the table never saw. Never an index
    /// ceremony: stage-1 text is transient (SPEC §2.7).
    Static,
}

impl Kind {
    /// Resolve the ceremony kind from the selected backend's `model_id` —
    /// the identity the backend ITSELF chose (auto-detection included),
    /// rather than re-parsing `EGR_EMBEDDER` here. Reading the env again
    /// would break on the `auto` backend (env unset, actual backend f2llm):
    /// the digest would say `Stub` while the model decorated as f2llm, and
    /// a `--doc-title` change would be silently skipped — the exact bug
    /// this module's digest exists to close.
    pub fn from_model_id(model_id: &str) -> Self {
        if model_id.starts_with("gemma-2-q8") {
            Kind::Gemma
        } else if model_id.starts_with("f2llm-80m-q8") {
            Kind::F2llm
        } else if model_id.starts_with("hs-rerank-1") {
            Kind::Judge
        } else if model_id.starts_with("potion-code-16m") {
            Kind::Static
        } else {
            // stub-{dim} and anything unrecognized: raw bodies.
            Kind::Stub
        }
    }

    /// True when this kind decorates text that is PERSISTED in an index.
    ///
    /// The digest and every indexed-text caller is gated on this, so a judge
    /// can never contribute a chunk's text: it has no document template at
    /// all, and `document()` below errors rather than inventing one.
    pub fn is_embedder(self) -> bool {
        // `Static` is excluded EXPLICITLY, not by omission: it embeds text that
        // is never persisted, so a document digest for it would key a cache no
        // read ever consults (and a later `index` could inherit it).
        matches!(self, Kind::Stub | Kind::Gemma | Kind::F2llm)
    }

    /// Stable name for messages and the digest.
    pub fn as_str(self) -> &'static str {
        match self {
            Kind::Stub => "stub",
            Kind::Gemma => "gemma",
            Kind::F2llm => "f2llm",
            Kind::Judge => "judge",
            Kind::Static => "static",
        }
    }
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
        p.parent()
            .and_then(|d| d.file_name())
            .and_then(|s| s.to_str()),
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
        Kind::Gemma => format!("title: {} | text: {body}", document_title(path, doc_title)),
        Kind::F2llm if doc_title.is_empty() => body.to_string(),
        Kind::F2llm => format!("title: {} | text: {body}", document_title(path, doc_title)),
        // Raw, and `path`/`doc_title` are ignored on purpose: the table was
        // trained on bare text, so a filename prefix is content it never saw.
        Kind::Static => body.to_string(),
        // There is no honest document string for a judge: it scores a PAIR and
        // never contributes text to an index. A "reasonable default" here
        // would be a silent cross-encoder-vs-embedder mix-up, which is the one
        // failure this whole split exists to prevent (see `Kind::Judge`).
        Kind::Judge => unreachable!(
            "ceremony::document called for Kind::Judge — a cross-encoder has no document \
             template; this is a routing bug (a judge must never reach the index path)"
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
        // Symmetric by construction: one rule tokenizes a query and a document,
        // which is what a static filter needs.
        Kind::Static => text.to_string(),
        // Same rule as `document`: no query template exists for a pair model,
        // because hs1's whole ceremony is "the tokenizer's pair template".
        Kind::Judge => unreachable!(
            "ceremony::query called for Kind::Judge — a cross-encoder takes a PAIR; use \
             ceremony::pair with the raw query text"
        ),
    }
}

/// The JUDGE ceremony: what a cross-encoder scores.
///
/// The whole definition is **"a pair, no prefixes"**. The tokenizer's own
/// `TemplateProcessing` inserts the separators (`<bos> A <eos> B <eos>` for
/// hs1), so this returns the two RAW pieces and nothing else: a `query:` /
/// `document:` / `title:` prefix would land inside sequence A or B and be
/// scored as content, which is exactly the wrong-model ceremony the hs1 probe
/// warned about.
///
/// `path` is accepted because every caller of a document-side emitter already
/// holds it, and a future judge trained with filename context would need it —
/// but no shipped judge uses it, and this one deliberately ignores it rather
/// than inventing a prefix the model was not trained on.
///
/// **NOT part of `document_digest`, and it must never be.** The digest answers
/// "would a change force a re-embed of the index?"; a judge embeds nothing and
/// persists nothing (`quick` is a read-only path, SPEC §2.7), so there is no
/// cache entry for a judge-ceremony change to miss. Folding it in would make
/// swapping the judge look like a chunking change and force a pointless full
/// re-index — the same reasoning that keeps the model id and `--query-task`
/// out. The function exists so the pair shape has ONE definition instead of
/// one per call site.
pub fn pair(kind: Kind, q: &str, path: &str, body: &str) -> (String, String) {
    match kind {
        Kind::Stub => (q.to_string(), body.to_string()),
        Kind::Gemma | Kind::F2llm => {
            // An EMBEDDER used as a judge: the rerank then scores the same
            // decorated strings the index stores, which is what `--judge
            // f2llm` (the rollback) means. Documented, not silently shared —
            // the caller names the judge in its JSON.
            (
                query(
                    kind,
                    &std::env::var("EGR_QUERY_TASK").unwrap_or_default(),
                    q,
                ),
                document(
                    kind,
                    &std::env::var("EGR_DOC_TITLE").unwrap_or_default(),
                    path,
                    body,
                ),
            )
        }
        Kind::Judge => (q.to_string(), body.to_string()),
        // Not a judge, but symmetric: a pair scored by it is the two raw halves.
        Kind::Static => (q.to_string(), body.to_string()),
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

    /// The judge's pair ceremony — see [`pair`]. Present so a caller that
    /// holds a `Ceremony` does not re-derive the env it already resolved.
    pub fn pair(&self, query: &str, path: &str, body: &str) -> (String, String) {
        pair(self.kind, query, path, body)
    }

    /// Effective doc_title as resolved from the environment — the value the
    /// digest needs. Private on purpose: outside this module the digest is the
    /// only sanctioned way to consume it, so nobody can “almost reproduce”
    /// the ceremony identity half-way.
    pub(crate) fn doc_title_for_digest(&self) -> String {
        self.doc_title.clone()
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
            // A judge is pair-shaped: it has no single-string query form, so
            // nothing can carry its query prefix (`is_query` is a daemon
            // diagnostics tag; the honest answer for a pair is "neither").
            Kind::Judge => false,
            // A raw document and a raw query are the same string shape, so no
            // prefix can identify a query; the tag is inert.
            Kind::Static => false,
        }
    }
}

/// The DOCUMENT ceremony digest: blake3 over every index-side input that
/// decides what text the embedder sees or where chunk boundaries fall.
///
/// ONE SOURCE OF TRUTH — this is the point of the fix (the §9.1 cache key
/// was already correct *by construction*, but a file-level skip above it
/// compared only (path,size,mtime,body-hash), so `egr index
/// --chunk-max-chars 500` on a warm root silently re-used the old chunking
/// and exited 0). The rule: **every knob that can change a chunk's text or
/// its boundaries MUST be added here, and only here.** A future flag that
/// shapes document input must appear in `document_digest` or it inherits this
/// same bug.
///
/// Inputs (all read AFTER `Config::apply()` resolves flag/env/file tiers
/// into the environment, so the digest is the *effective* value — the same
/// one the chunker and the backends act on):
///   - doc-title mode (none|file|parent) — EGR_DOC_TITLE — changes the
///     embedded text via `chunk_input` on the real backends. It is folded
///     in UNCONDITIONALLY, even for the stub where it is provably inert:
///     whether a knob is inert is backend-internal knowledge, and a skip
///     layer that re-derived it would be a second source of truth. The
///     conservative rule (re-index; the §9.1 cache then re-serves provably
///     identical embeddings for free) is both honest and self-correcting.
///   - `EGR_CHUNK_MAX_CHARS` whole-chunk cap — moves chunk boundaries.
///   - `EGR_CHUNK_OVERLAP_LINES` — moves chunk boundaries.
///
/// Deliberately NOT inputs:
///   - `query_task`: it is query-side ceremony only. Documents embedded
///     under different `--query-task` values are byte-identical — including
///     it would force a pointless full re-embed whenever a user tunes their
///     query instruction after indexing. The search-time contract is
///     handled by `commands::search` (`index_query_task` + a visible
///     warning on mismatch).
///   - `model_id`: stored as its own `meta` row and gated separately
///     (`Store::init` hard-errors on a model swap); folding it here would
///     double-key the same invalidation.
///   - `quick`'s candidate-selection knobs (`--union-cap`, `--static-depth`,
///     `--bm25-quota`): they only decide WHICH chunks are considered, never
///     the text of an embedded chunk, so they cannot change a persisted
///     vector. Including them would force a pointless full re-embed whenever
///     a user retunes ranking. **Do NOT add them.**
///   - `quick`'s `--rerank-slice-words`: it DOES change text reaching the
///     embedder (reranker slices are embedded), so by the rule above it would
///     belong here — EXCEPT `quick` is a no-index, read-only path (SPEC §2.7):
///     slices feed one transient in-memory `embed_batch`, nothing is
///     persisted, and the daemon keeps no per-text cache across requests
///     (`daemon/mod.rs`), so there is no cache key a change could miss. It is
///     therefore exempt ONLY for as long as quick persists nothing; if a
///     future change persists a rerank slice, move it into the input list
///     below AND bump the version prefix.
///
/// A JUDGE ([`Kind::Judge`]) never appears in this digest. It embeds nothing
/// and persists nothing, so there is no cache entry a judge change could miss;
/// folding it in would make `--judge` look like a chunking change and force a
/// pointless full re-index. The refusal is explicit rather than an ignore: a
/// caller that asks for the digest OF a judge is confused about roles.
///
/// Version tag: a digest input list that changes shape (new knob, changed
/// default) MUST bump this prefix so an index built one commit earlier is
/// re-embedded even when every resolved knob happens to compare equal —
/// the list itself is part of the identity, not just the values.
pub fn document_digest(kind: Kind) -> String {
    // The `Ceremony::from_env` resolution IS the single source of truth for
    // the effective doc_title (same env read, same default). Whether
    // doc_title actually decorates is the backend's business (f2llm/gemma
    // prefix, stub embeds raw — see the comment above for why the digest
    // includes it regardless).
    assert!(
        kind.is_embedder(),
        "ceremony::document_digest asked for a non-index kind ({:?}): neither a \
         cross-encoder nor a static filter persists text, so neither may key an index \
         digest",
        kind
    );
    let c = Ceremony::from_env(kind);
    // chunk_max_chars / chunk_overlap_lines: mirror the chunker's fallbacks
    // exactly, because the digest must answer what the CHUNKER did, not
    // what the user typed. These are the chunker's private readers, so this
    // is still one definition per knob — but the duplication is only of the
    // fallback constants, and a future third chunker knob must be added
    // here (see the module rule above).
    let cap = std::env::var("EGR_CHUNK_MAX_CHARS")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
        .filter(|n| (500..=20_000).contains(n))
        .unwrap_or(crate::chunker::CHUNK_MAX_CHARS);
    let overlap = std::env::var("EGR_CHUNK_OVERLAP_LINES")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
        .filter(|n| (0..=20).contains(n))
        .unwrap_or(crate::chunker::CHUNK_OVERLAP_LINES);
    let key = format!(
        "egr-doc-ceremony-v1|kind={}|doc_title={}|chunk_max_chars={cap}|chunk_overlap_lines={overlap}",
        kind.as_str(),
        c.doc_title_for_digest(),
    );
    blake3::hash(key.as_bytes()).to_hex().to_string()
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

    /// A static filter is raw both ways and is NOT an index ceremony: stage-1
    /// text is transient (SPEC §2.7), so a digest for it would key a cache that
    /// nothing reads. Asking is a routing bug and asserts.
    #[test]
    fn static_is_raw_and_has_no_digest() {
        assert_eq!(document(Kind::Static, "parent", "/x/a.rs", "body"), "body");
        assert_eq!(query(Kind::Static, "code retrieval", "q"), "q");
        assert_eq!(
            pair(Kind::Static, "q", "/x/a.rs", "body"),
            ("q".to_string(), "body".to_string())
        );
        assert!(!Kind::Static.is_embedder());
        assert_eq!(Kind::Static.as_str(), "static");
        assert!(matches!(
            Kind::from_model_id("potion-code-16m-v2:abc:def"),
            Kind::Static
        ));
    }

    #[test]
    #[should_panic(expected = "neither a cross-encoder nor a static filter persists text")]
    fn document_digest_refuses_a_static_filter() {
        let _ = document_digest(Kind::Static);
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

    /// The digest inputs: every knob that moves chunk text or boundaries
    /// must change the digest, and the query task must NOT (it is
    /// search-side; see `document_digest`). Held under the env lock because
    /// the digest reads three process-global variables.
    #[test]
    fn document_digest_tracks_ceremony_knobs_not_query_task() {
        let _env = crate::testlock::env();
        unsafe { std::env::remove_var("EGR_DOC_TITLE") };
        unsafe { std::env::remove_var("EGR_CHUNK_MAX_CHARS") };
        unsafe { std::env::remove_var("EGR_CHUNK_OVERLAP_LINES") };
        unsafe { std::env::remove_var("EGR_QUERY_TASK") };
        let base = document_digest(Kind::F2llm);

        // Each knob alone must invalidate.
        unsafe { std::env::set_var("EGR_DOC_TITLE", "parent") };
        let d = document_digest(Kind::F2llm);
        assert_ne!(d, base, "doc_title change must change the digest");
        unsafe { std::env::set_var("EGR_DOC_TITLE", "none") };
        assert_ne!(document_digest(Kind::F2llm), base);
        assert_ne!(document_digest(Kind::F2llm), d);
        unsafe { std::env::remove_var("EGR_DOC_TITLE") };
        assert_eq!(
            document_digest(Kind::F2llm),
            base,
            "restored env = restored digest"
        );

        unsafe { std::env::set_var("EGR_CHUNK_MAX_CHARS", "500") };
        let cap = document_digest(Kind::F2llm);
        assert_ne!(cap, base, "chunk cap change must change the digest");
        // Out-of-range values fall back exactly like the chunker (invalid =
        // default = base digest); the digest mirrors the chunker, not the argv.
        unsafe { std::env::set_var("EGR_CHUNK_MAX_CHARS", "499") };
        assert_eq!(
            document_digest(Kind::F2llm),
            base,
            "an invalid cap the chunker ignores must not change the digest"
        );
        unsafe { std::env::remove_var("EGR_CHUNK_MAX_CHARS") };

        unsafe { std::env::set_var("EGR_CHUNK_OVERLAP_LINES", "3") };
        assert_ne!(
            document_digest(Kind::F2llm),
            base,
            "overlap change must change the digest"
        );
        unsafe { std::env::set_var("EGR_CHUNK_OVERLAP_LINES", "99") };
        assert_eq!(
            document_digest(Kind::F2llm),
            base,
            "an out-of-range overlap the chunker clamps away must not change the digest"
        );
        unsafe { std::env::remove_var("EGR_CHUNK_OVERLAP_LINES") };

        // Query task is search-side: no re-embed when it changes.
        unsafe { std::env::set_var("EGR_QUERY_TASK", "web search") };
        assert_eq!(
            document_digest(Kind::F2llm),
            base,
            "query_task must NOT be in the document digest (it shapes queries, not documents)"
        );
        unsafe { std::env::remove_var("EGR_QUERY_TASK") };

        // Backend kind: different templates are different identities even
        // with identical knobs.
        assert_ne!(document_digest(Kind::Gemma), base);
        // And from_model_id resolves the kind of every shipped model_id shape.
        assert!(matches!(Kind::from_model_id("stub-256"), Kind::Stub));
        assert!(matches!(
            Kind::from_model_id("f2llm-80m-q8:abc:def"),
            Kind::F2llm
        ));
        assert!(matches!(
            Kind::from_model_id("gemma-2-q8:abc:def"),
            Kind::Gemma
        ));
        // Unrecognized model ids (future backends) conservatively digest as
        // Stub — the model swap gate blocks the dangerous direction anyway
        // (a real backend embedding under a Stub digest would collide with
        // an actual stub only on a same-named token, and the gate refuses to
        // mix any two model ids).
        assert!(matches!(Kind::from_model_id("future-m8:abc"), Kind::Stub));
        // Plus the "always included, even for stub" rule: a doc-title change
        // invalidates on the stub too — whether a knob is inert is the
        // BACKEND's secret, and the skip layer must not re-derive it.
        let stub_base = document_digest(Kind::Stub);
        unsafe { std::env::set_var("EGR_DOC_TITLE", "parent") };
        assert_ne!(
            document_digest(Kind::Stub),
            stub_base,
            "doc_title must invalidate even where the backend ignores it"
        );
        unsafe { std::env::remove_var("EGR_DOC_TITLE") };
    }
}
