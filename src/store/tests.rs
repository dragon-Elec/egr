// Test module for the store. Moved verbatim from the former 62 KB
// store.rs (pure split); only visibility plumbing was added, no test
// logic, names or assertions changed.

    use super::*;
    use crate::embedder::{Embedder, StubEmbedder};


    /// Test double: StubEmbedder core + counters (max embed_batch width,
    /// total texts asked to embed, embed_batch call count) + the two knobs
    /// the cache key depends on (SPEC §9.1): document ceremony (none = raw
    /// body, file = `title: <path> | text: <body>`, mirroring f2llm/gemma)
    /// and a model_id override (a different model must never be served
    /// another model's vectors). One double, not a parallel one.
    struct CountingEmb {
        inner: StubEmbedder,
        max_batch: usize,
        texts_seen: usize,
        calls: usize,
        /// When true, apply `title: <path> | text: <body>` ceremony like
        /// f2llm/gemma (SPEC §5); when false, raw body like the stub.
        /// This is the knob the §9.1 cache key tracks.
        doc_title: bool,
        /// Override model_id (default: the stub's own) — a different model
        /// must never be served another model's vectors.
        model_override: Option<String>,
    }

    impl CountingEmb {
        fn raw(dim: u32) -> Self {
            Self {
                inner: StubEmbedder::new(dim),
                max_batch: 0,
                texts_seen: 0,
                calls: 0,
                doc_title: false,
                model_override: None,
            }
        }
    }

    impl Embedder for CountingEmb {
        fn dim(&self) -> u32 {
            self.inner.dim()
        }
        fn model_id(&self) -> &str {
            self.model_override.as_deref().unwrap_or_else(|| self.inner.model_id())
        }
        fn chunk_input(&self, path: &str, body: &str) -> String {
            if self.doc_title {
                format!("title: {path} | text: {body}")
            } else {
                self.inner.chunk_input(path, body)
            }
        }
        fn embed_batch(&mut self, texts: &[String]) -> anyhow::Result<Vec<Vec<f32>>> {
            if texts.len() > self.max_batch {
                self.max_batch = texts.len();
            }
            self.texts_seen += texts.len();
            self.calls += 1;
            self.inner.embed_batch(texts)
        }
    }

    #[test]
    fn streaming_rebuild_bounded_and_matches_write_vectors() {
        let dir = std::env::temp_dir().join("egr-test-stream");
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let mut emb = CountingEmb::raw(8);
        let mut st = Store::open(&dir, emb.model_id(), 8).unwrap();
        let rows: Vec<ChunkRow> = (0..200)
            .map(|i| ChunkRow {
                path: "f.txt".into(),
                start_line: i as u32,
                end_line: i as u32,
                hash: format!("h{i}"),
                body: format!("body {i}"),
            })
            .collect();
        st.replace_file("f.txt", 10, 1, "hash", &stub_cer(), &rows).unwrap();

        rebuild_vectors_streaming(&st, &mut emb, VecBatch::MAX).unwrap();
        assert!(emb.max_batch <= 64, "max batch {}", emb.max_batch);

        // Compare against write_vectors using the same vectors.
        let mut all_vecs: Vec<Vec<f32>> = Vec::new();
        let mut all_ids: Vec<i64> = Vec::new();
        let mut off = 0usize;
        loop {
            let page = st.chunk_page(off, 64).unwrap();
            if page.is_empty() {
                break;
            }
            let texts: Vec<String> = page.iter().map(|(_, b)| b.clone()).collect();
            let vs = emb.inner.embed_batch(&texts).unwrap();
            all_vecs.extend(vs);
            for (id, _) in &page {
                all_ids.push(*id);
            }
            off += page.len();
        }
        let other = dir.join("other.bin");
        write_vectors(&other, 8, &all_vecs, &all_ids, emb.model_id()).unwrap();
        assert_eq!(
            std::fs::read(&st.vec_path).unwrap(),
            std::fs::read(&other).unwrap()
        );

        let vi = crate::search::VectorIndex::open(&st.vec_path).unwrap();
        assert_eq!(vi.count, 200);
    }

    #[test]
    fn row_copy_drop_rebuild() {
        let dir = std::env::temp_dir().join("egr-test-dropcopy");
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let mut emb = CountingEmb::raw(8);
        let mut st = Store::open(&dir, emb.model_id(), 8).unwrap();
        // two files
        let a_rows: Vec<ChunkRow> = (0..25)
            .map(|i| ChunkRow {
                path: "a.txt".into(),
                start_line: i as u32,
                end_line: i as u32,
                hash: format!("h{i}"),
                body: format!("body {i}"),
            })
            .collect();
        let b_rows: Vec<ChunkRow> = (25..50)
            .map(|i| ChunkRow {
                path: "b.txt".into(),
                start_line: i as u32,
                end_line: i as u32,
                hash: format!("h{i}"),
                body: format!("body {i}"),
            })
            .collect();
        st.replace_file("a.txt", 10, 1, "ha", &stub_cer(), &a_rows).unwrap();
        st.replace_file("b.txt", 10, 1, "hb", &stub_cer(), &b_rows).unwrap();
        rebuild_vectors_streaming(&st, &mut emb, VecBatch::MAX).unwrap();
        // drop a.txt
        st.delete_path("a.txt").unwrap();
        rebuild_vectors_from_db(&st).unwrap();
        let vi = crate::search::VectorIndex::open(&st.vec_path).unwrap();
        assert_eq!(vi.count as usize, st.count().unwrap() as usize);
        assert_eq!(vi.count, 25);
    }

    /// The digest the stub backend would stamp — the same value
    /// `ceremony::document_digest(Kind::Stub)` produces under whatever env
    /// the test process has (the stub ignores doc_title, folds only the
    /// chunker knobs; see `document_digest`). Store tests use the stub, so
    /// this is the honest digest for every `replace_file` here.
    fn stub_cer() -> String {
        crate::ceremony::document_digest(crate::ceremony::Kind::Stub)
    }

    #[test]
    fn file_unchanged_detects_hash_change() {
        let dir = std::env::temp_dir().join("egr-test-filehash");
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let st = Store::open(&dir, "stub-8", 8).unwrap();
        st.db
            .execute(
                "INSERT INTO files(path,size,mtime,hash,ceremony) VALUES ('p',10,1,'h',?1)",
                rusqlite::params![stub_cer()],
            )
            .unwrap();
        assert!(st.file_unchanged("p", 10, 1, "h", &stub_cer()).unwrap());
        assert!(!st.file_unchanged("p", 10, 1, "h2", &stub_cer()).unwrap());
        assert!(!st.file_unchanged("p", 11, 1, "h", &stub_cer()).unwrap());
        assert!(!st.file_unchanged("p", 10, 2, "h", &stub_cer()).unwrap());
        assert!(!st.file_unchanged("q", 10, 1, "h", &stub_cer()).unwrap());
        // A different ceremony digest with identical content is a MISS —
        // the identity fix: the digest rides in the skip key, not just in
        // the §9.1 cache key below it.
        assert!(
            !st.file_unchanged("p", 10, 1, "h", "some-other-ceremony").unwrap(),
            "a ceremony change with identical content must re-embed"
        );
    }

    /// Migration safety: a row written by a pre-0.8.0 binary has NULL in
    /// `ceremony`. NULL must read as "unknown", never "matches" — a
    /// confident skip over a row whose inputs cannot be named is exactly
    /// the bug this fix closes. `IS ?` gives NULL-that behaviour; `= ?`
    /// would make the row compare unequal to every digest (a miss) but for
    /// the WRONG reason and with the wrong precedence if anyone ever
    /// "fixed" it to `IS NULL` matching.
    #[test]
    fn old_row_without_ceremony_is_a_miss() {
        let dir = std::env::temp_dir().join("egr-test-filehash-null");
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let st = Store::open(&dir, "stub-8", 8).unwrap();
        st.db
            .execute(
                "INSERT INTO files(path,size,mtime,hash,ceremony) VALUES ('p',10,1,'h',NULL)",
                [],
            )
            .unwrap();
        assert!(
            !st.file_unchanged("p", 10, 1, "h", &stub_cer()).unwrap(),
            "a NULL ceremony row must be a miss (unknown inputs), never a skip"
        );
        // And re-indexing heals it: replace_file upserts the digest, so the
        // SAME row now skips honestly on the next identical run.
        let mut st = st;
        st.replace_file("p", 10, 1, "h", &stub_cer(), &rows_for("p", &["body"]))
            .unwrap();
        assert!(
            st.file_unchanged("p", 10, 1, "h", &stub_cer()).unwrap(),
            "after re-indexing, the digest is stamped and the cheap path returns"
        );
    }

    #[test]
    fn fts_query_sanitizes_punctuation() {
        // §9.7: punctuation must never reach FTS5 as syntax. Every token is a
        // QUOTED PREFIX term — the star goes outside the quotes, because inside
        // them it is a literal character (verified against FTS5 porter
        // unicode61: `"getuser*"` matches nothing, `"getuser"*` matches
        // `getUserById`). Quoting still neutralises keywords.
        assert_eq!(fts_query("html.parser"), "\"html\"* \"parser\"*");
        assert_eq!(fts_query("on-call"), "\"on\"* \"call\"*");
        assert_eq!(
            fts_query("registry.example.com"),
            "\"registry\"* \"example\"* \"com\"*"
        );
        // FTS5 keywords are neutralised by quoting
        assert_eq!(fts_query("AND OR NOT"), "\"AND\"* \"OR\"* \"NOT\"*");
        assert_eq!(fts_query("NEAR(a b)"), "\"NEAR\"* \"a\"* \"b\"*");
        assert_eq!(fts_query("access_token"), "\"access_token\"*");
        // no word characters → no lexical leg
        assert_eq!(fts_query("..."), "");
        assert_eq!(fts_query("   "), "");
        // Every `*` sits AFTER its closing quote: a star that got swallowed
        // inside the quotes would silently match nothing at all.
        for out in [
            fts_query("getUser Http AND"),
            fts_query("a.b.c"),
            fts_query("x"),
        ] {
            assert!(
                !out.contains("*\""),
                "prefix star must follow the closing quote, got {out:?}"
            );
        }
    }

    /// resolve() must hand back the chunk's END line too: a chunk is up to
    /// 2000 chars / ~120 lines, and start_line alone put readers ~119 lines
    /// away from the text that matched.
    #[test]
    fn line_end_is_emitted() {
        let dir = std::env::temp_dir().join("egr-test-resolve-lines");
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let st = Store::open(&dir, "stub-8", 8).unwrap();
        let mut st = st;
        // rows_for stamps end_line = start_line (single-line convention), so
        // derive real spans here: chunk bodies of 5 and 2 lines starting at
        // 1 and 6, the same shape the chunker emits (1-based, contiguous).
        let mut rows = rows_for("multi.txt", &[
            "alpha\nbeta\ngamma\ndelta\nepsilon",
            "zeta\neta",
        ]);
        rows[0].start_line = 1;
        rows[0].end_line = 5;
        rows[1].start_line = 6;
        rows[1].end_line = 7;
        st.replace_file("multi.txt", 10, 1, "h", &stub_cer(), &rows).unwrap();
        let ids: Vec<i64> = {
            let mut q = st.db.prepare("SELECT id FROM chunks ORDER BY start_line").unwrap();
            let rows = q.query_map([], |r| r.get(0)).unwrap();
            rows.map(|r| r.unwrap()).collect()
        };
        let got = st.resolve(&ids).unwrap();
        assert_eq!(got.len(), 2);
        // Chunk 1: lines 1..=5. Chunk 2: lines 6..=7 (1-based, contiguous).
        assert_eq!(got[0], (ids[0], "multi.txt".to_string(), 1, 5), "got: {:?}", got[0]);
        assert_eq!(got[1], (ids[1], "multi.txt".to_string(), 6, 7), "got: {:?}", got[1]);
        assert!(got[0].3 > got[0].2, "end must exceed start for a multi-line chunk");
    }

    // ------------------------------------------------------------------
    // SPEC §9.1: embedding cache. Key = blake3 of the EMBEDDED text
    // (ceremony applied), gated by model_id + dim. Store-level doubles
    // only, driven through the public API.
    // ------------------------------------------------------------------

    /// Chunk rows with real body hashes, mirroring what cmd_index stores.
    fn rows_for(path: &str, bodies: &[&str]) -> Vec<ChunkRow> {
        bodies
            .iter()
            .enumerate()
            .map(|(i, b)| ChunkRow {
                path: path.into(),
                start_line: i as u32,
                end_line: i as u32,
                hash: blake3::hash(b.as_bytes()).to_hex().to_string(),
                body: (*b).to_string(),
            })
            .collect()
    }

    #[test]
    fn cache_hit_second_run_embeds_nothing() {
        // A warm re-index of identical content must embed zero chunks. The
        // second rebuild runs against a re-opened Store — the cache lives
        // in the DB, not in process memory.
        let dir = std::env::temp_dir().join("egr-test-cache-warm");
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let mut st = Store::open(&dir, "stub-8", 8).unwrap();
        st.replace_file(
            "a.txt",
            1,
            1,
            "fa",
            &stub_cer(),
            &rows_for("a.txt", &["alpha body", "beta body"]),
        )
        .unwrap();
        {
            let mut emb = CountingEmb::raw(8);
            let s = rebuild_vectors_cached(&st, &mut emb, VecBatch::MAX, None).unwrap();
            assert_eq!(s.hits, 0, "cold run must be all misses");
            assert_eq!(s.misses, 2);
            assert_eq!(emb.texts_seen, 2, "cold run embeds every chunk");
        }
        // Same content restored (new file row, identical chunk bodies).
        st.replace_file(
            "a.txt",
            1,
            2,
            "fb",
            &stub_cer(),
            &rows_for("a.txt", &["alpha body", "beta body"]),
        )
        .unwrap();
        let mut emb = CountingEmb::raw(8);
        let s = rebuild_vectors_cached(&st, &mut emb, VecBatch::MAX, None).unwrap();
        assert_eq!(s.misses, 0, "warm run must embed nothing, got {} misses", s.misses);
        assert_eq!(s.hits, 2, "warm run serves every chunk from cache");
        assert_eq!(emb.texts_seen, 0, "model must not see any text on a warm run");
        assert_eq!(emb.calls, 0, "embed_batch must not be invoked at all");
    }

    #[test]
    fn cache_miss_on_changed_text() {
        let dir = std::env::temp_dir().join("egr-test-cache-edit");
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let mut st = Store::open(&dir, "stub-8", 8).unwrap();
        st.replace_file("a.txt", 1, 1, "fa", &stub_cer(), &rows_for("a.txt", &["one", "two", "three"]))
            .unwrap();
        {
            let mut emb = CountingEmb::raw(8);
            rebuild_vectors_cached(&st, &mut emb, VecBatch::MAX, None).unwrap();
            assert_eq!(emb.texts_seen, 3);
        }
        // one chunk's body changes -> only that one misses
        st.replace_file(
            "a.txt",
            1,
            2,
            "fb",
            &stub_cer(),
            &rows_for("a.txt", &["one", "two changed", "three"]),
        )
        .unwrap();
        let mut emb = CountingEmb::raw(8);
        let s = rebuild_vectors_cached(&st, &mut emb, VecBatch::MAX, None).unwrap();
        assert_eq!(s.misses, 1, "only the edited chunk must miss");
        assert_eq!(s.hits, 2, "unchanged chunks stay cached");
        assert_eq!(emb.texts_seen, 1, "only the edited chunk reaches the model");
    }

    #[test]
    fn cache_misses_on_path_change_with_file_ceremony() {
        // The key must track what the model is SHOWN. With `title: <file>`
        // ceremony (f2llm/gemma default, SPEC §5), the same body under a
        // different path is a DIFFERENT embedded text, hence a different
        // key: serving the cached vector would be a stale-vector bug.
        let dir = std::env::temp_dir().join("egr-test-cache-renamed");
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let mut st = Store::open(&dir, "stub-8", 8).unwrap();
        st.replace_file("a.txt", 1, 1, "fa", &stub_cer(), &rows_for("a.txt", &["same body"]))
            .unwrap();
        {
            let mut emb = CountingEmb {
                doc_title: true,
                ..CountingEmb::raw(8)
            };
            rebuild_vectors_cached(&st, &mut emb, VecBatch::MAX, None).unwrap();
            assert_eq!(emb.texts_seen, 1);
        }
        // same body, different path, same file-title ceremony
        st.replace_file("b.txt", 1, 1, "fb", &stub_cer(), &rows_for("b.txt", &["same body"]))
            .unwrap();
        let mut emb = CountingEmb {
            doc_title: true,
            ..CountingEmb::raw(8)
        };
        let s = rebuild_vectors_cached(&st, &mut emb, VecBatch::MAX, None).unwrap();
        assert_eq!(
            s.misses, 1,
            "path change with file-title ceremony must MISS: the embedded text \
             changed ('title: b.txt | …' vs 'title: a.txt | …') — a hit would be \
             a stale vector"
        );
        assert_eq!(s.hits, 1, "the original path's chunk stays cached");
        assert_eq!(emb.texts_seen, 1, "the renamed chunk must be re-embedded");
    }

    #[test]
    fn cache_hits_on_path_change_when_ceremony_is_none() {
        // Same scenario with raw ceremony: the model is shown the body
        // alone, so the renamed file's chunk is the SAME embedded text and
        // must HIT. Together with the file-ceremony test above this pins
        // the real rule: the key tracks the embedded text — not the body,
        // not the path.
        let dir = std::env::temp_dir().join("egr-test-cache-renamed-raw");
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let mut st = Store::open(&dir, "stub-8", 8).unwrap();
        st.replace_file("a.txt", 1, 1, "fa", &stub_cer(), &rows_for("a.txt", &["same body"]))
            .unwrap();
        {
            let mut emb = CountingEmb::raw(8); // doc_title = false
            rebuild_vectors_cached(&st, &mut emb, VecBatch::MAX, None).unwrap();
            assert_eq!(emb.texts_seen, 1);
        }
        st.replace_file("b.txt", 1, 1, "fb", &stub_cer(), &rows_for("b.txt", &["same body"]))
            .unwrap();
        let mut emb = CountingEmb::raw(8);
        let s = rebuild_vectors_cached(&st, &mut emb, VecBatch::MAX, None).unwrap();
        assert_eq!(
            s.misses, 0,
            "same body + raw ceremony must HIT even after a rename: the model \
             sees the identical string"
        );
        assert_eq!(s.hits, 2, "both chunks served from cache");
        assert_eq!(emb.texts_seen, 0);
    }

    #[test]
    fn cache_misses_on_model_id_change() {
        // The key does not encode the model: model_id (which hashes weights
        // AND tokenizer, SPEC §5.5) gates every probe. A row stored under a
        // different model_id is a miss even though the key matches.
        let dir = std::env::temp_dir().join("egr-test-cache-model");
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let mut st = Store::open(&dir, "stub-8", 8).unwrap();
        st.replace_file("a.txt", 1, 1, "fa", &stub_cer(), &rows_for("a.txt", &["some body"]))
            .unwrap();
        {
            let mut emb = CountingEmb::raw(8);
            rebuild_vectors_cached(&st, &mut emb, VecBatch::MAX, None).unwrap();
        }
        let mut emb = CountingEmb {
            model_override: Some("stub-8-other:abcdef0123456789:fedcba9876543210".into()),
            ..CountingEmb::raw(8)
        };
        let s = rebuild_vectors_cached(&st, &mut emb, VecBatch::MAX, None).unwrap();
        assert_eq!(
            s.misses, 1,
            "a cache row stored under a different model_id must MISS — the key \
             does not encode the model"
        );
        assert_eq!(s.hits, 0);
        assert_eq!(emb.texts_seen, 1, "the chunk must be re-embedded for the new model");
    }

    #[test]
    fn cache_dim_mismatch_is_a_miss() {
        // Belt and braces: even a short-dim row under a valid key and
        // model_id must never be served.
        let dir = std::env::temp_dir().join("egr-test-cache-dimmismatch");
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let mut st = Store::open(&dir, "stub-8", 8).unwrap();
        st.replace_file("a.txt", 1, 1, "fa", &stub_cer(), &rows_for("a.txt", &["dim probe body"]))
            .unwrap();
        {
            let mut emb = CountingEmb::raw(8);
            rebuild_vectors_cached(&st, &mut emb, VecBatch::MAX, None).unwrap();
        }
        // Corrupt the stored row's dim (key and model_id stay plausible).
        st.db.execute("UPDATE chunk_vectors SET dim = dim - 1", []).unwrap();
        let mut emb = CountingEmb::raw(8);
        let s = rebuild_vectors_cached(&st, &mut emb, VecBatch::MAX, None).unwrap();
        assert_eq!(
            s.misses, 1,
            "a dim-mismatched cache row must be treated as a miss, never served"
        );
        assert_eq!(s.hits, 0);
        assert_eq!(emb.texts_seen, 1);
    }

    #[test]
    fn vector_file_is_byte_identical_cached_vs_uncached() {
        // The regression that matters most (SPEC §3/§9.1): the cached path
        // must produce EXACTLY the bytes the uncached path produces for
        // the same DB and embedder. If not, the cache changed semantics —
        // row order, scales or quantization — and every downstream reader
        // (drop's row-copy, search) would see a different artifact.
        let make = |name: &str| {
            let dir = std::env::temp_dir().join(format!("egr-test-cache-bytes-{name}"));
            let _ = std::fs::remove_dir_all(&dir);
            std::fs::create_dir_all(&dir).unwrap();
            let mut st = Store::open(&dir, "stub-8", 8).unwrap();
            // 37 rows — prime-ish, so batch 7 pages end mid-corpus and the
            // warm run's hit/miss interleaving is exercised too.
            let bodies: Vec<String> = (0..37u32).map(|i| format!("body text {i}")).collect();
            let refs: Vec<&str> = bodies.iter().map(String::as_str).collect();
            st.replace_file("a.txt", 1, 1, "fa", &stub_cer(), &rows_for("a.txt", &refs))
                .unwrap();
            st
        };
        let st_unc = make("unc");
        let mut emb_unc = CountingEmb::raw(8);
        rebuild_vectors_streaming(&st_unc, &mut emb_unc, 7).unwrap();

        let st_cache = make("cach");
        let mut emb_cache = CountingEmb::raw(8);
        let s = rebuild_vectors_cached(&st_cache, &mut emb_cache, 7, None).unwrap();
        assert_eq!(s.hits + s.misses, 37);
        // Run cached twice: the second run is the warm path and must
        // reproduce the same bytes too.
        let s2 = rebuild_vectors_cached(&st_cache, &mut emb_cache, 7, None).unwrap();
        assert_eq!(s2.misses, 0, "second cached run must be all hits");

        let a = std::fs::read(&st_unc.vec_path).unwrap();
        let b = std::fs::read(&st_cache.vec_path).unwrap();
        assert_eq!(a, b, "cached and uncached vector files must be byte-identical");
    }

    // ------------------------------------------------------------------
    // BUG 3: prefix terms — partial camelCase identifiers must be findable
    // lexically. Punctuation safety (above) is preserved by keeping the
    // quotes; the star is what makes a partial token a match.
    // ------------------------------------------------------------------

    /// Insert bodies and return the store, ready for FTS queries.
    fn fts_store(tag: &str, bodies: &[&str]) -> (Store, Vec<i64>) {
        let dir = std::env::temp_dir().join(format!("egr-test-fts-{tag}"));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let mut st = Store::open(&dir, "stub-8", 8).unwrap();
        st.replace_file("a.js", 1, 1, "h", &stub_cer(), &rows_for("a.js", bodies))
            .unwrap();
        let ids: Vec<i64> = {
            let mut q = st.db.prepare("SELECT id FROM chunks ORDER BY id").unwrap();
            q.query_map([], |r| r.get(0)).unwrap().map(|r| r.unwrap()).collect()
        };
        (st, ids)
    }

    fn hit_ids(st: &Store, raw: &str) -> Vec<i64> {
        crate::search::lexical_hits(&st.db, &fts_query(raw), None, 20)
            .unwrap()
            .into_iter()
            .map(|(id, _)| id)
            .collect()
    }

    /// `getUser` must find `getUserById`: whole-token matching made every
    /// camelCase fragment unpickable, which is the exact opposite of what an
    /// identifier search is for.
    #[test]
    fn camel_case_prefix_hits_lexically() {
        let (st, ids) = fts_store(
            "camel",
            &[
                "function getUserById(id) { return db.users.find(id); }",
                "class HttpApiClient { request() {} }",
                "unrelated prose about aardvarks",
            ],
        );
        assert_eq!(hit_ids(&st, "getUser"), vec![ids[0]], "getUser -> getUserById");
        assert_eq!(hit_ids(&st, "Http"), vec![ids[1]], "Http -> HttpApiClient");
        // Lowercase partial of the lowercased token.
        assert_eq!(hit_ids(&st, "getuser"), vec![ids[0]]);
        assert_eq!(hit_ids(&st, "getuserbyid"), vec![ids[0]], "full token still matches");
        // A token that is a prefix of nothing returns nothing — not everything.
        assert!(hit_ids(&st, "zzzzq").is_empty());
    }

    /// FTS5 keywords must stay inert: quoted, they are terms; with the prefix
    /// star appended they are still terms (no syntax error, no match).
    #[test]
    fn keyword_only_query_is_inert() {
        let (st, _ids) = fts_store("kw", &["alpha beta gamma", "plain words only"]);
        for kw in ["AND", "NOT", "OR", "NEAR", "near"] {
            // Must not error, and must not match anything: no row contains the
            // word, and quoting prevents the keyword from acting as syntax.
            let got = hit_ids(&st, kw);
            assert!(
                got.is_empty(),
                "keyword {kw:?} must be inert, got {got:?}"
            );
        }
    }

    /// Porter stemming still applies through the prefix form: `running` finds
    /// `runs` because the INDEX side is stemmed and `"run"*` covers the stem.
    #[test]
    fn porter_stemming_survives_prefix_terms() {
        let (st, ids) = fts_store("porter", &["the worker runs nightly", "nothing relevant"]);
        assert_eq!(hit_ids(&st, "running"), vec![ids[0]], "running -> runs");
        assert_eq!(hit_ids(&st, "run"), vec![ids[0]], "run -> runs (prefix)");
        // A plain full word still matches.
        assert_eq!(hit_ids(&st, "nightly"), vec![ids[0]]);
    }

    /// AND semantics across tokens: every token must match the same row.
    #[test]
    fn multiple_tokens_are_anded() {
        let (st, ids) = fts_store(
            "anded",
            &["getUserById in the api layer", "getUserById only", "api layer only"],
        );
        assert_eq!(hit_ids(&st, "getUser api"), vec![ids[0]]);
        assert!(hit_ids(&st, "getUser nonexistent").is_empty());
    }

    // ------------------------------------------------------------------
    // BUG 2: prune compares KIND, not bare existence.
    // ------------------------------------------------------------------

    /// A stored path that is no longer a regular file must be pruned. The
    /// reproduction: `rm g.txt && mkdir g.txt` leaves the path existing as a
    /// DIRECTORY, and the walker never yields a directory as a file, so
    /// `replace_file` cannot overwrite it — the old chunks were served forever
    /// at rank 1.
    #[test]
    fn prune_handles_file_to_directory_swap() {
        let root = std::env::temp_dir().join("egr-test-prune-kind");
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(&root).unwrap();
        let mut st = Store::open(&root, "stub-8", 8).unwrap();

        // (a) a real file: kept.
        let keep = root.join("keep.txt");
        std::fs::write(&keep, "keep me\n").unwrap();
        let keep_s = keep.display().to_string();
        st.replace_file(&keep_s, 8, 1, "hk", &stub_cer(), &rows_for(&keep_s, &["keep me"]))
            .unwrap();

        // (b) file -> directory: must prune.
        let swapped = root.join("g.txt");
        std::fs::write(&swapped, "old contents here\n").unwrap();
        let swapped_s = swapped.display().to_string();
        st.replace_file(&swapped_s, 18, 1, "ho", &stub_cer(), &rows_for(&swapped_s, &["old contents here"]))
            .unwrap();
        std::fs::remove_file(&swapped).unwrap();
        std::fs::create_dir(&swapped).unwrap();
        std::fs::write(swapped.join("h.txt"), "inside dir\n").unwrap();

        // (c) directory -> file: the stored path is a CHILD of a directory that
        // is replaced by a file, so the child is gone and must be pruned. (The
        // same path switching kinds is a different case: it is a regular file
        // again and the walker will re-index it.)
        let gone = root.join("d2f");
        std::fs::create_dir(&gone).unwrap();
        std::fs::write(gone.join("inner.txt"), "dir contents\n").unwrap();
        let gone_s = gone.join("inner.txt").display().to_string();
        st.replace_file(&gone_s, 13, 1, "hg", &stub_cer(), &rows_for(&gone_s, &["dir contents"]))
            .unwrap();
        std::fs::remove_dir_all(&gone).unwrap();
        std::fs::write(&gone, "now a file\n").unwrap();

        // (d) deleted outright: pruned.
        let deleted = root.join("deleted.txt");
        std::fs::write(&deleted, "bye\n").unwrap();
        let deleted_s = deleted.display().to_string();
        st.replace_file(&deleted_s, 4, 1, "hd", &stub_cer(), &rows_for(&deleted_s, &["bye"]))
            .unwrap();
        std::fs::remove_file(&deleted).unwrap();

        let removed = st.prune_missing_under(&root.display().to_string()).unwrap();
        // The three non-file paths go; the real file stays.
        assert_eq!(removed, 3, "exactly the non-file paths must be pruned");
        let left: Vec<String> = {
            let mut q = st.db.prepare("SELECT DISTINCT path FROM chunks ORDER BY path").unwrap();
            q.query_map([], |r| r.get(0)).unwrap().map(|r| r.unwrap()).collect()
        };
        assert_eq!(left, vec![keep_s], "only the real file survives: {left:?}");
        // The `files` rows for pruned paths are gone too, so a re-created file
        // is a fresh insert rather than a stale "unchanged" skip.
        let files: i64 = st
            .db
            .query_row("SELECT count(*) FROM files WHERE path=?1", [&swapped_s], |r| r.get(0))
            .unwrap();
        assert_eq!(files, 0, "prune must also drop the `files` row");
    }

    /// A symlink to a file is a legitimate indexed target and must NOT be
    /// pruned; only a symlink that no longer resolves to a regular file is.
    #[cfg(unix)]
    #[test]
    fn prune_keeps_symlinks_to_files() {
        let root = std::env::temp_dir().join("egr-test-prune-symlink");
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(&root).unwrap();
        let mut st = Store::open(&root, "stub-8", 8).unwrap();
        let real = root.join("real.txt");
        std::fs::write(&real, "real body\n").unwrap();
        let link = root.join("link.txt");
        std::os::unix::fs::symlink(&real, &link).unwrap();
        let link_s = link.display().to_string();
        st.replace_file(&link_s, 10, 1, "hl", &stub_cer(), &rows_for(&link_s, &["real body"]))
            .unwrap();
        // Symlink to a DIRECTORY is not a file target and must prune.
        let dir_link = root.join("dirlink.txt");
        std::os::unix::fs::symlink(&root, &dir_link).unwrap();
        let dir_link_s = dir_link.display().to_string();
        st.replace_file(&dir_link_s, 4, 1, "hd", &stub_cer(), &rows_for(&dir_link_s, &["dir link"]))
            .unwrap();

        let removed = st.prune_missing_under(&root.display().to_string()).unwrap();
        assert_eq!(removed, 1, "only the directory symlink is pruned");
        let left: Vec<String> = {
            let mut q = st.db.prepare("SELECT DISTINCT path FROM chunks").unwrap();
            q.query_map([], |r| r.get(0)).unwrap().map(|r| r.unwrap()).collect()
        };
        assert_eq!(left, vec![link_s], "symlink to a file must survive: {left:?}");
    }

    #[test]
    fn stale_cache_rows_are_pruned() {
        let dir = std::env::temp_dir().join("egr-test-cache-prune");
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let mut st = Store::open(&dir, "stub-8", 8).unwrap();
        st.replace_file("a.txt", 1, 1, "fa", &stub_cer(), &rows_for("a.txt", &["old body"]))
            .unwrap();
        {
            let mut emb = CountingEmb::raw(8);
            let s = rebuild_vectors_cached(&st, &mut emb, VecBatch::MAX, None).unwrap();
            assert_eq!(s.misses, 1);
            assert_eq!(s.pruned, 0);
        }
        let n: i64 = st
            .db
            .query_row("SELECT count(*) FROM chunk_vectors", [], |r| r.get(0))
            .unwrap();
        assert_eq!(n, 1, "cache holds one row after the cold run");
        // Replace the content entirely: the old key disappears from this
        // run's key set and its row must be pruned in the same run.
        st.replace_file("a.txt", 2, 2, "fb", &stub_cer(), &rows_for("a.txt", &["brand new body"]))
            .unwrap();
        let mut emb = CountingEmb::raw(8);
        let s = rebuild_vectors_cached(&st, &mut emb, VecBatch::MAX, None).unwrap();
        assert_eq!(s.misses, 1);
        assert_eq!(s.pruned, 1, "the old body's cache row must be pruned");
        let n: i64 = st
            .db
            .query_row("SELECT count(*) FROM chunk_vectors", [], |r| r.get(0))
            .unwrap();
        assert_eq!(n, 1, "only the current run's key survives");
    }

    #[test]
    fn cache_respects_batch_bound() {
        // SPEC §2/§3: embed_batch must never see more than VecBatch::MAX
        // texts — on the cold pass (all misses), the warm pass (no calls)
        // and a mixed hit/miss corpus.
        let dir = std::env::temp_dir().join("egr-test-cache-batch");
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let mut st = Store::open(&dir, "stub-8", 8).unwrap();
        let bodies: Vec<String> = (0..VecBatch::MAX * 3).map(|i| format!("body {i}")).collect();
        let refs: Vec<&str> = bodies.iter().map(String::as_str).collect();
        st.replace_file("big.txt", 1, 1, "fb", &stub_cer(), &rows_for("big.txt", &refs))
            .unwrap();
        {
            let mut emb = CountingEmb::raw(8);
            let s = rebuild_vectors_cached(&st, &mut emb, VecBatch::MAX, None).unwrap();
            assert_eq!(s.misses, VecBatch::MAX * 3);
            assert!(
                emb.max_batch <= VecBatch::MAX,
                "embed_batch received {} texts, bound is {}",
                emb.max_batch,
                VecBatch::MAX
            );
        }
        // warm: zero embeds
        {
            let mut emb = CountingEmb::raw(8);
            rebuild_vectors_cached(&st, &mut emb, VecBatch::MAX, None).unwrap();
            assert_eq!(emb.texts_seen, 0, "warm run must embed nothing");
        }
        // mixed: add new content so hits and misses share pages
        let extra: Vec<String> = (0..VecBatch::MAX + VecBatch::MAX / 2)
            .map(|i| format!("extra body {i}"))
            .collect();
        let refs2: Vec<&str> = extra.iter().map(String::as_str).collect();
        st.replace_file("more.txt", 1, 1, "fm", &stub_cer(), &rows_for("more.txt", &refs2))
            .unwrap();
        let mut emb = CountingEmb::raw(8);
        rebuild_vectors_cached(&st, &mut emb, VecBatch::MAX, None).unwrap();
        assert!(
            emb.max_batch <= VecBatch::MAX,
            "embed_batch received {} texts on a mixed hit/miss corpus, bound is {}",
            emb.max_batch,
            VecBatch::MAX
        );
    }
