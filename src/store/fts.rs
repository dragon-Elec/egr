//! FTS5 query/token sanitizing (§9.7): the lexical leg's only syntax
//! defense. Punctuation must never reach FTS5 as syntax.

/// Split a raw query into its word tokens (alphanumeric + `_`), case
/// preserved. Same tokenizer boundary `fts_query` uses — the snippet leg and
/// the FTS leg must agree on what a "term" is. Snippet matching lowercases
/// internally (find_ci), so no case change here: fts_query's quoted output
/// must stay byte-identical to the pre-refactor form.
pub fn fts_tokens(raw: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut cur = String::new();
    for c in raw.chars() {
        if c.is_alphanumeric() || c == '_' {
            cur.push(c);
        } else if !cur.is_empty() {
            out.push(std::mem::take(&mut cur));
        }
    }
    if !cur.is_empty() {
        out.push(cur);
    }
    out
}

/// Turn a raw user query into a well-formed FTS5 MATCH expression (§9.7).
/// Splits on anything that is not alphanumeric, quotes every token (so
/// keywords like AND/OR/NOT/NEAR cannot leak through as syntax), and
/// joins with an implicit AND. `html.parser`, `on-call` and
/// `registry.example.com` all become safe token lists instead of syntax
/// errors. Returns an empty string when the query has no word characters
/// (callers skip the lexical leg).
pub fn fts_query(raw: &str) -> String {
    fts_tokens(raw)
        .iter()
        .map(|t| format!("\"{t}\""))
        .collect::<Vec<_>>()
        .join(" ")
}

/// Escape LIKE wildcards for use with `ESCAPE '~'` (R4/S2): `_` and `%`
/// are literal, `~` itself escaped.
pub fn escape_like(s: &str) -> String {
    s.replace('~', "~~").replace('%', "~%").replace('_', "~_")
}
