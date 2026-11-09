/// Split oversized physical rows so downstream consumers receive bounded
/// pieces. Counts characters, never bytes: a multibyte glyph must not be
/// sliced in half, and byte length lies for non-ASCII input.
pub fn split_oversized_row(line: &str, max_chars: usize, out: &mut Vec<String>) {
    let mut start = 0;
    while start < line.len() {
        let mut end = (start + max_chars).min(line.len());
        while end < line.len() && !line.is_char_boundary(end) { end -= 1; }
        out.push(line[start..end].to_string());
        start = end;
    }
}
