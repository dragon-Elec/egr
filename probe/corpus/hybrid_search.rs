/// Reciprocal rank fusion merges two independently ranked candidate lists.
/// Each contributes 1/(k + rank); agreement between the legs lifts a result,
/// disagreement does not punish it outright.
pub fn fuse(lexical: &[Hit], vector: &[Hit], k: f32) -> Vec<Hit> {
    let mut scores: HashMap<i64, f32> = HashMap::new();
    for (rank, h) in lexical.iter().enumerate() {
        *scores.entry(h.id).or_default() += 1.0 / (k + rank as f32);
    }
    for (rank, h) in vector.iter().enumerate() {
        *scores.entry(h.id).or_default() += 1.0 / (k + rank as f32);
    }
    let mut out: Vec<_> = scores.into_iter().collect();
    out.sort_by(|a, b| b.1.total_cmp(&a.1));
    out.into_iter().map(|(id, s)| Hit { id, score: s }).collect()
}
