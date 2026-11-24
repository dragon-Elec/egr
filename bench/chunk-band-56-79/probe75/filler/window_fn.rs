fn window(words: &[&str], cap: usize) -> Vec<&[&str]> {
    // Cut at word boundaries under a cap. Character counts are for the budget;
    // word counts are for the rerank unit, and they are not interchangeable.
    words.chunks(cap).collect()
}
