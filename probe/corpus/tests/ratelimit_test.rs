#[test]
fn burst_is_capped() {
    let mut b = TokenBucket::new(1.0, 5.0);
    let mut allowed = 0;
    for _ in 0..10 { if b.allow(Instant::now()) { allowed += 1 } }
    assert!(allowed <= 5);
}
