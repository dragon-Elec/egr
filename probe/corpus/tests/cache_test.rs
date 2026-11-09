#[test]
fn evicts_oldest_when_full() {
    let mut c = Lru::with_capacity(2);
    c.insert(1, "one"); c.insert(2, "two"); c.insert(3, "three");
    assert!(c.get(&1).is_none());
}
