#[test]
fn pushes_and_pops_in_order() {
    let mut q = JobQueue::default();
    q.push("a"); q.push("b");
    assert_eq!(q.pop(), Some("a"));
}
