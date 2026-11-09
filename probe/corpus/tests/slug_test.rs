#[test]
fn collapses_punctuation_to_dashes() {
    assert_eq!(slug("Hello, World!"), "hello--world");
}
