//! Tests whose subject lives in this crate. Moved from
//! `egr-core/src/models/registry/tests.rs` because the parser they pin
//! (`gemma2_rt::GqaMode`) is part of the burn port.

use crate::gemma2_rt::GqaMode;

#[test]
fn burn_knob_parsers_are_explicit() {
    assert_eq!(GqaMode::parse("expand"), Some(GqaMode::Expand));
    assert_eq!(GqaMode::parse(" Grouped "), Some(GqaMode::Grouped));
    assert_eq!(GqaMode::parse("fused"), None);
    assert_eq!(GqaMode::parse(""), None);
}
