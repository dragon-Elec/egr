//! Models-root resolution, driven through `pick`/`pick_lenient`/`pick_root` with
//! the candidate list and the `staged` predicate handed in. `candidates()` is
//! the only environment reader, so none of this races a neighbour.

use super::*;

fn candidate(path: &str, source: &'static str, present: bool) -> Candidate {
    Candidate {
        path: PathBuf::from(path),
        source,
        present,
    }
}

fn roots(env: Option<(&str, bool)>, checkout: bool, xdg: bool) -> Vec<Candidate> {
    vec![
        Candidate {
            path: env.map(|(p, _)| PathBuf::from(p)).unwrap_or_default(),
            present: env.is_some_and(|(_, present)| present),
            source: SOURCE_ENV,
        },
        candidate("/checkout/models", SOURCE_CHECKOUT, checkout),
        candidate("/xdg/egr/models", SOURCE_XDG, xdg),
    ]
}

/// "Staged" is a set of directories, so a test states exactly what exists.
fn staged_only<'a>(dirs: &'a [&'static str]) -> impl Fn(&Path) -> bool + 'a {
    move |d| dirs.iter().any(|s| Path::new(s) == d)
}

#[test]
fn the_explicit_root_wins_over_every_other_candidate() {
    let all = roots(Some(("/env/models", true)), true, true);
    let chosen = pick(&all, "potion-code-16m-v2", "potion", None, &staged_only(&[
        "/env/models/potion",
        "/checkout/models/potion",
        "/xdg/egr/models/potion",
    ]))
    .unwrap();
    assert_eq!(chosen, PathBuf::from("/env/models/potion"));
}

#[test]
fn a_pinned_root_is_used_even_when_it_holds_no_copy_of_this_model() {
    // A pin names a LOCATION. Falling back would load weights the caller did
    // not point at; the artifact error that follows names the file instead.
    let all = roots(Some(("/env/models", true)), true, true);
    let chosen = pick(&all, "potion-code-16m-v2", "potion", None, &staged_only(&[
        "/checkout/models/potion",
    ]))
    .unwrap();
    assert_eq!(chosen, PathBuf::from("/env/models/potion"));
}

#[test]
fn a_broken_explicit_root_refuses_instead_of_falling_through() {
    // The whole point: `EGR_MODELS_DIR` naming a directory that is not there
    // must NOT quietly become the checkout, because the two hold different
    // weights and therefore a different `model_id`.
    let all = roots(Some(("/env/models", false)), true, true);
    let err = pick(&all, "potion-code-16m-v2", "potion", None, &staged_only(&[
        "/checkout/models/potion",
    ]))
    .expect_err("a bad pin must refuse even with a usable checkout");
    let text = format!("{err:#}");
    assert!(
        text.contains("EGR_MODELS_DIR=/env/models is not a directory"),
        "{text}"
    );
    assert!(text.contains("different weights hash differently"), "{text}");
    assert!(text.contains("/checkout/models/potion"), "{text}");
    assert!(text.contains("/xdg/egr/models/potion"), "{text}");
}

#[test]
fn the_checkout_wins_over_the_per_user_location() {
    let all = roots(None, true, true);
    let chosen = pick(
        &all,
        "potion-code-16m-v2",
        "potion",
        None,
        &staged_only(&["/checkout/models/potion", "/xdg/egr/models/potion"]),
    )
    .unwrap();
    assert_eq!(chosen, PathBuf::from("/checkout/models/potion"));
}

#[test]
fn a_model_missing_from_the_checkout_falls_through_to_the_install() {
    // The refinement that makes an installed binary work on a developer box: a
    // checkout that never staged THIS model (an empty stub directory with the
    // right name, or no directory) must not shadow a complete per-user install.
    let all = roots(None, true, true);
    let chosen = pick(
        &all,
        "potion-code-16m-v2",
        "potion",
        None,
        &staged_only(&["/xdg/egr/models/potion"]),
    )
    .unwrap();
    assert_eq!(chosen, PathBuf::from("/xdg/egr/models/potion"));
}

#[test]
fn nothing_staged_lists_every_path_and_the_variable() {
    let all = roots(None, true, true);
    let err = pick(&all, "potion-code-16m-v2", "potion", None, &staged_only(&[]))
        .expect_err("nothing is staged");
    let text = format!("{err:#}");
    assert!(text.contains("EGR_MODELS_DIR (unset)"), "{text}");
    assert!(text.contains("/checkout/models/potion (checkout)"), "{text}");
    assert!(text.contains("/xdg/egr/models/potion (XDG)"), "{text}");
    assert!(text.contains("fix: set EGR_MODELS_DIR"), "{text}");
    // The typed refusal is what gives `--json` a real `hint` instead of
    // "run with --help for usage" (constraint 10).
    let typed = err
        .chain()
        .find_map(|c| c.downcast_ref::<MissingArtifacts>())
        .expect("the refusal must carry its remedy as a typed error");
    assert!(typed.hint().contains("EGR_MODELS_DIR"), "{}", typed.hint());
    assert!(typed.hint().contains("/xdg/egr/models"), "{}", typed.hint());
}

#[test]
fn a_refusal_names_the_model_and_its_own_override() {
    let all = roots(None, false, false);
    let err = pick(
        &all,
        "potion-code-16m-v2",
        "potion",
        Some("EGR_POTION_DIR"),
        &staged_only(&[]),
    )
    .expect_err("nothing is staged");
    let text = format!("{err:#}");
    assert!(
        text.contains("`potion-code-16m-v2` is not staged"),
        "{text}"
    );
    assert!(text.contains("EGR_POTION_DIR still overrides"), "{text}");
}

#[test]
fn lenient_names_the_first_real_parent_when_nothing_is_staged() {
    // `dir()` is what a fixture or a readiness probe asks; it must hand back a
    // path under a directory that exists, not a dead one, so the message a
    // caller builds from it points at a parent it can fix.
    let all = roots(None, true, true);
    let loose = pick_lenient(&all, "potion", &staged_only(&[]));
    assert_eq!(loose, PathBuf::from("/checkout/models/potion"));
    // ...and it still prefers a staged copy wherever it is.
    let all = roots(None, true, true);
    let found = pick_lenient(&all, "potion", &staged_only(&["/xdg/egr/models/potion"]));
    assert_eq!(found, PathBuf::from("/xdg/egr/models/potion"));
}

#[test]
fn the_root_walk_honours_the_pin_and_prefers_the_checkout() {
    assert_eq!(
        pick_root(&roots(None, true, true)).unwrap(),
        PathBuf::from("/checkout/models")
    );
    assert_eq!(
        pick_root(&roots(None, false, true)).unwrap(),
        PathBuf::from("/xdg/egr/models")
    );
    assert_eq!(
        pick_root(&roots(Some(("/env/models", true)), true, true)).unwrap(),
        PathBuf::from("/env/models")
    );
    let err = pick_root(&roots(None, false, false)).expect_err("nothing exists");
    assert!(format!("{err:#}").contains("EGR_MODELS_DIR (unset)"));
}

#[test]
fn xdg_follows_the_spec() {
    let home = OsStr::new("/home/tester");
    // Absolute XDG_DATA_HOME wins.
    assert_eq!(
        xdg_models_from(Some(OsStr::new("/data")), Some(home)),
        Some(PathBuf::from("/data/egr/models"))
    );
    // A relative one is ignored, per spec, and $HOME carries the fallback —
    // a relative base would resolve against the cwd, which is a different
    // directory in every caller.
    assert_eq!(
        xdg_models_from(Some(OsStr::new("data")), Some(home)),
        Some(PathBuf::from("/home/tester/.local/share/egr/models"))
    );
    assert_eq!(
        xdg_models_from(None, Some(home)),
        Some(PathBuf::from("/home/tester/.local/share/egr/models"))
    );
    assert_eq!(xdg_models_from(None, None), None);
}

#[test]
fn tilde_expands_only_against_home() {
    // The function reads `$HOME`; compute the expected value from the same
    // variable, so no env write is needed.
    let Some(home) = std::env::var_os("HOME").filter(|v| !v.is_empty()) else {
        return;
    };
    assert_eq!(
        expand_tilde(Path::new("~/models")),
        PathBuf::from(&home).join("models")
    );
    assert_eq!(expand_tilde(Path::new("~")), PathBuf::from(&home));
    // Not a home reference: another account's home needs a passwd lookup, and a
    // relative path is relative to the caller's cwd.
    assert_eq!(
        expand_tilde(Path::new("~tester/models")),
        PathBuf::from("~tester/models")
    );
    assert_eq!(expand_tilde(Path::new("models")), PathBuf::from("models"));
}
