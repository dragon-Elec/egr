// `env!("CARGO_MANIFEST_DIR")` used to be the repo root; after the workspace
// split the manifest lives two levels down. Every artifact path (models/,
// probe/corpus, bench/) is repo-root relative, so export the root once as
// EGR_REPO_ROOT instead of rewriting each site with `../..` joins.
fn main() {
    let manifest = std::env::var("CARGO_MANIFEST_DIR").expect("cargo always sets it");
    let root = std::path::Path::new(&manifest)
        .ancestors()
        .nth(2)
        .expect("crates/<member>: root is two levels up");
    println!("cargo:rustc-env=EGR_REPO_ROOT={}", root.display());
    // A moved repo must not keep a stale baked-in path.
    println!("cargo:rerun-if-changed=build.rs");
}
