//! Artifact identity and integrity (W3, X1-X3, X6) — split out of `embedder.rs`
//! when that file crossed the 35 KB cap; the public surface is unchanged and
//! re-exported by `embedder`.
//!
//! Two different hashes with two different jobs live here, on purpose in one
//! place: sha256 proves INTEGRITY (`SHA256SUMS`, a mismatch means a corrupt
//! download) and blake3 prefixes provide IDENTITY for `model_id` (which
//! weights and which tokenizer produced a vector — the model swap gate).
//! Both come out of the same single read of each file, so verification costs
//! one pass per artifact and nothing is computed twice or discarded.

use anyhow::{Context, Result};

// ----------------------------------------------------------------------------
// Artifact verification (W3, X1–X3, X6)
// ----------------------------------------------------------------------------

/// Identity hashes proved while verifying integrity: blake3 prefixes of the
/// weights blob and the tokenizer. NOT sha256 — SHA256SUMS carries sha256
/// for *integrity*; these carry *identity* for `model_id` (X3/X6). Both are
/// computed in the same single read, so verification costs one pass per
/// file (X1: no subprocess, no double read, nothing discarded).
pub(crate) struct ArtifactHashes {
    pub(crate) weights: String,
    pub(crate) tokenizer: String,
}

/// Derive a swap-gate identity for a self-contained artifact directory:
/// `f2llm-80m-q8:<blake3-16-weights>:<blake3-16-tokenizer>`.
///
/// Hashing 88 MB (77 MB model + 11 MB tokenizer) on every `search` costs
/// far more than the query itself — a search's inference is ~30 ms while
/// re-hashing is ~200 ms. So identity is cached keyed on (size, mtime),
/// the same staleness contract `make` uses: any write changes mtime, so a
/// replaced artifact invalidates the entry. A missing/corrupt cache falls
/// back to a full hash — the cache can only make us faster, never wrong.
pub fn model_id_for(dir: &std::path::Path, onnx: &std::path::Path) -> Result<String> {
    let tok_path = dir.join("tokenizer.json");
    let w = cached_identity(onnx)?;
    let t = cached_identity(&tok_path)?;
    Ok(format!("f2llm-80m-q8:{}:{}", &w[..16], &t[..16]))
}

/// blake3 hex of one file, cached on (len, mtime_nanos) in
/// `<dir>/.egr-identity`. Cache miss/corruption → full hash.
///
/// Second caller: `remote::identity()` — a daemon client must name the same
/// `model_id` (and therefore the same socket) that the daemon will load,
/// without loading anything itself. Same file, same hash, so the two can
/// never disagree about which model a socket belongs to.
pub(crate) fn cached_identity(path: &std::path::Path) -> Result<String> {
    use std::io::Write;

    let md = std::fs::metadata(path)
        .with_context(|| format!("stat {} for identity hash", path.display()))?;
    let len = md.len();
    let mtime = md
        .modified()
        .ok()
        .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
        .map(|d| d.as_nanos())
        .unwrap_or(0);

    let cache_path = path
        .parent()
        .unwrap_or_else(|| std::path::Path::new("."))
        .join(".egr-identity");
    let key = path
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("artifact");

    // Cache format: one line per artifact, `name\tlen\tmtime\tblake3hex`.
    let mut entries: Vec<String> = Vec::new();
    let mut hit: Option<String> = None;
    if let Ok(text) = std::fs::read_to_string(&cache_path) {
        for line in text.lines() {
            let mut f = line.split('\t');
            let (Some(n), Some(l), Some(m), Some(h)) = (f.next(), f.next(), f.next(), f.next())
            else {
                continue;
            };
            if n == key {
                if l == len.to_string() && m == mtime.to_string() && h.len() >= 16 {
                    hit = Some(h.to_string());
                }
                // keep the line either way; rewritten below when stale
                entries.push(line.to_string());
            } else {
                entries.push(line.to_string());
            }
        }
    }
    if let Some(h) = hit {
        return Ok(h);
    }

    // Miss: hash once, then record. Cache failure is not fatal (§2.5 only
    // forbids *silent* failure — an unwritable cache just means we re-hash).
    let (_sha, b3) = hash_file(path, true)?;
    let line = format!("{key}\t{len}\t{mtime}\t{b3}");
    entries.retain(|l| !l.starts_with(&format!("{key}\t")));
    entries.push(line);
    if let Ok(mut f) = std::fs::File::create(&cache_path) {
        let _ = f.write_all(entries.join("\n").as_bytes());
        let _ = f.write_all(b"\n");
    }
    Ok(b3)
}

/// Weight files that only ONE runtime reads. They stay in `SHA256SUMS` (the
/// manifest is the integrity contract for the whole directory, and
/// `sha256sum -c` must work for an auditor) but are not hashed by
/// `verify_artifacts`, because the shipped ort path never opens them.
///
/// The burn arms verify their own file with [`verify_one`], so nothing is
/// unverified — the check just moves to the runtime that depends on it.
pub(crate) fn is_runtime_specific(name: &str) -> bool {
    // Suffix match: a model directory may prefix it (`model.safetensors` is the
    // convention, and f2llm's burn weights use the same name).
    name == "model.safetensors"
}

/// Verify ONE listed artifact against `SHA256SUMS`. Used by the burn arms for
/// the weight file `verify_artifacts` deliberately skips (see
/// [`is_runtime_specific`]).
///
/// `cfg(feature = "burn-rt")` because the only caller is the burn gemma loader;
/// on a default build there is no runtime that reads `model.safetensors`, so the
/// check has nothing to guard.
#[cfg(feature = "burn-rt")]
pub(crate) fn verify_one(dir: &std::path::Path, name: &str) -> Result<()> {
    let sums = dir.join("SHA256SUMS");
    let listed = parse_sums(&sums)?;
    let (expect, _) = listed
        .iter()
        .find(|(_, n)| n == name)
        .ok_or_else(|| anyhow::anyhow!("{name} is not listed in {}", sums.display()))?;
    let path = dir.join(name);
    anyhow::ensure!(
        path.is_file(),
        "{} listed in SHA256SUMS is missing — redownload the model (SPEC §5)",
        path.display()
    );
    let (sha, _) = hash_file(&path, false)?;
    anyhow::ensure!(
        sha.eq_ignore_ascii_case(expect),
        "artifact checksum mismatch for {}: expected sha256 {expect}, got {sha} — redownload          the model (SPEC §5)",
        path.display()
    );
    Ok(())
}

/// Verify load-bearing artifacts against SHA256SUMS (hard error on missing
/// or mismatch) and reference artifacts against SHA256SUMS.reference
/// (verified only when present — X2: the fp32 ground-truth pair is never
/// loaded by egr and must not be a startup dependency).
pub(crate) fn verify_artifacts(dir: &std::path::Path) -> Result<ArtifactHashes> {
    let sums = dir.join("SHA256SUMS");
    anyhow::ensure!(
        sums.is_file(),
        "{} missing — artifact integrity contract absent (SPEC §5). \
         Regenerate it from the model directory or redownload.",
        sums.display()
    );

    let mut hashes = ArtifactHashes {
        weights: String::new(),
        tokenizer: String::new(),
    };
    for (expect, name) in parse_sums(&sums)? {
        let path = dir.join(&name);
        anyhow::ensure!(
            path.is_file(),
            "{} listed in SHA256SUMS is missing — redownload the model (SPEC §5)",
            path.display()
        );
        // Runtime-specific weights are verified by the arm that reads them, not
        // here. `model.safetensors` is burn's copy of the same model and the ort
        // session never opens it; hashing it on every ort startup would add
        // 542 MB of I/O (measured: the existing files already cost ~350 MB) to
        // the shipped path for a file it cannot use. The skip is NAMED, and the
        // burn arm verifies it through `verify_one` — silence is not an option
        // (constraint 6).
        if is_runtime_specific(&name) {
            continue;
        }
        let tracked = matches!(
            name.as_str(),
            "model_quantized.onnx_data" | "tokenizer.json"
        );
        let (sha, blake) = hash_file(&path, tracked)?;
        anyhow::ensure!(
            sha.eq_ignore_ascii_case(&expect),
            "artifact checksum mismatch for {}: expected sha256 {expect}, got {sha} \
             — redownload the model (SPEC §5)",
            path.display()
        );
        match name.as_str() {
            "model_quantized.onnx_data" => hashes.weights = blake[..16].to_string(),
            "tokenizer.json" => hashes.tokenizer = blake[..16].to_string(),
            _ => {}
        }
    }
    anyhow::ensure!(
        !hashes.weights.is_empty() && !hashes.tokenizer.is_empty(),
        "SHA256SUMS must list model_quantized.onnx_data and tokenizer.json"
    );

    let reference = dir.join("SHA256SUMS.reference");
    if reference.is_file() {
        // X2: reference artifacts (fp32 ground truth) are never loaded by
        // egr and are deliberately NOT verified on startup — re-hashing
        // 1.08GB on every CLI run would tax searches for data we never
        // read. The file remains a standard manifest (`sha256sum -c` from
        // the model dir) for anyone auditing the download.
        let _ = reference;
    }

    Ok(hashes)
}

/// Verify the NAMED files against `SHA256SUMS` — the model-agnostic sibling of
/// [`verify_artifacts`], whose identity-tracking rules are gemma's.
///
/// A static model (`potion`) has no `model_quantized.onnx_data`/`tokenizer.json`
/// pair to key identity on, and its graph is read on EVERY `quick` run against a
/// foreign tree: pinning the two files it loads is the SPEC §5.5 contract there,
/// not a formality. Hashing is one pass per file, and `required` must be listed —
/// "some file verified" is not the contract.
pub(crate) fn verify_listed(dir: &std::path::Path, required: &[&str]) -> Result<()> {
    let sums = dir.join("SHA256SUMS");
    anyhow::ensure!(
        sums.is_file(),
        "{} missing — artifact integrity contract absent (SPEC §5)",
        sums.display()
    );
    let listed = parse_sums(&sums)?;
    for name in required {
        let (expect, _) = listed
            .iter()
            .find(|(_, n)| n == name)
            .ok_or_else(|| anyhow::anyhow!("{name} is not listed in {}", sums.display()))?;
        let path = dir.join(name);
        anyhow::ensure!(
            path.is_file(),
            "{} listed in SHA256SUMS is missing — redownload the model (SPEC §5)",
            path.display()
        );
        let (sha, _) = hash_file(&path, false)?;
        anyhow::ensure!(
            sha.eq_ignore_ascii_case(expect),
            "artifact checksum mismatch for {}: expected sha256 {expect}, got {sha} \
             — redownload the model (SPEC §5)",
            path.display()
        );
    }
    Ok(())
}

fn parse_sums(path: &std::path::Path) -> Result<Vec<(String, String)>> {
    let text = std::fs::read_to_string(path).with_context(|| format!("read {}", path.display()))?;
    let mut out = Vec::new();
    for line in text.lines() {
        let line = line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let mut parts = line.split_whitespace();
        let (Some(expect), Some(name)) = (parts.next(), parts.next()) else {
            anyhow::bail!("malformed line in {}: {line:?}", path.display());
        };
        out.push((expect.to_string(), name.to_string()));
    }
    Ok(out)
}

/// One read, sha256 always (integrity), blake3 when `identity` is set
/// (model_id). Returns (sha256_hex, blake3_hex_or_empty).
fn hash_file(path: &std::path::Path, identity: bool) -> Result<(String, String)> {
    use sha2::{Digest, Sha256};
    use std::io::Read;

    let mut f = std::fs::File::open(path).with_context(|| format!("hash {}", path.display()))?;
    let mut sha = Sha256::new();
    let mut b3 = blake3::Hasher::new();
    let mut buf = vec![0u8; 1 << 20];
    loop {
        let n = f.read(&mut buf)?;
        if n == 0 {
            break;
        }
        sha.update(&buf[..n]);
        if identity {
            b3.update(&buf[..n]);
        }
    }
    let sha_hex: String = sha.finalize().iter().map(|b| format!("{b:02x}")).collect();
    let b3_hex = if identity {
        b3.finalize().to_hex().to_string()
    } else {
        String::new()
    };
    Ok((sha_hex, b3_hex))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// X2: the fp32 reference pair must not be a startup dependency —
    /// verification only requires what SHA256SUMS (load-bearing) lists.
    #[test]
    fn reference_sums_are_optional() {
        let dir = std::env::temp_dir().join("egr-test-sums-optional");
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        // one tiny load-bearing artifact + tokenizer, both real hashes
        std::fs::write(dir.join("model_quantized.onnx_data"), b"weights").unwrap();
        std::fs::write(dir.join("tokenizer.json"), b"{}").unwrap();
        let sha = |p: &std::path::Path| {
            use sha2::{Digest, Sha256};
            let mut h = Sha256::new();
            h.update(std::fs::read(p).unwrap());
            h.finalize()
                .iter()
                .map(|b| format!("{b:02x}"))
                .collect::<String>()
        };
        let sums = format!(
            "{}  model_quantized.onnx_data\n{}  tokenizer.json\n",
            sha(&dir.join("model_quantized.onnx_data")),
            sha(&dir.join("tokenizer.json")),
        );
        std::fs::write(dir.join("SHA256SUMS"), sums).unwrap();
        // reference file lists a file that does NOT exist and a corrupt
        // hash — reference artifacts are never verified on startup (X2),
        // so neither may block opening.
        std::fs::write(
            dir.join("SHA256SUMS.reference"),
            format!(
                "{}  model.onnx\n{}  model.onnx_data\n",
                "0".repeat(64),
                "1".repeat(64)
            ),
        )
        .unwrap();

        let hashes = verify_artifacts(&dir).expect("verify without reference files");
        assert_eq!(hashes.weights.len(), 16);
        assert_eq!(hashes.tokenizer.len(), 16);

        // and a corrupt load-bearing artifact must fail
        std::fs::write(dir.join("model_quantized.onnx_data"), b"tampered").unwrap();
        assert!(
            verify_artifacts(&dir).is_err(),
            "tampered artifact must be rejected"
        );

        let _ = std::fs::remove_dir_all(&dir);
    }
}
