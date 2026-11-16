//! Safetensors reader — hand-rolled, header parsed with the crate's OWN JSON
//! reader (`proto::parse`), so this adds no dependency.
//!
//! Lifted from the gemma burn probe (`/media/ray/data/scratch/gemma-burn/src/
//! loader.rs`, 2026-11-16, uncommitted probe scratch) with two changes:
//!   - the JSON reader is `crate::proto::parse` instead of `serde_json`, so the
//!     dependency diet stays literal (AGENTS.md: "there is still no
//!     serde_json"). proto's reader already refuses nesting deeper than 16 and
//!     trailing bytes, and a safetensors header is three levels deep.
//!   - tensors are read on demand by `seek`, never loaded whole: the f2llm file
//!     is 160 MB and the box has ~2 GB to spare, so peak extra memory must be
//!     ONE tensor, not the file plus an f32 twin.
//!
//! BF16 and F32 only. Any other dtype is a hard error rather than a silent
//! reinterpret (constraint 6). BF16 widening is exact (a bit shift), so a
//! bf16 checkpoint loaded here is bit-identical to the f32 the reference
//! runtime would compute from.

use std::collections::HashMap;
use std::fs::File;
use std::io::{BufReader, Read, Seek, SeekFrom};
use std::path::Path;

use crate::proto::Value;

pub struct SafetensorsFile {
    file: BufReader<File>,
    data_start: u64,
    /// name -> (dtype, shape, begin, end) with offsets relative to `data_start`.
    entries: HashMap<String, (String, Vec<usize>, u64, u64)>,
}

impl SafetensorsFile {
    pub fn open(path: &Path) -> anyhow::Result<Self> {
        let mut file = BufReader::new(
            File::open(path).map_err(|e| anyhow::anyhow!("open {}: {e}", path.display()))?,
        );
        let mut len_bytes = [0u8; 8];
        file.read_exact(&mut len_bytes)
            .map_err(|e| anyhow::anyhow!("read safetensors header length: {e}"))?;
        let header_len = u64::from_le_bytes(len_bytes);
        // 64 MiB is orders of magnitude above any real header (f2llm's is
        // 9.4 KB); a larger value means this is not safetensors or the file was
        // truncated mid-stream, and reading it would be a pointless allocation.
        if header_len == 0 || header_len > 64 * 1024 * 1024 {
            return Err(anyhow::anyhow!(
                "{}: implausible safetensors header length {header_len}",
                path.display()
            ));
        }
        let mut header_bytes = vec![0u8; header_len as usize];
        file.read_exact(&mut header_bytes)
            .map_err(|e| anyhow::anyhow!("read safetensors header: {e}"))?;
        let header = crate::proto::parse(
            std::str::from_utf8(&header_bytes)
                .map_err(|e| anyhow::anyhow!("header is not UTF-8: {e}"))?,
        )
        .map_err(|e| anyhow::anyhow!("parse safetensors header JSON: {e}"))?;
        let obj = header
            .as_obj()
            .ok_or_else(|| anyhow::anyhow!("safetensors header is not a JSON object"))?;

        let mut entries = HashMap::with_capacity(obj.len());
        for (name, meta) in obj {
            if name == "__metadata__" {
                continue;
            }
            let meta_obj = meta
                .as_obj()
                .ok_or_else(|| anyhow::anyhow!("{name}: header entry is not an object"))?;
            let field = |k: &str| -> Option<&Value> {
                meta_obj.iter().find(|(n, _)| n == k).map(|(_, v)| v)
            };
            let dtype = field("dtype")
                .and_then(|v| v.as_str())
                .ok_or_else(|| anyhow::anyhow!("{name}: missing dtype"))?
                .to_string();
            let shape: Vec<usize> = field("shape")
                .and_then(|v| v.as_arr())
                .ok_or_else(|| anyhow::anyhow!("{name}: missing shape"))?
                .iter()
                .map(|d| {
                    d.as_f64()
                        .map(|x| x as usize)
                        .ok_or_else(|| anyhow::anyhow!("{name}: non-numeric dim"))
                })
                .collect::<anyhow::Result<_>>()?;
            let offs = field("data_offsets")
                .and_then(|v| v.as_arr())
                .ok_or_else(|| anyhow::anyhow!("{name}: missing data_offsets"))?;
            if offs.len() != 2 {
                return Err(anyhow::anyhow!("{name}: data_offsets must have 2 entries"));
            }
            let begin = offs[0]
                .as_f64()
                .ok_or_else(|| anyhow::anyhow!("{name}: bad begin"))?
                as u64;
            let end = offs[1]
                .as_f64()
                .ok_or_else(|| anyhow::anyhow!("{name}: bad end"))? as u64;
            let bytes_per = match dtype.as_str() {
                "BF16" | "F16" => 2u64,
                "F32" => 4u64,
                other => return Err(anyhow::anyhow!("{name}: unsupported dtype {other}")),
            };
            let expected = shape.iter().product::<usize>() as u64 * bytes_per;
            if end < begin || end - begin != expected {
                // Catches a truncated or still-streaming download: the header
                // promises `expected` bytes but the offsets disagree.
                return Err(anyhow::anyhow!(
                    "{name}: byte span {} does not match shape/dtype ({expected}) — \
                     file may be truncated",
                    end - begin
                ));
            }
            entries.insert(name.clone(), (dtype, shape, begin, end));
        }
        Ok(Self {
            file,
            data_start: 8 + header_len,
            entries,
        })
    }

    /// Shape of one tensor without reading its bytes — the loader asserts
    /// against these, so a wrong architecture fails with the shape that decided
    /// it rather than a cosine gate nobody can attribute.
    pub fn shape(&self, name: &str) -> Option<&[usize]> {
        self.entries.get(name).map(|(_, s, _, _)| s.as_slice())
    }

    /// Tensor count. Used by the header test to prove nothing was skipped
    /// silently (a `__metadata__`-only file must read as 0, not as 1).
    #[cfg(test)]
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Read one tensor as row-major f32.
    pub fn read_f32(&mut self, name: &str) -> anyhow::Result<(Vec<f32>, Vec<usize>)> {
        let (dtype, shape, begin, end) = self
            .entries
            .get(name)
            .ok_or_else(|| anyhow::anyhow!("tensor not found: {name}"))?
            .clone();
        let mut raw = vec![0u8; (end - begin) as usize];
        self.file
            .seek(SeekFrom::Start(self.data_start + begin))
            .map_err(|e| anyhow::anyhow!("seek {name}: {e}"))?;
        self.file
            .read_exact(&mut raw)
            .map_err(|e| anyhow::anyhow!("read {name}: {e}"))?;
        let data: Vec<f32> = match dtype.as_str() {
            // bf16 -> f32 is a pure bit shift: the top 16 bits ARE the f32
            // sign+exponent+high-mantissa, so this is exact, not rounded.
            "BF16" | "F16" if dtype == "BF16" => raw
                .chunks_exact(2)
                .map(|c| f32::from_bits((u16::from_le_bytes([c[0], c[1]]) as u32) << 16))
                .collect(),
            "F32" => raw
                .chunks_exact(4)
                .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect(),
            other => return Err(anyhow::anyhow!("{name}: unsupported dtype {other}")),
        };
        Ok((data, shape))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The header parser is the one piece that can fail silently by reading a
    /// wrong offset: build a two-tensor file by hand and check both payloads.
    #[test]
    fn reads_tensors_at_their_declared_offsets() {
        let dir = std::env::temp_dir().join(format!("egr-st-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("t.safetensors");
        let a = [1.0f32, 2.0, 3.0];
        let b = [0x3f80u16, 0x4000]; // bf16 1.0, 2.0
        let header = format!(
            r#"{{"a":{{"dtype":"F32","shape":[3],"data_offsets":[0,12]}},"b":{{"dtype":"BF16","shape":[2],"data_offsets":[12,16]}}}}"#
        );
        let mut bytes = Vec::new();
        bytes.extend_from_slice(&(header.len() as u64).to_le_bytes());
        bytes.extend_from_slice(header.as_bytes());
        for v in a {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        for v in b {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        std::fs::write(&path, &bytes).unwrap();

        let mut st = SafetensorsFile::open(&path).expect("open");
        assert_eq!(st.len(), 2);
        assert_eq!(st.shape("a"), Some([3usize].as_slice()));
        let (data, shape) = st.read_f32("a").unwrap();
        assert_eq!(shape, vec![3]);
        assert_eq!(data, vec![1.0, 2.0, 3.0]);
        let (data, _) = st.read_f32("b").unwrap();
        assert_eq!(data, vec![1.0, 2.0], "bf16 widening must be exact");
        assert!(st.read_f32("missing").is_err());

        // A span inconsistent with shape/dtype is the truncation signal.
        let bad = dir.join("bad.safetensors");
        let h = r#"{"a":{"dtype":"F32","shape":[3],"data_offsets":[0,8]}}"#;
        let mut bytes = Vec::new();
        bytes.extend_from_slice(&(h.len() as u64).to_le_bytes());
        bytes.extend_from_slice(h.as_bytes());
        bytes.extend_from_slice(&[0u8; 8]);
        std::fs::write(&bad, &bytes).unwrap();
        assert!(
            SafetensorsFile::open(&bad).is_err(),
            "a truncated span must be refused, not read short"
        );
        let _ = std::fs::remove_dir_all(&dir);
    }
}
