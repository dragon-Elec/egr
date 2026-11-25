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
//!   - a tensor larger than [`STREAM_MIN_SRC`] is read+converted in slices
//!     ([`SafetensorsFile::read_f32_chunked`]) instead of as a whole raw twin:
//!     hs1's 196 MB F16 embedding table was the difference between VmHWM 955
//!     and 810 MB on the daemon (docs/REPORT-RSS.md).
//!
//! BF16, F16 and F32 only. Any other dtype is a hard error rather than a
//! silent reinterpret (constraint 6). BF16 widening is exact (a bit shift), so
//! a bf16 checkpoint loaded here is bit-identical to the f32 the reference
//! runtime would compute from.
//!
//! F16 is NOT a bit shift and is decoded arithmetically ([`half_to_f32`]).
//! hs1 ships every tensor as F16, so this arm is load-bearing, not optional.

use std::collections::HashMap;
use std::fs::File;
use std::io::{BufReader, Read, Seek, SeekFrom};
use std::path::Path;

use crate::proto::Value;

/// Source bytes decoded per slice when streaming. hs1's embedding row is 1.5 KiB
/// (384 f16), so a slice is ~10k rows; the transient pair is <= 48 MB for F16
/// (16 raw + 32 decoded). A row wider than this is emitted alone, never split.
const STREAM_CHUNK_SRC: usize = 16 << 20;

/// Tensors at or below this go through `read_f32` unchanged. The win is the raw
/// twin of a big table, and the smallest tensor that matters here (hs1's
/// embedding table) is 196 MB; every other hs1 tensor is < 1 MB.
const STREAM_MIN_SRC: usize = 8 << 20;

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
            let bytes_per = dtype_bytes(&dtype)? as u64;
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

    fn entry(&self, name: &str) -> anyhow::Result<(String, Vec<usize>, u64, u64)> {
        self.entries
            .get(name)
            .cloned()
            .ok_or_else(|| anyhow::anyhow!("tensor not found: {name}"))
    }

    /// Read one tensor as row-major f32.
    pub fn read_f32(&mut self, name: &str) -> anyhow::Result<(Vec<f32>, Vec<usize>)> {
        let (dtype, shape, begin, end) = self.entry(name)?;
        let mut raw = vec![0u8; (end - begin) as usize];
        self.file
            .seek(SeekFrom::Start(self.data_start + begin))
            .map_err(|e| anyhow::anyhow!("seek {name}: {e}"))?;
        self.file
            .read_exact(&mut raw)
            .map_err(|e| anyhow::anyhow!("read {name}: {e}"))?;
        // Exact capacity: a growing Vec would hold 2x the tensor at once, which
        // is the very spike this reader exists to avoid.
        let mut data = Vec::with_capacity((end - begin) as usize / dtype_bytes(&dtype)?);
        decode_into(&dtype, &raw, &mut data)?;
        Ok((data, shape))
    }

    /// Whole tensor as row-major f32 without ever holding the raw source whole.
    ///
    /// DISPATCH-RSS §2 shape (b): the source is read+converted in slices of at
    /// most `max_src_bytes` into ONE pre-allocated f32 buffer, so a 196 MB F16
    /// table costs its 393 MB f32 self plus one 48 MB slice — not plus its own
    /// 196 MB raw twin. (a), decoding into the final buffer straight from the
    /// file, is the same arithmetic; this is (b) because the buffer contract of
    /// `read_f32` is kept and there is one decode path.
    pub fn read_f32_streamed(&mut self, name: &str) -> anyhow::Result<(Vec<f32>, Vec<usize>)> {
        self.read_f32_streamed_with(name, STREAM_MIN_SRC, STREAM_CHUNK_SRC)
    }

    /// Bounds as arguments so the multi-band arithmetic is testable on a 52-byte
    /// fixture instead of a 20 MB one.
    fn read_f32_streamed_with(
        &mut self,
        name: &str,
        min_src: usize,
        chunk: usize,
    ) -> anyhow::Result<(Vec<f32>, Vec<usize>)> {
        let (dtype, shape, begin, end) = self.entry(name)?;
        if (end - begin) as usize <= min_src {
            return self.read_f32(name);
        }
        let mut buf = vec![0f32; (end - begin) as usize / dtype_bytes(&dtype)?];
        let mut off = 0usize;
        self.read_f32_chunked(name, chunk, |vals, _, _| {
            buf[off..off + vals.len()].copy_from_slice(vals);
            off += vals.len();
            Ok(())
        })?;
        anyhow::ensure!(off == buf.len(), "{name}: streamed {off} of {} floats", buf.len());
        Ok((buf, shape))
    }

    /// Decode one tensor row-band at a time, handing each band to `sink`.
    ///
    /// `sink(values, first_row, rows)`: `values` is always a whole number of
    /// rows, `first_row` indexes it, `rows` is the tensor's row count (the last
    /// dim is a row). Returns the shape. Bands are whole rows so a caller can
    /// place them by row; `max_src_bytes` is rounded down to rows and clamped
    /// to one, so a row wider than the cap is emitted whole rather than split.
    pub fn read_f32_chunked(
        &mut self,
        name: &str,
        max_src_bytes: usize,
        mut sink: impl FnMut(&[f32], usize, usize) -> anyhow::Result<()>,
    ) -> anyhow::Result<Vec<usize>> {
        let (dtype, shape, begin, end) = self.entry(name)?;
        let bytes_per = dtype_bytes(&dtype)?;
        let row_len = *shape.last().unwrap_or(&1);
        anyhow::ensure!(row_len > 0, "{name}: last dim is 0, cannot index rows");
        let rows = ((end - begin) as usize / bytes_per) / row_len;
        let rows_per_band = (max_src_bytes / (row_len * bytes_per)).max(1);

        self.file
            .seek(SeekFrom::Start(self.data_start + begin))
            .map_err(|e| anyhow::anyhow!("seek {name}: {e}"))?;
        let mut raw = Vec::new();
        let mut decoded = Vec::new();
        let mut row = 0usize;
        while row < rows {
            let n = rows_per_band.min(rows - row);
            let nbytes = n * row_len * bytes_per;
            // resize only touches the newly grown tail; steady bands are free.
            raw.resize(nbytes, 0);
            self.file
                .read_exact(&mut raw)
                .map_err(|e| anyhow::anyhow!("read {name}: {e}"))?;
            decoded.clear();
            decoded.reserve(n * row_len);
            decode_into(&dtype, &raw, &mut decoded)?;
            sink(&decoded, row, rows)?;
            row += n;
        }
        Ok(shape)
    }
}

fn dtype_bytes(dtype: &str) -> anyhow::Result<usize> {
    match dtype {
        "BF16" | "F16" => Ok(2),
        "F32" => Ok(4),
        other => Err(anyhow::anyhow!("unsupported dtype {other}")),
    }
}

fn decode_into(dtype: &str, raw: &[u8], out: &mut Vec<f32>) -> anyhow::Result<()> {
    match dtype {
        // bf16 -> f32 is a pure bit shift: the top 16 bits ARE the f32
        // sign+exponent+high-mantissa, so this is exact, not rounded.
        "BF16" => out.extend(
            raw.chunks_exact(2)
                .map(|c| f32::from_bits((u16::from_le_bytes([c[0], c[1]]) as u32) << 16)),
        ),
        // f16 is a DIFFERENT layout (5-bit exponent, 10-bit mantissa, and a
        // subnormal range f32 does not share), so it needs a real decode.
        // Measured: the safetensors for hs-rerank-1 is 54/54 F16 tensors.
        "F16" => out.extend(
            raw.chunks_exact(2)
                .map(|c| half_to_f32(u16::from_le_bytes([c[0], c[1]]))),
        ),
        "F32" => out.extend(
            raw.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])),
        ),
        other => return Err(anyhow::anyhow!("unsupported dtype {other}")),
    }
    Ok(())
}

/// IEEE-754 binary16 -> binary32.
///
/// Sign, 5-bit exponent, 10-bit mantissa. The exponent rebias is `-15 -> -127`
/// and the subnormal range (exponent 0) is **not** representable by shifting,
/// which is exactly why `BF16`'s bit-shift trick does not generalise:
/// f16 subnormals are `mant * 2^-24` and land in f32's NORMAL range.
///
/// Every branch is exercised by `tests::f16_decode_pins_the_rebias_and_subnormal_path`
/// on the seven values that pin it: 1.0, -2.0, 65504.0, the smallest subnormal,
/// +inf, NaN and 0.0.
fn half_to_f32(h: u16) -> f32 {
    let sign = ((h >> 15) & 1) as u32;
    let exp = (h >> 10) & 0x1f;
    let mant = (h & 0x3ff) as u32;
    let bits = if exp == 0 {
        if mant == 0 {
            // ±0
            sign << 31
        } else {
            // Subnormal: value = mant * 2^-24. Normalise into an f32 normal by
            // shifting the mantissa left until its implicit bit is at 2^10,
            // decrementing the exponent for every shift. A u16's low bits make
            // this at most 10 iterations.
            let mut m = mant;
            let mut e = -14i32;
            while m & 0x400 == 0 {
                m <<= 1;
                e -= 1;
            }
            m &= 0x3ff;
            (((e + 127) as u32) << 23) | (m << 13) | (sign << 31)
        }
    } else if exp == 0x1f {
        // inf (mant == 0) or NaN (payload preserved in the high mantissa bits).
        0x7f80_0000 | (mant << 13) | (sign << 31)
    } else {
        // Normal: rebias 15 -> 127, implicit leading 1 falls out of the format.
        (((exp as i32 - 15 + 127) as u32) << 23) | (mant << 13) | (sign << 31)
    };
    f32::from_bits(bits)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// F16 is a real decode, not a bit shift: 5-bit exponent rebias and a
    /// subnormal range that lands in f32's NORMAL range. These seven values are
    /// the ones that pin both paths — every tensor in hs-rerank-1 is F16, so a
    /// wrong decode here is a silently wrong judge, not a load failure.
    #[test]
    fn f16_decode_pins_the_rebias_and_subnormal_path() {
        // (bits, expected) — 1.0, -2.0, max finite, smallest subnormal, ±0.
        let pins: [(u16, f32); 6] = [
            (0x3C00, 1.0),
            (0xC000, -2.0),
            (0x7BFF, 65504.0),
            (0x0001, 5.960_464_477_539_063e-8),
            (0x7C00, f32::INFINITY),
            (0x0000, 0.0),
        ];
        for (bits, want) in pins {
            let got = half_to_f32(bits);
            assert_eq!(
                got.to_bits(),
                want.to_bits(),
                "f16 0x{bits:04X}: got {got:?} want {want:?}"
            );
        }
        // NaN keeps its payload and stays NaN (a payload-preserving compare
        // would be a false failure, so test the class, not the bits).
        assert!(half_to_f32(0x7E00).is_nan(), "0x7E00 must decode to NaN");
        assert!(
            half_to_f32(0xFE00).is_nan(),
            "sign must not change NaN-ness"
        );
        // Negative zero is NOT positive zero: a sign-losing decode would flip
        // the sign bit and `-0.0 == 0.0` would hide it.
        assert_eq!(half_to_f32(0x8000).to_bits(), (-0.0f32).to_bits());
        // The BF16 arm must be untouched: 0x3F80 bf16 is 1.0, and it is a shift.
        assert_eq!(f32::from_bits((0x3F80u32) << 16), 1.0);
    }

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

    /// One file with a 5x2 F32 tensor (0..10) and a 3x2 F16 tensor.
    fn stream_fixture(tag: &str) -> std::path::PathBuf {
        let dir = std::env::temp_dir().join(format!("egr-st-stream-{tag}-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("s.safetensors");
        let header = r#"{"u":{"dtype":"F32","shape":[5,2],"data_offsets":[0,40]},"h":{"dtype":"F16","shape":[3,2],"data_offsets":[40,52]}}"#;
        let mut bytes = Vec::new();
        bytes.extend_from_slice(&(header.len() as u64).to_le_bytes());
        bytes.extend_from_slice(header.as_bytes());
        for v in 0..10u32 {
            bytes.extend_from_slice(&(v as f32).to_le_bytes());
        }
        for bits in [0x3c00u16, 0x4000, 0xc000, 0x0001, 0x7bff, 0x8000] {
            bytes.extend_from_slice(&bits.to_le_bytes());
        }
        std::fs::write(&path, &bytes).unwrap();
        path
    }

    /// The load-bearing shape: 5 rows in bands of 2 must end with a 1-row
    /// remainder, and the row/rows arguments must say so. A reader that only
    /// handled multiples of the chunk would silently drop the tail of the
    /// embedding table (256000 rows is not a multiple of most band sizes).
    #[test]
    fn chunked_read_emits_row_bands_and_a_remainder_band() {
        let path = stream_fixture("bands");
        let mut st = SafetensorsFile::open(&path).expect("open");
        let mut bands: Vec<(usize, usize, Vec<f32>)> = Vec::new();
        // 16 bytes = 2 rows of [5,2] f32.
        let shape = st
            .read_f32_chunked("u", 16, |vals, row, rows| {
                bands.push((row, rows, vals.to_vec()));
                Ok(())
            })
            .expect("chunked read");
        assert_eq!(shape, vec![5, 2]);
        let summary: Vec<(usize, usize, usize)> =
            bands.iter().map(|(r, n, v)| (*r, *n, v.len())).collect();
        assert_eq!(summary, vec![(0, 5, 4), (2, 5, 4), (4, 5, 2)]);
        let flat: Vec<f32> = bands.into_iter().flat_map(|(_, _, v)| v).collect();
        assert_eq!(flat, (0..10).map(|v| v as f32).collect::<Vec<_>>());
        let _ = std::fs::remove_dir_all(path.parent().unwrap());
    }

    /// A cap smaller than one row must clamp to a row, not emit a partial row
    /// the caller cannot place.
    #[test]
    fn chunk_smaller_than_a_row_is_clamped_to_a_whole_row() {
        let path = stream_fixture("clamp");
        let mut st = SafetensorsFile::open(&path).expect("open");
        let mut rows_seen = Vec::new();
        let mut lens = Vec::new();
        st.read_f32_chunked("u", 1, |vals, row, _| {
            rows_seen.push(row);
            lens.push(vals.len());
            Ok(())
        })
        .expect("chunked read");
        assert_eq!(rows_seen, vec![0, 1, 2, 3, 4]);
        assert_eq!(lens, vec![2; 5]);
        let _ = std::fs::remove_dir_all(path.parent().unwrap());
    }

    /// The streamed path must equal the whole read bit-for-bit: it is the path
    /// every real checkpoint takes, and F16 is a real decode.
    #[test]
    fn streamed_read_equals_the_whole_read() {
        let path = stream_fixture("equal");
        let mut st = SafetensorsFile::open(&path).expect("open");

        let (want_h, _) = st.read_f32("h").expect("whole f16");
        // 4 bytes = one [3,2] f16 row.
        let (got_h, shape_h) = st
            .read_f32_streamed_with("h", 0, 4)
            .expect("streamed f16");
        assert_eq!(shape_h, vec![3, 2]);
        assert_eq!(
            got_h.iter().map(|f| f.to_bits()).collect::<Vec<_>>(),
            want_h.iter().map(|f| f.to_bits()).collect::<Vec<_>>(),
            "f16 must decode identically banded or whole"
        );

        let (want_u, _) = st.read_f32("u").expect("whole f32");
        let (got_u, _) = st
            .read_f32_streamed_with("u", 0, 16)
            .expect("streamed f32");
        assert_eq!(got_u, want_u);
        // Below the threshold the public entry point must still be correct.
        let (small, _) = st.read_f32_streamed("u").expect("small tensor");
        assert_eq!(small, want_u);
        let _ = std::fs::remove_dir_all(path.parent().unwrap());
    }

    /// A sink refusal must stop the read, not be swallowed by the loop.
    #[test]
    fn sink_error_propagates() {
        let path = stream_fixture("sink");
        let mut st = SafetensorsFile::open(&path).expect("open");
        let err = st
            .read_f32_chunked("u", 16, |_, _, _| Err(anyhow::anyhow!("stop here")))
            .expect_err("sink error must surface");
        assert!(err.to_string().contains("stop here"), "got: {err}");
        let _ = std::fs::remove_dir_all(path.parent().unwrap());
    }
}
