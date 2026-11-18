//! Minimal safetensors reader.
//!
//! Deliberately hand-rolled rather than `safetensors::SafeTensors::deserialize`:
//! the file is 1.49 GB and the box has ~3 GB available, so a whole-file load
//! plus an f32 conversion would peak at ~2.6 GB. Here the header is parsed once
//! and every tensor is `seek`ed and read on its own, so peak extra memory is one
//! tensor.
//!
//! Only BF16 and F32 are supported; both are what this checkpoint contains. Any
//! other dtype is a hard error rather than a silent reinterpret (house rule: no
//! silent failures).

use std::collections::HashMap;
use std::fs::File;
use std::io::{BufReader, Read, Seek, SeekFrom};

use burn::tensor::{Tensor, TensorData};

pub struct SafetensorsFile {
    file: BufReader<File>,
    data_start: u64,
    entries: HashMap<String, (String, Vec<usize>, u64, u64)>, // dtype, shape, begin, end
}

impl SafetensorsFile {
    pub fn open(path: &str) -> Result<Self, String> {
        let mut file = BufReader::new(File::open(path).map_err(|e| format!("open {path}: {e}"))?);
        let mut len_bytes = [0u8; 8];
        file.read_exact(&mut len_bytes)
            .map_err(|e| format!("read header length: {e}"))?;
        let header_len = u64::from_le_bytes(len_bytes);
        // 64 MiB is far above this checkpoint's ~171 KB header; a larger value
        // means the file is not safetensors or is truncated mid-stream.
        if header_len == 0 || header_len > 64 * 1024 * 1024 {
            return Err(format!(
                "implausible safetensors header length {header_len}"
            ));
        }
        let mut header_bytes = vec![0u8; header_len as usize];
        file.read_exact(&mut header_bytes)
            .map_err(|e| format!("read header: {e}"))?;
        let header: serde_json::Value =
            serde_json::from_slice(&header_bytes).map_err(|e| format!("parse header json: {e}"))?;
        let obj = header
            .as_object()
            .ok_or_else(|| "safetensors header is not a JSON object".to_string())?;

        let mut entries = HashMap::with_capacity(obj.len());
        for (name, meta) in obj {
            if name == "__metadata__" {
                continue;
            }
            let dtype = meta
                .get("dtype")
                .and_then(|v| v.as_str())
                .ok_or_else(|| format!("{name}: missing dtype"))?
                .to_string();
            let shape: Vec<usize> = meta
                .get("shape")
                .and_then(|v| v.as_array())
                .ok_or_else(|| format!("{name}: missing shape"))?
                .iter()
                .map(|d| {
                    d.as_u64()
                        .map(|x| x as usize)
                        .ok_or_else(|| format!("{name}: non-integer dim"))
                })
                .collect::<Result<_, _>>()?;
            let offs = meta
                .get("data_offsets")
                .and_then(|v| v.as_array())
                .ok_or_else(|| format!("{name}: missing data_offsets"))?;
            if offs.len() != 2 {
                return Err(format!("{name}: data_offsets must have 2 entries"));
            }
            let begin = offs[0]
                .as_u64()
                .ok_or_else(|| format!("{name}: bad begin"))?;
            let end = offs[1].as_u64().ok_or_else(|| format!("{name}: bad end"))?;
            let expected: u64 = shape.iter().product::<usize>() as u64
                * match dtype.as_str() {
                    "BF16" | "F16" => 2,
                    "F32" => 4,
                    other => return Err(format!("{name}: unsupported dtype {other}")),
                };
            if end < begin || end - begin != expected {
                // Catches a truncated or still-streaming download: the header
                // promises `expected` bytes but the offsets disagree.
                return Err(format!(
                    "{name}: byte span {} does not match shape/ dtype ({expected}) — file may be truncated",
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

    /// Read one tensor as row-major f32 (bf16 widened exactly, no rounding loss).
    pub fn read_f32(&mut self, name: &str) -> Result<(Vec<f32>, Vec<usize>), String> {
        let (dtype, shape, begin, end) = self
            .entries
            .get(name)
            .ok_or_else(|| format!("tensor not found: {name}"))?
            .clone();
        let mut raw = vec![0u8; (end - begin) as usize];
        self.file
            .seek(SeekFrom::Start(self.data_start + begin))
            .map_err(|e| format!("seek {name}: {e}"))?;
        self.file
            .read_exact(&mut raw)
            .map_err(|e| format!("read {name}: {e}"))?;
        let data = match dtype.as_str() {
            "BF16" => raw
                .chunks_exact(2)
                .map(|c| {
                    // bf16 -> f32 is a pure bit shift: the top 16 bits are the
                    // f32 sign+exponent+high-mantissa.
                    f32::from_bits((u16::from_le_bytes([c[0], c[1]]) as u32) << 16)
                })
                .collect(),
            "F32" => raw
                .chunks_exact(4)
                .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect(),
            other => return Err(format!("{name}: unsupported dtype {other}")),
        };
        Ok((data, shape))
    }

    /// Read one tensor directly as a burn tensor on `device`.
    pub fn read_tensor<const D: usize>(
        &mut self,
        name: &str,
        device: &burn::tensor::Device,
    ) -> Result<Tensor<D>, String> {
        let (data, shape) = self.read_f32(name)?;
        if shape.len() != D {
            return Err(format!(
                "{name}: expected {D} dims, tensor has {} ({shape:?})",
                shape.len()
            ));
        }
        Ok(Tensor::<D>::from_data(TensorData::new(data, shape), device))
    }
}
