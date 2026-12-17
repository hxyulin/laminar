//! Zero-dependency `.safetensors` checkpoint serializer and loader for weights,
//! gradients, and persistent optimizer states.
//!
//! Conforms to the standard Hugging Face Safetensors binary layout:
//! `[u64 LE header_len][UTF-8 JSON header][contiguous raw tensor payloads]`.

use std::{collections::BTreeMap, fs, path::Path};

use anyhow::{Context as _, bail, ensure};
use serde::{Deserialize, Serialize};

use crate::graph::DType;

/// One raw tensor entry stored inside a `.safetensors` checkpoint.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CheckpointTensor {
    /// Element storage dtype.
    pub dtype: DType,
    /// Concrete tensor shape.
    pub shape: Vec<usize>,
    /// Little-endian raw tensor payload bytes.
    pub data: Vec<u8>,
}

impl CheckpointTensor {
    /// Builds a `F32` tensor from a slice of `f32` values.
    #[must_use]
    pub fn from_f32(shape: Vec<usize>, values: &[f32]) -> Self {
        let mut data = Vec::with_capacity(values.len() * 4);
        for &v in values {
            data.extend_from_slice(&v.to_le_bytes());
        }
        Self {
            dtype: DType::F32,
            shape,
            data,
        }
    }

    /// Builds a `Bf16` tensor from `f32` values (round-to-nearest-even).
    #[must_use]
    pub fn from_f32_as_bf16(shape: Vec<usize>, values: &[f32]) -> Self {
        let mut data = Vec::with_capacity(values.len() * 2);
        for &v in values {
            data.extend_from_slice(&f32_to_bf16(v).to_le_bytes());
        }
        Self {
            dtype: DType::Bf16,
            shape,
            data,
        }
    }

    /// Decodes this tensor into `Vec<f32>` (supports `F32` and `Bf16`).
    pub fn to_f32(&self) -> anyhow::Result<Vec<f32>> {
        match self.dtype {
            DType::F32 => {
                ensure!(
                    self.data.len().is_multiple_of(4),
                    "corrupt F32 tensor byte length {}",
                    self.data.len()
                );
                Ok(self
                    .data
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .map(|c| f32::from_le_bytes(*c))
                    .collect())
            }
            DType::Bf16 => {
                ensure!(
                    self.data.len().is_multiple_of(2),
                    "corrupt BF16 tensor byte length {}",
                    self.data.len()
                );
                Ok(self
                    .data
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .map(|c| bf16_to_f32(u16::from_le_bytes(*c)))
                    .collect())
            }
            other => bail!("CheckpointTensor::to_f32 does not yet decode dtype {other}"),
        }
    }
}

/// Loaded `.safetensors` checkpoint bundle.
#[derive(Debug, Clone, Default)]
pub struct CheckpointBundle {
    /// Named tensor payloads.
    pub tensors: BTreeMap<String, CheckpointTensor>,
    /// Optional `__metadata__` key-value strings (e.g. `step`, `lr`, `arch`).
    pub metadata: BTreeMap<String, String>,
}

#[derive(Debug, Serialize, Deserialize)]
struct StTensorHeader {
    dtype: String,
    shape: Vec<usize>,
    data_offsets: [usize; 2],
}

fn dtype_to_st(dt: DType) -> anyhow::Result<&'static str> {
    match dt {
        DType::F64 => Ok("F64"),
        DType::F32 => Ok("F32"),
        DType::Bf16 => Ok("BF16"),
        DType::F16 => Ok("F16"),
        DType::Fp8E4m3 => Ok("F8_E4M3"),
        DType::Int8 => Ok("I8"),
        DType::U8 => Ok("U8"),
        DType::U16 => Ok("U16"),
        DType::U32 => Ok("U32"),
        DType::I64 => Ok("I64"),
        DType::U64 => Ok("U64"),
        DType::I32 => Ok("I32"),
        other => bail!("unsupported safetensors dtype {other}"),
    }
}

fn st_to_dtype(s: &str) -> anyhow::Result<DType> {
    match s {
        "F64" => Ok(DType::F64),
        "F32" => Ok(DType::F32),
        "BF16" => Ok(DType::Bf16),
        "F16" => Ok(DType::F16),
        "F8_E4M3" | "U8" => Ok(DType::Fp8E4m3),
        "I8" => Ok(DType::Int8),
        "U16" => Ok(DType::U16),
        "U32" => Ok(DType::U32),
        "I64" => Ok(DType::I64),
        "U64" => Ok(DType::U64),
        "I32" => Ok(DType::I32),
        other => bail!("unknown safetensors dtype {other:?}"),
    }
}

/// Converts IEEE-754 `f32` to `bf16` bits using round-to-nearest-even.
#[must_use]
pub fn f32_to_bf16(v: f32) -> u16 {
    let bits = v.to_bits();
    if (bits & 0x7FFF_FFFF) > 0x7F80_0000 {
        return ((bits >> 16) | 0x0040) as u16;
    }
    let lsb = (bits >> 16) & 1;
    let rounded = bits.wrapping_add(0x7FFF + lsb);
    (rounded >> 16) as u16
}

/// Converts `bf16` bits back to IEEE-754 `f32`.
#[must_use]
pub fn bf16_to_f32(bits: u16) -> f32 {
    f32::from_bits(u32::from(bits) << 16)
}

/// Serializes `bundle` into standard `.safetensors` bytes.
pub fn encode_safetensors(bundle: &CheckpointBundle) -> anyhow::Result<Vec<u8>> {
    let mut header = serde_json::Map::new();
    if !bundle.metadata.is_empty() {
        let mut meta = serde_json::Map::new();
        for (k, v) in &bundle.metadata {
            meta.insert(k.clone(), serde_json::Value::String(v.clone()));
        }
        header.insert("__metadata__".to_owned(), serde_json::Value::Object(meta));
    }

    let mut offset = 0usize;
    let mut total_payload = 0usize;
    for (name, tensor) in &bundle.tensors {
        let start = offset;
        let end = start + tensor.data.len();
        offset = end;
        total_payload = end;
        let entry = StTensorHeader {
            dtype: dtype_to_st(tensor.dtype)?.to_owned(),
            shape: tensor.shape.clone(),
            data_offsets: [start, end],
        };
        header.insert(name.clone(), serde_json::to_value(entry)?);
    }

    let header_bytes = serde_json::to_vec(&serde_json::Value::Object(header))?;
    let header_len = header_bytes.len() as u64;
    let mut out = Vec::with_capacity(8 + header_bytes.len() + total_payload);
    out.extend_from_slice(&header_len.to_le_bytes());
    out.extend_from_slice(&header_bytes);
    for tensor in bundle.tensors.values() {
        out.extend_from_slice(&tensor.data);
    }
    Ok(out)
}

/// Decodes standard `.safetensors` bytes into a [`CheckpointBundle`].
pub fn decode_safetensors(bytes: &[u8]) -> anyhow::Result<CheckpointBundle> {
    ensure!(
        bytes.len() >= 8,
        "safetensors file shorter than 8-byte header"
    );
    let header_len = usize::try_from(u64::from_le_bytes([
        bytes[0], bytes[1], bytes[2], bytes[3], bytes[4], bytes[5], bytes[6], bytes[7],
    ]))
    .context("safetensors header length overflow")?;
    ensure!(
        8 + header_len <= bytes.len(),
        "safetensors header length {header_len} exceeds file size {}",
        bytes.len()
    );
    let header_val: serde_json::Value =
        serde_json::from_slice(&bytes[8..8 + header_len]).context("invalid safetensors JSON")?;
    let obj = header_val
        .as_object()
        .context("safetensors header must be a JSON object")?;
    let payload = &bytes[8 + header_len..];

    let mut bundle = CheckpointBundle::default();
    for (k, v) in obj {
        if k == "__metadata__" {
            if let Some(meta_obj) = v.as_object() {
                for (mk, mv) in meta_obj {
                    if let Some(s) = mv.as_str() {
                        bundle.metadata.insert(mk.clone(), s.to_owned());
                    }
                }
            }
            continue;
        }
        let info: StTensorHeader = serde_json::from_value(v.clone())
            .with_context(|| format!("invalid safetensors entry for {k:?}"))?;
        let [start, end] = info.data_offsets;
        ensure!(
            start <= end && end <= payload.len(),
            "safetensors offsets [{start}, {end}] out of range for {k:?} (payload {})",
            payload.len()
        );
        bundle.tensors.insert(
            k.clone(),
            CheckpointTensor {
                dtype: st_to_dtype(&info.dtype)?,
                shape: info.shape,
                data: payload[start..end].to_vec(),
            },
        );
    }
    Ok(bundle)
}

/// Writes `bundle` to `path` in `.safetensors` format.
pub fn save_safetensors(path: impl AsRef<Path>, bundle: &CheckpointBundle) -> anyhow::Result<()> {
    let encoded = encode_safetensors(bundle)?;
    if let Some(parent) = path.as_ref().parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent)?;
    }
    fs::write(path.as_ref(), encoded)
        .with_context(|| format!("failed to write safetensors {}", path.as_ref().display()))
}

/// Reads a `.safetensors` file from `path`.
pub fn load_safetensors(path: impl AsRef<Path>) -> anyhow::Result<CheckpointBundle> {
    let bytes = fs::read(path.as_ref())
        .with_context(|| format!("failed to read safetensors {}", path.as_ref().display()))?;
    decode_safetensors(&bytes)
}
