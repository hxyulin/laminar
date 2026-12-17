//! First-class block-quantization ([`BlockQuantSpec`]) and tile-layout ([`TileLayout`])
//! descriptors for Laminar's multi-backend Kernel DSL.
//!
//! Bridges logical element/scale storage layouts across CUDA (`NVFP4` / `MXFP8` / `FP8`),
//! Apple Metal (`Q4G64` split-SOA affine), Vulkan, and host CPU SIMD with hardware shared-memory
//! and vector-width constraints from [`TargetSpec`].

use std::{fmt, str::FromStr};

use anyhow::{bail, ensure};
use serde::{Deserialize, Serialize};

use crate::{
    dsl::schedule::TileSchedule, dsl::spec::QuantEncoding, graph::DType, target::TargetSpec,
};

/// Logical weight / activation element format for [`BlockQuantSpec`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum QuantFormat {
    /// NVIDIA NVFP4: 4-bit E2M1 payload with per-group FP8 E4M3 scales and an F32 outer scale.
    Nvfp4,
    /// OCP MXFP8: 8-bit E4M3 payload with per-group UE8M0 power-of-two scales.
    Mxfp8,
    /// 4-bit affine integer quantization (`w = q * scale + bias`) with 64-element groups.
    Q4G64,
    /// 4-bit integer quantization with 32-element groups and FP16 scales.
    Q4G32,
    /// OCP FP8 E4M3 without block scales.
    Fp8E4m3,
    /// Signed 8-bit integer (`int8_t`) for full-rate INT8 Tensor Core (`m16n8k32`) and `dp4a` execution.
    Int8,
    /// Brain floating point 16-bit (`bfloat16`).
    Bf16,
    /// IEEE-754 16-bit floating point (`half`).
    F16,
    /// IEEE-754 32-bit floating point (`float`).
    F32,
}

impl QuantFormat {
    /// Storage bits per logical payload element (excluding companion block-scale tensors).
    #[must_use]
    pub const fn payload_bits(self) -> u32 {
        match self {
            Self::F32 => 32,
            Self::Bf16 | Self::F16 => 16,
            Self::Fp8E4m3 | Self::Mxfp8 | Self::Int8 => 8,
            Self::Nvfp4 | Self::Q4G64 | Self::Q4G32 => 4,
        }
    }

    /// Canonical lowercase format identifier.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Nvfp4 => "nvfp4",
            Self::Mxfp8 => "mxfp8",
            Self::Q4G64 => "q4_g64",
            Self::Q4G32 => "q4_g32",
            Self::Fp8E4m3 => "fp8_e4m3",
            Self::Int8 => "int8",
            Self::Bf16 => "bf16",
            Self::F16 => "f16",
            Self::F32 => "f32",
        }
    }

    /// Default [`BlockQuantSpec`] preset for this format.
    #[must_use]
    pub const fn default_spec(self) -> BlockQuantSpec {
        match self {
            Self::Nvfp4 => BlockQuantSpec::nvfp4(),
            Self::Mxfp8 => BlockQuantSpec::mxfp8(),
            Self::Q4G64 => BlockQuantSpec::q4_g64(),
            Self::Q4G32 => BlockQuantSpec::q4_g32(),
            Self::Fp8E4m3 => BlockQuantSpec::fp8(),
            Self::Int8 => BlockQuantSpec::int8(),
            Self::Bf16 => BlockQuantSpec::bf16(),
            Self::F16 => BlockQuantSpec::f16(),
            Self::F32 => BlockQuantSpec::f32(),
        }
    }
}

impl fmt::Display for QuantFormat {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for QuantFormat {
    type Err = anyhow::Error;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.trim().to_ascii_lowercase().as_str() {
            "nvfp4" => Ok(Self::Nvfp4),
            "mxfp8" => Ok(Self::Mxfp8),
            "q4_g64" | "int4_g64" => Ok(Self::Q4G64),
            "q4_g32" | "int4_g32" => Ok(Self::Q4G32),
            "fp8_e4m3" | "fp8" => Ok(Self::Fp8E4m3),
            "int8" | "i8" => Ok(Self::Int8),
            "bf16" => Ok(Self::Bf16),
            "f16" | "fp16" => Ok(Self::F16),
            "f32" | "fp32" => Ok(Self::F32),
            other => bail!(
                "unknown quant format {other:?}; expected nvfp4, mxfp8, q4_g64, q4_g32, fp8_e4m3, int8, bf16, f16, or f32"
            ),
        }
    }
}

/// Per-group scale element representation used by a [`BlockQuantSpec`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ScaleDType {
    /// Unscaled format (no companion group-scale tensor).
    None,
    /// 8-bit FP8 E4M3 scale per group (NVFP4).
    Fp8E4m3,
    /// 8-bit unsigned exponent-only UE8M0 power-of-two scale per group (MXFP8).
    Ue8m0,
    /// 16-bit IEEE half scale per group (Q4G32).
    F16,
    /// Paired 16-bit half scale + 16-bit half affine bias per group (Q4G64).
    F16ScaleBias,
    /// 32-bit IEEE float scale per group.
    F32,
}

impl ScaleDType {
    /// Byte size of one group's scale (and bias, if affine) metadata entry.
    #[must_use]
    pub const fn bytes_per_group(self) -> usize {
        match self {
            Self::None => 0,
            Self::Fp8E4m3 | Self::Ue8m0 => 1,
            Self::F16 => 2,
            Self::F16ScaleBias | Self::F32 => 4,
        }
    }

    /// Short lowercase identifier for diagnostics and JSON.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::None => "none",
            Self::Fp8E4m3 => "fp8_e4m3",
            Self::Ue8m0 => "ue8m0",
            Self::F16 => "f16",
            Self::F16ScaleBias => "f16_scale_bias",
            Self::F32 => "f32",
        }
    }
}

impl fmt::Display for ScaleDType {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Complete descriptor of a block-quantized or dense floating-point tensor format.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct BlockQuantSpec {
    /// Element storage format.
    pub format: QuantFormat,
    /// Number of logical elements sharing one block scale (`1` for ungrouped formats).
    pub group_size: u32,
    /// Per-group scale dtype (`ScaleDType::None` for ungrouped formats).
    pub scale_dtype: ScaleDType,
    /// Whether a per-tensor/per-expert F32 outer global scale accompanies the block scales (`NVFP4`).
    pub has_global_scale: bool,
    /// Whether scales live in a separate structure-of-arrays (SOA) tensor rather than interleaved
    /// inline with payload words (true for Metal `Q4G64` split-SOA and CUDA `NVFP4`/`MXFP8`).
    pub soa_scales: bool,
}

impl BlockQuantSpec {
    /// NVIDIA Blackwell/Ada NVFP4 (`E2M1`, 16-elem groups, `FP8 E4M3` SOA scales + `F32` outer scale).
    #[must_use]
    pub const fn nvfp4() -> Self {
        Self {
            format: QuantFormat::Nvfp4,
            group_size: 16,
            scale_dtype: ScaleDType::Fp8E4m3,
            has_global_scale: true,
            soa_scales: true,
        }
    }

    /// OCP MXFP8 (`E4M3`, 32-elem groups, `UE8M0` SOA scales).
    #[must_use]
    pub const fn mxfp8() -> Self {
        Self {
            format: QuantFormat::Mxfp8,
            group_size: 32,
            scale_dtype: ScaleDType::Ue8m0,
            has_global_scale: false,
            soa_scales: true,
        }
    }

    /// Affine 4-bit group-64 quantization (`Q4G64`, `F16` scale+bias split SOA layout).
    #[must_use]
    pub const fn q4_g64() -> Self {
        Self {
            format: QuantFormat::Q4G64,
            group_size: 64,
            scale_dtype: ScaleDType::F16ScaleBias,
            has_global_scale: false,
            soa_scales: true,
        }
    }

    /// Symmetric/affine 4-bit group-32 quantization (`Q4G32`, `F16` per-group scale).
    #[must_use]
    pub const fn q4_g32() -> Self {
        Self {
            format: QuantFormat::Q4G32,
            group_size: 32,
            scale_dtype: ScaleDType::F16,
            has_global_scale: false,
            soa_scales: false,
        }
    }

    /// Ungrouped OCP FP8 E4M3.
    #[must_use]
    pub const fn fp8() -> Self {
        Self {
            format: QuantFormat::Fp8E4m3,
            group_size: 1,
            scale_dtype: ScaleDType::None,
            has_global_scale: false,
            soa_scales: false,
        }
    }

    /// Ungrouped signed 8-bit integer (`int8_t`).
    #[must_use]
    pub const fn int8() -> Self {
        Self {
            format: QuantFormat::Int8,
            group_size: 1,
            scale_dtype: ScaleDType::None,
            has_global_scale: false,
            soa_scales: false,
        }
    }

    /// Dense BF16 (`bfloat16`).
    #[must_use]
    pub const fn bf16() -> Self {
        Self {
            format: QuantFormat::Bf16,
            group_size: 1,
            scale_dtype: ScaleDType::None,
            has_global_scale: false,
            soa_scales: false,
        }
    }

    /// Dense IEEE FP16 (`half`).
    #[must_use]
    pub const fn f16() -> Self {
        Self {
            format: QuantFormat::F16,
            group_size: 1,
            scale_dtype: ScaleDType::None,
            has_global_scale: false,
            soa_scales: false,
        }
    }

    /// Dense IEEE FP32 (`float`).
    #[must_use]
    pub const fn f32() -> Self {
        Self {
            format: QuantFormat::F32,
            group_size: 1,
            scale_dtype: ScaleDType::None,
            has_global_scale: false,
            soa_scales: false,
        }
    }

    /// Converts this [`BlockQuantSpec`] into its unified [`crate::format::TensorFormat`].
    #[must_use]
    pub const fn to_tensor_format(self) -> crate::format::TensorFormat {
        crate::format::TensorFormat::from_block_quant_spec(self)
    }

    /// Constructs a validated [`BlockQuantSpec`] from a `.lam` `BlockQuant<format, group_size>`
    /// annotation.
    pub fn from_format_and_group(format: QuantFormat, group_size: u32) -> anyhow::Result<Self> {
        let preset = format.default_spec();
        ensure!(
            group_size > 0,
            "BlockQuant<{format}, {group_size}>: group_size must be > 0"
        );
        match format {
            QuantFormat::Nvfp4 => ensure!(
                group_size == 16,
                "BlockQuant<nvfp4, {group_size}>: NVFP4 requires group_size = 16"
            ),
            QuantFormat::Mxfp8 => ensure!(
                group_size == 32,
                "BlockQuant<mxfp8, {group_size}>: MXFP8 requires group_size = 32"
            ),
            QuantFormat::Q4G64 => ensure!(
                group_size == 64,
                "BlockQuant<q4_g64, {group_size}>: Q4G64 requires group_size = 64"
            ),
            QuantFormat::Q4G32 => ensure!(
                group_size == 32,
                "BlockQuant<q4_g32, {group_size}>: Q4G32 requires group_size = 32"
            ),
            QuantFormat::Fp8E4m3
            | QuantFormat::Int8
            | QuantFormat::Bf16
            | QuantFormat::F16
            | QuantFormat::F32 => {
                ensure!(
                    group_size == 1,
                    "BlockQuant<{format}, {group_size}>: ungrouped format `{format}` requires group_size = 1"
                );
            }
        }
        Ok(preset)
    }

    /// Effective amortized storage bits per weight element (payload + block scales).
    #[must_use]
    pub fn bits_per_weight(self) -> f64 {
        let payload = f64::from(self.format.payload_bits());
        let scale_bytes = self.scale_dtype.bytes_per_group();
        if scale_bytes == 0 || self.group_size == 0 {
            payload
        } else {
            payload + (scale_bytes as f64 * 8.0) / f64::from(self.group_size)
        }
    }

    /// Payload storage bytes for `elems` logical elements (excluding scale buffers).
    #[must_use]
    pub const fn payload_bytes(self, elems: usize) -> usize {
        elems
            .saturating_mul(self.format.payload_bits() as usize)
            .div_ceil(8)
    }

    /// Companion block-scale storage bytes for `elems` logical elements.
    #[must_use]
    pub const fn scale_bytes(self, elems: usize) -> usize {
        let per_group = self.scale_dtype.bytes_per_group();
        if per_group == 0 || self.group_size == 0 {
            0
        } else {
            elems
                .div_ceil(self.group_size as usize)
                .saturating_mul(per_group)
        }
    }

    /// Total storage bytes for `elems` logical elements (payload + block scales).
    #[must_use]
    pub const fn bytes_for_elems(self, elems: usize) -> usize {
        self.payload_bytes(elems)
            .saturating_add(self.scale_bytes(elems))
    }

    /// Canonical short name (`"nvfp4"`, `"mxfp8"`, `"q4_g64"`, `"q4_g32"`, `"fp8_e4m3"`, `"bf16"`, `"f16"`, `"f32"`).
    #[must_use]
    pub const fn canonical_name(self) -> &'static str {
        self.format.as_str()
    }

    /// Converts this descriptor into the corresponding DSL [`QuantEncoding`].
    #[must_use]
    pub const fn to_quant_encoding(self) -> QuantEncoding {
        match self.format {
            QuantFormat::Nvfp4 => QuantEncoding::Nvfp4,
            QuantFormat::Mxfp8 => QuantEncoding::Mxfp8,
            QuantFormat::Q4G64 => QuantEncoding::Int4G64,
            QuantFormat::Q4G32 => QuantEncoding::Int4G32,
            QuantFormat::Fp8E4m3 => QuantEncoding::Fp8E4m3,
            QuantFormat::Int8 => QuantEncoding::Int8,
            QuantFormat::Bf16 => QuantEncoding::Bf16,
            QuantFormat::F16 => QuantEncoding::F16,
            QuantFormat::F32 => QuantEncoding::F32,
        }
    }

    /// Converts a DSL [`QuantEncoding`] into its canonical [`BlockQuantSpec`], returning `None`
    /// for non-numeric index/pointer encodings (`I32`, `U32`, `U64`).
    #[must_use]
    pub const fn from_quant_encoding(enc: QuantEncoding) -> Option<Self> {
        match enc {
            QuantEncoding::Nvfp4 => Some(Self::nvfp4()),
            QuantEncoding::Mxfp8 => Some(Self::mxfp8()),
            QuantEncoding::Int4G64 => Some(Self::q4_g64()),
            QuantEncoding::Int4G32 => Some(Self::q4_g32()),
            QuantEncoding::Fp8E4m3 => Some(Self::fp8()),
            QuantEncoding::Int8 => Some(Self::int8()),
            QuantEncoding::Bf16 => Some(Self::bf16()),
            QuantEncoding::F16 => Some(Self::f16()),
            QuantEncoding::F32 => Some(Self::f32()),
            QuantEncoding::F64
            | QuantEncoding::U8
            | QuantEncoding::U16
            | QuantEncoding::I32
            | QuantEncoding::U32
            | QuantEncoding::I64
            | QuantEncoding::U64 => None,
        }
    }

    /// Converts this descriptor into the corresponding Graph IR [`DType`].
    #[must_use]
    pub const fn to_dtype(self) -> DType {
        match self.format {
            QuantFormat::Nvfp4 => DType::Nvfp4,
            QuantFormat::Mxfp8 => DType::Mxfp8,
            QuantFormat::Q4G64 | QuantFormat::Q4G32 => DType::Int4,
            QuantFormat::Fp8E4m3 => DType::Fp8E4m3,
            QuantFormat::Int8 => DType::Int8,
            QuantFormat::Bf16 => DType::Bf16,
            QuantFormat::F16 => DType::F16,
            QuantFormat::F32 => DType::F32,
        }
    }

    /// Converts a Graph IR [`DType`] into its canonical [`BlockQuantSpec`], returning `None`
    /// for integer index/pointer types (`I32`, `U32`, `U64`).
    #[must_use]
    pub const fn from_dtype(dtype: DType) -> Option<Self> {
        match dtype {
            DType::Nvfp4 => Some(Self::nvfp4()),
            DType::Mxfp8 => Some(Self::mxfp8()),
            DType::Int4 => Some(Self::q4_g32()),
            DType::Fp8E4m3 => Some(Self::fp8()),
            DType::Int8 => Some(Self::int8()),
            DType::Bf16 => Some(Self::bf16()),
            DType::F16 => Some(Self::f16()),
            DType::F32 => Some(Self::f32()),
            DType::F64
            | DType::U8
            | DType::U16
            | DType::I32
            | DType::U32
            | DType::I64
            | DType::U64 => None,
        }
    }
}

impl fmt::Display for BlockQuantSpec {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "BlockQuant<{}, {}>", self.format, self.group_size)
    }
}

impl From<BlockQuantSpec> for QuantEncoding {
    fn from(spec: BlockQuantSpec) -> Self {
        spec.to_quant_encoding()
    }
}

impl TryFrom<QuantEncoding> for BlockQuantSpec {
    type Error = anyhow::Error;

    fn try_from(enc: QuantEncoding) -> Result<Self, Self::Error> {
        Self::from_quant_encoding(enc).ok_or_else(|| {
            anyhow::anyhow!("encoding `{enc}` is an integer/metadata type, not a BlockQuantSpec")
        })
    }
}

impl From<BlockQuantSpec> for DType {
    fn from(spec: BlockQuantSpec) -> Self {
        spec.to_dtype()
    }
}

impl TryFrom<DType> for BlockQuantSpec {
    type Error = anyhow::Error;

    fn try_from(dtype: DType) -> Result<Self, Self::Error> {
        Self::from_dtype(dtype).ok_or_else(|| {
            anyhow::anyhow!("dtype `{dtype}` is an integer/metadata type, not a BlockQuantSpec")
        })
    }
}

/// First-class CTA / workgroup tile layout and shared-memory swizzle descriptor.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct TileLayout {
    /// M tile dimension (rows per CTA/workgroup).
    pub tile_m: u32,
    /// N tile dimension (columns per CTA/workgroup).
    pub tile_n: u32,
    /// K tile dimension (reduction chunk per pipeline stage).
    pub tile_k: u32,
    /// Shared-memory bank-conflict swizzle span in bytes (`0`, `32`, `64`, or `128`).
    pub swizzle_bytes: u32,
    /// Number of asynchronous pipeline stages (`>= 1`).
    pub stages: u32,
    /// Vectorized memory load width in bytes (power of two in `1..=64`).
    pub vec_width: u32,
}

impl TileLayout {
    /// Constructs a [`TileLayout`] with explicit dimensions, swizzle, stages, and vector width.
    #[must_use]
    pub const fn new(
        tile_m: u32,
        tile_n: u32,
        tile_k: u32,
        swizzle_bytes: u32,
        stages: u32,
        vec_width: u32,
    ) -> Self {
        Self {
            tile_m,
            tile_n,
            tile_k,
            swizzle_bytes,
            stages,
            vec_width,
        }
    }

    /// Extracts a [`TileLayout`] from an existing [`TileSchedule`].
    #[must_use]
    pub const fn from_schedule(sched: &TileSchedule) -> Self {
        Self {
            tile_m: sched.tile_m,
            tile_n: sched.tile_n,
            tile_k: sched.tile_k,
            swizzle_bytes: 0,
            stages: sched.stages,
            vec_width: sched.vec_bytes,
        }
    }

    /// Validates structural invariants of this tile layout.
    pub fn validate(&self) -> anyhow::Result<()> {
        ensure!(
            self.tile_m > 0 && self.tile_n > 0 && self.tile_k > 0,
            "Tile<{}, {}, {}>: all tile dimensions must be > 0",
            self.tile_m,
            self.tile_n,
            self.tile_k
        );
        ensure!(
            matches!(self.swizzle_bytes, 0 | 32 | 64 | 128),
            "invalid swizzle_bytes ({}); expected 0, 32, 64, or 128",
            self.swizzle_bytes
        );
        ensure!(
            self.stages >= 1,
            "tile stages ({}) must be >= 1",
            self.stages
        );
        ensure!(
            self.vec_width > 0 && self.vec_width.is_power_of_two() && self.vec_width <= 64,
            "tile vec_width ({}) must be a power of two in 1..=64",
            self.vec_width
        );
        Ok(())
    }

    /// Shared/threadgroup memory footprint in bytes for staging `A[tile_m, tile_k]` and
    /// `B[tile_n, tile_k]` across `stages` pipeline buffers under encodings `(a_quant, b_quant)`.
    #[must_use]
    pub const fn smem_bytes_for(&self, a_quant: BlockQuantSpec, b_quant: BlockQuantSpec) -> usize {
        let a_row = a_quant.bytes_for_elems(self.tile_k as usize);
        let b_row = b_quant.bytes_for_elems(self.tile_k as usize);
        let a_stage = (self.tile_m as usize).saturating_mul(a_row);
        let b_stage = (self.tile_n as usize).saturating_mul(b_row);
        let stages = if self.stages == 0 {
            1
        } else {
            self.stages as usize
        };
        stages.saturating_mul(a_stage.saturating_add(b_stage))
    }

    /// Returns `true` if this tile layout satisfies `target`'s shared-memory and vector-width
    /// limits for explicit operand encodings `(a_quant, b_quant)`.
    #[must_use]
    pub fn fits_target_for(
        &self,
        target: &TargetSpec,
        a_quant: BlockQuantSpec,
        b_quant: BlockQuantSpec,
    ) -> bool {
        if self.validate().is_err() {
            return false;
        }
        if target.arch.is_cpu() {
            return self.swizzle_bytes == 0 && self.vec_width <= 64;
        }
        if self.vec_width > 16 {
            return false;
        }
        self.smem_bytes_for(a_quant, b_quant) <= target.max_smem_per_block
    }

    /// Returns `true` if this tile layout fits within `target`'s hardware limits under a
    /// standard BF16 × BF16 staging footprint.
    #[must_use]
    pub fn fits_target(&self, target: &TargetSpec) -> bool {
        self.fits_target_for(target, BlockQuantSpec::bf16(), BlockQuantSpec::bf16())
    }
}

impl fmt::Display for TileLayout {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "Tile<{}, {}, {}>", self.tile_m, self.tile_n, self.tile_k)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn block_quant_presets_bits_bytes_and_conversions() {
        let nvfp4 = BlockQuantSpec::nvfp4();
        assert_eq!(nvfp4.group_size, 16);
        assert_eq!(nvfp4.scale_dtype, ScaleDType::Fp8E4m3);
        assert!(nvfp4.has_global_scale);
        assert!(nvfp4.soa_scales);
        assert!((nvfp4.bits_per_weight() - 4.5).abs() < 1e-9);
        assert_eq!(nvfp4.bytes_for_elems(16), 9);
        assert_eq!(nvfp4.bytes_for_elems(2048), 1024 + 128);
        assert_eq!(nvfp4.canonical_name(), "nvfp4");
        assert_eq!(nvfp4.to_quant_encoding(), QuantEncoding::Nvfp4);
        assert_eq!(
            BlockQuantSpec::from_quant_encoding(QuantEncoding::Nvfp4),
            Some(nvfp4)
        );
        assert_eq!(nvfp4.to_dtype(), DType::Nvfp4);
        assert_eq!(BlockQuantSpec::from_dtype(DType::Nvfp4), Some(nvfp4));

        let mxfp8 = BlockQuantSpec::mxfp8();
        assert_eq!(mxfp8.group_size, 32);
        assert_eq!(mxfp8.scale_dtype, ScaleDType::Ue8m0);
        assert!(!mxfp8.has_global_scale);
        assert!((mxfp8.bits_per_weight() - 8.25).abs() < 1e-9);
        assert_eq!(mxfp8.bytes_for_elems(32), 33);
        assert_eq!(mxfp8.to_quant_encoding(), QuantEncoding::Mxfp8);
        assert_eq!(mxfp8.to_dtype(), DType::Mxfp8);

        let q4_64 = BlockQuantSpec::q4_g64();
        assert_eq!(q4_64.group_size, 64);
        assert_eq!(q4_64.scale_dtype, ScaleDType::F16ScaleBias);
        assert!(q4_64.soa_scales);
        assert!((q4_64.bits_per_weight() - 4.5).abs() < 1e-9);
        assert_eq!(q4_64.bytes_for_elems(64), 32 + 4);
        assert_eq!(q4_64.to_quant_encoding(), QuantEncoding::Int4G64);

        let q4_32 = BlockQuantSpec::q4_g32();
        assert_eq!(q4_32.group_size, 32);
        assert!((q4_32.bits_per_weight() - 4.5).abs() < 1e-9);
        assert_eq!(q4_32.bytes_for_elems(32), 16 + 2);
        assert_eq!(q4_32.to_quant_encoding(), QuantEncoding::Int4G32);

        assert_eq!(BlockQuantSpec::fp8().bytes_for_elems(64), 64);
        assert_eq!(BlockQuantSpec::bf16().bytes_for_elems(64), 128);
        assert_eq!(BlockQuantSpec::f16().bytes_for_elems(64), 128);
        assert_eq!(BlockQuantSpec::f32().bytes_for_elems(64), 256);
        assert!(BlockQuantSpec::from_quant_encoding(QuantEncoding::I32).is_none());
        assert!(BlockQuantSpec::from_dtype(DType::U64).is_none());

        assert!(BlockQuantSpec::from_format_and_group(QuantFormat::Nvfp4, 16).is_ok());
        assert!(BlockQuantSpec::from_format_and_group(QuantFormat::Nvfp4, 32).is_err());
    }

    #[test]
    fn tile_layout_smem_and_target_fit_checks() {
        let rtx5090 = TargetSpec::from_preset("rtx5090").expect("rtx5090");
        let metal = TargetSpec::from_preset("metal-m5-max").expect("metal-m5-max");
        let cpu = TargetSpec::from_preset("cpu-avx512").expect("cpu-avx512");

        let medium = TileLayout::new(64, 64, 32, 128, 2, 16);
        assert_eq!(
            medium.smem_bytes_for(BlockQuantSpec::bf16(), BlockQuantSpec::bf16()),
            16_384
        );
        assert_eq!(
            medium.smem_bytes_for(BlockQuantSpec::bf16(), BlockQuantSpec::nvfp4()),
            2 * (64 * 64 + 64 * 18)
        );
        assert!(medium.fits_target(&rtx5090));
        assert!(medium.fits_target(&metal));
        assert!(!medium.fits_target(&cpu)); // swizzle_bytes=128 invalid on CPU

        let big = TileLayout::new(128, 128, 64, 128, 3, 16);
        assert_eq!(
            big.smem_bytes_for(BlockQuantSpec::bf16(), BlockQuantSpec::bf16()),
            98_304
        );
        assert!(big.fits_target(&rtx5090)); // 96 KiB <= 99 KiB
        assert!(!big.fits_target(&metal)); // 96 KiB > 32 KiB
        // Under NVFP4 x NVFP4, 128x128x64x3 shrinks to 27_648 B (27 KiB <= 32 KiB) and fits Metal!
        assert_eq!(
            big.smem_bytes_for(BlockQuantSpec::nvfp4(), BlockQuantSpec::nvfp4()),
            27_648
        );
        assert!(big.fits_target_for(&metal, BlockQuantSpec::nvfp4(), BlockQuantSpec::nvfp4()));
        let huge = TileLayout::new(128, 128, 64, 128, 4, 16);
        assert!(!huge.fits_target_for(&metal, BlockQuantSpec::nvfp4(), BlockQuantSpec::nvfp4()));

        let bad_swizzle = TileLayout::new(64, 64, 32, 48, 2, 16);
        assert!(bad_swizzle.validate().is_err());
        assert!(!bad_swizzle.fits_target(&rtx5090));
    }
}
