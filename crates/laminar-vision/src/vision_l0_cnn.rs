//! Large-CNN Intel Iris Xe (Gen12 Xe-LP / Gen12.2) Level Zero OpenCL-C → SPIR-V kernel suite.
//!
//! **Unified core spatial operators**: Generic portable 2D/4D spatial ML operators
//! (`laminar_conv2d_nchw_f32`, `laminar_dwconv2d_nchw_f32`, `laminar_maxpool2d_nchw_f32`,
//! `laminar_bilinear_resize_add_nchw_f32`, `laminar_softmax2d_spatial_f32`) now live directly in
//! Laminar's core `BlockIr` (`stdlib/core/spatial.lam`) and compile across CUDA, Metal, Vulkan,
//! Keel, Level Zero, and pure-Rust CPU/FP64 without requiring the `vision` Cargo feature.
//! This module remains 100% backwards-compatible for Intel Iris Xe Level Zero `fsv16`/`osv16_isv16`
//! CNN callers and FP64 cross-parity verification.
//!
//! Designed for full stock `yolo11.onnx` and `yolo26e2e_pose.onnx` (`640×640`) execution inside a
//! single pre-recorded `LevelZeroGraph` backed by a static USM activation arena:
//! - [`L0VisionSpec::Conv2dFused`]: `osv16_isv16` weights (`intel_sub_group_block_read_us4`),
//!   `fsv16` activations (`intel_sub_group_block_read_us8`/`us4`), `OW_BLK=8/4`, `OC_BLK=32` (`1×1`)
//!   or `OC_BLK=16` (`3×3 s=1,2`), direct NCHW FP32 stem input, `Identity`/`ReLU`/`SiLU`, and
//!   `PreAct`/`PostAct` residual fusion (2.42–2.50 TFLOP/s FP16, 0 register spills on Iris Xe).
//! - [`L0VisionSpec::DepthwiseConv3x3Fused`]: `fsv16` `3×3` depthwise conv (`OW_BLK=8/4`, `SiLU`).
//! - [`L0VisionSpec::SppfMaxPool5x5Fused`]: single-dispatch SLM separable 3× chained `5×5` maxpool
//!   writing directly to concatenated `fsv16` channel slices.
//! - [`L0VisionSpec::NearestUpsample2x`]: `fsv16` `2×` nearest-neighbor upsample with `block_write_us8`.
//! - [`L0VisionSpec::SpatialSelfAttentionPeFused`]: FlashAttention-Xe SIMD16 online-softmax C2PSA
//!   self-attention fused with `3×3` depthwise positional encoding on `V` (`11` ONNX ops → 1 kernel).
//! - [`L0VisionSpec::Yolo11DetectHead`]: single-dispatch FP32 DFL + box (`xywh`) + class sigmoid +
//!   keypoint decode `[1, 4 + C + 2K, 8400]`.
//! - [`L0VisionSpec::Yolo26E2eScoreMax`] & [`L0VisionSpec::Yolo26E2eTopK300Gather`]: exact 3-pass
//!   10-bit IEEE-754 radix threshold + 512-element bitonic sort two-stage TopK-300 (`[1, 300, 14]`).
//! - [`L0VisionSpec::Conv2dDp4aInt8`]: hardware Gen12.2 `dp4a` (`dot_4x8packed_ss_int`) packed
//!   4×INT8 convolution (`3.11–3.35 TOP/s`, 0 register spills).

use std::fmt::Write as _;

use anyhow::ensure;
use serde::{Deserialize, Serialize};

use laminar_core::{
    dsl::{EmittedKernelSource, TargetArch},
    target::TargetSpec,
};

use crate::vision::VisionDType;

/// Fused elementwise activation applied in [`L0VisionSpec`] kernels.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum L0Activation {
    /// No activation (`y = x`).
    Identity,
    /// Rectified linear unit (`y = max(x, 0)`).
    ReLU,
    /// Sigmoid linear unit / Swish (`y = x / (1 + exp(-x))`).
    SiLU,
}

impl L0Activation {
    /// Short lowercase identifier for kernel symbol names.
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Identity => "id",
            Self::ReLU => "relu",
            Self::SiLU => "silu",
        }
    }
}

/// Residual fusion ordering relative to the activation function.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum L0ResidualMode {
    /// No residual tensor input.
    None,
    /// `out = act(conv + res)` (e.g. `PatchKeypointNet` ResBlock).
    PreAct,
    /// `out = act(conv) + res` (e.g. YOLO11 / YOLO26 C3k2, SPPF, C2PSA).
    PostAct,
}

impl L0ResidualMode {
    /// Short lowercase identifier for kernel symbol names.
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::None => "nores",
            Self::PreAct => "preres",
            Self::PostAct => "postres",
        }
    }

    /// Returns `true` when a residual buffer argument is bound.
    #[must_use]
    pub const fn has_residual(self) -> bool {
        !matches!(self, Self::None)
    }
}

/// Declarative specification for Intel Level Zero large-CNN / YOLO vision kernels.
#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(tag = "op", rename_all = "snake_case")]
pub enum L0VisionSpec {
    /// High-throughput `fsv16` / `osv16_isv16` 1×1 or 3×3 Conv2D with `block_read_us8`/`us4`,
    /// optional direct NCHW FP32 stem input, activation, and pre/post-activation residual add.
    Conv2dFused {
        in_ch: usize,
        out_ch: usize,
        in_h: usize,
        in_w: usize,
        kernel_size: usize,
        stride: usize,
        pad: usize,
        activation: L0Activation,
        residual: L0ResidualMode,
        in_nchw_f32: bool,
        dtype: VisionDType,
        accumulate_f32: bool,
    },
    /// `fsv16` 3×3 depthwise convolution (`groups == channels`, `stride == 1`, `pad == 1`).
    DepthwiseConv3x3Fused {
        channels: usize,
        in_h: usize,
        in_w: usize,
        activation: L0Activation,
        residual: L0ResidualMode,
        dtype: VisionDType,
    },
    /// Fused SPPF 3× chained `5×5 s=1 p=2` maxpool in SLM, writing `pool1`, `pool2`, `pool3`
    /// directly to contiguous channel-block slices `[C16..4*C16]` of the concat buffer.
    SppfMaxPool5x5Fused {
        channels: usize,
        height: usize,
        width: usize,
        dtype: VisionDType,
    },
    /// `fsv16` 2× nearest-neighbor upsample (`Resize(mode="nearest", scales=[1,1,2,2])`).
    NearestUpsample2x {
        channels: usize,
        in_h: usize,
        in_w: usize,
        dtype: VisionDType,
    },
    /// FlashAttention-Xe SIMD16 online-softmax C2PSA spatial self-attention fused with `3×3`
    /// depthwise positional encoding on `V` (`out = softmax(Q K^T / sqrt(d_qk)) V + dw3x3(V)`).
    SpatialSelfAttentionPeFused {
        num_heads: usize,
        dim_qk: usize,
        dim_v: usize,
        height: usize,
        width: usize,
        dtype: VisionDType,
    },
    /// Single-dispatch YOLO11 detection + keypoint decode head (`[1, 4 + num_classes + 2*num_kpts, N]`).
    Yolo11DetectHead {
        num_classes: usize,
        num_kpts: usize,
        reg_max: usize,
        h0: usize,
        w0: usize,
        dtype: VisionDType,
    },
    /// Pass 1 of YOLO26 E2E head: computes exact FP32 `max_c sigmoid(cls[a, c])` across all 3 scales.
    Yolo26E2eScoreMax {
        num_classes: usize,
        h0: usize,
        w0: usize,
        dtype: VisionDType,
    },
    /// Pass 2 of YOLO26 E2E head: exact 3-pass 10-bit IEEE-754 radix threshold + 512-elem bitonic
    /// sort two-stage TopK-300 + `xyxy` box and keypoint gather into `[1, top_k, 6 + 2*num_kpts]`.
    Yolo26E2eTopK300Gather {
        num_classes: usize,
        num_kpts: usize,
        top_k: usize,
        h0: usize,
        w0: usize,
        dtype: VisionDType,
    },
    /// Hardware Gen12.2 `dp4a` (`dot_4x8packed_ss_int`) packed 4×INT8 convolution (`1×1` or `3×3`).
    ///
    /// Input activations are packed as `[ceil(in_ch/64), in_h, in_w, 16]` `u32` (each lane holds
    /// 4 contiguous signed `i8` channels) and weights as `[ceil(out_ch/16), ceil(in_ch/64), kh*kw, 16, 16]` `u32`.
    Conv2dDp4aInt8 {
        in_ch: usize,
        out_ch: usize,
        in_h: usize,
        in_w: usize,
        kernel_size: usize,
        stride: usize,
        pad: usize,
        activation: L0Activation,
    },
    /// Fused `u8` BGR bilinear letterbox resize (`[src_h, src_w, 3]` -> `[dst_h, dst_w, 3]` RGB
    /// `/ 255.0` with constant border padding) + stem convolution (`3×3 s=2` or `6×6 s=4`, `p=1`)
    /// writing directly to `fsv16` (`F16`/`F32`) or packed `dp4a_isv64` `u8x4` (`out_dp4a_u8`).
    BgrLetterboxStem {
        src_h: usize,
        src_w: usize,
        dst_h: usize,
        dst_w: usize,
        out_ch: usize,
        kernel_size: usize,
        stride: usize,
        pad: usize,
        pad_value: u8,
        activation: L0Activation,
        dtype: VisionDType,
        out_dp4a_u8: bool,
    },
    /// Hardware Gen12.2 `dp4a` (`dot_4x8packed_us_int`) packed 4×UINT8×INT8 convolution (`1×1` or
    /// `3×3`) with optional PreAct residual add and inline requantization directly into packed
    /// `dp4a_isv64` `u8x4` output (`[ceil(out_ch/64), out_h, out_w, 16]` `u32`).
    Conv2dDp4aU8 {
        in_ch: usize,
        out_ch: usize,
        in_h: usize,
        in_w: usize,
        kernel_size: usize,
        stride: usize,
        pad: usize,
        activation: L0Activation,
        has_residual: bool,
    },
    /// Fused `half_pixel` bilinear 2× upsample + lateral add directly on packed `dp4a_isv64`
    /// `u8x4` tensors with runtime dequant/requant scales.
    BilinearUpsampleAddDp4aU8 {
        channels: usize,
        in_h: usize,
        in_w: usize,
    },
    /// Quantizes an `fsv16` (`F16`/`F32`) activation tensor into packed `dp4a_isv64` `u8x4`.
    Fsv16ToDp4aU8 {
        channels: usize,
        height: usize,
        width: usize,
        dtype: VisionDType,
    },
    /// Final 1×1 FP32-weight detection head convolution reading `fsv16` (`F16`/`F32`) or packed
    /// `dp4a_isv64` `u8x4` and writing contiguous NCHW FP32 `[out_ch, height, width]` directly.
    HeadConv1x1NchwF32 {
        in_ch: usize,
        out_ch: usize,
        height: usize,
        width: usize,
        in_dp4a_u8: bool,
        in_dtype: VisionDType,
    },
    /// Fused `u8` `BayerRG8` (`[src_h, src_w]`) inline `3×3` bilinear RGGB demosaic + bilinear
    /// letterbox resize (`[dst_h, dst_w, 3]` RGB `/ 255.0` with constant border padding) +
    /// stem convolution (`3×3 s=2` or `6×6 s=4`) writing directly to `fsv16` or `dp4a_isv64`.
    BayerRg8LetterboxStem {
        src_h: usize,
        src_w: usize,
        dst_h: usize,
        dst_w: usize,
        out_ch: usize,
        kernel_size: usize,
        stride: usize,
        pad: usize,
        pad_value: u8,
        activation: L0Activation,
        dtype: VisionDType,
        out_dp4a_u8: bool,
    },
    /// Single-workgroup GPU `P3/P4` FPN peak extraction, optional `3×3` local-max check, tracked
    /// prior merging, greedy NMS (`iou`), and `[K, 18]` inverse homography generation directly in
    /// USM memory for zero-host-round-trip unified two-stage GPU graphs.
    FpnPeakExtract {
        p3_h: usize,
        p3_w: usize,
        p4_h: usize,
        p4_w: usize,
        max_k: usize,
        patch_size: usize,
        local_max_3x3: bool,
        use_softplus: bool,
    },
}

impl L0VisionSpec {
    /// Validates static shape invariants before OpenCL-C code emission.
    #[expect(
        clippy::too_many_lines,
        reason = "validates all nine L0VisionSpec variants"
    )]
    pub fn validate(&self) -> anyhow::Result<()> {
        match self {
            Self::Conv2dFused {
                in_ch,
                out_ch,
                in_h,
                in_w,
                kernel_size,
                stride,
                pad,
                in_nchw_f32,
                ..
            } => {
                ensure!(*in_ch > 0 && *out_ch > 0, "channels must be non-zero");
                ensure!(*in_h > 0 && *in_w > 0, "spatial dims must be non-zero");
                ensure!(
                    *kernel_size == 1 || *kernel_size == 3 || (*in_nchw_f32 && *kernel_size == 6),
                    "kernel_size must be 1 or 3 (or 6 for in_nchw_f32 stem), got {kernel_size}"
                );
                ensure!(
                    *stride == 1 || *stride == 2 || (*in_nchw_f32 && *stride == 4),
                    "stride must be 1 or 2 (or 4 for in_nchw_f32 stem), got {stride}"
                );
                ensure!(
                    *in_h + 2 * *pad >= *kernel_size && *in_w + 2 * *pad >= *kernel_size,
                    "padded input smaller than kernel"
                );
                if *in_nchw_f32 {
                    ensure!(
                        *in_ch <= 16,
                        "in_nchw_f32 stem requires in_ch <= 16, got {in_ch}"
                    );
                }
            }
            Self::DepthwiseConv3x3Fused {
                channels,
                in_h,
                in_w,
                ..
            }
            | Self::NearestUpsample2x {
                channels,
                in_h,
                in_w,
                ..
            }
            | Self::BilinearUpsampleAddDp4aU8 {
                channels,
                in_h,
                in_w,
            } => {
                ensure!(*channels > 0 && *in_h > 0 && *in_w > 0);
            }
            Self::SppfMaxPool5x5Fused {
                channels,
                height,
                width,
                ..
            } => {
                ensure!(*channels > 0 && channels.is_multiple_of(16));
                ensure!(*height > 0 && *width > 0);
            }
            Self::SpatialSelfAttentionPeFused {
                num_heads,
                dim_qk,
                dim_v,
                height,
                width,
                ..
            } => {
                ensure!(*num_heads > 0 && *height > 0 && *width > 0);
                ensure!(
                    *dim_qk > 0 && dim_qk.is_multiple_of(16) && *dim_qk <= 64,
                    "dim_qk must be a multiple of 16 in 16..=64, got {dim_qk}"
                );
                ensure!(
                    *dim_v > 0 && dim_v.is_multiple_of(16) && *dim_v <= 64,
                    "dim_v must be a multiple of 16 in 16..=64, got {dim_v}"
                );
            }
            Self::Yolo11DetectHead {
                num_classes,
                reg_max,
                h0,
                w0,
                ..
            } => {
                ensure!(*num_classes > 0 && *reg_max == 16);
                ensure!(h0.is_multiple_of(4) && w0.is_multiple_of(4));
            }
            Self::Yolo26E2eScoreMax {
                num_classes,
                h0,
                w0,
                ..
            } => {
                ensure!(*num_classes > 0);
                ensure!(h0.is_multiple_of(4) && w0.is_multiple_of(4));
            }
            Self::Yolo26E2eTopK300Gather {
                num_classes,
                top_k,
                h0,
                w0,
                ..
            } => {
                ensure!(*num_classes > 0 && *top_k > 0 && *top_k <= 512);
                ensure!(h0.is_multiple_of(4) && w0.is_multiple_of(4));
            }
            Self::Conv2dDp4aInt8 {
                in_ch,
                out_ch,
                in_h,
                in_w,
                kernel_size,
                stride,
                pad,
                ..
            }
            | Self::Conv2dDp4aU8 {
                in_ch,
                out_ch,
                in_h,
                in_w,
                kernel_size,
                stride,
                pad,
                ..
            } => {
                ensure!(*in_ch > 0 && *out_ch > 0 && *in_h > 0 && *in_w > 0);
                ensure!(*kernel_size == 1 || *kernel_size == 3);
                ensure!(*stride == 1 || *stride == 2);
                ensure!(*in_h + 2 * *pad >= *kernel_size && *in_w + 2 * *pad >= *kernel_size);
            }
            Self::BgrLetterboxStem {
                src_h,
                src_w,
                dst_h,
                dst_w,
                out_ch,
                kernel_size,
                stride,
                pad,
                ..
            } => {
                ensure!(*src_h > 0 && *src_w > 0 && *dst_h > 0 && *dst_w > 0 && *out_ch > 0);
                ensure!(
                    *kernel_size == 3 || *kernel_size == 6,
                    "BgrLetterboxStem kernel_size must be 3 or 6, got {kernel_size}"
                );
                ensure!(
                    *stride == 1 || *stride == 2 || *stride == 4,
                    "BgrLetterboxStem stride must be 1, 2, or 4, got {stride}"
                );
                ensure!(*dst_h + 2 * *pad >= *kernel_size && *dst_w + 2 * *pad >= *kernel_size);
            }
            Self::BayerRg8LetterboxStem {
                src_h,
                src_w,
                dst_h,
                dst_w,
                out_ch,
                kernel_size,
                stride,
                pad,
                ..
            } => {
                ensure!(
                    *src_h >= 4 && *src_w >= 4 && *dst_h > 0 && *dst_w > 0 && *out_ch > 0,
                    "BayerRg8LetterboxStem requires src dims >= 4 and positive dst/out_ch"
                );
                ensure!(
                    *kernel_size == 3 || *kernel_size == 6,
                    "BayerRg8LetterboxStem kernel_size must be 3 or 6, got {kernel_size}"
                );
                ensure!(
                    *stride == 1 || *stride == 2 || *stride == 4,
                    "BayerRg8LetterboxStem stride must be 1, 2, or 4, got {stride}"
                );
                ensure!(*dst_h + 2 * *pad >= *kernel_size && *dst_w + 2 * *pad >= *kernel_size);
            }
            Self::FpnPeakExtract {
                p3_h,
                p3_w,
                p4_h,
                p4_w,
                max_k,
                patch_size,
                ..
            } => {
                ensure!(*p3_h > 0 && *p3_w > 0 && *p4_h > 0 && *p4_w > 0);
                ensure!(*max_k > 0 && *max_k <= 64, "max_k must be in 1..=64");
                ensure!(*patch_size > 0, "patch_size must be non-zero");
            }
            Self::Fsv16ToDp4aU8 {
                channels,
                height,
                width,
                ..
            } => {
                ensure!(*channels > 0 && *height > 0 && *width > 0);
            }
            Self::HeadConv1x1NchwF32 {
                in_ch,
                out_ch,
                height,
                width,
                ..
            } => {
                ensure!(*in_ch > 0 && *out_ch > 0 && *height > 0 && *width > 0);
            }
        }
        Ok(())
    }

    /// Output `(height, width)` for spatial ops.
    #[must_use]
    pub const fn output_hw(&self) -> (usize, usize) {
        match self {
            Self::Conv2dFused {
                in_h,
                in_w,
                kernel_size,
                stride,
                pad,
                ..
            }
            | Self::Conv2dDp4aInt8 {
                in_h,
                in_w,
                kernel_size,
                stride,
                pad,
                ..
            }
            | Self::Conv2dDp4aU8 {
                in_h,
                in_w,
                kernel_size,
                stride,
                pad,
                ..
            } => (
                (*in_h + 2 * *pad - *kernel_size) / *stride + 1,
                (*in_w + 2 * *pad - *kernel_size) / *stride + 1,
            ),
            Self::BgrLetterboxStem {
                dst_h,
                dst_w,
                kernel_size,
                stride,
                pad,
                ..
            }
            | Self::BayerRg8LetterboxStem {
                dst_h,
                dst_w,
                kernel_size,
                stride,
                pad,
                ..
            } => (
                (*dst_h + 2 * *pad - *kernel_size) / *stride + 1,
                (*dst_w + 2 * *pad - *kernel_size) / *stride + 1,
            ),
            Self::FpnPeakExtract { max_k, .. } => (1, *max_k),
            Self::DepthwiseConv3x3Fused { in_h, in_w, .. } => (*in_h, *in_w),
            Self::SppfMaxPool5x5Fused { height, width, .. }
            | Self::SpatialSelfAttentionPeFused { height, width, .. }
            | Self::Fsv16ToDp4aU8 { height, width, .. }
            | Self::HeadConv1x1NchwF32 { height, width, .. } => (*height, *width),
            Self::NearestUpsample2x { in_h, in_w, .. }
            | Self::BilinearUpsampleAddDp4aU8 { in_h, in_w, .. } => (*in_h * 2, *in_w * 2),
            Self::Yolo11DetectHead { h0, w0, .. }
            | Self::Yolo26E2eScoreMax { h0, w0, .. }
            | Self::Yolo26E2eTopK300Gather { h0, w0, .. } => (*h0, *w0),
        }
    }

    /// Canonical kernel identifier string.
    #[must_use]
    #[expect(
        clippy::too_many_lines,
        reason = "formats canonical names for all nine L0VisionSpec variants"
    )]
    pub fn kernel_name(&self) -> String {
        match self {
            Self::Conv2dFused {
                in_ch,
                out_ch,
                in_h,
                in_w,
                kernel_size,
                stride,
                pad,
                activation,
                residual,
                in_nchw_f32,
                dtype,
                accumulate_f32,
            } => format!(
                "l0_conv{}x{}_s{}_p{}_{}to{}_{}x{}_{}_{}_{}_{}{}",
                kernel_size,
                kernel_size,
                stride,
                pad,
                in_ch,
                out_ch,
                in_h,
                in_w,
                activation.label(),
                residual.label(),
                if *in_nchw_f32 { "nchw" } else { "fsv16" },
                dtype.label(),
                if *dtype == VisionDType::F16 && *accumulate_f32 {
                    "_acc32"
                } else {
                    ""
                }
            ),
            Self::DepthwiseConv3x3Fused {
                channels,
                in_h,
                in_w,
                activation,
                residual,
                dtype,
            } => format!(
                "l0_dw3x3_c{}_{}x{}_{}_{}_{}",
                channels,
                in_h,
                in_w,
                activation.label(),
                residual.label(),
                dtype.label()
            ),
            Self::SppfMaxPool5x5Fused {
                channels,
                height,
                width,
                dtype,
            } => format!("l0_sppf5x5_c{channels}_{height}x{width}_{}", dtype.label()),
            Self::NearestUpsample2x {
                channels,
                in_h,
                in_w,
                dtype,
            } => format!("l0_up2x_c{channels}_{in_h}x{in_w}_{}", dtype.label()),
            Self::SpatialSelfAttentionPeFused {
                num_heads,
                dim_qk,
                dim_v,
                height,
                width,
                dtype,
            } => format!(
                "l0_c2psa_h{num_heads}_qk{dim_qk}_v{dim_v}_{height}x{width}_{}",
                dtype.label()
            ),
            Self::Yolo11DetectHead {
                num_classes,
                num_kpts,
                h0,
                w0,
                dtype,
                ..
            } => format!(
                "l0_yolo11_head_c{num_classes}_k{num_kpts}_{h0}x{w0}_{}",
                dtype.label()
            ),
            Self::Yolo26E2eScoreMax {
                num_classes,
                h0,
                w0,
                dtype,
            } => format!("l0_yolo26_smax_c{num_classes}_{h0}x{w0}_{}", dtype.label()),
            Self::Yolo26E2eTopK300Gather {
                num_classes,
                num_kpts,
                top_k,
                h0,
                w0,
                dtype,
            } => format!(
                "l0_yolo26_topk{top_k}_c{num_classes}_k{num_kpts}_{h0}x{w0}_{}",
                dtype.label()
            ),
            Self::Conv2dDp4aInt8 {
                in_ch,
                out_ch,
                in_h,
                in_w,
                kernel_size,
                stride,
                pad,
                activation,
            } => format!(
                "l0_dp4a_conv{}x{}_s{}_p{}_{}to{}_{}x{}_{}",
                kernel_size,
                kernel_size,
                stride,
                pad,
                in_ch,
                out_ch,
                in_h,
                in_w,
                activation.label()
            ),
            Self::BgrLetterboxStem {
                src_h,
                src_w,
                dst_h,
                dst_w,
                out_ch,
                kernel_size,
                stride,
                pad,
                pad_value,
                activation,
                dtype,
                out_dp4a_u8,
            } => format!(
                "l0_bgr_lb_stem{}x{}_s{}_p{}_pv{}_{}x{}to{}x{}_c{}_{}_{}",
                kernel_size,
                kernel_size,
                stride,
                pad,
                pad_value,
                src_h,
                src_w,
                dst_h,
                dst_w,
                out_ch,
                activation.label(),
                if *out_dp4a_u8 {
                    "dp4au8"
                } else {
                    dtype.label()
                }
            ),
            Self::Conv2dDp4aU8 {
                in_ch,
                out_ch,
                in_h,
                in_w,
                kernel_size,
                stride,
                pad,
                activation,
                has_residual,
            } => format!(
                "l0_dp4au8_conv{}x{}_s{}_p{}_{}to{}_{}x{}_{}_{}",
                kernel_size,
                kernel_size,
                stride,
                pad,
                in_ch,
                out_ch,
                in_h,
                in_w,
                activation.label(),
                if *has_residual { "res" } else { "nores" }
            ),
            Self::BilinearUpsampleAddDp4aU8 {
                channels,
                in_h,
                in_w,
            } => format!("l0_up2x_add_dp4au8_c{channels}_{in_h}x{in_w}"),
            Self::Fsv16ToDp4aU8 {
                channels,
                height,
                width,
                dtype,
            } => format!(
                "l0_fsv16_to_dp4au8_c{channels}_{height}x{width}_{}",
                dtype.label()
            ),
            Self::HeadConv1x1NchwF32 {
                in_ch,
                out_ch,
                height,
                width,
                in_dp4a_u8,
                in_dtype,
            } => format!(
                "l0_head1x1_nchw_{}to{}_{}x{}_{}",
                in_ch,
                out_ch,
                height,
                width,
                if *in_dp4a_u8 {
                    "dp4au8"
                } else {
                    in_dtype.label()
                }
            ),
            Self::BayerRg8LetterboxStem {
                src_h,
                src_w,
                dst_h,
                dst_w,
                out_ch,
                kernel_size,
                stride,
                pad,
                pad_value,
                activation,
                dtype,
                out_dp4a_u8,
            } => format!(
                "l0_bayer_rg8_lb_stem{}x{}_s{}_p{}_pv{}_{}x{}to{}x{}_c{}_{}_{}",
                kernel_size,
                kernel_size,
                stride,
                pad,
                pad_value,
                src_h,
                src_w,
                dst_h,
                dst_w,
                out_ch,
                activation.label(),
                if *out_dp4a_u8 {
                    "dp4au8"
                } else {
                    dtype.label()
                }
            ),
            Self::FpnPeakExtract {
                p3_h,
                p3_w,
                p4_h,
                p4_w,
                max_k,
                patch_size,
                local_max_3x3,
                use_softplus,
            } => format!(
                "l0_fpn_peak_extract_{p3_h}x{p3_w}_{p4_h}x{p4_w}_k{max_k}_p{patch_size}_{}_{}",
                if *local_max_3x3 { "lm3" } else { "all" },
                if *use_softplus { "sp" } else { "relu" }
            ),
        }
    }
}

const fn cnn_conv_tile(
    out_h: usize,
    out_w: usize,
    out_c16: usize,
    kernel_size: usize,
    in_nchw_f32: bool,
    dtype: VisionDType,
    accumulate_f32: bool,
) -> (u32, u32, u32) {
    let sg_y = if out_h >= 4 { 4 } else { out_h as u32 };
    let ow_blk = if kernel_size == 6 {
        if out_w >= 2 && out_w.is_multiple_of(2) {
            2
        } else {
            1
        }
    } else if out_w >= 8 && out_w.is_multiple_of(8) {
        8
    } else if out_w >= 4 && out_w.is_multiple_of(4) {
        4
    } else {
        1
    };
    let oc_blk_c16 = if kernel_size == 1
        && !in_nchw_f32
        && matches!(dtype, VisionDType::F16)
        && !accumulate_f32
        && out_c16 >= 2
        && out_c16.is_multiple_of(2)
    {
        2
    } else {
        1
    };
    (sg_y, ow_blk, oc_blk_c16)
}

const fn bgr_stem_ow_blk(out_w: usize, kernel_size: usize) -> u32 {
    if kernel_size == 6 {
        if out_w >= 2 && out_w.is_multiple_of(2) {
            2
        } else {
            1
        }
    } else if out_w >= 4 && out_w.is_multiple_of(4) {
        4
    } else {
        1
    }
}

const fn dp4a_conv_tile(
    out_h: usize,
    out_w: usize,
    out_c16: usize,
    kernel_size: usize,
) -> (u32, u32, u32) {
    let sg_y = if out_h >= 4 { 4 } else { out_h as u32 };
    let ow_blk = if out_w >= 8 && out_w.is_multiple_of(8) {
        8
    } else if out_w >= 4 && out_w.is_multiple_of(4) {
        4
    } else {
        1
    };
    // Keep 3x3 conv at OC_BLK=16 (1 block) to avoid GRF spills on 128-GRF Gen12 SIMD16;
    // 1x1 conv has no spatial patch regs and comfortably fits OC_BLK=32 (2 blocks).
    let oc_blk_c16 = if kernel_size == 1 && out_c16 >= 2 && out_c16.is_multiple_of(2) {
        2
    } else {
        1
    };
    (sg_y, ow_blk, oc_blk_c16)
}

/// Returns `(group_count [gx, gy, gz], group_size [lx, ly, lz])` for dispatching an [`L0VisionSpec`].
#[must_use]
#[expect(
    clippy::too_many_lines,
    reason = "computes dispatch grid/block dims for all nine L0VisionSpec variants"
)]
pub fn level_zero_cnn_dispatch_dims(spec: &L0VisionSpec) -> ([u32; 3], [u32; 3]) {
    match spec {
        L0VisionSpec::Conv2dFused {
            out_ch,
            kernel_size,
            in_nchw_f32,
            dtype,
            accumulate_f32,
            ..
        } => {
            let (out_h, out_w) = spec.output_hw();
            let out_c16 = out_ch.div_ceil(16);
            let (sg_y, ow_blk, oc_blk_c16) = cnn_conv_tile(
                out_h,
                out_w,
                out_c16,
                *kernel_size,
                *in_nchw_f32,
                *dtype,
                *accumulate_f32,
            );
            (
                [
                    (out_w as u32).div_ceil(ow_blk),
                    (out_h as u32).div_ceil(sg_y),
                    (out_c16 as u32).div_ceil(oc_blk_c16),
                ],
                [16, sg_y, 1],
            )
        }
        L0VisionSpec::DepthwiseConv3x3Fused {
            channels,
            in_h,
            in_w,
            ..
        } => {
            let sg_y = (*in_h as u32).min(4);
            let ow_blk = if *in_w >= 8 && in_w.is_multiple_of(8) {
                8
            } else if *in_w >= 4 && in_w.is_multiple_of(4) {
                4
            } else {
                1
            };
            let c16 = channels.div_ceil(16) as u32;
            (
                [
                    (*in_w as u32).div_ceil(ow_blk),
                    (*in_h as u32).div_ceil(sg_y),
                    c16,
                ],
                [16, sg_y, 1],
            )
        }
        L0VisionSpec::SppfMaxPool5x5Fused {
            channels,
            height,
            width,
            ..
        } => {
            let c16 = channels.div_ceil(16) as u32;
            if *height * *width <= 512 {
                ([1, 1, c16], [16, 16, 1])
            } else {
                let sg_y = (*height as u32).min(4);
                (
                    [*width as u32, (*height as u32).div_ceil(sg_y), c16],
                    [16, sg_y, 1],
                )
            }
        }
        L0VisionSpec::NearestUpsample2x {
            channels,
            in_h,
            in_w,
            dtype,
        } => {
            let c16 = channels.div_ceil(16) as u32;
            let sg_y = (*in_h as u32).min(4);
            let iw_blk = if *dtype == VisionDType::F16 && *in_w >= 4 && in_w.is_multiple_of(4) {
                4
            } else {
                1
            };
            (
                [
                    (*in_w as u32).div_ceil(iw_blk),
                    (*in_h as u32).div_ceil(sg_y),
                    c16,
                ],
                [16, sg_y, 1],
            )
        }
        L0VisionSpec::SpatialSelfAttentionPeFused {
            num_heads,
            height,
            width,
            ..
        } => {
            let n = (*height * *width) as u32;
            ([n.div_ceil(8), 1, *num_heads as u32], [16, 8, 1])
        }
        L0VisionSpec::Yolo11DetectHead { h0, w0, .. }
        | L0VisionSpec::Yolo26E2eScoreMax { h0, w0, .. } => {
            let total_anchors = (*h0 * *w0) + (*h0 / 2) * (*w0 / 2) + (*h0 / 4) * (*w0 / 4);
            ([(total_anchors as u32).div_ceil(64), 1, 1], [64, 1, 1])
        }
        L0VisionSpec::Yolo26E2eTopK300Gather { .. } | L0VisionSpec::FpnPeakExtract { .. } => {
            ([1, 1, 1], [256, 1, 1])
        }
        L0VisionSpec::Conv2dDp4aInt8 {
            out_ch,
            kernel_size,
            ..
        }
        | L0VisionSpec::Conv2dDp4aU8 {
            out_ch,
            kernel_size,
            ..
        } => {
            let (out_h, out_w) = spec.output_hw();
            let out_c16 = out_ch.div_ceil(16);
            let (sg_y, ow_blk, oc_blk_c16) = dp4a_conv_tile(out_h, out_w, out_c16, *kernel_size);
            (
                [
                    (out_w as u32).div_ceil(ow_blk),
                    (out_h as u32).div_ceil(sg_y),
                    (out_c16 as u32).div_ceil(oc_blk_c16),
                ],
                [16, sg_y, 1],
            )
        }
        L0VisionSpec::BgrLetterboxStem {
            out_ch,
            kernel_size,
            ..
        }
        | L0VisionSpec::BayerRg8LetterboxStem {
            out_ch,
            kernel_size,
            ..
        } => {
            let (out_h, out_w) = spec.output_hw();
            let out_c16 = out_ch.div_ceil(16);
            let sg_y = if out_h >= 4 { 4 } else { out_h as u32 };
            let ow_blk = bgr_stem_ow_blk(out_w, *kernel_size);
            let oc_blk_c16 = if out_c16 >= 2 && out_c16.is_multiple_of(2) {
                2u32
            } else {
                1u32
            };
            (
                [
                    (out_w as u32).div_ceil(ow_blk),
                    (out_h as u32).div_ceil(sg_y),
                    (out_c16 as u32).div_ceil(oc_blk_c16),
                ],
                [16, sg_y, 1],
            )
        }
        L0VisionSpec::BilinearUpsampleAddDp4aU8 {
            channels,
            in_h,
            in_w,
        } => {
            let out_h = *in_h * 2;
            let out_w = *in_w * 2;
            let c64 = channels.div_ceil(64) as u32;
            let sg_y = (out_h as u32).min(4);
            (
                [out_w as u32, (out_h as u32).div_ceil(sg_y), c64],
                [16, sg_y, 1],
            )
        }
        L0VisionSpec::Fsv16ToDp4aU8 {
            channels,
            height,
            width,
            ..
        } => {
            let c64 = channels.div_ceil(64) as u32;
            let sg_y = (*height as u32).min(4);
            (
                [*width as u32, (*height as u32).div_ceil(sg_y), c64],
                [16, sg_y, 1],
            )
        }
        L0VisionSpec::HeadConv1x1NchwF32 { height, width, .. } => {
            let total = (*height * *width) as u32;
            ([total.div_ceil(64), 1, 1], [64, 1, 1])
        }
    }
}

/// Lowers an [`L0VisionSpec`] into an Intel Level Zero OpenCL-C kernel targeting Iris Xe Gen12.
#[expect(
    clippy::too_many_lines,
    reason = "dispatches all nine L0VisionSpec variants to their specialized OpenCL-C emitters"
)]
pub fn emit_level_zero_cnn(
    spec: &L0VisionSpec,
    target: &TargetSpec,
) -> anyhow::Result<EmittedKernelSource> {
    spec.validate()?;
    let mut src = String::with_capacity(8192);
    let entry_symbol = spec.kernel_name();
    let (launch_grid, launch_block) = level_zero_cnn_dispatch_dims(spec);

    let (smem_bytes, is_dp4a) = match spec {
        L0VisionSpec::Conv2dFused {
            in_ch,
            out_ch,
            in_h,
            in_w,
            kernel_size,
            stride,
            pad,
            activation,
            residual,
            in_nchw_f32,
            dtype,
            accumulate_f32,
        } => (
            emit_conv2d_fused(
                &mut src,
                target,
                &entry_symbol,
                *in_ch,
                *out_ch,
                *in_h,
                *in_w,
                *kernel_size,
                *stride,
                *pad,
                *activation,
                *residual,
                *in_nchw_f32,
                *dtype,
                *accumulate_f32,
            ),
            false,
        ),
        L0VisionSpec::DepthwiseConv3x3Fused {
            channels,
            in_h,
            in_w,
            activation,
            residual,
            dtype,
        } => (
            emit_dwconv3x3_fused(
                &mut src,
                target,
                &entry_symbol,
                *channels,
                *in_h,
                *in_w,
                *activation,
                *residual,
                *dtype,
            ),
            false,
        ),
        L0VisionSpec::SppfMaxPool5x5Fused {
            channels,
            height,
            width,
            dtype,
        } => (
            emit_sppf_maxpool5x5(
                &mut src,
                target,
                &entry_symbol,
                *channels,
                *height,
                *width,
                *dtype,
            ),
            false,
        ),
        L0VisionSpec::NearestUpsample2x {
            channels,
            in_h,
            in_w,
            dtype,
        } => (
            emit_nearest_upsample2x(
                &mut src,
                target,
                &entry_symbol,
                *channels,
                *in_h,
                *in_w,
                *dtype,
            ),
            false,
        ),
        L0VisionSpec::SpatialSelfAttentionPeFused {
            num_heads,
            dim_qk,
            dim_v,
            height,
            width,
            dtype,
        } => (
            emit_c2psa_attn_pe_fused(
                &mut src,
                target,
                &entry_symbol,
                *num_heads,
                *dim_qk,
                *dim_v,
                *height,
                *width,
                *dtype,
            ),
            false,
        ),
        L0VisionSpec::Yolo11DetectHead {
            num_classes,
            num_kpts,
            reg_max,
            h0,
            w0,
            dtype,
        } => (
            emit_yolo11_detect_head(
                &mut src,
                target,
                &entry_symbol,
                *num_classes,
                *num_kpts,
                *reg_max,
                *h0,
                *w0,
                *dtype,
            ),
            false,
        ),
        L0VisionSpec::Yolo26E2eScoreMax {
            num_classes,
            h0,
            w0,
            dtype,
        } => (
            emit_yolo26_score_max(
                &mut src,
                target,
                &entry_symbol,
                *num_classes,
                *h0,
                *w0,
                *dtype,
            ),
            false,
        ),
        L0VisionSpec::Yolo26E2eTopK300Gather {
            num_classes,
            num_kpts,
            top_k,
            h0,
            w0,
            dtype,
        } => (
            emit_yolo26_topk300_gather(
                &mut src,
                target,
                &entry_symbol,
                *num_classes,
                *num_kpts,
                *top_k,
                *h0,
                *w0,
                *dtype,
            ),
            false,
        ),
        L0VisionSpec::Conv2dDp4aInt8 {
            in_ch,
            out_ch,
            in_h,
            in_w,
            kernel_size,
            stride,
            pad,
            activation,
        } => (
            emit_conv2d_dp4a_int8(
                &mut src,
                target,
                &entry_symbol,
                *in_ch,
                *out_ch,
                *in_h,
                *in_w,
                *kernel_size,
                *stride,
                *pad,
                *activation,
            ),
            true,
        ),
        L0VisionSpec::BgrLetterboxStem {
            src_h,
            src_w,
            dst_h,
            dst_w,
            out_ch,
            kernel_size,
            stride,
            pad,
            pad_value,
            activation,
            dtype,
            out_dp4a_u8,
        } => (
            emit_bgr_letterbox_stem(
                &mut src,
                target,
                &entry_symbol,
                *src_h,
                *src_w,
                *dst_h,
                *dst_w,
                *out_ch,
                *kernel_size,
                *stride,
                *pad,
                *pad_value,
                *activation,
                *dtype,
                *out_dp4a_u8,
            ),
            false,
        ),
        L0VisionSpec::Conv2dDp4aU8 {
            in_ch,
            out_ch,
            in_h,
            in_w,
            kernel_size,
            stride,
            pad,
            activation,
            has_residual,
        } => (
            emit_conv2d_dp4a_u8(
                &mut src,
                target,
                &entry_symbol,
                *in_ch,
                *out_ch,
                *in_h,
                *in_w,
                *kernel_size,
                *stride,
                *pad,
                *activation,
                *has_residual,
            ),
            true,
        ),
        L0VisionSpec::BilinearUpsampleAddDp4aU8 {
            channels,
            in_h,
            in_w,
        } => (
            emit_bilinear_upsample_add_dp4a_u8(
                &mut src,
                target,
                &entry_symbol,
                *channels,
                *in_h,
                *in_w,
            ),
            false,
        ),
        L0VisionSpec::Fsv16ToDp4aU8 {
            channels,
            height,
            width,
            dtype,
        } => (
            emit_fsv16_to_dp4a_u8(
                &mut src,
                target,
                &entry_symbol,
                *channels,
                *height,
                *width,
                *dtype,
            ),
            false,
        ),
        L0VisionSpec::HeadConv1x1NchwF32 {
            in_ch,
            out_ch,
            height,
            width,
            in_dp4a_u8,
            in_dtype,
        } => (
            emit_head_conv1x1_nchw_f32(
                &mut src,
                target,
                &entry_symbol,
                *in_ch,
                *out_ch,
                *height,
                *width,
                *in_dp4a_u8,
                *in_dtype,
            ),
            false,
        ),
        L0VisionSpec::BayerRg8LetterboxStem {
            src_h,
            src_w,
            dst_h,
            dst_w,
            out_ch,
            kernel_size,
            stride,
            pad,
            pad_value,
            activation,
            dtype,
            out_dp4a_u8,
        } => (
            emit_bayer_rg8_letterbox_stem(
                &mut src,
                target,
                &entry_symbol,
                *src_h,
                *src_w,
                *dst_h,
                *dst_w,
                *out_ch,
                *kernel_size,
                *stride,
                *pad,
                *pad_value,
                *activation,
                *dtype,
                *out_dp4a_u8,
            ),
            false,
        ),
        L0VisionSpec::FpnPeakExtract {
            p3_h,
            p3_w,
            p4_h,
            p4_w,
            max_k,
            patch_size,
            local_max_3x3,
            use_softplus,
        } => (
            emit_fpn_peak_extract(
                &mut src,
                target,
                &entry_symbol,
                *p3_h,
                *p3_w,
                *p4_h,
                *p4_w,
                *max_k,
                *patch_size,
                *local_max_3x3,
                *use_softplus,
            ),
            false,
        ),
    };

    let compile_flags = if is_dp4a {
        vec![
            "-cl-std=CL3.0".to_owned(),
            "-cl-ext=+cl_khr_fp16,+cl_intel_subgroups,+cl_intel_subgroups_short,+cl_khr_integer_dot_product,+__opencl_c_integer_dot_product_input_4x8bit_packed".to_owned(),
        ]
    } else {
        vec![
            "-cl-std=CL2.0".to_owned(),
            "-cl-ext=+cl_khr_fp16,+cl_intel_subgroups,+cl_intel_subgroups_short".to_owned(),
        ]
    };

    Ok(EmittedKernelSource {
        program_name: entry_symbol.clone(),
        arch: TargetArch::VulkanCoopMat,
        file_ext: "cl".to_owned(),
        entry_symbol,
        source: src,
        compile_flags,
        launch_grid,
        launch_block,
        dynamic_smem_bytes: smem_bytes,
        pdl_safe: true,
    })
}

fn emit_preamble(out: &mut String, target: &TargetSpec, entry: &str, need_f16: bool) {
    let _ = writeln!(
        out,
        "// Auto-generated by Laminar Level Zero Large-CNN Lowerer\n\
         // Kernel: {entry}\n\
         // Target: {} (subgroup={}, smem={}B)",
        target.id, target.subgroup_size, target.max_smem_per_block
    );
    if need_f16 {
        let _ = writeln!(out, "#pragma OPENCL EXTENSION cl_khr_fp16 : enable");
        let _ = writeln!(
            out,
            "#pragma OPENCL EXTENSION cl_intel_subgroups_short : enable"
        );
    }
    let _ = writeln!(
        out,
        "#pragma OPENCL EXTENSION cl_intel_subgroups : enable\n"
    );
}

fn emit_act_expr(var: &str, act: L0Activation) -> String {
    match act {
        L0Activation::Identity => var.to_owned(),
        L0Activation::ReLU => format!("fmax({var}, 0.0f)"),
        L0Activation::SiLU => format!("({var} / (1.0f + native_exp(-{var})))"),
    }
}

#[expect(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    clippy::similar_names,
    reason = "emits specialized fsv16/osv16_isv16 OpenCL-C Conv2D using block_read_us8/us4 with zero register spills"
)]
fn emit_conv2d_fused(
    out: &mut String,
    target: &TargetSpec,
    entry: &str,
    in_ch: usize,
    out_ch: usize,
    in_h: usize,
    in_w: usize,
    kernel_size: usize,
    stride: usize,
    pad: usize,
    activation: L0Activation,
    residual: L0ResidualMode,
    in_nchw_f32: bool,
    dtype: VisionDType,
    accumulate_f32: bool,
) -> usize {
    let in_c16 = in_ch.div_ceil(16);
    let out_c16 = out_ch.div_ceil(16);
    let out_h = (in_h + 2 * pad - kernel_size) / stride + 1;
    let out_w = (in_w + 2 * pad - kernel_size) / stride + 1;
    let (sg_y, ow_blk, oc_blk_c16) = cnn_conv_tile(
        out_h,
        out_w,
        out_c16,
        kernel_size,
        in_nchw_f32,
        dtype,
        accumulate_f32,
    );
    let rw = ow_blk as usize;
    let oc_b = oc_blk_c16 as usize;
    let need_f16 = dtype == VisionDType::F16;
    let use_f16_acc = need_f16 && !accumulate_f32 && !in_nchw_f32;
    let s_ty = if need_f16 { "half" } else { "float" };
    let blk_ty = if need_f16 { "ushort" } else { "uint" };
    let acc_ty = if use_f16_acc { "half" } else { "float" };
    let cast_to_acc = if use_f16_acc {
        ""
    } else if need_f16 {
        "(float)"
    } else {
        ""
    };
    let k_per_blk = if in_c16 == 1 { in_ch } else { 16 };
    let k4_per_blk = k_per_blk.div_ceil(4);

    emit_preamble(out, target, entry, need_f16);

    let in_ptr_ty = if in_nchw_f32 {
        "global const float* restrict in_data"
    } else if need_f16 {
        "global const ushort* restrict in_u16"
    } else {
        "global const uint* restrict in_u32"
    };
    let w_ptr_ty = if need_f16 {
        "global const ushort* restrict w_blk"
    } else {
        "global const uint* restrict w_blk"
    };
    let out_ptr_ty = if need_f16 {
        "global ushort* restrict out_blk"
    } else {
        "global uint* restrict out_blk"
    };
    let res_arg = if residual.has_residual() {
        format!("    global const {blk_ty}* restrict res_blk,\n")
    } else {
        String::new()
    };

    let _ = writeln!(
        out,
        "__attribute__((intel_reqd_sub_group_size(16)))\n\
         __attribute__((reqd_work_group_size(16, {sg_y}, 1)))\n\
         kernel void {entry}(\n\
             {in_ptr_ty},\n\
             {w_ptr_ty},\n\
             global const {s_ty}* restrict b_data,\n\
         {res_arg}\
             {out_ptr_ty}\n\
         ) {{\n\
             const uint IN_C16 = {in_c16}u;\n\
             const uint IN_H = {in_h}u;\n\
             const uint IN_W = {in_w}u;\n\
             const uint IN_ROW = {}u;\n\
             const uint IN_PLANE = {}u;\n\
             const uint OUT_H = {out_h}u;\n\
             const uint OUT_W = {out_w}u;\n\
             const uint OUT_ROW = {}u;\n\
             const uint OUT_PLANE = {}u;\n\
             uint lane = get_local_id(0);\n\
             uint ox0 = get_group_id(0) * {ow_blk}u;\n\
             uint oy = get_group_id(1) * {sg_y}u + get_local_id(1);\n\
             uint oc16 = get_group_id(2) * {oc_blk_c16}u;\n\
             if (oy >= OUT_H || ox0 >= OUT_W) return;",
        in_w * 16,
        in_h * in_w * 16,
        out_w * 16,
        out_h * out_w * 16,
    );

    // Initialize accumulators from bias
    for ob in 0..oc_b {
        let _ = writeln!(
            out,
            "    {acc_ty} bv_{ob} = {cast_to_acc}b_data[(oc16 + {ob}u) * 16u + lane];"
        );
        for p in 0..rw {
            let _ = writeln!(out, "    {acc_ty} a_{ob}_{p} = bv_{ob};");
        }
    }

    if in_nchw_f32 {
        // Direct NCHW FP32 input stem (e.g. [1, 3, 640, 640] -> fsv16 [1, 1, 320, 320, 16]).
        // Compact runtime loops over (c, ky) keep GRF count tiny (0 spills) while all 16 lanes
        // share uniform L1 scalar loads for each input pixel.
        let patch_w = (rw - 1) * stride + kernel_size;
        let _ = writeln!(
            out,
            "    const uint NCHW_PLANE = IN_H * IN_W;\n\
             int ix0 = (int)(ox0 * {stride}u) - {pad};\n\
             uint w_base = oc16 * ({}u * 256u) + lane;\n\
             global const {s_ty}* w_s = (global const {s_ty}*)w_blk;\n\
             for (uint c = 0u; c < {in_ch}u; ++c) {{\n\
                 uint c_plane = c * NCHW_PLANE;\n\
                 for (uint ky = 0u; ky < {kernel_size}u; ++ky) {{\n\
                     int iy = (int)(oy * {stride}u + ky) - {pad};\n\
                     if (iy >= 0 && iy < (int)IN_H) {{\n\
                         uint row = c_plane + (uint)iy * IN_W;\n\
                         uint wk_row = w_base + ky * ({kernel_size}u * 256u) + c * 16u;",
            kernel_size * kernel_size
        );
        for px in 0..patch_w {
            let _ = writeln!(
                out,
                "                int ix_{px} = ix0 + {px};\n\
                 float v_{px} = (ix_{px} >= 0 && ix_{px} < (int)IN_W) ? in_data[row + (uint)ix_{px}] : 0.0f;"
            );
        }
        for kx in 0..kernel_size {
            let w_off = kx * 256;
            let _ = writeln!(
                out,
                "                {{ float w_k = (float)w_s[wk_row + {w_off}u];"
            );
            for p in 0..rw {
                let px = p * stride + kx;
                let _ = writeln!(
                    out,
                    "                    a_0_{p} = fma(v_{px}, w_k, a_0_{p});"
                );
            }
            let _ = writeln!(out, "                }}");
        }
        let _ = writeln!(out, "            }}\n        }}\n    }}");
    } else if kernel_size == 1 {
        // Pointwise 1x1 Conv2D (implicit GEMM with block_read_us8/us4 + OC_BLK=32)
        let stride_u = stride as u32;
        let _ = writeln!(
            out,
            "    uint in_xy = (oy * {stride_u}u) * IN_ROW + (ox0 * {stride_u}u) * 16u;\n\
             uint w_stride = IN_C16 * 256u;"
        );
        for ob in 0..oc_b {
            let _ = writeln!(out, "    uint w_off_{ob} = (oc16 + {ob}u) * w_stride;");
        }
        let _ = writeln!(out, "    for (uint ic16 = 0u; ic16 < IN_C16; ++ic16) {{");

        if stride == 1 && need_f16 && (rw == 8 || rw == 4) {
            let _ = writeln!(
                out,
                "        half{rw} xv = as_half{rw}(intel_sub_group_block_read_us{rw}(in_u16 + ic16 * IN_PLANE + in_xy));"
            );
            for p in 0..rw {
                let _ = writeln!(out, "        {acc_ty} r_{p} = {cast_to_acc}xv.s{p};");
            }
        } else if stride == 1 && !need_f16 && (rw == 8 || rw == 4) {
            let _ = writeln!(
                out,
                "        float{rw} xv = as_float{rw}(intel_sub_group_block_read{rw}(in_u32 + ic16 * IN_PLANE + in_xy));"
            );
            for p in 0..rw {
                let _ = writeln!(out, "        float r_{p} = xv.s{p};");
            }
        } else {
            let ptr = if need_f16 { "in_u16" } else { "in_u32" };
            let read1 = if need_f16 {
                "as_half(intel_sub_group_block_read_us"
            } else {
                "as_float(intel_sub_group_block_read"
            };
            for p in 0..rw {
                let off = p * stride * 16;
                let _ = writeln!(
                    out,
                    "        {acc_ty} r_{p} = {cast_to_acc}{read1}({ptr} + ic16 * IN_PLANE + in_xy + {off}u));"
                );
            }
        }

        let _ = writeln!(
            out,
            "        for (uint k4 = 0u; k4 < {k4_per_blk}u; ++k4) {{"
        );
        let _ = writeln!(out, "            uint k0 = k4 * 4u;");
        for ob in 0..oc_b {
            if need_f16 {
                let _ = writeln!(
                    out,
                    "            half4 wv_{ob} = as_half4(intel_sub_group_block_read_us4(w_blk + w_off_{ob} + k4 * 64u));"
                );
            } else {
                let _ = writeln!(
                    out,
                    "            float4 wv_{ob} = as_float4(intel_sub_group_block_read4(w_blk + w_off_{ob} + k4 * 64u));"
                );
            }
        }
        for (sub, comp) in ["x", "y", "z", "w"].iter().enumerate() {
            for p in 0..rw {
                let _ = writeln!(
                    out,
                    "            {{ {acc_ty} sv = sub_group_broadcast(r_{p}, k0 + {sub}u);"
                );
                for ob in 0..oc_b {
                    let _ = writeln!(
                        out,
                        "                a_{ob}_{p} = fma(sv, {cast_to_acc}wv_{ob}.{comp}, a_{ob}_{p});"
                    );
                }
                let _ = writeln!(out, "            }}");
            }
        }
        let _ = writeln!(out, "        }}");

        for ob in 0..oc_b {
            let _ = writeln!(out, "        w_off_{ob} += 256u;");
        }
        let _ = writeln!(out, "    }}");
    } else {
        // 3x3 Conv2D (stride 1 or 2) with block_read_us8/us4 activation loads
        let patch_w = (rw - 1) * stride + 3;
        let fast_s1_f16 = need_f16 && stride == 1 && pad == 1 && (rw == 8 || rw == 4);
        let fast_s2_f16 =
            need_f16 && stride == 2 && pad == 1 && in_w == out_w * 2 && (rw == 8 || rw == 4);

        let _ = writeln!(out, "    uint w_off_0 = oc16 * (IN_C16 * 9u * 256u);");
        if fast_s1_f16 {
            let _ = writeln!(
                out,
                "    bool has_left = (ox0 > 0u);\n\
                 bool has_right = (ox0 + {ow_blk}u < IN_W);"
            );
        } else if fast_s2_f16 {
            let _ = writeln!(
                out,
                "    uint ix0 = ox0 * 2u;\n\
                 bool has_left = (ix0 > 0u);"
            );
        } else {
            let _ = writeln!(out, "    int ix0 = (int)(ox0 * {stride}u) - {pad};");
            for px in 0..patch_w {
                let _ = writeln!(
                    out,
                    "    int ix_{px} = ix0 + {px};\n\
                     bool xok_{px} = (ix_{px} >= 0 && ix_{px} < (int)IN_W);\n\
                     uint xoff_{px} = xok_{px} ? (uint)ix_{px} * 16u : 0u;"
                );
            }
        }

        let _ = writeln!(
            out,
            "    for (uint ic16 = 0u; ic16 < IN_C16; ++ic16) {{\n\
                 uint plane = ic16 * IN_PLANE;\n\
                 for (uint ky = 0u; ky < 3u; ++ky) {{\n\
                     int iy = (int)(oy * {stride}u + ky) - {pad};\n\
                     if (iy >= 0 && iy < (int)IN_H) {{"
        );

        if fast_s1_f16 {
            let _ = writeln!(
                out,
                "                uint row = plane + (uint)iy * IN_ROW + ox0 * 16u;\n\
                 half{rw} mid = as_half{rw}(intel_sub_group_block_read_us{rw}(in_u16 + row));\n\
                 {acc_ty} r_0 = has_left ? {cast_to_acc}as_half(intel_sub_group_block_read_us(in_u16 + row - 16u)) : ({acc_ty})0.0f;"
            );
            for p in 0..rw {
                let idx = p + 1;
                let _ = writeln!(
                    out,
                    "                {acc_ty} r_{idx} = {cast_to_acc}mid.s{p};"
                );
            }
            let hi_idx = rw + 1;
            let _ = writeln!(
                out,
                "                {acc_ty} r_{hi_idx} = has_right ? {cast_to_acc}as_half(intel_sub_group_block_read_us(in_u16 + row + {}u)) : ({acc_ty})0.0f;",
                rw * 16
            );
        } else if fast_s2_f16 {
            let _ = writeln!(
                out,
                "                uint row = plane + (uint)iy * IN_ROW + ix0 * 16u;\n\
                 {acc_ty} r_0 = has_left ? {cast_to_acc}as_half(intel_sub_group_block_read_us(in_u16 + row - 16u)) : ({acc_ty})0.0f;\n\
                 half8 m0 = as_half8(intel_sub_group_block_read_us8(in_u16 + row));"
            );
            for p in 0..8 {
                let idx = p + 1;
                let _ = writeln!(
                    out,
                    "                {acc_ty} r_{idx} = {cast_to_acc}m0.s{p};"
                );
            }
            if rw == 8 {
                let _ = writeln!(
                    out,
                    "                half8 m1 = as_half8(intel_sub_group_block_read_us8(in_u16 + row + 128u));"
                );
                for p in 0..8 {
                    let idx = p + 9;
                    let _ = writeln!(
                        out,
                        "                {acc_ty} r_{idx} = {cast_to_acc}m1.s{p};"
                    );
                }
            }
        } else {
            let ptr = if need_f16 { "in_u16" } else { "in_u32" };
            let read1 = if need_f16 {
                "as_half(intel_sub_group_block_read_us"
            } else {
                "as_float(intel_sub_group_block_read"
            };
            let _ = writeln!(out, "                uint row = plane + (uint)iy * IN_ROW;");
            for px in 0..patch_w {
                let _ = writeln!(
                    out,
                    "                {acc_ty} r_{px} = xok_{px} ? {cast_to_acc}{read1}({ptr} + row + xoff_{px})) : ({acc_ty})0.0f;"
                );
            }
        }

        let _ = writeln!(out, "                uint wk = w_off_0 + ky * (3u * 256u);");
        for kx in 0..3 {
            let kx_w = kx * 256;
            let _ = writeln!(
                out,
                "                for (uint k4 = 0u; k4 < {k4_per_blk}u; ++k4) {{\n\
                     uint k0 = k4 * 4u;"
            );
            if need_f16 {
                let _ = writeln!(
                    out,
                    "                    half4 wv = as_half4(intel_sub_group_block_read_us4(w_blk + wk + {kx_w}u + k4 * 64u));"
                );
            } else {
                let _ = writeln!(
                    out,
                    "                    float4 wv = as_float4(intel_sub_group_block_read4(w_blk + wk + {kx_w}u + k4 * 64u));"
                );
            }
            for (sub, comp) in ["x", "y", "z", "w"].iter().enumerate() {
                for p in 0..rw {
                    let px = p * stride + kx;
                    let _ = writeln!(
                        out,
                        "                    a_0_{p} = fma(sub_group_broadcast(r_{px}, k0 + {sub}u), {cast_to_acc}wv.{comp}, a_0_{p});"
                    );
                }
            }
            let _ = writeln!(out, "                }}");
        }
        let _ = writeln!(
            out,
            "            }}\n\
                 }}\n\
                 w_off_0 += 9u * 256u;\n\
             }}"
        );
    }

    // Epilogue: FP32 activation + optional pre/post-act residual + vectorized block_write store
    let _ = writeln!(out, "    uint out_xy = oy * OUT_ROW + ox0 * 16u;");
    for ob in 0..oc_b {
        let _ = writeln!(
            out,
            "    {{ uint o_off = (oc16 + {ob}u) * OUT_PLANE + out_xy;"
        );
        if residual.has_residual() {
            if need_f16 && (rw == 8 || rw == 4) {
                let _ = writeln!(
                    out,
                    "        half{rw} rv = as_half{rw}(intel_sub_group_block_read_us{rw}(res_blk + o_off));"
                );
            } else if !need_f16 && (rw == 8 || rw == 4) {
                let _ = writeln!(
                    out,
                    "        float{rw} rv = as_float{rw}(intel_sub_group_block_read{rw}(res_blk + o_off));"
                );
            } else if need_f16 {
                for p in 0..rw {
                    let _ = writeln!(
                        out,
                        "        half rv_{p} = as_half(intel_sub_group_block_read_us(res_blk + o_off + {}u));",
                        p * 16
                    );
                }
            } else {
                for p in 0..rw {
                    let _ = writeln!(
                        out,
                        "        float rv_{p} = as_float(intel_sub_group_block_read(res_blk + o_off + {}u));",
                        p * 16
                    );
                }
            }
        }

        for p in 0..rw {
            let _ = writeln!(out, "        float f_{p} = (float)a_{ob}_{p};");
            let rv_expr = if rw == 8 || rw == 4 {
                format!("(float)rv.s{p}")
            } else {
                format!("(float)rv_{p}")
            };
            match residual {
                L0ResidualMode::None => {
                    let act_s = emit_act_expr(&format!("f_{p}"), activation);
                    let _ = writeln!(out, "        f_{p} = {act_s};");
                }
                L0ResidualMode::PreAct => {
                    let _ = writeln!(out, "        f_{p} += {rv_expr};");
                    let act_s = emit_act_expr(&format!("f_{p}"), activation);
                    let _ = writeln!(out, "        f_{p} = {act_s};");
                }
                L0ResidualMode::PostAct => {
                    let act_s = emit_act_expr(&format!("f_{p}"), activation);
                    let _ = writeln!(out, "        f_{p} = {act_s} + {rv_expr};");
                }
            }
        }

        if need_f16 && (rw == 8 || rw == 4) {
            let comps: Vec<String> = (0..rw).map(|p| format!("(half)f_{p}")).collect();
            let _ = writeln!(
                out,
                "        half{rw} ov = (half{rw})({});\n\
                 intel_sub_group_block_write_us{rw}(out_blk + o_off, as_ushort{rw}(ov));",
                comps.join(", ")
            );
        } else if !need_f16 && (rw == 8 || rw == 4) {
            let comps: Vec<String> = (0..rw).map(|p| format!("f_{p}")).collect();
            let _ = writeln!(
                out,
                "        float{rw} ov = (float{rw})({});\n\
                 intel_sub_group_block_write{rw}(out_blk + o_off, as_uint{rw}(ov));",
                comps.join(", ")
            );
        } else if need_f16 {
            for p in 0..rw {
                let _ = writeln!(
                    out,
                    "        intel_sub_group_block_write_us(out_blk + o_off + {}u, as_ushort((half)f_{p}));",
                    p * 16
                );
            }
        } else {
            for p in 0..rw {
                let _ = writeln!(
                    out,
                    "        intel_sub_group_block_write(out_blk + o_off + {}u, as_uint(f_{p}));",
                    p * 16
                );
            }
        }
        let _ = writeln!(out, "    }}");
    }

    let _ = writeln!(out, "}}");
    0
}

#[expect(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    reason = "emits fsv16 depthwise 3x3 conv with block_read_us8/us4 and FP32 accumulation"
)]
fn emit_dwconv3x3_fused(
    out: &mut String,
    target: &TargetSpec,
    entry: &str,
    channels: usize,
    in_h: usize,
    in_w: usize,
    activation: L0Activation,
    residual: L0ResidualMode,
    dtype: VisionDType,
) -> usize {
    let c16 = channels.div_ceil(16);
    let sg_y = (in_h as u32).min(4);
    let ow_blk: usize = if in_w >= 8 && in_w.is_multiple_of(8) {
        8
    } else if in_w >= 4 && in_w.is_multiple_of(4) {
        4
    } else {
        1
    };
    let need_f16 = dtype == VisionDType::F16;
    let s_ty = if need_f16 { "half" } else { "float" };
    let blk_ty = if need_f16 { "ushort" } else { "uint" };

    emit_preamble(out, target, entry, need_f16);
    let res_arg = if residual.has_residual() {
        format!("    global const {blk_ty}* restrict res_blk,\n")
    } else {
        String::new()
    };

    let _ = writeln!(
        out,
        "__attribute__((intel_reqd_sub_group_size(16)))\n\
         __attribute__((reqd_work_group_size(16, {sg_y}, 1)))\n\
         kernel void {entry}(\n\
             global const {blk_ty}* restrict in_blk,\n\
             global const {blk_ty}* restrict w_blk,\n\
             global const {s_ty}* restrict b_data,\n\
         {res_arg}\
             global {blk_ty}* restrict out_blk\n\
         ) {{\n\
             const uint H = {in_h}u;\n\
             const uint W = {in_w}u;\n\
             const uint ROW = {}u;\n\
             const uint PLANE = {}u;\n\
             uint lane = get_local_id(0);\n\
             uint ox0 = get_group_id(0) * {ow_blk}u;\n\
             uint oy = get_group_id(1) * {sg_y}u + get_local_id(1);\n\
             uint c16 = get_group_id(2);\n\
             if (oy >= H || ox0 >= W || c16 >= {c16}u) return;\n\
             float bv = (float)b_data[c16 * 16u + lane];",
        in_w * 16,
        in_h * in_w * 16,
    );
    for p in 0..ow_blk {
        let _ = writeln!(out, "    float a_{p} = bv;");
    }
    let _ = writeln!(
        out,
        "    uint plane = c16 * PLANE;\n\
         uint w_base = c16 * (9u * 16u);\n\
         bool has_left = (ox0 > 0u);\n\
         bool has_right = (ox0 + {ow_blk}u < W);\n\
         for (uint ky = 0u; ky < 3u; ++ky) {{\n\
             int iy = (int)oy + (int)ky - 1;\n\
             if (iy >= 0 && iy < (int)H) {{\n\
                 uint row = plane + (uint)iy * ROW + ox0 * 16u;"
    );

    let patch_w = ow_blk + 2;
    if need_f16 && (ow_blk == 8 || ow_blk == 4) {
        let _ = writeln!(
            out,
            "            half{ow_blk} mid = as_half{ow_blk}(intel_sub_group_block_read_us{ow_blk}(in_blk + row));\n\
             float r0 = has_left ? (float)as_half(intel_sub_group_block_read_us(in_blk + row - 16u)) : 0.0f;\n\
             float r_hi = has_right ? (float)as_half(intel_sub_group_block_read_us(in_blk + row + {}u)) : 0.0f;",
            ow_blk * 16
        );
        let mut elems = vec!["r0".to_owned()];
        for p in 0..ow_blk {
            elems.push(format!("(float)mid.s{p}"));
        }
        elems.push("r_hi".to_owned());
        let _ = writeln!(
            out,
            "            float r[{patch_w}] = {{ {} }};",
            elems.join(", ")
        );
    } else if !need_f16 && (ow_blk == 8 || ow_blk == 4) {
        let _ = writeln!(
            out,
            "            float{ow_blk} mid = as_float{ow_blk}(intel_sub_group_block_read{ow_blk}(in_blk + row));\n\
             float r0 = has_left ? as_float(intel_sub_group_block_read(in_blk + row - 16u)) : 0.0f;\n\
             float r_hi = has_right ? as_float(intel_sub_group_block_read(in_blk + row + {}u)) : 0.0f;",
            ow_blk * 16
        );
        let mut elems = vec!["r0".to_owned()];
        for p in 0..ow_blk {
            elems.push(format!("mid.s{p}"));
        }
        elems.push("r_hi".to_owned());
        let _ = writeln!(
            out,
            "            float r[{patch_w}] = {{ {} }};",
            elems.join(", ")
        );
    } else {
        let read1 = if need_f16 {
            "(float)as_half(intel_sub_group_block_read_us"
        } else {
            "as_float(intel_sub_group_block_read"
        };
        let _ = writeln!(
            out,
            "            float r0 = has_left ? {read1}(in_blk + row - 16u)) : 0.0f;\n\
             float r1 = {read1}(in_blk + row));\n\
             float r2 = has_right ? {read1}(in_blk + row + 16u)) : 0.0f;\n\
             float r[3] = {{ r0, r1, r2 }};"
        );
    }

    let w_read = if need_f16 {
        "(float)as_half(intel_sub_group_block_read_us(w_blk + w_base + (ky * 3u + "
    } else {
        "as_float(intel_sub_group_block_read(w_blk + w_base + (ky * 3u + "
    };
    for kx in 0..3 {
        let _ = writeln!(out, "            {{ float wv = {w_read}{kx}u) * 16u));");
        for p in 0..ow_blk {
            let _ = writeln!(
                out,
                "                a_{p} = fma(r[{kx}u + {p}u], wv, a_{p});"
            );
        }
        let _ = writeln!(out, "            }}");
    }
    let _ = writeln!(out, "        }}\n    }}");

    let _ = writeln!(out, "    uint o_off = plane + oy * ROW + ox0 * 16u;");
    if residual.has_residual() {
        if need_f16 && (ow_blk == 8 || ow_blk == 4) {
            let _ = writeln!(
                out,
                "    half{ow_blk} rv = as_half{ow_blk}(intel_sub_group_block_read_us{ow_blk}(res_blk + o_off));"
            );
        } else if !need_f16 && (ow_blk == 8 || ow_blk == 4) {
            let _ = writeln!(
                out,
                "    float{ow_blk} rv = as_float{ow_blk}(intel_sub_group_block_read{ow_blk}(res_blk + o_off));"
            );
        } else if need_f16 {
            let _ = writeln!(
                out,
                "    half rv_0 = as_half(intel_sub_group_block_read_us(res_blk + o_off));"
            );
        } else {
            let _ = writeln!(
                out,
                "    float rv_0 = as_float(intel_sub_group_block_read(res_blk + o_off));"
            );
        }
    }
    for p in 0..ow_blk {
        let rv_expr = if ow_blk == 8 || ow_blk == 4 {
            format!("(float)rv.s{p}")
        } else {
            "rv_0".to_owned()
        };
        match residual {
            L0ResidualMode::None => {
                let act_s = emit_act_expr(&format!("a_{p}"), activation);
                let _ = writeln!(out, "    a_{p} = {act_s};");
            }
            L0ResidualMode::PreAct => {
                let _ = writeln!(out, "    a_{p} += {rv_expr};");
                let act_s = emit_act_expr(&format!("a_{p}"), activation);
                let _ = writeln!(out, "    a_{p} = {act_s};");
            }
            L0ResidualMode::PostAct => {
                let act_s = emit_act_expr(&format!("a_{p}"), activation);
                let _ = writeln!(out, "    a_{p} = {act_s} + {rv_expr};");
            }
        }
    }

    if need_f16 && (ow_blk == 8 || ow_blk == 4) {
        let comps: Vec<String> = (0..ow_blk).map(|p| format!("(half)a_{p}")).collect();
        let _ = writeln!(
            out,
            "    intel_sub_group_block_write_us{ow_blk}(out_blk + o_off, as_ushort{ow_blk}((half{ow_blk})({})));",
            comps.join(", ")
        );
    } else if !need_f16 && (ow_blk == 8 || ow_blk == 4) {
        let comps: Vec<String> = (0..ow_blk).map(|p| format!("a_{p}")).collect();
        let _ = writeln!(
            out,
            "    intel_sub_group_block_write{ow_blk}(out_blk + o_off, as_uint{ow_blk}((float{ow_blk})({})));",
            comps.join(", ")
        );
    } else if need_f16 {
        let _ = writeln!(
            out,
            "    intel_sub_group_block_write_us(out_blk + o_off, as_ushort((half)a_0));"
        );
    } else {
        let _ = writeln!(
            out,
            "    intel_sub_group_block_write(out_blk + o_off, as_uint(a_0));"
        );
    }
    let _ = writeln!(out, "}}");
    0
}

fn emit_sppf_maxpool5x5(
    out: &mut String,
    target: &TargetSpec,
    entry: &str,
    channels: usize,
    height: usize,
    width: usize,
    dtype: VisionDType,
) -> usize {
    let c16 = channels.div_ceil(16);
    let hw = height * width;
    let need_f16 = dtype == VisionDType::F16;
    let s_ty = if need_f16 { "half" } else { "float" };
    emit_preamble(out, target, entry, need_f16);

    if hw <= 512 {
        // Single-dispatch SLM separable 3x chained 5x5 maxpool (10 compares per pass instead of 25).
        // Buffer layout: [4 * C16, H, W, 16]; slice 0 is input, slices 1..3 are pool1..pool3.
        let _ = writeln!(
            out,
            "__attribute__((intel_reqd_sub_group_size(16)))\n\
             __attribute__((reqd_work_group_size(16, 16, 1)))\n\
             kernel void {entry}(global {s_ty}* restrict buf) {{\n\
                 const uint C16 = {c16}u;\n\
                 const uint H = {height}u;\n\
                 const uint W = {width}u;\n\
                 const uint HW = {hw}u;\n\
                 const uint PLANE = HW * 16u;\n\
                 local {s_ty} s_a[{hw} * 16];\n\
                 local {s_ty} s_b[{hw} * 16];\n\
                 uint lane = get_local_id(0);\n\
                 uint sg = get_local_id(1);\n\
                 uint c16 = get_group_id(2);\n\
                 if (c16 >= C16) return;\n\
                 uint src_base = c16 * PLANE + lane;\n\
                 for (uint idx = sg; idx < HW; idx += 16u) {{\n\
                     s_a[idx * 16u + lane] = buf[src_base + idx * 16u];\n\
                 }}\n\
                 barrier(CLK_LOCAL_MEM_FENCE);\n\
                 for (uint pass = 1u; pass <= 3u; ++pass) {{\n\
                     // Horizontal 5-wide max: s_a -> s_b\n\
                     for (uint idx = sg; idx < HW; idx += 16u) {{\n\
                         uint y = idx / W;\n\
                         uint x = idx - y * W;\n\
                         uint row = y * W;\n\
                         {s_ty} mv = s_a[idx * 16u + lane];\n\
                         if (x >= 1u) mv = fmax(mv, s_a[(row + x - 1u) * 16u + lane]);\n\
                         if (x >= 2u) mv = fmax(mv, s_a[(row + x - 2u) * 16u + lane]);\n\
                         if (x + 1u < W) mv = fmax(mv, s_a[(row + x + 1u) * 16u + lane]);\n\
                         if (x + 2u < W) mv = fmax(mv, s_a[(row + x + 2u) * 16u + lane]);\n\
                         s_b[idx * 16u + lane] = mv;\n\
                     }}\n\
                     barrier(CLK_LOCAL_MEM_FENCE);\n\
                     // Vertical 5-wide max: s_b -> s_a & global out slice\n\
                     uint dst_base = (pass * C16 + c16) * PLANE + lane;\n\
                     for (uint idx = sg; idx < HW; idx += 16u) {{\n\
                         uint y = idx / W;\n\
                         uint x = idx - y * W;\n\
                         {s_ty} mv = s_b[idx * 16u + lane];\n\
                         if (y >= 1u) mv = fmax(mv, s_b[((y - 1u) * W + x) * 16u + lane]);\n\
                         if (y >= 2u) mv = fmax(mv, s_b[((y - 2u) * W + x) * 16u + lane]);\n\
                         if (y + 1u < H) mv = fmax(mv, s_b[((y + 1u) * W + x) * 16u + lane]);\n\
                         if (y + 2u < H) mv = fmax(mv, s_b[((y + 2u) * W + x) * 16u + lane]);\n\
                         s_a[idx * 16u + lane] = mv;\n\
                         buf[dst_base + idx * 16u] = mv;\n\
                     }}\n\
                     barrier(CLK_LOCAL_MEM_FENCE);\n\
                 }}\n\
             }}"
        );
        2 * hw * 16 * dtype.elem_bytes()
    } else {
        // General fallback (large spatial): single 5x5 pass per call not used by YOLO 20x20.
        let sg_y = (height as u32).min(4);
        let _ = writeln!(
            out,
            "__attribute__((intel_reqd_sub_group_size(16)))\n\
             __attribute__((reqd_work_group_size(16, {sg_y}, 1)))\n\
             kernel void {entry}(global {s_ty}* restrict buf) {{\n\
                 const uint C16 = {c16}u;\n\
                 const uint H = {height}u;\n\
                 const uint W = {width}u;\n\
                 const uint PLANE = H * W * 16u;\n\
                 uint lane = get_local_id(0);\n\
                 uint ox = get_group_id(0);\n\
                 uint oy = get_group_id(1) * {sg_y}u + get_local_id(1);\n\
                 uint c16 = get_group_id(2);\n\
                 if (ox >= W || oy >= H || c16 >= C16) return;\n\
                 uint base = c16 * PLANE + lane;\n\
                 {s_ty} mv = buf[base + (oy * W + ox) * 16u];\n\
                 for (int dy = -2; dy <= 2; ++dy) {{\n\
                     int yy = (int)oy + dy;\n\
                     if (yy < 0 || yy >= (int)H) continue;\n\
                     for (int dx = -2; dx <= 2; ++dx) {{\n\
                         int xx = (int)ox + dx;\n\
                         if (xx < 0 || xx >= (int)W) continue;\n\
                         mv = fmax(mv, buf[base + ((uint)yy * W + (uint)xx) * 16u]);\n\
                     }}\n\
                 }}\n\
                 buf[(C16 + c16) * PLANE + (oy * W + ox) * 16u + lane] = mv;\n\
             }}"
        );
        0
    }
}

fn emit_nearest_upsample2x(
    out: &mut String,
    target: &TargetSpec,
    entry: &str,
    channels: usize,
    in_h: usize,
    in_w: usize,
    dtype: VisionDType,
) -> usize {
    let c16 = channels.div_ceil(16);
    let out_h = in_h * 2;
    let out_w = in_w * 2;
    let sg_y = (in_h as u32).min(4);
    let need_f16 = dtype == VisionDType::F16;
    let vec4_fast = need_f16 && in_w >= 4 && in_w.is_multiple_of(4);
    emit_preamble(out, target, entry, need_f16);

    if vec4_fast {
        let _ = writeln!(
            out,
            "__attribute__((intel_reqd_sub_group_size(16)))\n\
             __attribute__((reqd_work_group_size(16, {sg_y}, 1)))\n\
             kernel void {entry}(\n\
                 global const ushort* restrict in_u16,\n\
                 global ushort* restrict out_u16\n\
             ) {{\n\
                 const uint C16 = {c16}u;\n\
                 const uint IN_H = {in_h}u;\n\
                 const uint IN_W = {in_w}u;\n\
                 const uint IN_ROW = {}u;\n\
                 const uint IN_PLANE = {}u;\n\
                 const uint OUT_ROW = {}u;\n\
                 const uint OUT_PLANE = {}u;\n\
                 uint ix0 = get_group_id(0) * 4u;\n\
                 uint iy = get_group_id(1) * {sg_y}u + get_local_id(1);\n\
                 uint c16 = get_group_id(2);\n\
                 if (iy >= IN_H || ix0 >= IN_W || c16 >= C16) return;\n\
                 ushort4 v = intel_sub_group_block_read_us4(in_u16 + c16 * IN_PLANE + iy * IN_ROW + ix0 * 16u);\n\
                 ushort8 dup = (ushort8)(v.s0, v.s0, v.s1, v.s1, v.s2, v.s2, v.s3, v.s3);\n\
                 uint o0 = c16 * OUT_PLANE + (iy * 2u) * OUT_ROW + (ix0 * 2u) * 16u;\n\
                 intel_sub_group_block_write_us8(out_u16 + o0, dup);\n\
                 intel_sub_group_block_write_us8(out_u16 + o0 + OUT_ROW, dup);\n\
             }}",
            in_w * 16,
            in_h * in_w * 16,
            out_w * 16,
            out_h * out_w * 16,
        );
    } else {
        let s_ty = if need_f16 { "half" } else { "float" };
        let _ = writeln!(
            out,
            "__attribute__((intel_reqd_sub_group_size(16)))\n\
             __attribute__((reqd_work_group_size(16, {sg_y}, 1)))\n\
             kernel void {entry}(\n\
                 global const {s_ty}* restrict in_data,\n\
                 global {s_ty}* restrict out_data\n\
             ) {{\n\
                 const uint C16 = {c16}u;\n\
                 const uint IN_H = {in_h}u;\n\
                 const uint IN_W = {in_w}u;\n\
                 const uint IN_ROW = {}u;\n\
                 const uint IN_PLANE = {}u;\n\
                 const uint OUT_ROW = {}u;\n\
                 const uint OUT_PLANE = {}u;\n\
                 uint lane = get_local_id(0);\n\
                 uint ix = get_group_id(0);\n\
                 uint iy = get_group_id(1) * {sg_y}u + get_local_id(1);\n\
                 uint c16 = get_group_id(2);\n\
                 if (iy >= IN_H || ix >= IN_W || c16 >= C16) return;\n\
                 {s_ty} v = in_data[c16 * IN_PLANE + iy * IN_ROW + ix * 16u + lane];\n\
                 uint o0 = c16 * OUT_PLANE + (iy * 2u) * OUT_ROW + (ix * 2u) * 16u + lane;\n\
                 out_data[o0] = v;\n\
                 out_data[o0 + 16u] = v;\n\
                 out_data[o0 + OUT_ROW] = v;\n\
                 out_data[o0 + OUT_ROW + 16u] = v;\n\
             }}",
            in_w * 16,
            in_h * in_w * 16,
            out_w * 16,
            out_h * out_w * 16,
        );
    }
    0
}

#[expect(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    reason = "emits FlashAttention-Xe SIMD16 online-softmax C2PSA kernel fused with 3x3 depthwise PE"
)]
fn emit_c2psa_attn_pe_fused(
    out: &mut String,
    target: &TargetSpec,
    entry: &str,
    num_heads: usize,
    dim_qk: usize,
    dim_v: usize,
    height: usize,
    width: usize,
    dtype: VisionDType,
) -> usize {
    let qk_c16 = dim_qk / 16;
    let v_c16 = dim_v / 16;
    let head_c16 = qk_c16 * 2 + v_c16;
    let n = height * width;
    let scale = 1.0_f32 / (dim_qk as f32).sqrt();
    let need_f16 = dtype == VisionDType::F16;
    let s_ty = if need_f16 { "half" } else { "float" };
    emit_preamble(out, target, entry, need_f16);

    let key_tile_elems = dim_qk * 17;
    let val_tile_elems = v_c16 * 16 * 16;
    let smem_bytes = (key_tile_elems + val_tile_elems) * 4;

    let _ = writeln!(
        out,
        "__attribute__((intel_reqd_sub_group_size(16)))\n\
         __attribute__((reqd_work_group_size(16, 8, 1)))\n\
         kernel void {entry}(\n\
             global const {s_ty}* restrict qkv_data,\n\
             global const {s_ty}* restrict pe_w,\n\
             global const {s_ty}* restrict pe_b,\n\
             global {s_ty}* restrict out_data\n\
         ) {{\n\
             const uint H = {height}u;\n\
             const uint W = {width}u;\n\
             const uint N = {n}u;\n\
             const uint PLANE = N * 16u;\n\
             const uint HEAD_C16 = {head_c16}u;\n\
             const uint QK_C16 = {qk_c16}u;\n\
             const uint V_C16 = {v_c16}u;\n\
             const float SCALE = {scale:.9}f;\n\
             local float sK[{key_tile_elems}];\n\
             local float sV[{val_tile_elems}];\n\
             uint lane = get_local_id(0);\n\
             uint sg = get_local_id(1);\n\
             uint q = get_group_id(0) * 8u + sg;\n\
             uint h = get_group_id(2);\n\
             if (h >= {num_heads}u) return;\n\
             uint h_c16 = h * HEAD_C16;\n\
             bool q_ok = (q < N);"
    );

    // Load Q for this subgroup's query token `q`
    for qc in 0..qk_c16 {
        let _ = writeln!(
            out,
            "    float q_{qc} = q_ok ? (float)qkv_data[(h_c16 + {qc}u) * PLANE + q * 16u + lane] : 0.0f;"
        );
    }
    let _ = writeln!(
        out,
        "    float m_val = -3.402823466e+38f;\n\
         float l_val = 0.0f;"
    );
    for vc in 0..v_c16 {
        let _ = writeln!(out, "    float o_{vc} = 0.0f;");
    }

    // Tile over K, V in chunks of 16 keys (each of the 8 subgroups cooperatively loads 2 keys)
    let _ = writeln!(
        out,
        "    for (uint j0 = 0u; j0 < N; j0 += 16u) {{\n\
             for (uint sub = 0u; sub < 2u; ++sub) {{\n\
                 uint t = sg * 2u + sub;\n\
                 uint j = j0 + t;\n\
                 bool jok = (j < N);"
    );
    for qc in 0..qk_c16 {
        let _ = writeln!(
            out,
            "            sK[({}u + lane) * 17u + t] = jok ? (float)qkv_data[(h_c16 + QK_C16 + {qc}u) * PLANE + j * 16u + lane] : 0.0f;",
            qc * 16
        );
    }
    for vc in 0..v_c16 {
        let _ = writeln!(
            out,
            "            sV[{vc}u * 256u + t * 16u + lane] = jok ? (float)qkv_data[(h_c16 + 2u * QK_C16 + {vc}u) * PLANE + j * 16u + lane] : 0.0f;"
        );
    }
    let _ = writeln!(
        out,
        "        }}\n\
         barrier(CLK_LOCAL_MEM_FENCE);\n\
         uint k_idx = j0 + lane;\n\
         float score = 0.0f;"
    );
    let _ = writeln!(out, "        for (uint d = 0u; d < 16u; ++d) {{");
    for qc in 0..qk_c16 {
        let base_d = qc * 16;
        let _ = writeln!(
            out,
            "            score = fma(sub_group_broadcast(q_{qc}, d), sK[({base_d}u + d) * 17u + lane], score);"
        );
    }
    let _ = writeln!(out, "        }}");
    let _ = writeln!(
        out,
        "        score = (k_idx < N) ? (score * SCALE) : -3.402823466e+38f;\n\
         float m_tile = sub_group_reduce_max(score);\n\
         float m_new = fmax(m_val, m_tile);\n\
         float alpha = exp(m_val - m_new);\n\
         float p = (k_idx < N) ? exp(score - m_new) : 0.0f;\n\
         l_val = l_val * alpha + sub_group_reduce_add(p);"
    );
    for vc in 0..v_c16 {
        let _ = writeln!(out, "        o_{vc} *= alpha;");
    }
    let _ = writeln!(out, "        m_val = m_new;");
    let _ = writeln!(out, "        for (uint t = 0u; t < 16u; ++t) {{");
    let _ = writeln!(out, "            float pt = sub_group_broadcast(p, t);");
    for vc in 0..v_c16 {
        let _ = writeln!(
            out,
            "            o_{vc} = fma(pt, sV[{vc}u * 256u + t * 16u + lane], o_{vc});"
        );
    }
    let _ = writeln!(
        out,
        "        }}\n\
         barrier(CLK_LOCAL_MEM_FENCE);\n\
         }}\n\
         if (!q_ok) return;\n\
         float inv_l = 1.0f / fmax(l_val, 1e-30f);\n\
         uint qy = q / W;\n\
         uint qx = q - qy * W;"
    );

    // Epilogue: normalize attention output + fuse 3x3 depthwise PE on V directly
    for vc in 0..v_c16 {
        let _ = writeln!(
            out,
            "    {{ uint out_vc = h * V_C16 + {vc}u;\n\
                 uint v_plane = (h_c16 + 2u * QK_C16 + {vc}u) * PLANE;\n\
                 float pe_acc = (float)pe_b[out_vc * 16u + lane];\n\
                 uint pw_base = out_vc * (9u * 16u) + lane;\n\
                 for (int dy = -1; dy <= 1; ++dy) {{\n\
                     int yy = (int)qy + dy;\n\
                     if (yy < 0 || yy >= (int)H) continue;\n\
                     for (int dx = -1; dx <= 1; ++dx) {{\n\
                         int xx = (int)qx + dx;\n\
                         if (xx < 0 || xx >= (int)W) continue;\n\
                         uint k = (uint)((dy + 1) * 3 + (dx + 1));\n\
                         pe_acc = fma((float)qkv_data[v_plane + ((uint)yy * W + (uint)xx) * 16u + lane], (float)pe_w[pw_base + k * 16u], pe_acc);\n\
                     }}\n\
                 }}\n\
                 out_data[out_vc * PLANE + q * 16u + lane] = ({s_ty})(o_{vc} * inv_l + pe_acc);\n\
             }}"
        );
    }

    let _ = writeln!(out, "}}");
    smem_bytes
}

#[expect(
    clippy::too_many_arguments,
    reason = "emits fused single-dispatch YOLO11 DFL + box + cls + keypoint decode head"
)]
fn emit_yolo11_detect_head(
    out: &mut String,
    target: &TargetSpec,
    entry: &str,
    num_classes: usize,
    num_kpts: usize,
    reg_max: usize,
    h0: usize,
    w0: usize,
    dtype: VisionDType,
) -> usize {
    let n0 = h0 * w0;
    let h1 = h0 / 2;
    let w1 = w0 / 2;
    let n1 = h1 * w1;
    let h2 = h0 / 4;
    let w2 = w0 / 4;
    let n2 = h2 * w2;
    let total = n0 + n1 + n2;
    let kpt_ch = num_kpts * 2;
    let need_f16 = dtype == VisionDType::F16;
    let s_ty = if need_f16 { "half" } else { "float" };
    emit_preamble(out, target, entry, need_f16);

    let _ = writeln!(
        out,
        "static inline float read_fsv16(global const {s_ty}* p, uint plane, uint pix, uint ch) {{\n\
             return (float)p[(ch >> 4u) * plane + pix * 16u + (ch & 15u)];\n\
         }}\n\
         \n\
         __attribute__((reqd_work_group_size(64, 1, 1)))\n\
         kernel void {entry}(\n\
             global const {s_ty}* restrict b0,\n\
             global const {s_ty}* restrict c0,\n\
             global const {s_ty}* restrict k0,\n\
             global const {s_ty}* restrict b1,\n\
             global const {s_ty}* restrict c1,\n\
             global const {s_ty}* restrict k1,\n\
             global const {s_ty}* restrict b2,\n\
             global const {s_ty}* restrict c2,\n\
             global const {s_ty}* restrict k2,\n\
             global float* restrict out_data\n\
         ) {{\n\
             const uint N0 = {n0}u, N1 = {n1}u, TOTAL = {total}u;\n\
             uint a = get_global_id(0);\n\
             if (a >= TOTAL) return;\n\
             global const {s_ty}* bp;\n\
             global const {s_ty}* cp;\n\
             global const {s_ty}* kp;\n\
             uint pix, w_s, plane;\n\
             float stride_f;\n\
             if (a < N0) {{\n\
                 bp = b0; cp = c0; kp = k0; pix = a; w_s = {w0}u; plane = N0 * 16u; stride_f = 8.0f;\n\
             }} else if (a < N0 + N1) {{\n\
                 bp = b1; cp = c1; kp = k1; pix = a - N0; w_s = {w1}u; plane = N1 * 16u; stride_f = 16.0f;\n\
             }} else {{\n\
                 bp = b2; cp = c2; kp = k2; pix = a - (N0 + N1); w_s = {w2}u; plane = {n2}u * 16u; stride_f = 32.0f;\n\
             }}\n\
             uint y = pix / w_s;\n\
             uint x = pix - y * w_s;\n\
             float d[4];\n\
             for (uint side = 0u; side < 4u; ++side) {{\n\
                 uint base_c = side * {reg_max}u;\n\
                 float mx = -3.402823466e+38f;\n\
                 for (uint i = 0u; i < {reg_max}u; ++i) {{\n\
                     mx = fmax(mx, read_fsv16(bp, plane, pix, base_c + i));\n\
                 }}\n\
                 float sum_e = 0.0f;\n\
                 float acc = 0.0f;\n\
                 for (uint i = 0u; i < {reg_max}u; ++i) {{\n\
                     float e = exp(read_fsv16(bp, plane, pix, base_c + i) - mx);\n\
                     sum_e += e;\n\
                     acc = fma(e, (float)i, acc);\n\
                 }}\n\
                 d[side] = acc / sum_e;\n\
             }}\n\
             float x1 = ((float)x + 0.5f) - d[0];\n\
             float y1 = ((float)y + 0.5f) - d[1];\n\
             float x2 = ((float)x + 0.5f) + d[2];\n\
             float y2 = ((float)y + 0.5f) + d[3];\n\
             out_data[0u * TOTAL + a] = ((x1 + x2) * 0.5f) * stride_f;\n\
             out_data[1u * TOTAL + a] = ((y1 + y2) * 0.5f) * stride_f;\n\
             out_data[2u * TOTAL + a] = (x2 - x1) * stride_f;\n\
             out_data[3u * TOTAL + a] = (y2 - y1) * stride_f;\n\
             for (uint c = 0u; c < {num_classes}u; ++c) {{\n\
                 float lv = read_fsv16(cp, plane, pix, c);\n\
                 out_data[(4u + c) * TOTAL + a] = 1.0f / (1.0f + exp(-lv));\n\
             }}\n\
             for (uint k = 0u; k < {kpt_ch}u; ++k) {{\n\
                 float kv = read_fsv16(kp, plane, pix, k);\n\
                 float grid = ((k & 1u) == 0u) ? (float)x : (float)y;\n\
                 out_data[(4u + {num_classes}u + k) * TOTAL + a] = (kv * 2.0f + grid) * stride_f;\n\
             }}\n\
         }}"
    );
    0
}

fn emit_yolo26_score_max(
    out: &mut String,
    target: &TargetSpec,
    entry: &str,
    num_classes: usize,
    h0: usize,
    w0: usize,
    dtype: VisionDType,
) -> usize {
    let n0 = h0 * w0;
    let n1 = (h0 / 2) * (w0 / 2);
    let n2 = (h0 / 4) * (w0 / 4);
    let total = n0 + n1 + n2;
    let need_f16 = dtype == VisionDType::F16;
    let s_ty = if need_f16 { "half" } else { "float" };
    emit_preamble(out, target, entry, need_f16);

    let _ = writeln!(
        out,
        "__attribute__((reqd_work_group_size(64, 1, 1)))\n\
         kernel void {entry}(\n\
             global const {s_ty}* restrict c0,\n\
             global const {s_ty}* restrict c1,\n\
             global const {s_ty}* restrict c2,\n\
             global float* restrict max_scores\n\
         ) {{\n\
             const uint N0 = {n0}u, N1 = {n1}u, TOTAL = {total}u;\n\
             uint a = get_global_id(0);\n\
             if (a >= TOTAL) return;\n\
             global const {s_ty}* cp;\n\
             uint pix, plane;\n\
             if (a < N0) {{ cp = c0; pix = a; plane = N0 * 16u; }}\n\
             else if (a < N0 + N1) {{ cp = c1; pix = a - N0; plane = N1 * 16u; }}\n\
             else {{ cp = c2; pix = a - (N0 + N1); plane = {n2}u * 16u; }}\n\
             float mx = 0.0f;\n\
             for (uint c = 0u; c < {num_classes}u; ++c) {{\n\
                 float lv = (float)cp[(c >> 4u) * plane + pix * 16u + (c & 15u)];\n\
                 float p = 1.0f / (1.0f + exp(-lv));\n\
                 mx = fmax(mx, p);\n\
             }}\n\
             max_scores[a] = mx;\n\
         }}"
    );
    0
}

#[expect(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    reason = "emits exact 3-pass 10-bit IEEE-754 radix threshold + 512-elem bitonic sort two-stage TopK-300 kernel"
)]
fn emit_yolo26_topk300_gather(
    out: &mut String,
    target: &TargetSpec,
    entry: &str,
    num_classes: usize,
    num_kpts: usize,
    top_k: usize,
    h0: usize,
    w0: usize,
    dtype: VisionDType,
) -> usize {
    let n0 = h0 * w0;
    let h1 = h0 / 2;
    let w1 = w0 / 2;
    let n1 = h1 * w1;
    let h2 = h0 / 4;
    let w2 = w0 / 4;
    let n2 = h2 * w2;
    let total = n0 + n1 + n2;
    let kpt_ch = num_kpts * 2;
    let out_cols = 6 + kpt_ch;
    let n2_scores = top_k * num_classes;
    let need_f16 = dtype == VisionDType::F16;
    let s_ty = if need_f16 { "half" } else { "float" };
    emit_preamble(out, target, entry, need_f16);

    // Helper macro inside OpenCL-C for exact 3-pass 10-bit IEEE-754 radix TopK + 512-elem bitonic sort.
    // All sigmoid probabilities are in [0, 1] => float bits live strictly in bits [29:0].
    let _ = writeln!(
        out,
        "static inline float read_fsv16_k(global const {s_ty}* p, uint plane, uint pix, uint ch) {{\n\
             return (float)p[(ch >> 4u) * plane + pix * 16u + (ch & 15u)];\n\
         }}\n\
         \n\
         static void radix_topk_sort(\n\
             global const float* scores,\n\
             uint n,\n\
             uint k,\n\
             local uint* hist,\n\
             local uint* top_keys,\n\
             local uint* top_idxs,\n\
             local uint* shared_state,\n\
             local uint* sg_sums\n\
         ) {{\n\
             uint tid = get_local_id(0);\n\
             uint sg_id = get_sub_group_id();\n\
             uint sg_lid = get_sub_group_local_id();\n\
             uint prefix = 0u;\n\
             uint rem = k;\n\
             for (uint pass = 0u; pass < 3u; ++pass) {{\n\
                 uint shift = (2u - pass) * 10u;\n\
                 uint mask_hi = (pass == 0u) ? 0u : (~((1u << (shift + 10u)) - 1u));\n\
                 for (uint b = tid; b < 1024u; b += 256u) hist[b] = 0u;\n\
                 barrier(CLK_LOCAL_MEM_FENCE);\n\
                 for (uint i = tid; i < n; i += 256u) {{\n\
                     uint bits = as_uint(scores[i]);\n\
                     if (pass == 0u || ((bits & mask_hi) == prefix)) {{\n\
                         uint bin = (bits >> shift) & 1023u;\n\
                         atomic_inc(&hist[bin]);\n\
                     }}\n\
                 }}\n\
                 barrier(CLK_LOCAL_MEM_FENCE);\n\
                 uint rev = 255u - tid;\n\
                 uint b0 = rev * 4u + 3u;\n\
                 uint c0 = hist[b0], c1 = hist[b0 - 1u], c2 = hist[b0 - 2u], c3 = hist[b0 - 3u];\n\
                 uint my_sum = c0 + c1 + c2 + c3;\n\
                 uint sg_excl = sub_group_scan_exclusive_add(my_sum);\n\
                 uint sg_tot = sub_group_broadcast(sg_excl + my_sum, 15u);\n\
                 if (sg_lid == 0u) sg_sums[sg_id] = sg_tot;\n\
                 barrier(CLK_LOCAL_MEM_FENCE);\n\
                 if (sg_id == 0u) {{\n\
                     uint v = sg_sums[sg_lid];\n\
                     sg_sums[sg_lid] = sub_group_scan_exclusive_add(v);\n\
                 }}\n\
                 barrier(CLK_LOCAL_MEM_FENCE);\n\
                 uint base_acc = sg_sums[sg_id] + sg_excl;\n\
                 if (base_acc < rem && base_acc + my_sum >= rem) {{\n\
                     uint acc = base_acc;\n\
                     uint chosen = b0;\n\
                     if (acc + c0 >= rem) {{ chosen = b0; }}\n\
                     else if ((acc += c0) + c1 >= rem) {{ chosen = b0 - 1u; }}\n\
                     else if ((acc += c1) + c2 >= rem) {{ chosen = b0 - 2u; }}\n\
                     else {{ acc += c2; chosen = b0 - 3u; }}\n\
                     shared_state[0] = acc;\n\
                     shared_state[1] = chosen;\n\
                 }}\n\
                 barrier(CLK_LOCAL_MEM_FENCE);\n\
                 rem -= shared_state[0];\n\
                 prefix |= (shared_state[1] << shift);\n\
                 barrier(CLK_LOCAL_MEM_FENCE);\n\
             }}\n\
             uint thresh = prefix;\n\
             if (tid == 0u) shared_state[2] = 0u;\n\
             for (uint i = tid; i < 512u; i += 256u) {{\n\
                 top_keys[i] = 0u;\n\
                 top_idxs[i] = 0xffffffffu;\n\
             }}\n\
             barrier(CLK_LOCAL_MEM_FENCE);\n\
             uint chunk = (n + 255u) >> 8u;\n\
             uint lo = tid * chunk;\n\
             uint hi = min(lo + chunk, n);\n\
             uint my_eq = 0u;\n\
             for (uint i = lo; i < hi; ++i) {{\n\
                 uint bits = as_uint(scores[i]);\n\
                 if (bits > thresh) {{\n\
                     uint pos = atomic_inc(&shared_state[2]);\n\
                     if (pos < k) {{ top_keys[pos] = bits; top_idxs[pos] = i; }}\n\
                 }} else if (bits == thresh) {{\n\
                     ++my_eq;\n\
                 }}\n\
             }}\n\
             barrier(CLK_LOCAL_MEM_FENCE);\n\
             uint gt_count = shared_state[2];\n\
             if (gt_count < k) {{\n\
                 uint eq_sg_excl = sub_group_scan_exclusive_add(my_eq);\n\
                 uint eq_sg_tot = sub_group_broadcast(eq_sg_excl + my_eq, 15u);\n\
                 if (sg_lid == 0u) sg_sums[sg_id] = eq_sg_tot;\n\
                 barrier(CLK_LOCAL_MEM_FENCE);\n\
                 if (sg_id == 0u) {{\n\
                     uint v = sg_sums[sg_lid];\n\
                     sg_sums[sg_lid] = sub_group_scan_exclusive_add(v);\n\
                 }}\n\
                 barrier(CLK_LOCAL_MEM_FENCE);\n\
                 uint dst = gt_count + sg_sums[sg_id] + eq_sg_excl;\n\
                 if (dst < k && my_eq > 0u) {{\n\
                     for (uint i = lo; i < hi && dst < k; ++i) {{\n\
                         if (as_uint(scores[i]) == thresh) {{\n\
                             top_keys[dst] = thresh;\n\
                             top_idxs[dst] = i;\n\
                             ++dst;\n\
                         }}\n\
                     }}\n\
                 }}\n\
             }}\n\
             barrier(CLK_LOCAL_MEM_FENCE);\n\
             // 512-element parallel bitonic sort descending by (key, -idx)\n\
             for (uint size = 2u; size <= 512u; size <<= 1u) {{\n\
                 for (uint stride = size >> 1u; stride > 0u; stride >>= 1u) {{\n\
                     uint idx = tid;\n\
                     uint pos = 2u * idx - (idx & (stride - 1u));\n\
                     uint partner = pos ^ stride;\n\
                     bool dir = ((pos & size) == 0u);\n\
                     uint ka = top_keys[pos], kb = top_keys[partner];\n\
                     uint ia = top_idxs[pos], ib = top_idxs[partner];\n\
                     bool a_before_b = (ka > kb) || (ka == kb && ia < ib);\n\
                     if ((dir && !a_before_b) || (!dir && a_before_b)) {{\n\
                         top_keys[pos] = kb; top_idxs[pos] = ib;\n\
                         top_keys[partner] = ka; top_idxs[partner] = ia;\n\
                     }}\n\
                     barrier(CLK_LOCAL_MEM_FENCE);\n\
                 }}\n\
             }}\n\
         }}\n\
         \n\
         __attribute__((intel_reqd_sub_group_size(16)))\n\
         __attribute__((reqd_work_group_size(256, 1, 1)))\n\
         kernel void {entry}(\n\
             global const {s_ty}* restrict b0,\n\
             global const {s_ty}* restrict c0,\n\
             global const {s_ty}* restrict k0,\n\
             global const {s_ty}* restrict b1,\n\
             global const {s_ty}* restrict c1,\n\
             global const {s_ty}* restrict k1,\n\
             global const {s_ty}* restrict b2,\n\
             global const {s_ty}* restrict c2,\n\
             global const {s_ty}* restrict k2,\n\
             global const float* restrict max_scores,\n\
             global float* restrict scratch_scores2,\n\
             global float* restrict out_data\n\
         ) {{\n\
             const uint N0 = {n0}u, N1 = {n1}u, TOTAL = {total}u;\n\
             const uint TOPK = {top_k}u, NUM_CLS = {num_classes}u;\n\
             local uint hist[1024];\n\
             local uint top_keys[512];\n\
             local uint top_idxs[512];\n\
             local uint stage1_anc[512];\n\
             local uint shared_state[4];\n\
             local uint sg_sums[16];\n\
             uint tid = get_local_id(0);\n\
             // Stage 1: TopK anchors from max_scores[0..TOTAL]\n\
             radix_topk_sort(max_scores, TOTAL, TOPK, hist, top_keys, top_idxs, shared_state, sg_sums);\n\
             for (uint i = tid; i < TOPK; i += 256u) stage1_anc[i] = top_idxs[i];\n\
             barrier(CLK_LOCAL_MEM_FENCE);\n\
             // Expand TOPK x NUM_CLS sigmoid scores into scratch_scores2\n\
             for (uint idx = tid; idx < {n2_scores}u; idx += 256u) {{\n\
                 uint r = idx / NUM_CLS;\n\
                 uint c = idx - r * NUM_CLS;\n\
                 uint a = stage1_anc[r];\n\
                 global const {s_ty}* cp;\n\
                 uint pix, plane;\n\
                 if (a < N0) {{ cp = c0; pix = a; plane = N0 * 16u; }}\n\
                 else if (a < N0 + N1) {{ cp = c1; pix = a - N0; plane = N1 * 16u; }}\n\
                 else {{ cp = c2; pix = a - (N0 + N1); plane = {n2}u * 16u; }}\n\
                 float lv = read_fsv16_k(cp, plane, pix, c);\n\
                 scratch_scores2[idx] = 1.0f / (1.0f + exp(-lv));\n\
             }}\n\
             barrier(CLK_GLOBAL_MEM_FENCE);\n\
             // Stage 2: TopK (anchor, class) pairs from scratch_scores2[0..TOPK*NUM_CLS]\n\
             radix_topk_sort(scratch_scores2, {n2_scores}u, TOPK, hist, top_keys, top_idxs, shared_state, sg_sums);\n\
             // Decode winning boxes (xyxy), scores, class IDs, and keypoints into [TOPK, {out_cols}]\n\
             for (uint m = tid; m < TOPK; m += 256u) {{\n\
                 float score = as_float(top_keys[m]);\n\
                 uint flat = top_idxs[m];\n\
                 uint r = flat / NUM_CLS;\n\
                 uint cls_id = flat - r * NUM_CLS;\n\
                 uint a = stage1_anc[r];\n\
                 global const {s_ty}* bp;\n\
                 global const {s_ty}* kp;\n\
                 uint pix, w_s, plane;\n\
                 float stride_f;\n\
                 if (a < N0) {{\n\
                     bp = b0; kp = k0; pix = a; w_s = {w0}u; plane = N0 * 16u; stride_f = 8.0f;\n\
                 }} else if (a < N0 + N1) {{\n\
                     bp = b1; kp = k1; pix = a - N0; w_s = {w1}u; plane = N1 * 16u; stride_f = 16.0f;\n\
                 }} else {{\n\
                     bp = b2; kp = k2; pix = a - (N0 + N1); w_s = {w2}u; plane = {n2}u * 16u; stride_f = 32.0f;\n\
                 }}\n\
                 uint y = pix / w_s;\n\
                 uint x = pix - y * w_s;\n\
                 float ax = (float)x + 0.5f;\n\
                 float ay = (float)y + 0.5f;\n\
                 uint ob = m * {out_cols}u;\n\
                 out_data[ob + 0u] = (ax - read_fsv16_k(bp, plane, pix, 0u)) * stride_f;\n\
                 out_data[ob + 1u] = (ay - read_fsv16_k(bp, plane, pix, 1u)) * stride_f;\n\
                 out_data[ob + 2u] = (ax + read_fsv16_k(bp, plane, pix, 2u)) * stride_f;\n\
                 out_data[ob + 3u] = (ay + read_fsv16_k(bp, plane, pix, 3u)) * stride_f;\n\
                 out_data[ob + 4u] = score;\n\
                 out_data[ob + 5u] = (float)cls_id;\n\
                 for (uint k = 0u; k < {kpt_ch}u; ++k) {{\n\
                     float kv = read_fsv16_k(kp, plane, pix, k);\n\
                     float anchor = ((k & 1u) == 0u) ? ax : ay;\n\
                     out_data[ob + 6u + k] = (kv + anchor) * stride_f;\n\
                 }}\n\
             }}\n\
         }}"
    );
    (1024 + 512 * 3 + 4) * 4
}

#[expect(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    clippy::similar_names,
    reason = "emits Gen12.2 hardware dp4a INT8 Conv2D kernel with block_read8/4 and zero register spills"
)]
fn emit_conv2d_dp4a_int8(
    out: &mut String,
    target: &TargetSpec,
    entry: &str,
    in_ch: usize,
    out_ch: usize,
    in_h: usize,
    in_w: usize,
    kernel_size: usize,
    stride: usize,
    pad: usize,
    activation: L0Activation,
) -> usize {
    let in_c64 = in_ch.div_ceil(64);
    let out_c16 = out_ch.div_ceil(16);
    let out_h = (in_h + 2 * pad - kernel_size) / stride + 1;
    let out_w = (in_w + 2 * pad - kernel_size) / stride + 1;
    let (sg_y, ow_blk, oc_blk_c16) = dp4a_conv_tile(out_h, out_w, out_c16, kernel_size);
    let rw = ow_blk as usize;
    let oc_b = oc_blk_c16 as usize;
    let k16_per_blk = if in_c64 == 1 { in_ch.div_ceil(4) } else { 16 };
    let k4_groups = k16_per_blk.div_ceil(4);

    emit_preamble(out, target, entry, true);

    let _ = writeln!(
        out,
        "__attribute__((intel_reqd_sub_group_size(16)))\n\
         __attribute__((reqd_work_group_size(16, {sg_y}, 1)))\n\
         kernel void {entry}(\n\
             global const uint* restrict in_i8x4,\n\
             global const uint* restrict w_i8x4,\n\
             global const float* restrict scale_out,\n\
             global const float* restrict b_data,\n\
             global ushort* restrict out_u16\n\
         ) {{\n\
             const uint IN_C64 = {in_c64}u;\n\
             const uint IN_H = {in_h}u;\n\
             const uint IN_W = {in_w}u;\n\
             const uint IN_ROW = {}u;\n\
             const uint IN_PLANE = {}u;\n\
             const uint OUT_H = {out_h}u;\n\
             const uint OUT_W = {out_w}u;\n\
             const uint OUT_ROW = {}u;\n\
             const uint OUT_PLANE = {}u;\n\
             uint lane = get_local_id(0);\n\
             uint ox0 = get_group_id(0) * {ow_blk}u;\n\
             uint oy = get_group_id(1) * {sg_y}u + get_local_id(1);\n\
             uint oc16 = get_group_id(2) * {oc_blk_c16}u;\n\
             if (oy >= OUT_H || ox0 >= OUT_W) return;",
        in_w * 16,
        in_h * in_w * 16,
        out_w * 16,
        out_h * out_w * 16,
    );

    for ob in 0..oc_b {
        for p in 0..rw {
            let _ = writeln!(out, "    int a_{ob}_{p} = 0;");
        }
    }

    if kernel_size == 1 {
        let _ = writeln!(
            out,
            "    uint in_xy = (oy * {stride}u) * IN_ROW + (ox0 * {stride}u) * 16u;\n\
             uint w_stride = IN_C64 * 256u;"
        );
        for ob in 0..oc_b {
            let _ = writeln!(out, "    uint w_off_{ob} = (oc16 + {ob}u) * w_stride;");
        }
        let _ = writeln!(out, "    for (uint ic64 = 0u; ic64 < IN_C64; ++ic64) {{");
        if stride == 1 && (rw == 8 || rw == 4) {
            let _ = writeln!(
                out,
                "        uint{rw} xv = intel_sub_group_block_read{rw}(in_i8x4 + ic64 * IN_PLANE + in_xy);"
            );
            for p in 0..rw {
                let _ = writeln!(out, "        uint r_{p} = xv.s{p};");
            }
        } else {
            for p in 0..rw {
                let _ = writeln!(
                    out,
                    "        uint r_{p} = intel_sub_group_block_read(in_i8x4 + ic64 * IN_PLANE + in_xy + {}u);",
                    p * stride * 16
                );
            }
        }
        let _ = writeln!(
            out,
            "        for (uint k4 = 0u; k4 < {k4_groups}u; ++k4) {{"
        );
        let _ = writeln!(out, "            uint k0 = k4 * 4u;");
        for ob in 0..oc_b {
            let _ = writeln!(
                out,
                "            uint4 wv_{ob} = intel_sub_group_block_read4(w_i8x4 + w_off_{ob} + k4 * 64u);"
            );
        }
        for (sub, comp) in ["x", "y", "z", "w"].iter().enumerate() {
            for p in 0..rw {
                let _ = writeln!(
                    out,
                    "            {{ uint sv = sub_group_broadcast(r_{p}, k0 + {sub}u);"
                );
                for ob in 0..oc_b {
                    let _ = writeln!(
                        out,
                        "                a_{ob}_{p} += dot_4x8packed_ss_int(sv, wv_{ob}.{comp});"
                    );
                }
                let _ = writeln!(out, "            }}");
            }
        }
        let _ = writeln!(out, "        }}");
        for ob in 0..oc_b {
            let _ = writeln!(out, "        w_off_{ob} += 256u;");
        }
        let _ = writeln!(out, "    }}");
    } else {
        let patch_w = (rw - 1) * stride + 3;
        let fast_s1 = stride == 1 && pad == 1 && (rw == 8 || rw == 4);
        let fast_s2 = stride == 2 && pad == 1 && in_w == out_w * 2 && (rw == 8 || rw == 4);
        let _ = writeln!(out, "    uint w_stride = IN_C64 * 9u * 256u;");
        for ob in 0..oc_b {
            let _ = writeln!(out, "    uint w_off_{ob} = (oc16 + {ob}u) * w_stride;");
        }
        if fast_s1 {
            let _ = writeln!(
                out,
                "    bool has_left = (ox0 > 0u);\n\
                 bool has_right = (ox0 + {ow_blk}u < IN_W);"
            );
        } else if fast_s2 {
            let _ = writeln!(
                out,
                "    uint ix0 = ox0 * 2u;\n\
                 bool has_left = (ix0 > 0u);"
            );
        } else {
            let _ = writeln!(out, "    int ix0 = (int)(ox0 * {stride}u) - {pad};");
            for px in 0..patch_w {
                let _ = writeln!(
                    out,
                    "    int ix_{px} = ix0 + {px};\n\
                     bool xok_{px} = (ix_{px} >= 0 && ix_{px} < (int)IN_W);\n\
                     uint xoff_{px} = xok_{px} ? (uint)ix_{px} * 16u : 0u;"
                );
            }
        }
        let _ = writeln!(
            out,
            "    for (uint ic64 = 0u; ic64 < IN_C64; ++ic64) {{\n\
                 uint plane = ic64 * IN_PLANE;\n\
                 for (uint ky = 0u; ky < 3u; ++ky) {{\n\
                     int iy = (int)(oy * {stride}u + ky) - {pad};\n\
                     if (iy >= 0 && iy < (int)IN_H) {{"
        );
        if fast_s1 {
            let _ = writeln!(
                out,
                "                uint row = plane + (uint)iy * IN_ROW + ox0 * 16u;\n\
                 uint{rw} mid = intel_sub_group_block_read{rw}(in_i8x4 + row);\n\
                 uint r_0 = has_left ? intel_sub_group_block_read(in_i8x4 + row - 16u) : 0u;"
            );
            for p in 0..rw {
                let idx = p + 1;
                let _ = writeln!(out, "                uint r_{idx} = mid.s{p};");
            }
            let hi_idx = rw + 1;
            let _ = writeln!(
                out,
                "                uint r_{hi_idx} = has_right ? intel_sub_group_block_read(in_i8x4 + row + {}u) : 0u;",
                rw * 16
            );
        } else if fast_s2 {
            let _ = writeln!(
                out,
                "                uint row = plane + (uint)iy * IN_ROW + ix0 * 16u;\n\
                 uint r_0 = has_left ? intel_sub_group_block_read(in_i8x4 + row - 16u) : 0u;\n\
                 uint8 m0 = intel_sub_group_block_read8(in_i8x4 + row);"
            );
            for p in 0..8 {
                let idx = p + 1;
                let _ = writeln!(out, "                uint r_{idx} = m0.s{p};");
            }
            if rw == 8 {
                let _ = writeln!(
                    out,
                    "                uint8 m1 = intel_sub_group_block_read8(in_i8x4 + row + 128u);"
                );
                for p in 0..8 {
                    let idx = p + 9;
                    let _ = writeln!(out, "                uint r_{idx} = m1.s{p};");
                }
            }
        } else {
            let _ = writeln!(out, "                uint row = plane + (uint)iy * IN_ROW;");
            for px in 0..patch_w {
                let _ = writeln!(
                    out,
                    "                uint r_{px} = xok_{px} ? intel_sub_group_block_read(in_i8x4 + row + xoff_{px}) : 0u;"
                );
            }
        }
        for ob in 0..oc_b {
            let _ = writeln!(
                out,
                "                uint wk_{ob} = w_off_{ob} + ky * (3u * 256u);"
            );
        }
        for kx in 0..3 {
            let kx_w = kx * 256;
            let _ = writeln!(
                out,
                "                for (uint k4 = 0u; k4 < {k4_groups}u; ++k4) {{\n\
                     uint k0 = k4 * 4u;"
            );
            for ob in 0..oc_b {
                let _ = writeln!(
                    out,
                    "                    uint4 wv_{ob} = intel_sub_group_block_read4(w_i8x4 + wk_{ob} + {kx_w}u + k4 * 64u);"
                );
            }
            for (sub, comp) in ["x", "y", "z", "w"].iter().enumerate() {
                for p in 0..rw {
                    let px = p * stride + kx;
                    let _ = writeln!(
                        out,
                        "                    {{ uint sv = sub_group_broadcast(r_{px}, k0 + {sub}u);"
                    );
                    for ob in 0..oc_b {
                        let _ = writeln!(
                            out,
                            "                        a_{ob}_{p} += dot_4x8packed_ss_int(sv, wv_{ob}.{comp});"
                        );
                    }
                    let _ = writeln!(out, "                    }}");
                }
            }
            let _ = writeln!(out, "                }}");
        }
        let _ = writeln!(out, "            }}\n        }}");
        for ob in 0..oc_b {
            let _ = writeln!(out, "        w_off_{ob} += 9u * 256u;");
        }
        let _ = writeln!(out, "    }}");
    }

    let _ = writeln!(out, "    uint out_xy = oy * OUT_ROW + ox0 * 16u;");
    for ob in 0..oc_b {
        let _ = writeln!(
            out,
            "    {{ float sw = scale_out[(oc16 + {ob}u) * 16u + lane];\n\
             float bv = b_data[(oc16 + {ob}u) * 16u + lane];\n\
             uint o_off = (oc16 + {ob}u) * OUT_PLANE + out_xy;"
        );
        for p in 0..rw {
            let _ = writeln!(out, "        float f_{p} = fma((float)a_{ob}_{p}, sw, bv);");
            let act_s = emit_act_expr(&format!("f_{p}"), activation);
            let _ = writeln!(out, "        f_{p} = {act_s};");
        }
        if rw == 8 || rw == 4 {
            let comps: Vec<String> = (0..rw).map(|p| format!("(half)f_{p}")).collect();
            let _ = writeln!(
                out,
                "        intel_sub_group_block_write_us{rw}(out_u16 + o_off, as_ushort{rw}((half{rw})({})));",
                comps.join(", ")
            );
        } else {
            let _ = writeln!(
                out,
                "        intel_sub_group_block_write_us(out_u16 + o_off, as_ushort((half)f_0));"
            );
        }
        let _ = writeln!(out, "    }}");
    }
    let _ = writeln!(out, "}}");
    0
}

#[expect(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    clippy::similar_names,
    reason = "emits fused u8 BGR bilinear letterbox resize + stem Conv3x3/Conv6x6 kernel targeting fsv16 or dp4a_u8"
)]
fn emit_bgr_letterbox_stem(
    out: &mut String,
    target: &TargetSpec,
    entry: &str,
    src_h: usize,
    src_w: usize,
    dst_h: usize,
    dst_w: usize,
    out_ch: usize,
    kernel_size: usize,
    stride: usize,
    pad: usize,
    pad_value: u8,
    activation: L0Activation,
    dtype: VisionDType,
    out_dp4a_u8: bool,
) -> usize {
    let out_h = (dst_h + 2 * pad - kernel_size) / stride + 1;
    let out_w = (dst_w + 2 * pad - kernel_size) / stride + 1;
    let out_c16 = out_ch.div_ceil(16);
    let sg_y = if out_h >= 4 { 4 } else { out_h as u32 };
    let ow_blk = bgr_stem_ow_blk(out_w, kernel_size);
    let oc_blk_c16 = if out_c16 >= 2 && out_c16.is_multiple_of(2) {
        2usize
    } else {
        1usize
    };
    let rw = ow_blk as usize;
    let patch_w = (rw - 1) * stride + kernel_size;
    let scale = (dst_w as f64 / src_w as f64).min(dst_h as f64 / src_h as f64);
    #[expect(
        clippy::cast_sign_loss,
        reason = "src_w/src_h/scale are strictly positive"
    )]
    let lb_w = ((src_w as f64 * scale).round() as usize).clamp(1, dst_w);
    #[expect(
        clippy::cast_sign_loss,
        reason = "src_w/src_h/scale are strictly positive"
    )]
    let lb_h = ((src_h as f64 * scale).round() as usize).clamp(1, dst_h);
    let inv_sx = (src_w as f64 / lb_w as f64) as f32;
    let inv_sy = (src_h as f64 / lb_h as f64) as f32;
    let pad_f = f32::from(pad_value) / 255.0_f32;

    let need_f16 = !out_dp4a_u8 && dtype == VisionDType::F16;
    let w_ty = if need_f16 { "half" } else { "float" };
    emit_preamble(out, target, entry, need_f16);

    let out_args = if out_dp4a_u8 {
        "    global const float* restrict inv_scale_out,\n    global uint* restrict out_u8x4\n"
    } else if need_f16 {
        "    global ushort* restrict out_blk\n"
    } else {
        "    global uint* restrict out_blk\n"
    };

    let _ = writeln!(
        out,
        "__attribute__((intel_reqd_sub_group_size(16)))\n\
         __attribute__((reqd_work_group_size(16, {sg_y}, 1)))\n\
         kernel void {entry}(\n\
             global const uchar* restrict src_bgr,\n\
             global const {w_ty}* restrict w_blk,\n\
             global const {w_ty}* restrict b_data,\n\
         {out_args}\
         ) {{\n\
             const uint SRC_H = {src_h}u;\n\
             const uint SRC_W = {src_w}u;\n\
             const uint DST_H = {dst_h}u;\n\
             const uint DST_W = {dst_w}u;\n\
             const uint LB_H = {lb_h}u;\n\
             const uint LB_W = {lb_w}u;\n\
             const uint OUT_CH = {out_ch}u;\n\
             const uint OUT_H = {out_h}u;\n\
             const uint OUT_W = {out_w}u;\n\
             const uint OUT_ROW = {}u;\n\
             const uint OUT_PLANE = {}u;\n\
             const float INV_SX = {inv_sx:.9e}f;\n\
             const float INV_SY = {inv_sy:.9e}f;\n\
             const float PAD_F = {pad_f:.9e}f;\n\
             const float INV255 = 3.921568627e-3f;\n\
             uint lane = get_local_id(0);\n\
             uint ox0 = get_group_id(0) * {ow_blk}u;\n\
             uint oy = get_group_id(1) * {sg_y}u + get_local_id(1);\n\
             uint oc16 = get_group_id(2) * {oc_blk_c16}u;\n\
             if (oy >= OUT_H || ox0 >= OUT_W) return;",
        out_w * 16,
        out_h * out_w * 16,
    );
    for ob in 0..oc_blk_c16 {
        let _ = writeln!(
            out,
            "    float bv_{ob} = (float)b_data[(oc16 + {ob}u) * 16u + lane];"
        );
        for p in 0..rw {
            let _ = writeln!(out, "    float a_{ob}_{p} = bv_{ob};");
        }
    }
    let kk = kernel_size * kernel_size;
    let _ = writeln!(out, "    int ix0 = (int)(ox0 * {stride}u) - {pad};");
    for ob in 0..oc_blk_c16 {
        let _ = writeln!(
            out,
            "    uint w_base_{ob} = (oc16 + {ob}u) * ({kk}u * 256u) + lane;"
        );
    }
    let _ = writeln!(
        out,
        "    for (uint ky = 0u; ky < {kernel_size}u; ++ky) {{\n\
             int iy = (int)(oy * {stride}u + ky) - {pad};\n\
             if (iy < 0 || iy >= (int)DST_H) continue;\n\
             bool y_in_lb = ((uint)iy < LB_H);\n\
             float fy = clamp(((float)iy + 0.5f) * INV_SY - 0.5f, 0.0f, (float)(SRC_H - 1u));\n\
             uint y0 = (uint)fy;\n\
             uint y1 = min(y0 + 1u, SRC_H - 1u);\n\
             float wy = fy - (float)y0;\n\
             float iwy = 1.0f - wy;\n\
             uint row0 = y0 * SRC_W * 3u;\n\
             uint row1 = y1 * SRC_W * 3u;"
    );

    for px in 0..patch_w {
        let _ = writeln!(
            out,
            "        float r_{px} = 0.0f, g_{px} = 0.0f, b_{px} = 0.0f;\n\
             {{ int ix = ix0 + {px};\n\
               if (ix >= 0 && ix < (int)DST_W) {{\n\
                   if (y_in_lb && (uint)ix < LB_W) {{\n\
                       float fx = clamp(((float)ix + 0.5f) * INV_SX - 0.5f, 0.0f, (float)(SRC_W - 1u));\n\
                       uint x0 = (uint)fx;\n\
                       uint x1 = min(x0 + 1u, SRC_W - 1u);\n\
                       float wx = fx - (float)x0;\n\
                       float iwx = 1.0f - wx;\n\
                       uint o00 = row0 + x0 * 3u; uint o01 = row0 + x1 * 3u;\n\
                       uint o10 = row1 + x0 * 3u; uint o11 = row1 + x1 * 3u;\n\
                       float w00 = iwy * iwx; float w01 = iwy * wx;\n\
                       float w10 = wy * iwx;  float w11 = wy * wx;\n\
                       b_{px} = (w00 * (float)src_bgr[o00] + w01 * (float)src_bgr[o01] + w10 * (float)src_bgr[o10] + w11 * (float)src_bgr[o11]) * INV255;\n\
                       g_{px} = (w00 * (float)src_bgr[o00 + 1u] + w01 * (float)src_bgr[o01 + 1u] + w10 * (float)src_bgr[o10 + 1u] + w11 * (float)src_bgr[o11 + 1u]) * INV255;\n\
                       r_{px} = (w00 * (float)src_bgr[o00 + 2u] + w01 * (float)src_bgr[o01 + 2u] + w10 * (float)src_bgr[o10 + 2u] + w11 * (float)src_bgr[o11 + 2u]) * INV255;\n\
                   }} else {{\n\
                       r_{px} = PAD_F; g_{px} = PAD_F; b_{px} = PAD_F;\n\
                   }}\n\
               }}\n\
             }}"
        );
    }

    for ob in 0..oc_blk_c16 {
        let _ = writeln!(
            out,
            "        uint wk_row_{ob} = w_base_{ob} + ky * ({kernel_size}u * 256u);"
        );
    }
    for kx in 0..kernel_size {
        let kx_off = kx * 256;
        for ob in 0..oc_blk_c16 {
            let _ = writeln!(
                out,
                "        {{ float wr = (float)w_blk[wk_row_{ob} + {kx_off}u + 0u];\n\
                   float wg = (float)w_blk[wk_row_{ob} + {kx_off}u + 16u];\n\
                   float wb = (float)w_blk[wk_row_{ob} + {kx_off}u + 32u];"
            );
            for p in 0..rw {
                let px = p * stride + kx;
                let _ = writeln!(
                    out,
                    "            a_{ob}_{p} = fma(r_{px}, wr, fma(g_{px}, wg, fma(b_{px}, wb, a_{ob}_{p})));"
                );
            }
            let _ = writeln!(out, "        }}");
        }
    }
    let _ = writeln!(out, "    }}");

    for ob in 0..oc_blk_c16 {
        for p in 0..rw {
            let act_s = emit_act_expr(&format!("a_{ob}_{p}"), activation);
            let _ = writeln!(out, "    a_{ob}_{p} = {act_s};");
        }
    }

    if out_dp4a_u8 {
        let _ = writeln!(
            out,
            "    float inv_sc = inv_scale_out[0];\n\
             uint g = lane & 3u;\n\
             uint out_xy = oy * OUT_ROW + ox0 * 16u;"
        );
        for ob in 0..oc_blk_c16 {
            let _ = writeln!(
                out,
                "    {{ uint oc_b = oc16 + {ob}u;\n\
                   bool ch_valid = (oc_b * 16u + lane) < OUT_CH;\n\
                   uint dst_c_base = (oc_b >> 2u) * OUT_PLANE + out_xy + (oc_b & 3u) * 4u;"
            );
            for p in 0..rw {
                let p_off = p * 16;
                let _ = writeln!(
                    out,
                    "        {{ uint q = ch_valid ? (uint)clamp(rint(a_{ob}_{p} * inv_sc), 0.0f, 255.0f) : 0u;\n\
                       uint b0 = sub_group_shuffle(q, g * 4u + 0u);\n\
                       uint b1 = sub_group_shuffle(q, g * 4u + 1u);\n\
                       uint b2 = sub_group_shuffle(q, g * 4u + 2u);\n\
                       uint b3 = sub_group_shuffle(q, g * 4u + 3u);\n\
                       if (lane < 4u) {{\n\
                           out_u8x4[dst_c_base + {p_off}u + lane] = b0 | (b1 << 8u) | (b2 << 16u) | (b3 << 24u);\n\
                       }}\n\
                     }}"
                );
            }
            let _ = writeln!(out, "    }}");
        }
    } else {
        let _ = writeln!(out, "    uint out_xy = oy * OUT_ROW + ox0 * 16u;");
        for ob in 0..oc_blk_c16 {
            let _ = writeln!(
                out,
                "    {{ uint oc_b = oc16 + {ob}u;\n\
                   bool ch_valid = (oc_b * 16u + lane) < OUT_CH;\n\
                   uint o_off = oc_b * OUT_PLANE + out_xy;"
            );
            for p in 0..rw {
                let _ = writeln!(out, "        a_{ob}_{p} = ch_valid ? a_{ob}_{p} : 0.0f;");
            }
            if need_f16 {
                if rw == 4 || rw == 2 {
                    let comps: Vec<String> = (0..rw).map(|p| format!("(half)a_{ob}_{p}")).collect();
                    let _ = writeln!(
                        out,
                        "        intel_sub_group_block_write_us{rw}(out_blk + o_off, as_ushort{rw}((half{rw})({})));",
                        comps.join(", ")
                    );
                } else {
                    let _ = writeln!(
                        out,
                        "        intel_sub_group_block_write_us(out_blk + o_off, as_ushort((half)a_{ob}_0));"
                    );
                }
            } else if rw == 4 || rw == 2 {
                let comps: Vec<String> = (0..rw).map(|p| format!("a_{ob}_{p}")).collect();
                let _ = writeln!(
                    out,
                    "        intel_sub_group_block_write{rw}(out_blk + o_off, as_uint{rw}((float{rw})({})));",
                    comps.join(", ")
                );
            } else {
                let _ = writeln!(
                    out,
                    "        intel_sub_group_block_write(out_blk + o_off, as_uint(a_{ob}_0));"
                );
            }
            let _ = writeln!(out, "    }}");
        }
    }
    let _ = writeln!(out, "}}");
    0
}

#[expect(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    clippy::similar_names,
    reason = "emits fused u8 BayerRG8 3x3 demosaic + bilinear letterbox resize + stem Conv3x3/Conv6x6 kernel"
)]
fn emit_bayer_rg8_letterbox_stem(
    out: &mut String,
    target: &TargetSpec,
    entry: &str,
    src_h: usize,
    src_w: usize,
    dst_h: usize,
    dst_w: usize,
    out_ch: usize,
    kernel_size: usize,
    stride: usize,
    pad: usize,
    pad_value: u8,
    activation: L0Activation,
    dtype: VisionDType,
    out_dp4a_u8: bool,
) -> usize {
    let out_h = (dst_h + 2 * pad - kernel_size) / stride + 1;
    let out_w = (dst_w + 2 * pad - kernel_size) / stride + 1;
    let out_c16 = out_ch.div_ceil(16);
    let sg_y = if out_h >= 4 { 4 } else { out_h as u32 };
    let ow_blk = bgr_stem_ow_blk(out_w, kernel_size);
    let oc_blk_c16 = if out_c16 >= 2 && out_c16.is_multiple_of(2) {
        2usize
    } else {
        1usize
    };
    let rw = ow_blk as usize;
    let patch_w = (rw - 1) * stride + kernel_size;
    let scale = (dst_w as f64 / src_w as f64).min(dst_h as f64 / src_h as f64);
    #[expect(
        clippy::cast_sign_loss,
        reason = "src_w/src_h/scale are strictly positive"
    )]
    let lb_w = ((src_w as f64 * scale).round() as usize).clamp(1, dst_w);
    #[expect(
        clippy::cast_sign_loss,
        reason = "src_w/src_h/scale are strictly positive"
    )]
    let lb_h = ((src_h as f64 * scale).round() as usize).clamp(1, dst_h);
    let inv_sx = (src_w as f64 / lb_w as f64) as f32;
    let inv_sy = (src_h as f64 / lb_h as f64) as f32;
    let pad_f = f32::from(pad_value) / 255.0_f32;

    let need_f16 = !out_dp4a_u8 && dtype == VisionDType::F16;
    let w_ty = if need_f16 { "half" } else { "float" };
    emit_preamble(out, target, entry, need_f16);

    let out_args = if out_dp4a_u8 {
        "    global const float* restrict inv_scale_out,\n    global uint* restrict out_u8x4\n"
    } else if need_f16 {
        "    global ushort* restrict out_blk\n"
    } else {
        "    global uint* restrict out_blk\n"
    };

    let _ = writeln!(
        out,
        "static inline float3 demosaic_bayer_rg8_u8(\n\
             global const uchar* bayer,\n\
             uint x,\n\
             uint y,\n\
             uint w,\n\
             uint h\n\
         ) {{\n\
             uint cx = clamp(x, 1u, w - 2u);\n\
             uint cy = clamp(y, 1u, h - 2u);\n\
             uint row_m = (cy - 1u) * w;\n\
             uint row_0 = cy * w;\n\
             uint row_p = (cy + 1u) * w;\n\
             uint xm = cx - 1u;\n\
             uint xp = cx + 1u;\n\
             uint c = (uint)bayer[row_0 + cx];\n\
             uint py = cy & 1u;\n\
             uint px = cx & 1u;\n\
             uint r, g, b;\n\
             if (py == 0u) {{\n\
                 if (px == 0u) {{\n\
                     r = c;\n\
                     g = ((uint)bayer[row_m + cx] + (uint)bayer[row_p + cx] + (uint)bayer[row_0 + xm] + (uint)bayer[row_0 + xp] + 2u) >> 2u;\n\
                     b = ((uint)bayer[row_m + xm] + (uint)bayer[row_m + xp] + (uint)bayer[row_p + xm] + (uint)bayer[row_p + xp] + 2u) >> 2u;\n\
                 }} else {{\n\
                     r = ((uint)bayer[row_0 + xm] + (uint)bayer[row_0 + xp] + 1u) >> 1u;\n\
                     g = c;\n\
                     b = ((uint)bayer[row_m + cx] + (uint)bayer[row_p + cx] + 1u) >> 1u;\n\
                 }}\n\
             }} else {{\n\
                 if (px == 0u) {{\n\
                     r = ((uint)bayer[row_m + cx] + (uint)bayer[row_p + cx] + 1u) >> 1u;\n\
                     g = c;\n\
                     b = ((uint)bayer[row_0 + xm] + (uint)bayer[row_0 + xp] + 1u) >> 1u;\n\
                 }} else {{\n\
                     r = ((uint)bayer[row_m + xm] + (uint)bayer[row_m + xp] + (uint)bayer[row_p + xm] + (uint)bayer[row_p + xp] + 2u) >> 2u;\n\
                     g = ((uint)bayer[row_m + cx] + (uint)bayer[row_p + cx] + (uint)bayer[row_0 + xm] + (uint)bayer[row_0 + xp] + 2u) >> 2u;\n\
                     b = c;\n\
                 }}\n\
             }}\n\
             return (float3)((float)r, (float)g, (float)b);\n\
         }}\n\
         \n\
         __attribute__((intel_reqd_sub_group_size(16)))\n\
         __attribute__((reqd_work_group_size(16, {sg_y}, 1)))\n\
         kernel void {entry}(\n\
             global const uchar* restrict src_bayer,\n\
             global const {w_ty}* restrict w_blk,\n\
             global const {w_ty}* restrict b_data,\n\
         {out_args}\
         ) {{\n\
             const uint SRC_H = {src_h}u;\n\
             const uint SRC_W = {src_w}u;\n\
             const uint DST_H = {dst_h}u;\n\
             const uint DST_W = {dst_w}u;\n\
             const uint LB_H = {lb_h}u;\n\
             const uint LB_W = {lb_w}u;\n\
             const uint OUT_CH = {out_ch}u;\n\
             const uint OUT_H = {out_h}u;\n\
             const uint OUT_W = {out_w}u;\n\
             const uint OUT_ROW = {}u;\n\
             const uint OUT_PLANE = {}u;\n\
             const float INV_SX = {inv_sx:.9e}f;\n\
             const float INV_SY = {inv_sy:.9e}f;\n\
             const float PAD_F = {pad_f:.9e}f;\n\
             const float INV255 = 3.921568627e-3f;\n\
             uint lane = get_local_id(0);\n\
             uint ox0 = get_group_id(0) * {ow_blk}u;\n\
             uint oy = get_group_id(1) * {sg_y}u + get_local_id(1);\n\
             uint oc16 = get_group_id(2) * {oc_blk_c16}u;\n\
             if (oy >= OUT_H || ox0 >= OUT_W) return;",
        out_w * 16,
        out_h * out_w * 16,
    );
    for ob in 0..oc_blk_c16 {
        let _ = writeln!(
            out,
            "    float bv_{ob} = (float)b_data[(oc16 + {ob}u) * 16u + lane];"
        );
        for p in 0..rw {
            let _ = writeln!(out, "    float a_{ob}_{p} = bv_{ob};");
        }
    }
    let kk = kernel_size * kernel_size;
    let _ = writeln!(out, "    int ix0 = (int)(ox0 * {stride}u) - {pad};");
    for ob in 0..oc_blk_c16 {
        let _ = writeln!(
            out,
            "    uint w_base_{ob} = (oc16 + {ob}u) * ({kk}u * 256u) + lane;"
        );
    }
    let _ = writeln!(
        out,
        "    for (uint ky = 0u; ky < {kernel_size}u; ++ky) {{\n\
             int iy = (int)(oy * {stride}u + ky) - {pad};\n\
             if (iy < 0 || iy >= (int)DST_H) continue;\n\
             bool y_in_lb = ((uint)iy < LB_H);\n\
             float fy = clamp(((float)iy + 0.5f) * INV_SY - 0.5f, 0.0f, (float)(SRC_H - 1u));\n\
             uint y0 = (uint)fy;\n\
             uint y1 = min(y0 + 1u, SRC_H - 1u);\n\
             float wy = fy - (float)y0;\n\
             float iwy = 1.0f - wy;\n\
             float r_my = 0.0f, g_my = 0.0f, b_my = 0.0f;\n\
             if (lane < {patch_w}u) {{\n\
                 int ix = ix0 + (int)lane;\n\
                 if (ix >= 0 && ix < (int)DST_W) {{\n\
                     if (y_in_lb && (uint)ix < LB_W) {{\n\
                         float fx = clamp(((float)ix + 0.5f) * INV_SX - 0.5f, 0.0f, (float)(SRC_W - 1u));\n\
                         uint x0 = (uint)fx;\n\
                         uint x1 = min(x0 + 1u, SRC_W - 1u);\n\
                         float wx = fx - (float)x0;\n\
                         float iwx = 1.0f - wx;\n\
                         float3 c00, c01, c10, c11;\n\
                         if (x0 >= 1u && (x0 + 2u) < SRC_W && y0 >= 1u && (y0 + 2u) < SRC_H) {{\n\
                             uint rm = (y0 - 1u) * SRC_W + (x0 - 1u);\n\
                             uint r0 = y0 * SRC_W + (x0 - 1u);\n\
                             uint r1 = (y0 + 1u) * SRC_W + (x0 - 1u);\n\
                             uint rp = (y0 + 2u) * SRC_W + (x0 - 1u);\n\
                             uint a0 = src_bayer[rm], a1 = src_bayer[rm + 1u], a2 = src_bayer[rm + 2u], a3 = src_bayer[rm + 3u];\n\
                             uint b0 = src_bayer[r0], b1 = src_bayer[r0 + 1u], b2 = src_bayer[r0 + 2u], b3 = src_bayer[r0 + 3u];\n\
                             uint c0 = src_bayer[r1], c1 = src_bayer[r1 + 1u], c2 = src_bayer[r1 + 2u], c3 = src_bayer[r1 + 3u];\n\
                             uint d0 = src_bayer[rp], d1 = src_bayer[rp + 1u], d2 = src_bayer[rp + 2u], d3 = src_bayer[rp + 3u];\n\
                             uint par = ((y0 & 1u) << 1u) | (x0 & 1u);\n\
                             if (par == 0u) {{\n\
                                 c00 = (float3)((float)b1, (float)((a1 + c1 + b0 + b2 + 2u) >> 2u), (float)((a0 + a2 + c0 + c2 + 2u) >> 2u));\n\
                                 c01 = (float3)((float)((b1 + b3 + 1u) >> 1u), (float)b2, (float)((a2 + c2 + 1u) >> 1u));\n\
                                 c10 = (float3)((float)((b1 + d1 + 1u) >> 1u), (float)c1, (float)((c0 + c2 + 1u) >> 1u));\n\
                                 c11 = (float3)((float)((b1 + b3 + d1 + d3 + 2u) >> 2u), (float)((b2 + d2 + c1 + c3 + 2u) >> 2u), (float)c2);\n\
                             }} else if (par == 1u) {{\n\
                                 c00 = (float3)((float)((b0 + b2 + 1u) >> 1u), (float)b1, (float)((a1 + c1 + 1u) >> 1u));\n\
                                 c01 = (float3)((float)b2, (float)((a2 + c2 + b1 + b3 + 2u) >> 2u), (float)((a1 + a3 + c1 + c3 + 2u) >> 2u));\n\
                                 c10 = (float3)((float)((b0 + b2 + d0 + d2 + 2u) >> 2u), (float)((b1 + d1 + c0 + c2 + 2u) >> 2u), (float)c1);\n\
                                 c11 = (float3)((float)((b2 + d2 + 1u) >> 1u), (float)c2, (float)((c1 + c3 + 1u) >> 1u));\n\
                             }} else if (par == 2u) {{\n\
                                 c00 = (float3)((float)((a1 + c1 + 1u) >> 1u), (float)b1, (float)((b0 + b2 + 1u) >> 1u));\n\
                                 c01 = (float3)((float)((a1 + a3 + c1 + c3 + 2u) >> 2u), (float)((a2 + c2 + b1 + b3 + 2u) >> 2u), (float)b2);\n\
                                 c10 = (float3)((float)c1, (float)((b1 + d1 + c0 + c2 + 2u) >> 2u), (float)((b0 + b2 + d0 + d2 + 2u) >> 2u));\n\
                                 c11 = (float3)((float)((c1 + c3 + 1u) >> 1u), (float)c2, (float)((b2 + d2 + 1u) >> 1u));\n\
                             }} else {{\n\
                                 c00 = (float3)((float)((a0 + a2 + c0 + c2 + 2u) >> 2u), (float)((a1 + c1 + b0 + b2 + 2u) >> 2u), (float)b1);\n\
                                 c01 = (float3)((float)((a2 + c2 + 1u) >> 1u), (float)b2, (float)((b1 + b3 + 1u) >> 1u));\n\
                                 c10 = (float3)((float)((c0 + c2 + 1u) >> 1u), (float)c1, (float)((b1 + d1 + 1u) >> 1u));\n\
                                 c11 = (float3)((float)c2, (float)((b2 + d2 + c1 + c3 + 2u) >> 2u), (float)((b1 + b3 + d1 + d3 + 2u) >> 2u));\n\
                             }}\n\
                         }} else {{\n\
                             c00 = demosaic_bayer_rg8_u8(src_bayer, x0, y0, SRC_W, SRC_H);\n\
                             c01 = demosaic_bayer_rg8_u8(src_bayer, x1, y0, SRC_W, SRC_H);\n\
                             c10 = demosaic_bayer_rg8_u8(src_bayer, x0, y1, SRC_W, SRC_H);\n\
                             c11 = demosaic_bayer_rg8_u8(src_bayer, x1, y1, SRC_W, SRC_H);\n\
                         }}\n\
                         float3 rgb = (iwy * (iwx * c00 + wx * c01) + wy * (iwx * c10 + wx * c11)) * INV255;\n\
                         r_my = rgb.x; g_my = rgb.y; b_my = rgb.z;\n\
                     }} else {{\n\
                         r_my = PAD_F; g_my = PAD_F; b_my = PAD_F;\n\
                     }}\n\
                 }}\n\
             }}"
    );

    for ob in 0..oc_blk_c16 {
        let _ = writeln!(
            out,
            "        uint wk_row_{ob} = w_base_{ob} + ky * ({kernel_size}u * 256u);"
        );
    }
    for kx in 0..kernel_size {
        let kx_off = kx * 256;
        for ob in 0..oc_blk_c16 {
            let _ = writeln!(
                out,
                "        {{ float wr = (float)w_blk[wk_row_{ob} + {kx_off}u + 0u];\n\
                   float wg = (float)w_blk[wk_row_{ob} + {kx_off}u + 16u];\n\
                   float wb = (float)w_blk[wk_row_{ob} + {kx_off}u + 32u];"
            );
            for p in 0..rw {
                let px = p * stride + kx;
                let _ = writeln!(
                    out,
                    "            a_{ob}_{p} = fma(sub_group_broadcast(r_my, {px}u), wr, fma(sub_group_broadcast(g_my, {px}u), wg, fma(sub_group_broadcast(b_my, {px}u), wb, a_{ob}_{p})));"
                );
            }
            let _ = writeln!(out, "        }}");
        }
    }
    let _ = writeln!(out, "    }}");

    for ob in 0..oc_blk_c16 {
        for p in 0..rw {
            let act_s = emit_act_expr(&format!("a_{ob}_{p}"), activation);
            let _ = writeln!(out, "    a_{ob}_{p} = {act_s};");
        }
    }

    if out_dp4a_u8 {
        let _ = writeln!(
            out,
            "    float inv_sc = inv_scale_out[0];\n\
             uint g = lane & 3u;\n\
             uint out_xy = oy * OUT_ROW + ox0 * 16u;"
        );
        for ob in 0..oc_blk_c16 {
            let _ = writeln!(
                out,
                "    {{ uint oc_b = oc16 + {ob}u;\n\
                   bool ch_valid = (oc_b * 16u + lane) < OUT_CH;\n\
                   uint dst_c_base = (oc_b >> 2u) * OUT_PLANE + out_xy + (oc_b & 3u) * 4u;"
            );
            for p in 0..rw {
                let p_off = p * 16;
                let _ = writeln!(
                    out,
                    "        {{ uint q = ch_valid ? (uint)clamp(rint(a_{ob}_{p} * inv_sc), 0.0f, 255.0f) : 0u;\n\
                       uint b0 = sub_group_shuffle(q, g * 4u + 0u);\n\
                       uint b1 = sub_group_shuffle(q, g * 4u + 1u);\n\
                       uint b2 = sub_group_shuffle(q, g * 4u + 2u);\n\
                       uint b3 = sub_group_shuffle(q, g * 4u + 3u);\n\
                       if (lane < 4u) {{\n\
                           out_u8x4[dst_c_base + {p_off}u + lane] = b0 | (b1 << 8u) | (b2 << 16u) | (b3 << 24u);\n\
                       }}\n\
                     }}"
                );
            }
            let _ = writeln!(out, "    }}");
        }
    } else {
        let _ = writeln!(out, "    uint out_xy = oy * OUT_ROW + ox0 * 16u;");
        for ob in 0..oc_blk_c16 {
            let _ = writeln!(
                out,
                "    {{ uint oc_b = oc16 + {ob}u;\n\
                   bool ch_valid = (oc_b * 16u + lane) < OUT_CH;\n\
                   uint o_off = oc_b * OUT_PLANE + out_xy;"
            );
            for p in 0..rw {
                let _ = writeln!(out, "        a_{ob}_{p} = ch_valid ? a_{ob}_{p} : 0.0f;");
            }
            if need_f16 {
                if rw == 4 || rw == 2 {
                    let comps: Vec<String> = (0..rw).map(|p| format!("(half)a_{ob}_{p}")).collect();
                    let _ = writeln!(
                        out,
                        "        intel_sub_group_block_write_us{rw}(out_blk + o_off, as_ushort{rw}((half{rw})({})));",
                        comps.join(", ")
                    );
                } else {
                    let _ = writeln!(
                        out,
                        "        intel_sub_group_block_write_us(out_blk + o_off, as_ushort((half)a_{ob}_0));"
                    );
                }
            } else if rw == 4 || rw == 2 {
                let comps: Vec<String> = (0..rw).map(|p| format!("a_{ob}_{p}")).collect();
                let _ = writeln!(
                    out,
                    "        intel_sub_group_block_write{rw}(out_blk + o_off, as_uint{rw}((float{rw})({})));",
                    comps.join(", ")
                );
            } else {
                let _ = writeln!(
                    out,
                    "        intel_sub_group_block_write(out_blk + o_off, as_uint(a_{ob}_0));"
                );
            }
            let _ = writeln!(out, "    }}");
        }
    }
    let _ = writeln!(out, "}}");
    0
}

#[expect(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    reason = "emits single-workgroup GPU FpnPeakExtract with 3x3 local-max, prior merge, greedy NMS, and H_inv generation"
)]
fn emit_fpn_peak_extract(
    out: &mut String,
    target: &TargetSpec,
    entry: &str,
    p3_h: usize,
    p3_w: usize,
    p4_h: usize,
    p4_w: usize,
    max_k: usize,
    patch_size: usize,
    local_max_3x3: bool,
    use_softplus: bool,
) -> usize {
    const MAX_CANDS: usize = 512;
    let p3_plane = p3_h * p3_w;
    let p4_plane = p4_h * p4_w;
    let total_cells = p3_plane + p4_plane;
    let lm_flag = u32::from(local_max_3x3);
    let sp_flag = u32::from(use_softplus);

    emit_preamble(out, target, entry, false);
    let _ = writeln!(
        out,
        "static inline float decode_dist(float v) {{\n\
             if ({sp_flag}u != 0u) {{\n\
                 return (v > 20.0f) ? v : log(1.0f + exp(v));\n\
             }}\n\
             return fmax(v, 0.0f);\n\
         }}\n\
         static inline float box_iou_4(float ax1, float ay1, float ax2, float ay2, float bx1, float by1, float bx2, float by2) {{\n\
             float iw = fmax(fmin(ax2, bx2) - fmax(ax1, bx1), 0.0f);\n\
             float ih = fmax(fmin(ay2, by2) - fmax(ay1, by1), 0.0f);\n\
             float inter = iw * ih;\n\
             float aa = fmax(ax2 - ax1, 0.0f) * fmax(ay2 - ay1, 0.0f);\n\
             float ab = fmax(bx2 - bx1, 0.0f) * fmax(by2 - by1, 0.0f);\n\
             return inter / (aa + ab - inter + 1e-6f);\n\
         }}\n\
         \n\
         __attribute__((reqd_work_group_size(256, 1, 1)))\n\
         kernel void {entry}(\n\
             global const float* restrict p3_data,\n\
             global const float* restrict p4_data,\n\
             global const float* restrict priors_xyxy,\n\
             global const float* restrict params,\n\
             global float* restrict proposals_out,\n\
             global float* restrict h_inv_out,\n\
             global uint* restrict active_count\n\
         ) {{\n\
             const uint P3_H = {p3_h}u;\n\
             const uint P3_W = {p3_w}u;\n\
             const uint P3_PLANE = {p3_plane}u;\n\
             const uint P4_H = {p4_h}u;\n\
             const uint P4_W = {p4_w}u;\n\
             const uint P4_PLANE = {p4_plane}u;\n\
             const uint TOTAL_CELLS = {total_cells}u;\n\
             const uint MAX_K = {max_k}u;\n\
             const uint MAX_CANDS = {MAX_CANDS}u;\n\
             const float PATCH_F = {patch_size}.0f;\n\
             \n\
             local float s_x1[{MAX_CANDS}];\n\
             local float s_y1[{MAX_CANDS}];\n\
             local float s_x2[{MAX_CANDS}];\n\
             local float s_y2[{MAX_CANDS}];\n\
             local float s_score[{MAX_CANDS}];\n\
             local uchar s_used[{MAX_CANDS}];\n\
             local uint s_count;\n\
             \n\
             uint tid = get_local_id(0);\n\
             uint num_priors = min((uint)params[0], MAX_K);\n\
             float logit_thr = params[1];\n\
             float nms_iou = params[2];\n\
             float prior_prio = params[3];\n\
             float inv_scale = params[4];\n\
             float src_w = params[5];\n\
             float src_h = params[6];\n\
             float crop_scale = params[7];\n\
             float min_side = params[8];\n\
             float max_side = params[9];\n\
             \n\
             if (tid == 0u) {{\n\
                 s_count = num_priors;\n\
             }}\n\
             if (tid < num_priors) {{\n\
                 s_x1[tid] = priors_xyxy[tid * 4u + 0u];\n\
                 s_y1[tid] = priors_xyxy[tid * 4u + 1u];\n\
                 s_x2[tid] = priors_xyxy[tid * 4u + 2u];\n\
                 s_y2[tid] = priors_xyxy[tid * 4u + 3u];\n\
                 s_score[tid] = prior_prio;\n\
             }}\n\
             barrier(CLK_LOCAL_MEM_FENCE);\n\
             \n\
             for (uint idx = tid; idx < TOTAL_CELLS; idx += 256u) {{\n\
                 bool is_p3 = (idx < P3_PLANE);\n\
                 global const float* data = is_p3 ? p3_data : p4_data;\n\
                 uint plane = is_p3 ? P3_PLANE : P4_PLANE;\n\
                 uint gh = is_p3 ? P3_H : P4_H;\n\
                 uint gw = is_p3 ? P3_W : P4_W;\n\
                 float stride = is_p3 ? 8.0f : 16.0f;\n\
                 uint local_idx = is_p3 ? idx : (idx - P3_PLANE);\n\
                 float logit = data[local_idx];\n\
                 if (!isfinite(logit) || logit < logit_thr) continue;\n\
                 uint gy = local_idx / gw;\n\
                 uint gx = local_idx - gy * gw;\n\
                 if ({lm_flag}u != 0u) {{\n\
                     bool is_peak = true;\n\
                     for (int dy = -1; dy <= 1 && is_peak; ++dy) {{\n\
                         int ny = (int)gy + dy;\n\
                         if (ny < 0 || ny >= (int)gh) continue;\n\
                         for (int dx = -1; dx <= 1; ++dx) {{\n\
                             if (dy == 0 && dx == 0) continue;\n\
                             int nx = (int)gx + dx;\n\
                             if (nx < 0 || nx >= (int)gw) continue;\n\
                             uint n_idx = (uint)ny * gw + (uint)nx;\n\
                             float nv = data[n_idx];\n\
                             if (nv > logit || (nv == logit && n_idx < local_idx)) {{\n\
                                 is_peak = false;\n\
                                 break;\n\
                             }}\n\
                         }}\n\
                     }}\n\
                     if (!is_peak) continue;\n\
                 }}\n\
                 float score = 1.0f / (1.0f + exp(-logit));\n\
                 float l = decode_dist(data[plane + local_idx]);\n\
                 float t = decode_dist(data[2u * plane + local_idx]);\n\
                 float r = decode_dist(data[3u * plane + local_idx]);\n\
                 float b = decode_dist(data[4u * plane + local_idx]);\n\
                 float cx_g = (float)gx + 0.5f;\n\
                 float cy_g = (float)gy + 0.5f;\n\
                 float x1 = clamp((cx_g - l) * stride * inv_scale, 0.0f, src_w);\n\
                 float y1 = clamp((cy_g - t) * stride * inv_scale, 0.0f, src_h);\n\
                 float x2 = clamp((cx_g + r) * stride * inv_scale, 0.0f, src_w);\n\
                 float y2 = clamp((cy_g + b) * stride * inv_scale, 0.0f, src_h);\n\
                 if ((x2 - x1) >= 3.0f && (y2 - y1) >= 3.0f) {{\n\
                     uint slot = atomic_inc((volatile local uint*)&s_count);\n\
                     if (slot < MAX_CANDS) {{\n\
                         s_x1[slot] = x1;\n\
                         s_y1[slot] = y1;\n\
                         s_x2[slot] = x2;\n\
                         s_y2[slot] = y2;\n\
                         s_score[slot] = score;\n\
                     }}\n\
                 }}\n\
             }}\n\
             barrier(CLK_LOCAL_MEM_FENCE);\n\
             \n\
             if (tid == 0u) {{\n\
                 uint n = min(s_count, MAX_CANDS);\n\
                 for (uint i = 0u; i < n; ++i) s_used[i] = 0;\n\
                 uint kept = 0u;\n\
                 for (uint step = 0u; step < MAX_K; ++step) {{\n\
                     int best = -1;\n\
                     float best_sc = -1.0f;\n\
                     for (uint i = 0u; i < n; ++i) {{\n\
                         if (s_used[i] == 0 && s_score[i] > best_sc) {{\n\
                             best_sc = s_score[i];\n\
                             best = (int)i;\n\
                         }}\n\
                     }}\n\
                     if (best < 0) break;\n\
                     uint bi = (uint)best;\n\
                     s_used[bi] = 1;\n\
                     float bx1 = s_x1[bi];\n\
                     float by1 = s_y1[bi];\n\
                     float bx2 = s_x2[bi];\n\
                     float by2 = s_y2[bi];\n\
                     for (uint i = 0u; i < n; ++i) {{\n\
                         if (s_used[i] == 0) {{\n\
                             if (box_iou_4(bx1, by1, bx2, by2, s_x1[i], s_y1[i], s_x2[i], s_y2[i]) > nms_iou) {{\n\
                                 s_used[i] = 1;\n\
                             }}\n\
                         }}\n\
                     }}\n\
                     uint po = kept * 5u;\n\
                     proposals_out[po + 0u] = bx1;\n\
                     proposals_out[po + 1u] = by1;\n\
                     proposals_out[po + 2u] = bx2;\n\
                     proposals_out[po + 3u] = by2;\n\
                     proposals_out[po + 4u] = best_sc;\n\
                     \n\
                     float cx = 0.5f * (bx1 + bx2);\n\
                     float cy = 0.5f * (by1 + by2);\n\
                     float side = clamp(fmax(bx2 - bx1, by2 - by1) * crop_scale, min_side, max_side);\n\
                     float inv_s = side / PATCH_F;\n\
                     float inv_tx = cx - 0.5f * side;\n\
                     float inv_ty = cy - 0.5f * side;\n\
                     uint ho = kept * 18u;\n\
                     h_inv_out[ho + 0u] = inv_s;  h_inv_out[ho + 1u] = 0.0f;   h_inv_out[ho + 2u] = inv_tx;\n\
                     h_inv_out[ho + 3u] = 0.0f;   h_inv_out[ho + 4u] = inv_s;  h_inv_out[ho + 5u] = inv_ty;\n\
                     h_inv_out[ho + 6u] = 0.0f;   h_inv_out[ho + 7u] = 0.0f;   h_inv_out[ho + 8u] = 1.0f;\n\
                     h_inv_out[ho + 9u] = inv_s;  h_inv_out[ho + 10u] = 0.0f;  h_inv_out[ho + 11u] = inv_tx;\n\
                     h_inv_out[ho + 12u] = 0.0f;  h_inv_out[ho + 13u] = inv_s; h_inv_out[ho + 14u] = inv_ty;\n\
                     h_inv_out[ho + 15u] = 0.0f;  h_inv_out[ho + 16u] = 0.0f;  h_inv_out[ho + 17u] = 1.0f;\n\
                     kept += 1u;\n\
                 }}\n\
                 for (uint k = kept; k < MAX_K; ++k) {{\n\
                     uint po = k * 5u;\n\
                     proposals_out[po + 0u] = 0.0f;\n\
                     proposals_out[po + 1u] = 0.0f;\n\
                     proposals_out[po + 2u] = 0.0f;\n\
                     proposals_out[po + 3u] = 0.0f;\n\
                     proposals_out[po + 4u] = 0.0f;\n\
                     uint ho = k * 18u;\n\
                     h_inv_out[ho + 0u] = 1.0f; h_inv_out[ho + 1u] = 0.0f; h_inv_out[ho + 2u] = 0.0f;\n\
                     h_inv_out[ho + 3u] = 0.0f; h_inv_out[ho + 4u] = 1.0f; h_inv_out[ho + 5u] = 0.0f;\n\
                     h_inv_out[ho + 6u] = 0.0f; h_inv_out[ho + 7u] = 0.0f; h_inv_out[ho + 8u] = 1.0f;\n\
                     h_inv_out[ho + 9u] = 1.0f; h_inv_out[ho + 10u] = 0.0f; h_inv_out[ho + 11u] = 0.0f;\n\
                     h_inv_out[ho + 12u] = 0.0f; h_inv_out[ho + 13u] = 1.0f; h_inv_out[ho + 14u] = 0.0f;\n\
                     h_inv_out[ho + 15u] = 0.0f; h_inv_out[ho + 16u] = 0.0f; h_inv_out[ho + 17u] = 1.0f;\n\
                 }}\n\
                 active_count[0] = kept;\n\
             }}\n\
         }}"
    );
    MAX_CANDS * 5 * 4 + MAX_CANDS + 4
}

#[expect(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    clippy::similar_names,
    reason = "emits Gen12.2 hardware dp4a u8*i8 Conv2D kernel with optional PreAct residual and inline u8x4 requantization"
)]
fn emit_conv2d_dp4a_u8(
    out: &mut String,
    target: &TargetSpec,
    entry: &str,
    in_ch: usize,
    out_ch: usize,
    in_h: usize,
    in_w: usize,
    kernel_size: usize,
    stride: usize,
    pad: usize,
    activation: L0Activation,
    has_residual: bool,
) -> usize {
    let in_c64 = in_ch.div_ceil(64);
    let out_c16 = out_ch.div_ceil(16);
    let out_h = (in_h + 2 * pad - kernel_size) / stride + 1;
    let out_w = (in_w + 2 * pad - kernel_size) / stride + 1;
    let (sg_y, ow_blk, oc_blk_c16) = dp4a_conv_tile(out_h, out_w, out_c16, kernel_size);
    let rw = ow_blk as usize;
    let oc_b = oc_blk_c16 as usize;
    let k16_per_blk = if in_c64 == 1 { in_ch.div_ceil(4) } else { 16 };
    let k4_groups = k16_per_blk.div_ceil(4);

    emit_preamble(out, target, entry, false);

    let res_args = if has_residual {
        "    global const uint* restrict res_u8x4,\n    global const float* restrict res_scale,\n"
    } else {
        ""
    };

    let _ = writeln!(
        out,
        "__attribute__((intel_reqd_sub_group_size(16)))\n\
         __attribute__((reqd_work_group_size(16, {sg_y}, 1)))\n\
         kernel void {entry}(\n\
             global const uint* restrict in_u8x4,\n\
             global const uint* restrict w_i8x4,\n\
             global const float* restrict scale_out,\n\
             global const float* restrict b_data,\n\
         {res_args}\
             global const float* restrict inv_scale_out,\n\
             global uint* restrict out_u8x4\n\
         ) {{\n\
             const uint IN_C64 = {in_c64}u;\n\
             const uint IN_H = {in_h}u;\n\
             const uint IN_W = {in_w}u;\n\
             const uint IN_ROW = {}u;\n\
             const uint IN_PLANE = {}u;\n\
             const uint OUT_CH = {out_ch}u;\n\
             const uint OUT_H = {out_h}u;\n\
             const uint OUT_W = {out_w}u;\n\
             const uint OUT_ROW = {}u;\n\
             const uint OUT_PLANE = {}u;\n\
             uint lane = get_local_id(0);\n\
             uint ox0 = get_group_id(0) * {ow_blk}u;\n\
             uint oy = get_group_id(1) * {sg_y}u + get_local_id(1);\n\
             uint oc16 = get_group_id(2) * {oc_blk_c16}u;\n\
             if (oy >= OUT_H || ox0 >= OUT_W) return;",
        in_w * 16,
        in_h * in_w * 16,
        out_w * 16,
        out_h * out_w * 16,
    );

    for ob in 0..oc_b {
        for p in 0..rw {
            let _ = writeln!(out, "    int a_{ob}_{p} = 0;");
        }
    }

    if kernel_size == 1 {
        let _ = writeln!(
            out,
            "    uint in_xy = (oy * {stride}u) * IN_ROW + (ox0 * {stride}u) * 16u;\n\
             uint w_stride = IN_C64 * 256u;"
        );
        for ob in 0..oc_b {
            let _ = writeln!(out, "    uint w_off_{ob} = (oc16 + {ob}u) * w_stride;");
        }
        let _ = writeln!(out, "    for (uint ic64 = 0u; ic64 < IN_C64; ++ic64) {{");
        if stride == 1 && (rw == 8 || rw == 4) {
            let _ = writeln!(
                out,
                "        uint{rw} xv = intel_sub_group_block_read{rw}(in_u8x4 + ic64 * IN_PLANE + in_xy);"
            );
            for p in 0..rw {
                let _ = writeln!(out, "        uint r_{p} = xv.s{p};");
            }
        } else {
            for p in 0..rw {
                let _ = writeln!(
                    out,
                    "        uint r_{p} = intel_sub_group_block_read(in_u8x4 + ic64 * IN_PLANE + in_xy + {}u);",
                    p * stride * 16
                );
            }
        }
        let _ = writeln!(
            out,
            "        for (uint k4 = 0u; k4 < {k4_groups}u; ++k4) {{\n\
                 uint k0 = k4 * 4u;"
        );
        for ob in 0..oc_b {
            let _ = writeln!(
                out,
                "            uint4 wv_{ob} = intel_sub_group_block_read4(w_i8x4 + w_off_{ob} + k4 * 64u);"
            );
        }
        for (sub, comp) in ["x", "y", "z", "w"].iter().enumerate() {
            let guard = if in_c64 == 1 && !k16_per_blk.is_multiple_of(4) {
                format!("            if (k0 + {sub}u < {k16_per_blk}u) {{\n")
            } else {
                String::new()
            };
            let close = if guard.is_empty() {
                ""
            } else {
                "            }\n"
            };
            let _ = write!(out, "{guard}");
            for p in 0..rw {
                let _ = writeln!(
                    out,
                    "            {{ uint sv = sub_group_broadcast(r_{p}, k0 + {sub}u);"
                );
                for ob in 0..oc_b {
                    let _ = writeln!(
                        out,
                        "                a_{ob}_{p} += dot_4x8packed_us_int(sv, wv_{ob}.{comp});"
                    );
                }
                let _ = writeln!(out, "            }}");
            }
            let _ = write!(out, "{close}");
        }
        let _ = writeln!(out, "        }}");
        for ob in 0..oc_b {
            let _ = writeln!(out, "        w_off_{ob} += 256u;");
        }
        let _ = writeln!(out, "    }}");
    } else {
        let patch_w = (rw - 1) * stride + 3;
        let fast_s1 = stride == 1 && pad == 1 && (rw == 8 || rw == 4);
        let fast_s2 = stride == 2 && pad == 1 && in_w == out_w * 2 && (rw == 8 || rw == 4);
        let _ = writeln!(out, "    uint w_stride = IN_C64 * 9u * 256u;");
        for ob in 0..oc_b {
            let _ = writeln!(out, "    uint w_off_{ob} = (oc16 + {ob}u) * w_stride;");
        }
        if fast_s1 {
            let _ = writeln!(
                out,
                "    bool has_left = (ox0 > 0u);\n\
                 bool has_right = (ox0 + {ow_blk}u < IN_W);"
            );
        } else if fast_s2 {
            let _ = writeln!(
                out,
                "    uint ix0 = ox0 * 2u;\n\
                 bool has_left = (ix0 > 0u);"
            );
        } else {
            let _ = writeln!(out, "    int ix0 = (int)(ox0 * {stride}u) - {pad};");
            for px in 0..patch_w {
                let _ = writeln!(
                    out,
                    "    int ix_{px} = ix0 + {px};\n\
                     bool xok_{px} = (ix_{px} >= 0 && ix_{px} < (int)IN_W);\n\
                     uint xoff_{px} = xok_{px} ? (uint)ix_{px} * 16u : 0u;"
                );
            }
        }
        let _ = writeln!(
            out,
            "    for (uint ic64 = 0u; ic64 < IN_C64; ++ic64) {{\n\
                 uint plane = ic64 * IN_PLANE;\n\
                 for (uint ky = 0u; ky < 3u; ++ky) {{\n\
                     int iy = (int)(oy * {stride}u + ky) - {pad};\n\
                     if (iy >= 0 && iy < (int)IN_H) {{"
        );
        if fast_s1 {
            let _ = writeln!(
                out,
                "                uint row = plane + (uint)iy * IN_ROW + ox0 * 16u;\n\
                 uint{rw} mid = intel_sub_group_block_read{rw}(in_u8x4 + row);\n\
                 uint r_0 = has_left ? intel_sub_group_block_read(in_u8x4 + row - 16u) : 0u;"
            );
            for p in 0..rw {
                let idx = p + 1;
                let _ = writeln!(out, "                uint r_{idx} = mid.s{p};");
            }
            let hi_idx = rw + 1;
            let _ = writeln!(
                out,
                "                uint r_{hi_idx} = has_right ? intel_sub_group_block_read(in_u8x4 + row + {}u) : 0u;",
                rw * 16
            );
        } else if fast_s2 {
            let _ = writeln!(
                out,
                "                uint row = plane + (uint)iy * IN_ROW + ix0 * 16u;\n\
                 uint r_0 = has_left ? intel_sub_group_block_read(in_u8x4 + row - 16u) : 0u;\n\
                 uint8 m0 = intel_sub_group_block_read8(in_u8x4 + row);"
            );
            for p in 0..8 {
                let idx = p + 1;
                let _ = writeln!(out, "                uint r_{idx} = m0.s{p};");
            }
            if rw == 8 {
                let _ = writeln!(
                    out,
                    "                uint8 m1 = intel_sub_group_block_read8(in_u8x4 + row + 128u);"
                );
                for p in 0..8 {
                    let idx = p + 9;
                    let _ = writeln!(out, "                uint r_{idx} = m1.s{p};");
                }
            }
        } else {
            let _ = writeln!(out, "                uint row = plane + (uint)iy * IN_ROW;");
            for px in 0..patch_w {
                let _ = writeln!(
                    out,
                    "                uint r_{px} = xok_{px} ? intel_sub_group_block_read(in_u8x4 + row + xoff_{px}) : 0u;"
                );
            }
        }
        for ob in 0..oc_b {
            let _ = writeln!(
                out,
                "                uint wk_{ob} = w_off_{ob} + ky * (3u * 256u);"
            );
        }
        for kx in 0..3 {
            let kx_w = kx * 256;
            let _ = writeln!(
                out,
                "                for (uint k4 = 0u; k4 < {k4_groups}u; ++k4) {{\n\
                     uint k0 = k4 * 4u;"
            );
            for ob in 0..oc_b {
                let _ = writeln!(
                    out,
                    "                    uint4 wv_{ob} = intel_sub_group_block_read4(w_i8x4 + wk_{ob} + {kx_w}u + k4 * 64u);"
                );
            }
            for (sub, comp) in ["x", "y", "z", "w"].iter().enumerate() {
                let guard = if in_c64 == 1 && !k16_per_blk.is_multiple_of(4) {
                    format!("                if (k0 + {sub}u < {k16_per_blk}u) {{\n")
                } else {
                    String::new()
                };
                let close = if guard.is_empty() {
                    ""
                } else {
                    "                }\n"
                };
                let _ = write!(out, "{guard}");
                for p in 0..rw {
                    let px = p * stride + kx;
                    let _ = writeln!(
                        out,
                        "                    {{ uint sv = sub_group_broadcast(r_{px}, k0 + {sub}u);"
                    );
                    for ob in 0..oc_b {
                        let _ = writeln!(
                            out,
                            "                        a_{ob}_{p} += dot_4x8packed_us_int(sv, wv_{ob}.{comp});"
                        );
                    }
                    let _ = writeln!(out, "                    }}");
                }
                let _ = write!(out, "{close}");
            }
            let _ = writeln!(out, "                }}");
        }
        let _ = writeln!(out, "            }}\n        }}");
        for ob in 0..oc_b {
            let _ = writeln!(out, "        w_off_{ob} += 9u * 256u;");
        }
        let _ = writeln!(out, "    }}");
    }

    let _ = writeln!(
        out,
        "    float inv_sc = inv_scale_out[0];\n\
         uint g = lane & 3u;\n\
         uint out_xy = oy * OUT_ROW + ox0 * 16u;"
    );
    if has_residual {
        let _ = writeln!(out, "    float r_sc = res_scale[0];");
    }
    for ob in 0..oc_b {
        let _ = writeln!(
            out,
            "    {{ uint oc_b = oc16 + {ob}u;\n\
               bool ch_valid = (oc_b * 16u + lane) < OUT_CH;\n\
               float sw = scale_out[oc_b * 16u + lane];\n\
               float bv = b_data[oc_b * 16u + lane];\n\
               uint dst_c_base = (oc_b >> 2u) * OUT_PLANE + out_xy + (oc_b & 3u) * 4u;"
        );
        for p in 0..rw {
            let p_off = p * 16;
            let _ = writeln!(out, "        float f_{p} = fma((float)a_{ob}_{p}, sw, bv);");
            if has_residual {
                let _ = writeln!(
                    out,
                    "        {{ uint r_word = res_u8x4[dst_c_base + {p_off}u + (lane >> 2u)];\n\
                       uint r_u8 = (r_word >> ((lane & 3u) * 8u)) & 0xFFu;\n\
                       f_{p} = fma((float)r_u8, r_sc, f_{p}); }}"
                );
            }
            let act_s = emit_act_expr(&format!("f_{p}"), activation);
            let _ = writeln!(
                out,
                "        f_{p} = {act_s};\n\
                 {{ uint q = ch_valid ? (uint)clamp(rint(f_{p} * inv_sc), 0.0f, 255.0f) : 0u;\n\
                    uint b0 = sub_group_shuffle(q, g * 4u + 0u);\n\
                    uint b1 = sub_group_shuffle(q, g * 4u + 1u);\n\
                    uint b2 = sub_group_shuffle(q, g * 4u + 2u);\n\
                    uint b3 = sub_group_shuffle(q, g * 4u + 3u);\n\
                    if (lane < 4u) {{\n\
                        out_u8x4[dst_c_base + {p_off}u + lane] = b0 | (b1 << 8u) | (b2 << 16u) | (b3 << 24u);\n\
                    }}\n\
                 }}"
            );
        }
        let _ = writeln!(out, "    }}");
    }
    let _ = writeln!(out, "}}");
    0
}

fn emit_bilinear_upsample_add_dp4a_u8(
    out: &mut String,
    target: &TargetSpec,
    entry: &str,
    channels: usize,
    in_h: usize,
    in_w: usize,
) -> usize {
    let out_h = in_h * 2;
    let out_w = in_w * 2;
    let sg_y = (out_h as u32).min(4);
    emit_preamble(out, target, entry, false);
    let _ = writeln!(
        out,
        "__attribute__((intel_reqd_sub_group_size(16)))\n\
         __attribute__((reqd_work_group_size(16, {sg_y}, 1)))\n\
         kernel void {entry}(\n\
             global const uint* restrict low_u8x4,\n\
             global const uint* restrict lat_u8x4,\n\
             global const float* restrict scales,\n\
             global uint* restrict out_u8x4\n\
         ) {{\n\
             const uint CH = {channels}u;\n\
             const uint IN_H = {in_h}u;\n\
             const uint IN_W = {in_w}u;\n\
             const uint OUT_H = {out_h}u;\n\
             const uint OUT_W = {out_w}u;\n\
             uint lane = get_local_id(0);\n\
             uint ox = get_group_id(0);\n\
             uint oy = get_group_id(1) * {sg_y}u + get_local_id(1);\n\
             uint c64 = get_group_id(2);\n\
             if (ox >= OUT_W || oy >= OUT_H) return;\n\
             float s_low = scales[0];\n\
             float s_lat = scales[1];\n\
             float inv_out = scales[2];\n\
             float sy = clamp(((float)oy + 0.5f) * 0.5f - 0.5f, 0.0f, (float)(IN_H - 1u));\n\
             float sx = clamp(((float)ox + 0.5f) * 0.5f - 0.5f, 0.0f, (float)(IN_W - 1u));\n\
             uint y0 = (uint)floor(sy);\n\
             uint x0 = (uint)floor(sx);\n\
             uint y1 = min(y0 + 1u, IN_H - 1u);\n\
             uint x1 = min(x0 + 1u, IN_W - 1u);\n\
             float wy = sy - (float)y0;\n\
             float wx = sx - (float)x0;\n\
             uint low_b = c64 * (IN_H * IN_W * 16u) + lane;\n\
             uint w00 = low_u8x4[low_b + (y0 * IN_W + x0) * 16u];\n\
             uint w01 = low_u8x4[low_b + (y0 * IN_W + x1) * 16u];\n\
             uint w10 = low_u8x4[low_b + (y1 * IN_W + x0) * 16u];\n\
             uint w11 = low_u8x4[low_b + (y1 * IN_W + x1) * 16u];\n\
             uint oidx = c64 * (OUT_H * OUT_W * 16u) + (oy * OUT_W + ox) * 16u + lane;\n\
             uint wlat = lat_u8x4[oidx];\n\
             uint packed = 0u;\n\
             uint c_base = c64 * 64u + lane * 4u;\n\
             for (uint b = 0u; b < 4u; ++b) {{\n\
                 if (c_base + b >= CH) break;\n\
                 uint sh = b * 8u;\n\
                 float v00 = (float)((w00 >> sh) & 0xFFu);\n\
                 float v01 = (float)((w01 >> sh) & 0xFFu);\n\
                 float v10 = (float)((w10 >> sh) & 0xFFu);\n\
                 float v11 = (float)((w11 >> sh) & 0xFFu);\n\
                 float up = mix(mix(v00, v01, wx), mix(v10, v11, wx), wy);\n\
                 float lv = (float)((wlat >> sh) & 0xFFu);\n\
                 float yv = fma(up, s_low, lv * s_lat);\n\
                 uint q = (uint)clamp(rint(yv * inv_out), 0.0f, 255.0f);\n\
                 packed |= (q << sh);\n\
             }}\n\
             out_u8x4[oidx] = packed;\n\
         }}"
    );
    0
}

fn emit_fsv16_to_dp4a_u8(
    out: &mut String,
    target: &TargetSpec,
    entry: &str,
    channels: usize,
    height: usize,
    width: usize,
    dtype: VisionDType,
) -> usize {
    let sg_y = (height as u32).min(4);
    let need_f16 = dtype == VisionDType::F16;
    let s_ty = if need_f16 { "half" } else { "float" };
    emit_preamble(out, target, entry, need_f16);
    let _ = writeln!(
        out,
        "__attribute__((intel_reqd_sub_group_size(16)))\n\
         __attribute__((reqd_work_group_size(16, {sg_y}, 1)))\n\
         kernel void {entry}(\n\
             global const {s_ty}* restrict in_fsv16,\n\
             global const float* restrict inv_scale_out,\n\
             global uint* restrict out_u8x4\n\
         ) {{\n\
             const uint CH = {channels}u;\n\
             const uint H = {height}u;\n\
             const uint W = {width}u;\n\
             const uint HW16 = {}u;\n\
             uint lane = get_local_id(0);\n\
             uint ox = get_group_id(0);\n\
             uint oy = get_group_id(1) * {sg_y}u + get_local_id(1);\n\
             uint c64 = get_group_id(2);\n\
             if (ox >= W || oy >= H) return;\n\
             float inv_sc = inv_scale_out[0];\n\
             uint pix16 = (oy * W + ox) * 16u;\n\
             uint c_base = c64 * 64u + lane * 4u;\n\
             uint packed = 0u;\n\
             for (uint b = 0u; b < 4u; ++b) {{\n\
                 uint c = c_base + b;\n\
                 if (c >= CH) break;\n\
                 float v = (float)in_fsv16[(c >> 4u) * HW16 + pix16 + (c & 15u)];\n\
                 uint q = (uint)clamp(rint(v * inv_sc), 0.0f, 255.0f);\n\
                 packed |= (q << (b * 8u));\n\
             }}\n\
             out_u8x4[c64 * HW16 + pix16 + lane] = packed;\n\
         }}",
        height * width * 16
    );
    0
}

#[expect(
    clippy::too_many_arguments,
    reason = "emits final FP32-weight 1x1 head conv writing NCHW f32 directly from fsv16 or dp4a_u8"
)]
fn emit_head_conv1x1_nchw_f32(
    out: &mut String,
    target: &TargetSpec,
    entry: &str,
    in_ch: usize,
    out_ch: usize,
    height: usize,
    width: usize,
    in_dp4a_u8: bool,
    in_dtype: VisionDType,
) -> usize {
    let hw = height * width;
    let need_f16 = !in_dp4a_u8 && in_dtype == VisionDType::F16;
    emit_preamble(out, target, entry, need_f16);
    if in_dp4a_u8 {
        let _ = writeln!(
            out,
            "__attribute__((reqd_work_group_size(64, 1, 1)))\n\
             kernel void {entry}(\n\
                 global const uint* restrict in_u8x4,\n\
                 global const float* restrict act_scale,\n\
                 global const float* restrict w_oihw,\n\
                 global const float* restrict b_data,\n\
                 global float* restrict out_nchw\n\
             ) {{\n\
                 const uint IN_CH = {in_ch}u;\n\
                 const uint OUT_CH = {out_ch}u;\n\
                 const uint HW = {hw}u;\n\
                 const uint HW16 = {}u;\n\
                 uint pix = get_global_id(0);\n\
                 if (pix >= HW) return;\n\
                 float a_sc = act_scale[0];\n\
                 uint pix16 = pix * 16u;\n\
                 for (uint oc = 0u; oc < OUT_CH; ++oc) {{\n\
                     float acc = b_data[oc];\n\
                     uint w_row = oc * IN_CH;\n\
                     for (uint ic = 0u; ic < IN_CH; ic += 4u) {{\n\
                         uint c64 = ic >> 6u;\n\
                         uint wlane = (ic & 63u) >> 2u;\n\
                         uint word = in_u8x4[c64 * HW16 + pix16 + wlane];\n\
                         for (uint b = 0u; b < 4u && (ic + b) < IN_CH; ++b) {{\n\
                             float xv = (float)((word >> (b * 8u)) & 0xFFu) * a_sc;\n\
                             acc = fma(xv, w_oihw[w_row + ic + b], acc);\n\
                         }}\n\
                     }}\n\
                     out_nchw[oc * HW + pix] = acc;\n\
                 }}\n\
             }}",
            hw * 16
        );
    } else {
        let s_ty = if need_f16 { "half" } else { "float" };
        let _ = writeln!(
            out,
            "__attribute__((reqd_work_group_size(64, 1, 1)))\n\
             kernel void {entry}(\n\
                 global const {s_ty}* restrict in_fsv16,\n\
                 global const float* restrict w_oihw,\n\
                 global const float* restrict b_data,\n\
                 global float* restrict out_nchw\n\
             ) {{\n\
                 const uint IN_CH = {in_ch}u;\n\
                 const uint OUT_CH = {out_ch}u;\n\
                 const uint HW = {hw}u;\n\
                 const uint HW16 = {}u;\n\
                 uint pix = get_global_id(0);\n\
                 if (pix >= HW) return;\n\
                 uint pix16 = pix * 16u;\n\
                 for (uint oc = 0u; oc < OUT_CH; ++oc) {{\n\
                     float acc = b_data[oc];\n\
                     uint w_row = oc * IN_CH;\n\
                     for (uint ic = 0u; ic < IN_CH; ++ic) {{\n\
                         float xv = (float)in_fsv16[(ic >> 4u) * HW16 + pix16 + (ic & 15u)];\n\
                         acc = fma(xv, w_oihw[w_row + ic], acc);\n\
                     }}\n\
                     out_nchw[oc * HW + pix] = acc;\n\
                 }}\n\
             }}",
            hw * 16
        );
    }
    0
}

// ============================================================================
// Weight & Activation Packers for osv16_isv16, DW3x3, and dp4a INT8
// ============================================================================

/// Packs OIHW `[out_ch, in_ch, kh, kw]` weights into SoA `osv16_isv16` layout
/// `[ceil(out_ch/16), ceil(in_ch/16), kh*kw, 16 (ic_lane), 16 (oc_lane)]`, enabling
/// single-instruction `intel_sub_group_block_read_us4` loads with zero EU deinterleave.
pub fn pack_weights_oihw_to_osv16_isv16(
    weights: &[f32],
    out_ch: usize,
    in_ch: usize,
    kernel_size: usize,
) -> anyhow::Result<Vec<f32>> {
    let kk = kernel_size * kernel_size;
    ensure!(
        weights.len() == out_ch * in_ch * kk,
        "osv16_isv16 weight len mismatch: got {}, expected {}",
        weights.len(),
        out_ch * in_ch * kk
    );
    let oc_blocks = out_ch.div_ceil(16);
    let ic_blocks = in_ch.div_ceil(16);
    let mut out = vec![0.0_f32; oc_blocks * ic_blocks * kk * 256];
    for ob in 0..oc_blocks {
        for ib in 0..ic_blocks {
            for k in 0..kk {
                let dst_base = ((ob * ic_blocks + ib) * kk + k) * 256;
                for il in 0..16 {
                    let ic = ib * 16 + il;
                    if ic >= in_ch {
                        continue;
                    }
                    for ol in 0..16 {
                        let oc = ob * 16 + ol;
                        if oc < out_ch {
                            out[dst_base + il * 16 + ol] = weights[(oc * in_ch + ic) * kk + k];
                        }
                    }
                }
            }
        }
    }
    Ok(out)
}

/// Packs depthwise `[channels, 1, 3, 3]` weights into `fsv16` `[ceil(channels/16), 9, 16]`.
pub fn pack_weights_dw3x3_to_fsv16(weights: &[f32], channels: usize) -> anyhow::Result<Vec<f32>> {
    ensure!(
        weights.len() == channels * 9,
        "dw3x3 weight len mismatch: got {}, expected {}",
        weights.len(),
        channels * 9
    );
    let c16 = channels.div_ceil(16);
    let mut out = vec![0.0_f32; c16 * 9 * 16];
    for c in 0..channels {
        let cb = c / 16;
        let lane = c % 16;
        for k in 0..9 {
            out[(cb * 9 + k) * 16 + lane] = weights[c * 9 + k];
        }
    }
    Ok(out)
}

/// Packs OIHW `i8` weights `[out_ch, in_ch, kh, kw]` into Gen12 `dp4a` layout
/// `[ceil(out_ch/16), ceil(in_ch/64), kh*kw, 16 (k4_group), 16 (oc_lane)]` of `u32` (4×`i8`).
pub fn pack_weights_oihw_to_dp4a_osv16_isv64(
    weights_i8: &[i8],
    out_ch: usize,
    in_ch: usize,
    kernel_size: usize,
) -> anyhow::Result<Vec<u32>> {
    let kk = kernel_size * kernel_size;
    ensure!(
        weights_i8.len() == out_ch * in_ch * kk,
        "dp4a weight len mismatch: got {}, expected {}",
        weights_i8.len(),
        out_ch * in_ch * kk
    );
    let oc_blocks = out_ch.div_ceil(16);
    let ic64_blocks = in_ch.div_ceil(64);
    let mut out = vec![0u32; oc_blocks * ic64_blocks * kk * 256];
    for ob in 0..oc_blocks {
        for ib in 0..ic64_blocks {
            for k in 0..kk {
                let dst_base = ((ob * ic64_blocks + ib) * kk + k) * 256;
                for kg in 0..16 {
                    for ol in 0..16 {
                        let oc = ob * 16 + ol;
                        if oc >= out_ch {
                            continue;
                        }
                        let mut packed = 0u32;
                        for b in 0..4 {
                            let ic = ib * 64 + kg * 4 + b;
                            let v = if ic < in_ch {
                                weights_i8[(oc * in_ch + ic) * kk + k].cast_unsigned()
                            } else {
                                0u8
                            };
                            packed |= u32::from(v) << (b * 8);
                        }
                        out[dst_base + kg * 16 + ol] = packed;
                    }
                }
            }
        }
    }
    Ok(out)
}

/// Packs NCHW `i8` activations `[in_ch, h, w]` into Gen12 `dp4a` layout `[ceil(in_ch/64), h, w, 16]` `u32`.
pub fn pack_nchw_i8_to_dp4a_isv64(
    src_i8: &[i8],
    in_ch: usize,
    h: usize,
    w: usize,
) -> anyhow::Result<Vec<u32>> {
    ensure!(src_i8.len() == in_ch * h * w);
    let ic64 = in_ch.div_ceil(64);
    let mut out = vec![0u32; ic64 * h * w * 16];
    for ib in 0..ic64 {
        for y in 0..h {
            for x in 0..w {
                let dst = ((ib * h + y) * w + x) * 16;
                for lane in 0..16 {
                    let mut packed = 0u32;
                    for b in 0..4 {
                        let c = ib * 64 + lane * 4 + b;
                        let v = if c < in_ch {
                            src_i8[(c * h + y) * w + x].cast_unsigned()
                        } else {
                            0u8
                        };
                        packed |= u32::from(v) << (b * 8);
                    }
                    out[dst + lane] = packed;
                }
            }
        }
    }
    Ok(out)
}

/// Packs NCHW `u8` activations `[in_ch, h, w]` into Gen12 `dp4a` layout `[ceil(in_ch/64), h, w, 16]` `u32`.
pub fn pack_nchw_u8_to_dp4a_isv64(
    src_u8: &[u8],
    in_ch: usize,
    h: usize,
    w: usize,
) -> anyhow::Result<Vec<u32>> {
    ensure!(src_u8.len() == in_ch * h * w);
    let ic64 = in_ch.div_ceil(64);
    let mut out = vec![0u32; ic64 * h * w * 16];
    for ib in 0..ic64 {
        for y in 0..h {
            for x in 0..w {
                let dst = ((ib * h + y) * w + x) * 16;
                for lane in 0..16 {
                    let mut packed = 0u32;
                    for b in 0..4 {
                        let c = ib * 64 + lane * 4 + b;
                        let v = if c < in_ch {
                            src_u8[(c * h + y) * w + x]
                        } else {
                            0u8
                        };
                        packed |= u32::from(v) << (b * 8);
                    }
                    out[dst + lane] = packed;
                }
            }
        }
    }
    Ok(out)
}

// ============================================================================
// Independent FP64 Reference Oracles for Parity Verification
// ============================================================================

fn apply_act_f64(v: f64, act: L0Activation) -> f64 {
    match act {
        L0Activation::Identity => v,
        L0Activation::ReLU => v.max(0.0),
        L0Activation::SiLU => v / (1.0 + (-v).exp()),
    }
}

/// Independent FP64 reference for Conv2D with arbitrary activation and pre/post-act residual.
#[expect(
    clippy::too_many_arguments,
    clippy::similar_names,
    reason = "explicit reference Conv2D signature matching L0VisionSpec::Conv2dFused"
)]
pub fn reference_conv2d_l0_f64(
    input: &[f32],
    weights: &[f32],
    bias: &[f32],
    residual: Option<&[f32]>,
    in_ch: usize,
    out_ch: usize,
    in_h: usize,
    in_w: usize,
    kernel_size: usize,
    stride: usize,
    pad: usize,
    activation: L0Activation,
    res_mode: L0ResidualMode,
) -> anyhow::Result<Vec<f32>> {
    let out_h = (in_h + 2 * pad - kernel_size) / stride + 1;
    let out_w = (in_w + 2 * pad - kernel_size) / stride + 1;
    ensure!(input.len() == in_ch * in_h * in_w);
    ensure!(weights.len() == out_ch * in_ch * kernel_size * kernel_size);
    ensure!(bias.len() == out_ch);
    if let Some(r) = residual {
        ensure!(r.len() == out_ch * out_h * out_w);
    }
    let mut out = vec![0.0_f32; out_ch * out_h * out_w];
    for oc in 0..out_ch {
        for oy in 0..out_h {
            for ox in 0..out_w {
                let mut acc = f64::from(bias[oc]);
                for ic in 0..in_ch {
                    for ky in 0..kernel_size {
                        let iy = (oy * stride + ky).cast_signed() - pad.cast_signed();
                        if iy < 0 || iy >= in_h.cast_signed() {
                            continue;
                        }
                        for kx in 0..kernel_size {
                            let ix = (ox * stride + kx).cast_signed() - pad.cast_signed();
                            if ix < 0 || ix >= in_w.cast_signed() {
                                continue;
                            }
                            let iv = f64::from(
                                input[(ic * in_h + iy.cast_unsigned()) * in_w + ix.cast_unsigned()],
                            );
                            let wv = f64::from(
                                weights[((oc * in_ch + ic) * kernel_size + ky) * kernel_size + kx],
                            );
                            acc += iv * wv;
                        }
                    }
                }
                let oidx = (oc * out_h + oy) * out_w + ox;
                let res_v = residual.map_or(0.0_f64, |r| f64::from(r[oidx]));
                let y = match res_mode {
                    L0ResidualMode::None => apply_act_f64(acc, activation),
                    L0ResidualMode::PreAct => apply_act_f64(acc + res_v, activation),
                    L0ResidualMode::PostAct => apply_act_f64(acc, activation) + res_v,
                };
                out[oidx] = y as f32;
            }
        }
    }
    Ok(out)
}

/// Independent FP64 reference for `3×3` depthwise convolution (`stride=1, pad=1`).
#[expect(
    clippy::too_many_arguments,
    reason = "explicit reference DWConv3x3 signature matching L0VisionSpec::DepthwiseConv3x3Fused"
)]
pub fn reference_dwconv3x3_f64(
    input: &[f32],
    weights: &[f32],
    bias: &[f32],
    residual: Option<&[f32]>,
    channels: usize,
    h: usize,
    w: usize,
    activation: L0Activation,
    res_mode: L0ResidualMode,
) -> anyhow::Result<Vec<f32>> {
    ensure!(input.len() == channels * h * w);
    ensure!(weights.len() == channels * 9 && bias.len() == channels);
    let mut out = vec![0.0_f32; channels * h * w];
    for c in 0..channels {
        for oy in 0..h {
            for ox in 0..w {
                let mut acc = f64::from(bias[c]);
                for ky in 0..3 {
                    let iy = (oy + ky).cast_signed() - 1;
                    if iy < 0 || iy >= h.cast_signed() {
                        continue;
                    }
                    for kx in 0..3 {
                        let ix = (ox + kx).cast_signed() - 1;
                        if ix < 0 || ix >= w.cast_signed() {
                            continue;
                        }
                        acc +=
                            f64::from(input[(c * h + iy.cast_unsigned()) * w + ix.cast_unsigned()])
                                * f64::from(weights[c * 9 + ky * 3 + kx]);
                    }
                }
                let oidx = (c * h + oy) * w + ox;
                let res_v = residual.map_or(0.0_f64, |r| f64::from(r[oidx]));
                let y = match res_mode {
                    L0ResidualMode::None => apply_act_f64(acc, activation),
                    L0ResidualMode::PreAct => apply_act_f64(acc + res_v, activation),
                    L0ResidualMode::PostAct => apply_act_f64(acc, activation) + res_v,
                };
                out[oidx] = y as f32;
            }
        }
    }
    Ok(out)
}

/// Independent FP64 reference for SPPF 3× chained `5×5 s=1 p=2` maxpool concat `[4*C, H, W]`.
pub fn reference_sppf_maxpool5x5_f64(
    input: &[f32],
    channels: usize,
    h: usize,
    w: usize,
) -> anyhow::Result<Vec<f32>> {
    let plane = channels * h * w;
    ensure!(input.len() == plane);
    let mut out = vec![0.0_f32; 4 * plane];
    out[..plane].copy_from_slice(input);
    let mut cur = input.to_vec();
    for pass in 1..=3 {
        let mut next = vec![0.0_f32; plane];
        for c in 0..channels {
            for y in 0..h {
                for x in 0..w {
                    let mut mv = f64::NEG_INFINITY;
                    for dy in -2_isize..=2 {
                        let yy = y.cast_signed() + dy;
                        if yy < 0 || yy >= h.cast_signed() {
                            continue;
                        }
                        for dx in -2_isize..=2 {
                            let xx = x.cast_signed() + dx;
                            if xx < 0 || xx >= w.cast_signed() {
                                continue;
                            }
                            mv = mv.max(f64::from(
                                cur[(c * h + yy.cast_unsigned()) * w + xx.cast_unsigned()],
                            ));
                        }
                    }
                    next[(c * h + y) * w + x] = mv as f32;
                }
            }
        }
        out[pass * plane..(pass + 1) * plane].copy_from_slice(&next);
        cur = next;
    }
    Ok(out)
}

/// Independent FP64 reference for C2PSA spatial self-attention + `3×3` depthwise PE on `V`.
#[expect(
    clippy::too_many_arguments,
    reason = "explicit reference C2PSA signature matching SpatialSelfAttentionPeFused"
)]
pub fn reference_c2psa_attn_pe_f64(
    qkv_nchw: &[f32],
    pe_w: &[f32],
    pe_b: &[f32],
    num_heads: usize,
    dim_qk: usize,
    dim_v: usize,
    h: usize,
    w: usize,
) -> anyhow::Result<Vec<f32>> {
    let n = h * w;
    let head_ch = dim_qk * 2 + dim_v;
    let out_ch = num_heads * dim_v;
    ensure!(qkv_nchw.len() == num_heads * head_ch * n);
    ensure!(pe_w.len() == out_ch * 9 && pe_b.len() == out_ch);
    let scale = 1.0_f64 / (dim_qk as f64).sqrt();
    let mut out = vec![0.0_f32; out_ch * n];
    for head in 0..num_heads {
        let hb = head * head_ch;
        let ob = head * dim_v;
        for q in 0..n {
            let mut scores = vec![0.0_f64; n];
            let mut mx = f64::NEG_INFINITY;
            for (k, sc) in scores.iter_mut().enumerate() {
                let mut dot = 0.0_f64;
                for d in 0..dim_qk {
                    dot += f64::from(qkv_nchw[(hb + d) * n + q])
                        * f64::from(qkv_nchw[(hb + dim_qk + d) * n + k]);
                }
                *sc = dot * scale;
                mx = mx.max(*sc);
            }
            let mut sum_e = 0.0_f64;
            for sc in &mut scores {
                *sc = (*sc - mx).exp();
                sum_e += *sc;
            }
            let qy = q / w;
            let qx = q % w;
            for d in 0..dim_v {
                let vc = hb + 2 * dim_qk + d;
                let mut acc = 0.0_f64;
                for (k, &prob) in scores.iter().enumerate() {
                    acc += (prob / sum_e) * f64::from(qkv_nchw[vc * n + k]);
                }
                let oc = ob + d;
                let mut pe = f64::from(pe_b[oc]);
                for ky in 0..3 {
                    let yy = (qy + ky).cast_signed() - 1;
                    if yy < 0 || yy >= h.cast_signed() {
                        continue;
                    }
                    for kx in 0..3 {
                        let xx = (qx + kx).cast_signed() - 1;
                        if xx < 0 || xx >= w.cast_signed() {
                            continue;
                        }
                        pe += f64::from(
                            qkv_nchw[vc * n + yy.cast_unsigned() * w + xx.cast_unsigned()],
                        ) * f64::from(pe_w[oc * 9 + ky * 3 + kx]);
                    }
                }
                out[oc * n + q] = (acc + pe) as f32;
            }
        }
    }
    Ok(out)
}

/// Independent FP64 reference for `Conv2dDp4aInt8`.
#[expect(
    clippy::too_many_arguments,
    clippy::similar_names,
    reason = "explicit reference dp4a INT8 Conv2D signature"
)]
pub fn reference_conv2d_dp4a_i8_f64(
    input_i8: &[i8],
    weights_i8: &[i8],
    scale_out: &[f32],
    bias: &[f32],
    in_ch: usize,
    out_ch: usize,
    in_h: usize,
    in_w: usize,
    kernel_size: usize,
    stride: usize,
    pad: usize,
    activation: L0Activation,
) -> anyhow::Result<Vec<f32>> {
    let out_h = (in_h + 2 * pad - kernel_size) / stride + 1;
    let out_w = (in_w + 2 * pad - kernel_size) / stride + 1;
    ensure!(input_i8.len() == in_ch * in_h * in_w);
    ensure!(weights_i8.len() == out_ch * in_ch * kernel_size * kernel_size);
    ensure!(scale_out.len() == out_ch && bias.len() == out_ch);
    let mut out = vec![0.0_f32; out_ch * out_h * out_w];
    for oc in 0..out_ch {
        for oy in 0..out_h {
            for ox in 0..out_w {
                let mut acc_i: i64 = 0;
                for ic in 0..in_ch {
                    for ky in 0..kernel_size {
                        let iy = (oy * stride + ky).cast_signed() - pad.cast_signed();
                        if iy < 0 || iy >= in_h.cast_signed() {
                            continue;
                        }
                        for kx in 0..kernel_size {
                            let ix = (ox * stride + kx).cast_signed() - pad.cast_signed();
                            if ix < 0 || ix >= in_w.cast_signed() {
                                continue;
                            }
                            let iv = i64::from(
                                input_i8
                                    [(ic * in_h + iy.cast_unsigned()) * in_w + ix.cast_unsigned()],
                            );
                            let wv = i64::from(
                                weights_i8
                                    [((oc * in_ch + ic) * kernel_size + ky) * kernel_size + kx],
                            );
                            acc_i += iv * wv;
                        }
                    }
                }
                let f = (acc_i as f64) * f64::from(scale_out[oc]) + f64::from(bias[oc]);
                out[(oc * out_h + oy) * out_w + ox] = apply_act_f64(f, activation) as f32;
            }
        }
    }
    Ok(out)
}

/// Independent FP64 reference for `BgrLetterboxStem` (bilinear letterbox resize + RGB swap + `/255.0`
/// + stem Conv2D + activation).
#[expect(
    clippy::too_many_arguments,
    clippy::similar_names,
    clippy::cast_sign_loss,
    reason = "explicit reference signature matching L0VisionSpec::BgrLetterboxStem with non-negative indices"
)]
pub fn reference_bgr_letterbox_stem_f64(
    src_bgr: &[u8],
    weights_oihw: &[f32],
    bias: &[f32],
    src_h: usize,
    src_w: usize,
    dst_h: usize,
    dst_w: usize,
    out_ch: usize,
    kernel_size: usize,
    stride: usize,
    pad: usize,
    pad_value: u8,
    activation: L0Activation,
) -> anyhow::Result<Vec<f32>> {
    ensure!(src_bgr.len() == src_h * src_w * 3);
    let scale = (dst_w as f64 / src_w as f64).min(dst_h as f64 / src_h as f64);
    #[expect(
        clippy::cast_sign_loss,
        reason = "src_w/src_h/scale are strictly positive"
    )]
    let lb_w = ((src_w as f64 * scale).round() as usize).clamp(1, dst_w);
    #[expect(
        clippy::cast_sign_loss,
        reason = "src_w/src_h/scale are strictly positive"
    )]
    let lb_h = ((src_h as f64 * scale).round() as usize).clamp(1, dst_h);
    let inv_sx = src_w as f64 / lb_w as f64;
    let inv_sy = src_h as f64 / lb_h as f64;
    let pad_f = f64::from(pad_value) / 255.0;
    let plane = dst_h * dst_w;
    let mut rgb = vec![pad_f as f32; 3 * plane];
    for iy in 0..lb_h {
        let fy = ((iy as f64 + 0.5) * inv_sy - 0.5).clamp(0.0, (src_h - 1) as f64);
        let y0 = fy.floor() as usize;
        let y1 = (y0 + 1).min(src_h - 1);
        let wy = fy - y0 as f64;
        let iwy = 1.0 - wy;
        for ix in 0..lb_w {
            let fx = ((ix as f64 + 0.5) * inv_sx - 0.5).clamp(0.0, (src_w - 1) as f64);
            let x0 = fx.floor() as usize;
            let x1 = (x0 + 1).min(src_w - 1);
            let wx = fx - x0 as f64;
            let iwx = 1.0 - wx;
            let o00 = (y0 * src_w + x0) * 3;
            let o01 = (y0 * src_w + x1) * 3;
            let o10 = (y1 * src_w + x0) * 3;
            let o11 = (y1 * src_w + x1) * 3;
            let w00 = iwy * iwx;
            let w01 = iwy * wx;
            let w10 = wy * iwx;
            let w11 = wy * wx;
            let b = (w00 * f64::from(src_bgr[o00])
                + w01 * f64::from(src_bgr[o01])
                + w10 * f64::from(src_bgr[o10])
                + w11 * f64::from(src_bgr[o11]))
                / 255.0;
            let g = (w00 * f64::from(src_bgr[o00 + 1])
                + w01 * f64::from(src_bgr[o01 + 1])
                + w10 * f64::from(src_bgr[o10 + 1])
                + w11 * f64::from(src_bgr[o11 + 1]))
                / 255.0;
            let r = (w00 * f64::from(src_bgr[o00 + 2])
                + w01 * f64::from(src_bgr[o01 + 2])
                + w10 * f64::from(src_bgr[o10 + 2])
                + w11 * f64::from(src_bgr[o11 + 2]))
                / 255.0;
            let p = iy * dst_w + ix;
            rgb[p] = r as f32;
            rgb[plane + p] = g as f32;
            rgb[2 * plane + p] = b as f32;
        }
    }
    reference_conv2d_l0_f64(
        &rgb,
        weights_oihw,
        bias,
        None,
        3,
        out_ch,
        dst_h,
        dst_w,
        kernel_size,
        stride,
        pad,
        activation,
        L0ResidualMode::None,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "exercises all eleven L0VisionSpec emission variants"
    )]
    fn level_zero_cnn_lowering_covers_all_yolo_and_dp4a_ops() {
        let nuc = TargetSpec::from_preset("nuc-iris-xe").expect("nuc-iris-xe");
        let specs = [
            L0VisionSpec::Conv2dFused {
                in_ch: 3,
                out_ch: 16,
                in_h: 640,
                in_w: 640,
                kernel_size: 3,
                stride: 2,
                pad: 1,
                activation: L0Activation::SiLU,
                residual: L0ResidualMode::None,
                in_nchw_f32: true,
                dtype: VisionDType::F16,
                accumulate_f32: true,
            },
            L0VisionSpec::Conv2dFused {
                in_ch: 64,
                out_ch: 64,
                in_h: 80,
                in_w: 80,
                kernel_size: 3,
                stride: 1,
                pad: 1,
                activation: L0Activation::SiLU,
                residual: L0ResidualMode::PostAct,
                in_nchw_f32: false,
                dtype: VisionDType::F16,
                accumulate_f32: false,
            },
            L0VisionSpec::Conv2dFused {
                in_ch: 256,
                out_ch: 64,
                in_h: 80,
                in_w: 80,
                kernel_size: 1,
                stride: 1,
                pad: 0,
                activation: L0Activation::SiLU,
                residual: L0ResidualMode::None,
                in_nchw_f32: false,
                dtype: VisionDType::F16,
                accumulate_f32: false,
            },
            L0VisionSpec::DepthwiseConv3x3Fused {
                channels: 64,
                in_h: 80,
                in_w: 80,
                activation: L0Activation::SiLU,
                residual: L0ResidualMode::None,
                dtype: VisionDType::F16,
            },
            L0VisionSpec::SppfMaxPool5x5Fused {
                channels: 128,
                height: 20,
                width: 20,
                dtype: VisionDType::F16,
            },
            L0VisionSpec::NearestUpsample2x {
                channels: 256,
                in_h: 20,
                in_w: 20,
                dtype: VisionDType::F16,
            },
            L0VisionSpec::SpatialSelfAttentionPeFused {
                num_heads: 2,
                dim_qk: 32,
                dim_v: 64,
                height: 20,
                width: 20,
                dtype: VisionDType::F16,
            },
            L0VisionSpec::Yolo11DetectHead {
                num_classes: 36,
                num_kpts: 4,
                reg_max: 16,
                h0: 80,
                w0: 80,
                dtype: VisionDType::F16,
            },
            L0VisionSpec::Yolo26E2eScoreMax {
                num_classes: 27,
                h0: 80,
                w0: 80,
                dtype: VisionDType::F16,
            },
            L0VisionSpec::Yolo26E2eTopK300Gather {
                num_classes: 27,
                num_kpts: 4,
                top_k: 300,
                h0: 80,
                w0: 80,
                dtype: VisionDType::F16,
            },
            L0VisionSpec::Conv2dDp4aInt8 {
                in_ch: 256,
                out_ch: 64,
                in_h: 80,
                in_w: 80,
                kernel_size: 1,
                stride: 1,
                pad: 0,
                activation: L0Activation::SiLU,
            },
            L0VisionSpec::BgrLetterboxStem {
                src_h: 1080,
                src_w: 1440,
                dst_h: 704,
                dst_w: 960,
                out_ch: 16,
                kernel_size: 3,
                stride: 2,
                pad: 1,
                pad_value: 114,
                activation: L0Activation::ReLU,
                dtype: VisionDType::F16,
                out_dp4a_u8: false,
            },
            L0VisionSpec::BgrLetterboxStem {
                src_h: 1080,
                src_w: 1440,
                dst_h: 960,
                dst_w: 1280,
                out_ch: 32,
                kernel_size: 6,
                stride: 4,
                pad: 1,
                pad_value: 114,
                activation: L0Activation::ReLU,
                dtype: VisionDType::F32,
                out_dp4a_u8: true,
            },
            L0VisionSpec::Conv2dDp4aU8 {
                in_ch: 48,
                out_ch: 48,
                in_h: 88,
                in_w: 120,
                kernel_size: 3,
                stride: 1,
                pad: 1,
                activation: L0Activation::ReLU,
                has_residual: true,
            },
            L0VisionSpec::BilinearUpsampleAddDp4aU8 {
                channels: 48,
                in_h: 44,
                in_w: 60,
            },
            L0VisionSpec::Fsv16ToDp4aU8 {
                channels: 32,
                height: 240,
                width: 320,
                dtype: VisionDType::F32,
            },
            L0VisionSpec::HeadConv1x1NchwF32 {
                in_ch: 32,
                out_ch: 5,
                height: 88,
                width: 120,
                in_dp4a_u8: true,
                in_dtype: VisionDType::F16,
            },
            L0VisionSpec::BayerRg8LetterboxStem {
                src_h: 1080,
                src_w: 1440,
                dst_h: 704,
                dst_w: 960,
                out_ch: 16,
                kernel_size: 3,
                stride: 2,
                pad: 1,
                pad_value: 114,
                activation: L0Activation::ReLU,
                dtype: VisionDType::F16,
                out_dp4a_u8: false,
            },
            L0VisionSpec::BayerRg8LetterboxStem {
                src_h: 1080,
                src_w: 1440,
                dst_h: 960,
                dst_w: 1280,
                out_ch: 32,
                kernel_size: 6,
                stride: 4,
                pad: 1,
                pad_value: 114,
                activation: L0Activation::ReLU,
                dtype: VisionDType::F32,
                out_dp4a_u8: true,
            },
            L0VisionSpec::FpnPeakExtract {
                p3_h: 88,
                p3_w: 120,
                p4_h: 44,
                p4_w: 60,
                max_k: 4,
                patch_size: 64,
                local_max_3x3: true,
                use_softplus: false,
            },
        ];

        for spec in &specs {
            let emitted = emit_level_zero_cnn(spec, &nuc).expect("emit L0 CNN");
            assert!(emitted.source.contains(&emitted.entry_symbol));
            assert!(emitted.launch_grid.iter().all(|&d| d > 0));
            assert!(emitted.launch_block.iter().all(|&d| d > 0));
        }
    }
}
