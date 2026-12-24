//! Vision compute kernel specifications, Vulkan GLSL 4.60 lowering tuned for integrated
//! GPUs (e.g. Intel NUC Iris Xe Gen12 Xe-LP without `VK_KHR_cooperative_matrix`), and
//! independent FP64 CPU reference implementations for numerical parity verification.
//!
//! **Unified core spatial operators**: Generic portable 2D/4D spatial ML operators
//! (`laminar_conv2d_nchw_f32`, `laminar_dwconv2d_nchw_f32`, `laminar_maxpool2d_nchw_f32`,
//! `laminar_bilinear_resize_add_nchw_f32`, `laminar_softmax2d_spatial_f32`) now live directly in
//! Laminar's core `BlockIr` (`stdlib/core/spatial.lam`) and compile across CUDA, Metal, Vulkan,
//! Keel, Level Zero, and pure-Rust CPU/FP64 without requiring the `vision` Cargo feature.
//! This legacy `vision` module remains 100% backwards-compatible for specialized Intel Iris Xe
//! Vulkan / `fsv16` / Winograd / VA-API callers.
//!
//! Covers the full folded `PatchKeypointNet` two-stage keypoint refiner pipeline:
//! 1. [`VisionKernelSpec::Conv2d3x3Fused`] — fused 3x3 (or 1x1) Conv2D + bias + optional
//!    residual add + optional ReLU with SLM input-halo tiling and 4-channel vector blocking.
//! 2. [`VisionKernelSpec::BilinearUpsampleAdd`] — 2x bilinear upsample (`align_corners=false`)
//!    fused with lateral skip addition.
//! 3. [`VisionKernelSpec::Dsnt2dSoftArgmax`] — numerically stable FP32 2D spatial softmax,
//!    subpixel expectation `corners [K, C, 2]`, and spatial variance `var [K, C, 2]`.
//! 4. [`VisionKernelSpec::WarpProjectiveCrop`] — fused 2-frame `[I_t, I_{t-1}]` `projective homography`
//!    projective bilinear crop directly from unified `u8` BGR frames to `[K, 6, H, W]` RGB.
//! 5. [`VisionKernelSpec::GapGmpMlp`] — fused `GAP + GMP` + 2-layer semantic MLP head.
//! 6. [`VisionKernelSpec::BgrToNv12`] — zero-CPU `u8` BGR → NV12 color conversion for VA-API.

use std::fmt::Write as _;

use anyhow::{bail, ensure};
use serde::{Deserialize, Serialize};

use laminar_core::{
    dsl::{EmittedKernelSource, TargetArch},
    target::TargetSpec,
};

/// Memory layout for 4D vision activation tensors.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum VisionLayout {
    /// Planar channel-first layout `[B, C, H, W]` (PyTorch default).
    #[default]
    Nchw,
    /// Vectorized 4-channel-aligned channel-last layout `[B, H, W, C_pad]` (`C_pad = ceil(C/4)*4`),
    /// enabling aligned 64-bit `f16vec4` / 128-bit `vec4` SSBO loads/stores.
    Nhwc,
    /// Intel Gen12 subgroup-tiled `b_fs_yx_fsv16` layout `[B, ceil(C/16), H, W, 16]`:
    /// 16 output channels mapped across SIMD16 lanes sharing input pixels via `subgroupBroadcast`
    /// (`mad acc, w, x<0;1,0>` zero-cycle source regioning on Xe-LP, `0:0` spills).
    Fsv16,
    /// Same `[B, ceil(C/16), H, W, 16]` activation layout as [`Self::Fsv16`], using fused
    /// register-resident Winograd `F(2x2, 3x3)` for eligible stride-1 3x3 convolutions
    /// (`in_ch >= 32`, `in_ch % 16 == 0`, `out_ch % 16 == 0`, even `H, W`).
    Fsv16Winograd,
}

impl VisionLayout {
    /// Returns the Vulkan 1.3 `requiredSubgroupSize` hint for this layout, if any.
    #[must_use]
    pub const fn required_subgroup_size(self) -> Option<u32> {
        match self {
            Self::Fsv16 | Self::Fsv16Winograd => Some(16),
            Self::Nchw | Self::Nhwc => None,
        }
    }

    /// Returns `true` for the two `fsv16` subgroup-tiled layouts.
    #[must_use]
    pub const fn is_fsv16(self) -> bool {
        matches!(self, Self::Fsv16 | Self::Fsv16Winograd)
    }
}

/// Returns `true` when a `Conv2d3x3Fused` layer qualifies for fused Winograd `F(2x2, 3x3)` in `fsv16`.
#[must_use]
pub const fn is_winograd_fsv16_eligible(
    kernel_size: usize,
    stride: usize,
    pad: usize,
    in_ch: usize,
    out_ch: usize,
    out_height: usize,
    out_width: usize,
) -> bool {
    kernel_size == 3
        && stride == 1
        && pad == 1
        && in_ch >= 32
        && in_ch.is_multiple_of(16)
        && out_ch.is_multiple_of(16)
        && out_height >= 2
        && out_width >= 2
        && out_height.is_multiple_of(2)
        && out_width.is_multiple_of(2)
}

/// Floating-point storage precision for vision compute kernels.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum VisionDType {
    /// IEEE-754 32-bit float (`float`).
    F32,
    /// IEEE-754 16-bit float (`float16_t` via `GL_EXT_shader_16bit_storage`).
    F16,
}

impl VisionDType {
    /// Size of a single scalar element in bytes.
    #[must_use]
    pub const fn elem_bytes(self) -> usize {
        match self {
            Self::F32 => 4,
            Self::F16 => 2,
        }
    }

    /// Short lowercase identifier.
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::F32 => "f32",
            Self::F16 => "f16",
        }
    }

    /// GLSL scalar type name.
    #[must_use]
    pub const fn glsl_scalar(self) -> &'static str {
        match self {
            Self::F32 => "float",
            Self::F16 => "float16_t",
        }
    }

    /// GLSL 4-wide vector type name.
    #[must_use]
    pub const fn glsl_vec4(self) -> &'static str {
        match self {
            Self::F32 => "vec4",
            Self::F16 => "f16vec4",
        }
    }
}

/// Declarative specification for a Laminar vision compute kernel.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "op", rename_all = "snake_case")]
pub enum VisionKernelSpec {
    /// Fused NCHW 3x3 (or 1x1) Conv2D + bias + optional residual add + optional ReLU.
    ///
    /// Covers all folded `RepConv`, `ResBlock3x3`, `ConvBNReLU`, lateral 1x1 projections,
    /// and DSNT logit projections in `PatchKeypointNet`.
    Conv2d3x3Fused {
        /// Input channels (`C_in`).
        in_ch: usize,
        /// Output channels (`C_out`).
        out_ch: usize,
        /// Input spatial height (`H_in`).
        in_h: usize,
        /// Input spatial width (`W_in`).
        in_w: usize,
        /// Spatial kernel size (`3` for 3x3 or `1` for 1x1).
        kernel_size: usize,
        /// Spatial stride (`1` or `2`).
        stride: usize,
        /// Zero-padding on each side (`1` for 3x3, `0` for 1x1).
        pad: usize,
        /// Apply ReLU activation after bias (and optional residual add).
        relu: bool,
        /// Fuse elementwise residual tensor addition before activation.
        has_residual: bool,
        /// When `true` (requires `out_ch % 4 == 0`), weights are packed as
        /// `[out_ch / 4, in_ch, kh, kw, 4]` for single-instruction `vec4`/`f16vec4` loads.
        /// When `false`, weights use standard PyTorch OIHW `[out_ch, in_ch, kh, kw]`.
        packed_oc4: bool,
        /// Tensor storage precision (`F32` or `F16`).
        dtype: VisionDType,
        /// Accumulate dot products in FP32 even when `dtype == F16` (`false` enables full
        /// native FP16 FMA throughput on Intel Iris Xe).
        accumulate_f32: bool,
    },
    /// 2x bilinear upsample (`align_corners = false`) fused with lateral skip addition.
    BilinearUpsampleAdd {
        /// Channel count (`C`).
        channels: usize,
        /// Low-resolution input height (`H_in`; output is `2 * H_in`).
        in_h: usize,
        /// Low-resolution input width (`W_in`; output is `2 * W_in`).
        in_w: usize,
        /// Tensor storage precision (`F32` or `F16`).
        dtype: VisionDType,
    },
    /// 2D Differentiable Spatial-to-Numerical Transform (`[K, C, H, W]` → `corners [K, C, 2]` + `var [K, C, 2]`).
    ///
    /// Softmax, expectation, and variance are always accumulated in FP32 for subpixel accuracy.
    Dsnt2dSoftArgmax {
        /// Number of keypoints / corner heatmaps (`C`, e.g. `4` for LU/LD/RD/RU).
        num_keypoints: usize,
        /// Heatmap height (`H`, e.g. `16` or `32`).
        height: usize,
        /// Heatmap width (`W`, e.g. `16` or `32`).
        width: usize,
        /// Input logit storage precision (`F32` or `F16`); outputs are always FP32.
        dtype: VisionDType,
    },
    /// Projective `projective homography` 2-frame `[I_t, I_{t-1}]` bilinear crop from unified `u8` BGR memory
    /// into `[K, 6, out_h, out_w]` RGB `[0, 1]`.
    WarpProjectiveCrop {
        /// Output crop height (e.g. `64`).
        out_h: usize,
        /// Output crop width (e.g. `64`).
        out_w: usize,
        /// Output crop tensor storage precision (`F32` or `F16`).
        dtype: VisionDType,
    },
    /// Fused `GAP + GMP` spatial pooling + 2-layer ReLU semantic MLP head
    /// (`[K, C, H, W]` → `[K, out_dim]` FP32 logits).
    GapGmpMlp {
        /// Input bottleneck channels (`C`, e.g. `96`).
        in_ch: usize,
        /// Spatial height (`H`, e.g. `4`).
        height: usize,
        /// Spatial width (`W`, e.g. `4`).
        width: usize,
        /// Hidden MLP dimension (e.g. `96`).
        hidden: usize,
        /// Output logit count (e.g. `15` for present + color + pattern + size).
        out_dim: usize,
        /// Input & weight storage precision (`F32` or `F16`); outputs are always FP32.
        dtype: VisionDType,
    },
    /// Zero-CPU `u8` BGR → NV12 (BT.601 Y + interleaved UV) conversion for VA-API encoding.
    BgrToNv12 {
        /// Frame width (must be a multiple of 4).
        width: usize,
        /// Frame height (must be even).
        height: usize,
    },
}

impl VisionKernelSpec {
    /// Output spatial height for conv/upsample ops, or nominal height for other ops.
    #[must_use]
    pub const fn output_hw(&self) -> (usize, usize) {
        match self {
            Self::Conv2d3x3Fused {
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
            Self::BilinearUpsampleAdd { in_h, in_w, .. } => (*in_h * 2, *in_w * 2),
            Self::Dsnt2dSoftArgmax { height, width, .. }
            | Self::GapGmpMlp { height, width, .. }
            | Self::BgrToNv12 { height, width } => (*height, *width),
            Self::WarpProjectiveCrop { out_h, out_w, .. } => (*out_h, *out_w),
        }
    }

    /// Number of SSBO descriptor bindings (`set = 0, binding = 0..N`) expected by the emitted shader.
    #[must_use]
    pub const fn num_bindings(&self) -> u32 {
        match self {
            Self::Conv2d3x3Fused { has_residual, .. } => {
                if *has_residual {
                    5 // in, weight, bias, residual, out
                } else {
                    4 // in, weight, bias, out
                }
            }
            Self::BilinearUpsampleAdd { .. }
            | Self::Dsnt2dSoftArgmax { .. }
            | Self::BgrToNv12 { .. } => 3,
            Self::WarpProjectiveCrop { .. } => 4, // frame_t, frame_prev, h_inv, out
            Self::GapGmpMlp { .. } => 6,          // in, w1, b1, w2, b2, out
        }
    }

    /// Size of the push constant block in bytes.
    #[must_use]
    pub const fn push_constant_bytes(&self) -> u32 {
        match self {
            Self::Conv2d3x3Fused { .. }
            | Self::BilinearUpsampleAdd { .. }
            | Self::Dsnt2dSoftArgmax { .. }
            | Self::GapGmpMlp { .. } => 4, // uint batch
            Self::WarpProjectiveCrop { .. } | Self::BgrToNv12 { .. } => 16, // 4 x uint
        }
    }

    /// Canonical kernel identifier string.
    #[must_use]
    pub fn kernel_name(&self) -> String {
        match self {
            Self::Conv2d3x3Fused {
                in_ch,
                out_ch,
                in_h,
                in_w,
                kernel_size,
                stride,
                relu,
                has_residual,
                packed_oc4,
                dtype,
                accumulate_f32,
                ..
            } => format!(
                "vision_conv{kernel_size}x{kernel_size}_c{in_ch}to{out_ch}_{in_h}x{in_w}_s{stride}{}{}{}{}_{}",
                if *has_residual { "_res" } else { "" },
                if *relu { "_relu" } else { "" },
                if *packed_oc4 { "_oc4" } else { "" },
                if *dtype == VisionDType::F16 && *accumulate_f32 {
                    "_acc32"
                } else {
                    ""
                },
                dtype.label(),
            ),
            Self::BilinearUpsampleAdd {
                channels,
                in_h,
                in_w,
                dtype,
            } => format!(
                "vision_bilinear2x_add_c{channels}_{in_h}x{in_w}_{}",
                dtype.label()
            ),
            Self::Dsnt2dSoftArgmax {
                num_keypoints,
                height,
                width,
                dtype,
            } => format!(
                "vision_dsnt2d_k{num_keypoints}_{height}x{width}_{}",
                dtype.label()
            ),
            Self::WarpProjectiveCrop {
                out_h,
                out_w,
                dtype,
            } => format!("vision_warp_hrect_{out_h}x{out_w}_{}", dtype.label()),
            Self::GapGmpMlp {
                in_ch,
                hidden,
                out_dim,
                dtype,
                ..
            } => format!(
                "vision_gap_gmp_mlp_{in_ch}to{hidden}to{out_dim}_{}",
                dtype.label()
            ),
            Self::BgrToNv12 { width, height } => format!("vision_bgr_to_nv12_{width}x{height}"),
        }
    }

    /// Computes dispatch workgroup counts `[gx, gy, gz]` for a given runtime batch size `batch`
    /// under planar [`VisionLayout::Nchw`].
    #[must_use]
    pub fn workgroups_for_batch(&self, batch: u32) -> [u32; 3] {
        self.workgroups_for_batch_with_layout(batch, VisionLayout::Nchw)
    }

    /// Computes dispatch workgroup counts `[gx, gy, gz]` for a given runtime batch size `batch`
    /// and [`VisionLayout`].
    #[must_use]
    #[expect(
        clippy::too_many_lines,
        reason = "computes grid dimensions across NCHW, NHWC, fsv16, and Winograd fsv16 layouts"
    )]
    pub fn workgroups_for_batch_with_layout(&self, batch: u32, layout: VisionLayout) -> [u32; 3] {
        let batch = batch.max(1);
        if layout.is_fsv16() {
            return match self {
                Self::Conv2d3x3Fused {
                    in_ch,
                    out_ch,
                    kernel_size,
                    stride,
                    pad,
                    ..
                } => {
                    let (out_h, out_w) = self.output_hw();
                    let oc16 = out_ch.div_ceil(16) as u32;
                    if layout == VisionLayout::Fsv16Winograd
                        && is_winograd_fsv16_eligible(
                            *kernel_size,
                            *stride,
                            *pad,
                            *in_ch,
                            *out_ch,
                            out_h,
                            out_w,
                        )
                    {
                        let tiles_x = (out_w / 2) as u32;
                        let tiles_y = (out_h / 2) as u32;
                        let sg_y = tiles_y.min(4);
                        [tiles_x, tiles_y.div_ceil(sg_y), batch * oc16]
                    } else {
                        let (sg_y, reg_w) =
                            conv_fsv16_tile_geometry(out_h, out_w, *stride, *kernel_size);
                        let gx = (out_w as u32).div_ceil(reg_w);
                        let gy = (out_h as u32).div_ceil(sg_y);
                        [gx, gy, batch * oc16]
                    }
                }
                Self::BilinearUpsampleAdd { channels, .. } => {
                    let (out_h, out_w) = self.output_hw();
                    let c16 = channels.div_ceil(16) as u32;
                    let sg_y = (out_h as u32).min(4);
                    [out_w as u32, (out_h as u32).div_ceil(sg_y), batch * c16]
                }
                Self::Dsnt2dSoftArgmax { num_keypoints, .. } => {
                    [batch * (*num_keypoints as u32), 1, 1]
                }
                Self::WarpProjectiveCrop { out_h, out_w, .. } => [
                    (*out_w as u32).div_ceil(8),
                    (*out_h as u32).div_ceil(8),
                    batch,
                ],
                Self::GapGmpMlp { .. } => [batch, 1, 1],
                Self::BgrToNv12 { width, height } => {
                    let blocks_x = (*width as u32) / 4;
                    let blocks_y = (*height as u32) / 2;
                    [blocks_x.div_ceil(16), blocks_y.div_ceil(8), 1]
                }
            };
        }
        if layout == VisionLayout::Nhwc {
            return match self {
                Self::Conv2d3x3Fused { out_ch, stride, .. } => {
                    let (out_h, out_w) = self.output_hw();
                    let (tw, th, tz, reg_h, reg_w) =
                        conv_nhwc_tile_geometry(out_h, out_w, *out_ch, *stride);
                    let gx = (out_w as u32).div_ceil(tw * reg_w);
                    let gy = (out_h as u32).div_ceil(th * reg_h);
                    let oc_groups = (out_ch.div_ceil(4) as u32).div_ceil(tz);
                    [gx, gy, batch * oc_groups]
                }
                Self::BilinearUpsampleAdd { channels, .. } => {
                    let (out_h, out_w) = self.output_hw();
                    let lw = (out_w as u32).min(8);
                    let lh = (out_h as u32).min(8);
                    let c4 = channels.div_ceil(4) as u32;
                    [
                        (out_w as u32).div_ceil(lw),
                        (out_h as u32).div_ceil(lh),
                        batch * c4,
                    ]
                }
                Self::Dsnt2dSoftArgmax { num_keypoints, .. } => {
                    if *num_keypoints == 4 {
                        [batch, 1, 1]
                    } else {
                        [batch * (*num_keypoints as u32), 1, 1]
                    }
                }
                Self::WarpProjectiveCrop { out_h, out_w, .. } => [
                    (*out_w as u32).div_ceil(8),
                    (*out_h as u32).div_ceil(8),
                    batch,
                ],
                Self::GapGmpMlp { .. } => [batch, 1, 1],
                Self::BgrToNv12 { width, height } => {
                    let blocks_x = (*width as u32) / 4;
                    let blocks_y = (*height as u32) / 2;
                    [blocks_x.div_ceil(16), blocks_y.div_ceil(8), 1]
                }
            };
        }
        match self {
            Self::Conv2d3x3Fused {
                out_ch,
                packed_oc4,
                kernel_size,
                ..
            } => {
                let (out_h, out_w) = self.output_hw();
                let (tw, th, tz, oc_vec, reg_h, reg_w) =
                    conv_tile_geometry(out_h, out_w, *out_ch, *kernel_size, *packed_oc4);
                let gx = (out_w as u32).div_ceil(tw * reg_w);
                let gy = (out_h as u32).div_ceil(th * reg_h);
                let oc_groups = (out_ch.div_ceil(oc_vec) as u32).div_ceil(tz);
                [gx, gy, batch * oc_groups]
            }
            Self::BilinearUpsampleAdd { channels, .. } => {
                let (out_h, out_w) = self.output_hw();
                let lw = (out_w as u32).min(8);
                let lh = (out_h as u32).min(8);
                [
                    (out_w as u32).div_ceil(lw),
                    (out_h as u32).div_ceil(lh),
                    batch * (*channels as u32),
                ]
            }
            Self::Dsnt2dSoftArgmax { num_keypoints, .. } => [batch * (*num_keypoints as u32), 1, 1],
            Self::WarpProjectiveCrop { out_h, out_w, .. } => [
                (*out_w as u32).div_ceil(8),
                (*out_h as u32).div_ceil(8),
                batch,
            ],
            Self::GapGmpMlp { .. } => [batch, 1, 1],
            Self::BgrToNv12 { width, height } => {
                let blocks_x = (*width as u32) / 4;
                let blocks_y = (*height as u32) / 2;
                [blocks_x.div_ceil(16), blocks_y.div_ceil(8), 1]
            }
        }
    }

    /// Validates static kernel parameters.
    pub fn validate(&self) -> anyhow::Result<()> {
        match self {
            Self::Conv2d3x3Fused {
                in_ch,
                out_ch,
                in_h,
                in_w,
                kernel_size,
                stride,
                pad,
                packed_oc4,
                ..
            } => {
                ensure!(*in_ch > 0 && *out_ch > 0, "channels must be > 0");
                ensure!(*in_h > 0 && *in_w > 0, "spatial dims must be > 0");
                ensure!(
                    *kernel_size == 1 || *kernel_size == 3,
                    "kernel_size must be 1 or 3 (got {kernel_size})"
                );
                ensure!(
                    *stride == 1 || *stride == 2,
                    "stride must be 1 or 2 (got {stride})"
                );
                ensure!(
                    *in_h + 2 * *pad >= *kernel_size && *in_w + 2 * *pad >= *kernel_size,
                    "padded input smaller than kernel"
                );
                if *packed_oc4 {
                    ensure!(
                        out_ch.is_multiple_of(4),
                        "packed_oc4 requires out_ch ({out_ch}) divisible by 4"
                    );
                }
            }
            Self::BilinearUpsampleAdd {
                channels,
                in_h,
                in_w,
                ..
            } => {
                ensure!(
                    *channels > 0 && *in_h > 0 && *in_w > 0,
                    "BilinearUpsampleAdd dims must be > 0"
                );
            }
            Self::Dsnt2dSoftArgmax {
                num_keypoints,
                height,
                width,
                ..
            } => {
                ensure!(
                    *num_keypoints > 0 && *height > 0 && *width > 0,
                    "Dsnt2dSoftArgmax dims must be > 0"
                );
            }
            Self::WarpProjectiveCrop { out_h, out_w, .. } => {
                ensure!(*out_h > 0 && *out_w > 0, "crop dims must be > 0");
            }
            Self::GapGmpMlp {
                in_ch,
                height,
                width,
                hidden,
                out_dim,
                ..
            } => {
                ensure!(
                    *in_ch > 0 && *height > 0 && *width > 0 && *hidden > 0 && *out_dim > 0,
                    "GapGmpMlp dims must be > 0"
                );
                ensure!(
                    *in_ch <= 256 && *hidden <= 256 && *out_dim <= 256,
                    "GapGmpMlp dims exceed single-workgroup SLM budget (max 256)"
                );
            }
            Self::BgrToNv12 { width, height } => {
                ensure!(
                    *width > 0 && width.is_multiple_of(4),
                    "BgrToNv12 width ({width}) must be > 0 and divisible by 4"
                );
                ensure!(
                    *height > 0 && height.is_multiple_of(2),
                    "BgrToNv12 height ({height}) must be > 0 and even"
                );
            }
        }
        Ok(())
    }
}

/// Picks `(wg_x, wg_y, wg_z, oc_vec, reg_h, reg_w)` tuned for Iris Xe Gen12 Xe-LP
/// (SIMD16 subgroups, L1-resident register-blocked 2x2 spatial x 4 OC tiles, zero SLM barriers).
const fn conv_tile_geometry(
    out_height: usize,
    out_width: usize,
    out_ch: usize,
    _kernel_size: usize,
    packed_oc4: bool,
) -> (u32, u32, u32, usize, u32, u32) {
    let oc_vec = if out_ch.is_multiple_of(4) { 4 } else { 1 };
    if packed_oc4 && oc_vec == 4 {
        let oc_groups = out_ch / 4;
        if out_width >= 16
            && out_height >= 16
            && out_width.is_multiple_of(2)
            && out_height.is_multiple_of(2)
        {
            // 8x8 threads x 2x2 spatial = 16x16 outputs per workgroup (64 threads = 4 SIMD16 waves)
            return (8, 8, 1, 4, 2, 2);
        }
        if out_width >= 8
            && out_height >= 8
            && out_width.is_multiple_of(2)
            && out_height.is_multiple_of(2)
        {
            // 4x4 threads x 2x2 spatial = 8x8 outputs, tz=2 (32 threads = 2 SIMD16 waves)
            let tz = if oc_groups >= 2 { 2 } else { 1 };
            return (4, 4, tz, 4, 2, 2);
        }
        if out_width >= 4 && out_height >= 4 && out_width.is_multiple_of(2) {
            // 2x4 threads x 1x2 spatial = 4x4 outputs, tz=2 (16 threads = 1 SIMD16 wave, max wave count on 4x4!)
            let tz = if oc_groups >= 2 { 2 } else { 1 };
            return (2, 4, tz, 4, 1, 2);
        }
    }
    if out_width >= 8 && out_height >= 8 {
        (8, 8, 1, oc_vec, 1, 1)
    } else if out_width >= 4 && out_height >= 4 {
        let oc_groups = out_ch.div_ceil(oc_vec);
        let tz = if oc_groups >= 4 { 4 } else { 1 };
        (4, 4, tz, oc_vec, 1, 1)
    } else {
        (out_width as u32, out_height as u32, 1, oc_vec, 1, 1)
    }
}

/// Picks `(wg_x, wg_y, wg_z, reg_h, reg_w)` for vectorized NHWC `f16vec4`/`vec4` Conv2D on Iris Xe.
///
/// Uses `2x2` spatial register blocking with single-vector weight streaming for `stride == 1`
/// (`out >= 8x8`, 4x weight reuse) and `1x2` spatial blocking for `stride == 2` / `4x4` layers
/// to maximize SIMD16 occupancy with zero GRF spills on Intel Gen12 Xe-LP.
const fn conv_nhwc_tile_geometry(
    out_height: usize,
    out_width: usize,
    out_ch: usize,
    stride: usize,
) -> (u32, u32, u32, u32, u32) {
    let oc_groups = out_ch.div_ceil(4);
    if stride == 1
        && out_width >= 16
        && out_height >= 16
        && out_width.is_multiple_of(2)
        && out_height.is_multiple_of(2)
    {
        (8, 8, 1, 2, 2)
    } else if stride == 1
        && out_width >= 8
        && out_height >= 8
        && out_width.is_multiple_of(2)
        && out_height.is_multiple_of(2)
    {
        let tz = if oc_groups >= 2 { 2 } else { 1 };
        (4, 4, tz, 2, 2)
    } else if out_width >= 16 && out_height >= 16 && out_width.is_multiple_of(2) {
        (8, 8, 1, 1, 2)
    } else if out_width >= 8 && out_height >= 8 && out_width.is_multiple_of(2) {
        (4, 8, 1, 1, 2)
    } else if out_width >= 4 && out_height >= 4 && out_width.is_multiple_of(2) {
        let tz = if oc_groups >= 2 { 2 } else { 1 };
        (2, 4, tz, 1, 2)
    } else {
        (out_width as u32, out_height as u32, 1, 1, 1)
    }
}

/// Picks `(sg_y, reg_w)` for direct SIMD16 `fsv16` Conv2D (`local_size = (16, sg_y, 1)`).
///
/// Each SIMD16 subgroup owns `16` output channels across `reg_w` horizontal pixels (`4` or `8`),
/// keeping total live scalars <= 19 (~38 GRFs in FP32, ~19 GRFs in FP16) for guaranteed SIMD16
/// compilation with 0:0 spills and up to 256 FLOPs per coalesced weight load.
const fn conv_fsv16_tile_geometry(
    out_height: usize,
    out_width: usize,
    stride: usize,
    kernel_size: usize,
) -> (u32, u32) {
    let sg_y = if out_height >= 4 {
        4
    } else {
        out_height as u32
    };
    if kernel_size == 3 && stride == 2 {
        let reg_w = if out_width >= 4 && out_width.is_multiple_of(4) {
            4
        } else {
            1
        };
        (sg_y, reg_w)
    } else if out_width >= 8 && out_width.is_multiple_of(8) {
        (sg_y, 8)
    } else if out_width >= 4 && out_width.is_multiple_of(4) {
        (sg_y, 4)
    } else {
        (sg_y, 1)
    }
}

/// Lowers a [`VisionKernelSpec`] to a Vulkan 1.3 GLSL 4.60 compute shader in [`VisionLayout::Nchw`].
pub fn emit_vision_vulkan(
    spec: &VisionKernelSpec,
    target: &TargetSpec,
) -> anyhow::Result<EmittedKernelSource> {
    emit_vision_vulkan_with_layout(spec, target, VisionLayout::Nchw)
}

/// Lowers a [`VisionKernelSpec`] to a Vulkan 1.3 GLSL 4.60 compute shader for `target` and `layout`.
#[expect(
    clippy::too_many_lines,
    reason = "dispatches all 6 vision ops across NCHW and vectorized NHWC layouts"
)]
pub fn emit_vision_vulkan_with_layout(
    spec: &VisionKernelSpec,
    target: &TargetSpec,
    layout: VisionLayout,
) -> anyhow::Result<EmittedKernelSource> {
    spec.validate()?;

    let mut src = String::with_capacity(4096);
    let (launch_block, smem_bytes) = if layout.is_fsv16() {
        match spec {
            VisionKernelSpec::Conv2d3x3Fused {
                in_ch,
                out_ch,
                in_h,
                in_w,
                kernel_size,
                stride,
                pad,
                relu,
                has_residual,
                dtype,
                accumulate_f32,
                ..
            } => {
                let (out_h, out_w) = spec.output_hw();
                if layout == VisionLayout::Fsv16Winograd
                    && is_winograd_fsv16_eligible(
                        *kernel_size,
                        *stride,
                        *pad,
                        *in_ch,
                        *out_ch,
                        out_h,
                        out_w,
                    )
                {
                    emit_conv2d_winograd_fsv16_glsl(
                        &mut src,
                        target,
                        *in_ch,
                        *out_ch,
                        *in_h,
                        *in_w,
                        *relu,
                        *has_residual,
                        *dtype,
                        *accumulate_f32,
                    )
                } else {
                    emit_conv2d_fsv16_glsl(
                        &mut src,
                        target,
                        *in_ch,
                        *out_ch,
                        *in_h,
                        *in_w,
                        *kernel_size,
                        *stride,
                        *pad,
                        *relu,
                        *has_residual,
                        *dtype,
                        *accumulate_f32,
                    )
                }
            }
            VisionKernelSpec::BilinearUpsampleAdd {
                channels,
                in_h,
                in_w,
                dtype,
            } => emit_bilinear_upsample_add_fsv16_glsl(
                &mut src, target, *channels, *in_h, *in_w, *dtype,
            ),
            VisionKernelSpec::Dsnt2dSoftArgmax {
                num_keypoints,
                height,
                width,
                dtype,
            } => emit_dsnt2d_fsv16_glsl(&mut src, target, *num_keypoints, *height, *width, *dtype),
            VisionKernelSpec::WarpProjectiveCrop {
                out_h,
                out_w,
                dtype,
            } => emit_warp_projective_crop_fsv16_glsl(&mut src, target, *out_h, *out_w, *dtype),
            VisionKernelSpec::GapGmpMlp {
                in_ch,
                height,
                width,
                hidden,
                out_dim,
                dtype,
            } => emit_gap_gmp_mlp_fsv16_glsl(
                &mut src, target, *in_ch, *height, *width, *hidden, *out_dim, *dtype,
            ),
            VisionKernelSpec::BgrToNv12 { width, height } => {
                emit_bgr_to_nv12_glsl(&mut src, target, *width, *height)
            }
        }
    } else if layout == VisionLayout::Nhwc {
        match spec {
            VisionKernelSpec::Conv2d3x3Fused {
                in_ch,
                out_ch,
                in_h,
                in_w,
                kernel_size,
                stride,
                pad,
                relu,
                has_residual,
                dtype,
                accumulate_f32,
                ..
            } => emit_conv2d_nhwc_glsl(
                &mut src,
                target,
                *in_ch,
                *out_ch,
                *in_h,
                *in_w,
                *kernel_size,
                *stride,
                *pad,
                *relu,
                *has_residual,
                *dtype,
                *accumulate_f32,
            )?,
            VisionKernelSpec::BilinearUpsampleAdd {
                channels,
                in_h,
                in_w,
                dtype,
            } => emit_bilinear_upsample_add_nhwc_glsl(
                &mut src, target, *channels, *in_h, *in_w, *dtype,
            )?,
            VisionKernelSpec::Dsnt2dSoftArgmax {
                num_keypoints,
                height,
                width,
                dtype,
            } => emit_dsnt2d_nhwc_glsl(&mut src, target, *num_keypoints, *height, *width, *dtype)?,
            VisionKernelSpec::WarpProjectiveCrop {
                out_h,
                out_w,
                dtype,
            } => emit_warp_projective_crop_nhwc_glsl(&mut src, target, *out_h, *out_w, *dtype),
            VisionKernelSpec::GapGmpMlp {
                in_ch,
                height,
                width,
                hidden,
                out_dim,
                dtype,
            } => emit_gap_gmp_mlp_nhwc_glsl(
                &mut src, target, *in_ch, *height, *width, *hidden, *out_dim, *dtype,
            )?,
            VisionKernelSpec::BgrToNv12 { width, height } => {
                emit_bgr_to_nv12_glsl(&mut src, target, *width, *height)
            }
        }
    } else {
        match spec {
            VisionKernelSpec::Conv2d3x3Fused {
                in_ch,
                out_ch,
                in_h,
                in_w,
                kernel_size,
                stride,
                pad,
                relu,
                has_residual,
                packed_oc4,
                dtype,
                accumulate_f32,
            } => emit_conv2d_fused_glsl(
                &mut src,
                target,
                *in_ch,
                *out_ch,
                *in_h,
                *in_w,
                *kernel_size,
                *stride,
                *pad,
                *relu,
                *has_residual,
                *packed_oc4,
                *dtype,
                *accumulate_f32,
            ),
            VisionKernelSpec::BilinearUpsampleAdd {
                channels,
                in_h,
                in_w,
                dtype,
            } => emit_bilinear_upsample_add_glsl(&mut src, target, *channels, *in_h, *in_w, *dtype),
            VisionKernelSpec::Dsnt2dSoftArgmax {
                num_keypoints,
                height,
                width,
                dtype,
            } => emit_dsnt2d_soft_argmax_glsl(
                &mut src,
                target,
                *num_keypoints,
                *height,
                *width,
                *dtype,
            ),
            VisionKernelSpec::WarpProjectiveCrop {
                out_h,
                out_w,
                dtype,
            } => emit_warp_projective_crop_glsl(&mut src, target, *out_h, *out_w, *dtype),
            VisionKernelSpec::GapGmpMlp {
                in_ch,
                height,
                width,
                hidden,
                out_dim,
                dtype,
            } => emit_gap_gmp_mlp_glsl(
                &mut src, target, *in_ch, *height, *width, *hidden, *out_dim, *dtype,
            ),
            VisionKernelSpec::BgrToNv12 { width, height } => {
                emit_bgr_to_nv12_glsl(&mut src, target, *width, *height)
            }
        }
    };

    ensure!(
        smem_bytes <= target.max_smem_per_block,
        "vision kernel {} requires {smem_bytes}B SLM, exceeding target {} limit ({}B)",
        spec.kernel_name(),
        target.id,
        target.max_smem_per_block
    );

    let program_name = match layout {
        VisionLayout::Nchw => spec.kernel_name(),
        VisionLayout::Nhwc => format!("{}_nhwc", spec.kernel_name()),
        VisionLayout::Fsv16 => format!("{}_fsv16", spec.kernel_name()),
        VisionLayout::Fsv16Winograd => format!("{}_fsv16_wino", spec.kernel_name()),
    };

    Ok(EmittedKernelSource {
        program_name,
        arch: TargetArch::VulkanCoopMat,
        file_ext: "comp".to_owned(),
        entry_symbol: "main".to_owned(),
        source: src,
        compile_flags: vec![
            "-fshader-stage=comp".to_owned(),
            "--target-env=vulkan1.3".to_owned(),
            "-O".to_owned(),
        ],
        launch_grid: spec.workgroups_for_batch_with_layout(1, layout),
        launch_block,
        dynamic_smem_bytes: smem_bytes,
        pdl_safe: true,
    })
}

fn emit_vision_header(
    out: &mut String,
    target: &TargetSpec,
    name: &str,
    need_f16: bool,
    need_subgroup: bool,
    local_size: [u32; 3],
) {
    let _ = writeln!(out, "#version 460");
    if need_subgroup {
        let _ = writeln!(out, "#extension GL_KHR_shader_subgroup_basic : require");
        let _ = writeln!(
            out,
            "#extension GL_KHR_shader_subgroup_arithmetic : require"
        );
    }
    if need_f16 {
        let _ = writeln!(out, "#extension GL_EXT_shader_16bit_storage : require");
        let _ = writeln!(
            out,
            "#extension GL_EXT_shader_explicit_arithmetic_types_float16 : require"
        );
        if need_subgroup {
            let _ = writeln!(
                out,
                "#extension GL_EXT_shader_subgroup_extended_types_float16 : require"
            );
        }
    }
    let _ = writeln!(
        out,
        "// Auto-generated by Laminar Vision Vulkan Lowerer\n\
         // Kernel: {name}\n\
         // Target: {} (subgroup={}, smem={}B, coop_mat={})\n\
         layout(local_size_x = {}, local_size_y = {}, local_size_z = {}) in;\n",
        target.id,
        target.subgroup_size,
        target.max_smem_per_block,
        target.cooperative_matrix,
        local_size[0],
        local_size[1],
        local_size[2],
    );
}

#[expect(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    clippy::similar_names,
    clippy::fn_params_excessive_bools,
    reason = "Conv2D GLSL emitter handles both 3x3 SLM-tiled and 1x1 pointwise paths across F32/F16 and packed/OIHW weights"
)]
fn emit_conv2d_fused_glsl(
    out: &mut String,
    target: &TargetSpec,
    in_ch: usize,
    out_ch: usize,
    in_h: usize,
    in_w: usize,
    kernel_size: usize,
    stride: usize,
    pad: usize,
    relu: bool,
    has_residual: bool,
    packed_oc4: bool,
    dtype: VisionDType,
    accumulate_f32: bool,
) -> ([u32; 3], usize) {
    let out_h = (in_h + 2 * pad - kernel_size) / stride + 1;
    let out_w = (in_w + 2 * pad - kernel_size) / stride + 1;
    let (tw, th, tz, oc_vec, reg_h, reg_w) =
        conv_tile_geometry(out_h, out_w, out_ch, kernel_size, packed_oc4);
    let wg_threads = (tw * th * tz) as usize;
    let need_f16 = dtype == VisionDType::F16;
    let use_f16_acc = need_f16 && !accumulate_f32;
    let s_ty = dtype.glsl_scalar();
    let acc_s = if use_f16_acc { "float16_t" } else { "float" };
    let acc_v4 = if use_f16_acc { "f16vec4" } else { "vec4" };
    let w_v4 = dtype.glsl_vec4();

    emit_vision_header(
        out,
        target,
        &format!("conv{kernel_size}x{kernel_size}_{in_ch}to{out_ch}_{in_h}x{in_w}_s{stride}"),
        need_f16,
        false,
        [tw, th, tz],
    );

    // Bindings:
    // 0: input [B, C_in, H_in, W_in]
    // 1: weight ([C_out/4, C_in, K, K, 4] as vec4/f16vec4 if packed_oc4, else [C_out, C_in, K, K])
    // 2: bias [C_out]
    // 3: residual [B, C_out, H_out, W_out] (optional)
    // 3 or 4: output [B, C_out, H_out, W_out]
    let _ = writeln!(
        out,
        "layout(std430, set = 0, binding = 0) readonly buffer InBuf {{ {s_ty} in_data[]; }};"
    );
    if packed_oc4 {
        let _ = writeln!(
            out,
            "layout(std430, set = 0, binding = 1) readonly buffer WeightBuf {{ {w_v4} w_vec4[]; }};"
        );
    } else {
        let _ = writeln!(
            out,
            "layout(std430, set = 0, binding = 1) readonly buffer WeightBuf {{ {s_ty} w_data[]; }};"
        );
    }
    let _ = writeln!(
        out,
        "layout(std430, set = 0, binding = 2) readonly buffer BiasBuf {{ {s_ty} b_data[]; }};"
    );
    let out_binding = if has_residual {
        let _ = writeln!(
            out,
            "layout(std430, set = 0, binding = 3) readonly buffer ResBuf {{ {s_ty} res_data[]; }};"
        );
        4
    } else {
        3
    };
    let _ = writeln!(
        out,
        "layout(std430, set = 0, binding = {out_binding}) writeonly buffer OutBuf {{ {s_ty} out_data[]; }};\n\
         layout(push_constant) uniform Push {{ uint batch; }} pc;\n"
    );

    let oc_groups_total = out_ch.div_ceil(oc_vec);
    let oc_groups_grid = oc_groups_total.div_ceil(tz as usize);

    // Fast path: register-blocked 2x2 or 1x2 spatial x 4 OC with zero SLM barriers and 2x-4x
    // weight reuse per load (ideal for L1/L3-resident CNN layers on Intel Gen12 Xe-LP).
    if packed_oc4 && oc_vec == 4 && (reg_h > 1 || reg_w > 1) {
        let rh = reg_h as usize;
        let rw = reg_w as usize;
        let in_plane = in_h * in_w;
        let out_plane = out_h * out_w;
        let _ = writeln!(
            out,
            "const uint IN_CH = {in_ch}u;\n\
             const uint OUT_CH = {out_ch}u;\n\
             const uint IN_H = {in_h}u;\n\
             const uint IN_W = {in_w}u;\n\
             const uint IN_PLANE = {in_plane}u;\n\
             const uint OUT_H = {out_h}u;\n\
             const uint OUT_W = {out_w}u;\n\
             const uint OUT_PLANE = {out_plane}u;\n\
             const uint OC_GROUPS_GRID = {oc_groups_grid}u;\n\
             \n\
             void main() {{\n\
                 uint b = gl_WorkGroupID.z / OC_GROUPS_GRID;\n\
                 uint oc_grp = (gl_WorkGroupID.z % OC_GROUPS_GRID) * {tz}u + gl_LocalInvocationID.z;\n\
                 uint ox0 = (gl_WorkGroupID.x * {tw}u + gl_LocalInvocationID.x) * {reg_w}u;\n\
                 uint oy0 = (gl_WorkGroupID.y * {th}u + gl_LocalInvocationID.y) * {reg_h}u;\n\
                 if (b >= pc.batch || ox0 >= OUT_W || oy0 >= OUT_H || oc_grp * 4u >= OUT_CH) return;\n\
                 uint oc0 = oc_grp * 4u;\n\
                 {acc_v4} bias_v = {acc_v4}({acc_s}(b_data[oc0]), {acc_s}(b_data[oc0 + 1u]), {acc_s}(b_data[oc0 + 2u]), {acc_s}(b_data[oc0 + 3u]));"
        );
        for dy in 0..rh {
            for dx in 0..rw {
                let _ = writeln!(out, "    {acc_v4} acc_{dy}_{dx} = bias_v;");
            }
        }
        let _ = writeln!(out, "    uint in_b_off = b * (IN_CH * IN_PLANE);");

        if kernel_size == 3 {
            let patch_h = (rh - 1) * stride + 3;
            let patch_w = (rw - 1) * stride + 3;
            let _ = writeln!(
                out,
                "    int iy0 = int(oy0 * {stride}u) - {pad};\n\
                     int ix0 = int(ox0 * {stride}u) - {pad};"
            );
            // Hoist all spatial bounds checks & row/col offsets outside the IN_CH loop.
            for py in 0..patch_h {
                let _ = writeln!(
                    out,
                    "    int iy_{py} = iy0 + {py};\n\
                         bool yok_{py} = (iy_{py} >= 0 && iy_{py} < int(IN_H));\n\
                         uint roff_{py} = yok_{py} ? uint(iy_{py}) * IN_W : 0u;"
                );
            }
            for px in 0..patch_w {
                let _ = writeln!(
                    out,
                    "    int ix_{px} = ix0 + {px};\n\
                         bool xok_{px} = (ix_{px} >= 0 && ix_{px} < int(IN_W));\n\
                         uint coff_{px} = xok_{px} ? uint(ix_{px}) : 0u;"
                );
            }
            let _ = writeln!(
                out,
                "    uint w_base = oc_grp * IN_CH * 9u;\n\
                     for (uint ic = 0u; ic < IN_CH; ++ic) {{\n\
                         uint base = in_b_off + ic * IN_PLANE;"
            );
            for py in 0..patch_h {
                for px in 0..patch_w {
                    let _ = writeln!(
                        out,
                        "        {acc_s} x_{py}_{px} = (yok_{py} && xok_{px}) ? {acc_s}(in_data[base + roff_{py} + coff_{px}]) : {acc_s}(0.0);"
                    );
                }
            }
            for ky in 0..3 {
                for kx in 0..3 {
                    let kidx = ky * 3 + kx;
                    let _ = writeln!(
                        out,
                        "        {{\n\
                                     {acc_v4} wv = {acc_v4}(w_vec4[w_base + {kidx}u]);"
                    );
                    for dy in 0..rh {
                        for dx in 0..rw {
                            let py = dy * stride + ky;
                            let px = dx * stride + kx;
                            let _ = writeln!(
                                out,
                                "            acc_{dy}_{dx} = fma({acc_v4}(x_{py}_{px}), wv, acc_{dy}_{dx});"
                            );
                        }
                    }
                    let _ = writeln!(out, "        }}");
                }
            }
            let _ = writeln!(
                out,
                "        w_base += 9u;\n\
                     }}"
            );
        } else {
            // 1x1 register-blocked pointwise path: load 1 weight vec4 and apply to rh*rw pixels!
            for dy in 0..rh {
                for dx in 0..rw {
                    let _ = writeln!(
                        out,
                        "    uint ipix_{dy}_{dx} = ((oy0 + {dy}u) * {stride}u) * IN_W + ((ox0 + {dx}u) * {stride}u);"
                    );
                }
            }
            let _ = writeln!(
                out,
                "    uint w_base = oc_grp * IN_CH;\n\
                     for (uint ic = 0u; ic < IN_CH; ++ic) {{\n\
                         uint base = in_b_off + ic * IN_PLANE;\n\
                         {acc_v4} wv = {acc_v4}(w_vec4[w_base + ic]);"
            );
            for dy in 0..rh {
                for dx in 0..rw {
                    let _ = writeln!(
                        out,
                        "        acc_{dy}_{dx} = fma({acc_v4}({acc_s}(in_data[base + ipix_{dy}_{dx}])), wv, acc_{dy}_{dx});"
                    );
                }
            }
            let _ = writeln!(out, "    }}");
        }

        // Epilogue & store for all rh x rw pixels x 4 OC.
        let _ = writeln!(
            out,
            "    uint out_c0 = b * (OUT_CH * OUT_PLANE) + oc0 * OUT_PLANE;"
        );
        for dy in 0..rh {
            for dx in 0..rw {
                let _ = writeln!(
                    out,
                    "    {{\n\
                                 uint o0 = out_c0 + (oy0 + {dy}u) * OUT_W + (ox0 + {dx}u);\n\
                                 uint o1 = o0 + OUT_PLANE;\n\
                                 uint o2 = o1 + OUT_PLANE;\n\
                                 uint o3 = o2 + OUT_PLANE;"
                );
                if has_residual {
                    let _ = writeln!(
                        out,
                        "        acc_{dy}_{dx} += {acc_v4}({acc_s}(res_data[o0]), {acc_s}(res_data[o1]), {acc_s}(res_data[o2]), {acc_s}(res_data[o3]));"
                    );
                }
                if relu {
                    let _ = writeln!(
                        out,
                        "        acc_{dy}_{dx} = max(acc_{dy}_{dx}, {acc_v4}(0.0));"
                    );
                }
                let _ = writeln!(
                    out,
                    "        out_data[o0] = {s_ty}(acc_{dy}_{dx}.x);\n\
                                 out_data[o1] = {s_ty}(acc_{dy}_{dx}.y);\n\
                                 out_data[o2] = {s_ty}(acc_{dy}_{dx}.z);\n\
                                 out_data[o3] = {s_ty}(acc_{dy}_{dx}.w);\n\
                             }}"
                );
            }
        }
        let _ = writeln!(out, "}}");
        return ([tw, th, tz], 0);
    }

    // General path (OIHW or non-multiple-of-4 channels or small odd spatial sizes).
    let smem_bytes = if kernel_size == 3 {
        let sm_h = (th as usize - 1) * stride + 3;
        let sm_w = (tw as usize - 1) * stride + 3;
        let sm_plane = sm_h * sm_w;
        // Keep SLM <= 8 KiB per workgroup to maintain high EU occupancy on Iris Xe (64 KiB SLM/subslice).
        let max_ic_by_slm = (8192 / (sm_plane * dtype.elem_bytes())).clamp(1, 16);
        let ic_blk = in_ch.min(max_ic_by_slm);
        let sm_elems = ic_blk * sm_plane;

        let _ = writeln!(
            out,
            "const uint IN_CH = {in_ch}u;\n\
             const uint OUT_CH = {out_ch}u;\n\
             const uint IN_H = {in_h}u;\n\
             const uint IN_W = {in_w}u;\n\
             const uint OUT_H = {out_h}u;\n\
             const uint OUT_W = {out_w}u;\n\
             const uint STRIDE = {stride}u;\n\
             const uint PAD = {pad}u;\n\
             const uint SM_H = {sm_h}u;\n\
             const uint SM_W = {sm_w}u;\n\
             const uint SM_PLANE = {sm_plane}u;\n\
             const uint IC_BLK = {ic_blk}u;\n\
             const uint OC_GROUPS_GRID = {oc_groups_grid}u;\n\
             \n\
             shared {s_ty} smem[{sm_elems}];\n"
        );

        let _ = writeln!(
            out,
            "void main() {{\n\
                 uint b = gl_WorkGroupID.z / OC_GROUPS_GRID;\n\
                 uint oc_grp = (gl_WorkGroupID.z % OC_GROUPS_GRID) * {tz}u + gl_LocalInvocationID.z;\n\
                 uint ox = gl_WorkGroupID.x * {tw}u + gl_LocalInvocationID.x;\n\
                 uint oy = gl_WorkGroupID.y * {th}u + gl_LocalInvocationID.y;\n\
                 uint tid = gl_LocalInvocationID.z * ({tw}u * {th}u) + gl_LocalInvocationID.y * {tw}u + gl_LocalInvocationID.x;\n\
                 int tile_in_x0 = int(gl_WorkGroupID.x * {tw}u * STRIDE) - int(PAD);\n\
                 int tile_in_y0 = int(gl_WorkGroupID.y * {th}u * STRIDE) - int(PAD);\n\
                 uint in_b_off = b * (IN_CH * IN_H * IN_W);\n\
                 bool in_bounds = (b < pc.batch) && (ox < OUT_W) && (oy < OUT_H) && (oc_grp * {oc_vec}u < OUT_CH);"
        );

        if oc_vec == 4 {
            let _ = writeln!(
                out,
                "    uint oc0 = oc_grp * 4u;\n\
                     {acc_v4} acc = {acc_v4}(0.0);\n\
                     if (in_bounds) {{\n\
                         acc = {acc_v4}({acc_s}(b_data[oc0]), {acc_s}(b_data[oc0 + 1u]), {acc_s}(b_data[oc0 + 2u]), {acc_s}(b_data[oc0 + 3u]));\n\
                     }}"
            );
        } else {
            let _ = writeln!(
                out,
                "    uint oc0 = oc_grp;\n\
                     {acc_s} acc = {acc_s}(0.0);\n\
                     if (in_bounds) {{\n\
                         acc = {acc_s}(b_data[oc0]);\n\
                     }}"
            );
        }

        let _ = writeln!(
            out,
            "    for (uint ic_base = 0u; ic_base < IN_CH; ic_base += IC_BLK) {{\n\
                     uint ic_end = min(ic_base + IC_BLK, IN_CH);\n\
                     uint ic_cnt = ic_end - ic_base;\n\
                     uint total_load = ic_cnt * SM_PLANE;\n\
                     for (uint idx = tid; idx < total_load; idx += {wg_threads}u) {{\n\
                         uint ic_l = idx / SM_PLANE;\n\
                         uint rem = idx - ic_l * SM_PLANE;\n\
                         uint sy = rem / SM_W;\n\
                         uint sx = rem - sy * SM_W;\n\
                         int iy = tile_in_y0 + int(sy);\n\
                         int ix = tile_in_x0 + int(sx);\n\
                         {s_ty} v = {s_ty}(0.0);\n\
                         if (b < pc.batch && iy >= 0 && iy < int(IN_H) && ix >= 0 && ix < int(IN_W)) {{\n\
                             v = in_data[in_b_off + (ic_base + ic_l) * (IN_H * IN_W) + uint(iy) * IN_W + uint(ix)];\n\
                         }}\n\
                         smem[idx] = v;\n\
                     }}\n\
                     barrier();\n\
                     if (in_bounds) {{\n\
                         uint sy0 = gl_LocalInvocationID.y * STRIDE;\n\
                         uint sx0 = gl_LocalInvocationID.x * STRIDE;\n\
                         for (uint ic_l = 0u; ic_l < ic_cnt; ++ic_l) {{\n\
                             uint ic = ic_base + ic_l;\n\
                             uint sm_c = ic_l * SM_PLANE;"
        );

        if oc_vec == 4 {
            if packed_oc4 {
                let _ = writeln!(
                    out,
                    "                uint w_base = (oc_grp * IN_CH + ic) * 9u;"
                );
                for ky in 0..3 {
                    for kx in 0..3 {
                        let kidx = ky * 3 + kx;
                        let _ = writeln!(
                            out,
                            "                acc = fma({acc_v4}({acc_s}(smem[sm_c + (sy0 + {ky}u) * SM_W + (sx0 + {kx}u)])), {acc_v4}(w_vec4[w_base + {kidx}u]), acc);"
                        );
                    }
                }
            } else {
                let _ = writeln!(
                    out,
                    "                uint w_c0 = (oc0 * IN_CH + ic) * 9u;\n\
                                     uint w_c1 = ((oc0 + 1u) * IN_CH + ic) * 9u;\n\
                                     uint w_c2 = ((oc0 + 2u) * IN_CH + ic) * 9u;\n\
                                     uint w_c3 = ((oc0 + 3u) * IN_CH + ic) * 9u;"
                );
                for ky in 0..3 {
                    for kx in 0..3 {
                        let kidx = ky * 3 + kx;
                        let _ = writeln!(
                            out,
                            "                {{\n\
                                                 {acc_s} xv = {acc_s}(smem[sm_c + (sy0 + {ky}u) * SM_W + (sx0 + {kx}u)]);\n\
                                                 {acc_v4} wv = {acc_v4}({acc_s}(w_data[w_c0 + {kidx}u]), {acc_s}(w_data[w_c1 + {kidx}u]), {acc_s}(w_data[w_c2 + {kidx}u]), {acc_s}(w_data[w_c3 + {kidx}u]));\n\
                                                 acc = fma({acc_v4}(xv), wv, acc);\n\
                                             }}"
                        );
                    }
                }
            }
        } else {
            let _ = writeln!(out, "                uint w_c0 = (oc0 * IN_CH + ic) * 9u;");
            for ky in 0..3 {
                for kx in 0..3 {
                    let kidx = ky * 3 + kx;
                    let _ = writeln!(
                        out,
                        "                acc = fma({acc_s}(smem[sm_c + (sy0 + {ky}u) * SM_W + (sx0 + {kx}u)]), {acc_s}(w_data[w_c0 + {kidx}u]), acc);"
                    );
                }
            }
        }

        let _ = writeln!(
            out,
            "            }}\n\
                     }}\n\
                     barrier();\n\
                 }}\n\
                 if (in_bounds) {{\n\
                     uint out_plane = OUT_H * OUT_W;\n\
                     uint out_pix = oy * OUT_W + ox;\n\
                     uint out_b_off = b * (OUT_CH * out_plane);"
        );

        emit_conv_epilogue(out, oc_vec, has_residual, relu, s_ty, acc_s, acc_v4);
        let _ = writeln!(out, "    }}\n}}");
        sm_elems * dtype.elem_bytes()
    } else {
        // 1x1 pointwise Conv2D path (zero SLM required, direct vectorized channel accumulation).
        let _ = writeln!(
            out,
            "const uint IN_CH = {in_ch}u;\n\
             const uint OUT_CH = {out_ch}u;\n\
             const uint IN_H = {in_h}u;\n\
             const uint IN_W = {in_w}u;\n\
             const uint OUT_H = {out_h}u;\n\
             const uint OUT_W = {out_w}u;\n\
             const uint STRIDE = {stride}u;\n\
             const uint OC_GROUPS_GRID = {oc_groups_grid}u;\n\
             \n\
             void main() {{\n\
                 uint b = gl_WorkGroupID.z / OC_GROUPS_GRID;\n\
                 uint oc_grp = (gl_WorkGroupID.z % OC_GROUPS_GRID) * {tz}u + gl_LocalInvocationID.z;\n\
                 uint ox = gl_WorkGroupID.x * {tw}u + gl_LocalInvocationID.x;\n\
                 uint oy = gl_WorkGroupID.y * {th}u + gl_LocalInvocationID.y;\n\
                 if (b >= pc.batch || ox >= OUT_W || oy >= OUT_H || oc_grp * {oc_vec}u >= OUT_CH) return;\n\
                 uint in_plane = IN_H * IN_W;\n\
                 uint in_pix = (oy * STRIDE) * IN_W + (ox * STRIDE);\n\
                 uint in_b_off = b * (IN_CH * in_plane);"
        );

        if oc_vec == 4 {
            let _ = writeln!(
                out,
                "    uint oc0 = oc_grp * 4u;\n\
                     {acc_v4} acc = {acc_v4}({acc_s}(b_data[oc0]), {acc_s}(b_data[oc0 + 1u]), {acc_s}(b_data[oc0 + 2u]), {acc_s}(b_data[oc0 + 3u]));\n\
                     for (uint ic = 0u; ic < IN_CH; ++ic) {{\n\
                         {acc_s} xv = {acc_s}(in_data[in_b_off + ic * in_plane + in_pix]);"
            );
            if packed_oc4 {
                let _ = writeln!(
                    out,
                    "        {acc_v4} wv = {acc_v4}(w_vec4[oc_grp * IN_CH + ic]);"
                );
            } else {
                let _ = writeln!(
                    out,
                    "        {acc_v4} wv = {acc_v4}({acc_s}(w_data[oc0 * IN_CH + ic]), {acc_s}(w_data[(oc0 + 1u) * IN_CH + ic]), {acc_s}(w_data[(oc0 + 2u) * IN_CH + ic]), {acc_s}(w_data[(oc0 + 3u) * IN_CH + ic]));"
                );
            }
            let _ = writeln!(
                out,
                "        acc = fma({acc_v4}(xv), wv, acc);\n\
                     }}"
            );
        } else {
            let _ = writeln!(
                out,
                "    uint oc0 = oc_grp;\n\
                     {acc_s} acc = {acc_s}(b_data[oc0]);\n\
                     for (uint ic = 0u; ic < IN_CH; ++ic) {{\n\
                         {acc_s} xv = {acc_s}(in_data[in_b_off + ic * in_plane + in_pix]);\n\
                         acc = fma(xv, {acc_s}(w_data[oc0 * IN_CH + ic]), acc);\n\
                     }}"
            );
        }

        let _ = writeln!(
            out,
            "    uint out_plane = OUT_H * OUT_W;\n\
                 uint out_pix = oy * OUT_W + ox;\n\
                 uint out_b_off = b * (OUT_CH * out_plane);"
        );
        emit_conv_epilogue(out, oc_vec, has_residual, relu, s_ty, acc_s, acc_v4);
        let _ = writeln!(out, "}}");
        0
    };

    ([tw, th, tz], smem_bytes)
}

fn emit_conv_epilogue(
    out: &mut String,
    oc_vec: usize,
    has_residual: bool,
    relu: bool,
    s_ty: &str,
    acc_s: &str,
    acc_v4: &str,
) {
    if oc_vec == 4 {
        let _ = writeln!(
            out,
            "        uint o0 = out_b_off + oc0 * out_plane + out_pix;\n\
                     uint o1 = o0 + out_plane;\n\
                     uint o2 = o1 + out_plane;\n\
                     uint o3 = o2 + out_plane;"
        );
        if has_residual {
            let _ = writeln!(
                out,
                "        acc += {acc_v4}({acc_s}(res_data[o0]), {acc_s}(res_data[o1]), {acc_s}(res_data[o2]), {acc_s}(res_data[o3]));"
            );
        }
        if relu {
            let _ = writeln!(out, "        acc = max(acc, {acc_v4}(0.0));");
        }
        let _ = writeln!(
            out,
            "        out_data[o0] = {s_ty}(acc.x);\n\
                     out_data[o1] = {s_ty}(acc.y);\n\
                     out_data[o2] = {s_ty}(acc.z);\n\
                     out_data[o3] = {s_ty}(acc.w);"
        );
    } else {
        let _ = writeln!(
            out,
            "        uint o0 = out_b_off + oc0 * out_plane + out_pix;"
        );
        if has_residual {
            let _ = writeln!(out, "        acc += {acc_s}(res_data[o0]);");
        }
        if relu {
            let _ = writeln!(out, "        acc = max(acc, {acc_s}(0.0));");
        }
        let _ = writeln!(out, "        out_data[o0] = {s_ty}(acc);");
    }
}

fn emit_bilinear_upsample_add_glsl(
    out: &mut String,
    target: &TargetSpec,
    channels: usize,
    in_h: usize,
    in_w: usize,
    dtype: VisionDType,
) -> ([u32; 3], usize) {
    let out_h = in_h * 2;
    let out_w = in_w * 2;
    let lw = (out_w as u32).min(8);
    let lh = (out_h as u32).min(8);
    let need_f16 = dtype == VisionDType::F16;
    let s_ty = dtype.glsl_scalar();

    emit_vision_header(
        out,
        target,
        &format!("bilinear2x_add_c{channels}_{in_h}x{in_w}"),
        need_f16,
        false,
        [lw, lh, 1],
    );

    let _ = writeln!(
        out,
        "layout(std430, set = 0, binding = 0) readonly buffer LowBuf {{ {s_ty} low_data[]; }};\n\
         layout(std430, set = 0, binding = 1) readonly buffer LatBuf {{ {s_ty} lat_data[]; }};\n\
         layout(std430, set = 0, binding = 2) writeonly buffer OutBuf {{ {s_ty} out_data[]; }};\n\
         layout(push_constant) uniform Push {{ uint batch; }} pc;\n\
         \n\
         const uint CHANNELS = {channels}u;\n\
         const uint IN_H = {in_h}u;\n\
         const uint IN_W = {in_w}u;\n\
         const uint OUT_H = {out_h}u;\n\
         const uint OUT_W = {out_w}u;\n\
         \n\
         void main() {{\n\
             uint ox = gl_GlobalInvocationID.x;\n\
             uint oy = gl_GlobalInvocationID.y;\n\
             uint bc = gl_GlobalInvocationID.z;\n\
             if (ox >= OUT_W || oy >= OUT_H || bc >= pc.batch * CHANNELS) return;\n\
             float sy = clamp((float(oy) + 0.5) * 0.5 - 0.5, 0.0, float(IN_H - 1u));\n\
             float sx = clamp((float(ox) + 0.5) * 0.5 - 0.5, 0.0, float(IN_W - 1u));\n\
             uint y0 = uint(floor(sy));\n\
             uint x0 = uint(floor(sx));\n\
             uint y1 = min(y0 + 1u, IN_H - 1u);\n\
             uint x1 = min(x0 + 1u, IN_W - 1u);\n\
             float wy = sy - float(y0);\n\
             float wx = sx - float(x0);\n\
             uint low_off = bc * (IN_H * IN_W);\n\
             float v00 = float(low_data[low_off + y0 * IN_W + x0]);\n\
             float v01 = float(low_data[low_off + y0 * IN_W + x1]);\n\
             float v10 = float(low_data[low_off + y1 * IN_W + x0]);\n\
             float v11 = float(low_data[low_off + y1 * IN_W + x1]);\n\
             float up = mix(mix(v00, v01, wx), mix(v10, v11, wx), wy);\n\
             uint out_idx = bc * (OUT_H * OUT_W) + oy * OUT_W + ox;\n\
             out_data[out_idx] = {s_ty}(up + float(lat_data[out_idx]));\n\
         }}"
    );

    ([lw, lh, 1], 0)
}

#[expect(
    clippy::too_many_lines,
    reason = "GLSL 4.60 3-pass subgroup-reduced 2D DSNT shader template"
)]
fn emit_dsnt2d_soft_argmax_glsl(
    out: &mut String,
    target: &TargetSpec,
    num_keypoints: usize,
    height: usize,
    width: usize,
    dtype: VisionDType,
) -> ([u32; 3], usize) {
    let hw = height * width;
    let wg = hw.next_power_of_two().clamp(32, 256) as u32;
    let need_f16 = dtype == VisionDType::F16;
    let s_ty = dtype.glsl_scalar();

    emit_vision_header(
        out,
        target,
        &format!("dsnt2d_k{num_keypoints}_{height}x{width}"),
        need_f16,
        true,
        [wg, 1, 1],
    );

    // 32 floats per reduction array handles subgroup sizes >= 8 for up to 256 threads.
    let _ = writeln!(
        out,
        "layout(std430, set = 0, binding = 0) readonly buffer LogitBuf {{ {s_ty} logits[]; }};\n\
         layout(std430, set = 0, binding = 1) writeonly buffer CornerBuf {{ float corners[]; }};\n\
         layout(std430, set = 0, binding = 2) writeonly buffer VarBuf {{ float vars[]; }};\n\
         layout(push_constant) uniform Push {{ uint batch; }} pc;\n\
         \n\
         const uint NUM_KP = {num_keypoints}u;\n\
         const uint H = {height}u;\n\
         const uint W = {width}u;\n\
         const uint HW = {hw}u;\n\
         const uint WG = {wg}u;\n\
         \n\
         shared float s_max[32];\n\
         shared float s_sum[32];\n\
         shared float s_x[32];\n\
         shared float s_y[32];\n\
         \n\
         float wg_max(float v) {{\n\
             float sm = subgroupMax(v);\n\
             if (subgroupElect()) s_max[gl_SubgroupID] = sm;\n\
             barrier();\n\
             float res = -3.402823466e+38;\n\
             if (gl_SubgroupID == 0u) {{\n\
                 float lv = (gl_SubgroupInvocationID < gl_NumSubgroups) ? s_max[gl_SubgroupInvocationID] : -3.402823466e+38;\n\
                 res = subgroupMax(lv);\n\
                 if (gl_SubgroupInvocationID == 0u) s_max[0] = res;\n\
             }}\n\
             barrier();\n\
             return s_max[0];\n\
         }}\n\
         \n\
         float wg_sum(float v) {{\n\
             float ss = subgroupAdd(v);\n\
             if (subgroupElect()) s_sum[gl_SubgroupID] = ss;\n\
             barrier();\n\
             if (gl_SubgroupID == 0u) {{\n\
                 float lv = (gl_SubgroupInvocationID < gl_NumSubgroups) ? s_sum[gl_SubgroupInvocationID] : 0.0;\n\
                 float tot = subgroupAdd(lv);\n\
                 if (gl_SubgroupInvocationID == 0u) s_sum[0] = tot;\n\
             }}\n\
             barrier();\n\
             return s_sum[0];\n\
         }}\n\
         \n\
         void main() {{\n\
             uint kp_idx = gl_WorkGroupID.x;\n\
             if (kp_idx >= pc.batch * NUM_KP) return;\n\
             uint tid = gl_LocalInvocationID.x;\n\
             uint base = kp_idx * HW;\n\
             float inv_w = 1.0 / float(W);\n\
             float inv_h = 1.0 / float(H);\n\
             \n\
             // Pass 1: max logit for numerically stable 2D softmax.\n\
             float local_max = -3.402823466e+38;\n\
             for (uint i = tid; i < HW; i += WG) {{\n\
                 local_max = max(local_max, float(logits[base + i]));\n\
             }}\n\
             float gmax = wg_max(local_max);\n\
             \n\
             // Pass 2: sum(exp) and weighted (gx, gy) expectations.\n\
             float lw = 0.0;\n\
             float lwx = 0.0;\n\
             float lwy = 0.0;\n\
             for (uint i = tid; i < HW; i += WG) {{\n\
                 float w = exp(float(logits[base + i]) - gmax);\n\
                 uint y = i / W;\n\
                 uint x = i - y * W;\n\
                 float gx = (float(x) + 0.5) * inv_w;\n\
                 float gy = (float(y) + 0.5) * inv_h;\n\
                 lw += w;\n\
                 lwx += w * gx;\n\
                 lwy += w * gy;\n\
             }}\n\
             float total_w = wg_sum(lw);\n\
             float inv_tot = 1.0 / max(total_w, 1e-30);\n\
             // Reduce lwx and lwy via shared slots.\n\
             float swx = subgroupAdd(lwx);\n\
             float swy = subgroupAdd(lwy);\n\
             if (subgroupElect()) {{ s_x[gl_SubgroupID] = swx; s_y[gl_SubgroupID] = swy; }}\n\
             barrier();\n\
             if (gl_SubgroupID == 0u) {{\n\
                 float vx = (gl_SubgroupInvocationID < gl_NumSubgroups) ? s_x[gl_SubgroupInvocationID] : 0.0;\n\
                 float vy = (gl_SubgroupInvocationID < gl_NumSubgroups) ? s_y[gl_SubgroupInvocationID] : 0.0;\n\
                 float rx = subgroupAdd(vx);\n\
                 float ry = subgroupAdd(vy);\n\
                 if (gl_SubgroupInvocationID == 0u) {{ s_x[0] = rx * inv_tot; s_y[0] = ry * inv_tot; }}\n\
             }}\n\
             barrier();\n\
             float ex = s_x[0];\n\
             float ey = s_y[0];\n\
             \n\
             // Pass 3: centered spatial variance E[(g - E[g])^2].\n\
             float lvx = 0.0;\n\
             float lvy = 0.0;\n\
             for (uint i = tid; i < HW; i += WG) {{\n\
                 float p = exp(float(logits[base + i]) - gmax) * inv_tot;\n\
                 uint y = i / W;\n\
                 uint x = i - y * W;\n\
                 float dx = (float(x) + 0.5) * inv_w - ex;\n\
                 float dy = (float(y) + 0.5) * inv_h - ey;\n\
                 lvx += p * dx * dx;\n\
                 lvy += p * dy * dy;\n\
             }}\n\
             float svx = subgroupAdd(lvx);\n\
             float svy = subgroupAdd(lvy);\n\
             if (subgroupElect()) {{ s_x[gl_SubgroupID] = svx; s_y[gl_SubgroupID] = svy; }}\n\
             barrier();\n\
             if (gl_SubgroupID == 0u) {{\n\
                 float vx = (gl_SubgroupInvocationID < gl_NumSubgroups) ? s_x[gl_SubgroupInvocationID] : 0.0;\n\
                 float vy = (gl_SubgroupInvocationID < gl_NumSubgroups) ? s_y[gl_SubgroupInvocationID] : 0.0;\n\
                 float rx = subgroupAdd(vx);\n\
                 float ry = subgroupAdd(vy);\n\
                 if (gl_SubgroupInvocationID == 0u) {{\n\
                     corners[kp_idx * 2u + 0u] = ex;\n\
                     corners[kp_idx * 2u + 1u] = ey;\n\
                     vars[kp_idx * 2u + 0u] = rx;\n\
                     vars[kp_idx * 2u + 1u] = ry;\n\
                 }}\n\
             }}\n\
         }}"
    );

    ([wg, 1, 1], 4 * 32 * 4)
}

#[expect(
    clippy::too_many_lines,
    reason = "GLSL 4.60 2-frame projective projective homography bilinear warp shader template"
)]
fn emit_warp_projective_crop_glsl(
    out: &mut String,
    target: &TargetSpec,
    out_h: usize,
    out_w: usize,
    dtype: VisionDType,
) -> ([u32; 3], usize) {
    let need_f16 = dtype == VisionDType::F16;
    let s_ty = dtype.glsl_scalar();

    emit_vision_header(
        out,
        target,
        &format!("warp_hrect_{out_h}x{out_w}"),
        need_f16,
        false,
        [8, 8, 1],
    );

    // Reads raw u8 BGR frames via packed uint words (portable across all Vulkan 1.0+ devices,
    // zero dependency on 8-bit SSBO extensions).
    // h_inv layout: [batch, 2, 9] floats (first 9 = H_inv for frame_t, next 9 = H_inv for frame_prev).
    let _ = writeln!(
        out,
        "layout(std430, set = 0, binding = 0) readonly buffer FrameTBuf {{ uint frame_t[]; }};\n\
         layout(std430, set = 0, binding = 1) readonly buffer FramePrevBuf {{ uint frame_prev[]; }};\n\
         layout(std430, set = 0, binding = 2) readonly buffer HInvBuf {{ float h_inv[]; }};\n\
         layout(std430, set = 0, binding = 3) writeonly buffer CropOutBuf {{ {s_ty} out_crops[]; }};\n\
         layout(push_constant) uniform Push {{\n\
             uint batch;\n\
             uint src_w;\n\
             uint src_h;\n\
             uint src_stride;\n\
         }} pc;\n\
         \n\
         const uint OUT_H = {out_h}u;\n\
         const uint OUT_W = {out_w}u;\n\
         const float INV_255 = 1.0 / 255.0;\n\
         \n\
         uint load_u8_t(uint byte_idx) {{\n\
             return (frame_t[byte_idx >> 2u] >> ((byte_idx & 3u) * 8u)) & 0xFFu;\n\
         }}\n\
         \n\
         uint load_u8_prev(uint byte_idx) {{\n\
             return (frame_prev[byte_idx >> 2u] >> ((byte_idx & 3u) * 8u)) & 0xFFu;\n\
         }}\n\
         \n\
         vec3 sample_rgb_t(int x, int y) {{\n\
             if (x < 0 || y < 0 || x >= int(pc.src_w) || y >= int(pc.src_h)) return vec3(0.0);\n\
             uint base = uint(y) * pc.src_stride + uint(x) * 3u;\n\
             float b = float(load_u8_t(base));\n\
             float g = float(load_u8_t(base + 1u));\n\
             float r = float(load_u8_t(base + 2u));\n\
             return vec3(r, g, b) * INV_255;\n\
         }}\n\
         \n\
         vec3 sample_rgb_prev(int x, int y) {{\n\
             if (x < 0 || y < 0 || x >= int(pc.src_w) || y >= int(pc.src_h)) return vec3(0.0);\n\
             uint base = uint(y) * pc.src_stride + uint(x) * 3u;\n\
             float b = float(load_u8_prev(base));\n\
             float g = float(load_u8_prev(base + 1u));\n\
             float r = float(load_u8_prev(base + 2u));\n\
             return vec3(r, g, b) * INV_255;\n\
         }}\n\
         \n\
         void main() {{\n\
             uint ox = gl_GlobalInvocationID.x;\n\
             uint oy = gl_GlobalInvocationID.y;\n\
             uint k = gl_GlobalInvocationID.z;\n\
             if (ox >= OUT_W || oy >= OUT_H || k >= pc.batch) return;\n\
             float u = float(ox);\n\
             float v = float(oy);\n\
             uint out_plane = OUT_H * OUT_W;\n\
             uint out_pix = oy * OUT_W + ox;\n\
             uint out_b = k * (6u * out_plane);\n\
             \n\
             // Frame t (channels 0, 1, 2 = R, G, B)\n\
             uint h0 = k * 18u;\n\
             float w0 = h_inv[h0 + 6u] * u + h_inv[h0 + 7u] * v + h_inv[h0 + 8u];\n\
             float inv_w0 = 1.0 / w0;\n\
             float sx0 = (h_inv[h0 + 0u] * u + h_inv[h0 + 1u] * v + h_inv[h0 + 2u]) * inv_w0;\n\
             float sy0 = (h_inv[h0 + 3u] * u + h_inv[h0 + 4u] * v + h_inv[h0 + 5u]) * inv_w0;\n\
             int ix0 = int(floor(sx0));\n\
             int iy0 = int(floor(sy0));\n\
             float fx0 = sx0 - float(ix0);\n\
             float fy0 = sy0 - float(iy0);\n\
             vec3 c00 = sample_rgb_t(ix0, iy0);\n\
             vec3 c01 = sample_rgb_t(ix0 + 1, iy0);\n\
             vec3 c10 = sample_rgb_t(ix0, iy0 + 1);\n\
             vec3 c11 = sample_rgb_t(ix0 + 1, iy0 + 1);\n\
             vec3 rgb_t = mix(mix(c00, c01, fx0), mix(c10, c11, fx0), fy0);\n\
             out_crops[out_b + 0u * out_plane + out_pix] = {s_ty}(rgb_t.r);\n\
             out_crops[out_b + 1u * out_plane + out_pix] = {s_ty}(rgb_t.g);\n\
             out_crops[out_b + 2u * out_plane + out_pix] = {s_ty}(rgb_t.b);\n\
             \n\
             // Frame t-1 (channels 3, 4, 5 = R, G, B)\n\
             uint h1 = h0 + 9u;\n\
             float w1 = h_inv[h1 + 6u] * u + h_inv[h1 + 7u] * v + h_inv[h1 + 8u];\n\
             float inv_w1 = 1.0 / w1;\n\
             float sx1 = (h_inv[h1 + 0u] * u + h_inv[h1 + 1u] * v + h_inv[h1 + 2u]) * inv_w1;\n\
             float sy1 = (h_inv[h1 + 3u] * u + h_inv[h1 + 4u] * v + h_inv[h1 + 5u]) * inv_w1;\n\
             int ix1 = int(floor(sx1));\n\
             int iy1 = int(floor(sy1));\n\
             float fx1 = sx1 - float(ix1);\n\
             float fy1 = sy1 - float(iy1);\n\
             vec3 p00 = sample_rgb_prev(ix1, iy1);\n\
             vec3 p01 = sample_rgb_prev(ix1 + 1, iy1);\n\
             vec3 p10 = sample_rgb_prev(ix1, iy1 + 1);\n\
             vec3 p11 = sample_rgb_prev(ix1 + 1, iy1 + 1);\n\
             vec3 rgb_p = mix(mix(p00, p01, fx1), mix(p10, p11, fx1), fy1);\n\
             out_crops[out_b + 3u * out_plane + out_pix] = {s_ty}(rgb_p.r);\n\
             out_crops[out_b + 4u * out_plane + out_pix] = {s_ty}(rgb_p.g);\n\
             out_crops[out_b + 5u * out_plane + out_pix] = {s_ty}(rgb_p.b);\n\
         }}"
    );

    ([8, 8, 1], 0)
}

#[expect(
    clippy::too_many_arguments,
    reason = "GapGmpMlp emitter takes explicit bottleneck and MLP dimensions"
)]
fn emit_gap_gmp_mlp_glsl(
    out: &mut String,
    target: &TargetSpec,
    in_ch: usize,
    height: usize,
    width: usize,
    hidden: usize,
    out_dim: usize,
    dtype: VisionDType,
) -> ([u32; 3], usize) {
    let wg = in_ch
        .max(hidden)
        .max(out_dim)
        .next_power_of_two()
        .clamp(32, 256) as u32;
    let feat_dim = in_ch * 2;
    let hw = height * width;
    let need_f16 = dtype == VisionDType::F16;
    let s_ty = dtype.glsl_scalar();

    emit_vision_header(
        out,
        target,
        &format!("gap_gmp_mlp_{in_ch}to{hidden}to{out_dim}"),
        need_f16,
        false,
        [wg, 1, 1],
    );

    let _ = writeln!(
        out,
        "layout(std430, set = 0, binding = 0) readonly buffer InBuf {{ {s_ty} in_data[]; }};\n\
         layout(std430, set = 0, binding = 1) readonly buffer W1Buf {{ {s_ty} w1_data[]; }};\n\
         layout(std430, set = 0, binding = 2) readonly buffer B1Buf {{ {s_ty} b1_data[]; }};\n\
         layout(std430, set = 0, binding = 3) readonly buffer W2Buf {{ {s_ty} w2_data[]; }};\n\
         layout(std430, set = 0, binding = 4) readonly buffer B2Buf {{ {s_ty} b2_data[]; }};\n\
         layout(std430, set = 0, binding = 5) writeonly buffer OutBuf {{ float out_data[]; }};\n\
         layout(push_constant) uniform Push {{ uint batch; }} pc;\n\
         \n\
         const uint IN_CH = {in_ch}u;\n\
         const uint HW = {hw}u;\n\
         const uint FEAT_DIM = {feat_dim}u;\n\
         const uint HIDDEN = {hidden}u;\n\
         const uint OUT_DIM = {out_dim}u;\n\
         \n\
         shared float s_feat[{feat_dim}];\n\
         shared float s_hid[{hidden}];\n\
         \n\
         void main() {{\n\
             uint b = gl_WorkGroupID.x;\n\
             if (b >= pc.batch) return;\n\
             uint tid = gl_LocalInvocationID.x;\n\
             if (tid < IN_CH) {{\n\
                 uint base = (b * IN_CH + tid) * HW;\n\
                 float sum_v = 0.0;\n\
                 float max_v = -3.402823466e+38;\n\
                 for (uint i = 0u; i < HW; ++i) {{\n\
                     float v = float(in_data[base + i]);\n\
                     sum_v += v;\n\
                     max_v = max(max_v, v);\n\
                 }}\n\
                 s_feat[tid] = sum_v / float(HW);\n\
                 s_feat[IN_CH + tid] = max_v;\n\
             }}\n\
             barrier();\n\
             if (tid < HIDDEN) {{\n\
                 float acc = float(b1_data[tid]);\n\
                 uint row = tid * FEAT_DIM;\n\
                 for (uint i = 0u; i < FEAT_DIM; ++i) {{\n\
                     acc = fma(float(w1_data[row + i]), s_feat[i], acc);\n\
                 }}\n\
                 s_hid[tid] = max(acc, 0.0);\n\
             }}\n\
             barrier();\n\
             if (tid < OUT_DIM) {{\n\
                 float acc = float(b2_data[tid]);\n\
                 uint row = tid * HIDDEN;\n\
                 for (uint i = 0u; i < HIDDEN; ++i) {{\n\
                     acc = fma(float(w2_data[row + i]), s_hid[i], acc);\n\
                 }}\n\
                 out_data[b * OUT_DIM + tid] = acc;\n\
             }}\n\
         }}"
    );

    ([wg, 1, 1], (feat_dim + hidden) * 4)
}

fn emit_bgr_to_nv12_glsl(
    out: &mut String,
    target: &TargetSpec,
    width: usize,
    height: usize,
) -> ([u32; 3], usize) {
    emit_vision_header(
        out,
        target,
        &format!("bgr_to_nv12_{width}x{height}"),
        false,
        false,
        [16, 8, 1],
    );

    // Each thread converts a 4x2 pixel tile -> 2 coalesced uint writes to Y plane + 1 uint write to UV plane.
    let _ = writeln!(
        out,
        "layout(std430, set = 0, binding = 0) readonly buffer BgrBuf {{ uint bgr_data[]; }};\n\
         layout(std430, set = 0, binding = 1) writeonly buffer YBuf {{ uint y_plane[]; }};\n\
         layout(std430, set = 0, binding = 2) writeonly buffer UvBuf {{ uint uv_plane[]; }};\n\
         layout(push_constant) uniform Push {{\n\
             uint width;\n\
             uint height;\n\
             uint bgr_stride;\n\
             uint nv12_stride;\n\
         }} pc;\n\
         \n\
         uint load_u8(uint byte_idx) {{\n\
             return (bgr_data[byte_idx >> 2u] >> ((byte_idx & 3u) * 8u)) & 0xFFu;\n\
         }}\n\
         \n\
         vec3 load_rgb(uint x, uint y) {{\n\
             uint base = y * pc.bgr_stride + x * 3u;\n\
             return vec3(float(load_u8(base + 2u)), float(load_u8(base + 1u)), float(load_u8(base)));\n\
         }}\n\
         \n\
         uint rgb_to_y(vec3 rgb) {{\n\
             float y = 0.257 * rgb.r + 0.504 * rgb.g + 0.098 * rgb.b + 16.0;\n\
             return uint(clamp(floor(y + 0.5), 16.0, 235.0));\n\
         }}\n\
         \n\
         uint rgb_to_u(vec3 rgb) {{\n\
             float u = -0.148 * rgb.r - 0.291 * rgb.g + 0.439 * rgb.b + 128.0;\n\
             return uint(clamp(floor(u + 0.5), 16.0, 240.0));\n\
         }}\n\
         \n\
         uint rgb_to_v(vec3 rgb) {{\n\
             float v = 0.439 * rgb.r - 0.368 * rgb.g - 0.071 * rgb.b + 128.0;\n\
             return uint(clamp(floor(v + 0.5), 16.0, 240.0));\n\
         }}\n\
         \n\
         void main() {{\n\
             uint bx = gl_GlobalInvocationID.x;\n\
             uint by = gl_GlobalInvocationID.y;\n\
             uint x0 = bx * 4u;\n\
             uint y0 = by * 2u;\n\
             if (x0 >= pc.width || y0 >= pc.height) return;\n\
             \n\
             vec3 p00 = load_rgb(x0 + 0u, y0);\n\
             vec3 p01 = load_rgb(x0 + 1u, y0);\n\
             vec3 p02 = load_rgb(x0 + 2u, y0);\n\
             vec3 p03 = load_rgb(x0 + 3u, y0);\n\
             vec3 p10 = load_rgb(x0 + 0u, y0 + 1u);\n\
             vec3 p11 = load_rgb(x0 + 1u, y0 + 1u);\n\
             vec3 p12 = load_rgb(x0 + 2u, y0 + 1u);\n\
             vec3 p13 = load_rgb(x0 + 3u, y0 + 1u);\n\
             \n\
             uint y_row0 = rgb_to_y(p00) | (rgb_to_y(p01) << 8u) | (rgb_to_y(p02) << 16u) | (rgb_to_y(p03) << 24u);\n\
             uint y_row1 = rgb_to_y(p10) | (rgb_to_y(p11) << 8u) | (rgb_to_y(p12) << 16u) | (rgb_to_y(p13) << 24u);\n\
             uint stride_u32 = pc.nv12_stride >> 2u;\n\
             y_plane[y0 * stride_u32 + bx] = y_row0;\n\
             y_plane[(y0 + 1u) * stride_u32 + bx] = y_row1;\n\
             \n\
             vec3 avg0 = 0.25 * (p00 + p01 + p10 + p11);\n\
             vec3 avg1 = 0.25 * (p02 + p03 + p12 + p13);\n\
             uint uv_word = rgb_to_u(avg0) | (rgb_to_v(avg0) << 8u) | (rgb_to_u(avg1) << 16u) | (rgb_to_v(avg1) << 24u);\n\
             uv_plane[by * stride_u32 + bx] = uv_word;\n\
         }}"
    );

    ([16, 8, 1], 0)
}

// ============================================================================
// Vectorized NHWC (`f16vec4` / `vec4`) Emitters for Intel Iris Xe Gen12 Xe-LP
// ============================================================================

#[expect(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    clippy::similar_names,
    reason = "NHWC vectorized Conv2D emitter handles 2x2 sliding-row, 1x2, 1x1, stride 1/2, and 1x1 pointwise paths"
)]
fn emit_conv2d_nhwc_glsl(
    out: &mut String,
    target: &TargetSpec,
    in_ch: usize,
    out_ch: usize,
    in_h: usize,
    in_w: usize,
    kernel_size: usize,
    stride: usize,
    pad: usize,
    relu: bool,
    has_residual: bool,
    dtype: VisionDType,
    accumulate_f32: bool,
) -> anyhow::Result<([u32; 3], usize)> {
    ensure!(
        out_ch.is_multiple_of(4),
        "NHWC Conv2D requires out_ch ({out_ch}) divisible by 4"
    );
    let in_c4 = in_ch.div_ceil(4);
    let out_c4 = out_ch / 4;
    let out_h = (in_h + 2 * pad - kernel_size) / stride + 1;
    let out_w = (in_w + 2 * pad - kernel_size) / stride + 1;
    let (tw, th, tz, reg_h, reg_w) = conv_nhwc_tile_geometry(out_h, out_w, out_ch, stride);
    let oc_groups_grid = out_c4.div_ceil(tz as usize);

    let need_f16 = dtype == VisionDType::F16;
    let use_f16_acc = need_f16 && !accumulate_f32;
    let v4 = dtype.glsl_vec4();
    let acc_v4 = if use_f16_acc { "f16vec4" } else { "vec4" };

    emit_vision_header(
        out,
        target,
        &format!("conv{kernel_size}x{kernel_size}_nhwc_{in_ch}to{out_ch}_{in_h}x{in_w}_s{stride}"),
        need_f16,
        false,
        [tw, th, tz],
    );

    let _ = writeln!(
        out,
        "layout(std430, set = 0, binding = 0) readonly buffer InBuf {{ {v4} in_v4[]; }};\n\
         layout(std430, set = 0, binding = 1) readonly buffer WeightBuf {{ {v4} w_v4[]; }};\n\
         layout(std430, set = 0, binding = 2) readonly buffer BiasBuf {{ {v4} b_v4[]; }};"
    );
    let out_binding = if has_residual {
        let _ = writeln!(
            out,
            "layout(std430, set = 0, binding = 3) readonly buffer ResBuf {{ {v4} res_v4[]; }};"
        );
        4
    } else {
        3
    };
    let _ = writeln!(
        out,
        "layout(std430, set = 0, binding = {out_binding}) writeonly buffer OutBuf {{ {v4} out_v4[]; }};\n\
         layout(push_constant) uniform Push {{ uint batch; }} pc;\n\
         \n\
         const uint IN_C4 = {in_c4}u;\n\
         const uint OUT_C4 = {out_c4}u;\n\
         const uint IN_H = {in_h}u;\n\
         const uint IN_W = {in_w}u;\n\
         const uint IN_ROW = {}u;\n\
         const uint IN_IMG = {}u;\n\
         const uint OUT_H = {out_h}u;\n\
         const uint OUT_W = {out_w}u;\n\
         const uint OUT_ROW = {}u;\n\
         const uint OUT_IMG = {}u;\n\
         const uint OC_GROUPS_GRID = {oc_groups_grid}u;\n",
        in_w * in_c4,
        in_h * in_w * in_c4,
        out_w * out_c4,
        out_h * out_w * out_c4,
    );

    let rh = reg_h as usize;
    let rw = reg_w as usize;
    let _ = writeln!(
        out,
        "void main() {{\n\
             uint b = gl_WorkGroupID.z / OC_GROUPS_GRID;\n\
             uint oc4 = (gl_WorkGroupID.z % OC_GROUPS_GRID) * {tz}u + gl_LocalInvocationID.z;\n\
             uint ox0 = (gl_WorkGroupID.x * {tw}u + gl_LocalInvocationID.x) * {reg_w}u;\n\
             uint oy0 = (gl_WorkGroupID.y * {th}u + gl_LocalInvocationID.y) * {reg_h}u;\n\
             if (b >= pc.batch || ox0 >= OUT_W || oy0 >= OUT_H || oc4 >= OUT_C4) return;\n\
             {acc_v4} bias_v = {acc_v4}(b_v4[oc4]);"
    );
    for dy in 0..rh {
        for dx in 0..rw {
            let _ = writeln!(out, "    {acc_v4} acc_{dy}_{dx} = bias_v;");
        }
    }
    let _ = writeln!(out, "    uint in_b_off = b * IN_IMG;");

    if kernel_size == 3 {
        let patch_h = (rh - 1) * stride + 3;
        let patch_w = (rw - 1) * stride + 3;
        let _ = writeln!(
            out,
            "    int iy0 = int(oy0 * {stride}u) - {pad};\n\
                 int ix0 = int(ox0 * {stride}u) - {pad};"
        );
        for py in 0..patch_h {
            let _ = writeln!(
                out,
                "    int iy_{py} = iy0 + {py};\n\
                     bool yok_{py} = (iy_{py} >= 0 && iy_{py} < int(IN_H));\n\
                     uint roff_{py} = yok_{py} ? uint(iy_{py}) * IN_ROW : 0u;"
            );
        }
        for px in 0..patch_w {
            let _ = writeln!(
                out,
                "    int ix_{px} = ix0 + {px};\n\
                     bool xok_{px} = (ix_{px} >= 0 && ix_{px} < int(IN_W));\n\
                     uint coff_{px} = xok_{px} ? uint(ix_{px}) * IN_C4 : 0u;"
            );
        }

        let _ = writeln!(
            out,
            "    uint w_base = oc4 * (IN_C4 * 36u);\n\
                 for (uint ic4 = 0u; ic4 < IN_C4; ++ic4) {{\n\
                     uint base = in_b_off + ic4;"
        );

        let emit_load_row = |out: &mut String, prefix: &str, py: usize| {
            for px in 0..patch_w {
                let _ = writeln!(
                    out,
                    "        {acc_v4} {prefix}{px} = (yok_{py} && xok_{px}) ? {acc_v4}(in_v4[base + roff_{py} + coff_{px}]) : {acc_v4}(0.0);"
                );
            }
        };
        let emit_fma_4x4 = |out: &mut String, x_var: &str, acc_var: &str| {
            let _ = writeln!(
                out,
                "            {acc_var} = fma({acc_v4}({x_var}.x), w0, {acc_var});\n\
                             {acc_var} = fma({acc_v4}({x_var}.y), w1, {acc_var});\n\
                             {acc_var} = fma({acc_v4}({x_var}.z), w2, {acc_var});\n\
                             {acc_var} = fma({acc_v4}({x_var}.w), w3, {acc_var});"
            );
        };

        if rh == 2 && rw == 2 && stride == 1 {
            // Sliding 2-row register pipeline with single-vector weight streaming:
            // keeps live scalars low enough for SIMD16 with 4x weight reuse per load!
            emit_load_row(out, "r", 0);
            emit_load_row(out, "s", 1);
            for ky in 0..3 {
                if ky > 0 {
                    for px in 0..patch_w {
                        let _ = writeln!(out, "        r{px} = s{px};");
                    }
                    let py_new = ky + 1;
                    for px in 0..patch_w {
                        let _ = writeln!(
                            out,
                            "        s{px} = (yok_{py_new} && xok_{px}) ? {acc_v4}(in_v4[base + roff_{py_new} + coff_{px}]) : {acc_v4}(0.0);"
                        );
                    }
                }
                for kx in 0..3 {
                    let kidx = (ky * 3 + kx) * 4;
                    for (lane, comp) in ["x", "y", "z", "w"].iter().enumerate() {
                        let _ = writeln!(
                            out,
                            "        {{ {acc_v4} wv = {acc_v4}(w_v4[w_base + {}u]);\n\
                                         acc_0_0 = fma({acc_v4}(r{kx}.{comp}), wv, acc_0_0);\n\
                                         acc_0_1 = fma({acc_v4}(r{}.{comp}), wv, acc_0_1);\n\
                                         acc_1_0 = fma({acc_v4}(s{kx}.{comp}), wv, acc_1_0);\n\
                                         acc_1_1 = fma({acc_v4}(s{}.{comp}), wv, acc_1_1); }}",
                            kidx + lane,
                            kx + 1,
                            kx + 1
                        );
                    }
                }
            }
        } else if rh == 2 && rw == 2 && stride == 2 {
            // Stride-2 sliding register pipeline: row py=2 is reused between ky=0 and ky=2!
            emit_load_row(out, "r", 0);
            emit_load_row(out, "s", 2);
            for kx in 0..3 {
                let kidx = kx * 4;
                let _ = writeln!(
                    out,
                    "        {{\n\
                                 {acc_v4} w0 = {acc_v4}(w_v4[w_base + {}u]);\n\
                                 {acc_v4} w1 = {acc_v4}(w_v4[w_base + {}u]);\n\
                                 {acc_v4} w2 = {acc_v4}(w_v4[w_base + {}u]);\n\
                                 {acc_v4} w3 = {acc_v4}(w_v4[w_base + {}u]);",
                    kidx,
                    kidx + 1,
                    kidx + 2,
                    kidx + 3
                );
                emit_fma_4x4(out, &format!("r{kx}"), "acc_0_0");
                emit_fma_4x4(out, &format!("r{}", kx + 2), "acc_0_1");
                emit_fma_4x4(out, &format!("s{kx}"), "acc_1_0");
                emit_fma_4x4(out, &format!("s{}", kx + 2), "acc_1_1");
                let _ = writeln!(out, "        }}");
            }
            for px in 0..patch_w {
                let _ = writeln!(
                    out,
                    "        r{px} = (yok_1 && xok_{px}) ? {acc_v4}(in_v4[base + roff_1 + coff_{px}]) : {acc_v4}(0.0);"
                );
            }
            emit_load_row(out, "u", 3);
            for kx in 0..3 {
                let kidx = (3 + kx) * 4;
                let _ = writeln!(
                    out,
                    "        {{\n\
                                 {acc_v4} w0 = {acc_v4}(w_v4[w_base + {}u]);\n\
                                 {acc_v4} w1 = {acc_v4}(w_v4[w_base + {}u]);\n\
                                 {acc_v4} w2 = {acc_v4}(w_v4[w_base + {}u]);\n\
                                 {acc_v4} w3 = {acc_v4}(w_v4[w_base + {}u]);",
                    kidx,
                    kidx + 1,
                    kidx + 2,
                    kidx + 3
                );
                emit_fma_4x4(out, &format!("r{kx}"), "acc_0_0");
                emit_fma_4x4(out, &format!("r{}", kx + 2), "acc_0_1");
                emit_fma_4x4(out, &format!("u{kx}"), "acc_1_0");
                emit_fma_4x4(out, &format!("u{}", kx + 2), "acc_1_1");
                let _ = writeln!(out, "        }}");
            }
            for px in 0..patch_w {
                let _ = writeln!(
                    out,
                    "        u{px} = (yok_4 && xok_{px}) ? {acc_v4}(in_v4[base + roff_4 + coff_{px}]) : {acc_v4}(0.0);"
                );
            }
            for kx in 0..3 {
                let kidx = (6 + kx) * 4;
                let _ = writeln!(
                    out,
                    "        {{\n\
                                 {acc_v4} w0 = {acc_v4}(w_v4[w_base + {}u]);\n\
                                 {acc_v4} w1 = {acc_v4}(w_v4[w_base + {}u]);\n\
                                 {acc_v4} w2 = {acc_v4}(w_v4[w_base + {}u]);\n\
                                 {acc_v4} w3 = {acc_v4}(w_v4[w_base + {}u]);",
                    kidx,
                    kidx + 1,
                    kidx + 2,
                    kidx + 3
                );
                emit_fma_4x4(out, &format!("s{kx}"), "acc_0_0");
                emit_fma_4x4(out, &format!("s{}", kx + 2), "acc_0_1");
                emit_fma_4x4(out, &format!("u{kx}"), "acc_1_0");
                emit_fma_4x4(out, &format!("u{}", kx + 2), "acc_1_1");
                let _ = writeln!(out, "        }}");
            }
        } else {
            // SIMD16-friendly 1x2 or 1x1 path: 1 row live at a time, 1 weight vec4 live at a time,
            // and 1 outer `if (yok)` check per kernel row for minimal CFG & 0 GRF spills.
            for ky in 0..3 {
                let _ = writeln!(out, "        if (yok_{ky}) {{");
                let _ = writeln!(out, "            uint row_base = base + roff_{ky};");
                for px in 0..patch_w {
                    let _ = writeln!(
                        out,
                        "            {acc_v4} r{px} = xok_{px} ? {acc_v4}(in_v4[row_base + coff_{px}]) : {acc_v4}(0.0);"
                    );
                }
                for kx in 0..3 {
                    let kidx = (ky * 3 + kx) * 4;
                    for (lane, comp) in ["x", "y", "z", "w"].iter().enumerate() {
                        let _ = writeln!(
                            out,
                            "            {{ {acc_v4} wv = {acc_v4}(w_v4[w_base + {}u]);",
                            kidx + lane
                        );
                        for dx in 0..rw {
                            let px = dx * stride + kx;
                            let _ = writeln!(
                                out,
                                "                acc_0_{dx} = fma({acc_v4}(r{px}.{comp}), wv, acc_0_{dx});"
                            );
                        }
                        let _ = writeln!(out, "            }}");
                    }
                }
                let _ = writeln!(out, "        }}");
            }
        }

        let _ = writeln!(
            out,
            "        w_base += 36u;\n\
                 }}"
        );
    } else {
        // 1x1 pointwise NHWC Conv2D: 4x4 vector FMA across rh x rw spatial pixels.
        for dy in 0..rh {
            for dx in 0..rw {
                let _ = writeln!(
                    out,
                    "    uint p_{dy}_{dx} = in_b_off + ((oy0 + {dy}u) * {stride}u) * IN_ROW + ((ox0 + {dx}u) * {stride}u) * IN_C4;"
                );
            }
        }
        let _ = writeln!(
            out,
            "    uint w_base = oc4 * (IN_C4 * 4u);\n\
                 for (uint ic4 = 0u; ic4 < IN_C4; ++ic4) {{\n\
                     {acc_v4} w0 = {acc_v4}(w_v4[w_base + 0u]);\n\
                     {acc_v4} w1 = {acc_v4}(w_v4[w_base + 1u]);\n\
                     {acc_v4} w2 = {acc_v4}(w_v4[w_base + 2u]);\n\
                     {acc_v4} w3 = {acc_v4}(w_v4[w_base + 3u]);"
        );
        for dy in 0..rh {
            for dx in 0..rw {
                let _ = writeln!(
                    out,
                    "        {{\n\
                                 {acc_v4} xv = {acc_v4}(in_v4[p_{dy}_{dx} + ic4]);\n\
                                 acc_{dy}_{dx} = fma({acc_v4}(xv.x), w0, acc_{dy}_{dx});\n\
                                 acc_{dy}_{dx} = fma({acc_v4}(xv.y), w1, acc_{dy}_{dx});\n\
                                 acc_{dy}_{dx} = fma({acc_v4}(xv.z), w2, acc_{dy}_{dx});\n\
                                 acc_{dy}_{dx} = fma({acc_v4}(xv.w), w3, acc_{dy}_{dx});\n\
                             }}"
                );
            }
        }
        let _ = writeln!(
            out,
            "        w_base += 4u;\n\
                 }}"
        );
    }

    // Vectorized NHWC epilogue: single coalesced f16vec4/vec4 store per pixel!
    let _ = writeln!(out, "    uint out_b = b * OUT_IMG + oc4;");
    for dy in 0..rh {
        for dx in 0..rw {
            let _ = writeln!(
                out,
                "    {{\n\
                             uint oidx = out_b + (oy0 + {dy}u) * OUT_ROW + (ox0 + {dx}u) * OUT_C4;"
            );
            if has_residual {
                let _ = writeln!(out, "        acc_{dy}_{dx} += {acc_v4}(res_v4[oidx]);");
            }
            if relu {
                let _ = writeln!(
                    out,
                    "        acc_{dy}_{dx} = max(acc_{dy}_{dx}, {acc_v4}(0.0));"
                );
            }
            let _ = writeln!(
                out,
                "        out_v4[oidx] = {v4}(acc_{dy}_{dx});\n\
                         }}"
            );
        }
    }
    let _ = writeln!(out, "}}");

    Ok(([tw, th, tz], 0))
}

fn emit_bilinear_upsample_add_nhwc_glsl(
    out: &mut String,
    target: &TargetSpec,
    channels: usize,
    in_h: usize,
    in_w: usize,
    dtype: VisionDType,
) -> anyhow::Result<([u32; 3], usize)> {
    ensure!(
        channels.is_multiple_of(4),
        "NHWC BilinearUpsampleAdd requires channels ({channels}) divisible by 4"
    );
    let c4 = channels / 4;
    let out_h = in_h * 2;
    let out_w = in_w * 2;
    let lw = (out_w as u32).min(8);
    let lh = (out_h as u32).min(8);
    let need_f16 = dtype == VisionDType::F16;
    let v4 = dtype.glsl_vec4();

    emit_vision_header(
        out,
        target,
        &format!("bilinear2x_add_nhwc_c{channels}_{in_h}x{in_w}"),
        need_f16,
        false,
        [lw, lh, 1],
    );

    let _ = writeln!(
        out,
        "layout(std430, set = 0, binding = 0) readonly buffer LowBuf {{ {v4} low_v4[]; }};\n\
         layout(std430, set = 0, binding = 1) readonly buffer LatBuf {{ {v4} lat_v4[]; }};\n\
         layout(std430, set = 0, binding = 2) writeonly buffer OutBuf {{ {v4} out_v4[]; }};\n\
         layout(push_constant) uniform Push {{ uint batch; }} pc;\n\
         \n\
         const uint C4 = {c4}u;\n\
         const uint IN_H = {in_h}u;\n\
         const uint IN_W = {in_w}u;\n\
         const uint OUT_H = {out_h}u;\n\
         const uint OUT_W = {out_w}u;\n\
         \n\
         void main() {{\n\
             uint ox = gl_GlobalInvocationID.x;\n\
             uint oy = gl_GlobalInvocationID.y;\n\
             uint bc4 = gl_GlobalInvocationID.z;\n\
             if (ox >= OUT_W || oy >= OUT_H || bc4 >= pc.batch * C4) return;\n\
             uint b = bc4 / C4;\n\
             uint c4 = bc4 - b * C4;\n\
             float sy = clamp((float(oy) + 0.5) * 0.5 - 0.5, 0.0, float(IN_H - 1u));\n\
             float sx = clamp((float(ox) + 0.5) * 0.5 - 0.5, 0.0, float(IN_W - 1u));\n\
             uint y0 = uint(floor(sy));\n\
             uint x0 = uint(floor(sx));\n\
             uint y1 = min(y0 + 1u, IN_H - 1u);\n\
             uint x1 = min(x0 + 1u, IN_W - 1u);\n\
             float wy = sy - float(y0);\n\
             float wx = sx - float(x0);\n\
             uint low_b = b * (IN_H * IN_W * C4) + c4;\n\
             vec4 v00 = vec4(low_v4[low_b + (y0 * IN_W + x0) * C4]);\n\
             vec4 v01 = vec4(low_v4[low_b + (y0 * IN_W + x1) * C4]);\n\
             vec4 v10 = vec4(low_v4[low_b + (y1 * IN_W + x0) * C4]);\n\
             vec4 v11 = vec4(low_v4[low_b + (y1 * IN_W + x1) * C4]);\n\
             vec4 up = mix(mix(v00, v01, wx), mix(v10, v11, wx), wy);\n\
             uint oidx = b * (OUT_H * OUT_W * C4) + (oy * OUT_W + ox) * C4 + c4;\n\
             out_v4[oidx] = {v4}(up + vec4(lat_v4[oidx]));\n\
         }}"
    );

    Ok(([lw, lh, 1], 0))
}

#[expect(
    clippy::too_many_lines,
    reason = "vectorized 4-corner NHWC 2D DSNT soft-argmax shader with vec4 subgroup reductions"
)]
fn emit_dsnt2d_nhwc_glsl(
    out: &mut String,
    target: &TargetSpec,
    num_keypoints: usize,
    height: usize,
    width: usize,
    dtype: VisionDType,
) -> anyhow::Result<([u32; 3], usize)> {
    ensure!(
        num_keypoints == 4,
        "NHWC Dsnt2dSoftArgmax currently specializes for 4 corners (got {num_keypoints})"
    );
    let hw = height * width;
    let wg = hw.next_power_of_two().clamp(32, 256) as u32;
    let need_f16 = dtype == VisionDType::F16;
    let v4 = dtype.glsl_vec4();

    emit_vision_header(
        out,
        target,
        &format!("dsnt2d_nhwc_k4_{height}x{width}"),
        need_f16,
        true,
        [wg, 1, 1],
    );

    let _ = writeln!(
        out,
        "layout(std430, set = 0, binding = 0) readonly buffer LogitBuf {{ {v4} logits_v4[]; }};\n\
         layout(std430, set = 0, binding = 1) writeonly buffer CornerBuf {{ float corners[]; }};\n\
         layout(std430, set = 0, binding = 2) writeonly buffer VarBuf {{ float vars[]; }};\n\
         layout(push_constant) uniform Push {{ uint batch; }} pc;\n\
         \n\
         const uint H = {height}u;\n\
         const uint W = {width}u;\n\
         const uint HW = {hw}u;\n\
         const uint WG = {wg}u;\n\
         \n\
         shared vec4 s_a[32];\n\
         shared vec4 s_b[32];\n\
         shared vec4 s_c[32];\n\
         \n\
         vec4 wg_max4(vec4 v) {{\n\
             vec4 sm = subgroupMax(v);\n\
             if (subgroupElect()) s_a[gl_SubgroupID] = sm;\n\
             barrier();\n\
             if (gl_SubgroupID == 0u) {{\n\
                 vec4 lv = (gl_SubgroupInvocationID < gl_NumSubgroups) ? s_a[gl_SubgroupInvocationID] : vec4(-3.402823466e+38);\n\
                 vec4 res = subgroupMax(lv);\n\
                 if (gl_SubgroupInvocationID == 0u) s_a[0] = res;\n\
             }}\n\
             barrier();\n\
             return s_a[0];\n\
         }}\n\
         \n\
         void main() {{\n\
             uint b = gl_WorkGroupID.x;\n\
             if (b >= pc.batch) return;\n\
             uint tid = gl_LocalInvocationID.x;\n\
             uint base = b * HW;\n\
             float inv_w = 1.0 / float(W);\n\
             float inv_h = 1.0 / float(H);\n\
             \n\
             vec4 lmax = vec4(-3.402823466e+38);\n\
             for (uint i = tid; i < HW; i += WG) {{\n\
                 lmax = max(lmax, vec4(logits_v4[base + i]));\n\
             }}\n\
             vec4 gmax = wg_max4(lmax);\n\
             \n\
             vec4 lw = vec4(0.0);\n\
             vec4 lwx = vec4(0.0);\n\
             vec4 lwy = vec4(0.0);\n\
             for (uint i = tid; i < HW; i += WG) {{\n\
                 vec4 w = exp(vec4(logits_v4[base + i]) - gmax);\n\
                 uint y = i / W;\n\
                 uint x = i - y * W;\n\
                 float gx = (float(x) + 0.5) * inv_w;\n\
                 float gy = (float(y) + 0.5) * inv_h;\n\
                 lw += w;\n\
                 lwx += w * gx;\n\
                 lwy += w * gy;\n\
             }}\n\
             vec4 sw = subgroupAdd(lw);\n\
             vec4 swx = subgroupAdd(lwx);\n\
             vec4 swy = subgroupAdd(lwy);\n\
             if (subgroupElect()) {{ s_a[gl_SubgroupID] = sw; s_b[gl_SubgroupID] = swx; s_c[gl_SubgroupID] = swy; }}\n\
             barrier();\n\
             if (gl_SubgroupID == 0u) {{\n\
                 bool ok = gl_SubgroupInvocationID < gl_NumSubgroups;\n\
                 vec4 tw = subgroupAdd(ok ? s_a[gl_SubgroupInvocationID] : vec4(0.0));\n\
                 vec4 tx = subgroupAdd(ok ? s_b[gl_SubgroupInvocationID] : vec4(0.0));\n\
                 vec4 ty = subgroupAdd(ok ? s_c[gl_SubgroupInvocationID] : vec4(0.0));\n\
                 if (gl_SubgroupInvocationID == 0u) {{\n\
                     vec4 inv_t = 1.0 / max(tw, vec4(1e-30));\n\
                     s_a[0] = inv_t;\n\
                     s_b[0] = tx * inv_t;\n\
                     s_c[0] = ty * inv_t;\n\
                 }}\n\
             }}\n\
             barrier();\n\
             vec4 inv_tot = s_a[0];\n\
             vec4 ex = s_b[0];\n\
             vec4 ey = s_c[0];\n\
             \n\
             vec4 lvx = vec4(0.0);\n\
             vec4 lvy = vec4(0.0);\n\
             for (uint i = tid; i < HW; i += WG) {{\n\
                 vec4 p = exp(vec4(logits_v4[base + i]) - gmax) * inv_tot;\n\
                 uint y = i / W;\n\
                 uint x = i - y * W;\n\
                 vec4 dx = vec4((float(x) + 0.5) * inv_w) - ex;\n\
                 vec4 dy = vec4((float(y) + 0.5) * inv_h) - ey;\n\
                 lvx += p * dx * dx;\n\
                 lvy += p * dy * dy;\n\
             }}\n\
             vec4 svx = subgroupAdd(lvx);\n\
             vec4 svy = subgroupAdd(lvy);\n\
             if (subgroupElect()) {{ s_b[gl_SubgroupID] = svx; s_c[gl_SubgroupID] = svy; }}\n\
             barrier();\n\
             if (gl_SubgroupID == 0u) {{\n\
                 bool ok = gl_SubgroupInvocationID < gl_NumSubgroups;\n\
                 vec4 rx = subgroupAdd(ok ? s_b[gl_SubgroupInvocationID] : vec4(0.0));\n\
                 vec4 ry = subgroupAdd(ok ? s_c[gl_SubgroupInvocationID] : vec4(0.0));\n\
                 if (gl_SubgroupInvocationID == 0u) {{\n\
                     uint ob = b * 8u;\n\
                     corners[ob + 0u] = ex.x; corners[ob + 1u] = ey.x;\n\
                     corners[ob + 2u] = ex.y; corners[ob + 3u] = ey.y;\n\
                     corners[ob + 4u] = ex.z; corners[ob + 5u] = ey.z;\n\
                     corners[ob + 6u] = ex.w; corners[ob + 7u] = ey.w;\n\
                     vars[ob + 0u] = rx.x; vars[ob + 1u] = ry.x;\n\
                     vars[ob + 2u] = rx.y; vars[ob + 3u] = ry.y;\n\
                     vars[ob + 4u] = rx.z; vars[ob + 5u] = ry.z;\n\
                     vars[ob + 6u] = rx.w; vars[ob + 7u] = ry.w;\n\
                 }}\n\
             }}\n\
         }}"
    );

    Ok(([wg, 1, 1], 3 * 32 * 16))
}

fn emit_warp_projective_crop_nhwc_glsl(
    out: &mut String,
    target: &TargetSpec,
    out_h: usize,
    out_w: usize,
    dtype: VisionDType,
) -> ([u32; 3], usize) {
    let need_f16 = dtype == VisionDType::F16;
    let v4 = dtype.glsl_vec4();

    emit_vision_header(
        out,
        target,
        &format!("warp_hrect_nhwc_{out_h}x{out_w}"),
        need_f16,
        false,
        [8, 8, 1],
    );

    // Output is [B, out_h, out_w, 2] of vec4/f16vec4 (8 padded channels: r_t, g_t, b_t, r_p, g_p, b_p, 0, 0).
    let _ = writeln!(
        out,
        "layout(std430, set = 0, binding = 0) readonly buffer FrameTBuf {{ uint frame_t[]; }};\n\
         layout(std430, set = 0, binding = 1) readonly buffer FramePrevBuf {{ uint frame_prev[]; }};\n\
         layout(std430, set = 0, binding = 2) readonly buffer HInvBuf {{ float h_inv[]; }};\n\
         layout(std430, set = 0, binding = 3) writeonly buffer CropOutBuf {{ {v4} out_v4[]; }};\n\
         layout(push_constant) uniform Push {{\n\
             uint batch;\n\
             uint src_w;\n\
             uint src_h;\n\
             uint src_stride;\n\
         }} pc;\n\
         \n\
         const uint OUT_H = {out_h}u;\n\
         const uint OUT_W = {out_w}u;\n\
         const float INV_255 = 1.0 / 255.0;\n\
         \n\
         uint load_u8_t(uint byte_idx) {{\n\
             return (frame_t[byte_idx >> 2u] >> ((byte_idx & 3u) * 8u)) & 0xFFu;\n\
         }}\n\
         \n\
         uint load_u8_prev(uint byte_idx) {{\n\
             return (frame_prev[byte_idx >> 2u] >> ((byte_idx & 3u) * 8u)) & 0xFFu;\n\
         }}\n\
         \n\
         vec3 sample_rgb_t(int x, int y) {{\n\
             if (x < 0 || y < 0 || x >= int(pc.src_w) || y >= int(pc.src_h)) return vec3(0.0);\n\
             uint base = uint(y) * pc.src_stride + uint(x) * 3u;\n\
             return vec3(float(load_u8_t(base + 2u)), float(load_u8_t(base + 1u)), float(load_u8_t(base))) * INV_255;\n\
         }}\n\
         \n\
         vec3 sample_rgb_prev(int x, int y) {{\n\
             if (x < 0 || y < 0 || x >= int(pc.src_w) || y >= int(pc.src_h)) return vec3(0.0);\n\
             uint base = uint(y) * pc.src_stride + uint(x) * 3u;\n\
             return vec3(float(load_u8_prev(base + 2u)), float(load_u8_prev(base + 1u)), float(load_u8_prev(base))) * INV_255;\n\
         }}\n\
         \n\
         void main() {{\n\
             uint ox = gl_GlobalInvocationID.x;\n\
             uint oy = gl_GlobalInvocationID.y;\n\
             uint k = gl_GlobalInvocationID.z;\n\
             if (ox >= OUT_W || oy >= OUT_H || k >= pc.batch) return;\n\
             float u = float(ox);\n\
             float v = float(oy);\n\
             uint h0 = k * 18u;\n\
             float inv_w0 = 1.0 / (h_inv[h0 + 6u] * u + h_inv[h0 + 7u] * v + h_inv[h0 + 8u]);\n\
             float sx0 = (h_inv[h0 + 0u] * u + h_inv[h0 + 1u] * v + h_inv[h0 + 2u]) * inv_w0;\n\
             float sy0 = (h_inv[h0 + 3u] * u + h_inv[h0 + 4u] * v + h_inv[h0 + 5u]) * inv_w0;\n\
             int ix0 = int(floor(sx0));\n\
             int iy0 = int(floor(sy0));\n\
             float fx0 = sx0 - float(ix0);\n\
             float fy0 = sy0 - float(iy0);\n\
             vec3 rgb_t = mix(mix(sample_rgb_t(ix0, iy0), sample_rgb_t(ix0 + 1, iy0), fx0),\n\
                              mix(sample_rgb_t(ix0, iy0 + 1), sample_rgb_t(ix0 + 1, iy0 + 1), fx0), fy0);\n\
             \n\
             uint h1 = h0 + 9u;\n\
             float inv_w1 = 1.0 / (h_inv[h1 + 6u] * u + h_inv[h1 + 7u] * v + h_inv[h1 + 8u]);\n\
             float sx1 = (h_inv[h1 + 0u] * u + h_inv[h1 + 1u] * v + h_inv[h1 + 2u]) * inv_w1;\n\
             float sy1 = (h_inv[h1 + 3u] * u + h_inv[h1 + 4u] * v + h_inv[h1 + 5u]) * inv_w1;\n\
             int ix1 = int(floor(sx1));\n\
             int iy1 = int(floor(sy1));\n\
             float fx1 = sx1 - float(ix1);\n\
             float fy1 = sy1 - float(iy1);\n\
             vec3 rgb_p = mix(mix(sample_rgb_prev(ix1, iy1), sample_rgb_prev(ix1 + 1, iy1), fx1),\n\
                              mix(sample_rgb_prev(ix1, iy1 + 1), sample_rgb_prev(ix1 + 1, iy1 + 1), fx1), fy1);\n\
             \n\
             uint oidx = (k * (OUT_H * OUT_W) + oy * OUT_W + ox) * 2u;\n\
             out_v4[oidx + 0u] = {v4}(rgb_t.r, rgb_t.g, rgb_t.b, rgb_p.r);\n\
             out_v4[oidx + 1u] = {v4}(rgb_p.g, rgb_p.b, 0.0, 0.0);\n\
         }}"
    );

    ([8, 8, 1], 0)
}

#[expect(
    clippy::too_many_arguments,
    reason = "NHWC GapGmpMlp emitter takes explicit bottleneck and MLP dimensions"
)]
fn emit_gap_gmp_mlp_nhwc_glsl(
    out: &mut String,
    target: &TargetSpec,
    in_ch: usize,
    height: usize,
    width: usize,
    hidden: usize,
    out_dim: usize,
    dtype: VisionDType,
) -> anyhow::Result<([u32; 3], usize)> {
    ensure!(
        in_ch.is_multiple_of(4),
        "NHWC GapGmpMlp requires in_ch ({in_ch}) divisible by 4"
    );
    let c4_groups = in_ch / 4;
    let wg = c4_groups
        .max(hidden)
        .max(out_dim)
        .next_power_of_two()
        .clamp(32, 256) as u32;
    let feat_dim = in_ch * 2;
    let hw = height * width;
    let need_f16 = dtype == VisionDType::F16;
    let s_ty = dtype.glsl_scalar();
    let v4 = dtype.glsl_vec4();

    emit_vision_header(
        out,
        target,
        &format!("gap_gmp_mlp_nhwc_{in_ch}to{hidden}to{out_dim}"),
        need_f16,
        false,
        [wg, 1, 1],
    );

    let _ = writeln!(
        out,
        "layout(std430, set = 0, binding = 0) readonly buffer InBuf {{ {v4} in_v4[]; }};\n\
         layout(std430, set = 0, binding = 1) readonly buffer W1Buf {{ {s_ty} w1_data[]; }};\n\
         layout(std430, set = 0, binding = 2) readonly buffer B1Buf {{ {s_ty} b1_data[]; }};\n\
         layout(std430, set = 0, binding = 3) readonly buffer W2Buf {{ {s_ty} w2_data[]; }};\n\
         layout(std430, set = 0, binding = 4) readonly buffer B2Buf {{ {s_ty} b2_data[]; }};\n\
         layout(std430, set = 0, binding = 5) writeonly buffer OutBuf {{ float out_data[]; }};\n\
         layout(push_constant) uniform Push {{ uint batch; }} pc;\n\
         \n\
         const uint IN_CH = {in_ch}u;\n\
         const uint IN_C4 = {c4_groups}u;\n\
         const uint HW = {hw}u;\n\
         const uint FEAT_DIM = {feat_dim}u;\n\
         const uint HIDDEN = {hidden}u;\n\
         const uint OUT_DIM = {out_dim}u;\n\
         \n\
         shared float s_feat[{feat_dim}];\n\
         shared float s_hid[{hidden}];\n\
         \n\
         void main() {{\n\
             uint b = gl_WorkGroupID.x;\n\
             if (b >= pc.batch) return;\n\
             uint tid = gl_LocalInvocationID.x;\n\
             if (tid < IN_C4) {{\n\
                 uint base = b * (HW * IN_C4) + tid;\n\
                 vec4 sum_v = vec4(0.0);\n\
                 vec4 max_v = vec4(-3.402823466e+38);\n\
                 for (uint i = 0u; i < HW; ++i) {{\n\
                     vec4 v = vec4(in_v4[base + i * IN_C4]);\n\
                     sum_v += v;\n\
                     max_v = max(max_v, v);\n\
                 }}\n\
                 vec4 gap = sum_v / float(HW);\n\
                 uint c0 = tid * 4u;\n\
                 s_feat[c0 + 0u] = gap.x; s_feat[c0 + 1u] = gap.y; s_feat[c0 + 2u] = gap.z; s_feat[c0 + 3u] = gap.w;\n\
                 s_feat[IN_CH + c0 + 0u] = max_v.x; s_feat[IN_CH + c0 + 1u] = max_v.y;\n\
                 s_feat[IN_CH + c0 + 2u] = max_v.z; s_feat[IN_CH + c0 + 3u] = max_v.w;\n\
             }}\n\
             barrier();\n\
             if (tid < HIDDEN) {{\n\
                 float acc = float(b1_data[tid]);\n\
                 uint row = tid * FEAT_DIM;\n\
                 for (uint i = 0u; i < FEAT_DIM; ++i) {{\n\
                     acc = fma(float(w1_data[row + i]), s_feat[i], acc);\n\
                 }}\n\
                 s_hid[tid] = max(acc, 0.0);\n\
             }}\n\
             barrier();\n\
             if (tid < OUT_DIM) {{\n\
                 float acc = float(b2_data[tid]);\n\
                 uint row = tid * HIDDEN;\n\
                 for (uint i = 0u; i < HIDDEN; ++i) {{\n\
                     acc = fma(float(w2_data[row + i]), s_hid[i], acc);\n\
                 }}\n\
                 out_data[b * OUT_DIM + tid] = acc;\n\
             }}\n\
         }}"
    );

    Ok(([wg, 1, 1], (feat_dim + hidden) * 4))
}

/// Repacks OIHW `[out_ch, in_ch, kh, kw]` weights into sequential 4x4 micro-tiled NHWC weight
/// layout `[out_ch/4, ceil(in_ch/4), kh*kw, 4 (ic_lane), 4 (oc_lane)]` (zero-padding `in_ch`
/// to a multiple of 4 when e.g. `in_ch = 6 -> 8`).
pub fn pack_weights_oihw_to_nhwc_v4(
    weights: &[f32],
    out_ch: usize,
    in_ch: usize,
    kernel_size: usize,
) -> anyhow::Result<Vec<f32>> {
    ensure!(
        out_ch.is_multiple_of(4),
        "pack_weights_oihw_to_nhwc_v4 requires out_ch ({out_ch}) divisible by 4"
    );
    let kk = kernel_size * kernel_size;
    ensure!(
        weights.len() == out_ch * in_ch * kk,
        "weight len mismatch: got {}, expected {}",
        weights.len(),
        out_ch * in_ch * kk
    );
    let ic_groups = in_ch.div_ceil(4);
    let mut out = Vec::with_capacity((out_ch / 4) * ic_groups * kk * 16);
    for og in 0..(out_ch / 4) {
        let oc0 = og * 4;
        for ig in 0..ic_groups {
            let ic0 = ig * 4;
            for k in 0..kk {
                for il in 0..4 {
                    let ic = ic0 + il;
                    for ol in 0..4 {
                        let v = if ic < in_ch {
                            weights[((oc0 + ol) * in_ch + ic) * kk + k]
                        } else {
                            0.0
                        };
                        out.push(v);
                    }
                }
            }
        }
    }
    Ok(out)
}

/// Converts planar NCHW `[batch, ch, h, w]` to 4-channel-padded NHWC `[batch, h, w, ceil(ch/4)*4]`.
pub fn nchw_to_nhwc_pad4(
    src: &[f32],
    batch: usize,
    ch: usize,
    h: usize,
    w: usize,
) -> anyhow::Result<Vec<f32>> {
    ensure!(src.len() == batch * ch * h * w);
    let c_pad = ch.next_multiple_of(4);
    let mut dst = vec![0.0_f32; batch * h * w * c_pad];
    for b in 0..batch {
        for c in 0..ch {
            for y in 0..h {
                for x in 0..w {
                    let s = ((b * ch + c) * h + y) * w + x;
                    let d = ((b * h + y) * w + x) * c_pad + c;
                    dst[d] = src[s];
                }
            }
        }
    }
    Ok(dst)
}

/// Converts 4-channel-padded NHWC `[batch, h, w, ceil(ch/4)*4]` back to planar NCHW `[batch, ch, h, w]`.
pub fn nhwc_pad4_to_nchw(
    src: &[f32],
    batch: usize,
    ch: usize,
    h: usize,
    w: usize,
) -> anyhow::Result<Vec<f32>> {
    let c_pad = ch.next_multiple_of(4);
    ensure!(src.len() == batch * h * w * c_pad);
    let mut dst = vec![0.0_f32; batch * ch * h * w];
    for b in 0..batch {
        for c in 0..ch {
            for y in 0..h {
                for x in 0..w {
                    let s = ((b * h + y) * w + x) * c_pad + c;
                    let d = ((b * ch + c) * h + y) * w + x;
                    dst[d] = src[s];
                }
            }
        }
    }
    Ok(dst)
}

// ============================================================================
// Intel Gen12 Subgroup-Tiled `fsv16` (`b_fs_yx_fsv16`) & Fused Winograd F(2x2, 3x3)
// ============================================================================

fn emit_fsv16_header(
    out: &mut String,
    target: &TargetSpec,
    name: &str,
    need_f16: bool,
    need_ballot: bool,
    need_arith: bool,
    local_size: [u32; 3],
) {
    let _ = writeln!(out, "#version 460");
    if need_ballot || need_arith {
        let _ = writeln!(out, "#extension GL_KHR_shader_subgroup_basic : require");
    }
    if need_ballot {
        let _ = writeln!(out, "#extension GL_KHR_shader_subgroup_ballot : require");
    }
    if need_arith {
        let _ = writeln!(
            out,
            "#extension GL_KHR_shader_subgroup_arithmetic : require"
        );
    }
    if need_f16 {
        let _ = writeln!(out, "#extension GL_EXT_shader_16bit_storage : require");
        let _ = writeln!(
            out,
            "#extension GL_EXT_shader_explicit_arithmetic_types_float16 : require"
        );
        if need_ballot || need_arith {
            let _ = writeln!(
                out,
                "#extension GL_EXT_shader_subgroup_extended_types_float16 : require"
            );
        }
    }
    let _ = writeln!(
        out,
        "// Auto-generated by Laminar Vision Vulkan fsv16 Lowerer (requiredSubgroupSize=16)\n\
         // Kernel: {name}\n\
         // Target: {} (subgroup={}, smem={}B, coop_mat={})\n\
         layout(local_size_x = {}, local_size_y = {}, local_size_z = {}) in;\n",
        target.id,
        target.subgroup_size,
        target.max_smem_per_block,
        target.cooperative_matrix,
        local_size[0],
        local_size[1],
        local_size[2],
    );
}

#[expect(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    clippy::similar_names,
    reason = "Direct SIMD16 subgroup-tiled fsv16 Conv2D emitter for 3x3 (s1/s2) and 1x1 layers"
)]
fn emit_conv2d_fsv16_glsl(
    out: &mut String,
    target: &TargetSpec,
    in_ch: usize,
    out_ch: usize,
    in_h: usize,
    in_w: usize,
    kernel_size: usize,
    stride: usize,
    pad: usize,
    relu: bool,
    has_residual: bool,
    dtype: VisionDType,
    accumulate_f32: bool,
) -> ([u32; 3], usize) {
    let in_c16 = in_ch.div_ceil(16);
    let out_c16 = out_ch.div_ceil(16);
    let out_h = (in_h + 2 * pad - kernel_size) / stride + 1;
    let out_w = (in_w + 2 * pad - kernel_size) / stride + 1;
    let (sg_y, reg_w) = conv_fsv16_tile_geometry(out_h, out_w, stride, kernel_size);
    let rw = reg_w as usize;

    let need_f16 = dtype == VisionDType::F16;
    let use_f16_acc = need_f16 && !accumulate_f32;
    let s_ty = dtype.glsl_scalar();
    let w_v4 = dtype.glsl_vec4();
    let acc_s = if use_f16_acc { "float16_t" } else { "float" };
    let acc_v4 = if use_f16_acc { "f16vec4" } else { "vec4" };
    // Exact k-count when in_ch < 16 (e.g. stem s2 in_ch=6) avoids wasted FMAs on zero-padded lanes.
    let k_per_blk = if in_c16 == 1 { in_ch } else { 16 };
    let k4_per_blk = k_per_blk.div_ceil(4);

    emit_fsv16_header(
        out,
        target,
        &format!("conv{kernel_size}x{kernel_size}_fsv16_{in_ch}to{out_ch}_{in_h}x{in_w}_s{stride}"),
        need_f16,
        true,
        false,
        [16, sg_y, 1],
    );

    // Weights packed as `[OUT_C16, IN_C16, KK, 4 (k4), 16 (oc_lane)]` of `f16vec4`/`vec4`
    // (64-bit / 128-bit coalesced SIMD16 weight loads -> 4x fewer weight SENDs & zero 16-bit scatter!).
    let _ = writeln!(
        out,
        "layout(std430, set = 0, binding = 0) readonly buffer InBuf {{ {s_ty} in_data[]; }};\n\
         layout(std430, set = 0, binding = 1) readonly buffer WeightBuf {{ {w_v4} w_v4[]; }};\n\
         layout(std430, set = 0, binding = 2) readonly buffer BiasBuf {{ {s_ty} b_data[]; }};"
    );
    let out_binding = if has_residual {
        let _ = writeln!(
            out,
            "layout(std430, set = 0, binding = 3) readonly buffer ResBuf {{ {s_ty} res_data[]; }};"
        );
        4
    } else {
        3
    };
    let _ = writeln!(
        out,
        "layout(std430, set = 0, binding = {out_binding}) writeonly buffer OutBuf {{ {s_ty} out_data[]; }};\n\
         layout(push_constant) uniform Push {{ uint batch; }} pc;\n\
         \n\
         const uint IN_C16 = {in_c16}u;\n\
         const uint OUT_C16 = {out_c16}u;\n\
         const uint IN_H = {in_h}u;\n\
         const uint IN_W = {in_w}u;\n\
         const uint IN_ROW = {}u;\n\
         const uint IN_PLANE = {}u;\n\
         const uint IN_IMG = {}u;\n\
         const uint OUT_H = {out_h}u;\n\
         const uint OUT_W = {out_w}u;\n\
         const uint OUT_ROW = {}u;\n\
         const uint OUT_PLANE = {}u;\n\
         const uint OUT_IMG = {}u;\n",
        in_w * 16,
        in_h * in_w * 16,
        in_c16 * in_h * in_w * 16,
        out_w * 16,
        out_h * out_w * 16,
        out_c16 * out_h * out_w * 16,
    );

    let _ = writeln!(
        out,
        "void main() {{\n\
             uint lane = gl_LocalInvocationID.x;\n\
             uint ox0 = gl_WorkGroupID.x * {reg_w}u;\n\
             uint oy = gl_WorkGroupID.y * {sg_y}u + gl_LocalInvocationID.y;\n\
             uint b = gl_WorkGroupID.z / OUT_C16;\n\
             uint oc16 = gl_WorkGroupID.z - b * OUT_C16;\n\
             if (b >= pc.batch || oy >= OUT_H || ox0 >= OUT_W) return;\n\
             {acc_s} bias_v = {acc_s}(b_data[oc16 * 16u + lane]);"
    );
    for p in 0..rw {
        let _ = writeln!(out, "    {acc_s} acc_{p} = bias_v;");
    }
    let _ = writeln!(out, "    uint in_b = b * IN_IMG;");

    if kernel_size == 3 {
        let patch_w = (rw - 1) * stride + 3;
        let _ = writeln!(out, "    int ix0 = int(ox0 * {stride}u) - {pad};");
        for px in 0..patch_w {
            let _ = writeln!(
                out,
                "    int ix_{px} = ix0 + {px};\n\
                     bool xok_{px} = (ix_{px} >= 0 && ix_{px} < int(IN_W));\n\
                     uint xoff_{px} = xok_{px} ? uint(ix_{px}) * 16u + lane : 0u;"
            );
        }
        let _ = writeln!(
            out,
            "    uint w_base = oc16 * (IN_C16 * 9u * 64u) + lane;\n\
                 for (uint ic16 = 0u; ic16 < IN_C16; ++ic16) {{\n\
                     uint in_c = in_b + ic16 * IN_PLANE;\n\
                     for (uint ky = 0u; ky < 3u; ++ky) {{\n\
                         int iy = int(oy * {stride}u + ky) - {pad};\n\
                         if (iy >= 0 && iy < int(IN_H)) {{\n\
                             uint row = in_c + uint(iy) * IN_ROW;"
        );
        for px in 0..patch_w {
            let _ = writeln!(
                out,
                "                {acc_s} r{px} = xok_{px} ? {acc_s}(in_data[row + xoff_{px}]) : {acc_s}(0.0);"
            );
        }
        let _ = writeln!(out, "                uint wk = w_base + ky * (3u * 64u);");
        for kx in 0..3 {
            let _ = writeln!(out, "                // kx = {kx}");
            for k4 in 0..k4_per_blk {
                let w_off = kx * 64 + k4 * 16;
                let _ = writeln!(
                    out,
                    "                {{ {acc_v4} wv = {acc_v4}(w_v4[wk + {w_off}u]);"
                );
                for (sub, comp) in ["x", "y", "z", "w"].iter().enumerate() {
                    let k = k4 * 4 + sub;
                    if k >= k_per_blk {
                        break;
                    }
                    for p in 0..rw {
                        let px = p * stride + kx;
                        let _ = writeln!(
                            out,
                            "                    acc_{p} = fma(subgroupBroadcast(r{px}, {k}u), wv.{comp}, acc_{p});"
                        );
                    }
                }
                let _ = writeln!(out, "                }}");
            }
        }
        let _ = writeln!(
            out,
            "            }}\n\
                     }}\n\
                     w_base += 9u * 64u;\n\
                 }}"
        );
    } else {
        // 1x1 pointwise fsv16: coalesced 16-lane load + K4-vectorized weight loads + subgroupBroadcast.
        let _ = writeln!(
            out,
            "    uint in_row_off = (oy * {stride}u) * IN_ROW;\n\
                 uint w_base = oc16 * (IN_C16 * 64u) + lane;\n\
                 for (uint ic16 = 0u; ic16 < IN_C16; ++ic16) {{\n\
                     uint row = in_b + ic16 * IN_PLANE + in_row_off;"
        );
        for p in 0..rw {
            let _ = writeln!(
                out,
                "        {acc_s} r{p} = {acc_s}(in_data[row + ((ox0 + {p}u) * {stride}u) * 16u + lane]);"
            );
        }
        for k4 in 0..k4_per_blk {
            let w_off = k4 * 16;
            let _ = writeln!(
                out,
                "        {{ {acc_v4} wv = {acc_v4}(w_v4[w_base + {w_off}u]);"
            );
            for (sub, comp) in ["x", "y", "z", "w"].iter().enumerate() {
                let k = k4 * 4 + sub;
                if k >= k_per_blk {
                    break;
                }
                for p in 0..rw {
                    let _ = writeln!(
                        out,
                        "            acc_{p} = fma(subgroupBroadcast(r{p}, {k}u), wv.{comp}, acc_{p});"
                    );
                }
            }
            let _ = writeln!(out, "        }}");
        }
        let _ = writeln!(
            out,
            "        w_base += 64u;\n\
                 }}"
        );
    }

    let _ = writeln!(
        out,
        "    uint out_row = b * OUT_IMG + oc16 * OUT_PLANE + oy * OUT_ROW + ox0 * 16u + lane;"
    );
    for p in 0..rw {
        let pix_off = p * 16;
        if has_residual {
            let _ = writeln!(
                out,
                "    acc_{p} += {acc_s}(res_data[out_row + {pix_off}u]);"
            );
        }
        if relu {
            let _ = writeln!(out, "    acc_{p} = max(acc_{p}, {acc_s}(0.0));");
        }
        let _ = writeln!(out, "    out_data[out_row + {pix_off}u] = {s_ty}(acc_{p});");
    }
    let _ = writeln!(out, "}}");

    ([16, sg_y, 1], 0)
}

#[expect(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    clippy::similar_names,
    reason = "Fused register-resident Winograd F(2x2, 3x3) fsv16 shader for stride-1 3x3 layers"
)]
fn emit_conv2d_winograd_fsv16_glsl(
    out: &mut String,
    target: &TargetSpec,
    in_ch: usize,
    out_ch: usize,
    in_h: usize,
    in_w: usize,
    relu: bool,
    has_residual: bool,
    dtype: VisionDType,
    accumulate_f32: bool,
) -> ([u32; 3], usize) {
    let in_c16 = in_ch / 16;
    let out_c16 = out_ch / 16;
    let tiles_x = in_w / 2;
    let tiles_y = in_h / 2;
    let sg_y = (tiles_y as u32).min(4);

    let need_f16 = dtype == VisionDType::F16;
    let use_f16_acc = need_f16 && !accumulate_f32;
    let s_ty = dtype.glsl_scalar();
    let acc_s = if use_f16_acc { "float16_t" } else { "float" };

    emit_fsv16_header(
        out,
        target,
        &format!("conv3x3_winograd_fsv16_{in_ch}to{out_ch}_{in_h}x{in_w}"),
        need_f16,
        true,
        false,
        [16, sg_y, 1],
    );

    let _ = writeln!(
        out,
        "layout(std430, set = 0, binding = 0) readonly buffer InBuf {{ {s_ty} in_data[]; }};\n\
         layout(std430, set = 0, binding = 1) readonly buffer WeightBuf {{ {s_ty} u_data[]; }};\n\
         layout(std430, set = 0, binding = 2) readonly buffer BiasBuf {{ {s_ty} b_data[]; }};"
    );
    let out_binding = if has_residual {
        let _ = writeln!(
            out,
            "layout(std430, set = 0, binding = 3) readonly buffer ResBuf {{ {s_ty} res_data[]; }};"
        );
        4
    } else {
        3
    };
    let _ = writeln!(
        out,
        "layout(std430, set = 0, binding = {out_binding}) writeonly buffer OutBuf {{ {s_ty} out_data[]; }};\n\
         layout(push_constant) uniform Push {{ uint batch; }} pc;\n\
         \n\
         const uint IN_C16 = {in_c16}u;\n\
         const uint OUT_C16 = {out_c16}u;\n\
         const uint H = {in_h}u;\n\
         const uint W = {in_w}u;\n\
         const uint TILES_X = {tiles_x}u;\n\
         const uint TILES_Y = {tiles_y}u;\n\
         const uint ROW_16 = {}u;\n\
         const uint PLANE_16 = {}u;\n\
         const uint IN_IMG = {}u;\n\
         const uint OUT_IMG = {}u;\n",
        in_w * 16,
        in_h * in_w * 16,
        in_c16 * in_h * in_w * 16,
        out_c16 * in_h * in_w * 16,
    );

    let _ = writeln!(
        out,
        "void main() {{\n\
             uint lane = gl_LocalInvocationID.x;\n\
             uint tx = gl_WorkGroupID.x;\n\
             uint ty = gl_WorkGroupID.y * {sg_y}u + gl_LocalInvocationID.y;\n\
             uint b = gl_WorkGroupID.z / OUT_C16;\n\
             uint oc16 = gl_WorkGroupID.z - b * OUT_C16;\n\
             if (b >= pc.batch || tx >= TILES_X || ty >= TILES_Y) return;\n\
             uint ox0 = tx * 2u;\n\
             uint oy0 = ty * 2u;\n\
             int ix0 = int(ox0) - 1;\n\
             int iy0 = int(oy0) - 1;"
    );

    for i in 0..4 {
        let _ = writeln!(
            out,
            "    int iy_{i} = iy0 + {i}; bool yok_{i} = (iy_{i} >= 0 && iy_{i} < int(H)); uint roff_{i} = yok_{i} ? uint(iy_{i}) * ROW_16 : 0u;\n\
                 int ix_{i} = ix0 + {i}; bool xok_{i} = (ix_{i} >= 0 && ix_{i} < int(W)); uint coff_{i} = xok_{i} ? uint(ix_{i}) * 16u + lane : 0u;"
        );
    }
    for t in 0..16 {
        let _ = writeln!(out, "    {acc_s} m_{t} = {acc_s}(0.0);");
    }

    let _ = writeln!(
        out,
        "    uint in_b = b * IN_IMG;\n\
             uint u_base = oc16 * (IN_C16 * 16u * 256u) + lane;\n\
             for (uint ic16 = 0u; ic16 < IN_C16; ++ic16) {{\n\
                 uint in_c = in_b + ic16 * PLANE_16;"
    );
    // Load 4x4 input tile (coalesced 16-channel loads) and transform V = B^T d B in registers.
    for r in 0..4 {
        for c in 0..4 {
            let _ = writeln!(
                out,
                "        {acc_s} d_{r}_{c} = (yok_{r} && xok_{c}) ? {acc_s}(in_data[in_c + roff_{r} + coff_{c}]) : {acc_s}(0.0);"
            );
        }
    }
    for c in 0..4 {
        let _ = writeln!(
            out,
            "        {acc_s} t_0_{c} = d_0_{c} - d_2_{c};\n\
                     {acc_s} t_1_{c} = d_1_{c} + d_2_{c};\n\
                     {acc_s} t_2_{c} = d_2_{c} - d_1_{c};\n\
                     {acc_s} t_3_{c} = d_1_{c} - d_3_{c};"
        );
    }
    for r in 0..4 {
        let base_t = r * 4;
        let _ = writeln!(
            out,
            "        {acc_s} v_{} = t_{r}_0 - t_{r}_2;\n\
                     {acc_s} v_{} = t_{r}_1 + t_{r}_2;\n\
                     {acc_s} v_{} = t_{r}_2 - t_{r}_1;\n\
                     {acc_s} v_{} = t_{r}_1 - t_{r}_3;",
            base_t,
            base_t + 1,
            base_t + 2,
            base_t + 3
        );
    }
    // 16 Winograd domain dot-products (2.25x fewer FMAs than direct 3x3!).
    for t in 0..16 {
        let t_off = t * 256;
        for k in 0..16 {
            let u_off = t_off + k * 16;
            let _ = writeln!(
                out,
                "        m_{t} = fma(subgroupBroadcast(v_{t}, {k}u), {acc_s}(u_data[u_base + {u_off}u]), m_{t});"
            );
        }
    }
    let _ = writeln!(
        out,
        "        u_base += 16u * 256u;\n\
             }}"
    );

    // Inverse transform Y = A^T M A in registers + fused bias + residual + ReLU.
    for c in 0..4 {
        let _ = writeln!(
            out,
            "    {acc_s} s0_{c} = m_{} + m_{} + m_{};\n\
                 {acc_s} s1_{c} = m_{} - m_{} - m_{};",
            c,
            4 + c,
            8 + c,
            4 + c,
            8 + c,
            12 + c
        );
    }
    let _ = writeln!(
        out,
        "    {acc_s} bias_v = {acc_s}(b_data[oc16 * 16u + lane]);\n\
             {acc_s} y00 = s0_0 + s0_1 + s0_2 + bias_v;\n\
             {acc_s} y01 = s0_1 - s0_2 - s0_3 + bias_v;\n\
             {acc_s} y10 = s1_0 + s1_1 + s1_2 + bias_v;\n\
             {acc_s} y11 = s1_1 - s1_2 - s1_3 + bias_v;\n\
             uint ob = b * OUT_IMG + oc16 * PLANE_16 + oy0 * ROW_16 + ox0 * 16u + lane;"
    );
    for (name, off) in [
        ("y00", "0u"),
        ("y01", "16u"),
        ("y10", "ROW_16"),
        ("y11", "ROW_16 + 16u"),
    ] {
        if has_residual {
            let _ = writeln!(out, "    {name} += {acc_s}(res_data[ob + {off}]);");
        }
        if relu {
            let _ = writeln!(out, "    {name} = max({name}, {acc_s}(0.0));");
        }
        let _ = writeln!(out, "    out_data[ob + {off}] = {s_ty}({name});");
    }
    let _ = writeln!(out, "}}");

    ([16, sg_y, 1], 0)
}

fn emit_bilinear_upsample_add_fsv16_glsl(
    out: &mut String,
    target: &TargetSpec,
    channels: usize,
    in_h: usize,
    in_w: usize,
    dtype: VisionDType,
) -> ([u32; 3], usize) {
    let c16 = channels.div_ceil(16);
    let out_h = in_h * 2;
    let out_w = in_w * 2;
    let sg_y = (out_h as u32).min(4);
    let need_f16 = dtype == VisionDType::F16;
    let s_ty = dtype.glsl_scalar();

    emit_fsv16_header(
        out,
        target,
        &format!("bilinear2x_add_fsv16_c{channels}_{in_h}x{in_w}"),
        need_f16,
        false,
        false,
        [16, sg_y, 1],
    );

    let _ = writeln!(
        out,
        "layout(std430, set = 0, binding = 0) readonly buffer LowBuf {{ {s_ty} low_data[]; }};\n\
         layout(std430, set = 0, binding = 1) readonly buffer LatBuf {{ {s_ty} lat_data[]; }};\n\
         layout(std430, set = 0, binding = 2) writeonly buffer OutBuf {{ {s_ty} out_data[]; }};\n\
         layout(push_constant) uniform Push {{ uint batch; }} pc;\n\
         \n\
         const uint C16 = {c16}u;\n\
         const uint IN_H = {in_h}u;\n\
         const uint IN_W = {in_w}u;\n\
         const uint OUT_H = {out_h}u;\n\
         const uint OUT_W = {out_w}u;\n\
         \n\
         void main() {{\n\
             uint lane = gl_LocalInvocationID.x;\n\
             uint ox = gl_WorkGroupID.x;\n\
             uint oy = gl_WorkGroupID.y * {sg_y}u + gl_LocalInvocationID.y;\n\
             uint bc16 = gl_WorkGroupID.z;\n\
             if (ox >= OUT_W || oy >= OUT_H || bc16 >= pc.batch * C16) return;\n\
             float sy = clamp((float(oy) + 0.5) * 0.5 - 0.5, 0.0, float(IN_H - 1u));\n\
             float sx = clamp((float(ox) + 0.5) * 0.5 - 0.5, 0.0, float(IN_W - 1u));\n\
             uint y0 = uint(floor(sy));\n\
             uint x0 = uint(floor(sx));\n\
             uint y1 = min(y0 + 1u, IN_H - 1u);\n\
             uint x1 = min(x0 + 1u, IN_W - 1u);\n\
             float wy = sy - float(y0);\n\
             float wx = sx - float(x0);\n\
             uint low_b = bc16 * (IN_H * IN_W * 16u) + lane;\n\
             float v00 = float(low_data[low_b + (y0 * IN_W + x0) * 16u]);\n\
             float v01 = float(low_data[low_b + (y0 * IN_W + x1) * 16u]);\n\
             float v10 = float(low_data[low_b + (y1 * IN_W + x0) * 16u]);\n\
             float v11 = float(low_data[low_b + (y1 * IN_W + x1) * 16u]);\n\
             float up = mix(mix(v00, v01, wx), mix(v10, v11, wx), wy);\n\
             uint oidx = bc16 * (OUT_H * OUT_W * 16u) + (oy * OUT_W + ox) * 16u + lane;\n\
             out_data[oidx] = {s_ty}(up + float(lat_data[oidx]));\n\
         }}"
    );

    ([16, sg_y, 1], 0)
}

#[expect(
    clippy::too_many_lines,
    reason = "fsv16 2D DSNT soft-argmax shader with FP32 subgroup reductions"
)]
fn emit_dsnt2d_fsv16_glsl(
    out: &mut String,
    target: &TargetSpec,
    num_keypoints: usize,
    height: usize,
    width: usize,
    dtype: VisionDType,
) -> ([u32; 3], usize) {
    let hw = height * width;
    let wg = hw.next_power_of_two().clamp(32, 256) as u32;
    let kp_c16 = num_keypoints.div_ceil(16);
    let need_f16 = dtype == VisionDType::F16;
    let s_ty = dtype.glsl_scalar();

    emit_fsv16_header(
        out,
        target,
        &format!("dsnt2d_fsv16_k{num_keypoints}_{height}x{width}"),
        need_f16,
        false,
        true,
        [wg, 1, 1],
    );

    let _ = writeln!(
        out,
        "layout(std430, set = 0, binding = 0) readonly buffer LogitBuf {{ {s_ty} logits[]; }};\n\
         layout(std430, set = 0, binding = 1) writeonly buffer CornerBuf {{ float corners[]; }};\n\
         layout(std430, set = 0, binding = 2) writeonly buffer VarBuf {{ float vars[]; }};\n\
         layout(push_constant) uniform Push {{ uint batch; }} pc;\n\
         \n\
         const uint NUM_KP = {num_keypoints}u;\n\
         const uint KP_C16 = {kp_c16}u;\n\
         const uint H = {height}u;\n\
         const uint W = {width}u;\n\
         const uint HW = {hw}u;\n\
         const uint WG = {wg}u;\n\
         \n\
         shared float s_max[32];\n\
         shared float s_sum[32];\n\
         shared float s_x[32];\n\
         shared float s_y[32];\n\
         \n\
         void main() {{\n\
             uint kp_idx = gl_WorkGroupID.x;\n\
             if (kp_idx >= pc.batch * NUM_KP) return;\n\
             uint b = kp_idx / NUM_KP;\n\
             uint kp = kp_idx - b * NUM_KP;\n\
             uint c16 = kp >> 4u;\n\
             uint lane = kp & 15u;\n\
             uint base = (b * KP_C16 + c16) * (HW * 16u) + lane;\n\
             uint tid = gl_LocalInvocationID.x;\n\
             float inv_w = 1.0 / float(W);\n\
             float inv_h = 1.0 / float(H);\n\
             \n\
             float lmax = -3.402823466e+38;\n\
             for (uint i = tid; i < HW; i += WG) {{\n\
                 lmax = max(lmax, float(logits[base + i * 16u]));\n\
             }}\n\
             float sm = subgroupMax(lmax);\n\
             if (subgroupElect()) s_max[gl_SubgroupID] = sm;\n\
             barrier();\n\
             if (gl_SubgroupID == 0u) {{\n\
                 float lv = (gl_SubgroupInvocationID < gl_NumSubgroups) ? s_max[gl_SubgroupInvocationID] : -3.402823466e+38;\n\
                 float r = subgroupMax(lv);\n\
                 if (gl_SubgroupInvocationID == 0u) s_max[0] = r;\n\
             }}\n\
             barrier();\n\
             float gmax = s_max[0];\n\
             \n\
             float lw = 0.0, lwx = 0.0, lwy = 0.0;\n\
             for (uint i = tid; i < HW; i += WG) {{\n\
                 float w = exp(float(logits[base + i * 16u]) - gmax);\n\
                 uint y = i / W;\n\
                 uint x = i - y * W;\n\
                 lw += w;\n\
                 lwx += w * ((float(x) + 0.5) * inv_w);\n\
                 lwy += w * ((float(y) + 0.5) * inv_h);\n\
             }}\n\
             float sw = subgroupAdd(lw);\n\
             float swx = subgroupAdd(lwx);\n\
             float swy = subgroupAdd(lwy);\n\
             if (subgroupElect()) {{ s_sum[gl_SubgroupID] = sw; s_x[gl_SubgroupID] = swx; s_y[gl_SubgroupID] = swy; }}\n\
             barrier();\n\
             if (gl_SubgroupID == 0u) {{\n\
                 bool ok = gl_SubgroupInvocationID < gl_NumSubgroups;\n\
                 float tw = subgroupAdd(ok ? s_sum[gl_SubgroupInvocationID] : 0.0);\n\
                 float tx = subgroupAdd(ok ? s_x[gl_SubgroupInvocationID] : 0.0);\n\
                 float ty = subgroupAdd(ok ? s_y[gl_SubgroupInvocationID] : 0.0);\n\
                 if (gl_SubgroupInvocationID == 0u) {{\n\
                     float inv_t = 1.0 / max(tw, 1e-30);\n\
                     s_sum[0] = inv_t;\n\
                     s_x[0] = tx * inv_t;\n\
                     s_y[0] = ty * inv_t;\n\
                 }}\n\
             }}\n\
             barrier();\n\
             float inv_tot = s_sum[0];\n\
             float ex = s_x[0];\n\
             float ey = s_y[0];\n\
             \n\
             float lvx = 0.0, lvy = 0.0;\n\
             for (uint i = tid; i < HW; i += WG) {{\n\
                 float p = exp(float(logits[base + i * 16u]) - gmax) * inv_tot;\n\
                 uint y = i / W;\n\
                 uint x = i - y * W;\n\
                 float dx = (float(x) + 0.5) * inv_w - ex;\n\
                 float dy = (float(y) + 0.5) * inv_h - ey;\n\
                 lvx += p * dx * dx;\n\
                 lvy += p * dy * dy;\n\
             }}\n\
             float svx = subgroupAdd(lvx);\n\
             float svy = subgroupAdd(lvy);\n\
             if (subgroupElect()) {{ s_x[gl_SubgroupID] = svx; s_y[gl_SubgroupID] = svy; }}\n\
             barrier();\n\
             if (gl_SubgroupID == 0u) {{\n\
                 bool ok = gl_SubgroupInvocationID < gl_NumSubgroups;\n\
                 float rx = subgroupAdd(ok ? s_x[gl_SubgroupInvocationID] : 0.0);\n\
                 float ry = subgroupAdd(ok ? s_y[gl_SubgroupInvocationID] : 0.0);\n\
                 if (gl_SubgroupInvocationID == 0u) {{\n\
                     corners[kp_idx * 2u + 0u] = ex;\n\
                     corners[kp_idx * 2u + 1u] = ey;\n\
                     vars[kp_idx * 2u + 0u] = rx;\n\
                     vars[kp_idx * 2u + 1u] = ry;\n\
                 }}\n\
             }}\n\
         }}"
    );

    ([wg, 1, 1], 4 * 32 * 4)
}

fn emit_warp_projective_crop_fsv16_glsl(
    out: &mut String,
    target: &TargetSpec,
    out_h: usize,
    out_w: usize,
    dtype: VisionDType,
) -> ([u32; 3], usize) {
    let need_f16 = dtype == VisionDType::F16;
    let s_ty = dtype.glsl_scalar();

    emit_vision_header(
        out,
        target,
        &format!("warp_hrect_fsv16_{out_h}x{out_w}"),
        need_f16,
        false,
        [8, 8, 1],
    );

    // Output is [B, 1, out_h, out_w, 16] (channels 0..6 populated, 6..16 zero).
    let _ = writeln!(
        out,
        "layout(std430, set = 0, binding = 0) readonly buffer FrameTBuf {{ uint frame_t[]; }};\n\
         layout(std430, set = 0, binding = 1) readonly buffer FramePrevBuf {{ uint frame_prev[]; }};\n\
         layout(std430, set = 0, binding = 2) readonly buffer HInvBuf {{ float h_inv[]; }};\n\
         layout(std430, set = 0, binding = 3) writeonly buffer CropOutBuf {{ {s_ty} out_data[]; }};\n\
         layout(push_constant) uniform Push {{\n\
             uint batch;\n\
             uint src_w;\n\
             uint src_h;\n\
             uint src_stride;\n\
         }} pc;\n\
         \n\
         const uint OUT_H = {out_h}u;\n\
         const uint OUT_W = {out_w}u;\n\
         const float INV_255 = 1.0 / 255.0;\n\
         \n\
         uint load_u8_t(uint byte_idx) {{\n\
             return (frame_t[byte_idx >> 2u] >> ((byte_idx & 3u) * 8u)) & 0xFFu;\n\
         }}\n\
         uint load_u8_prev(uint byte_idx) {{\n\
             return (frame_prev[byte_idx >> 2u] >> ((byte_idx & 3u) * 8u)) & 0xFFu;\n\
         }}\n\
         vec3 sample_rgb_t(int x, int y) {{\n\
             if (x < 0 || y < 0 || x >= int(pc.src_w) || y >= int(pc.src_h)) return vec3(0.0);\n\
             uint base = uint(y) * pc.src_stride + uint(x) * 3u;\n\
             return vec3(float(load_u8_t(base + 2u)), float(load_u8_t(base + 1u)), float(load_u8_t(base))) * INV_255;\n\
         }}\n\
         vec3 sample_rgb_prev(int x, int y) {{\n\
             if (x < 0 || y < 0 || x >= int(pc.src_w) || y >= int(pc.src_h)) return vec3(0.0);\n\
             uint base = uint(y) * pc.src_stride + uint(x) * 3u;\n\
             return vec3(float(load_u8_prev(base + 2u)), float(load_u8_prev(base + 1u)), float(load_u8_prev(base))) * INV_255;\n\
         }}\n\
         \n\
         void main() {{\n\
             uint ox = gl_GlobalInvocationID.x;\n\
             uint oy = gl_GlobalInvocationID.y;\n\
             uint k = gl_GlobalInvocationID.z;\n\
             if (ox >= OUT_W || oy >= OUT_H || k >= pc.batch) return;\n\
             float u = float(ox);\n\
             float v = float(oy);\n\
             uint h0 = k * 18u;\n\
             float inv_w0 = 1.0 / (h_inv[h0 + 6u] * u + h_inv[h0 + 7u] * v + h_inv[h0 + 8u]);\n\
             float sx0 = (h_inv[h0 + 0u] * u + h_inv[h0 + 1u] * v + h_inv[h0 + 2u]) * inv_w0;\n\
             float sy0 = (h_inv[h0 + 3u] * u + h_inv[h0 + 4u] * v + h_inv[h0 + 5u]) * inv_w0;\n\
             int ix0 = int(floor(sx0)); int iy0 = int(floor(sy0));\n\
             float fx0 = sx0 - float(ix0); float fy0 = sy0 - float(iy0);\n\
             vec3 rgb_t = mix(mix(sample_rgb_t(ix0, iy0), sample_rgb_t(ix0 + 1, iy0), fx0),\n\
                              mix(sample_rgb_t(ix0, iy0 + 1), sample_rgb_t(ix0 + 1, iy0 + 1), fx0), fy0);\n\
             uint h1 = h0 + 9u;\n\
             float inv_w1 = 1.0 / (h_inv[h1 + 6u] * u + h_inv[h1 + 7u] * v + h_inv[h1 + 8u]);\n\
             float sx1 = (h_inv[h1 + 0u] * u + h_inv[h1 + 1u] * v + h_inv[h1 + 2u]) * inv_w1;\n\
             float sy1 = (h_inv[h1 + 3u] * u + h_inv[h1 + 4u] * v + h_inv[h1 + 5u]) * inv_w1;\n\
             int ix1 = int(floor(sx1)); int iy1 = int(floor(sy1));\n\
             float fx1 = sx1 - float(ix1); float fy1 = sy1 - float(iy1);\n\
             vec3 rgb_p = mix(mix(sample_rgb_prev(ix1, iy1), sample_rgb_prev(ix1 + 1, iy1), fx1),\n\
                              mix(sample_rgb_prev(ix1, iy1 + 1), sample_rgb_prev(ix1 + 1, iy1 + 1), fx1), fy1);\n\
             uint ob = (k * (OUT_H * OUT_W) + oy * OUT_W + ox) * 16u;\n\
             out_data[ob + 0u] = {s_ty}(rgb_t.r);\n\
             out_data[ob + 1u] = {s_ty}(rgb_t.g);\n\
             out_data[ob + 2u] = {s_ty}(rgb_t.b);\n\
             out_data[ob + 3u] = {s_ty}(rgb_p.r);\n\
             out_data[ob + 4u] = {s_ty}(rgb_p.g);\n\
             out_data[ob + 5u] = {s_ty}(rgb_p.b);\n\
         }}"
    );

    ([8, 8, 1], 0)
}

#[expect(
    clippy::too_many_arguments,
    reason = "fsv16 GapGmpMlp emitter takes explicit bottleneck and MLP dimensions"
)]
fn emit_gap_gmp_mlp_fsv16_glsl(
    out: &mut String,
    target: &TargetSpec,
    in_ch: usize,
    height: usize,
    width: usize,
    hidden: usize,
    out_dim: usize,
    dtype: VisionDType,
) -> ([u32; 3], usize) {
    let c16_groups = in_ch.div_ceil(16);
    let wg = in_ch
        .max(hidden)
        .max(out_dim)
        .next_power_of_two()
        .clamp(32, 256) as u32;
    let feat_dim = in_ch * 2;
    let hw = height * width;
    let need_f16 = dtype == VisionDType::F16;
    let s_ty = dtype.glsl_scalar();

    emit_vision_header(
        out,
        target,
        &format!("gap_gmp_mlp_fsv16_{in_ch}to{hidden}to{out_dim}"),
        need_f16,
        false,
        [wg, 1, 1],
    );

    let _ = writeln!(
        out,
        "layout(std430, set = 0, binding = 0) readonly buffer InBuf {{ {s_ty} in_data[]; }};\n\
         layout(std430, set = 0, binding = 1) readonly buffer W1Buf {{ {s_ty} w1_data[]; }};\n\
         layout(std430, set = 0, binding = 2) readonly buffer B1Buf {{ {s_ty} b1_data[]; }};\n\
         layout(std430, set = 0, binding = 3) readonly buffer W2Buf {{ {s_ty} w2_data[]; }};\n\
         layout(std430, set = 0, binding = 4) readonly buffer B2Buf {{ {s_ty} b2_data[]; }};\n\
         layout(std430, set = 0, binding = 5) writeonly buffer OutBuf {{ float out_data[]; }};\n\
         layout(push_constant) uniform Push {{ uint batch; }} pc;\n\
         \n\
         const uint IN_CH = {in_ch}u;\n\
         const uint IN_C16 = {c16_groups}u;\n\
         const uint HW = {hw}u;\n\
         const uint FEAT_DIM = {feat_dim}u;\n\
         const uint HIDDEN = {hidden}u;\n\
         const uint OUT_DIM = {out_dim}u;\n\
         \n\
         shared float s_feat[{feat_dim}];\n\
         shared float s_hid[{hidden}];\n\
         \n\
         void main() {{\n\
             uint b = gl_WorkGroupID.x;\n\
             if (b >= pc.batch) return;\n\
             uint tid = gl_LocalInvocationID.x;\n\
             if (tid < IN_CH) {{\n\
                 uint c16 = tid >> 4u;\n\
                 uint lane = tid & 15u;\n\
                 uint base = (b * IN_C16 + c16) * (HW * 16u) + lane;\n\
                 float sum_v = 0.0;\n\
                 float max_v = -3.402823466e+38;\n\
                 for (uint i = 0u; i < HW; ++i) {{\n\
                     float v = float(in_data[base + i * 16u]);\n\
                     sum_v += v;\n\
                     max_v = max(max_v, v);\n\
                 }}\n\
                 s_feat[tid] = sum_v / float(HW);\n\
                 s_feat[IN_CH + tid] = max_v;\n\
             }}\n\
             barrier();\n\
             if (tid < HIDDEN) {{\n\
                 float acc = float(b1_data[tid]);\n\
                 uint row = tid * FEAT_DIM;\n\
                 for (uint i = 0u; i < FEAT_DIM; ++i) {{\n\
                     acc = fma(float(w1_data[row + i]), s_feat[i], acc);\n\
                 }}\n\
                 s_hid[tid] = max(acc, 0.0);\n\
             }}\n\
             barrier();\n\
             if (tid < OUT_DIM) {{\n\
                 float acc = float(b2_data[tid]);\n\
                 uint row = tid * HIDDEN;\n\
                 for (uint i = 0u; i < HIDDEN; ++i) {{\n\
                     acc = fma(float(w2_data[row + i]), s_hid[i], acc);\n\
                 }}\n\
                 out_data[b * OUT_DIM + tid] = acc;\n\
             }}\n\
         }}"
    );

    ([wg, 1, 1], (feat_dim + hidden) * 4)
}

/// Repacks OIHW `[out_ch, in_ch, kh, kw]` weights into K4-vectorized SIMD16 `fsv16` layout
/// `[ceil(out_ch/16), ceil(in_ch/16), kh*kw, 4 (k4), 16 (oc_lane), 4 (k_sub)]`,
/// allowing 64-bit `f16vec4` / 128-bit `vec4` coalesced SIMD16 weight loads (4x fewer SENDs).
pub fn pack_weights_oihw_to_fsv16(
    weights: &[f32],
    out_ch: usize,
    in_ch: usize,
    kernel_size: usize,
) -> anyhow::Result<Vec<f32>> {
    let kk = kernel_size * kernel_size;
    ensure!(
        weights.len() == out_ch * in_ch * kk,
        "weight len mismatch: got {}, expected {}",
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
                for k4 in 0..4 {
                    for ol in 0..16 {
                        let oc = ob * 16 + ol;
                        if oc >= out_ch {
                            continue;
                        }
                        let v4_base = dst_base + (k4 * 16 + ol) * 4;
                        for sub in 0..4 {
                            let ic = ib * 16 + k4 * 4 + sub;
                            if ic < in_ch {
                                out[v4_base + sub] = weights[(oc * in_ch + ic) * kk + k];
                            }
                        }
                    }
                }
            }
        }
    }
    Ok(out)
}

/// Offline FP64 Winograd `F(2x2, 3x3)` filter transform `U = G g G^T` packed into `fsv16` layout
/// `[out_ch/16, in_ch/16, 16 (freq), 16 (ic_lane), 16 (oc_lane)]`.
pub fn pack_weights_oihw_to_winograd_fsv16(
    weights: &[f32],
    out_ch: usize,
    in_ch: usize,
) -> anyhow::Result<Vec<f32>> {
    const G: [[f64; 3]; 4] = [
        [1.0, 0.0, 0.0],
        [0.5, 0.5, 0.5],
        [0.5, -0.5, 0.5],
        [0.0, 0.0, 1.0],
    ];
    ensure!(
        out_ch.is_multiple_of(16) && in_ch.is_multiple_of(16),
        "Winograd fsv16 requires in_ch ({in_ch}) and out_ch ({out_ch}) divisible by 16"
    );
    ensure!(weights.len() == out_ch * in_ch * 9);
    let oc_blocks = out_ch / 16;
    let ic_blocks = in_ch / 16;
    let mut out = vec![0.0_f32; oc_blocks * ic_blocks * 16 * 256];

    for ob in 0..oc_blocks {
        for ib in 0..ic_blocks {
            let blk_base = (ob * ic_blocks + ib) * 16 * 256;
            for il in 0..16 {
                let ic = ib * 16 + il;
                for ol in 0..16 {
                    let oc = ob * 16 + ol;
                    let w_off = (oc * in_ch + ic) * 9;
                    let mut tmp = [[0.0_f64; 3]; 4];
                    for (r, g_row) in G.iter().enumerate() {
                        for c in 0..3 {
                            tmp[r][c] = g_row[0] * f64::from(weights[w_off + c])
                                + g_row[1] * f64::from(weights[w_off + 3 + c])
                                + g_row[2] * f64::from(weights[w_off + 6 + c]);
                        }
                    }
                    for (r, tmp_row) in tmp.iter().enumerate() {
                        for (c, g_col) in G.iter().enumerate() {
                            let u = tmp_row[0] * g_col[0]
                                + tmp_row[1] * g_col[1]
                                + tmp_row[2] * g_col[2];
                            let freq = r * 4 + c;
                            out[blk_base + freq * 256 + il * 16 + ol] = u as f32;
                        }
                    }
                }
            }
        }
    }
    Ok(out)
}

/// Converts planar NCHW `[batch, ch, h, w]` to `fsv16` `[batch, ceil(ch/16), h, w, 16]`.
pub fn nchw_to_fsv16(
    src: &[f32],
    batch: usize,
    ch: usize,
    h: usize,
    w: usize,
) -> anyhow::Result<Vec<f32>> {
    ensure!(src.len() == batch * ch * h * w);
    let c16 = ch.div_ceil(16);
    let mut dst = vec![0.0_f32; batch * c16 * h * w * 16];
    for b in 0..batch {
        for c in 0..ch {
            let cb = c / 16;
            let lane = c % 16;
            for y in 0..h {
                for x in 0..w {
                    let s = ((b * ch + c) * h + y) * w + x;
                    let d = ((((b * c16 + cb) * h + y) * w + x) * 16) + lane;
                    dst[d] = src[s];
                }
            }
        }
    }
    Ok(dst)
}

/// Converts `fsv16` `[batch, ceil(ch/16), h, w, 16]` back to planar NCHW `[batch, ch, h, w]`.
pub fn fsv16_to_nchw(
    src: &[f32],
    batch: usize,
    ch: usize,
    h: usize,
    w: usize,
) -> anyhow::Result<Vec<f32>> {
    let c16 = ch.div_ceil(16);
    ensure!(src.len() == batch * c16 * h * w * 16);
    let mut dst = vec![0.0_f32; batch * ch * h * w];
    for b in 0..batch {
        for c in 0..ch {
            let cb = c / 16;
            let lane = c % 16;
            for y in 0..h {
                for x in 0..w {
                    let s = ((((b * c16 + cb) * h + y) * w + x) * 16) + lane;
                    let d = ((b * ch + c) * h + y) * w + x;
                    dst[d] = src[s];
                }
            }
        }
    }
    Ok(dst)
}

// ============================================================================
// IEEE-754 FP16 <-> FP32 & Weight Packing Helpers
// ============================================================================

/// Converts an `f32` scalar to IEEE-754 binary16 (`u16` bit pattern, round-to-nearest-even).
#[must_use]
pub fn f32_to_f16_bits(x: f32) -> u16 {
    let bits = x.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xFF).cast_signed();
    let mant = bits & 0x007F_FFFF;

    if exp == 255 {
        // Inf or NaN
        return sign | 0x7C00 | u16::from(mant != 0);
    }
    let new_exp = exp - 127 + 15;
    if new_exp >= 31 {
        return sign | 0x7C00; // overflow -> Inf
    }
    if new_exp <= 0 {
        if new_exp < -10 {
            return sign;
        }
        let m = (mant | 0x0080_0000) >> (14 - new_exp);
        let round_bit = (mant | 0x0080_0000) >> (13 - new_exp) & 1;
        return sign | (m as u16).wrapping_add(round_bit as u16);
    }
    let mut h_mant = (mant >> 13) as u16;
    let rem = mant & 0x1FFF;
    if rem > 0x1000 || (rem == 0x1000 && (h_mant & 1) != 0) {
        h_mant += 1;
        if h_mant == 0x0400 {
            let e = (new_exp + 1).cast_unsigned() as u16;
            if e >= 31 {
                return sign | 0x7C00;
            }
            return sign | (e << 10);
        }
    }
    sign | ((new_exp.cast_unsigned() as u16) << 10) | h_mant
}

/// Converts an IEEE-754 binary16 bit pattern (`u16`) to `f32`.
#[must_use]
pub fn f16_bits_to_f32(h: u16) -> f32 {
    let sign = u32::from(h & 0x8000) << 16;
    let exp = u32::from((h >> 10) & 0x1F);
    let mant = u32::from(h & 0x03FF);

    let bits = if exp == 0 {
        if mant == 0 {
            sign
        } else {
            let mut m = mant;
            let mut e = 127 - 14;
            while (m & 0x0400) == 0 {
                m <<= 1;
                e -= 1;
            }
            m &= 0x03FF;
            sign | (e << 23) | (m << 13)
        }
    } else if exp == 31 {
        sign | 0x7F80_0000 | (mant << 13)
    } else {
        sign | ((exp + 127 - 15) << 23) | (mant << 13)
    };
    f32::from_bits(bits)
}

/// Repacks standard OIHW `[out_ch, in_ch, kh, kw]` weights into OC4-interleaved
/// `[out_ch / 4, in_ch, kh, kw, 4]` layout for single-instruction `vec4`/`f16vec4` loads.
pub fn pack_weights_oihw_to_oc4<T: Copy>(
    weights: &[T],
    out_ch: usize,
    in_ch: usize,
    kernel_size: usize,
) -> anyhow::Result<Vec<T>> {
    ensure!(
        out_ch.is_multiple_of(4),
        "pack_weights_oihw_to_oc4 requires out_ch ({out_ch}) divisible by 4"
    );
    let kk = kernel_size * kernel_size;
    let expected = out_ch * in_ch * kk;
    ensure!(
        weights.len() == expected,
        "weight len mismatch: got {}, expected {expected}",
        weights.len()
    );
    let mut out = Vec::with_capacity(expected);
    for og in 0..(out_ch / 4) {
        let oc0 = og * 4;
        for ic in 0..in_ch {
            for k in 0..kk {
                for lane in 0..4 {
                    out.push(weights[((oc0 + lane) * in_ch + ic) * kk + k]);
                }
            }
        }
    }
    Ok(out)
}

// ============================================================================
// Independent FP64 CPU Reference Implementations (Parity Oracle)
// ============================================================================

/// Independent FP64 reference implementation for [`VisionKernelSpec::Conv2d3x3Fused`].
#[expect(
    clippy::too_many_arguments,
    clippy::similar_names,
    reason = "reference oracle takes explicit NCHW tensor shapes and fusion flags"
)]
pub fn reference_conv2d_fused_f64(
    input: &[f32],
    weights_oihw: &[f32],
    bias: &[f32],
    residual: Option<&[f32]>,
    batch: usize,
    in_ch: usize,
    out_ch: usize,
    in_h: usize,
    in_w: usize,
    kernel_size: usize,
    stride: usize,
    pad: usize,
    relu: bool,
) -> anyhow::Result<Vec<f32>> {
    let out_h = (in_h + 2 * pad - kernel_size) / stride + 1;
    let out_w = (in_w + 2 * pad - kernel_size) / stride + 1;
    let kk = kernel_size * kernel_size;
    ensure!(input.len() == batch * in_ch * in_h * in_w);
    ensure!(weights_oihw.len() == out_ch * in_ch * kk);
    ensure!(bias.len() == out_ch);
    if let Some(res) = residual {
        ensure!(res.len() == batch * out_ch * out_h * out_w);
    }

    let mut out = vec![0.0_f32; batch * out_ch * out_h * out_w];
    let in_plane = in_h * in_w;
    let out_plane = out_h * out_w;

    for b in 0..batch {
        for (oc, &b_val) in bias.iter().enumerate() {
            for oy in 0..out_h {
                for ox in 0..out_w {
                    let mut acc = f64::from(b_val);
                    for ic in 0..in_ch {
                        let in_c = (b * in_ch + ic) * in_plane;
                        let w_c = (oc * in_ch + ic) * kk;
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
                                let xv = f64::from(
                                    input[in_c + iy.cast_unsigned() * in_w + ix.cast_unsigned()],
                                );
                                let wv = f64::from(weights_oihw[w_c + ky * kernel_size + kx]);
                                acc += xv * wv;
                            }
                        }
                    }
                    let oidx = (b * out_ch + oc) * out_plane + oy * out_w + ox;
                    if let Some(res) = residual {
                        acc += f64::from(res[oidx]);
                    }
                    if relu && acc < 0.0 {
                        acc = 0.0;
                    }
                    out[oidx] = acc as f32;
                }
            }
        }
    }
    Ok(out)
}

/// Independent FP64 reference implementation for [`VisionKernelSpec::BilinearUpsampleAdd`].
pub fn reference_bilinear_upsample_add_f64(
    low: &[f32],
    lateral: &[f32],
    batch: usize,
    channels: usize,
    in_h: usize,
    in_w: usize,
) -> anyhow::Result<Vec<f32>> {
    let out_h = in_h * 2;
    let out_w = in_w * 2;
    ensure!(low.len() == batch * channels * in_h * in_w);
    ensure!(lateral.len() == batch * channels * out_h * out_w);

    let mut out = vec![0.0_f32; batch * channels * out_h * out_w];
    for bc in 0..(batch * channels) {
        let low_off = bc * in_h * in_w;
        let out_off = bc * out_h * out_w;
        for oy in 0..out_h {
            let sy = (f64::midpoint(oy as f64, 0.5) - 0.5).clamp(0.0, (in_h - 1) as f64);
            #[expect(clippy::cast_sign_loss, reason = "sy is clamped to [0, in_h - 1]")]
            let y0 = sy.floor() as usize;
            let y1 = (y0 + 1).min(in_h - 1);
            let wy = sy - y0 as f64;
            for ox in 0..out_w {
                let sx = (f64::midpoint(ox as f64, 0.5) - 0.5).clamp(0.0, (in_w - 1) as f64);
                #[expect(clippy::cast_sign_loss, reason = "sx is clamped to [0, in_w - 1]")]
                let x0 = sx.floor() as usize;
                let x1 = (x0 + 1).min(in_w - 1);
                let wx = sx - x0 as f64;
                let v00 = f64::from(low[low_off + y0 * in_w + x0]);
                let v01 = f64::from(low[low_off + y0 * in_w + x1]);
                let v10 = f64::from(low[low_off + y1 * in_w + x0]);
                let v11 = f64::from(low[low_off + y1 * in_w + x1]);
                let top = v00 * (1.0 - wx) + v01 * wx;
                let bot = v10 * (1.0 - wx) + v11 * wx;
                let up = top * (1.0 - wy) + bot * wy;
                let idx = out_off + oy * out_w + ox;
                out[idx] = (up + f64::from(lateral[idx])) as f32;
            }
        }
    }
    Ok(out)
}

/// Independent FP64 reference implementation for [`VisionKernelSpec::Dsnt2dSoftArgmax`].
///
/// Returns `(corners, var)`, each flattened `[batch * num_keypoints * 2]`.
pub fn reference_dsnt2d_soft_argmax_f64(
    logits: &[f32],
    batch: usize,
    num_keypoints: usize,
    height: usize,
    width: usize,
) -> anyhow::Result<(Vec<f32>, Vec<f32>)> {
    let hw = height * width;
    let total_kp = batch * num_keypoints;
    ensure!(logits.len() == total_kp * hw);

    let mut corners = vec![0.0_f32; total_kp * 2];
    let mut vars = vec![0.0_f32; total_kp * 2];

    for kp in 0..total_kp {
        let slice = &logits[kp * hw..(kp + 1) * hw];
        let gmax = slice
            .iter()
            .fold(f64::NEG_INFINITY, |a, &b| a.max(f64::from(b)));
        let mut exps = vec![0.0_f64; hw];
        let mut sum_w = 0.0_f64;
        for (i, &v) in slice.iter().enumerate() {
            let w = (f64::from(v) - gmax).exp();
            exps[i] = w;
            sum_w += w;
        }
        let mut ex = 0.0_f64;
        let mut ey = 0.0_f64;
        for y in 0..height {
            let gy = (y as f64 + 0.5) / height as f64;
            for x in 0..width {
                let gx = (x as f64 + 0.5) / width as f64;
                let p = exps[y * width + x] / sum_w;
                ex += p * gx;
                ey += p * gy;
            }
        }
        let mut vx = 0.0_f64;
        let mut vy = 0.0_f64;
        for y in 0..height {
            let gy = (y as f64 + 0.5) / height as f64;
            for x in 0..width {
                let gx = (x as f64 + 0.5) / width as f64;
                let p = exps[y * width + x] / sum_w;
                vx += p * (gx - ex) * (gx - ex);
                vy += p * (gy - ey) * (gy - ey);
            }
        }
        corners[kp * 2] = ex as f32;
        corners[kp * 2 + 1] = ey as f32;
        vars[kp * 2] = vx as f32;
        vars[kp * 2 + 1] = vy as f32;
    }
    Ok((corners, vars))
}

/// Independent FP64 reference implementation for [`VisionKernelSpec::WarpProjectiveCrop`].
#[expect(
    clippy::too_many_arguments,
    reason = "reference projective crop takes two raw frames, homographies, and image geometry"
)]
pub fn reference_warp_projective_crop_f64(
    frame_t: &[u8],
    frame_prev: &[u8],
    h_inv_batch: &[f32],
    batch: usize,
    src_w: usize,
    src_h: usize,
    src_stride: usize,
    out_h: usize,
    out_w: usize,
) -> anyhow::Result<Vec<f32>> {
    ensure!(frame_t.len() >= src_h * src_stride);
    ensure!(frame_prev.len() >= src_h * src_stride);
    ensure!(h_inv_batch.len() == batch * 18);

    let sample = |frame: &[u8], x: isize, y: isize| -> [f64; 3] {
        if x < 0 || y < 0 || x >= src_w.cast_signed() || y >= src_h.cast_signed() {
            return [0.0; 3];
        }
        let base = y.cast_unsigned() * src_stride + x.cast_unsigned() * 3;
        [
            f64::from(frame[base + 2]) / 255.0, // R
            f64::from(frame[base + 1]) / 255.0, // G
            f64::from(frame[base]) / 255.0,     // B
        ]
    };

    let out_plane = out_h * out_w;
    let mut out = vec![0.0_f32; batch * 6 * out_plane];

    for k in 0..batch {
        for (f_idx, frame) in [frame_t, frame_prev].iter().enumerate() {
            let h = &h_inv_batch[k * 18 + f_idx * 9..k * 18 + (f_idx + 1) * 9];
            for oy in 0..out_h {
                let v = oy as f64;
                for ox in 0..out_w {
                    let u = ox as f64;
                    let w = f64::from(h[6]) * u + f64::from(h[7]) * v + f64::from(h[8]);
                    let sx = (f64::from(h[0]) * u + f64::from(h[1]) * v + f64::from(h[2])) / w;
                    let sy = (f64::from(h[3]) * u + f64::from(h[4]) * v + f64::from(h[5])) / w;
                    let ix = sx.floor() as isize;
                    let iy = sy.floor() as isize;
                    let fx = sx - ix as f64;
                    let fy = sy - iy as f64;
                    let c00 = sample(frame, ix, iy);
                    let c01 = sample(frame, ix + 1, iy);
                    let c10 = sample(frame, ix, iy + 1);
                    let c11 = sample(frame, ix + 1, iy + 1);
                    for c in 0..3 {
                        let top = c00[c] * (1.0 - fx) + c01[c] * fx;
                        let bot = c10[c] * (1.0 - fx) + c11[c] * fx;
                        let val = top * (1.0 - fy) + bot * fy;
                        out[(k * 6 + f_idx * 3 + c) * out_plane + oy * out_w + ox] = val as f32;
                    }
                }
            }
        }
    }
    Ok(out)
}

/// Independent FP64 reference implementation for [`VisionKernelSpec::GapGmpMlp`].
#[expect(
    clippy::too_many_arguments,
    reason = "reference GAP+GMP MLP takes input tensor, two linear layers, and shape dims"
)]
pub fn reference_gap_gmp_mlp_f64(
    input: &[f32],
    w1: &[f32],
    b1: &[f32],
    w2: &[f32],
    b2: &[f32],
    batch: usize,
    in_ch: usize,
    height: usize,
    width: usize,
    hidden: usize,
    out_dim: usize,
) -> anyhow::Result<Vec<f32>> {
    let hw = height * width;
    let feat_dim = in_ch * 2;
    ensure!(input.len() == batch * in_ch * hw);
    ensure!(w1.len() == hidden * feat_dim && b1.len() == hidden);
    ensure!(w2.len() == out_dim * hidden && b2.len() == out_dim);

    let mut out = vec![0.0_f32; batch * out_dim];
    for b in 0..batch {
        let mut feat = vec![0.0_f64; feat_dim];
        for c in 0..in_ch {
            let base = (b * in_ch + c) * hw;
            let mut sum = 0.0_f64;
            let mut mx = f64::NEG_INFINITY;
            for i in 0..hw {
                let v = f64::from(input[base + i]);
                sum += v;
                mx = mx.max(v);
            }
            feat[c] = sum / hw as f64;
            feat[in_ch + c] = mx;
        }
        let mut hid = vec![0.0_f64; hidden];
        for j in 0..hidden {
            let mut acc = f64::from(b1[j]);
            for i in 0..feat_dim {
                acc += f64::from(w1[j * feat_dim + i]) * feat[i];
            }
            hid[j] = acc.max(0.0);
        }
        for o in 0..out_dim {
            let mut acc = f64::from(b2[o]);
            for j in 0..hidden {
                acc += f64::from(w2[o * hidden + j]) * hid[j];
            }
            out[b * out_dim + o] = acc as f32;
        }
    }
    Ok(out)
}

/// Independent FP64 reference implementation for [`VisionKernelSpec::BgrToNv12`].
///
/// Returns `(y_plane, uv_plane)`.
pub fn reference_bgr_to_nv12_f64(
    bgr: &[u8],
    width: usize,
    height: usize,
    bgr_stride: usize,
    nv12_stride: usize,
) -> anyhow::Result<(Vec<u8>, Vec<u8>)> {
    if width == 0 || !width.is_multiple_of(4) || height == 0 || !height.is_multiple_of(2) {
        bail!("BgrToNv12 requires width%4==0 and height%2==0 (got {width}x{height})");
    }
    ensure!(bgr.len() >= height * bgr_stride);
    ensure!(nv12_stride >= width && nv12_stride.is_multiple_of(4));

    let mut y_plane = vec![0_u8; height * nv12_stride];
    let mut uv_plane = vec![0_u8; (height / 2) * nv12_stride];

    let rgb_at = |x: usize, y: usize| -> [f64; 3] {
        let base = y * bgr_stride + x * 3;
        [
            f64::from(bgr[base + 2]),
            f64::from(bgr[base + 1]),
            f64::from(bgr[base]),
        ]
    };

    for y in 0..height {
        for x in 0..width {
            let [r, g, b] = rgb_at(x, y);
            #[expect(clippy::cast_sign_loss, reason = "clamped to [16, 235]")]
            let yv = (0.257 * r + 0.504 * g + 0.098 * b + 16.0 + 0.5)
                .floor()
                .clamp(16.0, 235.0) as u8;
            y_plane[y * nv12_stride + x] = yv;
        }
    }
    for by in 0..(height / 2) {
        for bx in 0..(width / 2) {
            let p00 = rgb_at(bx * 2, by * 2);
            let p01 = rgb_at(bx * 2 + 1, by * 2);
            let p10 = rgb_at(bx * 2, by * 2 + 1);
            let p11 = rgb_at(bx * 2 + 1, by * 2 + 1);
            let red = 0.25 * (p00[0] + p01[0] + p10[0] + p11[0]);
            let green = 0.25 * (p00[1] + p01[1] + p10[1] + p11[1]);
            let blue = 0.25 * (p00[2] + p01[2] + p10[2] + p11[2]);
            #[expect(clippy::cast_sign_loss, reason = "clamped to [16, 240]")]
            let u_val = (-0.148 * red - 0.291 * green + 0.439 * blue + 128.0 + 0.5)
                .floor()
                .clamp(16.0, 240.0) as u8;
            #[expect(clippy::cast_sign_loss, reason = "clamped to [16, 240]")]
            let v_val = (0.439 * red - 0.368 * green - 0.071 * blue + 128.0 + 0.5)
                .floor()
                .clamp(16.0, 240.0) as u8;
            uv_plane[by * nv12_stride + bx * 2] = u_val;
            uv_plane[by * nv12_stride + bx * 2 + 1] = v_val;
        }
    }
    Ok((y_plane, uv_plane))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn f16_roundtrip_exact_and_subnormal() {
        for &x in &[0.0_f32, -0.0, 1.0, -2.5, 0.125, 65504.0, 1e-4, -3.140_625] {
            let h = f32_to_f16_bits(x);
            let y = f16_bits_to_f32(h);
            assert!((x - y).abs() <= 1e-3 * x.abs().max(1.0), "x={x}, y={y}");
        }
    }

    #[test]
    fn vision_vulkan_lowering_emits_valid_glsl_without_coopmat_for_nuc_iris_xe() {
        let nuc = TargetSpec::from_preset("nuc-iris-xe").expect("nuc-iris-xe preset");
        let specs = [
            VisionKernelSpec::Conv2d3x3Fused {
                in_ch: 6,
                out_ch: 32,
                in_h: 64,
                in_w: 64,
                kernel_size: 3,
                stride: 2,
                pad: 1,
                relu: true,
                has_residual: false,
                packed_oc4: true,
                dtype: VisionDType::F16,
                accumulate_f32: false,
            },
            VisionKernelSpec::Conv2d3x3Fused {
                in_ch: 64,
                out_ch: 64,
                in_h: 8,
                in_w: 8,
                kernel_size: 3,
                stride: 1,
                pad: 1,
                relu: true,
                has_residual: true,
                packed_oc4: false,
                dtype: VisionDType::F32,
                accumulate_f32: true,
            },
            VisionKernelSpec::Conv2d3x3Fused {
                in_ch: 48,
                out_ch: 4,
                in_h: 16,
                in_w: 16,
                kernel_size: 1,
                stride: 1,
                pad: 0,
                relu: false,
                has_residual: false,
                packed_oc4: true,
                dtype: VisionDType::F16,
                accumulate_f32: true,
            },
            VisionKernelSpec::BilinearUpsampleAdd {
                channels: 64,
                in_h: 4,
                in_w: 4,
                dtype: VisionDType::F16,
            },
            VisionKernelSpec::Dsnt2dSoftArgmax {
                num_keypoints: 4,
                height: 16,
                width: 16,
                dtype: VisionDType::F16,
            },
            VisionKernelSpec::WarpProjectiveCrop {
                out_h: 64,
                out_w: 64,
                dtype: VisionDType::F16,
            },
            VisionKernelSpec::GapGmpMlp {
                in_ch: 96,
                height: 4,
                width: 4,
                hidden: 96,
                out_dim: 15,
                dtype: VisionDType::F16,
            },
            VisionKernelSpec::BgrToNv12 {
                width: 640,
                height: 480,
            },
        ];

        for spec in &specs {
            let emitted = emit_vision_vulkan(spec, &nuc).expect("emit vision vulkan");
            assert!(emitted.source.starts_with("#version 460"));
            assert!(
                !emitted.source.contains("GL_KHR_cooperative_matrix"),
                "Xe-LP shader {} must not require cooperative matrix",
                emitted.program_name
            );
            assert!(emitted.dynamic_smem_bytes <= nuc.max_smem_per_block);
        }
    }

    #[test]
    fn dsnt_reference_uniform_heatmap_centers_at_half() {
        let logits = vec![0.0_f32; 16 * 16];
        let (corners, vars) =
            reference_dsnt2d_soft_argmax_f64(&logits, 1, 1, 16, 16).expect("dsnt ref");
        assert!((corners[0] - 0.5).abs() < 1e-6);
        assert!((corners[1] - 0.5).abs() < 1e-6);
        // Discrete uniform variance on (i+0.5)/16 is (1 - 1/256) / 12
        let expected_var = (1.0 - 1.0 / 256.0) / 12.0;
        assert!((f64::from(vars[0]) - expected_var).abs() < 1e-6);
    }
}
