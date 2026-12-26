//! C++20 multi-threaded CPU SIMD vision kernel emitter targeting Intel x86_64
//! (`AVX2 + FMA + AVX-VNNI` + hybrid P+E work-stealing spin pool) and Apple Silicon / ARM64
//! (`NEON`).
//!
//! Emits a single self-contained, content-addressed cached C++20 shared library providing:
//! - [`CpuVisionOpKind::BgrLetterboxStemFp32`] / [`CpuVisionOpKind::BgrLetterboxStemU8`] /
//!   [`CpuVisionOpKind::BgrLetterboxStemVnniU8`]: L2-band-buffered fused `u8` BGR bilinear
//!   letterbox resize + RGB swap + stem Conv (`3×3 s=2` or `6×6 s=4`) writing directly to
//!   NHWC-padded `f32` (`C_pad % 8 == 0`) or `u8` (`C_pad % 8 == 0`). In INT8 mode, resizes via
//!   AVX2 fixed-point `u8` RGB0 bilinear interpolation directly into a private L2 band and
//!   executes the stem convolution via hardware `_mm256_dpbusd_epi32` (`u8 × i8 -> i32`).
//! - [`CpuVisionOpKind::Conv2dFp32`]: zero-spill, zero-false-sharing blocked `oc16 × ow4` AVX2+FMA
//!   and ARM64 NEON (`oc8 × ow4`) convolution (`1×1`, `3×3`, `6×6`) with fused bias, optional
//!   PreAct residual add, and ReLU.
//! - [`CpuVisionOpKind::Conv2dVnniU8`]: zero-spill, zero-false-sharing hardware Intel `AVX-VNNI`
//!   (`_mm256_dpbusd_epi32`, `u8` ReLU activations × `i8` per-channel weights, `OC_BLK=16 × OW_BLK=6`
//!   plus exact `OC_BLK=8 × OW_BLK=12` tail for `C % 16 == 8` layers) with L1-tiled `ox` sweeps,
//!   fused single-FMA requantization epilogue, and portable ARM64/scalar fallback.
//! - [`CpuVisionOpKind::BilinearUpsampleAddFp32`] / [`CpuVisionOpKind::BilinearUpsampleAddU8`]:
//!   vectorized AVX2 `half_pixel` 2× bilinear upsample + lateral add.
//! - [`CpuVisionOpKind::HeadConv1x1Fp32`] / [`CpuVisionOpKind::HeadConv1x1U8`]: vectorized AVX2
//!   full-FP32-weight 1×1 detection head writing contiguous NCHW FP32 `[out_ch, H, W]`.
//! - [`CpuVisionOpKind::WarpAffineCropFp32`]: batched 2-frame `[I_t, I_{t-1}]` `u8` BGR bilinear
//!   projective crop directly into NHWC-padded `[K, P, P, 8]` FP32.
//! - [`CpuVisionOpKind::Dsnt2dSoftArgmax`], [`CpuVisionOpKind::GapGmpMlp`], and
//!   [`CpuVisionOpKind::MaskedPoolMlp`]: single-pass batched 2D DSNT soft-argmax and v2/v3
//!   semantic heads.
//!
//! All operators execute on a persistent, physical-core-pinned C++20 `HybridPool` (no OpenMP
//! runtime / passive futex barriers) that discovers hybrid P-core / E-core topology on Linux,
//! avoids Hyper-Threading contention on AVX-VNNI/FMA ports, routes tiny layers to P-cores only,
//! applies E-core tail-cutoff work-stealing on large layers, and runs batch-independent multi-crop
//! graphs with zero inter-layer barriers.

use anyhow::ensure;

use laminar_core::dsl::{
    EmittedKernelSource, TargetArch,
    cpu_microkernels::{
        CPU_HYBRID_CORE_PRIMITIVES_CPP, CPU_KERNEL_HYBRID_POOL_CPP, CPU_MMA_MICROKERNELS_CPP,
        CPU_SIMD_DOT_CPP, CPU_VNNI_SPATIAL_ASM_CPP,
    },
    lower_cpu::emit_cpu_program_body,
};

/// C ABI operator tag matching `LaminarCpuOp::kind` inside the emitted C++20 kernel library.
#[repr(i32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CpuVisionOpKind {
    BgrLetterboxStemFp32 = 1,
    BgrLetterboxStemU8 = 2,
    NchwStemFp32 = 3,
    NchwStemU8 = 4,
    Conv2dFp32 = 5,
    Conv2dVnniU8 = 6,
    BilinearUpsampleAddFp32 = 7,
    BilinearUpsampleAddU8 = 8,
    HeadConv1x1Fp32 = 9,
    HeadConv1x1U8 = 10,
    WarpAffineCropFp32 = 11,
    Dsnt2dSoftArgmax = 12,
    GapGmpMlp = 13,
    MaskedPoolMlp = 14,
    BgrLetterboxStemVnniU8 = 15,
    CoordAttnFp32 = 16,
}

/// C ABI descriptor passed to `laminar_cpu_vision_run_graph` in the compiled C++20 shared library.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct LaminarCpuOp {
    pub kind: i32,
    pub batch: i32,
    pub in_ch: i32,
    pub out_ch: i32,
    pub in_h: i32,
    pub in_w: i32,
    pub out_h: i32,
    pub out_w: i32,
    pub kernel_size: i32,
    pub stride: i32,
    pub pad: i32,
    pub relu: i32,
    pub has_residual: i32,
    pub extra0: i32, // src_h / pad_value / hidden / s16_ch
    pub extra1: i32, // src_w / out_dim / f8_ch
    pub extra2: i32, // pad_value / f8_h
    pub extra3: i32, // f8_w
    pub scale0: f32, // inv_out_scale / res_scale / s_low / act_scale
    pub scale1: f32, // res_scale / s_lat
    pub scale2: f32, // inv_out_scale (upsample)
    pub in_ptr: *const u8,
    pub res_ptr: *const u8,
    pub w_ptr: *const u8,
    pub b_ptr: *const f32,
    pub scale_ptr: *const f32,
    pub aux0_ptr: *const u8,
    pub aux1_ptr: *const u8,
    pub out_ptr: *mut u8,
    pub out1_ptr: *mut u8,
}

impl Default for LaminarCpuOp {
    fn default() -> Self {
        Self {
            kind: 0,
            batch: 1,
            in_ch: 0,
            out_ch: 0,
            in_h: 0,
            in_w: 0,
            out_h: 0,
            out_w: 0,
            kernel_size: 1,
            stride: 1,
            pad: 0,
            relu: 0,
            has_residual: 0,
            extra0: 0,
            extra1: 0,
            extra2: 0,
            extra3: 0,
            scale0: 1.0,
            scale1: 1.0,
            scale2: 1.0,
            in_ptr: std::ptr::null(),
            res_ptr: std::ptr::null(),
            w_ptr: std::ptr::null(),
            b_ptr: std::ptr::null(),
            scale_ptr: std::ptr::null(),
            aux0_ptr: std::ptr::null(),
            aux1_ptr: std::ptr::null(),
            out_ptr: std::ptr::null_mut(),
            out1_ptr: std::ptr::null_mut(),
        }
    }
}

/// Packs OIHW `[out_ch, in_ch, kh, kw]` FP32 weights into CPU SIMD layout
/// `[ceil(out_ch/8), kh, kw, in_ch, 8]` for contiguous AVX2+FMA / NEON streaming.
pub fn pack_weights_oihw_to_cpu_f32_oc8(
    weights: &[f32],
    out_ch: usize,
    in_ch: usize,
    kernel_size: usize,
) -> anyhow::Result<Vec<f32>> {
    let kk = kernel_size * kernel_size;
    ensure!(
        weights.len() == out_ch * in_ch * kk,
        "cpu_f32_oc8 weight len mismatch: got {}, expected {}",
        weights.len(),
        out_ch * in_ch * kk
    );
    let oc_blocks = out_ch.div_ceil(8);
    let mut out = vec![0.0_f32; oc_blocks * kk * in_ch * 8];
    for ob in 0..oc_blocks {
        for ky in 0..kernel_size {
            for kx in 0..kernel_size {
                let k = ky * kernel_size + kx;
                for ic in 0..in_ch {
                    let dst = ((ob * kk + k) * in_ch + ic) * 8;
                    for ol in 0..8 {
                        let oc = ob * 8 + ol;
                        if oc < out_ch {
                            out[dst + ol] = weights[(oc * in_ch + ic) * kk + k];
                        }
                    }
                }
            }
        }
    }
    Ok(out)
}

pub use laminar_core::dsl::pack_weights_oihw_to_cpu_vnni_oc16_ic4;

/// Generates declarative `.lam` C++20 SIMD kernels lowered via [`emit_cpu_program_body`] for
/// `OP_CONV2D_VNNI_U8` (6 packed `u8 × i8 -> u8` variants) and `OP_DSNT_2D_SOFTMAX`.
#[expect(
    clippy::too_many_lines,
    reason = "Defines all inline declarative .lam CPU vision kernels (Conv2dVnniU8, Conv2dFp32, UpsampleAdd, Head1x1, DSNT, Pool/MLP)."
)]
fn emit_inline_lam_vision_kernels(arch: TargetArch) -> String {
    let mut out = String::with_capacity(16384);
    for &(ks, stride, pad) in &[(1usize, 1usize, 0usize), (3, 1, 1), (3, 2, 1)] {
        for &has_res in &[false, true] {
            let suffix = if has_res { "res" } else { "nores" };
            let sym = format!("laminar_vision_vnni_u8_k{ks}s{stride}_{suffix}");
            let (extra_params, epilogue) = if has_res {
                (
                    "    act scale: f32,\n    act bias: f32,\n    act residual: u8,\n    param inv_out: f32,\n    param res_scale: f32,\n",
                    "requant_u8(relu(fma(load_scalar(residual, row * out_ch + elem), res_scale, fma(acc, load_scalar(scale, elem), load_scalar(bias, elem)))), inv_out)",
                )
            } else {
                (
                    "    act scale: f32,\n    act bias: f32,\n    param inv_out: f32,\n",
                    "requant_u8(relu(fma(acc, load_scalar(scale, elem), load_scalar(bias, elem))), inv_out)",
                )
            };
            let lam = format!(
                "kernel {sym}(\n{extra_params}) {{\n\
                     contract conv2d(\n\
                         in_ch = 32, out_ch = 32, in_h = 32, in_w = 32,\n\
                         kernel_h = {ks}, kernel_w = {ks}, stride = {stride}, pad = {pad},\n\
                         packed_weights = true, weight = int8, act = u8, out = u8,\n\
                     ) {{\n\
                         epilogue {{\n\
                             {epilogue}\n\
                         }}\n\
                     }}\n\
                 }}"
            );
            let prog = laminar_core::lang::parse_lam_single(&lam)
                .expect("inline Conv2dVnniU8 .lam kernel must parse");
            let _ = emit_cpu_program_body(&mut out, &sym, &prog, arch)
                .expect("inline Conv2dVnniU8 .lam kernel must lower to CPU");
        }
    }

    // Declarative FP32 Conv2D (12 pre-packed oc8 variants: {1x1s1, 3x3s1, 3x3s2} x {nores, res} x {norelu, relu})
    for &(ks, stride, pad) in &[(1usize, 1usize, 0usize), (3, 1, 1), (3, 2, 1)] {
        for &has_res in &[false, true] {
            for &do_relu in &[false, true] {
                let res_tag = if has_res { "res" } else { "nores" };
                let relu_tag = if do_relu { "relu" } else { "lin" };
                let sym = format!("laminar_vision_fp32_k{ks}s{stride}_{res_tag}_{relu_tag}");
                let extra_params = if has_res {
                    "    act bias: f32,\n    act residual: f32,\n"
                } else {
                    "    act bias: f32,\n"
                };
                let core_expr = if has_res {
                    "acc + load_scalar(bias, elem) + load_scalar(residual, row * out_ch + elem)"
                } else {
                    "acc + load_scalar(bias, elem)"
                };
                let epilogue = if do_relu {
                    format!("relu({core_expr})")
                } else {
                    core_expr.to_owned()
                };
                let lam = format!(
                    "kernel {sym}(\n{extra_params}) {{\n\
                         contract conv2d(\n\
                             in_ch = 32, out_ch = 32, in_h = 32, in_w = 32,\n\
                             kernel_h = {ks}, kernel_w = {ks}, stride = {stride}, pad = {pad},\n\
                             packed_weights = true, weight = f32, act = f32, out = f32,\n\
                         ) {{\n\
                             epilogue {{\n\
                                 {epilogue}\n\
                             }}\n\
                         }}\n\
                     }}"
                );
                let prog = laminar_core::lang::parse_lam_single(&lam)
                    .expect("inline Conv2dFp32 .lam kernel must parse");
                let _ = emit_cpu_program_body(&mut out, &sym, &prog, arch)
                    .expect("inline Conv2dFp32 .lam kernel must lower to CPU");
            }
        }
    }

    let scalar_kernels: &[(&str, &str)] = &[
        (
            "laminar_vision_upsample_add_fp32",
            "\
kernel laminar_vision_upsample_add_fp32(
    act low: f32,
    act lat: f32,
    out dst: f32,
    param total_rows: i32,
    param in_h: i32,
    param in_w: i32,
    param out_h: i32,
    param out_w: i32,
    param c_pad: i32,
) {
    reduce_rows r in 0..total_rows, c in 0..c_pad {
        let oh = u32(out_h);
        let ow = u32(out_w);
        let ih = u32(in_h);
        let iw = u32(in_w);
        let cp = u32(c_pad);
        let bi = r / oh;
        let oy = r % oh;
        let y0 = select(oy == 0, 0, select(oy >= oh - 1, ih - 1, (oy - 1) / 2));
        let y1 = select(y0 + 1 < ih, y0 + 1, ih - 1);
        let wy4 = select(oy == 0, 0, select(oy >= oh - 1, 0, select((oy % 2) == 1, 1, 3)));
        let wy = f32(wy4) * 0.25;
        let iwy = 1.0 - wy;
        let low_r0 = (bi * ih + y0) * iw * cp;
        let low_r1 = (bi * ih + y1) * iw * cp;
        let out_r = r * ow * cp;
        for ox in 0..out_w {
            let x0 = select(ox == 0, 0, select(ox >= ow - 1, iw - 1, (ox - 1) / 2));
            let x1 = select(x0 + 1 < iw, x0 + 1, iw - 1);
            let wx4 = select(ox == 0, 0, select(ox >= ow - 1, 0, select((ox % 2) == 1, 1, 3)));
            let wx = f32(wx4) * 0.25;
            let iwx = 1.0 - wx;
            let w00 = iwy * iwx;
            let w01 = iwy * wx;
            let w10 = wy * iwx;
            let w11 = wy * wx;
            let dst_off = out_r + ox * cp + c;
            dst[dst_off] = fma(
                w00,
                low[low_r0 + x0 * cp + c],
                fma(
                    w01,
                    low[low_r0 + x1 * cp + c],
                    fma(
                        w10,
                        low[low_r1 + x0 * cp + c],
                        fma(w11, low[low_r1 + x1 * cp + c], lat[dst_off]),
                    ),
                ),
            );
        }
    }
}",
        ),
        (
            "laminar_vision_upsample_add_u8",
            "\
kernel laminar_vision_upsample_add_u8(
    act low: u8,
    act lat: u8,
    out dst: u8,
    param in_h: i32,
    param in_w: i32,
    param out_h: i32,
    param out_w: i32,
    param ch: i32,
    param c_pad: i32,
    param lat_row_base: i32,
    param out_row_base: i32,
    param s_low_eff: f32,
    param s_lat_eff: f32,
) {
    reduce_rows r in 0..out_h, c in 0..ch {
        let oh = u32(out_h);
        let ow = u32(out_w);
        let ih = u32(in_h);
        let iw = u32(in_w);
        let cp = u32(c_pad);
        let y0 = select(r == 0, 0, select(r >= oh - 1, ih - 1, (r - 1) / 2));
        let y1 = select(y0 + 1 < ih, y0 + 1, ih - 1);
        let wy4 = select(r == 0, 0, select(r >= oh - 1, 0, select((r % 2) == 1, 1, 3)));
        let wy = f32(wy4) * 0.25;
        let iwy = 1.0 - wy;
        let w_top = iwy * s_low_eff;
        let w_bot = wy * s_low_eff;
        let a00 = w_top * 0.75;
        let a01 = w_top * 0.25;
        let a10 = w_bot * 0.75;
        let a11 = w_bot * 0.25;
        let low_r0 = y0 * iw * cp;
        let low_r1 = y1 * iw * cp;
        let lat_r = u32(i32(r) - lat_row_base) * ow * cp;
        let out_r = u32(i32(r) - out_row_base) * ow * cp;
        let v0 = fma(
            w_top,
            f32(low[low_r0 + c]),
            fma(w_bot, f32(low[low_r1 + c]), f32(lat[lat_r + c]) * s_lat_eff),
        );
        dst[out_r + c] = u32(clamp(v0, 0.0, 255.0) + 0.5);
        let inner_w = select(in_w > 1, in_w - 1, 0);
        for ix in 0..inner_w {
            let x0_off = ix * cp + c;
            let x1_off = (ix + 1) * cp + c;
            let ox_a = (ix * 2 + 1) * cp + c;
            let ox_b = (ix * 2 + 2) * cp + c;
            let l00 = f32(low[low_r0 + x0_off]);
            let l01 = f32(low[low_r0 + x1_off]);
            let l10 = f32(low[low_r1 + x0_off]);
            let l11 = f32(low[low_r1 + x1_off]);
            let va = fma(a00, l00, fma(a01, l01, fma(a10, l10, fma(a11, l11, f32(lat[lat_r + ox_a]) * s_lat_eff))));
            let vb = fma(a01, l00, fma(a00, l01, fma(a11, l10, fma(a10, l11, f32(lat[lat_r + ox_b]) * s_lat_eff))));
            dst[out_r + ox_a] = u32(clamp(va, 0.0, 255.0) + 0.5);
            dst[out_r + ox_b] = u32(clamp(vb, 0.0, 255.0) + 0.5);
        }
        if out_w > 1 {
            let last_in = (iw - 1) * cp + c;
            let last_out = (ow - 1) * cp + c;
            let vl = fma(
                w_top,
                f32(low[low_r0 + last_in]),
                fma(w_bot, f32(low[low_r1 + last_in]), f32(lat[lat_r + last_out]) * s_lat_eff),
            );
            dst[out_r + last_out] = u32(clamp(vl, 0.0, 255.0) + 0.5);
        }
        once {
            if ch < c_pad {
                let pad_len = c_pad - ch;
                for ox in 0..out_w {
                    for dk in 0..pad_len {
                        dst[out_r + ox * cp + u32(ch) + dk] = 0;
                    }
                }
            }
        }
    }
}",
        ),
        (
            "laminar_vision_head_1x1_u8",
            "\
kernel laminar_vision_head_1x1_u8(
    act x: u8,
    act w: f32,
    act b: f32,
    out dst: f32,
    param h: i32,
    param w_dim: i32,
    param in_ch: i32,
    param in_c_pad: i32,
    param out_ch: i32,
    param in_row_base: i32,
    param act_s: f32,
) {
    reduce_rows r in 0..h, oc in 0..out_ch {
        let hw = u32(h) * u32(w_dim);
        let in_r = u32(i32(r) - in_row_base) * u32(w_dim) * u32(in_c_pad);
        let bv = b[oc];
        let w_off = oc * u32(in_ch);
        let dst_r = oc * hw + r * u32(w_dim);
        for ox in 0..w_dim {
            let x_off = in_r + ox * u32(in_c_pad);
            let mut dot = 0.0;
            for c in 0..in_ch {
                dot = fma(f32(x[x_off + c]), w[w_off + c], dot);
            }
            dst[dst_r + ox] = fma(dot, act_s, bv);
        }
    }
}",
        ),
        (
            "laminar_vision_head_1x1_fp32",
            "\
kernel laminar_vision_head_1x1_fp32(
    act x: f32,
    act w: f32,
    act b: f32,
    out dst: f32,
    param h: i32,
    param w_dim: i32,
    param in_ch: i32,
    param in_c_pad: i32,
    param out_ch: i32,
    param in_row_base: i32,
) {
    reduce_rows r in 0..h, oc in 0..out_ch {
        let hw = u32(h) * u32(w_dim);
        let in_r = u32(i32(r) - in_row_base) * u32(w_dim) * u32(in_c_pad);
        let bv = b[oc];
        let w_off = oc * u32(in_ch);
        let dst_r = oc * hw + r * u32(w_dim);
        for ox in 0..w_dim {
            let x_off = in_r + ox * u32(in_c_pad);
            let mut dot = 0.0;
            for c in 0..in_ch {
                dot = fma(x[x_off + c], w[w_off + c], dot);
            }
            dst[dst_r + ox] = bv + dot;
        }
    }
}",
        ),
        (
            "laminar_vision_dsnt2d_soft_argmax",
            "\
kernel laminar_vision_dsnt2d_soft_argmax(
    act logits: f32,
    out corners: f32,
    out vars: f32,
    param total_rows: i32,
    param num_kp: i32,
    param hw: i32,
    param w: i32,
    param c_pad: i32,
    param inv_w: f32,
    param inv_h: f32,
) {
    reduce_rows r in 0..total_rows, c in 0..hw {
        let nkp = u32(num_kp);
        let cp = u32(c_pad);
        let base = (r / nkp) * u32(hw) * cp + (r % nkp);
        let v = logits[base + c * cp];
        let m = max(v);
        let e = exp(v - m);
        let inv_s = 1.0 / sum(e);
        let p = e * inv_s;
        let gx = (f32(c % u32(w)) + 0.5) * inv_w;
        let gy = (f32(c / u32(w)) + 0.5) * inv_h;
        let ex = sum(p * gx);
        let ey = sum(p * gy);
        let dx = gx - ex;
        let dy = gy - ey;
        let vx = sum(p * dx * dx);
        let vy = sum(p * dy * dy);
        once {
            corners[r * 2] = ex;
            corners[r * 2 + 1] = ey;
            vars[r * 2] = vx;
            vars[r * 2 + 1] = vy;
        }
    }
}",
        ),
        (
            "laminar_vision_pool_gap_gmp",
            "\
kernel laminar_vision_pool_gap_gmp(
    act x: f32,
    out dst: f32,
    param ch: i32,
    param hw: i32,
    param c_pad: i32,
    param inv_hw: f32,
) {
    reduce_rows r in 0..ch, c in 0..hw {
        let v = x[c * u32(c_pad) + r];
        let s = sum(v) * inv_hw;
        let mx = max(v);
        once {
            dst[r] = s;
            dst[u32(ch) + r] = mx;
        }
    }
}",
        ),
        (
            "laminar_vision_masked_pool_f8",
            "\
kernel laminar_vision_masked_pool_f8(
    act x: f32,
    act mask: f32,
    out dst: f32,
    param ch: i32,
    param hw: i32,
    param c_pad: i32,
    param inv_msum: f32,
) {
    reduce_rows r in 0..ch, c in 0..hw {
        let v = x[c * u32(c_pad) + r] * mask[c];
        let s = sum(v) * inv_msum;
        let mx = max(v);
        once {
            dst[r] = s;
            dst[u32(ch) + r] = mx;
        }
    }
}",
        ),
        (
            "laminar_vision_mlp_linear_relu",
            "\
kernel laminar_vision_mlp_linear_relu(
    act x: f32,
    act w: f32,
    act b: f32,
    out dst: f32,
    param out_dim: i32,
    param in_dim: i32,
) {
    reduce_rows r in 0..out_dim, c in 0..in_dim {
        let v = b[r] + sum(x[c] * w[r, c]);
        once {
            dst[r] = relu(v);
        }
    }
}",
        ),
        (
            "laminar_vision_mlp_linear",
            "\
kernel laminar_vision_mlp_linear(
    act x: f32,
    act w: f32,
    act b: f32,
    out dst: f32,
    param out_dim: i32,
    param in_dim: i32,
) {
    reduce_rows r in 0..out_dim, c in 0..in_dim {
        let v = b[r] + sum(x[c] * w[r, c]);
        once {
            dst[r] = v;
        }
    }
}",
        ),
    ];
    for &(sym, lam) in scalar_kernels {
        let prog = laminar_core::lang::parse_lam_single(lam)
            .unwrap_or_else(|e| panic!("inline {sym} .lam kernel must parse: {e}"));
        let _ = emit_cpu_program_body(&mut out, sym, &prog, arch)
            .unwrap_or_else(|e| panic!("inline {sym} .lam kernel must lower to CPU: {e}"));
    }
    out
}

/// Emits the reusable multi-threaded C++20 CPU SIMD vision kernel library (`AVX2 + FMA + AVX-VNNI`
/// on x86_64 Linux, `NEON` on ARM64 macOS/Linux) ready for `CpuSimdRuntime::compile_emitted`.
#[must_use]
pub fn emit_cpu_vision_library(arch: TargetArch) -> EmittedKernelSource {
    let compile_flags = if cfg!(target_os = "macos") {
        vec![
            "-std=c++20".to_owned(),
            "-O3".to_owned(),
            "-mcpu=native".to_owned(),
            "-pthread".to_owned(),
            "-ffast-math".to_owned(),
            "-fno-finite-math-only".to_owned(),
        ]
    } else {
        vec![
            "-std=c++20".to_owned(),
            "-O3".to_owned(),
            "-march=native".to_owned(),
            "-pthread".to_owned(),
            "-fno-trapping-math".to_owned(),
            "-fno-math-errno".to_owned(),
            "-fno-signed-zeros".to_owned(),
            "-ffinite-math-only".to_owned(),
            "-mprefer-vector-width=256".to_owned(),
        ]
    };

    let lam_kernels_cpp = emit_inline_lam_vision_kernels(arch);
    let source = CPU_VISION_CPP_SOURCE
        .replace(
            "/*__LAMINAR_CPU_HYBRID_CORE_PRIMITIVES__*/",
            CPU_HYBRID_CORE_PRIMITIVES_CPP,
        )
        .replace(
            "/*__LAMINAR_CPU_KERNEL_HYBRID_POOL__*/",
            CPU_KERNEL_HYBRID_POOL_CPP,
        )
        .replace("/*__LAMINAR_CPU_SIMD_DOT__*/", CPU_SIMD_DOT_CPP)
        .replace(
            "/*__LAMINAR_CPU_VNNI_SPATIAL_ASM__*/",
            CPU_VNNI_SPATIAL_ASM_CPP,
        )
        .replace(
            "/*__LAMINAR_CPU_MMA_MICROKERNELS__*/",
            CPU_MMA_MICROKERNELS_CPP,
        )
        .replace("/*__LAMINAR_CPU_LAM_KERNELS__*/", &lam_kernels_cpp);

    EmittedKernelSource {
        program_name: "laminar_cpu_vision_lib".to_owned(),
        arch,
        file_ext: "cpp".to_owned(),
        entry_symbol: "laminar_cpu_vision_run_graph".to_owned(),
        source,
        compile_flags,
        launch_grid: [1, 1, 1],
        launch_block: [1, 1, 1],
        dynamic_smem_bytes: 0,
        pdl_safe: true,
    }
}

const CPU_VISION_CPP_SOURCE: &str = r#"// Auto-generated by Laminar CPU SIMD Vision Lowerer
// (AVX2 + FMA + AVX-VNNI / ARM64 NEON + Hybrid P+E Persistent Spin Pool)
#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <mutex>
#include <sstream>
#include <string>
#include <thread>
#include <type_traits>
#include <utility>
#include <vector>

#if defined(__linux__)
#include <pthread.h>
#include <sched.h>
#endif

#if defined(__AVX2__)
#include <immintrin.h>
#elif defined(__ARM_NEON) || defined(__aarch64__)
#include <arm_neon.h>
#endif

struct LaminarCpuOp {
    int32_t kind;
    int32_t batch;
    int32_t in_ch;
    int32_t out_ch;
    int32_t in_h;
    int32_t in_w;
    int32_t out_h;
    int32_t out_w;
    int32_t kernel_size;
    int32_t stride;
    int32_t pad;
    int32_t relu;
    int32_t has_residual;
    int32_t extra0;
    int32_t extra1;
    int32_t extra2;
    int32_t extra3;
    float scale0;
    float scale1;
    float scale2;
    const uint8_t* in_ptr;
    const uint8_t* res_ptr;
    const uint8_t* w_ptr;
    const float* b_ptr;
    const float* scale_ptr;
    const uint8_t* aux0_ptr;
    const uint8_t* aux1_ptr;
    uint8_t* out_ptr;
    uint8_t* out1_ptr;
};

enum CpuVisionOpKind : int32_t {
    OP_BGR_LETTERBOX_STEM_FP32 = 1,
    OP_BGR_LETTERBOX_STEM_U8 = 2,
    OP_NCHW_STEM_FP32 = 3,
    OP_NCHW_STEM_U8 = 4,
    OP_CONV2D_FP32 = 5,
    OP_CONV2D_VNNI_U8 = 6,
    OP_UPSAMPLE_ADD_FP32 = 7,
    OP_UPSAMPLE_ADD_U8 = 8,
    OP_HEAD_1X1_FP32 = 9,
    OP_HEAD_1X1_U8 = 10,
    OP_WARP_AFFINE_CROP_FP32 = 11,
    OP_DSNT_2D_SOFTMAX = 12,
    OP_GAP_GMP_MLP = 13,
    OP_MASKED_POOL_MLP = 14,
    OP_BGR_LETTERBOX_STEM_VNNI_U8 = 15,
    OP_COORD_ATTN_FP32 = 16,
};

static inline int32_t pad_up(int32_t v, int32_t a) {
    return ((v + a - 1) / a) * a;
}

static inline uint8_t quant_u8(float v, float inv_s) {
    float q = std::nearbyintf(v * inv_s);
    if (q <= 0.0f) return 0u;
    if (q >= 255.0f) return 255u;
    return static_cast<uint8_t>(q);
}

// ============================================================================
// 0. Hybrid P-Core / E-Core Persistent Physical-Core Spin Pool
// ============================================================================

/*__LAMINAR_CPU_HYBRID_CORE_PRIMITIVES__*/
/*__LAMINAR_CPU_KERNEL_HYBRID_POOL__*/
/*__LAMINAR_CPU_SIMD_DOT__*/
/*__LAMINAR_CPU_VNNI_SPATIAL_ASM__*/
/*__LAMINAR_CPU_MMA_MICROKERNELS__*/
/*__LAMINAR_CPU_LAM_KERNELS__*/

// Forward declarations of op executors
static void exec_op_dispatch(const LaminarCpuOp& op, const HybridTaskCtx& ctx, bool use_ecores);

static bool is_batch_independent_op(int32_t kind) {
    switch (kind) {
        case OP_WARP_AFFINE_CROP_FP32:
        case OP_CONV2D_FP32:
        case OP_UPSAMPLE_ADD_FP32:
        case OP_DSNT_2D_SOFTMAX:
        case OP_GAP_GMP_MLP:
        case OP_MASKED_POOL_MLP:
        case OP_COORD_ATTN_FP32:
            return true;
        default:
            return false;
    }
}

static bool op_should_use_ecores(const LaminarCpuOp& op, int32_t n_pcores, int32_t n_active) {
    if (n_active <= n_pcores) return false;
    switch (op.kind) {
        case OP_BGR_LETTERBOX_STEM_VNNI_U8:
        case OP_BGR_LETTERBOX_STEM_FP32:
        case OP_BGR_LETTERBOX_STEM_U8:
            return op.out_h >= 64;
        case OP_CONV2D_VNNI_U8: {
            // E-core vpdpbusd is ~4.4x slower than P-core; keep tiny <25 us 1x1 layers strictly
            // on P-cores (0.20 us barrier) and engage all 12 physical cores on >=18M MAC ops.
            int64_t macs = int64_t(op.out_h) * op.out_w * op.in_ch * op.out_ch * op.kernel_size * op.kernel_size;
            return macs >= 18000000LL && op.out_h >= n_pcores * 6;
        }
        case OP_CONV2D_FP32: {
            int64_t macs = int64_t(op.batch) * op.out_h * op.out_w * op.in_ch * op.out_ch * op.kernel_size * op.kernel_size;
            return macs >= 1500000LL && (op.batch * op.out_h) >= n_pcores * 4;
        }
        case OP_HEAD_1X1_U8:
        case OP_HEAD_1X1_FP32:
        case OP_UPSAMPLE_ADD_U8:
        case OP_UPSAMPLE_ADD_FP32:
            return false;
        default:
            return false;
    }
}

// ============================================================================
// 1. AVX2 Fixed-Point u8 Bilinear Letterbox + Hardware VNNI Stem & FP32 Stem
// ============================================================================

struct BilinearXEntryF32 {
    int32_t x0_3;
    int32_t x1_3;
    float wx;
    float iwx;
};

static inline const std::vector<BilinearXEntryF32>& get_x_lut_f32(
    int32_t src_w, int32_t lb_w, float inv_sx
) {
    thread_local static int32_t cached_sw = -1;
    thread_local static int32_t cached_lw = -1;
    thread_local static std::vector<BilinearXEntryF32> lut;
    if (cached_sw != src_w || cached_lw != lb_w) {
        lut.resize(static_cast<size_t>(lb_w));
        const float max_x = static_cast<float>(src_w - 1);
        for (int32_t ix = 0; ix < lb_w; ++ix) {
            float fx = (static_cast<float>(ix) + 0.5f) * inv_sx - 0.5f;
            if (fx < 0.0f) fx = 0.0f;
            if (fx > max_x) fx = max_x;
            int32_t x0 = static_cast<int32_t>(fx);
            int32_t x1 = (x0 + 1 < src_w) ? (x0 + 1) : (src_w - 1);
            float wx = fx - static_cast<float>(x0);
            lut[ix] = {x0 * 3, x1 * 3, wx, 1.0f - wx};
        }
        cached_sw = src_w;
        cached_lw = lb_w;
    }
    return lut;
}

struct BilinearXLutU8 {
    int32_t src_w = -1;
    int32_t lb_w = -1;
    int32_t simd_end = 0; // multiple of 4 where x0 + 2 < src_w (8B load safe!)
    std::vector<int32_t> x0_3;
    std::vector<int32_t> x1_3;
    std::vector<int8_t> iwx_q6; // 0..64
    std::vector<int8_t> wx_q6;  // 0..64
    // Packed 32 bytes per 4 pixels for _mm256_maddubs_epi16: [iwx, wx, iwx, wx, iwx, wx, 0, 0] x 4
    std::vector<int8_t> wx_pack32;
};

static inline const BilinearXLutU8& get_x_lut_u8(int32_t src_w, int32_t lb_w, float inv_sx) {
    thread_local static BilinearXLutU8 lut;
    if (lut.src_w != src_w || lut.lb_w != lb_w) {
        lut.src_w = src_w;
        lut.lb_w = lb_w;
        lut.x0_3.resize(static_cast<size_t>(lb_w));
        lut.x1_3.resize(static_cast<size_t>(lb_w));
        lut.iwx_q6.resize(static_cast<size_t>(lb_w));
        lut.wx_q6.resize(static_cast<size_t>(lb_w));
        int32_t safe = lb_w;
        const float max_x = static_cast<float>(src_w - 1);
        for (int32_t ix = 0; ix < lb_w; ++ix) {
            float fx = (static_cast<float>(ix) + 0.5f) * inv_sx - 0.5f;
            if (fx < 0.0f) fx = 0.0f;
            if (fx > max_x) fx = max_x;
            int32_t x0 = static_cast<int32_t>(fx);
            int32_t x1 = (x0 + 1 < src_w) ? (x0 + 1) : (src_w - 1);
            int32_t wq = std::clamp(static_cast<int32_t>(std::lrintf((fx - static_cast<float>(x0)) * 64.0f)), 0, 64);
            lut.x0_3[ix] = x0 * 3;
            lut.x1_3[ix] = x1 * 3;
            lut.wx_q6[ix] = static_cast<int8_t>(wq);
            lut.iwx_q6[ix] = static_cast<int8_t>(64 - wq);
            if (safe == lb_w && (x0 + 2 >= src_w)) {
                safe = ix;
            }
        }
        lut.simd_end = (safe / 4) * 4;
        lut.wx_pack32.assign(static_cast<size_t>(lut.simd_end) * 8, 0);
        for (int32_t ix = 0; ix < lut.simd_end; ++ix) {
            int8_t* p = lut.wx_pack32.data() + static_cast<size_t>(ix) * 8;
            int8_t iw = lut.iwx_q6[ix];
            int8_t w = lut.wx_q6[ix];
            p[0] = iw; p[1] = w;
            p[2] = iw; p[3] = w;
            p[4] = iw; p[5] = w;
            p[6] = 0;  p[7] = 0;
        }
    }
    return lut;
}

// Writes [R, G, B, 0] u8 pixels into `dst_rgb0` (which has `pad_l` zero pixels before index 0
// and `pad_r` zero pixels after `dst_w - 1`).
static inline void sample_letterbox_row_rgb0_u8(
    const uint8_t* __restrict__ src_bgr,
    int32_t src_h,
    int32_t src_w,
    int32_t dst_h,
    int32_t dst_w,
    int32_t lb_h,
    int32_t lb_w,
    int32_t iy,
    float inv_sy,
    uint8_t pad_val,
    int32_t pad_l,
    int32_t pad_r,
    const BilinearXLutU8& xlut,
    uint8_t* __restrict__ dst_raw
) {
    const int32_t total_px = pad_l + dst_w + pad_r;
    if (iy < 0 || iy >= dst_h) {
        std::memset(dst_raw, 0, static_cast<size_t>(total_px) * 4);
        return;
    }
    // Zero left and right spatial border halos
    std::memset(dst_raw, 0, static_cast<size_t>(pad_l) * 4);
    std::memset(dst_raw + static_cast<size_t>(pad_l + dst_w) * 4, 0, static_cast<size_t>(pad_r) * 4);
    uint8_t* __restrict__ dst = dst_raw + static_cast<size_t>(pad_l) * 4;
    const uint32_t pad_px = static_cast<uint32_t>(pad_val) |
                            (static_cast<uint32_t>(pad_val) << 8) |
                            (static_cast<uint32_t>(pad_val) << 16);
    if (iy >= lb_h) {
        uint32_t* d32 = reinterpret_cast<uint32_t*>(dst);
        for (int32_t ix = 0; ix < dst_w; ++ix) d32[ix] = pad_px;
        return;
    }

    float fy = (static_cast<float>(iy) + 0.5f) * inv_sy - 0.5f;
    if (fy < 0.0f) fy = 0.0f;
    const float max_y = static_cast<float>(src_h - 1);
    if (fy > max_y) fy = max_y;
    const int32_t y0 = static_cast<int32_t>(fy);
    const int32_t y1 = (y0 + 1 < src_h) ? (y0 + 1) : (src_h - 1);
    const int32_t wy_q7 = std::clamp(static_cast<int32_t>(std::lrintf((fy - static_cast<float>(y0)) * 128.0f)), 0, 128);
    const int32_t iwy_q7 = 128 - wy_q7;
    const uint8_t* __restrict__ r0 = src_bgr + static_cast<size_t>(y0) * src_w * 3;
    const uint8_t* __restrict__ r1 = src_bgr + static_cast<size_t>(y1) * src_w * 3;
    const int32_t* __restrict__ x0_3 = xlut.x0_3.data();
    const int32_t* __restrict__ x1_3 = xlut.x1_3.data();

    int32_t ix = 0;
#if defined(__AVX2__)
    const __m256i shuf_bgr_to_rrggbb = _mm256_setr_epi8(
        2, 5, 1, 4, 0, 3, -1, -1, 10, 13, 9, 12, 8, 11, -1, -1,
        2, 5, 1, 4, 0, 3, -1, -1, 10, 13, 9, 12, 8, 11, -1, -1
    );
    const __m256i v_wy = _mm256_set1_epi32((wy_q7 << 16) | iwy_q7);
    const __m256i v4096 = _mm256_set1_epi32(4096);
    const int32_t simd_end = xlut.simd_end;
    const int8_t* __restrict__ wpack = xlut.wx_pack32.data();

    for (; ix + 4 <= simd_end; ix += 4) {
        const int32_t o0 = x0_3[ix + 0];
        const int32_t o1 = x0_3[ix + 1];
        const int32_t o2 = x0_3[ix + 2];
        const int32_t o3 = x0_3[ix + 3];
        // Pack 4 x 8B loads (each holds [B0,G0,R0,B1,G1,R1,x,x]) into one YMM per row
        __m128i a_lo = _mm_unpacklo_epi64(
            _mm_loadl_epi64(reinterpret_cast<const __m128i*>(r0 + o0)),
            _mm_loadl_epi64(reinterpret_cast<const __m128i*>(r0 + o1))
        );
        __m128i a_hi = _mm_unpacklo_epi64(
            _mm_loadl_epi64(reinterpret_cast<const __m128i*>(r0 + o2)),
            _mm_loadl_epi64(reinterpret_cast<const __m128i*>(r0 + o3))
        );
        __m256i row0 = _mm256_shuffle_epi8(_mm256_set_m128i(a_hi, a_lo), shuf_bgr_to_rrggbb);

        __m128i b_lo = _mm_unpacklo_epi64(
            _mm_loadl_epi64(reinterpret_cast<const __m128i*>(r1 + o0)),
            _mm_loadl_epi64(reinterpret_cast<const __m128i*>(r1 + o1))
        );
        __m128i b_hi = _mm_unpacklo_epi64(
            _mm_loadl_epi64(reinterpret_cast<const __m128i*>(r1 + o2)),
            _mm_loadl_epi64(reinterpret_cast<const __m128i*>(r1 + o3))
        );
        __m256i row1 = _mm256_shuffle_epi8(_mm256_set_m128i(b_hi, b_lo), shuf_bgr_to_rrggbb);

        __m256i wxh = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(wpack + static_cast<size_t>(ix) * 8));
        __m256i h0 = _mm256_maddubs_epi16(row0, wxh); // [px0(4xi16), px1(4xi16) | px2(4xi16), px3(4xi16)]
        __m256i h1 = _mm256_maddubs_epi16(row1, wxh);

        __m256i lo = _mm256_unpacklo_epi16(h0, h1); // [px0 | px2]
        __m256i hi = _mm256_unpackhi_epi16(h0, h1); // [px1 | px3]
        __m256i d_lo = _mm256_srai_epi32(_mm256_add_epi32(_mm256_madd_epi16(lo, v_wy), v4096), 13);
        __m256i d_hi = _mm256_srai_epi32(_mm256_add_epi32(_mm256_madd_epi16(hi, v_wy), v4096), 13);
        __m256i p16 = _mm256_packus_epi32(d_lo, d_hi); // [px0, px1 | px2, px3]
        __m128i p8 = _mm_packus_epi16(_mm256_castsi256_si128(p16), _mm256_extracti128_si256(p16, 1));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + static_cast<size_t>(ix) * 4), p8);
    }
#endif
    for (; ix < lb_w; ++ix) {
        const uint8_t* p00 = r0 + x0_3[ix];
        const uint8_t* p01 = r0 + x1_3[ix];
        const uint8_t* p10 = r1 + x0_3[ix];
        const uint8_t* p11 = r1 + x1_3[ix];
        const int32_t iw = xlut.iwx_q6[ix];
        const int32_t w = xlut.wx_q6[ix];
        int32_t hr0 = p00[2] * iw + p01[2] * w;
        int32_t hr1 = p10[2] * iw + p11[2] * w;
        int32_t hg0 = p00[1] * iw + p01[1] * w;
        int32_t hg1 = p10[1] * iw + p11[1] * w;
        int32_t hb0 = p00[0] * iw + p01[0] * w;
        int32_t hb1 = p10[0] * iw + p11[0] * w;
        dst[ix * 4 + 0] = static_cast<uint8_t>((hr0 * iwy_q7 + hr1 * wy_q7 + 4096) >> 13);
        dst[ix * 4 + 1] = static_cast<uint8_t>((hg0 * iwy_q7 + hg1 * wy_q7 + 4096) >> 13);
        dst[ix * 4 + 2] = static_cast<uint8_t>((hb0 * iwy_q7 + hb1 * wy_q7 + 4096) >> 13);
        dst[ix * 4 + 3] = 0u;
    }
    uint32_t* d32 = reinterpret_cast<uint32_t*>(dst);
    for (int32_t x = lb_w; x < dst_w; ++x) d32[x] = pad_px;
}

#if defined(__AVX2__)
static inline __m256i vnni_dpbusd(__m256i acc, __m256i a_u8, __m256i b_i8) {
#if defined(__AVXVNNI__)
    return _mm256_dpbusd_epi32(acc, a_u8, b_i8);
#else
    const __m256i ones = _mm256_set1_epi16(1);
    __m256i prod16 = _mm256_maddubs_epi16(a_u8, b_i8);
    return _mm256_add_epi32(acc, _mm256_madd_epi16(prod16, ones));
#endif
}

static inline __m256i broadcast_u8x4(const uint8_t* p) {
    int32_t v;
    std::memcpy(&v, p, 4);
    return _mm256_set1_epi32(v);
}

// Fast zero-branch AVX2 requantize + ReLU + clamp[0,255] + store 16 u8 channels.
// Pre-multiplied `esc[16]` and `eb[16]` are loaded from L1d directly in epilogue so 0 YMM
// registers are occupied during the inner VNNI accumulation loop!
template <bool HAS_RES, bool MASK_TAIL>
[[gnu::always_inline]]
static inline void epilogue_store_16u8_fast(
    __m256i a0,
    __m256i a1,
    const float* __restrict__ esc,
    const float* __restrict__ eb,
    float eff_res_s,
    const uint8_t* __restrict__ res_ptr,
    __m128i ch_mask,
    uint8_t* __restrict__ dst_ptr
) {
    const __m256 v255 = _mm256_set1_ps(255.0f);
    __m256 f0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(a0), _mm256_load_ps(esc), _mm256_load_ps(eb));
    __m256 f1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(a1), _mm256_load_ps(esc + 8), _mm256_load_ps(eb + 8));
    if constexpr (HAS_RES) {
        const __m256 vr = _mm256_set1_ps(eff_res_s);
        __m128i rb = _mm_loadu_si128(reinterpret_cast<const __m128i*>(res_ptr));
        __m256 r0 = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(rb));
        __m256 r1 = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(rb, 8)));
        f0 = _mm256_fmadd_ps(r0, vr, f0);
        f1 = _mm256_fmadd_ps(r1, vr, f1);
    }
    // Clamp upper bound to 255.0f; vpackusdw saturates negative i32 -> 0 (ReLU + clamp>=0 free!)
    f0 = _mm256_min_ps(f0, v255);
    f1 = _mm256_min_ps(f1, v255);
    __m256i p16 = _mm256_permute4x64_epi64(
        _mm256_packus_epi32(_mm256_cvtps_epi32(f0), _mm256_cvtps_epi32(f1)), 0xD8);
    __m128i p8 = _mm_packus_epi16(_mm256_castsi256_si128(p16), _mm256_extracti128_si256(p16, 1));
    if constexpr (MASK_TAIL) {
        p8 = _mm_and_si128(p8, ch_mask);
    }
    _mm_storeu_si128(reinterpret_cast<__m128i*>(dst_ptr), p8);
}

// Fast zero-branch AVX2 requantize + store 8 u8 channels (for C % 16 == 8 tail, e.g. 24-ch layers!)
template <bool HAS_RES>
[[gnu::always_inline]]
static inline void epilogue_store_8u8_fast(
    __m256i a0,
    const float* __restrict__ esc,
    const float* __restrict__ eb,
    float eff_res_s,
    const uint8_t* __restrict__ res_ptr,
    uint8_t* __restrict__ dst_ptr
) {
    const __m256 v255 = _mm256_set1_ps(255.0f);
    __m256 f0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(a0), _mm256_load_ps(esc), _mm256_load_ps(eb));
    if constexpr (HAS_RES) {
        __m128i rb = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(res_ptr));
        __m256 r0 = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(rb));
        f0 = _mm256_fmadd_ps(r0, _mm256_set1_ps(eff_res_s), f0);
    }
    f0 = _mm256_min_ps(f0, v255);
    __m256i q0 = _mm256_cvtps_epi32(f0);
    __m256i p16 = _mm256_permute4x64_epi64(_mm256_packus_epi32(q0, q0), 0xD8);
    __m128i p8 = _mm_packus_epi16(_mm256_castsi256_si128(p16), _mm256_castsi256_si128(p16));
    _mm_storel_epi64(reinterpret_cast<__m128i*>(dst_ptr), p8);
}
#endif

#if defined(__AVX2__) && defined(__FMA__)
// Isolated zero-spill AVX-VNNI stem microkernel (12 acc + 2 w + 1 x = 15 YMM, 0 stack spills!)
template <int KS, int STRIDE>
[[gnu::noinline]]
static void stem_vnni_micro_row_16x6(
    const uint8_t* __restrict__ rbase,
    int32_t row_stride_b,
    int32_t out_w,
    int32_t out_c_pad,
    const int8_t* __restrict__ wb,
    const float* __restrict__ esc,
    const float* __restrict__ eb,
    uint8_t* __restrict__ out_row
) {
    constexpr size_t X_STEP = static_cast<size_t>(STRIDE) * 4;
    const __m128i dummy_mask = _mm_set1_epi8(-1);
    const uint8_t* srows[KS];
    for (int32_t ky = 0; ky < KS; ++ky) srows[ky] = rbase + static_cast<size_t>(ky) * row_stride_b;
    int32_t ox = 0;
    for (; ox + 6 <= out_w; ox += 6) {
#if defined(__AVXVNNI__) && defined(__x86_64__)
        alignas(32) __m256i acc[12];
        VnniAsmArgs args{srows, KS, static_cast<int64_t>(ox * STRIDE) * 4, 4, static_cast<int64_t>(X_STEP), 4, 64, wb, acc};
        stem_vnni_accum_16x6_asm(&args);
        epilogue_store_16u8_fast<false, false>(acc[0],  acc[1],  esc, eb, 0.0f, nullptr, dummy_mask, out_row + static_cast<size_t>(ox + 0) * out_c_pad);
        epilogue_store_16u8_fast<false, false>(acc[2],  acc[3],  esc, eb, 0.0f, nullptr, dummy_mask, out_row + static_cast<size_t>(ox + 1) * out_c_pad);
        epilogue_store_16u8_fast<false, false>(acc[4],  acc[5],  esc, eb, 0.0f, nullptr, dummy_mask, out_row + static_cast<size_t>(ox + 2) * out_c_pad);
        epilogue_store_16u8_fast<false, false>(acc[6],  acc[7],  esc, eb, 0.0f, nullptr, dummy_mask, out_row + static_cast<size_t>(ox + 3) * out_c_pad);
        epilogue_store_16u8_fast<false, false>(acc[8],  acc[9],  esc, eb, 0.0f, nullptr, dummy_mask, out_row + static_cast<size_t>(ox + 4) * out_c_pad);
        epilogue_store_16u8_fast<false, false>(acc[10], acc[11], esc, eb, 0.0f, nullptr, dummy_mask, out_row + static_cast<size_t>(ox + 5) * out_c_pad);
#else
        __m256i a00 = _mm256_setzero_si256(), a10 = _mm256_setzero_si256();
        __m256i a01 = _mm256_setzero_si256(), a11 = _mm256_setzero_si256();
        __m256i a02 = _mm256_setzero_si256(), a12 = _mm256_setzero_si256();
        __m256i a03 = _mm256_setzero_si256(), a13 = _mm256_setzero_si256();
        __m256i a04 = _mm256_setzero_si256(), a14 = _mm256_setzero_si256();
        __m256i a05 = _mm256_setzero_si256(), a15 = _mm256_setzero_si256();
        const size_t x0_b = static_cast<size_t>(ox * STRIDE) * 4;
        const int8_t* __restrict__ wp = wb;
        for (int32_t ky = 0; ky < KS; ++ky) {
            const uint8_t* __restrict__ p0 = srows[ky] + x0_b;
            for (int32_t kx = 0; kx < KS; ++kx) {
                __m256i w0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(wp));
                __m256i w1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(wp + 32));
                wp += 64;
                __m256i x;
                x = broadcast_u8x4(p0);              a00 = vnni_dpbusd(a00, x, w0); a10 = vnni_dpbusd(a10, x, w1);
                x = broadcast_u8x4(p0 + X_STEP);     a01 = vnni_dpbusd(a01, x, w0); a11 = vnni_dpbusd(a11, x, w1);
                x = broadcast_u8x4(p0 + 2 * X_STEP); a02 = vnni_dpbusd(a02, x, w0); a12 = vnni_dpbusd(a12, x, w1);
                x = broadcast_u8x4(p0 + 3 * X_STEP); a03 = vnni_dpbusd(a03, x, w0); a13 = vnni_dpbusd(a13, x, w1);
                x = broadcast_u8x4(p0 + 4 * X_STEP); a04 = vnni_dpbusd(a04, x, w0); a14 = vnni_dpbusd(a14, x, w1);
                x = broadcast_u8x4(p0 + 5 * X_STEP); a05 = vnni_dpbusd(a05, x, w0); a15 = vnni_dpbusd(a15, x, w1);
                p0 += 4;
            }
        }
        epilogue_store_16u8_fast<false, false>(a00, a10, esc, eb, 0.0f, nullptr, dummy_mask, out_row + static_cast<size_t>(ox + 0) * out_c_pad);
        epilogue_store_16u8_fast<false, false>(a01, a11, esc, eb, 0.0f, nullptr, dummy_mask, out_row + static_cast<size_t>(ox + 1) * out_c_pad);
        epilogue_store_16u8_fast<false, false>(a02, a12, esc, eb, 0.0f, nullptr, dummy_mask, out_row + static_cast<size_t>(ox + 2) * out_c_pad);
        epilogue_store_16u8_fast<false, false>(a03, a13, esc, eb, 0.0f, nullptr, dummy_mask, out_row + static_cast<size_t>(ox + 3) * out_c_pad);
        epilogue_store_16u8_fast<false, false>(a04, a14, esc, eb, 0.0f, nullptr, dummy_mask, out_row + static_cast<size_t>(ox + 4) * out_c_pad);
        epilogue_store_16u8_fast<false, false>(a05, a15, esc, eb, 0.0f, nullptr, dummy_mask, out_row + static_cast<size_t>(ox + 5) * out_c_pad);
#endif
    }
    for (; ox < out_w; ++ox) {
        __m256i a0 = _mm256_setzero_si256(), a1 = _mm256_setzero_si256();
        const size_t x0_b = static_cast<size_t>(ox * STRIDE) * 4;
        const int8_t* __restrict__ wp = wb;
        for (int32_t ky = 0; ky < KS; ++ky) {
            const uint8_t* __restrict__ rp = srows[ky] + x0_b;
            for (int32_t kx = 0; kx < KS; ++kx) {
                __m256i x = broadcast_u8x4(rp + kx * 4);
                a0 = vnni_dpbusd(a0, x, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(wp)));
                a1 = vnni_dpbusd(a1, x, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(wp + 32)));
                wp += 64;
            }
        }
        epilogue_store_16u8_fast<false, false>(a0, a1, esc, eb, 0.0f, nullptr, dummy_mask, out_row + static_cast<size_t>(ox) * out_c_pad);
    }
}

template <int KS, int STRIDE>
static void run_bgr_stem_vnni_spec(const LaminarCpuOp& op, const HybridTaskCtx& ctx, bool use_ecores) {
    const int32_t src_h = op.extra0;
    const int32_t src_w = op.extra1;
    const int32_t dst_h = op.in_h;
    const int32_t dst_w = op.in_w;
    const int32_t out_ch = op.out_ch;
    const int32_t out_h = op.out_h;
    const int32_t out_w = op.out_w;
    const int32_t pad = op.pad;
    const int32_t oc16 = (out_ch + 15) / 16;
    const int32_t out_c_pad = pad_up(out_ch, 8);
    constexpr int32_t KK = KS * KS;
    constexpr int32_t BAND_OY = (KS == 6) ? 8 : 16;
    constexpr int32_t PAD_R = KS + 8;
    const int32_t row_stride_px = pad + dst_w + PAD_R;
    const int32_t row_stride_b = row_stride_px * 4;

    const double scale = std::min(static_cast<double>(dst_w) / src_w, static_cast<double>(dst_h) / src_h);
    const int32_t lb_w = std::clamp(static_cast<int32_t>(std::llround(src_w * scale)), 1, dst_w);
    const int32_t lb_h = std::clamp(static_cast<int32_t>(std::llround(src_h * scale)), 1, dst_h);
    const float inv_sx = static_cast<float>(static_cast<double>(src_w) / lb_w);
    const float inv_sy = static_cast<float>(static_cast<double>(src_h) / lb_h);
    const uint8_t pad_val = static_cast<uint8_t>(op.extra2);
    const float inv_out_s = op.scale0;

    const int8_t* __restrict__ w_all = reinterpret_cast<const int8_t*>(op.w_ptr);
    const float* __restrict__ b_all = op.b_ptr;
    const float* __restrict__ sc_all = op.scale_ptr;
    uint8_t* __restrict__ out_all = op.out_ptr;

    const int32_t num_bands = (out_h + BAND_OY - 1) / BAND_OY;
    const int32_t tail_res = std::min(num_bands / 3, ctx.n_pcores * 2);

    const auto& xlut = get_x_lut_u8(src_w, lb_w, inv_sx);

    auto run_oy_range = [&](int32_t oy0, int32_t oy1, int32_t out_row_base) {
        if (oy1 <= oy0) return;
        const int32_t iy_start = oy0 * STRIDE - pad;
        const int32_t n_in_rows = (oy1 - 1 - oy0) * STRIDE + KS;
        const size_t need_bytes = static_cast<size_t>(n_in_rows) * row_stride_b;
        thread_local std::vector<uint8_t> band_rgb0;
        if (band_rgb0.size() < need_bytes) band_rgb0.resize(need_bytes);

        // Step A: Resize each unique input row in this strip ONCE into private L2 RGB0 buffer!
        for (int32_t r = 0; r < n_in_rows; ++r) {
            sample_letterbox_row_rgb0_u8(
                op.in_ptr, src_h, src_w, dst_h, dst_w, lb_h, lb_w,
                iy_start + r, inv_sy, pad_val, pad, PAD_R, xlut,
                band_rgb0.data() + static_cast<size_t>(r) * row_stride_b
            );
        }

        // Step B: Hardware AVX-VNNI vpdpbusd Stem Conv (zero border branches, 0 YMM spills!)
        for (int32_t ob = 0; ob < oc16; ++ob) {
            const int8_t* __restrict__ wb = w_all + static_cast<size_t>(ob) * KK * 64;
            alignas(32) float esc[16];
            alignas(32) float eb[16];
            for (int32_t l = 0; l < 16; ++l) {
                const int32_t c = ob * 16 + l;
                esc[l] = (c < out_ch) ? (sc_all[c] * inv_out_s) : 0.0f;
                eb[l] = (c < out_ch) ? (b_all[c] * inv_out_s) : 0.0f;
            }
            const bool full16 = (ob * 16 + 16 <= out_ch);
            const bool exact8 = (!full16 && ob * 16 + 8 == out_ch);
            alignas(16) uint8_t mask_arr[16];
            if (!full16 && !exact8) {
                for (int32_t l = 0; l < 16; ++l) mask_arr[l] = (ob * 16 + l < out_ch) ? 0xFFu : 0x00u;
            }
            const __m128i ch_mask = (!full16 && !exact8)
                ? _mm_load_si128(reinterpret_cast<const __m128i*>(mask_arr))
                : _mm_set1_epi8(-1);

            for (int32_t oy = oy0; oy < oy1; ++oy) {
                uint8_t* __restrict__ out_row = out_all + static_cast<size_t>(oy - out_row_base) * out_w * out_c_pad + ob * 16;
                const uint8_t* __restrict__ rbase = band_rgb0.data() + static_cast<size_t>((oy - oy0) * STRIDE) * row_stride_b;
                if (full16) {
                    stem_vnni_micro_row_16x6<KS, STRIDE>(rbase, row_stride_b, out_w, out_c_pad, wb, esc, eb, out_row);
                } else if (exact8) {
                    for (int32_t ox = 0; ox < out_w; ++ox) {
                        __m256i a0 = _mm256_setzero_si256();
                        const size_t x0_b = static_cast<size_t>(ox * STRIDE) * 4;
                        const int8_t* __restrict__ wp = wb;
                        for (int32_t ky = 0; ky < KS; ++ky) {
                            const uint8_t* __restrict__ rp = rbase + static_cast<size_t>(ky) * row_stride_b + x0_b;
                            for (int32_t kx = 0; kx < KS; ++kx) {
                                __m256i x = broadcast_u8x4(rp + kx * 4);
                                a0 = vnni_dpbusd(a0, x, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(wp)));
                                wp += 64;
                            }
                        }
                        epilogue_store_8u8_fast<false>(a0, esc, eb, 0.0f, nullptr, out_row + static_cast<size_t>(ox) * out_c_pad);
                    }
                } else {
                    for (int32_t ox = 0; ox < out_w; ++ox) {
                        __m256i a0 = _mm256_setzero_si256(), a1 = _mm256_setzero_si256();
                        const size_t x0_b = static_cast<size_t>(ox * STRIDE) * 4;
                        const int8_t* __restrict__ wp = wb;
                        for (int32_t ky = 0; ky < KS; ++ky) {
                            const uint8_t* __restrict__ rp = rbase + static_cast<size_t>(ky) * row_stride_b + x0_b;
                            for (int32_t kx = 0; kx < KS; ++kx) {
                                __m256i x = broadcast_u8x4(rp + kx * 4);
                                a0 = vnni_dpbusd(a0, x, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(wp)));
                                a1 = vnni_dpbusd(a1, x, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(wp + 32)));
                                wp += 64;
                            }
                        }
                        epilogue_store_16u8_fast<false, true>(a0, a1, esc, eb, 0.0f, nullptr, ch_mask, out_row + static_cast<size_t>(ox) * out_c_pad);
                    }
                }
            }
        }
    };

    if (tl_row_slice.row_lo >= 0) {
        run_oy_range(tl_row_slice.row_lo, std::min(tl_row_slice.row_hi, out_h), tl_row_slice.out_row_base);
        return;
    }

    parallel_for_hybrid(ctx, num_bands, 1, tail_res, use_ecores, [&](int32_t b_lo, int32_t b_hi) {
        for (int32_t bi = b_lo; bi < b_hi; ++bi) {
            const int32_t oy0 = bi * BAND_OY;
            const int32_t oy1 = std::min(out_h, oy0 + BAND_OY);
            run_oy_range(oy0, oy1, 0);
        }
    });
}
#endif

static void run_bgr_letterbox_stem_vnni(const LaminarCpuOp& op, const HybridTaskCtx& ctx, bool use_ecores) {
#if defined(__AVX2__) && defined(__FMA__)
    if (op.kernel_size == 3 && op.stride == 2) { run_bgr_stem_vnni_spec<3, 2>(op, ctx, use_ecores); return; }
    if (op.kernel_size == 6 && op.stride == 4) { run_bgr_stem_vnni_spec<6, 4>(op, ctx, use_ecores); return; }
#endif
    // Portable exact integer fallback (ARM64 / general ks, stride)
    const int32_t src_h = op.extra0;
    const int32_t src_w = op.extra1;
    const int32_t dst_h = op.in_h;
    const int32_t dst_w = op.in_w;
    const int32_t out_ch = op.out_ch;
    const int32_t out_h = op.out_h;
    const int32_t out_w = op.out_w;
    const int32_t ks = op.kernel_size;
    const int32_t stride = op.stride;
    const int32_t pad = op.pad;
    const int32_t oc16 = (out_ch + 15) / 16;
    const int32_t out_c_pad = pad_up(out_ch, 8);
    const int32_t kk = ks * ks;
    const int32_t pad_r = ks + 4;
    const int32_t row_stride_b = (pad + dst_w + pad_r) * 4;

    const double scale = std::min(static_cast<double>(dst_w) / src_w, static_cast<double>(dst_h) / src_h);
    const int32_t lb_w = std::clamp(static_cast<int32_t>(std::llround(src_w * scale)), 1, dst_w);
    const int32_t lb_h = std::clamp(static_cast<int32_t>(std::llround(src_h * scale)), 1, dst_h);
    const float inv_sx = static_cast<float>(static_cast<double>(src_w) / lb_w);
    const float inv_sy = static_cast<float>(static_cast<double>(src_h) / lb_h);
    const uint8_t pad_val = static_cast<uint8_t>(op.extra2);
    const float inv_out_s = op.scale0;

    const int8_t* __restrict__ w_all = reinterpret_cast<const int8_t*>(op.w_ptr);
    const float* __restrict__ b_all = op.b_ptr;
    const float* __restrict__ sc_all = op.scale_ptr;
    uint8_t* __restrict__ out_all = op.out_ptr;

    const auto& xlut = get_x_lut_u8(src_w, lb_w, inv_sx);
    const size_t need = static_cast<size_t>(ks) * row_stride_b;

    const int32_t fb_out_rb = (tl_row_slice.row_lo >= 0) ? tl_row_slice.out_row_base : 0;
    auto run_fb_rows = [&](int32_t y_lo, int32_t y_hi) {
        thread_local std::vector<uint8_t> row_buf;
        if (row_buf.size() < need) row_buf.resize(need);
        for (int32_t oy = y_lo; oy < y_hi; ++oy) {
            for (int32_t ky = 0; ky < ks; ++ky) {
                sample_letterbox_row_rgb0_u8(
                    op.in_ptr, src_h, src_w, dst_h, dst_w, lb_h, lb_w,
                    oy * stride + ky - pad, inv_sy, pad_val, pad, pad_r, xlut,
                    row_buf.data() + static_cast<size_t>(ky) * row_stride_b
                );
            }
            uint8_t* out_row = out_all + static_cast<size_t>(oy - fb_out_rb) * out_w * out_c_pad;
            for (int32_t ob = 0; ob < oc16; ++ob) {
                const int8_t* wb = w_all + static_cast<size_t>(ob) * kk * 64;
                for (int32_t ox = 0; ox < out_w; ++ox) {
                    int32_t acc[16] = {};
                    const size_t x0_b = static_cast<size_t>(ox * stride) * 4;
                    for (int32_t ky = 0; ky < ks; ++ky) {
                        const uint8_t* rp = row_buf.data() + static_cast<size_t>(ky) * row_stride_b + x0_b;
                        for (int32_t kx = 0; kx < ks; ++kx) {
                            const uint8_t* px = rp + kx * 4;
                            const int8_t* wp = wb + static_cast<size_t>(ky * ks + kx) * 64;
                            for (int32_t half = 0; half < 2; ++half) {
                                const int8_t* wh = wp + half * 32;
                                for (int32_t ol = 0; ol < 8; ++ol) {
                                    acc[half * 8 + ol] +=
                                        int32_t(px[0]) * int32_t(wh[ol * 4 + 0]) +
                                        int32_t(px[1]) * int32_t(wh[ol * 4 + 1]) +
                                        int32_t(px[2]) * int32_t(wh[ol * 4 + 2]);
                                }
                            }
                        }
                    }
                    uint8_t* dst = out_row + static_cast<size_t>(ox) * out_c_pad + ob * 16;
                    const int32_t lim = std::min(16, out_c_pad - ob * 16);
                    for (int32_t l = 0; l < lim; ++l) {
                        int32_t c = ob * 16 + l;
                        if (c >= out_ch) { dst[l] = 0u; continue; }
                        float f = static_cast<float>(acc[l]) * sc_all[c] + b_all[c];
                        if (op.relu && f < 0.0f) f = 0.0f;
                        dst[l] = quant_u8(f, inv_out_s);
                    }
                }
            }
        }
    };
    if (tl_row_slice.row_lo >= 0) {
        run_fb_rows(tl_row_slice.row_lo, std::min(tl_row_slice.row_hi, out_h));
        return;
    }
    parallel_for_hybrid(ctx, out_h, 2, ctx.n_pcores * 2, use_ecores, run_fb_rows);
}

static inline void sample_letterbox_row_f32(
    const uint8_t* __restrict__ src_bgr,
    int32_t src_h,
    int32_t src_w,
    int32_t dst_w,
    int32_t lb_h,
    int32_t lb_w,
    int32_t iy,
    int32_t dst_h,
    float inv_sy,
    float pad_f,
    const BilinearXEntryF32* __restrict__ xlut,
    float* __restrict__ dst_rgb
) {
    constexpr float INV255 = 1.0f / 255.0f;
    if (iy < 0 || iy >= dst_h) {
        std::memset(dst_rgb, 0, static_cast<size_t>(dst_w) * 3 * sizeof(float));
        return;
    }
    if (iy >= lb_h) {
        for (int32_t i = 0; i < dst_w * 3; ++i) dst_rgb[i] = pad_f;
        return;
    }
    float fy = (static_cast<float>(iy) + 0.5f) * inv_sy - 0.5f;
    if (fy < 0.0f) fy = 0.0f;
    const float max_y = static_cast<float>(src_h - 1);
    if (fy > max_y) fy = max_y;
    int32_t y0 = static_cast<int32_t>(fy);
    int32_t y1 = (y0 + 1 < src_h) ? (y0 + 1) : (src_h - 1);
    const float wy = fy - static_cast<float>(y0);
    const float iwy = 1.0f - wy;
    const float iwy_s = iwy * INV255;
    const float wy_s = wy * INV255;
    const uint8_t* __restrict__ r0 = src_bgr + static_cast<size_t>(y0) * src_w * 3;
    const uint8_t* __restrict__ r1 = src_bgr + static_cast<size_t>(y1) * src_w * 3;
    for (int32_t ix = 0; ix < lb_w; ++ix) {
        const auto e = xlut[ix];
        const float w00 = iwy_s * e.iwx;
        const float w01 = iwy_s * e.wx;
        const float w10 = wy_s * e.iwx;
        const float w11 = wy_s * e.wx;
        const uint8_t* p00 = r0 + e.x0_3;
        const uint8_t* p01 = r0 + e.x1_3;
        const uint8_t* p10 = r1 + e.x0_3;
        const uint8_t* p11 = r1 + e.x1_3;
        dst_rgb[ix * 3 + 0] = w00 * p00[2] + w01 * p01[2] + w10 * p10[2] + w11 * p11[2];
        dst_rgb[ix * 3 + 1] = w00 * p00[1] + w01 * p01[1] + w10 * p10[1] + w11 * p11[1];
        dst_rgb[ix * 3 + 2] = w00 * p00[0] + w01 * p01[0] + w10 * p10[0] + w11 * p11[0];
    }
    for (int32_t ix = lb_w; ix < dst_w; ++ix) {
        dst_rgb[ix * 3 + 0] = pad_f;
        dst_rgb[ix * 3 + 1] = pad_f;
        dst_rgb[ix * 3 + 2] = pad_f;
    }
}

static void run_bgr_letterbox_stem(const LaminarCpuOp& op, bool out_u8, const HybridTaskCtx& ctx, bool use_ecores) {
    const int32_t src_h = op.extra0;
    const int32_t src_w = op.extra1;
    const int32_t dst_h = op.in_h;
    const int32_t dst_w = op.in_w;
    const int32_t out_ch = op.out_ch;
    const int32_t out_h = op.out_h;
    const int32_t out_w = op.out_w;
    const int32_t ks = op.kernel_size;
    const int32_t stride = op.stride;
    const int32_t pad = op.pad;
    const int32_t oc_blocks = (out_ch + 7) / 8;
    const int32_t out_c_pad = pad_up(out_ch, 8);
    const int32_t band_oy = (ks >= 6) ? 8 : 16;

    const double scale = std::min(static_cast<double>(dst_w) / src_w, static_cast<double>(dst_h) / src_h);
    const int32_t lb_w = std::clamp(static_cast<int32_t>(std::llround(src_w * scale)), 1, dst_w);
    const int32_t lb_h = std::clamp(static_cast<int32_t>(std::llround(src_h * scale)), 1, dst_h);
    const float inv_sx = static_cast<float>(static_cast<double>(src_w) / lb_w);
    const float inv_sy = static_cast<float>(static_cast<double>(src_h) / lb_h);
    const float pad_f = static_cast<float>(op.extra2) / 255.0f;
    const float inv_out_s = op.scale0;

    const float* __restrict__ w_p = reinterpret_cast<const float*>(op.w_ptr);
    const float* __restrict__ b_p = op.b_ptr;
    const int32_t kk = ks * ks;
    const int32_t num_bands = (out_h + band_oy - 1) / band_oy;

    const auto& xlut = get_x_lut_f32(src_w, lb_w, inv_sx);
    const int32_t max_in_rows = (band_oy - 1) * stride + ks;
    const size_t row_floats = static_cast<size_t>(dst_w) * 3;
    const size_t need = static_cast<size_t>(max_in_rows) * row_floats;

    parallel_for_hybrid(ctx, num_bands, 1, ctx.n_pcores * 2, use_ecores, [&](int32_t b_lo, int32_t b_hi) {
        thread_local std::vector<float> band_buf;
        if (band_buf.size() < need) band_buf.resize(need);
        for (int32_t bi = b_lo; bi < b_hi; ++bi) {
            const int32_t oy0 = bi * band_oy;
            const int32_t oy1 = std::min(out_h, oy0 + band_oy);
            const int32_t iy_start = oy0 * stride - pad;
            const int32_t n_in_rows = (oy1 - 1 - oy0) * stride + ks;
            for (int32_t r = 0; r < n_in_rows; ++r) {
                sample_letterbox_row_f32(
                    op.in_ptr, src_h, src_w, dst_w, lb_h, lb_w, iy_start + r, dst_h,
                    inv_sy, pad_f, xlut.data(), band_buf.data() + static_cast<size_t>(r) * row_floats
                );
            }
            for (int32_t oy = oy0; oy < oy1; ++oy) {
                const float* row_base = band_buf.data() + static_cast<size_t>((oy - oy0) * stride) * row_floats;
                float* __restrict__ out_f = reinterpret_cast<float*>(op.out_ptr) + static_cast<size_t>(oy) * out_w * out_c_pad;
                uint8_t* __restrict__ out_b = op.out_ptr + static_cast<size_t>(oy) * out_w * out_c_pad;

#if defined(__AVX2__) && defined(__FMA__)
                const __m256 vzero = _mm256_setzero_ps();
                const __m256 v255 = _mm256_set1_ps(255.0f);
                const __m256 v_inv_s = _mm256_set1_ps(inv_out_s);
                const int32_t ox_lo = (pad + stride - 1) / stride;
                const int32_t ox_hi = std::min(out_w, (dst_w + pad - ks) / stride + 1);
                const size_t x_step = static_cast<size_t>(stride) * 3;

                auto store_16 = [&](int32_t x, int32_t ob, __m256 a0, __m256 a1, __m128i ch_mask) {
                    if (op.relu) {
                        a0 = _mm256_max_ps(a0, vzero);
                        a1 = _mm256_max_ps(a1, vzero);
                    }
                    if (out_u8) {
                        a0 = _mm256_min_ps(_mm256_mul_ps(a0, v_inv_s), v255);
                        a1 = _mm256_min_ps(_mm256_mul_ps(a1, v_inv_s), v255);
                        __m256i p16 = _mm256_permute4x64_epi64(
                            _mm256_packus_epi32(_mm256_cvtps_epi32(a0), _mm256_cvtps_epi32(a1)), 0xD8);
                        __m128i p8 = _mm_and_si128(
                            _mm_packus_epi16(_mm256_castsi256_si128(p16), _mm256_extracti128_si256(p16, 1)),
                            ch_mask);
                        _mm_storeu_si128(reinterpret_cast<__m128i*>(out_b + x * out_c_pad + ob * 8), p8);
                    } else {
                        _mm256_storeu_ps(out_f + x * out_c_pad + ob * 8, a0);
                        _mm256_storeu_ps(out_f + x * out_c_pad + (ob + 1) * 8, a1);
                    }
                };

                int32_t ob = 0;
                for (; ob + 1 < oc_blocks; ob += 2) {
                    const float* wb0 = w_p + static_cast<size_t>(ob) * kk * 24;
                    const float* wb1 = wb0 + static_cast<size_t>(kk) * 24;
                    const __m256 bv0 = _mm256_loadu_ps(b_p + ob * 8);
                    const __m256 bv1 = _mm256_loadu_ps(b_p + (ob + 1) * 8);
                    alignas(16) uint8_t mask_arr[16];
                    for (int32_t l = 0; l < 16; ++l) mask_arr[l] = (ob * 8 + l < out_ch) ? 0xFFu : 0x00u;
                    const __m128i ch_mask = _mm_load_si128(reinterpret_cast<const __m128i*>(mask_arr));

                    auto do_px = [&](int32_t x) {
                        __m256 a0 = bv0, a1 = bv1;
                        const int32_t ix0 = x * stride - pad;
                        for (int32_t ky = 0; ky < ks; ++ky) {
                            const float* rptr = row_base + static_cast<size_t>(ky) * row_floats;
                            for (int32_t kx = 0; kx < ks; ++kx) {
                                int32_t ix = ix0 + kx;
                                if (static_cast<uint32_t>(ix) >= static_cast<uint32_t>(dst_w)) continue;
                                const float* px = rptr + ix * 3;
                                const float* wp0 = wb0 + (ky * ks + kx) * 24;
                                const float* wp1 = wb1 + (ky * ks + kx) * 24;
                                __m256 r = _mm256_broadcast_ss(px + 0);
                                __m256 g = _mm256_broadcast_ss(px + 1);
                                __m256 b = _mm256_broadcast_ss(px + 2);
                                a0 = _mm256_fmadd_ps(r, _mm256_loadu_ps(wp0 + 0), a0);
                                a1 = _mm256_fmadd_ps(r, _mm256_loadu_ps(wp1 + 0), a1);
                                a0 = _mm256_fmadd_ps(g, _mm256_loadu_ps(wp0 + 8), a0);
                                a1 = _mm256_fmadd_ps(g, _mm256_loadu_ps(wp1 + 8), a1);
                                a0 = _mm256_fmadd_ps(b, _mm256_loadu_ps(wp0 + 16), a0);
                                a1 = _mm256_fmadd_ps(b, _mm256_loadu_ps(wp1 + 16), a1);
                            }
                        }
                        store_16(x, ob, a0, a1, ch_mask);
                    };

                    int32_t ox = 0;
                    for (; ox < ox_lo && ox < out_w; ++ox) do_px(ox);
                    for (; ox + 4 <= ox_hi; ox += 4) {
                        __m256 a00 = bv0, a01 = bv0, a02 = bv0, a03 = bv0;
                        __m256 a10 = bv1, a11 = bv1, a12 = bv1, a13 = bv1;
                        const int32_t ix0 = ox * stride - pad;
                        for (int32_t ky = 0; ky < ks; ++ky) {
                            const float* rptr = row_base + static_cast<size_t>(ky) * row_floats;
                            for (int32_t kx = 0; kx < ks; ++kx) {
                                const float* p0 = rptr + static_cast<size_t>(ix0 + kx) * 3;
                                const float* p1 = p0 + x_step;
                                const float* p2 = p1 + x_step;
                                const float* p3 = p2 + x_step;
                                const float* wp0 = wb0 + (ky * ks + kx) * 24;
                                const float* wp1 = wb1 + (ky * ks + kx) * 24;
                                for (int32_t c = 0; c < 3; ++c) {
                                    __m256 w0 = _mm256_loadu_ps(wp0 + c * 8);
                                    __m256 w1 = _mm256_loadu_ps(wp1 + c * 8);
                                    __m256 x0 = _mm256_broadcast_ss(p0 + c);
                                    a00 = _mm256_fmadd_ps(x0, w0, a00); a10 = _mm256_fmadd_ps(x0, w1, a10);
                                    __m256 x1 = _mm256_broadcast_ss(p1 + c);
                                    a01 = _mm256_fmadd_ps(x1, w0, a01); a11 = _mm256_fmadd_ps(x1, w1, a11);
                                    __m256 x2 = _mm256_broadcast_ss(p2 + c);
                                    a02 = _mm256_fmadd_ps(x2, w0, a02); a12 = _mm256_fmadd_ps(x2, w1, a12);
                                    __m256 x3 = _mm256_broadcast_ss(p3 + c);
                                    a03 = _mm256_fmadd_ps(x3, w0, a03); a13 = _mm256_fmadd_ps(x3, w1, a13);
                                }
                            }
                        }
                        store_16(ox + 0, ob, a00, a10, ch_mask);
                        store_16(ox + 1, ob, a01, a11, ch_mask);
                        store_16(ox + 2, ob, a02, a12, ch_mask);
                        store_16(ox + 3, ob, a03, a13, ch_mask);
                    }
                    for (; ox < out_w; ++ox) do_px(ox);
                }
                for (; ob < oc_blocks; ++ob) {
                    const float* wb_base = w_p + static_cast<size_t>(ob) * kk * 24;
                    const __m256 bv = _mm256_loadu_ps(b_p + ob * 8);
                    for (int32_t ox = 0; ox < out_w; ++ox) {
                        const int32_t ix0 = ox * stride - pad;
                        __m256 acc = bv;
                        for (int32_t ky = 0; ky < ks; ++ky) {
                            const float* rptr = row_base + static_cast<size_t>(ky) * row_floats;
                            for (int32_t kx = 0; kx < ks; ++kx) {
                                int32_t ix = ix0 + kx;
                                if (static_cast<uint32_t>(ix) >= static_cast<uint32_t>(dst_w)) continue;
                                const float* wp = wb_base + (ky * ks + kx) * 24;
                                const float* px = rptr + ix * 3;
                                acc = _mm256_fmadd_ps(_mm256_broadcast_ss(px + 0), _mm256_loadu_ps(wp + 0), acc);
                                acc = _mm256_fmadd_ps(_mm256_broadcast_ss(px + 1), _mm256_loadu_ps(wp + 8), acc);
                                acc = _mm256_fmadd_ps(_mm256_broadcast_ss(px + 2), _mm256_loadu_ps(wp + 16), acc);
                            }
                        }
                        if (op.relu) acc = _mm256_max_ps(acc, vzero);
                        if (out_u8) {
                            alignas(32) float tmp[8];
                            _mm256_store_ps(tmp, acc);
                            uint8_t* dst = out_b + ox * out_c_pad + ob * 8;
                            for (int32_t l = 0; l < 8; ++l) {
                                dst[l] = (ob * 8 + l < out_ch) ? quant_u8(tmp[l], inv_out_s) : 0u;
                            }
                        } else {
                            _mm256_storeu_ps(out_f + ox * out_c_pad + ob * 8, acc);
                        }
                    }
                }
#else
                for (int32_t ox = 0; ox < out_w; ++ox) {
                    const int32_t ix0 = ox * stride - pad;
                    for (int32_t ob = 0; ob < oc_blocks; ++ob) {
                        const float* wb_base = w_p + static_cast<size_t>(ob) * kk * 24;
#if defined(__ARM_NEON) || defined(__aarch64__)
                        float32x4_t acc0 = vld1q_f32(b_p + ob * 8);
                        float32x4_t acc1 = vld1q_f32(b_p + ob * 8 + 4);
                        for (int32_t ky = 0; ky < ks; ++ky) {
                            const float* rptr = row_base + static_cast<size_t>(ky) * row_floats;
                            for (int32_t kx = 0; kx < ks; ++kx) {
                                int32_t ix = ix0 + kx;
                                if (static_cast<uint32_t>(ix) >= static_cast<uint32_t>(dst_w)) continue;
                                const float* wp = wb_base + (ky * ks + kx) * 24;
                                const float* px = rptr + ix * 3;
                                acc0 = vfmaq_n_f32(acc0, vld1q_f32(wp + 0), px[0]);
                                acc1 = vfmaq_n_f32(acc1, vld1q_f32(wp + 4), px[0]);
                                acc0 = vfmaq_n_f32(acc0, vld1q_f32(wp + 8), px[1]);
                                acc1 = vfmaq_n_f32(acc1, vld1q_f32(wp + 12), px[1]);
                                acc0 = vfmaq_n_f32(acc0, vld1q_f32(wp + 16), px[2]);
                                acc1 = vfmaq_n_f32(acc1, vld1q_f32(wp + 20), px[2]);
                            }
                        }
                        if (op.relu) {
                            float32x4_t z = vdupq_n_f32(0.0f);
                            acc0 = vmaxq_f32(acc0, z);
                            acc1 = vmaxq_f32(acc1, z);
                        }
                        if (out_u8) {
                            float tmp[8];
                            vst1q_f32(tmp, acc0);
                            vst1q_f32(tmp + 4, acc1);
                            uint8_t* dst = out_b + ox * out_c_pad + ob * 8;
                            for (int32_t l = 0; l < 8; ++l) {
                                dst[l] = (ob * 8 + l < out_ch) ? quant_u8(tmp[l], inv_out_s) : 0u;
                            }
                        } else {
                            vst1q_f32(out_f + ox * out_c_pad + ob * 8, acc0);
                            vst1q_f32(out_f + ox * out_c_pad + ob * 8 + 4, acc1);
                        }
#else
                        float acc[8];
                        for (int32_t l = 0; l < 8; ++l) acc[l] = b_p[ob * 8 + l];
                        for (int32_t ky = 0; ky < ks; ++ky) {
                            const float* rptr = row_base + static_cast<size_t>(ky) * row_floats;
                            for (int32_t kx = 0; kx < ks; ++kx) {
                                int32_t ix = ix0 + kx;
                                if (static_cast<uint32_t>(ix) >= static_cast<uint32_t>(dst_w)) continue;
                                const float* wp = wb_base + (ky * ks + kx) * 24;
                                const float* px = rptr + ix * 3;
                                for (int32_t l = 0; l < 8; ++l) {
                                    acc[l] += px[0] * wp[l] + px[1] * wp[8 + l] + px[2] * wp[16 + l];
                                }
                            }
                        }
                        for (int32_t l = 0; l < 8; ++l) {
                            if (op.relu && acc[l] < 0.0f) acc[l] = 0.0f;
                            if (out_u8) {
                                out_b[ox * out_c_pad + ob * 8 + l] =
                                    (ob * 8 + l < out_ch) ? quant_u8(acc[l], inv_out_s) : 0u;
                            } else {
                                out_f[ox * out_c_pad + ob * 8 + l] = acc[l];
                            }
                        }
#endif
                    }
                }
#endif
            }
        }
    });
}

static void run_nchw_stem(const LaminarCpuOp& op, bool out_u8, const HybridTaskCtx& ctx, bool use_ecores) {
    const int32_t in_h = op.in_h;
    const int32_t in_w = op.in_w;
    const int32_t out_ch = op.out_ch;
    const int32_t out_h = op.out_h;
    const int32_t out_w = op.out_w;
    const int32_t ks = op.kernel_size;
    const int32_t stride = op.stride;
    const int32_t pad = op.pad;
    const int32_t oc_blocks = (out_ch + 7) / 8;
    const int32_t out_c_pad = pad_up(out_ch, 8);
    const int32_t plane = in_h * in_w;
    const int32_t kk = ks * ks;
    const float inv_out_s = op.scale0;

    const float* __restrict__ in_f = reinterpret_cast<const float*>(op.in_ptr);
    const float* __restrict__ w_p = reinterpret_cast<const float*>(op.w_ptr);
    const float* __restrict__ b_p = op.b_ptr;

    parallel_for_hybrid(ctx, out_h, 2, ctx.n_pcores * 2, use_ecores, [&](int32_t y_lo, int32_t y_hi) {
        for (int32_t oy = y_lo; oy < y_hi; ++oy) {
            float* __restrict__ out_f = reinterpret_cast<float*>(op.out_ptr) + static_cast<size_t>(oy) * out_w * out_c_pad;
            uint8_t* __restrict__ out_b = op.out_ptr + static_cast<size_t>(oy) * out_w * out_c_pad;
            for (int32_t ox = 0; ox < out_w; ++ox) {
                const int32_t ix0 = ox * stride - pad;
                for (int32_t ob = 0; ob < oc_blocks; ++ob) {
                    const float* wb_base = w_p + static_cast<size_t>(ob) * kk * 24;
                    float acc[8];
                    for (int32_t l = 0; l < 8; ++l) acc[l] = b_p[ob * 8 + l];
                    for (int32_t ky = 0; ky < ks; ++ky) {
                        int32_t iy = oy * stride + ky - pad;
                        if (static_cast<uint32_t>(iy) >= static_cast<uint32_t>(in_h)) continue;
                        int32_t row = iy * in_w;
                        for (int32_t kx = 0; kx < ks; ++kx) {
                            int32_t ix = ix0 + kx;
                            if (static_cast<uint32_t>(ix) >= static_cast<uint32_t>(in_w)) continue;
                            const float* wp = wb_base + (ky * ks + kx) * 24;
                            float r = in_f[row + ix];
                            float g = in_f[plane + row + ix];
                            float b = in_f[2 * plane + row + ix];
                            for (int32_t l = 0; l < 8; ++l) {
                                acc[l] += r * wp[l] + g * wp[8 + l] + b * wp[16 + l];
                            }
                        }
                    }
                    for (int32_t l = 0; l < 8; ++l) {
                        if (op.relu && acc[l] < 0.0f) acc[l] = 0.0f;
                        if (out_u8) {
                            out_b[ox * out_c_pad + ob * 8 + l] =
                                (ob * 8 + l < out_ch) ? quant_u8(acc[l], inv_out_s) : 0u;
                        } else {
                            out_f[ox * out_c_pad + ob * 8 + l] = acc[l];
                        }
                    }
                }
            }
        }
    });
}

// ============================================================================
// 2. Declarative `.lam`-Lowered Blocked FP32 Conv2D + Portable Fallback
// ============================================================================

static void run_conv2d_fp32(const LaminarCpuOp& op, const HybridTaskCtx& ctx, bool use_ecores) {
    if ((op.in_ch & 7) == 0 && (op.out_ch & 7) == 0) {
        const bool is_k1s1 = (op.kernel_size == 1 && op.stride == 1 && op.pad == 0);
        const bool is_k3s1 = (op.kernel_size == 3 && op.stride == 1 && op.pad == 1);
        const bool is_k3s2 = (op.kernel_size == 3 && op.stride == 2 && op.pad == 1);
        if ((is_k1s1 || is_k3s1 || is_k3s2) && (op.batch == 1 || ctx.batch_idx >= 0 || is_k1s1)) {
            const int32_t bi = (ctx.batch_idx >= 0) ? ctx.batch_idx : 0;
            const int32_t eff_in_h = (ctx.batch_idx >= 0) ? op.in_h : (is_k1s1 ? op.batch * op.in_h : op.in_h);
            const int32_t eff_out_h = (ctx.batch_idx >= 0) ? op.out_h : (is_k1s1 ? op.batch * op.out_h : op.out_h);
            const size_t in_off = static_cast<size_t>(bi) * static_cast<size_t>(op.in_h) * static_cast<size_t>(op.in_w) * static_cast<size_t>(op.in_ch);
            const size_t out_off = static_cast<size_t>(bi) * static_cast<size_t>(op.out_h) * static_cast<size_t>(op.out_w) * static_cast<size_t>(op.out_ch);
            const float* in_p = reinterpret_cast<const float*>(op.in_ptr) + in_off;
            const float* w_p = reinterpret_cast<const float*>(op.w_ptr);
            float* out_p = reinterpret_cast<float*>(op.out_ptr) + out_off;
            const float* res_p = op.has_residual ? (reinterpret_cast<const float*>(op.res_ptr) + out_off) : nullptr;
            if (is_k1s1) {
                if (op.has_residual) {
                    if (op.relu) laminar_vision_fp32_k1s1_res_relu(in_p, w_p, out_p, op.b_ptr, res_p, eff_in_h, op.in_w, op.in_ch, op.out_ch, eff_out_h, op.out_w);
                    else         laminar_vision_fp32_k1s1_res_lin(in_p, w_p, out_p, op.b_ptr, res_p, eff_in_h, op.in_w, op.in_ch, op.out_ch, eff_out_h, op.out_w);
                } else {
                    if (op.relu) laminar_vision_fp32_k1s1_nores_relu(in_p, w_p, out_p, op.b_ptr, eff_in_h, op.in_w, op.in_ch, op.out_ch, eff_out_h, op.out_w);
                    else         laminar_vision_fp32_k1s1_nores_lin(in_p, w_p, out_p, op.b_ptr, eff_in_h, op.in_w, op.in_ch, op.out_ch, eff_out_h, op.out_w);
                }
            } else if (is_k3s1) {
                if (op.has_residual) {
                    if (op.relu) laminar_vision_fp32_k3s1_res_relu(in_p, w_p, out_p, op.b_ptr, res_p, eff_in_h, op.in_w, op.in_ch, op.out_ch, eff_out_h, op.out_w);
                    else         laminar_vision_fp32_k3s1_res_lin(in_p, w_p, out_p, op.b_ptr, res_p, eff_in_h, op.in_w, op.in_ch, op.out_ch, eff_out_h, op.out_w);
                } else {
                    if (op.relu) laminar_vision_fp32_k3s1_nores_relu(in_p, w_p, out_p, op.b_ptr, eff_in_h, op.in_w, op.in_ch, op.out_ch, eff_out_h, op.out_w);
                    else         laminar_vision_fp32_k3s1_nores_lin(in_p, w_p, out_p, op.b_ptr, eff_in_h, op.in_w, op.in_ch, op.out_ch, eff_out_h, op.out_w);
                }
            } else {
                if (op.has_residual) {
                    if (op.relu) laminar_vision_fp32_k3s2_res_relu(in_p, w_p, out_p, op.b_ptr, res_p, eff_in_h, op.in_w, op.in_ch, op.out_ch, eff_out_h, op.out_w);
                    else         laminar_vision_fp32_k3s2_res_lin(in_p, w_p, out_p, op.b_ptr, res_p, eff_in_h, op.in_w, op.in_ch, op.out_ch, eff_out_h, op.out_w);
                } else {
                    if (op.relu) laminar_vision_fp32_k3s2_nores_relu(in_p, w_p, out_p, op.b_ptr, eff_in_h, op.in_w, op.in_ch, op.out_ch, eff_out_h, op.out_w);
                    else         laminar_vision_fp32_k3s2_nores_lin(in_p, w_p, out_p, op.b_ptr, eff_in_h, op.in_w, op.in_ch, op.out_ch, eff_out_h, op.out_w);
                }
            }
            return;
        }
    }
    const int32_t batch = op.batch;
    const int32_t in_ch = op.in_ch;
    const int32_t out_ch = op.out_ch;
    const int32_t in_h = op.in_h;
    const int32_t in_w = op.in_w;
    const int32_t out_h = op.out_h;
    const int32_t out_w = op.out_w;
    const int32_t ks = op.kernel_size;
    const int32_t stride = op.stride;
    const int32_t pad = op.pad;
    const int32_t in_c_pad = pad_up(in_ch, 8);
    const int32_t out_c_pad = pad_up(out_ch, 8);
    const int32_t oc_blocks = (out_ch + 7) / 8;
    const int32_t kk = ks * ks;
    const size_t w_ob_stride = static_cast<size_t>(kk) * in_ch * 8;

    const float* __restrict__ in_all = reinterpret_cast<const float*>(op.in_ptr);
    const float* __restrict__ res_all = op.has_residual ? reinterpret_cast<const float*>(op.res_ptr) : nullptr;
    const float* __restrict__ w_p = reinterpret_cast<const float*>(op.w_ptr);
    const float* __restrict__ b_p = op.b_ptr;
    float* __restrict__ out_all = reinterpret_cast<float*>(op.out_ptr);

    auto run_row = [&](int32_t bi, int32_t oy) {
        const float* __restrict__ in_b = in_all + static_cast<size_t>(bi) * in_h * in_w * in_c_pad;
        float* __restrict__ out_row = out_all + (static_cast<size_t>(bi) * out_h + oy) * out_w * out_c_pad;
        const float* __restrict__ res_row = res_all ? (res_all + (static_cast<size_t>(bi) * out_h + oy) * out_w * out_c_pad) : nullptr;

        int32_t ob = 0;
#if defined(__ARM_NEON) || defined(__aarch64__)
        const float32x4_t vzero = vdupq_n_f32(0.0f);
        for (; ob < oc_blocks; ++ob) {
            const float* wb0 = w_p + static_cast<size_t>(ob) * w_ob_stride;
            const float32x4_t bv0 = vld1q_f32(b_p + ob * 8);
            const float32x4_t bv1 = vld1q_f32(b_p + ob * 8 + 4);
            const int32_t ox_lo = (pad + stride - 1) / stride;
            const int32_t ox_hi = std::min(out_w, (in_w + pad - ks) / stride + 1);

            auto do_px = [&](int32_t x) {
                float32x4_t a0 = bv0, a1 = bv1;
                const int32_t ix0 = x * stride - pad;
                for (int32_t ky = 0; ky < ks; ++ky) {
                    int32_t iy = oy * stride + ky - pad;
                    if (static_cast<uint32_t>(iy) >= static_cast<uint32_t>(in_h)) continue;
                    const float* in_row = in_b + static_cast<size_t>(iy) * in_w * in_c_pad;
                    for (int32_t kx = 0; kx < ks; ++kx) {
                        int32_t ix = ix0 + kx;
                        if (static_cast<uint32_t>(ix) >= static_cast<uint32_t>(in_w)) continue;
                        const float* px = in_row + static_cast<size_t>(ix) * in_c_pad;
                        const float* wp = wb0 + static_cast<size_t>(ky * ks + kx) * in_ch * 8;
                        for (int32_t ic = 0; ic < in_ch; ++ic) {
                            float xv = px[ic];
                            a0 = vfmaq_n_f32(a0, vld1q_f32(wp + ic * 8), xv);
                            a1 = vfmaq_n_f32(a1, vld1q_f32(wp + ic * 8 + 4), xv);
                        }
                    }
                }
                const size_t off0 = static_cast<size_t>(x) * out_c_pad + ob * 8;
                if (res_row) {
                    a0 = vaddq_f32(a0, vld1q_f32(res_row + off0));
                    a1 = vaddq_f32(a1, vld1q_f32(res_row + off0 + 4));
                }
                if (op.relu) {
                    a0 = vmaxq_f32(a0, vzero);
                    a1 = vmaxq_f32(a1, vzero);
                }
                vst1q_f32(out_row + off0, a0);
                vst1q_f32(out_row + off0 + 4, a1);
            };

            int32_t ox = 0;
            for (; ox < ox_lo && ox < out_w; ++ox) do_px(ox);
            for (; ox + 4 <= ox_hi; ox += 4) {
                float32x4_t a00 = bv0, a10 = bv1, a01 = bv0, a11 = bv1;
                float32x4_t a02 = bv0, a12 = bv1, a03 = bv0, a13 = bv1;
                const int32_t ix0 = ox * stride - pad;
                const size_t x_step = static_cast<size_t>(stride) * in_c_pad;
                for (int32_t ky = 0; ky < ks; ++ky) {
                    int32_t iy = oy * stride + ky - pad;
                    if (static_cast<uint32_t>(iy) >= static_cast<uint32_t>(in_h)) continue;
                    const float* in_row = in_b + static_cast<size_t>(iy) * in_w * in_c_pad;
                    for (int32_t kx = 0; kx < ks; ++kx) {
                        const float* p0 = in_row + static_cast<size_t>(ix0 + kx) * in_c_pad;
                        const float* p1 = p0 + x_step;
                        const float* p2 = p1 + x_step;
                        const float* p3 = p2 + x_step;
                        const float* wp = wb0 + static_cast<size_t>(ky * ks + kx) * in_ch * 8;
                        for (int32_t ic = 0; ic < in_ch; ++ic) {
                            float32x4_t w0 = vld1q_f32(wp + ic * 8);
                            float32x4_t w1 = vld1q_f32(wp + ic * 8 + 4);
                            a00 = vfmaq_n_f32(a00, w0, p0[ic]);
                            a10 = vfmaq_n_f32(a10, w1, p0[ic]);
                            a01 = vfmaq_n_f32(a01, w0, p1[ic]);
                            a11 = vfmaq_n_f32(a11, w1, p1[ic]);
                            a02 = vfmaq_n_f32(a02, w0, p2[ic]);
                            a12 = vfmaq_n_f32(a12, w1, p2[ic]);
                            a03 = vfmaq_n_f32(a03, w0, p3[ic]);
                            a13 = vfmaq_n_f32(a13, w1, p3[ic]);
                        }
                    }
                }
                float32x4_t v0[4] = {a00, a01, a02, a03};
                float32x4_t v1[4] = {a10, a11, a12, a13};
                for (int32_t p = 0; p < 4; ++p) {
                    const size_t off0 = static_cast<size_t>(ox + p) * out_c_pad + ob * 8;
                    if (res_row) {
                        v0[p] = vaddq_f32(v0[p], vld1q_f32(res_row + off0));
                        v1[p] = vaddq_f32(v1[p], vld1q_f32(res_row + off0 + 4));
                    }
                    if (op.relu) {
                        v0[p] = vmaxq_f32(v0[p], vzero);
                        v1[p] = vmaxq_f32(v1[p], vzero);
                    }
                    vst1q_f32(out_row + off0, v0[p]);
                    vst1q_f32(out_row + off0 + 4, v1[p]);
                }
            }
            for (; ox < out_w; ++ox) do_px(ox);
        }
#else
        for (; ob < oc_blocks; ++ob) {
            const float* wb0 = w_p + static_cast<size_t>(ob) * w_ob_stride;
            for (int32_t ox = 0; ox < out_w; ++ox) {
                float acc[8];
                for (int32_t l = 0; l < 8; ++l) acc[l] = b_p[ob * 8 + l];
                const int32_t ix0 = ox * stride - pad;
                for (int32_t ky = 0; ky < ks; ++ky) {
                    int32_t iy = oy * stride + ky - pad;
                    if (static_cast<uint32_t>(iy) >= static_cast<uint32_t>(in_h)) continue;
                    const float* in_row = in_b + static_cast<size_t>(iy) * in_w * in_c_pad;
                    for (int32_t kx = 0; kx < ks; ++kx) {
                        int32_t ix = ix0 + kx;
                        if (static_cast<uint32_t>(ix) >= static_cast<uint32_t>(in_w)) continue;
                        const float* px = in_row + static_cast<size_t>(ix) * in_c_pad;
                        const float* wp = wb0 + static_cast<size_t>(ky * ks + kx) * in_ch * 8;
                        for (int32_t ic = 0; ic < in_ch; ++ic) {
                            float xv = px[ic];
                            for (int32_t l = 0; l < 8; ++l) acc[l] += xv * wp[ic * 8 + l];
                        }
                    }
                }
                const size_t off0 = static_cast<size_t>(ox) * out_c_pad + ob * 8;
                for (int32_t l = 0; l < 8; ++l) {
                    if (res_row) acc[l] += res_row[off0 + l];
                    if (op.relu && acc[l] < 0.0f) acc[l] = 0.0f;
                    out_row[off0 + l] = acc[l];
                }
            }
        }
#endif
    };

    if (ctx.batch_idx >= 0) {
        for (int32_t oy = 0; oy < out_h; ++oy) run_row(ctx.batch_idx, oy);
        return;
    }
    const int32_t total_rows = batch * out_h;
    parallel_for_hybrid(ctx, total_rows, 2, ctx.n_pcores * 2, use_ecores, [&](int32_t r_lo, int32_t r_hi) {
        for (int32_t br = r_lo; br < r_hi; ++br) {
            const int32_t bi = br / out_h;
            const int32_t oy = br - bi * out_h;
            run_row(bi, oy);
        }
    });
}

// ============================================================================
// 3. Declarative `.lam`-Lowered AVX-VNNI INT8 Conv2D + Portable Scalar Fallback
//    - Common `(ks, stride, pad) in {(1,1,0), (3,1,1), (3,2,1)}` with `C % 8 == 0`
//      dispatch directly into `lower_cpu.rs`-emitted `contract conv2d` kernels
//      (zero-spill `16x6` + `8x12` exact-tail AVX-VNNI / NEON, sharing `HybridPool`).
// ============================================================================

static void run_conv2d_vnni_u8(const LaminarCpuOp& op, const HybridTaskCtx& ctx, bool use_ecores) {
    if ((op.in_ch & 7) == 0 && (op.out_ch & 7) == 0 && op.batch == 1) {
        const bool is_k1s1 = (op.kernel_size == 1 && op.stride == 1 && op.pad == 0);
        const bool is_k3s1 = (op.kernel_size == 3 && op.stride == 1 && op.pad == 1);
        const bool is_k3s2 = (op.kernel_size == 3 && op.stride == 2 && op.pad == 1);
        if (is_k1s1 || is_k3s1 || is_k3s2) {
            const auto* w_i8 = reinterpret_cast<const int8_t*>(op.w_ptr);
            if (is_k1s1) {
                if (op.has_residual) {
                    laminar_vision_vnni_u8_k1s1_res(
                        op.in_ptr, w_i8, op.out_ptr, op.scale_ptr, op.b_ptr, op.res_ptr, op.scale0, op.scale1,
                        op.in_h, op.in_w, op.in_ch, op.out_ch, op.out_h, op.out_w);
                } else {
                    laminar_vision_vnni_u8_k1s1_nores(
                        op.in_ptr, w_i8, op.out_ptr, op.scale_ptr, op.b_ptr, op.scale0,
                        op.in_h, op.in_w, op.in_ch, op.out_ch, op.out_h, op.out_w);
                }
            } else if (is_k3s1) {
                if (op.has_residual) {
                    laminar_vision_vnni_u8_k3s1_res(
                        op.in_ptr, w_i8, op.out_ptr, op.scale_ptr, op.b_ptr, op.res_ptr, op.scale0, op.scale1,
                        op.in_h, op.in_w, op.in_ch, op.out_ch, op.out_h, op.out_w);
                } else {
                    laminar_vision_vnni_u8_k3s1_nores(
                        op.in_ptr, w_i8, op.out_ptr, op.scale_ptr, op.b_ptr, op.scale0,
                        op.in_h, op.in_w, op.in_ch, op.out_ch, op.out_h, op.out_w);
                }
            } else {
                if (op.has_residual) {
                    laminar_vision_vnni_u8_k3s2_res(
                        op.in_ptr, w_i8, op.out_ptr, op.scale_ptr, op.b_ptr, op.res_ptr, op.scale0, op.scale1,
                        op.in_h, op.in_w, op.in_ch, op.out_ch, op.out_h, op.out_w);
                } else {
                    laminar_vision_vnni_u8_k3s2_nores(
                        op.in_ptr, w_i8, op.out_ptr, op.scale_ptr, op.b_ptr, op.scale0,
                        op.in_h, op.in_w, op.in_ch, op.out_ch, op.out_h, op.out_w);
                }
            }
            return;
        }
    }
    const int32_t in_ch = op.in_ch;
    const int32_t out_ch = op.out_ch;
    const int32_t in_h = op.in_h;
    const int32_t in_w = op.in_w;
    const int32_t out_h = op.out_h;
    const int32_t out_w = op.out_w;
    const int32_t ks = op.kernel_size;
    const int32_t stride = op.stride;
    const int32_t pad = op.pad;
    const int32_t in_c_pad = pad_up(in_ch, 8);
    const int32_t out_c_pad = pad_up(out_ch, 8);
    const int32_t oc16 = (out_ch + 15) / 16;
    const int32_t ic4_rt = (in_ch + 3) / 4;
    const int32_t kk = ks * ks;
    const size_t w_ob_stride = static_cast<size_t>(kk) * ic4_rt * 64;

    const uint8_t* __restrict__ in_all = op.in_ptr;
    const uint8_t* __restrict__ res_all = op.has_residual ? op.res_ptr : nullptr;
    const int8_t* __restrict__ w_all = reinterpret_cast<const int8_t*>(op.w_ptr);
    const float* __restrict__ b_all = op.b_ptr;
    const float* __restrict__ sc_all = op.scale_ptr;
    uint8_t* __restrict__ out_all = op.out_ptr;
    const float inv_out_s = op.scale0;
    const float res_s = op.scale1;

    parallel_for_hybrid(ctx, out_h, 2, ctx.n_pcores * 2, use_ecores, [&](int32_t y_lo, int32_t y_hi) {
        for (int32_t oy = y_lo; oy < y_hi; ++oy) {
            uint8_t* __restrict__ out_row = out_all + static_cast<size_t>(oy) * out_w * out_c_pad;
            const uint8_t* __restrict__ res_row = res_all ? (res_all + static_cast<size_t>(oy) * out_w * out_c_pad) : nullptr;
            for (int32_t ob = 0; ob < oc16; ++ob) {
                const int8_t* wb = w_all + static_cast<size_t>(ob) * w_ob_stride;
                const int32_t lim = std::min(16, out_c_pad - ob * 16);
                for (int32_t ox = 0; ox < out_w; ++ox) {
                    int32_t acc[16] = {};
                    const int32_t ix0 = ox * stride - pad;
                    for (int32_t ky = 0; ky < ks; ++ky) {
                        int32_t iy = oy * stride + ky - pad;
                        if (static_cast<uint32_t>(iy) >= static_cast<uint32_t>(in_h)) continue;
                        const uint8_t* in_row = in_all + static_cast<size_t>(iy) * in_w * in_c_pad;
                        for (int32_t kx = 0; kx < ks; ++kx) {
                            int32_t ix = ix0 + kx;
                            if (static_cast<uint32_t>(ix) >= static_cast<uint32_t>(in_w)) continue;
                            const uint8_t* px = in_row + static_cast<size_t>(ix) * in_c_pad;
                            const int8_t* wp = wb + static_cast<size_t>(ky * ks + kx) * ic4_rt * 64;
                            for (int32_t ig = 0; ig < ic4_rt; ++ig) {
                                const uint8_t x0 = px[ig * 4 + 0];
                                const uint8_t x1 = px[ig * 4 + 1];
                                const uint8_t x2 = px[ig * 4 + 2];
                                const uint8_t x3 = px[ig * 4 + 3];
                                const int8_t* wbase = wp + ig * 64;
                                for (int32_t half = 0; half < 2; ++half) {
                                    const int8_t* wh = wbase + half * 32;
                                    for (int32_t ol = 0; ol < 8; ++ol) {
                                        acc[half * 8 + ol] +=
                                            static_cast<int32_t>(x0) * static_cast<int32_t>(wh[ol * 4 + 0]) +
                                            static_cast<int32_t>(x1) * static_cast<int32_t>(wh[ol * 4 + 1]) +
                                            static_cast<int32_t>(x2) * static_cast<int32_t>(wh[ol * 4 + 2]) +
                                            static_cast<int32_t>(x3) * static_cast<int32_t>(wh[ol * 4 + 3]);
                                    }
                                }
                            }
                        }
                    }
                    const size_t off = static_cast<size_t>(ox) * out_c_pad + ob * 16;
                    for (int32_t l = 0; l < lim; ++l) {
                        if (ob * 16 + l >= out_ch) {
                            out_row[off + l] = 0u;
                            continue;
                        }
                        float f = static_cast<float>(acc[l]) * sc_all[ob * 16 + l] + b_all[ob * 16 + l];
                        if (res_row) f += static_cast<float>(res_row[off + l]) * res_s;
                        if (op.relu && f < 0.0f) f = 0.0f;
                        out_row[off + l] = quant_u8(f, inv_out_s);
                    }
                }
            }
        }
    });
}

// ============================================================================
// 4. Declarative `.lam`-Lowered Bilinear 2x Upsample + Lateral Add (FP32 & u8)
// ============================================================================

static void run_upsample_add_fp32(const LaminarCpuOp& op, const HybridTaskCtx& ctx, bool /*use_ecores*/) {
    const int32_t c_pad = pad_up(op.in_ch, 8);
    const float* low_all = reinterpret_cast<const float*>(op.in_ptr);
    const float* lat_all = reinterpret_cast<const float*>(op.res_ptr);
    float* out_all = reinterpret_cast<float*>(op.out_ptr);
    if (ctx.batch_idx >= 0) {
        const size_t b = static_cast<size_t>(ctx.batch_idx);
        const size_t in_off = b * static_cast<size_t>(op.in_h) * static_cast<size_t>(op.in_w) * static_cast<size_t>(c_pad);
        const size_t out_off = b * static_cast<size_t>(op.out_h) * static_cast<size_t>(op.out_w) * static_cast<size_t>(c_pad);
        laminar_vision_upsample_add_fp32(
            low_all + in_off, lat_all + out_off, out_all + out_off,
            op.out_h, op.in_h, op.in_w, op.out_h, op.out_w, c_pad
        );
        return;
    }
    laminar_vision_upsample_add_fp32(
        low_all, lat_all, out_all,
        op.batch * op.out_h, op.in_h, op.in_w, op.out_h, op.out_w, c_pad
    );
}

static void run_upsample_add_u8(const LaminarCpuOp& op, const HybridTaskCtx& /*ctx*/, bool /*use_ecores*/) {
    const int32_t c_pad = pad_up(op.in_ch, 8);
    const int32_t lat_rb = (tl_row_slice.row_lo >= 0) ? tl_row_slice.in_row_base : 0;
    const int32_t out_rb = (tl_row_slice.row_lo >= 0) ? tl_row_slice.out_row_base : 0;
    laminar_vision_upsample_add_u8(
        op.in_ptr, op.res_ptr, op.out_ptr,
        op.in_h, op.in_w, op.out_h, op.out_w, op.in_ch, c_pad,
        lat_rb, out_rb,
        op.scale0 * op.scale2, op.scale1 * op.scale2
    );
}

// ============================================================================
// 5. Declarative `.lam`-Lowered Final 1x1 FP32-Weight Detection Head -> NCHW FP32
// ============================================================================

static void run_head_1x1(const LaminarCpuOp& op, bool in_u8, const HybridTaskCtx& /*ctx*/, bool /*use_ecores*/) {
    const int32_t in_c_pad = pad_up(op.in_ch, 8);
    const int32_t in_rb = (tl_row_slice.row_lo >= 0) ? tl_row_slice.in_row_base : 0;
    const float* w_oihw = reinterpret_cast<const float*>(op.w_ptr);
    float* out_nchw = reinterpret_cast<float*>(op.out_ptr);
    if (in_u8) {
        laminar_vision_head_1x1_u8(
            op.in_ptr, w_oihw, op.b_ptr, out_nchw,
            op.in_h, op.in_w, op.in_ch, in_c_pad, op.out_ch, in_rb, op.scale0
        );
    } else {
        laminar_vision_head_1x1_fp32(
            reinterpret_cast<const float*>(op.in_ptr), w_oihw, op.b_ptr, out_nchw,
            op.in_h, op.in_w, op.in_ch, in_c_pad, op.out_ch, in_rb
        );
    }
}

// ============================================================================
// 6. Batched 2-Frame WarpAffineCrop, Single-Pass 2D DSNT, and v2/v3 Semantic Heads
// ============================================================================

static inline void sample_bgr_rgb(
    const uint8_t* frame, int32_t x, int32_t y, int32_t w, int32_t h, float out[3]
) {
    if (static_cast<uint32_t>(x) >= static_cast<uint32_t>(w) ||
        static_cast<uint32_t>(y) >= static_cast<uint32_t>(h)) {
        out[0] = 0.0f; out[1] = 0.0f; out[2] = 0.0f;
        return;
    }
    constexpr float INV255 = 1.0f / 255.0f;
    const uint8_t* p = frame + (static_cast<size_t>(y) * w + x) * 3;
    out[0] = p[2] * INV255;
    out[1] = p[1] * INV255;
    out[2] = p[0] * INV255;
}

static inline void sample_bilinear_bgr(
    const uint8_t* __restrict__ frame, float sx, float sy, int32_t w, int32_t h, float out[3]
) {
    int32_t ix = static_cast<int32_t>(std::floor(sx));
    int32_t iy = static_cast<int32_t>(std::floor(sy));
    float fx = sx - static_cast<float>(ix);
    float fy = sy - static_cast<float>(iy);
    float ifx = 1.0f - fx, ify = 1.0f - fy;
    if (static_cast<uint32_t>(ix) < static_cast<uint32_t>(w - 1) &&
        static_cast<uint32_t>(iy) < static_cast<uint32_t>(h - 1)) {
        constexpr float INV255 = 1.0f / 255.0f;
        const float w00 = ify * ifx * INV255;
        const float w01 = ify * fx * INV255;
        const float w10 = fy * ifx * INV255;
        const float w11 = fy * fx * INV255;
        const uint8_t* p00 = frame + (static_cast<size_t>(iy) * w + ix) * 3;
        const uint8_t* p10 = p00 + static_cast<size_t>(w) * 3;
        out[0] = w00 * p00[2] + w01 * p00[5] + w10 * p10[2] + w11 * p10[5];
        out[1] = w00 * p00[1] + w01 * p00[4] + w10 * p10[1] + w11 * p10[4];
        out[2] = w00 * p00[0] + w01 * p00[3] + w10 * p10[0] + w11 * p10[3];
        return;
    }
    float c00[3], c01[3], c10[3], c11[3];
    sample_bgr_rgb(frame, ix, iy, w, h, c00);
    sample_bgr_rgb(frame, ix + 1, iy, w, h, c01);
    sample_bgr_rgb(frame, ix, iy + 1, w, h, c10);
    sample_bgr_rgb(frame, ix + 1, iy + 1, w, h, c11);
    float w00 = ify * ifx, w01 = ify * fx, w10 = fy * ifx, w11 = fy * fx;
    for (int c = 0; c < 3; ++c) {
        out[c] = w00 * c00[c] + w01 * c01[c] + w10 * c10[c] + w11 * c11[c];
    }
}

static void run_warp_affine_crop_fp32(const LaminarCpuOp& op, const HybridTaskCtx& ctx, bool use_ecores) {
    const int32_t batch = op.batch;
    const int32_t out_h = op.out_h;
    const int32_t out_w = op.out_w;
    const int32_t src_h = op.extra0;
    const int32_t src_w = op.extra1;
    const uint8_t* frame_t = op.in_ptr;
    const uint8_t* frame_p = op.res_ptr;
    const float* h_inv = reinterpret_cast<const float*>(op.w_ptr);
    float* out_all = reinterpret_cast<float*>(op.out_ptr);

    auto run_row = [&](int32_t k, int32_t oy) {
        const float* h0 = h_inv + k * 18;
        const float* h1 = h0 + 9;
        float* out_row = out_all + (static_cast<size_t>(k) * out_h + oy) * out_w * 8;
        const float v = static_cast<float>(oy);
        const float bx0 = h0[1] * v + h0[2], by0 = h0[4] * v + h0[5], bw0 = h0[7] * v + h0[8];
        const float bx1 = h1[1] * v + h1[2], by1 = h1[4] * v + h1[5], bw1 = h1[7] * v + h1[8];
        for (int32_t ox = 0; ox < out_w; ++ox) {
            const float u = static_cast<float>(ox);
            const float inv_w0 = 1.0f / (h0[6] * u + bw0);
            const float sx0 = (h0[0] * u + bx0) * inv_w0;
            const float sy0 = (h0[3] * u + by0) * inv_w0;
            float rgb_t[3];
            sample_bilinear_bgr(frame_t, sx0, sy0, src_w, src_h, rgb_t);

            const float inv_w1 = 1.0f / (h1[6] * u + bw1);
            const float sx1 = (h1[0] * u + bx1) * inv_w1;
            const float sy1 = (h1[3] * u + by1) * inv_w1;
            float rgb_p[3];
            sample_bilinear_bgr(frame_p, sx1, sy1, src_w, src_h, rgb_p);

            float* dst = out_row + ox * 8;
            dst[0] = rgb_t[0]; dst[1] = rgb_t[1]; dst[2] = rgb_t[2];
            dst[3] = rgb_p[0]; dst[4] = rgb_p[1]; dst[5] = rgb_p[2];
            dst[6] = 0.0f;     dst[7] = 0.0f;
        }
    };

    if (ctx.batch_idx >= 0) {
        for (int32_t oy = 0; oy < out_h; ++oy) run_row(ctx.batch_idx, oy);
        return;
    }
    const int32_t total_rows = batch * out_h;
    parallel_for_hybrid(ctx, total_rows, 4, ctx.n_pcores, use_ecores, [&](int32_t r_lo, int32_t r_hi) {
        for (int32_t br = r_lo; br < r_hi; ++br) {
            const int32_t k = br / out_h;
            const int32_t oy = br - k * out_h;
            run_row(k, oy);
        }
    });
}

static void run_dsnt2d_soft_argmax(const LaminarCpuOp& op, const HybridTaskCtx& ctx, bool /*use_ecores*/) {
    const int32_t num_kp = op.in_ch;
    const int32_t h = op.in_h;
    const int32_t w = op.in_w;
    const int32_t c_pad = pad_up(num_kp, 8);
    const int32_t hw = h * w;
    const float inv_w = 1.0f / static_cast<float>(w);
    const float inv_h = 1.0f / static_cast<float>(h);
    const float* logits = reinterpret_cast<const float*>(op.in_ptr);
    float* corners = reinterpret_cast<float*>(op.out_ptr);
    float* vars = reinterpret_cast<float*>(op.out1_ptr);

    if (ctx.batch_idx >= 0) {
        const size_t b = static_cast<size_t>(ctx.batch_idx);
        laminar_vision_dsnt2d_soft_argmax(
            logits + b * static_cast<size_t>(hw) * static_cast<size_t>(c_pad),
            corners + b * static_cast<size_t>(num_kp) * 2,
            vars + b * static_cast<size_t>(num_kp) * 2,
            num_kp, num_kp, hw, w, c_pad, inv_w, inv_h
        );
        return;
    }
    laminar_vision_dsnt2d_soft_argmax(
        logits, corners, vars, op.batch * num_kp, num_kp, hw, w, c_pad, inv_w, inv_h
    );
}

static void run_gap_gmp_mlp(const LaminarCpuOp& op, const HybridTaskCtx& ctx, bool use_ecores) {
    const int32_t batch = op.batch;
    const int32_t ch = op.in_ch;
    const int32_t c_pad = pad_up(ch, 8);
    const int32_t hw = op.in_h * op.in_w;
    const float inv_hw = 1.0f / static_cast<float>(hw);
    const int32_t hidden = op.extra0;
    const int32_t out_dim = op.extra1;
    const int32_t feat_dim = ch * 2;
    const float* feat_in = reinterpret_cast<const float*>(op.in_ptr);
    const float* w1 = reinterpret_cast<const float*>(op.w_ptr);
    const float* b1 = op.b_ptr;
    const float* w2 = reinterpret_cast<const float*>(op.aux0_ptr);
    const float* b2 = reinterpret_cast<const float*>(op.aux1_ptr);
    float* out_sem = reinterpret_cast<float*>(op.out_ptr);

    auto run_b = [&](int32_t b) {
        alignas(32) float feat_stk[256];
        alignas(32) float hid_stk[256];
        thread_local std::vector<float> feat_heap;
        thread_local std::vector<float> hid_heap;
        float* feat = (feat_dim <= 256) ? feat_stk : (feat_heap.resize(static_cast<size_t>(feat_dim)), feat_heap.data());
        float* hid  = (hidden <= 256) ? hid_stk : (hid_heap.resize(static_cast<size_t>(hidden)), hid_heap.data());
        const float* base = feat_in + static_cast<size_t>(b) * hw * c_pad;
        const HybridTaskCtx* saved = tl_active_graph_ctx;
        const bool saved_use_e = tl_active_graph_use_ecores;
        HybridTaskCtx serial_ctx{ctx.tid, 1, 1, ctx.is_pcore, nullptr, -1};
        tl_active_graph_ctx = &serial_ctx;
        tl_active_graph_use_ecores = false;
        laminar_vision_pool_gap_gmp(base, feat, ch, hw, c_pad, inv_hw);
        laminar_vision_mlp_linear_relu(feat, w1, b1, hid, hidden, feat_dim);
        laminar_vision_mlp_linear(hid, w2, b2, out_sem + static_cast<size_t>(b) * out_dim, out_dim, hidden);
        tl_active_graph_ctx = saved;
        tl_active_graph_use_ecores = saved_use_e;
    };

    if (ctx.batch_idx >= 0) { run_b(ctx.batch_idx); return; }
    parallel_for_hybrid(ctx, batch, 1, ctx.n_pcores, use_ecores, [&](int32_t lo, int32_t hi) {
        for (int32_t b = lo; b < hi; ++b) run_b(b);
    });
}

static void run_masked_pool_mlp(const LaminarCpuOp& op, const HybridTaskCtx& ctx, bool use_ecores) {
    const int32_t batch = op.batch;
    const int32_t s16_ch = op.in_ch;
    const int32_t s16_c_pad = pad_up(s16_ch, 8);
    const int32_t s16_hw = op.in_h * op.in_w;
    const float inv_s16_hw = 1.0f / static_cast<float>(s16_hw);
    const int32_t f8_ch = op.out_ch;
    const int32_t f8_c_pad = pad_up(f8_ch, 8);
    const int32_t f8_h = op.extra2;
    const int32_t f8_w = op.extra3;
    const int32_t f8_hw = f8_h * f8_w;
    const int32_t hidden = op.extra0;
    const int32_t out_dim = op.extra1;
    const int32_t num_kp = (op.out_h > 0) ? op.out_h : 4;
    const int32_t mask_kp = (op.out_w > 0) ? std::min(op.out_w, num_kp) : num_kp;
    const float inv_mask_kp = 1.0f / static_cast<float>(mask_kp);
    const int32_t feat_dim = s16_ch * 2 + f8_ch * 2;

    const float* s16_in = reinterpret_cast<const float*>(op.in_ptr);
    const float* f8_in = reinterpret_cast<const float*>(op.res_ptr);
    const float* corners = op.scale_ptr;
    const float* w1 = reinterpret_cast<const float*>(op.w_ptr);
    const float* b1 = op.b_ptr;
    const float* w2 = reinterpret_cast<const float*>(op.aux0_ptr);
    const float* b2 = reinterpret_cast<const float*>(op.aux1_ptr);
    float* out_sem = reinterpret_cast<float*>(op.out_ptr);

    auto run_b = [&](int32_t b) {
        alignas(32) float mask_stk[256];
        alignas(32) float feat_stk[256];
        alignas(32) float hid_stk[256];
        thread_local std::vector<float> mask_heap, feat_heap, hid_heap;
        float* mask = (f8_hw <= 256) ? mask_stk : (mask_heap.resize(static_cast<size_t>(f8_hw)), mask_heap.data());
        float* feat = (feat_dim <= 256) ? feat_stk : (feat_heap.resize(static_cast<size_t>(feat_dim)), feat_heap.data());
        float* hid  = (hidden <= 256) ? hid_stk : (hid_heap.resize(static_cast<size_t>(hidden)), hid_heap.data());
        const float* cb = corners + static_cast<size_t>(b) * static_cast<size_t>(num_kp) * 2;
        float sum_x = 0.0f, sum_y = 0.0f;
        float min_x = 3.402823466e+38f, max_x = -3.402823466e+38f;
        float min_y = 3.402823466e+38f, max_y = -3.402823466e+38f;
        for (int32_t kp = 0; kp < mask_kp; ++kp) {
            float kx = cb[kp * 2 + 0];
            float ky = cb[kp * 2 + 1];
            sum_x += kx;
            sum_y += ky;
            if (kx < min_x) min_x = kx;
            if (kx > max_x) max_x = kx;
            if (ky < min_y) min_y = ky;
            if (ky > max_y) max_y = ky;
        }
        float cx = sum_x * inv_mask_kp;
        float cy = sum_y * inv_mask_kp;
        float sx = std::clamp((max_x - min_x) * 0.5f, 0.14f, 0.5f);
        float sy = std::clamp((max_y - min_y) * 0.5f, 0.14f, 0.5f);
        float msum = 0.0f;
        for (int32_t gy = 0; gy < f8_h; ++gy) {
            float dy = ((static_cast<float>(gy) + 0.5f) / static_cast<float>(f8_h) - cy) / sy;
            for (int32_t gx = 0; gx < f8_w; ++gx) {
                float dx = ((static_cast<float>(gx) + 0.5f) / static_cast<float>(f8_w) - cx) / sx;
                float m = std::exp(-0.5f * (dx * dx + dy * dy));
                mask[gy * f8_w + gx] = m;
                msum += m;
            }
        }
        const float inv_msum = 1.0f / std::max(msum, 1e-4f);
        const float* s16_b = s16_in + static_cast<size_t>(b) * s16_hw * s16_c_pad;
        const float* f8_b = f8_in + static_cast<size_t>(b) * f8_hw * f8_c_pad;
        const HybridTaskCtx* saved = tl_active_graph_ctx;
        const bool saved_use_e = tl_active_graph_use_ecores;
        HybridTaskCtx serial_ctx{ctx.tid, 1, 1, ctx.is_pcore, nullptr, -1};
        tl_active_graph_ctx = &serial_ctx;
        tl_active_graph_use_ecores = false;
        laminar_vision_pool_gap_gmp(s16_b, feat, s16_ch, s16_hw, s16_c_pad, inv_s16_hw);
        laminar_vision_masked_pool_f8(f8_b, mask, feat + s16_ch * 2, f8_ch, f8_hw, f8_c_pad, inv_msum);
        laminar_vision_mlp_linear_relu(feat, w1, b1, hid, hidden, feat_dim);
        laminar_vision_mlp_linear(hid, w2, b2, out_sem + static_cast<size_t>(b) * out_dim, out_dim, hidden);
        tl_active_graph_ctx = saved;
        tl_active_graph_use_ecores = saved_use_e;
    };

    if (ctx.batch_idx >= 0) { run_b(ctx.batch_idx); return; }
    parallel_for_hybrid(ctx, batch, 1, ctx.n_pcores, use_ecores, [&](int32_t lo, int32_t hi) {
        for (int32_t b = lo; b < hi; ++b) run_b(b);
    });
}

static void run_coord_attn_fp32(const LaminarCpuOp& op, const HybridTaskCtx& ctx, bool use_ecores) {
    const int32_t batch = op.batch;
    const int32_t ch = op.in_ch;
    const int32_t c_pad = pad_up(ch, 8);
    const int32_t h = op.in_h;
    const int32_t w = op.in_w;
    const int32_t hw = h * w;
    const int32_t mid = op.extra0;
    const float inv_w = 1.0f / static_cast<float>(w);
    const float inv_h = 1.0f / static_cast<float>(h);

    const float* in_all = reinterpret_cast<const float*>(op.in_ptr);
    float* out_all = reinterpret_cast<float*>(op.out_ptr);
    const float* packed = reinterpret_cast<const float*>(op.w_ptr);
    const float* ws = packed;
    const float* bs = ws + static_cast<size_t>(mid) * ch;
    const float* wh = bs + mid;
    const float* bh = wh + static_cast<size_t>(ch) * mid;
    const float* ww = bh + ch;
    const float* bw = ww + static_cast<size_t>(ch) * mid;

    auto run_b = [&](int32_t b) {
        thread_local std::vector<float> xh, xw, yh, yw, gh, gw;
        xh.assign(static_cast<size_t>(ch) * h, 0.0f);
        xw.assign(static_cast<size_t>(ch) * w, 0.0f);
        yh.resize(static_cast<size_t>(mid) * h);
        yw.resize(static_cast<size_t>(mid) * w);
        gh.resize(static_cast<size_t>(ch) * h);
        gw.resize(static_cast<size_t>(ch) * w);

        const float* in_b = in_all + static_cast<size_t>(b) * hw * c_pad;
        float* out_b = out_all + static_cast<size_t>(b) * hw * c_pad;

        for (int32_t y = 0; y < h; ++y) {
            for (int32_t x = 0; x < w; ++x) {
                const float* px = in_b + (static_cast<size_t>(y) * w + x) * c_pad;
                for (int32_t c = 0; c < ch; ++c) {
                    const float v = px[c];
                    xh[static_cast<size_t>(c) * h + y] += v;
                    xw[static_cast<size_t>(c) * w + x] += v;
                }
            }
        }
        for (float& v : xh) v *= inv_w;
        for (float& v : xw) v *= inv_h;

        for (int32_t m = 0; m < mid; ++m) {
            const float* wrow = ws + static_cast<size_t>(m) * ch;
            const float bval = bs[m];
            for (int32_t y = 0; y < h; ++y) {
                float acc = bval;
                for (int32_t c = 0; c < ch; ++c) acc += wrow[c] * xh[static_cast<size_t>(c) * h + y];
                yh[static_cast<size_t>(m) * h + y] = (acc > 0.0f) ? acc : 0.0f;
            }
            for (int32_t x = 0; x < w; ++x) {
                float acc = bval;
                for (int32_t c = 0; c < ch; ++c) acc += wrow[c] * xw[static_cast<size_t>(c) * w + x];
                yw[static_cast<size_t>(m) * w + x] = (acc > 0.0f) ? acc : 0.0f;
            }
        }

        for (int32_t c = 0; c < ch; ++c) {
            const float* wh_row = wh + static_cast<size_t>(c) * mid;
            const float* ww_row = ww + static_cast<size_t>(c) * mid;
            const float bh_val = bh[c];
            const float bw_val = bw[c];
            for (int32_t y = 0; y < h; ++y) {
                float acc = bh_val;
                for (int32_t m = 0; m < mid; ++m) acc += wh_row[m] * yh[static_cast<size_t>(m) * h + y];
                gh[static_cast<size_t>(c) * h + y] = acc;
            }
            for (int32_t x = 0; x < w; ++x) {
                float acc = bw_val;
                for (int32_t m = 0; m < mid; ++m) acc += ww_row[m] * yw[static_cast<size_t>(m) * w + x];
                gw[static_cast<size_t>(c) * w + x] = acc;
            }
        }

        for (int32_t y = 0; y < h; ++y) {
            for (int32_t x = 0; x < w; ++x) {
                const float* in_px = in_b + (static_cast<size_t>(y) * w + x) * c_pad;
                float* out_px = out_b + (static_cast<size_t>(y) * w + x) * c_pad;
                for (int32_t c = 0; c < ch; ++c) {
                    const float gate = 1.0f + 0.5f * std::tanh(
                        gh[static_cast<size_t>(c) * h + y] + gw[static_cast<size_t>(c) * w + x]
                    );
                    out_px[c] = in_px[c] * gate;
                }
                for (int32_t c = ch; c < c_pad; ++c) out_px[c] = 0.0f;
            }
        }
    };

    if (ctx.batch_idx >= 0) { run_b(ctx.batch_idx); return; }
    parallel_for_hybrid(ctx, batch, 1, ctx.n_pcores, use_ecores, [&](int32_t lo, int32_t hi) {
        for (int32_t b = lo; b < hi; ++b) run_b(b);
    });
}

// ============================================================================
// Graph Dispatch & C ABI Exports
// ============================================================================

static void exec_op_dispatch(const LaminarCpuOp& op, const HybridTaskCtx& ctx, bool use_ecores) {
    switch (op.kind) {
        case OP_BGR_LETTERBOX_STEM_FP32:
            run_bgr_letterbox_stem(op, false, ctx, use_ecores);
            break;
        case OP_BGR_LETTERBOX_STEM_U8:
            run_bgr_letterbox_stem(op, true, ctx, use_ecores);
            break;
        case OP_BGR_LETTERBOX_STEM_VNNI_U8:
            run_bgr_letterbox_stem_vnni(op, ctx, use_ecores);
            break;
        case OP_NCHW_STEM_FP32:
            run_nchw_stem(op, false, ctx, use_ecores);
            break;
        case OP_NCHW_STEM_U8:
            run_nchw_stem(op, true, ctx, use_ecores);
            break;
        case OP_CONV2D_FP32:
            run_conv2d_fp32(op, ctx, use_ecores);
            break;
        case OP_CONV2D_VNNI_U8:
            run_conv2d_vnni_u8(op, ctx, use_ecores);
            break;
        case OP_UPSAMPLE_ADD_FP32:
            run_upsample_add_fp32(op, ctx, use_ecores);
            break;
        case OP_UPSAMPLE_ADD_U8:
            run_upsample_add_u8(op, ctx, use_ecores);
            break;
        case OP_HEAD_1X1_FP32:
            run_head_1x1(op, false, ctx, use_ecores);
            break;
        case OP_HEAD_1X1_U8:
            run_head_1x1(op, true, ctx, use_ecores);
            break;
        case OP_WARP_AFFINE_CROP_FP32:
            run_warp_affine_crop_fp32(op, ctx, use_ecores);
            break;
        case OP_DSNT_2D_SOFTMAX:
            run_dsnt2d_soft_argmax(op, ctx, use_ecores);
            break;
        case OP_GAP_GMP_MLP:
            run_gap_gmp_mlp(op, ctx, use_ecores);
            break;
        case OP_MASKED_POOL_MLP:
            run_masked_pool_mlp(op, ctx, use_ecores);
            break;
        case OP_COORD_ATTN_FP32:
            run_coord_attn_fp32(op, ctx, use_ecores);
            break;
        default:
            break;
    }
}

static void exec_op_trampoline(const void* arg) {
    const LaminarCpuOp& op = *static_cast<const LaminarCpuOp*>(arg);
    exec_op_dispatch(op, *tl_active_graph_ctx, tl_active_graph_use_ecores);
}

// ============================================================================
// Vertical oy-Strip Cross-Layer Fusion Engine (L1d/L2 Resident Multi-Op Chains)
// ============================================================================

enum FusedChainKind : int32_t {
    FUSED_STEM_CONV3X3_S2 = 1,       // BgrLetterboxStemVnniU8 -> Conv2dVnniU8 (3x3 s=2)
    FUSED_CONV_TO_1X1 = 2,           // Conv2dVnniU8 -> Conv2dVnniU8 (1x1 s=1, zero halo)
    FUSED_CONV_TO_HEAD_U8 = 3,       // Conv2dVnniU8 -> Head1x1U8 (zero halo)
    FUSED_CONV1X1_UPSAMPLE_U8 = 4,   // Conv2dVnniU8 (1x1) -> UpsampleAddU8 (zero halo)
    FUSED_FPN_4OP_CHAIN = 5,         // Conv1x1 -> UpsampleAddU8 -> Conv3x3 s=1 -> Head1x1U8
};

struct FusedChainDesc {
    FusedChainKind kind;
    const LaminarCpuOp* op0;
    const LaminarCpuOp* op1;
    const LaminarCpuOp* op2;
    const LaminarCpuOp* op3;
};

static bool is_vnni_lam_eligible(const LaminarCpuOp& op) {
    if (op.kind != OP_CONV2D_VNNI_U8 || op.batch != 1) return false;
    if ((op.in_ch & 7) != 0 || (op.out_ch & 7) != 0) return false;
    const bool k1s1 = (op.kernel_size == 1 && op.stride == 1 && op.pad == 0);
    const bool k3s1 = (op.kernel_size == 3 && op.stride == 1 && op.pad == 1);
    const bool k3s2 = (op.kernel_size == 3 && op.stride == 2 && op.pad == 1);
    return k1s1 || k3s1 || k3s2;
}

static bool buf_unused_outside_chain(
    const LaminarCpuOp* ops,
    int32_t num_ops,
    const uint8_t* ptr,
    int32_t chain_end_inclusive
) {
    if (!ptr) return false;
    for (int32_t j = chain_end_inclusive + 1; j < num_ops; ++j) {
        if (ops[j].in_ptr == ptr || ops[j].res_ptr == ptr || ops[j].out_ptr == ptr) {
            return false;
        }
    }
    return true;
}

static void exec_fused_chain_trampoline(const void* arg) {
    const FusedChainDesc& d = *static_cast<const FusedChainDesc*>(arg);
    const HybridTaskCtx& ctx = *tl_active_graph_ctx;
    const bool use_e = tl_active_graph_use_ecores;

    switch (d.kind) {
        case FUSED_STEM_CONV3X3_S2: {
            const LaminarCpuOp& stem = *d.op0;
            const LaminarCpuOp& conv = *d.op1;
            const int32_t out_h = conv.out_h;
            const size_t mid_row_b = static_cast<size_t>(stem.out_w) * static_cast<size_t>(pad_up(stem.out_ch, 8));
            constexpr int32_t kStrip = 4;
            const int32_t n_strips = (out_h + kStrip - 1) / kStrip;
            const int32_t p_chunk = (n_strips >= 24) ? 2 : 1;
            const int32_t e_tail = std::min(n_strips / 2, std::max(8, ctx.n_pcores * 3));
            parallel_for_hybrid(ctx, n_strips, p_chunk, e_tail, use_e, [&](int32_t s_lo, int32_t s_hi) {
                const int32_t y_lo = s_lo * kStrip;
                const int32_t y_hi = std::min(out_h, s_hi * kStrip);
                const int32_t in_lo = std::max(0, y_lo * conv.stride - conv.pad);
                const int32_t in_hi = std::min(stem.out_h, (y_hi - 1) * conv.stride + conv.kernel_size - conv.pad);
                const size_t need = static_cast<size_t>(std::max(1, in_hi - in_lo)) * mid_row_b;
                thread_local std::vector<uint8_t> strip_buf;
                if (strip_buf.size() < need) strip_buf.resize(need);
                LaminarCpuOp s_op = stem;
                s_op.out_ptr = strip_buf.data();
                {
                    RowSliceGuard sg(in_lo, in_hi, 0, in_lo);
                    run_bgr_letterbox_stem_vnni(s_op, ctx, false);
                }
                LaminarCpuOp c_op = conv;
                c_op.in_ptr = strip_buf.data();
                {
                    RowSliceGuard cg(y_lo, y_hi, in_lo, 0);
                    run_conv2d_vnni_u8(c_op, ctx, false);
                }
            });
            break;
        }
        case FUSED_CONV_TO_1X1: {
            const LaminarCpuOp& c0 = *d.op0;
            const LaminarCpuOp& c1 = *d.op1;
            const int32_t out_h = c0.out_h;
            const size_t mid_row_b = static_cast<size_t>(c0.out_w) * static_cast<size_t>(c0.out_ch);
            const int32_t p_chunk = (out_h >= 96) ? 4 : 3;
            parallel_for_hybrid(ctx, out_h, p_chunk, std::min(out_h / 3, 20), use_e, [&](int32_t y_lo, int32_t y_hi) {
                const size_t need = static_cast<size_t>(y_hi - y_lo) * mid_row_b;
                alignas(32) uint8_t stk_buf[24576];
                thread_local std::vector<uint8_t> heap_buf;
                uint8_t* mid_ptr = (need <= sizeof(stk_buf)) ? stk_buf : (heap_buf.size() < need ? (heap_buf.resize(need), heap_buf.data()) : heap_buf.data());
                LaminarCpuOp op_a = c0;
                op_a.out_ptr = mid_ptr;
                {
                    RowSliceGuard ag(y_lo, y_hi, 0, y_lo);
                    run_conv2d_vnni_u8(op_a, ctx, false);
                }
                LaminarCpuOp op_b = c1;
                op_b.in_ptr = mid_ptr;
                {
                    RowSliceGuard bg(y_lo, y_hi, y_lo, 0);
                    run_conv2d_vnni_u8(op_b, ctx, false);
                }
            });
            break;
        }
        case FUSED_CONV_TO_HEAD_U8: {
            const LaminarCpuOp& c0 = *d.op0;
            const LaminarCpuOp& hd = *d.op1;
            const int32_t out_h = c0.out_h;
            const size_t mid_row_b = static_cast<size_t>(c0.out_w) * static_cast<size_t>(c0.out_ch);
            const int32_t p_chunk = (out_h >= 96) ? 4 : 2;
            parallel_for_hybrid(ctx, out_h, p_chunk, std::min(out_h / 3, 16), use_e, [&](int32_t y_lo, int32_t y_hi) {
                const size_t need = static_cast<size_t>(y_hi - y_lo) * mid_row_b;
                alignas(32) uint8_t stk_buf[24576];
                thread_local std::vector<uint8_t> heap_buf;
                uint8_t* mid_ptr = (need <= sizeof(stk_buf)) ? stk_buf : (heap_buf.size() < need ? (heap_buf.resize(need), heap_buf.data()) : heap_buf.data());
                LaminarCpuOp op_a = c0;
                op_a.out_ptr = mid_ptr;
                {
                    RowSliceGuard ag(y_lo, y_hi, 0, y_lo);
                    run_conv2d_vnni_u8(op_a, ctx, false);
                }
                LaminarCpuOp op_b = hd;
                op_b.in_ptr = mid_ptr;
                {
                    RowSliceGuard bg(y_lo, y_hi, y_lo, 0);
                    run_head_1x1(op_b, true, ctx, false);
                }
            });
            break;
        }
        case FUSED_CONV1X1_UPSAMPLE_U8: {
            const LaminarCpuOp& c0 = *d.op0;
            const LaminarCpuOp& up = *d.op1;
            const int32_t out_h = c0.out_h;
            const size_t mid_row_b = static_cast<size_t>(c0.out_w) * static_cast<size_t>(c0.out_ch);
            const int32_t p_chunk = (out_h >= 96) ? 4 : 2;
            parallel_for_hybrid(ctx, out_h, p_chunk, std::min(out_h / 3, 16), use_e, [&](int32_t y_lo, int32_t y_hi) {
                const size_t need = static_cast<size_t>(y_hi - y_lo) * mid_row_b;
                alignas(32) uint8_t stk_buf[24576];
                thread_local std::vector<uint8_t> heap_buf;
                uint8_t* mid_ptr = (need <= sizeof(stk_buf)) ? stk_buf : (heap_buf.size() < need ? (heap_buf.resize(need), heap_buf.data()) : heap_buf.data());
                LaminarCpuOp op_a = c0;
                op_a.out_ptr = mid_ptr;
                {
                    RowSliceGuard ag(y_lo, y_hi, 0, y_lo);
                    run_conv2d_vnni_u8(op_a, ctx, false);
                }
                LaminarCpuOp op_b = up;
                op_b.res_ptr = mid_ptr;
                {
                    RowSliceGuard bg(y_lo, y_hi, y_lo, 0);
                    run_upsample_add_u8(op_b, ctx, false);
                }
            });
            break;
        }
        case FUSED_FPN_4OP_CHAIN: {
            const LaminarCpuOp& lat_c = *d.op0;
            const LaminarCpuOp& up_op = *d.op1;
            const LaminarCpuOp& sm_c  = *d.op2;
            const LaminarCpuOp& hd_op = *d.op3;
            const int32_t out_h = sm_c.out_h;
            const size_t row_b = static_cast<size_t>(sm_c.out_w) * static_cast<size_t>(sm_c.out_ch);
            constexpr int32_t kStrip = 4;
            const int32_t n_strips = (out_h + kStrip - 1) / kStrip;
            const int32_t p_chunk = (n_strips >= 24) ? 2 : 1;
            const int32_t e_tail = std::min(n_strips / 2, std::max(8, ctx.n_pcores * 3));
            parallel_for_hybrid(ctx, n_strips, p_chunk, e_tail, use_e, [&](int32_t s_lo, int32_t s_hi) {
                const int32_t y_lo = s_lo * kStrip;
                const int32_t y_hi = std::min(out_h, s_hi * kStrip);
                const int32_t in_lo = std::max(0, y_lo - 1);
                const int32_t in_hi = std::min(out_h, y_hi + 1);
                const size_t strip_mid_bytes = static_cast<size_t>(in_hi - in_lo) * row_b;
                thread_local std::vector<uint8_t> strip_mid;
                if (strip_mid.size() < strip_mid_bytes) strip_mid.resize(strip_mid_bytes);

                // Stages 1+2 fused in 3-row L1d micro-strips (~15 KB stack buffer, zero L2 spill):
                alignas(32) uint8_t l1_tmp[24576];
                thread_local std::vector<uint8_t> l1_heap;
                const size_t micro3_b = 3 * row_b;
                uint8_t* l1_ptr = (micro3_b <= sizeof(l1_tmp))
                    ? l1_tmp
                    : (l1_heap.size() < micro3_b ? (l1_heap.resize(micro3_b), l1_heap.data()) : l1_heap.data());
                for (int32_t r0 = in_lo; r0 < in_hi; r0 += 3) {
                    const int32_t r1 = std::min(in_hi, r0 + 3);
                    LaminarCpuOp s1 = lat_c;
                    s1.out_ptr = l1_ptr;
                    {
                        RowSliceGuard g1(r0, r1, 0, r0);
                        run_conv2d_vnni_u8(s1, ctx, false);
                    }
                    LaminarCpuOp s2 = up_op;
                    s2.res_ptr = l1_ptr;
                    s2.out_ptr = strip_mid.data();
                    {
                        RowSliceGuard g2(r0, r1, r0, in_lo);
                        run_upsample_add_u8(s2, ctx, false);
                    }
                }
                // Stages 3+4 fused in 2-row L1d micro-strips (~10 KB stack buffer):
                for (int32_t r0 = y_lo; r0 < y_hi; r0 += 2) {
                    const int32_t r1 = std::min(y_hi, r0 + 2);
                    LaminarCpuOp s3 = sm_c;
                    s3.in_ptr = strip_mid.data();
                    s3.out_ptr = l1_ptr;
                    {
                        RowSliceGuard g3(r0, r1, in_lo, r0);
                        run_conv2d_vnni_u8(s3, ctx, false);
                    }
                    LaminarCpuOp s4 = hd_op;
                    s4.in_ptr = l1_ptr;
                    {
                        RowSliceGuard g4(r0, r1, r0, 0);
                        run_head_1x1(s4, true, ctx, false);
                    }
                }
            });
            break;
        }
    }
}

extern "C" void laminar_cpu_vision_run_graph(
    const LaminarCpuOp* ops,
    int32_t num_ops,
    int32_t num_threads
) {
    if (!ops || num_ops <= 0) return;
    auto& pool = get_kernel_hybrid_pool();
    int32_t n_active = (num_threads <= 0) ? pool.max_workers : std::min(num_threads, pool.max_workers);
    int32_t n_pcores = std::min(n_active, pool.total_pcores);
    if (n_active <= 1 || num_ops > KernelHybridPool::MAX_GRAPH_OPS) {
        HybridTaskCtx ctx{0, 1, 1, true, nullptr, -1};
        tl_active_graph_ctx = &ctx;
        tl_active_graph_use_ecores = false;
        for (int32_t i = 0; i < num_ops; ++i) {
            exec_op_dispatch(ops[i], ctx, false);
        }
        tl_active_graph_ctx = nullptr;
        return;
    }
    LaminarCpuBundleOp bundle_ops[KernelHybridPool::MAX_GRAPH_OPS];
    FusedChainDesc fused_descs[KernelHybridPool::MAX_GRAPH_OPS];
    int32_t n_fused_descs = 0;
    bool all_batch_indep = (ops[0].batch >= 2);
    int32_t common_batch = ops[0].batch;
    for (int32_t i = 0; i < num_ops; ++i) {
        if (all_batch_indep && (!is_batch_independent_op(ops[i].kind) || ops[i].batch != common_batch)) {
            all_batch_indep = false;
        }
    }
    if (all_batch_indep) {
        for (int32_t i = 0; i < num_ops; ++i) {
            bundle_ops[i].fn = &exec_op_trampoline;
            bundle_ops[i].args = &ops[i];
            bundle_ops[i].use_ecores = op_should_use_ecores(ops[i], n_pcores, n_active) ? 1 : 0;
            bundle_ops[i].pad = 0;
        }
        pool.run_batch_graph(bundle_ops, num_ops, common_batch, num_threads);
        return;
    }

    // Automatic liveness-checked Vertical oy-Strip Cross-Layer Fusion Planner for batch==1 graphs
    int32_t n_bundle = 0;
    int32_t i = 0;
    while (i < num_ops) {
        // Pattern 1: 4-op FPN Super-Fusion: Conv1x1 -> UpsampleAddU8 -> Conv3x3 s=1 -> Head1x1U8
        if (i + 3 < num_ops
            && is_vnni_lam_eligible(ops[i]) && ops[i].kernel_size == 1 && ops[i].stride == 1 && !ops[i].has_residual
            && ops[i + 1].kind == OP_UPSAMPLE_ADD_U8 && ops[i + 1].batch == 1
            && ops[i + 1].res_ptr == ops[i].out_ptr && ops[i + 1].out_h == ops[i].out_h && ops[i + 1].out_w == ops[i].out_w && ops[i + 1].in_ch == ops[i].out_ch
            && is_vnni_lam_eligible(ops[i + 2]) && ops[i + 2].kernel_size == 3 && ops[i + 2].stride == 1 && ops[i + 2].pad == 1 && !ops[i + 2].has_residual
            && ops[i + 2].in_ptr == ops[i + 1].out_ptr && ops[i + 2].in_h == ops[i + 1].out_h && ops[i + 2].in_w == ops[i + 1].out_w && ops[i + 2].in_ch == ops[i + 1].out_ch
            && ops[i + 3].kind == OP_HEAD_1X1_U8 && ops[i + 3].batch == 1
            && ops[i + 3].in_ptr == ops[i + 2].out_ptr && ops[i + 3].in_h == ops[i + 2].out_h && ops[i + 3].in_w == ops[i + 2].out_w && ops[i + 3].in_ch == ops[i + 2].out_ch
            && buf_unused_outside_chain(ops, num_ops, ops[i].out_ptr, i + 3)
            && buf_unused_outside_chain(ops, num_ops, ops[i + 1].out_ptr, i + 3)
            && buf_unused_outside_chain(ops, num_ops, ops[i + 2].out_ptr, i + 3)
        ) {
            FusedChainDesc& fd = fused_descs[n_fused_descs++];
            fd = FusedChainDesc{FUSED_FPN_4OP_CHAIN, &ops[i], &ops[i + 1], &ops[i + 2], &ops[i + 3]};
            bundle_ops[n_bundle].fn = &exec_fused_chain_trampoline;
            bundle_ops[n_bundle].args = &fd;
            bundle_ops[n_bundle].use_ecores = op_should_use_ecores(ops[i + 2], n_pcores, n_active) ? 1 : 0;
            bundle_ops[n_bundle].pad = 0;
            ++n_bundle;
            i += 4;
            continue;
        }
        // Pattern 2: BgrLetterboxStemVnniU8 -> Conv2dVnniU8 (3x3 s=2)
        if (i + 1 < num_ops
            && ops[i].kind == OP_BGR_LETTERBOX_STEM_VNNI_U8 && ops[i].batch == 1
            && (ops[i].out_ch & 7) == 0
            && is_vnni_lam_eligible(ops[i + 1]) && ops[i + 1].kernel_size == 3 && ops[i + 1].stride == 2 && !ops[i + 1].has_residual
            && ops[i + 1].in_ptr == ops[i].out_ptr && ops[i + 1].in_h == ops[i].out_h && ops[i + 1].in_w == ops[i].out_w && ops[i + 1].in_ch == ops[i].out_ch
            && buf_unused_outside_chain(ops, num_ops, ops[i].out_ptr, i + 1)
        ) {
            FusedChainDesc& fd = fused_descs[n_fused_descs++];
            fd = FusedChainDesc{FUSED_STEM_CONV3X3_S2, &ops[i], &ops[i + 1], nullptr, nullptr};
            bundle_ops[n_bundle].fn = &exec_fused_chain_trampoline;
            bundle_ops[n_bundle].args = &fd;
            bundle_ops[n_bundle].use_ecores = (op_should_use_ecores(ops[i], n_pcores, n_active) || op_should_use_ecores(ops[i + 1], n_pcores, n_active)) ? 1 : 0;
            bundle_ops[n_bundle].pad = 0;
            ++n_bundle;
            i += 2;
            continue;
        }
        // Pattern 3: Conv2dVnniU8 -> Conv2dVnniU8 (1x1 s=1, zero halo)
        if (i + 1 < num_ops
            && is_vnni_lam_eligible(ops[i])
            && is_vnni_lam_eligible(ops[i + 1]) && ops[i + 1].kernel_size == 1 && ops[i + 1].stride == 1 && !ops[i + 1].has_residual
            && ops[i + 1].in_ptr == ops[i].out_ptr && ops[i + 1].in_h == ops[i].out_h && ops[i + 1].in_w == ops[i].out_w && ops[i + 1].in_ch == ops[i].out_ch
            && buf_unused_outside_chain(ops, num_ops, ops[i].out_ptr, i + 1)
        ) {
            FusedChainDesc& fd = fused_descs[n_fused_descs++];
            fd = FusedChainDesc{FUSED_CONV_TO_1X1, &ops[i], &ops[i + 1], nullptr, nullptr};
            bundle_ops[n_bundle].fn = &exec_fused_chain_trampoline;
            bundle_ops[n_bundle].args = &fd;
            bundle_ops[n_bundle].use_ecores = op_should_use_ecores(ops[i], n_pcores, n_active) ? 1 : 0;
            bundle_ops[n_bundle].pad = 0;
            ++n_bundle;
            i += 2;
            continue;
        }
        // Pattern 4: Conv2dVnniU8 -> Head1x1U8 (zero halo)
        if (i + 1 < num_ops
            && is_vnni_lam_eligible(ops[i])
            && ops[i + 1].kind == OP_HEAD_1X1_U8 && ops[i + 1].batch == 1
            && ops[i + 1].in_ptr == ops[i].out_ptr && ops[i + 1].in_h == ops[i].out_h && ops[i + 1].in_w == ops[i].out_w && ops[i + 1].in_ch == ops[i].out_ch
            && buf_unused_outside_chain(ops, num_ops, ops[i].out_ptr, i + 1)
        ) {
            FusedChainDesc& fd = fused_descs[n_fused_descs++];
            fd = FusedChainDesc{FUSED_CONV_TO_HEAD_U8, &ops[i], &ops[i + 1], nullptr, nullptr};
            bundle_ops[n_bundle].fn = &exec_fused_chain_trampoline;
            bundle_ops[n_bundle].args = &fd;
            bundle_ops[n_bundle].use_ecores = op_should_use_ecores(ops[i], n_pcores, n_active) ? 1 : 0;
            bundle_ops[n_bundle].pad = 0;
            ++n_bundle;
            i += 2;
            continue;
        }
        // Pattern 5: Conv2dVnniU8 (1x1) -> UpsampleAddU8 (zero halo)
        if (i + 1 < num_ops
            && is_vnni_lam_eligible(ops[i]) && ops[i].kernel_size == 1 && ops[i].stride == 1 && !ops[i].has_residual
            && ops[i + 1].kind == OP_UPSAMPLE_ADD_U8 && ops[i + 1].batch == 1
            && ops[i + 1].res_ptr == ops[i].out_ptr && ops[i + 1].out_h == ops[i].out_h && ops[i + 1].out_w == ops[i].out_w && ops[i + 1].in_ch == ops[i].out_ch
            && buf_unused_outside_chain(ops, num_ops, ops[i].out_ptr, i + 1)
        ) {
            FusedChainDesc& fd = fused_descs[n_fused_descs++];
            fd = FusedChainDesc{FUSED_CONV1X1_UPSAMPLE_U8, &ops[i], &ops[i + 1], nullptr, nullptr};
            bundle_ops[n_bundle].fn = &exec_fused_chain_trampoline;
            bundle_ops[n_bundle].args = &fd;
            bundle_ops[n_bundle].use_ecores = op_should_use_ecores(ops[i], n_pcores, n_active) ? 1 : 0;
            bundle_ops[n_bundle].pad = 0;
            ++n_bundle;
            i += 2;
            continue;
        }
        bundle_ops[n_bundle].fn = &exec_op_trampoline;
        bundle_ops[n_bundle].args = &ops[i];
        bundle_ops[n_bundle].use_ecores = op_should_use_ecores(ops[i], n_pcores, n_active) ? 1 : 0;
        bundle_ops[n_bundle].pad = 0;
        ++n_bundle;
        ++i;
    }
    pool.run_graph(bundle_ops, n_bundle, num_threads);
}

extern "C" void laminar_cpu_vision_memcpy(
    uint8_t* dst,
    const uint8_t* src,
    size_t nbytes,
    int32_t num_threads
) {
    get_kernel_hybrid_pool().run_memcpy(dst, src, nbytes, num_threads);
}

extern "C" int32_t laminar_cpu_vision_topology(int32_t* out_pcores, int32_t* out_ecores) {
    auto& pool = get_kernel_hybrid_pool();
    if (out_pcores) *out_pcores = pool.total_pcores;
    if (out_ecores) *out_ecores = pool.total_ecores;
    return pool.max_workers;
}

extern "C" int32_t laminar_cpu_vision_isa_flags() {
    int32_t f = 0;
#if defined(__AVX2__)
    f |= 1;
#endif
#if defined(__FMA__)
    f |= 2;
#endif
#if defined(__AVXVNNI__)
    f |= 4;
#endif
#if defined(__ARM_NEON) || defined(__aarch64__)
    f |= 8;
#endif
    // Bit 16 indicates persistent multi-threaded execution pool is active.
    f |= 16;
    return f;
}
"#;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cpu_vision_emitter_and_packers_are_well_formed() {
        let em = emit_cpu_vision_library(TargetArch::CpuAvx2);
        assert_eq!(em.entry_symbol, "laminar_cpu_vision_run_graph");
        assert!(em.source.contains("_mm256_dpbusd_epi32"));
        assert!(em.source.contains("vfmaq_n_f32"));
        assert!(em.source.contains("laminar_cpu_vision_isa_flags"));
        assert!(em.source.contains("laminar_cpu_vision_topology"));
        assert!(em.source.contains("laminar_cpu_vision_memcpy"));
        assert!(em.source.contains("laminar_vision_vnni_u8_k1s1_nores"));
        assert!(em.source.contains("laminar_vision_vnni_u8_k3s1_res"));
        assert!(em.source.contains("laminar_vision_vnni_u8_k3s2_nores"));
        assert!(em.source.contains("laminar_vision_fp32_k3s1_res_relu"));
        assert!(em.source.contains("laminar_vision_upsample_add_fp32"));
        assert!(em.source.contains("laminar_vision_upsample_add_u8"));
        assert!(em.source.contains("laminar_vision_head_1x1_u8"));
        assert!(em.source.contains("laminar_vision_head_1x1_fp32"));
        assert!(em.source.contains("laminar_vision_dsnt2d_soft_argmax"));
        assert!(em.source.contains("laminar_vision_pool_gap_gmp"));
        assert!(em.source.contains("laminar_vision_mlp_linear_relu"));
        assert!(em.source.contains("struct KernelHybridPool"));
        // Regression guards: inline vision ScalarKernels must lower to native AVX2/NEON SIMD
        // (zero 256-thread CTA simulation) and multi-threaded `KernelHybridPool::parallel_for`.
        assert!(
            em.source.matches("_mm256_cvtepu8_epi32").count() >= 20,
            "expected AVX2 16-wide u8 linear-combination fast path on all 4 stores of laminar_vision_upsample_add_u8"
        );
        assert!(
            !em.source.contains("_stk_l00") && !em.source.contains("_stk_va"),
            "upsample_add_u8 inner loop must not materialize intermediate stack arrays"
        );
        assert!(
            em.source.contains("simd_dot4_u8_f32(\n"),
            "expected 4-pixel-unrolled simd_dot4_u8_f32 fast path for laminar_vision_head_1x1_u8"
        );
        assert!(
            em.source.contains("simd_dot4_f32(\n"),
            "expected 4-pixel-unrolled simd_dot4_f32 fast path for laminar_vision_head_1x1_fp32"
        );
        assert!(
            em.source.contains("simd_dot_f32("),
            "expected simd_dot_f32 fast path for laminar_vision_mlp_linear*"
        );
        assert!(
            !em.source.contains("_kThreads"),
            "inline vision ScalarKernels must not fall back to 256-thread CTA simulation"
        );
        assert!(!em.source.contains("struct HybridPool"));
        assert!(!em.source.contains("run_conv2d_fp32_avx2_row"));
        assert!(!em.source.contains("run_conv2d_vnni_u8_spec"));
        assert!(!em.source.contains("vnni_micro_row_8x12"));

        let w_f32: Vec<f32> = (0..12 * 6 * 9).map(|i| i as f32 * 0.01).collect();
        let pf = pack_weights_oihw_to_cpu_f32_oc8(&w_f32, 12, 6, 3).expect("pack f32");
        assert_eq!(pf.len(), 2 * 9 * 6 * 8);

        let w_i8: Vec<i8> = (0..24 * 16 * 9).map(|i| ((i % 13) as i8) - 6).collect();
        let pi = pack_weights_oihw_to_cpu_vnni_oc16_ic4(&w_i8, 24, 16, 3).expect("pack vnni");
        assert_eq!(pi.len(), 2 * 9 * 4 * 64);
    }
}
