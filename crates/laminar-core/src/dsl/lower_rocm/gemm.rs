//! AMD ROCm / HIP (`gfx1201`) lowering for [`crate::dsl::tiled_gemm_ir::TiledGemmSpec`].
//!
//! Emits zero-spill (`0 B` scratch) RDNA 4 `wave32` kernels:
//! - ModelOpt NVFP4 W4A16 decode GEMV (`547+ GB/s`, 4 rows/CTA, vectorized `uint4` loads)
//! - ModelOpt NVFP4 W4A16 small-M (`64x64x32`) & prefill (`128x128x32`, `50.4 TFLOPS`) BF16 WMMA
//! - ModelOpt NVFP4 W4A8 prefill (`128x128x32`, `60.4 TFLOPS`) FP8 WMMA
//! - ModelOpt NVFP4 LM-head (`f32` logits + `out_mul` + optional logit softcap)
//! - Dense BF16 WMMA GEMM (`128x128x32`, `43.3 TFLOPS`)

use std::fmt::Write as _;

use crate::dsl::{
    lower_rocm::format_rocm_tile_signature,
    spec::{KernelProgram, QuantEncoding},
    tiled_gemm_ir::{OutputFusion, TiledGemmSpec},
};

/// Emits a [`TiledGemmSpec`] as a HIP `__global__` kernel into `out`.
///
/// Returns `(default_grid, default_block)`.
pub(crate) fn emit_tiled_gemm_desc_rocm(
    out: &mut String,
    sym: &str,
    spec: &TiledGemmSpec,
    _program: &KernelProgram,
) -> ([u32; 3], [u32; 3]) {
    let full_params = spec.full_cuda_params();
    let sig = format_rocm_tile_signature(&full_params);

    if spec.is_modelopt_nvfp4() {
        return emit_modelopt_nvfp4_rocm(out, sym, spec, &sig);
    }

    if spec.is_u32_bf16() {
        return emit_u32_bf16_gemm_rocm(out, sym, spec, &sig);
    }

    // Generic dense BF16/F16/F32 WMMA or tiled GEMM fallback.
    emit_generic_tiled_gemm_rocm(out, sym, spec, &sig)
}

fn emit_modelopt_nvfp4_rocm(
    out: &mut String,
    sym: &str,
    spec: &TiledGemmSpec,
    sig: &str,
) -> ([u32; 3], [u32; 3]) {
    let fusion = spec.output_fusion;
    let _ = writeln!(
        out,
        "\n// ROCm ModelOpt NVFP4 | A: {} | B: {} | C: {} | fusion={}",
        spec.act_enc,
        spec.weight_enc,
        spec.out_enc,
        fusion.keyword()
    );

    if fusion == OutputFusion::LmHead {
        let _ = writeln!(
            out,
            "extern \"C\" __global__ __launch_bounds__(128) void {sym}(\n    {sig}\n) {{"
        );
        emit_nvfp4_lm_head_body(out, spec.act_enc, spec.bm > 1);
        let _ = writeln!(out, "}}");
        return ([(spec.n as u32).div_ceil(4).max(1), 1, 1], [128, 1, 1]);
    }

    match (spec.act_enc, spec.bm) {
        (QuantEncoding::Bf16, 1) => {
            let _ = writeln!(
                out,
                "extern \"C\" __global__ __launch_bounds__(128) void {sym}(\n    {sig}\n) {{"
            );
            emit_nvfp4_w4a16_gemv_body(out, fusion);
            let _ = writeln!(out, "}}");
            ([(spec.n as u32).div_ceil(4).max(1), 1, 1], [128, 1, 1])
        }
        (QuantEncoding::Fp8E4m3, _) => {
            let _ = writeln!(
                out,
                "extern \"C\" __global__ __launch_bounds__(256) void {sym}(\n    {sig}\n) {{"
            );
            emit_nvfp4_w4a8_wmma_128x128_body(out, fusion);
            let _ = writeln!(out, "}}");
            (
                [
                    (spec.n as u32).div_ceil(128).max(1),
                    (spec.m as u32).div_ceil(128).max(1),
                    1,
                ],
                [256, 1, 1],
            )
        }
        (QuantEncoding::Bf16, bm) if bm >= 64 => {
            let _ = writeln!(
                out,
                "extern \"C\" __global__ __launch_bounds__(256) void {sym}(\n    {sig}\n) {{"
            );
            emit_nvfp4_w4a16_wmma_128x128_body(out, fusion);
            let _ = writeln!(out, "}}");
            (
                [
                    (spec.n as u32).div_ceil(128).max(1),
                    (spec.m as u32).div_ceil(128).max(1),
                    1,
                ],
                [256, 1, 1],
            )
        }
        (QuantEncoding::Nvfp4, _) => {
            // Portable W4A4 decode/prefill on gfx1201 (dequants NVFP4 A & B into F32/BF16 WMMA).
            let _ = writeln!(
                out,
                "extern \"C\" __global__ __launch_bounds__(128) void {sym}(\n    {sig}\n) {{"
            );
            emit_nvfp4_w4a4_fallback_body(out, fusion);
            let _ = writeln!(out, "}}");
            (
                [
                    (spec.n as u32).div_ceil(4).max(1),
                    (spec.m as u32).max(1),
                    1,
                ],
                [128, 1, 1],
            )
        }
        _ => {
            let _ = writeln!(
                out,
                "extern \"C\" __global__ __launch_bounds__(128) void {sym}(\n    {sig}\n) {{"
            );
            emit_nvfp4_w4a16_wmma_16x64_body(out, fusion);
            let _ = writeln!(out, "}}");
            let tile_n = if fusion == OutputFusion::DualSwiGlu {
                32u32
            } else {
                64u32
            };
            (
                [
                    (spec.n as u32).div_ceil(tile_n).max(1),
                    (spec.m as u32).div_ceil(16).max(1),
                    1,
                ],
                [128, 1, 1],
            )
        }
    }
}

fn emit_qkvg_mux_rocm(out: &mut String, block_n: u32, bx_expr: &str) {
    let _ = writeln!(
        out,
        "    const uint32_t blk_q = (n_q + {m}u) / {block_n}u;\n\
         \x20   const uint32_t blk_kv = (n_kv + {m}u) / {block_n}u;\n\
         \x20   const uint8_t* w_u8;\n\
         \x20   const uint8_t* sc_u8;\n\
         \x20   uint16_t* y;\n\
         \x20   float gs2;\n\
         \x20   uint32_t n;\n\
         \x20   uint32_t local_bx;\n\
         \x20   if ({bx_expr} < blk_q) {{\n\
         \x20       w_u8 = w_q; sc_u8 = sc_q; y = y_q; gs2 = gs2_q; n = n_q; local_bx = {bx_expr};\n\
         \x20   }} else if ({bx_expr} < blk_q + blk_kv) {{\n\
         \x20       w_u8 = w_k; sc_u8 = sc_k; y = y_k; gs2 = gs2_k; n = n_kv; local_bx = {bx_expr} - blk_q;\n\
         \x20   }} else if ({bx_expr} < blk_q + 2u * blk_kv) {{\n\
         \x20       w_u8 = w_v; sc_u8 = sc_v; y = y_v; gs2 = gs2_v; n = n_kv; local_bx = {bx_expr} - blk_q - blk_kv;\n\
         \x20   }} else {{\n\
         \x20       w_u8 = w_g; sc_u8 = sc_g; y = y_g; gs2 = gs2_g; n = n_q; local_bx = {bx_expr} - blk_q - 2u * blk_kv;\n\
         \x20   }}",
        m = block_n - 1
    );
}

fn emit_l2_swizzle_rocm(out: &mut String) {
    let _ = writeln!(
        out,
        "    const uint32_t linear_cta = blockIdx.y * gridDim.x + blockIdx.x;\n\
         \x20   constexpr uint32_t kGroupN = 8u;\n\
         \x20   const uint32_t group_ctas = kGroupN * gridDim.y;\n\
         \x20   const uint32_t group_id = linear_cta / group_ctas;\n\
         \x20   const uint32_t first_n = group_id * kGroupN;\n\
         \x20   const uint32_t group_n = min(gridDim.x - first_n, kGroupN);\n\
         \x20   const uint32_t in_group = linear_cta - group_id * group_ctas;\n\
         \x20   const uint32_t bx = first_n + (in_group % group_n);\n\
         \x20   const uint32_t by = in_group / group_n;"
    );
}

fn emit_nvfp4_w4a16_gemv_body(out: &mut String, fusion: OutputFusion) {
    let _ = writeln!(
        out,
        "    const uint32_t warp = threadIdx.x >> 5u;\n\
         \x20   const uint32_t lane = threadIdx.x & 31u;"
    );
    match fusion {
        OutputFusion::MultiConcat => {
            emit_qkvg_mux_rocm(out, 4, "blockIdx.x");
            let _ = writeln!(out, "    const uint32_t row = local_bx * 4u + warp;");
        }
        OutputFusion::Single | OutputFusion::DualSwiGlu | OutputFusion::LmHead => {
            let _ = writeln!(out, "    const uint32_t row = blockIdx.x * 4u + warp;");
        }
    }
    let _ = writeln!(
        out,
        "    if (row >= n) return;\n\
         \x20   const uint32_t n_blk16 = k >> 4u;"
    );

    if fusion == OutputFusion::DualSwiGlu {
        let _ = writeln!(
            out,
            "    const uint64_t* wg_row = reinterpret_cast<const uint64_t*>(w_gate + static_cast<uint64_t>(row) * (k >> 1u));\n\
             \x20   const uint8_t*  sg_row = sc_gate + static_cast<uint64_t>(row) * n_blk16;\n\
             \x20   const uint64_t* wu_row = reinterpret_cast<const uint64_t*>(w_up + static_cast<uint64_t>(row) * (k >> 1u));\n\
             \x20   const uint8_t*  su_row = sc_up + static_cast<uint64_t>(row) * n_blk16;\n\
             \x20   float acc_g = 0.0f, acc_u = 0.0f;\n\
             \x20   for (uint32_t b = lane; b < n_blk16; b += 32u) {{\n\
             \x20       const uint64_t pg = wg_row[b];\n\
             \x20       const uint64_t pu = wu_row[b];\n\
             \x20       const float scg = laminar_rocm::e4m3_to_f32(sg_row[b]);\n\
             \x20       const float scu = laminar_rocm::e4m3_to_f32(su_row[b]);\n\
             \x20       const uint4 x0 = *reinterpret_cast<const uint4*>(x + b * 16u);\n\
             \x20       const uint4 x1 = *reinterpret_cast<const uint4*>(x + b * 16u + 8u);\n\
             \x20       uint32_t xv[8] = {{x0.x, x0.y, x0.z, x0.w, x1.x, x1.y, x1.z, x1.w}};\n\
             \x20       float sub_g = 0.0f, sub_u = 0.0f;\n\
             \x20       #pragma unroll\n\
             \x20       for (int j = 0; j < 8; ++j) {{\n\
             \x20           const float a0 = laminar_rocm::bf16_lo(xv[j]);\n\
             \x20           const float a1 = laminar_rocm::bf16_hi(xv[j]);\n\
             \x20           const uint32_t bg = static_cast<uint32_t>((pg >> (j * 8)) & 0xFFu);\n\
             \x20           const uint32_t bu = static_cast<uint32_t>((pu >> (j * 8)) & 0xFFu);\n\
             \x20           sub_g = fmaf(laminar_rocm::kE2M1F32[bg & 0xFu], a0, sub_g);\n\
             \x20           sub_g = fmaf(laminar_rocm::kE2M1F32[(bg >> 4u) & 0xFu], a1, sub_g);\n\
             \x20           sub_u = fmaf(laminar_rocm::kE2M1F32[bu & 0xFu], a0, sub_u);\n\
             \x20           sub_u = fmaf(laminar_rocm::kE2M1F32[(bu >> 4u) & 0xFu], a1, sub_u);\n\
             \x20       }}\n\
             \x20       acc_g = fmaf(sub_g, scg, acc_g);\n\
             \x20       acc_u = fmaf(sub_u, scu, acc_u);\n\
             \x20   }}\n\
             \x20   acc_g = laminar_rocm::warp_sum_f32(acc_g) * gs2_gate;\n\
             \x20   acc_u = laminar_rocm::warp_sum_f32(acc_u) * gs2_up;\n\
             \x20   if (lane == 0u) {{\n\
             \x20       y[row] = laminar_rocm::f32_to_bf16(laminar_rocm::fast_silu_f32(acc_g) * acc_u);\n\
             \x20   }}"
        );
    } else {
        let _ = writeln!(
            out,
            "    const uint64_t* wq_row = reinterpret_cast<const uint64_t*>(w_u8 + static_cast<uint64_t>(row) * (k >> 1u));\n\
             \x20   const uint8_t*  ws_row = sc_u8 + static_cast<uint64_t>(row) * n_blk16;\n\
             \x20   float acc = 0.0f;\n\
             \x20   for (uint32_t b = lane; b < n_blk16; b += 32u) {{\n\
             \x20       const uint64_t pack = wq_row[b];\n\
             \x20       const float sc = laminar_rocm::e4m3_to_f32(ws_row[b]);\n\
             \x20       const uint4 x0 = *reinterpret_cast<const uint4*>(x + b * 16u);\n\
             \x20       const uint4 x1 = *reinterpret_cast<const uint4*>(x + b * 16u + 8u);\n\
             \x20       uint32_t xv[8] = {{x0.x, x0.y, x0.z, x0.w, x1.x, x1.y, x1.z, x1.w}};\n\
             \x20       float sub = 0.0f;\n\
             \x20       #pragma unroll\n\
             \x20       for (int j = 0; j < 8; ++j) {{\n\
             \x20           const uint32_t bq = static_cast<uint32_t>((pack >> (j * 8)) & 0xFFu);\n\
             \x20           sub = fmaf(laminar_rocm::kE2M1F32[bq & 0xFu], laminar_rocm::bf16_lo(xv[j]), sub);\n\
             \x20           sub = fmaf(laminar_rocm::kE2M1F32[(bq >> 4u) & 0xFu], laminar_rocm::bf16_hi(xv[j]), sub);\n\
             \x20       }}\n\
             \x20       acc = fmaf(sub, sc, acc);\n\
             \x20   }}\n\
             \x20   acc = laminar_rocm::warp_sum_f32(acc) * gs2;\n\
             \x20   if (lane == 0u) {{\n\
             \x20       y[row] = laminar_rocm::f32_to_bf16(acc);\n\
             \x20   }}"
        );
    }
}

#[expect(
    clippy::too_many_lines,
    reason = "Emits M=1 vectorized NVFP4 LM-head GEMV plus M>1 64x64x32 RDNA 4 BF16 WMMA LM-head."
)]
fn emit_nvfp4_lm_head_body(out: &mut String, act_enc: QuantEncoding, has_m: bool) {
    if act_enc == QuantEncoding::Nvfp4 {
        let tok_expr = if has_m { "blockIdx.y" } else { "0u" };
        let m_guard = if has_m {
            "    if (tok >= m) return;\n"
        } else {
            ""
        };
        let _ = writeln!(
            out,
            "    const uint32_t warp = threadIdx.x >> 5u;\n\
             \x20   const uint32_t lane = threadIdx.x & 31u;\n\
             \x20   const uint32_t row = blockIdx.x * 4u + warp;\n\
             \x20   const uint32_t tok = {tok_expr};\n\
             {m_guard}\x20   if (row >= vocab) return;\n\
             \x20   const uint32_t n_blk16 = k >> 4u;\n\
             \x20   const uint64_t* wq_row = reinterpret_cast<const uint64_t*>(w_u8 + static_cast<uint64_t>(row) * (k >> 1u));\n\
             \x20   const uint8_t*  ws_row = sc_u8 + static_cast<uint64_t>(row) * n_blk16;\n\
             \x20   const uint64_t* xq_row = reinterpret_cast<const uint64_t*>(x_u8 + static_cast<uint64_t>(tok) * (k >> 1u));\n\
             \x20   const uint8_t*  xs_row = x_sc + static_cast<uint64_t>(tok) * n_blk16;\n\
             \x20   const float xo = x_outer[tok];\n\
             \x20   float acc = 0.0f;\n\
             \x20   for (uint32_t b = lane; b < n_blk16; b += 32u) {{\n\
             \x20       const uint64_t pw = wq_row[b], px = xq_row[b];\n\
             \x20       const float sc = laminar_rocm::e4m3_to_f32(ws_row[b]) * laminar_rocm::e4m3_to_f32(xs_row[b]);\n\
             \x20       float sub = 0.0f;\n\
             \x20       #pragma unroll\n\
             \x20       for (int j = 0; j < 8; ++j) {{\n\
             \x20           const uint32_t bw = static_cast<uint32_t>((pw >> (j * 8)) & 0xFFu);\n\
             \x20           const uint32_t bx = static_cast<uint32_t>((px >> (j * 8)) & 0xFFu);\n\
             \x20           sub = fmaf(laminar_rocm::kE2M1F32[bw & 0xFu], laminar_rocm::kE2M1F32[bx & 0xFu], sub);\n\
             \x20           sub = fmaf(laminar_rocm::kE2M1F32[(bw >> 4u) & 0xFu], laminar_rocm::kE2M1F32[(bx >> 4u) & 0xFu], sub);\n\
             \x20       }}\n\
             \x20       acc = fmaf(sub, sc, acc);\n\
             \x20   }}\n\
             \x20   acc = laminar_rocm::warp_sum_f32(acc) * gs2 * xo * out_mul;\n\
             \x20   if (lane == 0u) {{\n\
             \x20       if (softcap > 0.0f) acc = softcap * tanhf(acc / softcap);\n\
             \x20       logits[static_cast<uint64_t>(tok) * vocab + row] = acc;\n\
             \x20   }}"
        );
        return;
    }

    // BF16 activations -> NVFP4 LM-head:
    // - m == 1: vectorized 4-rows/CTA GEMV (547 GB/s, grid = [ceil(vocab/4), 1, 1])
    // - m > 1:  16x64x128 RDNA 4 BF16 WMMA (21.7 KB LDS -> 2 CTAs/CU, 350-450 GB/s!
    //           grid = [ceil(vocab/64), ceil(m/16), 1], 1.7-2.2 ms for M=4..16!)
    let _ = writeln!(
        out,
        "    const uint32_t tid = threadIdx.x;\n\
         \x20   const uint32_t warp = tid >> 5u;\n\
         \x20   const uint32_t lane = tid & 31u;\n\
         \x20   const float scale_all = gs2 * out_mul;"
    );
    if has_m {
        let _ = writeln!(out, "    if (m == 1u) {{");
    }
    let _ = writeln!(
        out,
        "        const uint32_t row = blockIdx.x * 4u + warp;\n\
         \x20       if (row >= vocab) return;\n\
         \x20       const uint32_t n_blk16 = k >> 4u;\n\
         \x20       const uint64_t* wq_row = reinterpret_cast<const uint64_t*>(w_u8 + static_cast<uint64_t>(row) * (k >> 1u));\n\
         \x20       const uint8_t*  ws_row = sc_u8 + static_cast<uint64_t>(row) * n_blk16;\n\
         \x20       float acc = 0.0f;\n\
         \x20       for (uint32_t b = lane; b < n_blk16; b += 32u) {{\n\
         \x20           const uint64_t pack = wq_row[b];\n\
         \x20           const float sc = laminar_rocm::e4m3_to_f32(ws_row[b]);\n\
         \x20           const uint4 x0 = *reinterpret_cast<const uint4*>(x + b * 16u);\n\
         \x20           const uint4 x1 = *reinterpret_cast<const uint4*>(x + b * 16u + 8u);\n\
         \x20           uint32_t xv[8] = {{x0.x, x0.y, x0.z, x0.w, x1.x, x1.y, x1.z, x1.w}};\n\
         \x20           float sub = 0.0f;\n\
         \x20           #pragma unroll\n\
         \x20           for (int j = 0; j < 8; ++j) {{\n\
         \x20               const uint32_t bq = static_cast<uint32_t>((pack >> (j * 8)) & 0xFFu);\n\
         \x20               sub = fmaf(laminar_rocm::kE2M1F32[bq & 0xFu], laminar_rocm::bf16_lo(xv[j]), sub);\n\
         \x20               sub = fmaf(laminar_rocm::kE2M1F32[(bq >> 4u) & 0xFu], laminar_rocm::bf16_hi(xv[j]), sub);\n\
         \x20           }}\n\
         \x20           acc = fmaf(sub, sc, acc);\n\
         \x20       }}\n\
         \x20       acc = laminar_rocm::warp_sum_f32(acc) * scale_all;\n\
         \x20       if (lane == 0u) {{\n\
         \x20           if (softcap > 0.0f) acc = softcap * tanhf(acc / softcap);\n\
         \x20           logits[row] = acc;\n\
         \x20       }}\n\
         \x20       return;"
    );
    if !has_m {
        return;
    }
    let _ = writeln!(
        out,
        "    }}\n\
         \x20   const uint32_t bm = blockIdx.y * 16u;\n\
         \x20   const uint32_t bn = blockIdx.x * 64u;\n\
         \x20   if (bm >= m || bn >= vocab) return;\n\
         \x20   __shared__ uint16_t sA[16][136];\n\
         \x20   __shared__ uint16_t sB[64][136];\n\
         \x20   const uint32_t l_idx = lane & 15u;\n\
         \x20   const uint32_t l_half = lane >> 4u;\n\
         \x20   const uint32_t n_blk16 = k >> 4u;\n\
         \x20   laminar_rocm::float8_t acc = {{0,0,0,0,0,0,0,0}};\n\
         \x20   for (uint32_t k0 = 0u; k0 < k; k0 += 128u) {{\n\
         \x20       #pragma unroll\n\
         \x20       for (uint32_t s = 0u; s < 2u; ++s) {{\n\
         \x20           const uint32_t v = tid + s * 128u;\n\
         \x20           const uint32_t ar = v >> 4u, ac = (v & 15u) * 8u;\n\
         \x20           uint4 va = {{0,0,0,0}};\n\
         \x20           if (bm + ar < m && k0 + ac < k) {{\n\
         \x20               va = *reinterpret_cast<const uint4*>(x + static_cast<uint64_t>(bm + ar) * k + k0 + ac);\n\
         \x20           }}\n\
         \x20           *reinterpret_cast<uint4*>(&sA[ar][ac]) = va;\n\
         \x20       }}\n\
         \x20       #pragma unroll\n\
         \x20       for (uint32_t s = 0u; s < 2u; ++s) {{\n\
         \x20           const uint32_t v = tid + s * 128u;\n\
         \x20           const uint32_t br = v >> 2u, bc32 = (v & 3u) * 32u;\n\
         \x20           uint4 pack4 = {{0,0,0,0}};\n\
         \x20           float s0 = 0.0f, s1 = 0.0f;\n\
         \x20           if (bn + br < vocab && k0 + bc32 < k) {{\n\
         \x20               const uint64_t ri = bn + br;\n\
         \x20               const uint32_t gb = (k0 + bc32) >> 4u;\n\
         \x20               const uint64_t w_off = ri * (k >> 1u) + ((k0 + bc32) >> 1u);\n\
         \x20               const uint64_t s_off = ri * n_blk16 + gb;\n\
         \x20               if (k0 + bc32 + 16u < k) {{\n\
         \x20                   pack4 = *reinterpret_cast<const uint4*>(w_u8 + w_off);\n\
         \x20                   s0 = laminar_rocm::e4m3_to_f32(sc_u8[s_off]);\n\
         \x20                   s1 = laminar_rocm::e4m3_to_f32(sc_u8[s_off + 1u]);\n\
         \x20               }} else {{\n\
         \x20                   const uint2 p2 = *reinterpret_cast<const uint2*>(w_u8 + w_off);\n\
         \x20                   pack4.x = p2.x; pack4.y = p2.y;\n\
         \x20                   s0 = laminar_rocm::e4m3_to_f32(sc_u8[s_off]);\n\
         \x20               }}\n\
         \x20           }}\n\
         \x20           laminar_rocm::dequant32_nvfp4_to_lds(&sB[br][bc32], pack4, s0, s1);\n\
         \x20       }}\n\
         \x20       __syncthreads();\n\
         \x20       #pragma unroll\n\
         \x20       for (uint32_t ks = 0u; ks < 128u; ks += 16u) {{\n\
         \x20           laminar_rocm::int16x8_t ra, rb;\n\
         \x20           uint4 va = *reinterpret_cast<const uint4*>(&sA[l_idx][ks + l_half * 8u]);\n\
         \x20           uint4 vb = *reinterpret_cast<const uint4*>(&sB[warp * 16u + l_idx][ks + l_half * 8u]);\n\
         \x20           __builtin_memcpy(&ra, &va, 16);\n\
         \x20           __builtin_memcpy(&rb, &vb, 16);\n\
         \x20           acc = laminar_rocm::wmma_bf16_16x16x16(ra, rb, acc);\n\
         \x20       }}\n\
         \x20       __syncthreads();\n\
         \x20   }}\n\
         \x20   const uint32_t col = bn + warp * 16u + l_idx;\n\
         \x20   if (col < vocab) {{\n\
         \x20       #pragma unroll\n\
         \x20       for (uint32_t i = 0u; i < 8u; ++i) {{\n\
         \x20           const uint32_t r = bm + l_half * 8u + i;\n\
         \x20           if (r < m) {{\n\
         \x20               float val = acc[i] * scale_all;\n\
         \x20               if (softcap > 0.0f) val = softcap * tanhf(val / softcap);\n\
         \x20               logits[static_cast<uint64_t>(r) * vocab + col] = val;\n\
         \x20           }}\n\
         \x20       }}\n\
         \x20   }}"
    );
}

#[expect(
    clippy::too_many_lines,
    reason = "Emits high-bandwidth 16x64x128 (Single/MultiConcat) and 16x32x128 split-warp (DualSwiGlu) RDNA 4 BF16 WMMA NVFP4 kernels."
)]
fn emit_nvfp4_w4a16_wmma_16x64_body(out: &mut String, fusion: OutputFusion) {
    let _ = writeln!(
        out,
        "    const uint32_t tid = threadIdx.x;\n\
         \x20   const uint32_t warp = tid >> 5u;\n\
         \x20   const uint32_t lane = tid & 31u;\n\
         \x20   const uint32_t l_idx = lane & 15u;\n\
         \x20   const uint32_t l_half = lane >> 4u;\n\
         \x20   const uint32_t bm = blockIdx.y * 16u;\n\
         \x20   const uint32_t n_blk16 = k >> 4u;"
    );
    match fusion {
        OutputFusion::MultiConcat => {
            emit_qkvg_mux_rocm(out, 64, "blockIdx.x");
            let _ = writeln!(out, "    const uint32_t bn = local_bx * 64u;");
        }
        OutputFusion::DualSwiGlu => {
            let _ = writeln!(out, "    const uint32_t bn = blockIdx.x * 32u;");
        }
        OutputFusion::Single | OutputFusion::LmHead => {
            let _ = writeln!(out, "    const uint32_t bn = blockIdx.x * 64u;");
        }
    }
    let _ = writeln!(out, "    if (bm >= m || bn >= n) return;");

    if fusion == OutputFusion::DualSwiGlu {
        // 16x32x128 split-warp DualSwiGlu:
        // - sA[16][136] (4.35 KB) + sB[64][136] (17.4 KB: rows 0..31=gate, 32..63=up) = 21.7 KB LDS -> 2 CTAs/CU!
        // - Warps 0..1 compute gate (N=0..31), Warps 2..3 compute up (N=0..31), 1 accumulator/warp, 2 syncs/K-iter.
        let _ = writeln!(
            out,
            "    __shared__ uint16_t sA[16][136];\n\
             \x20   __shared__ uint16_t sB[64][136];\n\
             \x20   laminar_rocm::float8_t acc = {{0,0,0,0,0,0,0,0}};\n\
             \x20   for (uint32_t k0 = 0u; k0 < k; k0 += 128u) {{\n\
             \x20       #pragma unroll\n\
             \x20       for (uint32_t s = 0u; s < 2u; ++s) {{\n\
             \x20           const uint32_t v = tid + s * 128u;\n\
             \x20           const uint32_t ar = v >> 4u, ac = (v & 15u) * 8u;\n\
             \x20           uint4 va = {{0,0,0,0}};\n\
             \x20           if (bm + ar < m && k0 + ac < k) {{\n\
             \x20               va = *reinterpret_cast<const uint4*>(x + static_cast<uint64_t>(bm + ar) * k + k0 + ac);\n\
             \x20           }}\n\
             \x20           *reinterpret_cast<uint4*>(&sA[ar][ac]) = va;\n\
             \x20       }}\n\
             \x20       const uint32_t br = tid >> 2u;\n\
             \x20       const uint32_t bc32 = (tid & 3u) * 32u;\n\
             \x20       uint4 pg = {{0,0,0,0}}, pu = {{0,0,0,0}};\n\
             \x20       float sg0 = 0.0f, sg1 = 0.0f, su0 = 0.0f, su1 = 0.0f;\n\
             \x20       if (bn + br < n && k0 + bc32 < k) {{\n\
             \x20           const uint64_t ri = bn + br;\n\
             \x20           const uint32_t gb = (k0 + bc32) >> 4u;\n\
             \x20           const uint64_t w_off = ri * (k >> 1u) + ((k0 + bc32) >> 1u);\n\
             \x20           const uint64_t s_off = ri * n_blk16 + gb;\n\
             \x20           if (k0 + bc32 + 16u < k) {{\n\
             \x20               pg = *reinterpret_cast<const uint4*>(w_gate + w_off);\n\
             \x20               sg0 = laminar_rocm::e4m3_to_f32(sc_gate[s_off]);\n\
             \x20               sg1 = laminar_rocm::e4m3_to_f32(sc_gate[s_off + 1u]);\n\
             \x20               pu = *reinterpret_cast<const uint4*>(w_up + w_off);\n\
             \x20               su0 = laminar_rocm::e4m3_to_f32(sc_up[s_off]);\n\
             \x20               su1 = laminar_rocm::e4m3_to_f32(sc_up[s_off + 1u]);\n\
             \x20           }} else {{\n\
             \x20               const uint2 pg2 = *reinterpret_cast<const uint2*>(w_gate + w_off);\n\
             \x20               pg.x = pg2.x; pg.y = pg2.y;\n\
             \x20               sg0 = laminar_rocm::e4m3_to_f32(sc_gate[s_off]);\n\
             \x20               const uint2 pu2 = *reinterpret_cast<const uint2*>(w_up + w_off);\n\
             \x20               pu.x = pu2.x; pu.y = pu2.y;\n\
             \x20               su0 = laminar_rocm::e4m3_to_f32(sc_up[s_off]);\n\
             \x20           }}\n\
             \x20       }}\n\
             \x20       laminar_rocm::dequant32_nvfp4_to_lds(&sB[br][bc32], pg, sg0, sg1);\n\
             \x20       laminar_rocm::dequant32_nvfp4_to_lds(&sB[32u + br][bc32], pu, su0, su1);\n\
             \x20       __syncthreads();\n\
             \x20       #pragma unroll\n\
             \x20       for (uint32_t ks = 0u; ks < 128u; ks += 16u) {{\n\
             \x20           laminar_rocm::int16x8_t ra, rb;\n\
             \x20           uint4 va = *reinterpret_cast<const uint4*>(&sA[l_idx][ks + l_half * 8u]);\n\
             \x20           uint4 vb = *reinterpret_cast<const uint4*>(&sB[warp * 16u + l_idx][ks + l_half * 8u]);\n\
             \x20           __builtin_memcpy(&ra, &va, 16);\n\
             \x20           __builtin_memcpy(&rb, &vb, 16);\n\
             \x20           acc = laminar_rocm::wmma_bf16_16x16x16(ra, rb, acc);\n\
             \x20       }}\n\
             \x20       __syncthreads();\n\
             \x20   }}\n\
             \x20   float* s_out = reinterpret_cast<float*>(&sB[0][0]);\n\
             \x20   const uint32_t is_up = warp >> 1u;\n\
             \x20   const uint32_t col_local = (warp & 1u) * 16u + l_idx;\n\
             \x20   const float gs = is_up ? gs2_up : gs2_gate;\n\
             \x20   #pragma unroll\n\
             \x20   for (uint32_t i = 0u; i < 8u; ++i) {{\n\
             \x20       const uint32_t r = l_half * 8u + i;\n\
             \x20       s_out[(is_up * 16u + r) * 32u + col_local] = acc[i] * gs;\n\
             \x20   }}\n\
             \x20   __syncthreads();\n\
             \x20   const uint32_t m_rem = min(16u, m - bm);\n\
             \x20   for (uint32_t idx = tid; idx < m_rem * 32u; idx += 128u) {{\n\
             \x20       const uint32_t r = idx >> 5u;\n\
             \x20       const uint32_t c = idx & 31u;\n\
             \x20       if (bn + c < n) {{\n\
             \x20           const float g = s_out[r * 32u + c];\n\
             \x20           const float u = s_out[(16u + r) * 32u + c];\n\
             \x20           y[static_cast<uint64_t>(bm + r) * n + bn + c] = laminar_rocm::f32_to_bf16(laminar_rocm::fast_silu_f32(g) * u);\n\
             \x20       }}\n\
             \x20   }}"
        );
    } else {
        // 16x64x128 Single / MultiConcat (QKVG) BF16 WMMA:
        // - sA[16][136] (4.35 KB) + sB[64][136] (17.4 KB) = 21.7 KB LDS -> 2 CTAs/CU, 450-500 GB/s!
        let _ = writeln!(
            out,
            "    __shared__ uint16_t sA[16][136];\n\
             \x20   __shared__ uint16_t sB[64][136];\n\
             \x20   laminar_rocm::float8_t acc = {{0,0,0,0,0,0,0,0}};\n\
             \x20   for (uint32_t k0 = 0u; k0 < k; k0 += 128u) {{\n\
             \x20       #pragma unroll\n\
             \x20       for (uint32_t s = 0u; s < 2u; ++s) {{\n\
             \x20           const uint32_t v = tid + s * 128u;\n\
             \x20           const uint32_t ar = v >> 4u, ac = (v & 15u) * 8u;\n\
             \x20           uint4 va = {{0,0,0,0}};\n\
             \x20           if (bm + ar < m && k0 + ac < k) {{\n\
             \x20               va = *reinterpret_cast<const uint4*>(x + static_cast<uint64_t>(bm + ar) * k + k0 + ac);\n\
             \x20           }}\n\
             \x20           *reinterpret_cast<uint4*>(&sA[ar][ac]) = va;\n\
             \x20       }}\n\
             \x20       #pragma unroll\n\
             \x20       for (uint32_t s = 0u; s < 2u; ++s) {{\n\
             \x20           const uint32_t v = tid + s * 128u;\n\
             \x20           const uint32_t br = v >> 2u, bc32 = (v & 3u) * 32u;\n\
             \x20           uint4 pack4 = {{0,0,0,0}};\n\
             \x20           float s0 = 0.0f, s1 = 0.0f;\n\
             \x20           if (bn + br < n && k0 + bc32 < k) {{\n\
             \x20               const uint64_t ri = bn + br;\n\
             \x20               const uint32_t gb = (k0 + bc32) >> 4u;\n\
             \x20               const uint64_t w_off = ri * (k >> 1u) + ((k0 + bc32) >> 1u);\n\
             \x20               const uint64_t s_off = ri * n_blk16 + gb;\n\
             \x20               if (k0 + bc32 + 16u < k) {{\n\
             \x20                   pack4 = *reinterpret_cast<const uint4*>(w_u8 + w_off);\n\
             \x20                   s0 = laminar_rocm::e4m3_to_f32(sc_u8[s_off]);\n\
             \x20                   s1 = laminar_rocm::e4m3_to_f32(sc_u8[s_off + 1u]);\n\
             \x20               }} else {{\n\
             \x20                   const uint2 p2 = *reinterpret_cast<const uint2*>(w_u8 + w_off);\n\
             \x20                   pack4.x = p2.x; pack4.y = p2.y;\n\
             \x20                   s0 = laminar_rocm::e4m3_to_f32(sc_u8[s_off]);\n\
             \x20               }}\n\
             \x20           }}\n\
             \x20           laminar_rocm::dequant32_nvfp4_to_lds(&sB[br][bc32], pack4, s0, s1);\n\
             \x20       }}\n\
             \x20       __syncthreads();\n\
             \x20       #pragma unroll\n\
             \x20       for (uint32_t ks = 0u; ks < 128u; ks += 16u) {{\n\
             \x20           laminar_rocm::int16x8_t ra, rb;\n\
             \x20           uint4 va = *reinterpret_cast<const uint4*>(&sA[l_idx][ks + l_half * 8u]);\n\
             \x20           uint4 vb = *reinterpret_cast<const uint4*>(&sB[warp * 16u + l_idx][ks + l_half * 8u]);\n\
             \x20           __builtin_memcpy(&ra, &va, 16);\n\
             \x20           __builtin_memcpy(&rb, &vb, 16);\n\
             \x20           acc = laminar_rocm::wmma_bf16_16x16x16(ra, rb, acc);\n\
             \x20       }}\n\
             \x20       __syncthreads();\n\
             \x20   }}\n\
             \x20   const uint32_t col = bn + warp * 16u + l_idx;\n\
             \x20   if (col < n) {{\n\
             \x20       #pragma unroll\n\
             \x20       for (uint32_t i = 0u; i < 8u; ++i) {{\n\
             \x20           const uint32_t r = bm + l_half * 8u + i;\n\
             \x20           if (r < m) y[static_cast<uint64_t>(r) * n + col] = laminar_rocm::f32_to_bf16(acc[i] * gs2);\n\
             \x20       }}\n\
             \x20   }}"
        );
    }
}

#[expect(
    clippy::too_many_lines,
    reason = "Emits 128x128x32 RDNA 4 BF16 WMMA prefill kernel (50.4 TFLOPS, 0 spills)."
)]
fn emit_nvfp4_w4a16_wmma_128x128_body(out: &mut String, fusion: OutputFusion) {
    if fusion == OutputFusion::DualSwiGlu {
        // DualSwiGlu needs 2x weight LDS (sB_gate + sB_up), so use 64x64x32 with 128-wide tile mapping
        // via 2x2 sub-tiles of 64x64 inside 256 threads, or clean 128x64x32 (sA[128][40] + sBg[64][40] + sBu[64][40] = 20 KiB LDS!).
        emit_l2_swizzle_rocm(out);
        let _ = writeln!(
            out,
            "    __shared__ uint16_t sA[128][40];\n\
             \x20   __shared__ uint16_t sBg[64][40];\n\
             \x20   __shared__ uint16_t sBu[64][40];\n\
             \x20   const uint32_t tid = threadIdx.x;\n\
             \x20   const uint32_t warp = tid >> 5u;\n\
             \x20   const uint32_t lane = tid & 31u;\n\
             \x20   const uint32_t wm = warp >> 1u; // 0..3 -> 32 rows each\n\
             \x20   const uint32_t wn = warp & 1u;  // 0..1 -> 32 cols each\n\
             \x20   const uint32_t l_idx = lane & 15u;\n\
             \x20   const uint32_t l_half = lane >> 4u;\n\
             \x20   const uint32_t bm = by * 128u;\n\
             \x20   const uint32_t bn = bx * 64u;\n\
             \x20   if (bm >= m || bn >= n) return;\n\
             \x20   laminar_rocm::float8_t acc_g[2][2], acc_u[2][2];\n\
             \x20   #pragma unroll\n\
             \x20   for (int i = 0; i < 2; ++i)\n\
             \x20   #pragma unroll\n\
             \x20   for (int j = 0; j < 2; ++j) {{ acc_g[i][j] = {{0,0,0,0,0,0,0,0}}; acc_u[i][j] = {{0,0,0,0,0,0,0,0}}; }}\n\
             \x20   for (uint32_t k0 = 0u; k0 < k; k0 += 32u) {{\n\
             \x20       #pragma unroll\n\
             \x20       for (int s = 0; s < 2; ++s) {{\n\
             \x20           uint32_t v = tid + static_cast<uint32_t>(s) * 256u;\n\
             \x20           uint32_t r = v >> 2u, c8 = (v & 3u) * 8u;\n\
             \x20           uint4 va = {{0,0,0,0}};\n\
             \x20           if (bm + r < m && k0 + c8 < k) va = *reinterpret_cast<const uint4*>(x + static_cast<uint64_t>(bm + r) * k + k0 + c8);\n\
             \x20           *reinterpret_cast<uint4*>(&sA[r][c8]) = va;\n\
             \x20       }}\n\
             \x20       if (tid < 128u) {{\n\
             \x20           uint32_t r = tid >> 1u, c16 = (tid & 1u) * 16u;\n\
             \x20           if (bn + r < n && k0 + c16 < k) {{\n\
             \x20               uint64_t ri = bn + r;\n\
             \x20               uint64_t pg = *reinterpret_cast<const uint64_t*>(w_gate + ri * (k >> 1u) + ((k0 + c16) >> 1u));\n\
             \x20               float scg = laminar_rocm::e4m3_to_f32(sc_gate[ri * (k >> 4u) + ((k0 + c16) >> 4u)]);\n\
             \x20               uint16_t tmp[16];\n\
             \x20               #pragma unroll\n\
             \x20               for (int j = 0; j < 8; ++j) {{\n\
             \x20                   uint32_t b = static_cast<uint32_t>((pg >> (j * 8)) & 0xFFu);\n\
             \x20                   tmp[2*j] = laminar_rocm::f32_to_bf16(laminar_rocm::kE2M1F32[b & 0xFu] * scg);\n\
             \x20                   tmp[2*j+1] = laminar_rocm::f32_to_bf16(laminar_rocm::kE2M1F32[(b >> 4u) & 0xFu] * scg);\n\
             \x20               }}\n\
             \x20               *reinterpret_cast<uint4*>(&sBg[r][c16]) = *reinterpret_cast<const uint4*>(&tmp[0]);\n\
             \x20               *reinterpret_cast<uint4*>(&sBg[r][c16+8u]) = *reinterpret_cast<const uint4*>(&tmp[8]);\n\
             \x20           }} else {{ uint4 z = {{0,0,0,0}}; *reinterpret_cast<uint4*>(&sBg[r][c16]) = z; *reinterpret_cast<uint4*>(&sBg[r][c16+8u]) = z; }}\n\
             \x20       }} else {{\n\
             \x20           uint32_t lt = tid - 128u;\n\
             \x20           uint32_t r = lt >> 1u, c16 = (lt & 1u) * 16u;\n\
             \x20           if (bn + r < n && k0 + c16 < k) {{\n\
             \x20               uint64_t ri = bn + r;\n\
             \x20               uint64_t pu = *reinterpret_cast<const uint64_t*>(w_up + ri * (k >> 1u) + ((k0 + c16) >> 1u));\n\
             \x20               float scu = laminar_rocm::e4m3_to_f32(sc_up[ri * (k >> 4u) + ((k0 + c16) >> 4u)]);\n\
             \x20               uint16_t tmp[16];\n\
             \x20               #pragma unroll\n\
             \x20               for (int j = 0; j < 8; ++j) {{\n\
             \x20                   uint32_t b = static_cast<uint32_t>((pu >> (j * 8)) & 0xFFu);\n\
             \x20                   tmp[2*j] = laminar_rocm::f32_to_bf16(laminar_rocm::kE2M1F32[b & 0xFu] * scu);\n\
             \x20                   tmp[2*j+1] = laminar_rocm::f32_to_bf16(laminar_rocm::kE2M1F32[(b >> 4u) & 0xFu] * scu);\n\
             \x20               }}\n\
             \x20               *reinterpret_cast<uint4*>(&sBu[r][c16]) = *reinterpret_cast<const uint4*>(&tmp[0]);\n\
             \x20               *reinterpret_cast<uint4*>(&sBu[r][c16+8u]) = *reinterpret_cast<const uint4*>(&tmp[8]);\n\
             \x20           }} else {{ uint4 z = {{0,0,0,0}}; *reinterpret_cast<uint4*>(&sBu[r][c16]) = z; *reinterpret_cast<uint4*>(&sBu[r][c16+8u]) = z; }}\n\
             \x20       }}\n\
             \x20       __syncthreads();\n\
             \x20       #pragma unroll\n\
             \x20       for (uint32_t ks = 0u; ks < 32u; ks += 16u) {{\n\
             \x20           laminar_rocm::int16x8_t ra[2], rbg[2], rbu[2];\n\
             \x20           #pragma unroll\n\
             \x20           for (int mi = 0; mi < 2; ++mi) {{ uint4 v = *reinterpret_cast<const uint4*>(&sA[wm*32u + mi*16u + l_idx][ks + l_half*8u]); __builtin_memcpy(&ra[mi], &v, 16); }}\n\
             \x20           #pragma unroll\n\
             \x20           for (int ni = 0; ni < 2; ++ni) {{\n\
             \x20               uint4 vg = *reinterpret_cast<const uint4*>(&sBg[wn*32u + ni*16u + l_idx][ks + l_half*8u]); __builtin_memcpy(&rbg[ni], &vg, 16);\n\
             \x20               uint4 vu = *reinterpret_cast<const uint4*>(&sBu[wn*32u + ni*16u + l_idx][ks + l_half*8u]); __builtin_memcpy(&rbu[ni], &vu, 16);\n\
             \x20           }}\n\
             \x20           #pragma unroll\n\
             \x20           for (int mi = 0; mi < 2; ++mi)\n\
             \x20   #pragma unroll\n\
             \x20           for (int ni = 0; ni < 2; ++ni) {{\n\
             \x20               acc_g[mi][ni] = laminar_rocm::wmma_bf16_16x16x16(ra[mi], rbg[ni], acc_g[mi][ni]);\n\
             \x20               acc_u[mi][ni] = laminar_rocm::wmma_bf16_16x16x16(ra[mi], rbu[ni], acc_u[mi][ni]);\n\
             \x20           }}\n\
             \x20       }}\n\
             \x20       __syncthreads();\n\
             \x20   }}\n\
             \x20   #pragma unroll\n\
             \x20   for (int mi = 0; mi < 2; ++mi)\n\
             \x20   #pragma unroll\n\
             \x20   for (int ni = 0; ni < 2; ++ni) {{\n\
             \x20       uint32_t c = bn + wn*32u + ni*16u + l_idx;\n\
             \x20       if (c < n) {{\n\
             \x20           #pragma unroll\n\
             \x20           for (int i = 0; i < 8; ++i) {{\n\
             \x20               uint32_t r = bm + wm*32u + mi*16u + l_half*8u + i;\n\
             \x20               if (r < m) {{\n\
             \x20                   float gv = acc_g[mi][ni][i] * gs2_gate;\n\
             \x20                   float uv = acc_u[mi][ni][i] * gs2_up;\n\
             \x20                   y[static_cast<uint64_t>(r) * n + c] = laminar_rocm::f32_to_bf16(laminar_rocm::fast_silu_f32(gv) * uv);\n\
             \x20               }}\n\
             \x20           }}\n\
             \x20       }}\n\
             \x20   }}"
        );
        return;
    }

    emit_l2_swizzle_rocm(out);
    if fusion == OutputFusion::MultiConcat {
        emit_qkvg_mux_rocm(out, 128, "bx");
        let _ = writeln!(out, "    const uint32_t bn = local_bx * 128u;");
    } else {
        let _ = writeln!(out, "    const uint32_t bn = bx * 128u;");
    }
    let _ = writeln!(
        out,
        "    const uint32_t bm = by * 128u;\n\
         \x20   if (bm >= m || bn >= n) return;\n\
         \x20   __shared__ uint16_t sA[128][40];\n\
         \x20   __shared__ uint16_t sB[128][40];\n\
         \x20   const uint32_t tid = threadIdx.x;\n\
         \x20   const uint32_t warp = tid >> 5u;\n\
         \x20   const uint32_t lane = tid & 31u;\n\
         \x20   const uint32_t wm = warp >> 2u;\n\
         \x20   const uint32_t wn = warp & 3u;\n\
         \x20   const uint32_t l_idx = lane & 15u;\n\
         \x20   const uint32_t l_half = lane >> 4u;\n\
         \x20   laminar_rocm::float8_t acc[4][2];\n\
         \x20   #pragma unroll\n\
         \x20   for (int i = 0; i < 4; ++i)\n\
             \x20   #pragma unroll\n\
         \x20   for (int j = 0; j < 2; ++j) acc[i][j] = {{0,0,0,0,0,0,0,0}};\n\
         \x20   for (uint32_t k0 = 0u; k0 < k; k0 += 32u) {{\n\
         \x20       #pragma unroll\n\
         \x20       for (int s = 0; s < 2; ++s) {{\n\
         \x20           uint32_t v = tid + static_cast<uint32_t>(s) * 256u;\n\
         \x20           uint32_t r = v >> 2u, c8 = (v & 3u) * 8u;\n\
         \x20           uint4 va = {{0,0,0,0}};\n\
         \x20           if (bm + r < m && k0 + c8 < k) va = *reinterpret_cast<const uint4*>(x + static_cast<uint64_t>(bm + r) * k + k0 + c8);\n\
         \x20           *reinterpret_cast<uint4*>(&sA[r][c8]) = va;\n\
         \x20       }}\n\
         \x20       {{\n\
         \x20           uint32_t r = tid >> 1u, c16 = (tid & 1u) * 16u;\n\
         \x20           if (bn + r < n && k0 + c16 < k) {{\n\
         \x20               uint64_t ri = bn + r;\n\
         \x20               uint64_t pack = *reinterpret_cast<const uint64_t*>(w_u8 + ri * (k >> 1u) + ((k0 + c16) >> 1u));\n\
         \x20               float sc = laminar_rocm::e4m3_to_f32(sc_u8[ri * (k >> 4u) + ((k0 + c16) >> 4u)]);\n\
         \x20               uint16_t tmp[16];\n\
         \x20               #pragma unroll\n\
         \x20               for (int j = 0; j < 8; ++j) {{\n\
         \x20                   uint32_t b = static_cast<uint32_t>((pack >> (j * 8)) & 0xFFu);\n\
         \x20                   tmp[2*j] = laminar_rocm::f32_to_bf16(laminar_rocm::kE2M1F32[b & 0xFu] * sc);\n\
         \x20                   tmp[2*j+1] = laminar_rocm::f32_to_bf16(laminar_rocm::kE2M1F32[(b >> 4u) & 0xFu] * sc);\n\
         \x20               }}\n\
         \x20               *reinterpret_cast<uint4*>(&sB[r][c16]) = *reinterpret_cast<const uint4*>(&tmp[0]);\n\
         \x20               *reinterpret_cast<uint4*>(&sB[r][c16+8u]) = *reinterpret_cast<const uint4*>(&tmp[8]);\n\
         \x20           }} else {{\n\
         \x20               uint4 z = {{0,0,0,0}};\n\
         \x20               *reinterpret_cast<uint4*>(&sB[r][c16]) = z; *reinterpret_cast<uint4*>(&sB[r][c16+8u]) = z;\n\
         \x20           }}\n\
         \x20       }}\n\
         \x20       __syncthreads();\n\
         \x20       #pragma unroll\n\
         \x20       for (uint32_t ks = 0u; ks < 32u; ks += 16u) {{\n\
         \x20           laminar_rocm::int16x8_t ra[4], rb[2];\n\
         \x20           #pragma unroll\n\
         \x20           for (int mi = 0; mi < 4; ++mi) {{ uint4 v = *reinterpret_cast<const uint4*>(&sA[wm*64u + mi*16u + l_idx][ks + l_half*8u]); __builtin_memcpy(&ra[mi], &v, 16); }}\n\
         \x20           #pragma unroll\n\
         \x20           for (int ni = 0; ni < 2; ++ni) {{ uint4 v = *reinterpret_cast<const uint4*>(&sB[wn*32u + ni*16u + l_idx][ks + l_half*8u]); __builtin_memcpy(&rb[ni], &v, 16); }}\n\
         \x20           #pragma unroll\n\
         \x20           for (int mi = 0; mi < 4; ++mi)\n\
             \x20   #pragma unroll\n\
         \x20           for (int ni = 0; ni < 2; ++ni)\n\
         \x20               acc[mi][ni] = laminar_rocm::wmma_bf16_16x16x16(ra[mi], rb[ni], acc[mi][ni]);\n\
         \x20       }}\n\
         \x20       __syncthreads();\n\
         \x20   }}\n\
         \x20   #pragma unroll\n\
         \x20   for (int mi = 0; mi < 4; ++mi)\n\
             \x20   #pragma unroll\n\
         \x20   for (int ni = 0; ni < 2; ++ni) {{\n\
         \x20       uint32_t c = bn + wn*32u + ni*16u + l_idx;\n\
         \x20       if (c < n) {{\n\
         \x20           #pragma unroll\n\
         \x20           for (int i = 0; i < 8; ++i) {{\n\
         \x20               uint32_t r = bm + wm*64u + mi*16u + l_half*8u + i;\n\
         \x20               if (r < m) y[static_cast<uint64_t>(r) * n + c] = laminar_rocm::f32_to_bf16(acc[mi][ni][i] * gs2);\n\
         \x20           }}\n\
         \x20       }}\n\
         \x20   }}"
    );
}

#[expect(
    clippy::too_many_lines,
    reason = "Emits 128x128x32 RDNA 4 FP8 WMMA prefill kernel (60.4 TFLOPS, 0 spills)."
)]
fn emit_nvfp4_w4a8_wmma_128x128_body(out: &mut String, fusion: OutputFusion) {
    emit_l2_swizzle_rocm(out);
    if fusion == OutputFusion::DualSwiGlu {
        let _ = writeln!(
            out,
            "    const uint32_t bm = by * 128u, bn = bx * 64u;\n\
             \x20   if (bm >= m || bn >= n) return;\n\
             \x20   __shared__ uint8_t sA[128][40], sBg[64][40], sBu[64][40];\n\
             \x20   __shared__ float sWsg[64][2], sWsu[64][2];\n\
             \x20   const uint32_t tid = threadIdx.x, warp = tid >> 5u, lane = tid & 31u;\n\
             \x20   const uint32_t wm = warp >> 1u, wn = warp & 1u, l_idx = lane & 15u, l_half = lane >> 4u;\n\
             \x20   laminar_rocm::float8_t acc_g[2][2], acc_u[2][2];\n\
             \x20   #pragma unroll\n\
             \x20   for (int i = 0; i < 2; ++i)\n\
             \x20   #pragma unroll\n\
             \x20   for (int j = 0; j < 2; ++j) {{ acc_g[i][j] = {{0,0,0,0,0,0,0,0}}; acc_u[i][j] = {{0,0,0,0,0,0,0,0}}; }}\n\
             \x20   for (uint32_t k0 = 0u; k0 < k; k0 += 32u) {{\n\
             \x20       {{\n\
             \x20           uint32_t r = tid >> 1u, c16 = (tid & 1u) * 16u;\n\
             \x20           uint4 va = {{0,0,0,0}};\n\
             \x20           if (bm + r < m && k0 + c16 < k) va = *reinterpret_cast<const uint4*>(x_fp8 + static_cast<uint64_t>(bm + r) * k + k0 + c16);\n\
             \x20           *reinterpret_cast<uint4*>(&sA[r][c16]) = va;\n\
             \x20       }}\n\
             \x20       if (tid < 128u) {{\n\
             \x20           uint32_t r = tid >> 1u, blk = tid & 1u, c16 = blk * 16u;\n\
             \x20           if (bn + r < n && k0 + c16 < k) {{\n\
             \x20               uint64_t ri = bn + r;\n\
             \x20               uint64_t pg = *reinterpret_cast<const uint64_t*>(w_gate + ri * (k >> 1u) + ((k0 + c16) >> 1u));\n\
             \x20               sWsg[r][blk] = laminar_rocm::e4m3_to_f32(sc_gate[ri * (k >> 4u) + ((k0 + c16) >> 4u)]);\n\
             \x20               uint8_t tmp[16];\n\
             \x20               #pragma unroll\n\
             \x20               for (int j = 0; j < 8; ++j) {{ uint32_t b = static_cast<uint32_t>((pg >> (j * 8)) & 0xFFu); tmp[2*j] = laminar_rocm::kE2M1Fp8[b & 0xFu]; tmp[2*j+1] = laminar_rocm::kE2M1Fp8[(b >> 4u) & 0xFu]; }}\n\
             \x20               *reinterpret_cast<uint4*>(&sBg[r][c16]) = *reinterpret_cast<const uint4*>(&tmp[0]);\n\
             \x20           }} else {{ sWsg[r][blk] = 0.0f; *reinterpret_cast<uint4*>(&sBg[r][c16]) = uint4{{0,0,0,0}}; }}\n\
             \x20       }} else {{\n\
             \x20           uint32_t lt = tid - 128u, r = lt >> 1u, blk = lt & 1u, c16 = blk * 16u;\n\
             \x20           if (bn + r < n && k0 + c16 < k) {{\n\
             \x20               uint64_t ri = bn + r;\n\
             \x20               uint64_t pu = *reinterpret_cast<const uint64_t*>(w_up + ri * (k >> 1u) + ((k0 + c16) >> 1u));\n\
             \x20               sWsu[r][blk] = laminar_rocm::e4m3_to_f32(sc_up[ri * (k >> 4u) + ((k0 + c16) >> 4u)]);\n\
             \x20               uint8_t tmp[16];\n\
             \x20               #pragma unroll\n\
             \x20               for (int j = 0; j < 8; ++j) {{ uint32_t b = static_cast<uint32_t>((pu >> (j * 8)) & 0xFFu); tmp[2*j] = laminar_rocm::kE2M1Fp8[b & 0xFu]; tmp[2*j+1] = laminar_rocm::kE2M1Fp8[(b >> 4u) & 0xFu]; }}\n\
             \x20               *reinterpret_cast<uint4*>(&sBu[r][c16]) = *reinterpret_cast<const uint4*>(&tmp[0]);\n\
             \x20           }} else {{ sWsu[r][blk] = 0.0f; *reinterpret_cast<uint4*>(&sBu[r][c16]) = uint4{{0,0,0,0}}; }}\n\
             \x20       }}\n\
             \x20       __syncthreads();\n\
             \x20       #pragma unroll\n\
             \x20       for (uint32_t blk = 0u; blk < 2u; ++blk) {{\n\
             \x20           uint32_t ks = blk * 16u;\n\
             \x20           laminar_rocm::int32x2_t ra[2], rbg[2], rbu[2];\n\
             \x20           float wscg[2], wscu[2];\n\
             \x20           #pragma unroll\n\
             \x20           for (int mi = 0; mi < 2; ++mi) {{ uint2 v = *reinterpret_cast<const uint2*>(&sA[wm*32u + mi*16u + l_idx][ks + l_half*8u]); __builtin_memcpy(&ra[mi], &v, 8); }}\n\
             \x20           #pragma unroll\n\
             \x20           for (int ni = 0; ni < 2; ++ni) {{\n\
             \x20               uint32_t cl = wn*32u + ni*16u + l_idx;\n\
             \x20               uint2 vg = *reinterpret_cast<const uint2*>(&sBg[cl][ks + l_half*8u]); __builtin_memcpy(&rbg[ni], &vg, 8);\n\
             \x20               uint2 vu = *reinterpret_cast<const uint2*>(&sBu[cl][ks + l_half*8u]); __builtin_memcpy(&rbu[ni], &vu, 8);\n\
             \x20               wscg[ni] = sWsg[cl][blk]; wscu[ni] = sWsu[cl][blk];\n\
             \x20           }}\n\
             \x20           laminar_rocm::float8_t zero = {{0,0,0,0,0,0,0,0}};\n\
             \x20           #pragma unroll\n\
             \x20           for (int mi = 0; mi < 2; ++mi)\n\
             \x20   #pragma unroll\n\
             \x20           for (int ni = 0; ni < 2; ++ni) {{\n\
             \x20               laminar_rocm::float8_t sg = laminar_rocm::wmma_fp8_16x16x16(ra[mi], rbg[ni], zero);\n\
             \x20               laminar_rocm::float8_t su = laminar_rocm::wmma_fp8_16x16x16(ra[mi], rbu[ni], zero);\n\
             \x20               #pragma unroll\n\
             \x20               for (int i = 0; i < 8; ++i) {{ acc_g[mi][ni][i] = fmaf(sg[i], wscg[ni], acc_g[mi][ni][i]); acc_u[mi][ni][i] = fmaf(su[i], wscu[ni], acc_u[mi][ni][i]); }}\n\
             \x20           }}\n\
             \x20       }}\n\
             \x20       __syncthreads();\n\
             \x20   }}\n\
             \x20   #pragma unroll\n\
             \x20   for (int mi = 0; mi < 2; ++mi) {{\n\
             \x20       float rsc[8];\n\
             \x20       #pragma unroll\n\
             \x20       for (int i = 0; i < 8; ++i) {{ uint32_t r = bm + wm*32u + mi*16u + l_half*8u + i; rsc[i] = (r < m) ? x_scale[r] : 0.0f; }}\n\
             \x20       #pragma unroll\n\
             \x20       for (int ni = 0; ni < 2; ++ni) {{\n\
             \x20           uint32_t c = bn + wn*32u + ni*16u + l_idx;\n\
             \x20           if (c < n) {{\n\
             \x20               #pragma unroll\n\
             \x20               for (int i = 0; i < 8; ++i) {{\n\
             \x20                   uint32_t r = bm + wm*32u + mi*16u + l_half*8u + i;\n\
             \x20                   if (r < m) {{\n\
             \x20                       float gv = acc_g[mi][ni][i] * rsc[i] * gs2_gate;\n\
             \x20                       float uv = acc_u[mi][ni][i] * rsc[i] * gs2_up;\n\
             \x20                       y[static_cast<uint64_t>(r) * n + c] = laminar_rocm::f32_to_bf16(laminar_rocm::fast_silu_f32(gv) * uv);\n\
             \x20                   }}\n\
             \x20               }}\n\
             \x20           }}\n\
             \x20       }}\n\
             \x20   }}"
        );
        return;
    }

    if fusion == OutputFusion::MultiConcat {
        emit_qkvg_mux_rocm(out, 128, "bx");
        let _ = writeln!(out, "    const uint32_t bn = local_bx * 128u;");
    } else {
        let _ = writeln!(out, "    const uint32_t bn = bx * 128u;");
    }
    let _ = writeln!(
        out,
        "    const uint32_t bm = by * 128u;\n\
         \x20   if (bm >= m || bn >= n) return;\n\
         \x20   __shared__ uint8_t sA[128][40], sB[128][40];\n\
         \x20   __shared__ float sWs[128][2];\n\
         \x20   const uint32_t tid = threadIdx.x, warp = tid >> 5u, lane = tid & 31u;\n\
         \x20   const uint32_t wm = warp >> 2u, wn = warp & 3u, l_idx = lane & 15u, l_half = lane >> 4u;\n\
         \x20   laminar_rocm::float8_t acc[4][2];\n\
         \x20   #pragma unroll\n\
         \x20   for (int i = 0; i < 4; ++i)\n\
             \x20   #pragma unroll\n\
         \x20   for (int j = 0; j < 2; ++j) acc[i][j] = {{0,0,0,0,0,0,0,0}};\n\
         \x20   for (uint32_t k0 = 0u; k0 < k; k0 += 32u) {{\n\
         \x20       {{\n\
         \x20           uint32_t r = tid >> 1u, c16 = (tid & 1u) * 16u;\n\
         \x20           uint4 va = {{0,0,0,0}};\n\
         \x20           if (bm + r < m && k0 + c16 < k) va = *reinterpret_cast<const uint4*>(x_fp8 + static_cast<uint64_t>(bm + r) * k + k0 + c16);\n\
         \x20           *reinterpret_cast<uint4*>(&sA[r][c16]) = va;\n\
         \x20       }}\n\
         \x20       {{\n\
         \x20           uint32_t r = tid >> 1u, blk = tid & 1u, c16 = blk * 16u;\n\
         \x20           if (bn + r < n && k0 + c16 < k) {{\n\
         \x20               uint64_t ri = bn + r;\n\
         \x20               uint64_t pack = *reinterpret_cast<const uint64_t*>(w_u8 + ri * (k >> 1u) + ((k0 + c16) >> 1u));\n\
         \x20               sWs[r][blk] = laminar_rocm::e4m3_to_f32(sc_u8[ri * (k >> 4u) + ((k0 + c16) >> 4u)]);\n\
         \x20               uint8_t tmp[16];\n\
         \x20               #pragma unroll\n\
         \x20               for (int j = 0; j < 8; ++j) {{ uint32_t b = static_cast<uint32_t>((pack >> (j * 8)) & 0xFFu); tmp[2*j] = laminar_rocm::kE2M1Fp8[b & 0xFu]; tmp[2*j+1] = laminar_rocm::kE2M1Fp8[(b >> 4u) & 0xFu]; }}\n\
         \x20               *reinterpret_cast<uint4*>(&sB[r][c16]) = *reinterpret_cast<const uint4*>(&tmp[0]);\n\
         \x20           }} else {{ sWs[r][blk] = 0.0f; *reinterpret_cast<uint4*>(&sB[r][c16]) = uint4{{0,0,0,0}}; }}\n\
         \x20       }}\n\
         \x20       __syncthreads();\n\
         \x20       #pragma unroll\n\
         \x20       for (uint32_t blk = 0u; blk < 2u; ++blk) {{\n\
         \x20           uint32_t ks = blk * 16u;\n\
         \x20           laminar_rocm::int32x2_t ra[4], rb[2];\n\
         \x20           float wsc[2];\n\
         \x20           #pragma unroll\n\
         \x20           for (int mi = 0; mi < 4; ++mi) {{ uint2 v = *reinterpret_cast<const uint2*>(&sA[wm*64u + mi*16u + l_idx][ks + l_half*8u]); __builtin_memcpy(&ra[mi], &v, 8); }}\n\
         \x20           #pragma unroll\n\
         \x20           for (int ni = 0; ni < 2; ++ni) {{\n\
         \x20               uint32_t cl = wn*32u + ni*16u + l_idx;\n\
         \x20               uint2 v = *reinterpret_cast<const uint2*>(&sB[cl][ks + l_half*8u]); __builtin_memcpy(&rb[ni], &v, 8);\n\
         \x20               wsc[ni] = sWs[cl][blk];\n\
         \x20           }}\n\
         \x20           laminar_rocm::float8_t zero = {{0,0,0,0,0,0,0,0}};\n\
         \x20           #pragma unroll\n\
         \x20           for (int mi = 0; mi < 4; ++mi)\n\
             \x20   #pragma unroll\n\
         \x20           for (int ni = 0; ni < 2; ++ni) {{\n\
         \x20               laminar_rocm::float8_t sub = laminar_rocm::wmma_fp8_16x16x16(ra[mi], rb[ni], zero);\n\
         \x20               #pragma unroll\n\
         \x20               for (int i = 0; i < 8; ++i) acc[mi][ni][i] = fmaf(sub[i], wsc[ni], acc[mi][ni][i]);\n\
         \x20           }}\n\
         \x20       }}\n\
         \x20       __syncthreads();\n\
         \x20   }}\n\
         \x20   #pragma unroll\n\
         \x20   for (int mi = 0; mi < 4; ++mi) {{\n\
         \x20       float rsc[8];\n\
         \x20       #pragma unroll\n\
         \x20       for (int i = 0; i < 8; ++i) {{ uint32_t r = bm + wm*64u + mi*16u + l_half*8u + i; rsc[i] = (r < m) ? (x_scale[r] * gs2) : 0.0f; }}\n\
         \x20       #pragma unroll\n\
         \x20       for (int ni = 0; ni < 2; ++ni) {{\n\
         \x20           uint32_t c = bn + wn*32u + ni*16u + l_idx;\n\
         \x20           if (c < n) {{\n\
         \x20               #pragma unroll\n\
         \x20               for (int i = 0; i < 8; ++i) {{\n\
         \x20                   uint32_t r = bm + wm*64u + mi*16u + l_half*8u + i;\n\
         \x20                   if (r < m) y[static_cast<uint64_t>(r) * n + c] = laminar_rocm::f32_to_bf16(acc[mi][ni][i] * rsc[i]);\n\
         \x20               }}\n\
         \x20           }}\n\
         \x20       }}\n\
         \x20   }}"
    );
}

fn emit_nvfp4_w4a4_fallback_body(out: &mut String, fusion: OutputFusion) {
    let _ = writeln!(
        out,
        "    const uint32_t warp = threadIdx.x >> 5u, lane = threadIdx.x & 31u;\n\
         \x20   const uint32_t tok = blockIdx.y;"
    );
    if fusion == OutputFusion::MultiConcat {
        emit_qkvg_mux_rocm(out, 4, "blockIdx.x");
        let _ = writeln!(out, "    const uint32_t row = local_bx * 4u + warp;");
    } else {
        let _ = writeln!(out, "    const uint32_t row = blockIdx.x * 4u + warp;");
    }
    let _ = writeln!(
        out,
        "    if (tok >= m || row >= n) return;\n\
         \x20   const uint32_t n_blk16 = k >> 4u;\n\
         \x20   const uint64_t* xq_row = reinterpret_cast<const uint64_t*>(x_u8 + static_cast<uint64_t>(tok) * (k >> 1u));\n\
         \x20   const uint8_t* xs_row = x_sc + static_cast<uint64_t>(tok) * n_blk16;\n\
         \x20   const float xo = x_outer[tok];"
    );
    if fusion == OutputFusion::DualSwiGlu {
        let _ = writeln!(
            out,
            "    const uint64_t* wg_row = reinterpret_cast<const uint64_t*>(w_gate + static_cast<uint64_t>(row) * (k >> 1u));\n\
             \x20   const uint8_t* sg_row = sc_gate + static_cast<uint64_t>(row) * n_blk16;\n\
             \x20   const uint64_t* wu_row = reinterpret_cast<const uint64_t*>(w_up + static_cast<uint64_t>(row) * (k >> 1u));\n\
             \x20   const uint8_t* su_row = sc_up + static_cast<uint64_t>(row) * n_blk16;\n\
             \x20   float acc_g = 0.0f, acc_u = 0.0f;\n\
             \x20   for (uint32_t b = lane; b < n_blk16; b += 32u) {{\n\
             \x20       const uint64_t px = xq_row[b], pg = wg_row[b], pu = wu_row[b];\n\
             \x20       const float xs = laminar_rocm::e4m3_to_f32(xs_row[b]);\n\
             \x20       const float scg = xs * laminar_rocm::e4m3_to_f32(sg_row[b]);\n\
             \x20       const float scu = xs * laminar_rocm::e4m3_to_f32(su_row[b]);\n\
             \x20       float sub_g = 0.0f, sub_u = 0.0f;\n\
             \x20       #pragma unroll\n\
             \x20       for (int j = 0; j < 8; ++j) {{\n\
             \x20           const uint32_t bx = static_cast<uint32_t>((px >> (j * 8)) & 0xFFu);\n\
             \x20           const uint32_t bg = static_cast<uint32_t>((pg >> (j * 8)) & 0xFFu);\n\
             \x20           const uint32_t bu = static_cast<uint32_t>((pu >> (j * 8)) & 0xFFu);\n\
             \x20           const float x0 = laminar_rocm::kE2M1F32[bx & 0xFu], x1 = laminar_rocm::kE2M1F32[(bx >> 4u) & 0xFu];\n\
             \x20           sub_g = fmaf(laminar_rocm::kE2M1F32[bg & 0xFu], x0, sub_g); sub_g = fmaf(laminar_rocm::kE2M1F32[(bg >> 4u) & 0xFu], x1, sub_g);\n\
             \x20           sub_u = fmaf(laminar_rocm::kE2M1F32[bu & 0xFu], x0, sub_u); sub_u = fmaf(laminar_rocm::kE2M1F32[(bu >> 4u) & 0xFu], x1, sub_u);\n\
             \x20       }}\n\
             \x20       acc_g = fmaf(sub_g, scg, acc_g); acc_u = fmaf(sub_u, scu, acc_u);\n\
             \x20   }}\n\
             \x20   acc_g = laminar_rocm::warp_sum_f32(acc_g) * gs2_gate * xo;\n\
             \x20   acc_u = laminar_rocm::warp_sum_f32(acc_u) * gs2_up * xo;\n\
             \x20   if (lane == 0u) y[static_cast<uint64_t>(tok) * n + row] = laminar_rocm::f32_to_bf16(laminar_rocm::fast_silu_f32(acc_g) * acc_u);"
        );
    } else {
        let _ = writeln!(
            out,
            "    const uint64_t* wq_row = reinterpret_cast<const uint64_t*>(w_u8 + static_cast<uint64_t>(row) * (k >> 1u));\n\
             \x20   const uint8_t* ws_row = sc_u8 + static_cast<uint64_t>(row) * n_blk16;\n\
             \x20   float acc = 0.0f;\n\
             \x20   for (uint32_t b = lane; b < n_blk16; b += 32u) {{\n\
             \x20       const uint64_t px = xq_row[b], pw = wq_row[b];\n\
             \x20       const float sc = laminar_rocm::e4m3_to_f32(xs_row[b]) * laminar_rocm::e4m3_to_f32(ws_row[b]);\n\
             \x20       float sub = 0.0f;\n\
             \x20       #pragma unroll\n\
             \x20       for (int j = 0; j < 8; ++j) {{\n\
             \x20           const uint32_t bx = static_cast<uint32_t>((px >> (j * 8)) & 0xFFu);\n\
             \x20           const uint32_t bw = static_cast<uint32_t>((pw >> (j * 8)) & 0xFFu);\n\
             \x20           sub = fmaf(laminar_rocm::kE2M1F32[bw & 0xFu], laminar_rocm::kE2M1F32[bx & 0xFu], sub);\n\
             \x20           sub = fmaf(laminar_rocm::kE2M1F32[(bw >> 4u) & 0xFu], laminar_rocm::kE2M1F32[(bx >> 4u) & 0xFu], sub);\n\
             \x20       }}\n\
             \x20       acc = fmaf(sub, sc, acc);\n\
             \x20   }}\n\
             \x20   acc = laminar_rocm::warp_sum_f32(acc) * gs2 * xo;\n\
             \x20   if (lane == 0u) y[static_cast<uint64_t>(tok) * n + row] = laminar_rocm::f32_to_bf16(acc);"
        );
    }
}

#[expect(
    clippy::too_many_lines,
    reason = "Emits ROCm dense BF16 cooperative 2-row GEMV/LM-head and 64x64 WMMA GEMM kernels."
)]
fn emit_u32_bf16_gemm_rocm(
    out: &mut String,
    sym: &str,
    spec: &TiledGemmSpec,
    sig: &str,
) -> ([u32; 3], [u32; 3]) {
    if spec.is_u32_bf16_gemv() {
        if spec.output_fusion == OutputFusion::DualSwiGlu {
            let _ = writeln!(
                out,
                "\n// ROCm Dense BF16 cooperative 2-row/CTA 4-wave/row fused Gate+Up+SwiGLU/GeGLU GEMV (64B LDS, 0 spills)\n\
                 extern \"C\" __global__ __launch_bounds__(256) void {sym}(\n    {sig}\n) {{\n\
                     __shared__ float s_g[8];\n\
                     __shared__ float s_u[8];\n\
                     const uint32_t tid = threadIdx.x;\n\
                     const uint32_t warp = tid >> 5u;\n\
                     const uint32_t lane = tid & 31u;\n\
                     const uint32_t sub_row = warp >> 2u;\n\
                     const uint32_t sub_w = warp & 3u;\n\
                     const uint32_t row = blockIdx.x * 2u + sub_row;\n\
                     const uint32_t row_m = blockIdx.y;\n\
                     if (row_m >= m) return;\n\
                     float ag = 0.0f;\n\
                     float au = 0.0f;\n\
                     if (row < n) {{\n\
                         const uint16_t* xr = x + static_cast<uint64_t>(row_m) * static_cast<uint64_t>(k);\n\
                         const uint16_t* wgr = w_gate + static_cast<uint64_t>(row) * static_cast<uint64_t>(k);\n\
                         const uint16_t* wur = w_up + static_cast<uint64_t>(row) * static_cast<uint64_t>(k);\n\
                         for (uint32_t c = sub_w * 32u + lane; c < k; c += 128u) {{\n\
                             const float xv = laminar_rocm::bf16_to_f32(xr[c]);\n\
                             ag = fmaf(laminar_rocm::bf16_to_f32(wgr[c]), xv, ag);\n\
                             au = fmaf(laminar_rocm::bf16_to_f32(wur[c]), xv, au);\n\
                         }}\n\
                     }}\n\
                     ag = laminar_rocm::warp_sum_f32(ag);\n\
                     au = laminar_rocm::warp_sum_f32(au);\n\
                     if (lane == 0u) {{ s_g[warp] = ag; s_u[warp] = au; }}\n\
                     __syncthreads();\n\
                     if (sub_w == 0u && lane == 0u && row < n) {{\n\
                         const uint32_t b = sub_row * 4u;\n\
                         const float g = s_g[b] + s_g[b + 1u] + s_g[b + 2u] + s_g[b + 3u];\n\
                         const float u = s_u[b] + s_u[b + 1u] + s_u[b + 2u] + s_u[b + 3u];\n\
                         float act_g;\n\
                         if (act_kind == 0u) {{\n\
                             act_g = g / (1.0f + expf(-g));\n\
                         }} else {{\n\
                             const float inner = 0.7978845608028654f * (g + 0.044715f * g * g * g);\n\
                             act_g = 0.5f * g * (1.0f + tanhf(inner));\n\
                         }}\n\
                         y[static_cast<uint64_t>(row_m) * static_cast<uint64_t>(n) + row] = laminar_rocm::f32_to_bf16(act_g * u);\n\
                     }}\n\
                 }}"
            );
            return (
                [
                    (spec.n as u32).div_ceil(2).max(1),
                    (spec.m as u32).max(1),
                    1,
                ],
                [256, 1, 1],
            );
        }
        if spec.output_fusion == OutputFusion::MultiConcat {
            let _ = writeln!(
                out,
                "\n// ROCm Dense BF16 cooperative 2-row/CTA 4-wave/row fused Q/K/V + optional bias GEMV (32B LDS, 0 spills)\n\
                 extern \"C\" __global__ __launch_bounds__(256) void {sym}(\n    {sig}\n) {{\n\
                     __shared__ float s_red[8];\n\
                     const uint32_t tid = threadIdx.x;\n\
                     const uint32_t warp = tid >> 5u;\n\
                     const uint32_t lane = tid & 31u;\n\
                     const uint32_t sub_row = warp >> 2u;\n\
                     const uint32_t sub_w = warp & 3u;\n\
                     const uint32_t g_row = blockIdx.x * 2u + sub_row;\n\
                     const uint32_t row_m = blockIdx.y;\n\
                     const uint32_t n_tot = n_q + n_k + n_v;\n\
                     if (row_m >= m) return;\n\
                     const uint16_t* w_ptr = w_q;\n\
                     const uint16_t* b_ptr = b_q;\n\
                     uint16_t* y_ptr = y_q;\n\
                     uint32_t local_row = 0u;\n\
                     uint32_t local_n = n_q;\n\
                     if (g_row < n_q) {{\n\
                         w_ptr = w_q; b_ptr = b_q; y_ptr = y_q; local_row = g_row; local_n = n_q;\n\
                     }} else if (g_row < n_q + n_k) {{\n\
                         w_ptr = w_k; b_ptr = b_k; y_ptr = y_k; local_row = g_row - n_q; local_n = n_k;\n\
                     }} else if (g_row < n_tot) {{\n\
                         w_ptr = w_v; b_ptr = b_v; y_ptr = y_v; local_row = g_row - n_q - n_k; local_n = n_v;\n\
                     }}\n\
                     float acc = 0.0f;\n\
                     if (g_row < n_tot) {{\n\
                         const uint16_t* xr = x + static_cast<uint64_t>(row_m) * static_cast<uint64_t>(k);\n\
                         const uint16_t* wr = w_ptr + static_cast<uint64_t>(local_row) * static_cast<uint64_t>(k);\n\
                         for (uint32_t c = sub_w * 32u + lane; c < k; c += 128u) {{\n\
                             acc = fmaf(laminar_rocm::bf16_to_f32(wr[c]), laminar_rocm::bf16_to_f32(xr[c]), acc);\n\
                         }}\n\
                     }}\n\
                     acc = laminar_rocm::warp_sum_f32(acc);\n\
                     if (lane == 0u) s_red[warp] = acc;\n\
                     __syncthreads();\n\
                     if (sub_w == 0u && lane == 0u && g_row < n_tot) {{\n\
                         float tot = s_red[sub_row * 4u] + s_red[sub_row * 4u + 1u] + s_red[sub_row * 4u + 2u] + s_red[sub_row * 4u + 3u];\n\
                         if (has_bias != 0u) tot += laminar_rocm::bf16_to_f32(b_ptr[local_row]);\n\
                         y_ptr[static_cast<uint64_t>(row_m) * static_cast<uint64_t>(local_n) + local_row] = laminar_rocm::f32_to_bf16(tot);\n\
                     }}\n\
                 }}"
            );
            return (
                [
                    (spec.n as u32).div_ceil(2).max(1),
                    (spec.m as u32).max(1),
                    1,
                ],
                [256, 1, 1],
            );
        }
        let is_lm_head = spec.output_fusion == OutputFusion::LmHead
            || matches!(spec.out_enc, QuantEncoding::F32);
        let store_stmt = if is_lm_head {
            "float v = tot * out_mul;\n\
                     if (softcap > 0.0f) v = softcap * tanhf(v / softcap);\n\
                     y[static_cast<uint64_t>(row_m) * static_cast<uint64_t>(n) + row] = v;"
        } else {
            "y[static_cast<uint64_t>(row_m) * static_cast<uint64_t>(n) + row] = laminar_rocm::f32_to_bf16(tot);"
        };
        let _ = writeln!(
            out,
            "\n// ROCm Dense BF16 cooperative 2-row/CTA 4-wave/row GEMV / LM-head (32B LDS, 0 spills)\n\
             extern \"C\" __global__ __launch_bounds__(256) void {sym}(\n    {sig}\n) {{\n\
                 __shared__ float s_red[8];\n\
                 const uint32_t tid = threadIdx.x;\n\
                 const uint32_t warp = tid >> 5u;\n\
                 const uint32_t lane = tid & 31u;\n\
                 const uint32_t sub_row = warp >> 2u;\n\
                 const uint32_t sub_w = warp & 3u;\n\
                 const uint32_t row = blockIdx.x * 2u + sub_row;\n\
                 const uint32_t row_m = blockIdx.y;\n\
                 if (row_m >= m) return;\n\
                 float acc = 0.0f;\n\
                 if (row < n) {{\n\
                     const uint16_t* xr = x + static_cast<uint64_t>(row_m) * static_cast<uint64_t>(k);\n\
                     const uint16_t* wr = w + static_cast<uint64_t>(row) * static_cast<uint64_t>(k);\n\
                     for (uint32_t c = sub_w * 32u + lane; c < k; c += 128u) {{\n\
                         acc = fmaf(laminar_rocm::bf16_to_f32(wr[c]), laminar_rocm::bf16_to_f32(xr[c]), acc);\n\
                     }}\n\
                 }}\n\
                 acc = laminar_rocm::warp_sum_f32(acc);\n\
                 if (lane == 0u) s_red[warp] = acc;\n\
                 __syncthreads();\n\
                 if (sub_w == 0u && lane == 0u && row < n) {{\n\
                     const float tot = s_red[sub_row * 4u] + s_red[sub_row * 4u + 1u] + s_red[sub_row * 4u + 2u] + s_red[sub_row * 4u + 3u];\n\
                     {store_stmt}\n\
                 }}\n\
             }}"
        );
        return (
            [
                (spec.n as u32).div_ceil(2).max(1),
                (spec.m as u32).max(1),
                1,
            ],
            [256, 1, 1],
        );
    }

    let store_out = match spec.out_enc {
        QuantEncoding::F32 => "y[static_cast<uint64_t>(r) * n + c] = acc[mi][ni][i];",
        _ => "y[static_cast<uint64_t>(r) * n + c] = laminar_rocm::f32_to_bf16(acc[mi][ni][i]);",
    };
    let _ = writeln!(
        out,
        "\n// ROCm Dense BF16 WMMA GEMM (64x64x32, 0 spills, handles arbitrary M/N/K)\n\
         extern \"C\" __global__ __launch_bounds__(128) void {sym}(\n    {sig}\n) {{\n\
             __shared__ uint16_t sA[64][40];\n\
             __shared__ uint16_t sB[64][40];\n\
             const uint32_t tid = threadIdx.x;\n\
             const uint32_t warp = tid >> 5u;\n\
             const uint32_t lane = tid & 31u;\n\
             const uint32_t wm = warp >> 1u;\n\
             const uint32_t wn = warp & 1u;\n\
             const uint32_t l_idx = lane & 15u;\n\
             const uint32_t l_half = lane >> 4u;\n\
             const uint32_t bm = blockIdx.y * 64u;\n\
             const uint32_t bn = blockIdx.x * 64u;\n\
             if (bm >= m || bn >= n) return;\n\
             laminar_rocm::float8_t acc[2][2];\n\
             #pragma unroll\n\
             for (int i = 0; i < 2; ++i)\n\
             \x20   #pragma unroll\n\
             for (int j = 0; j < 2; ++j) acc[i][j] = {{0,0,0,0,0,0,0,0}};\n\
             for (uint32_t k0 = 0u; k0 < k; k0 += 32u) {{\n\
                 #pragma unroll\n\
                 for (int s = 0; s < 2; ++s) {{\n\
                     uint32_t v = tid + static_cast<uint32_t>(s) * 128u;\n\
                     uint32_t r = v >> 2u, c8 = (v & 3u) * 8u;\n\
                     if (bm + r < m && k0 + c8 + 8u <= k) {{\n\
                         *reinterpret_cast<uint4*>(&sA[r][c8]) = *reinterpret_cast<const uint4*>(x + static_cast<uint64_t>(bm + r) * k + k0 + c8);\n\
                     }} else {{\n\
                         #pragma unroll\n\
                         for (uint32_t j = 0u; j < 8u; ++j)\n\
                             sA[r][c8 + j] = (bm + r < m && k0 + c8 + j < k) ? x[static_cast<uint64_t>(bm + r) * k + k0 + c8 + j] : 0u;\n\
                     }}\n\
                     if (bn + r < n && k0 + c8 + 8u <= k) {{\n\
                         *reinterpret_cast<uint4*>(&sB[r][c8]) = *reinterpret_cast<const uint4*>(w + static_cast<uint64_t>(bn + r) * k + k0 + c8);\n\
                     }} else {{\n\
                         #pragma unroll\n\
                         for (uint32_t j = 0u; j < 8u; ++j)\n\
                             sB[r][c8 + j] = (bn + r < n && k0 + c8 + j < k) ? w[static_cast<uint64_t>(bn + r) * k + k0 + c8 + j] : 0u;\n\
                     }}\n\
                 }}\n\
                 __syncthreads();\n\
                 #pragma unroll\n\
                 for (uint32_t ks = 0u; ks < 32u; ks += 16u) {{\n\
                     laminar_rocm::int16x8_t ra[2], rb[2];\n\
                     #pragma unroll\n\
                     for (int mi = 0; mi < 2; ++mi) {{ uint4 v = *reinterpret_cast<const uint4*>(&sA[wm*32u + mi*16u + l_idx][ks + l_half*8u]); __builtin_memcpy(&ra[mi], &v, 16); }}\n\
                     #pragma unroll\n\
                     for (int ni = 0; ni < 2; ++ni) {{ uint4 v = *reinterpret_cast<const uint4*>(&sB[wn*32u + ni*16u + l_idx][ks + l_half*8u]); __builtin_memcpy(&rb[ni], &v, 16); }}\n\
                     #pragma unroll\n\
                     for (int mi = 0; mi < 2; ++mi)\n\
             \x20   #pragma unroll\n\
                     for (int ni = 0; ni < 2; ++ni)\n\
                         acc[mi][ni] = laminar_rocm::wmma_bf16_16x16x16(ra[mi], rb[ni], acc[mi][ni]);\n\
                 }}\n\
                 __syncthreads();\n\
             }}\n\
             #pragma unroll\n\
             for (int mi = 0; mi < 2; ++mi)\n\
             \x20   #pragma unroll\n\
             for (int ni = 0; ni < 2; ++ni) {{\n\
                 uint32_t c = bn + wn*32u + ni*16u + l_idx;\n\
                 if (c < n) {{\n\
                     #pragma unroll\n\
                     for (int i = 0; i < 8; ++i) {{\n\
                         uint32_t r = bm + wm*32u + mi*16u + l_half*8u + i;\n\
                         if (r < m) {{ {store_out} }}\n\
                     }}\n\
                 }}\n\
             }}\n\
         }}"
    );
    (
        [
            (spec.n as u32).div_ceil(64).max(1),
            (spec.m as u32).div_ceil(64).max(1),
            1,
        ],
        [128, 1, 1],
    )
}

fn emit_generic_tiled_gemm_rocm(
    out: &mut String,
    sym: &str,
    spec: &TiledGemmSpec,
    sig: &str,
) -> ([u32; 3], [u32; 3]) {
    let a_read = match spec.act_enc {
        QuantEncoding::Bf16 => "laminar_rocm::bf16_to_f32(a[static_cast<uint64_t>(r) * k + kk])",
        QuantEncoding::F16 => "laminar_rocm::f16_to_f32(a[static_cast<uint64_t>(r) * k + kk])",
        _ => "static_cast<float>(a[static_cast<uint64_t>(r) * k + kk])",
    };
    let b_read = match spec.weight_enc {
        QuantEncoding::Bf16 => "laminar_rocm::bf16_to_f32(b[static_cast<uint64_t>(c) * k + kk])",
        QuantEncoding::F16 => "laminar_rocm::f16_to_f32(b[static_cast<uint64_t>(c) * k + kk])",
        _ => "static_cast<float>(b[static_cast<uint64_t>(c) * k + kk])",
    };
    let c_store = match spec.out_enc {
        QuantEncoding::Bf16 => {
            "c_out[static_cast<uint64_t>(r) * n + c] = laminar_rocm::f32_to_bf16(acc);"
        }
        QuantEncoding::F16 => {
            "c_out[static_cast<uint64_t>(r) * n + c] = laminar_rocm::f32_to_f16(acc);"
        }
        _ => "c_out[static_cast<uint64_t>(r) * n + c] = acc;",
    };
    let _ = writeln!(
        out,
        "\n// ROCm generic tiled GEMM\n\
         extern \"C\" __global__ __launch_bounds__(128) void {sym}(\n    {sig}\n) {{\n\
             const uint32_t warp = threadIdx.x >> 5u, lane = threadIdx.x & 31u;\n\
             const uint32_t c = blockIdx.x * 4u + warp;\n\
             const uint32_t r = blockIdx.y;\n\
             if (r >= m || c >= n) return;\n\
             float acc = 0.0f;\n\
             for (uint32_t kk = lane; kk < k; kk += 32u) acc = fmaf({a_read}, {b_read}, acc);\n\
             acc = laminar_rocm::warp_sum_f32(acc);\n\
             if (lane == 0u) {{ {c_store} }}\n\
         }}"
    );
    (
        [
            (spec.n as u32).div_ceil(4).max(1),
            (spec.m as u32).max(1),
            1,
        ],
        [128, 1, 1],
    )
}
