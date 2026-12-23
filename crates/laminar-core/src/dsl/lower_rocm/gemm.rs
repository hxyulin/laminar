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
            emit_nvfp4_w4a16_wmma_64x64_body(out, fusion);
            let _ = writeln!(out, "}}");
            (
                [
                    (spec.n as u32).div_ceil(64).max(1),
                    (spec.m as u32).div_ceil(64).max(1),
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

fn emit_nvfp4_lm_head_body(out: &mut String, act_enc: QuantEncoding, has_m: bool) {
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
         \x20   float acc = 0.0f;"
    );
    if act_enc == QuantEncoding::Nvfp4 {
        let _ = writeln!(
            out,
            "    const uint64_t* xq_row = reinterpret_cast<const uint64_t*>(x_u8 + static_cast<uint64_t>(tok) * (k >> 1u));\n\
             \x20   const uint8_t*  xs_row = x_sc + static_cast<uint64_t>(tok) * n_blk16;\n\
             \x20   const float xo = x_outer[tok];\n\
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
             \x20   acc = laminar_rocm::warp_sum_f32(acc) * gs2 * xo * out_mul;"
        );
    } else {
        let _ = writeln!(
            out,
            "    const uint16_t* x_row = x + static_cast<uint64_t>(tok) * k;\n\
             \x20   for (uint32_t b = lane; b < n_blk16; b += 32u) {{\n\
             \x20       const uint64_t pack = wq_row[b];\n\
             \x20       const float sc = laminar_rocm::e4m3_to_f32(ws_row[b]);\n\
             \x20       const uint4 x0 = *reinterpret_cast<const uint4*>(x_row + b * 16u);\n\
             \x20       const uint4 x1 = *reinterpret_cast<const uint4*>(x_row + b * 16u + 8u);\n\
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
             \x20   acc = laminar_rocm::warp_sum_f32(acc) * gs2 * out_mul;"
        );
    }
    let _ = writeln!(
        out,
        "    if (lane == 0u) {{\n\
         \x20       if (softcap > 0.0f) acc = softcap * tanhf(acc / softcap);\n\
         \x20       logits[static_cast<uint64_t>(tok) * vocab + row] = acc;\n\
         \x20   }}"
    );
}

#[expect(
    clippy::too_many_lines,
    reason = "Emits 64x64x32 RDNA 4 BF16 WMMA kernel across Single, MultiConcat, and DualSwiGlu NVFP4 topologies."
)]
fn emit_nvfp4_w4a16_wmma_64x64_body(out: &mut String, fusion: OutputFusion) {
    let _ = writeln!(
        out,
        "    __shared__ uint16_t sA[64][40];\n\
         \x20   __shared__ uint16_t sB[64][40];\n\
         \x20   const uint32_t tid = threadIdx.x;\n\
         \x20   const uint32_t warp = tid >> 5u;\n\
         \x20   const uint32_t lane = tid & 31u;\n\
         \x20   const uint32_t wm = warp >> 1u;\n\
         \x20   const uint32_t wn = warp & 1u;\n\
         \x20   const uint32_t l_idx = lane & 15u;\n\
         \x20   const uint32_t l_half = lane >> 4u;\n\
         \x20   const uint32_t bm = blockIdx.y * 64u;"
    );
    if fusion == OutputFusion::MultiConcat {
        emit_qkvg_mux_rocm(out, 64, "blockIdx.x");
        let _ = writeln!(out, "    const uint32_t bn = local_bx * 64u;");
    } else {
        let _ = writeln!(out, "    const uint32_t bn = blockIdx.x * 64u;");
    }
    let _ = writeln!(out, "    if (bm >= m || bn >= n) return;");

    if fusion == OutputFusion::DualSwiGlu {
        let _ = writeln!(
            out,
            "    __shared__ uint16_t sBu[64][40];\n\
             \x20   laminar_rocm::float8_t acc_g[2][2], acc_u[2][2];\n\
             \x20   #pragma unroll\n\
             \x20   for (int i = 0; i < 2; ++i)\n\
             \x20   #pragma unroll\n\
             \x20   for (int j = 0; j < 2; ++j) {{ acc_g[i][j] = {{0,0,0,0,0,0,0,0}}; acc_u[i][j] = {{0,0,0,0,0,0,0,0}}; }}\n\
             \x20   for (uint32_t k0 = 0u; k0 < k; k0 += 32u) {{\n\
             \x20       #pragma unroll\n\
             \x20       for (int s = 0; s < 2; ++s) {{\n\
             \x20           uint32_t v = tid + static_cast<uint32_t>(s) * 128u;\n\
             \x20           uint32_t r = v >> 2u, c8 = (v & 3u) * 8u;\n\
             \x20           uint4 va = {{0,0,0,0}};\n\
             \x20           if (bm + r < m && k0 + c8 < k) va = *reinterpret_cast<const uint4*>(x + static_cast<uint64_t>(bm + r) * k + k0 + c8);\n\
             \x20           *reinterpret_cast<uint4*>(&sA[r][c8]) = va;\n\
             \x20       }}\n\
             \x20       {{\n\
             \x20           uint32_t r = tid >> 1u, c16 = (tid & 1u) * 16u;\n\
             \x20           if (bn + r < n && k0 + c16 < k) {{\n\
             \x20               uint64_t ri = bn + r;\n\
             \x20               uint64_t pg = *reinterpret_cast<const uint64_t*>(w_gate + ri * (k >> 1u) + ((k0 + c16) >> 1u));\n\
             \x20               float scg = laminar_rocm::e4m3_to_f32(sc_gate[ri * (k >> 4u) + ((k0 + c16) >> 4u)]);\n\
             \x20               uint64_t pu = *reinterpret_cast<const uint64_t*>(w_up + ri * (k >> 1u) + ((k0 + c16) >> 1u));\n\
             \x20               float scu = laminar_rocm::e4m3_to_f32(sc_up[ri * (k >> 4u) + ((k0 + c16) >> 4u)]);\n\
             \x20               uint16_t tg[16], tu[16];\n\
             \x20               #pragma unroll\n\
             \x20               for (int j = 0; j < 8; ++j) {{\n\
             \x20                   uint32_t bg = static_cast<uint32_t>((pg >> (j * 8)) & 0xFFu);\n\
             \x20                   uint32_t bu = static_cast<uint32_t>((pu >> (j * 8)) & 0xFFu);\n\
             \x20                   tg[2*j] = laminar_rocm::f32_to_bf16(laminar_rocm::kE2M1F32[bg & 0xFu] * scg);\n\
             \x20                   tg[2*j+1] = laminar_rocm::f32_to_bf16(laminar_rocm::kE2M1F32[(bg >> 4u) & 0xFu] * scg);\n\
             \x20                   tu[2*j] = laminar_rocm::f32_to_bf16(laminar_rocm::kE2M1F32[bu & 0xFu] * scu);\n\
             \x20                   tu[2*j+1] = laminar_rocm::f32_to_bf16(laminar_rocm::kE2M1F32[(bu >> 4u) & 0xFu] * scu);\n\
             \x20               }}\n\
             \x20               *reinterpret_cast<uint4*>(&sB[r][c16]) = *reinterpret_cast<const uint4*>(&tg[0]);\n\
             \x20               *reinterpret_cast<uint4*>(&sB[r][c16+8u]) = *reinterpret_cast<const uint4*>(&tg[8]);\n\
             \x20               *reinterpret_cast<uint4*>(&sBu[r][c16]) = *reinterpret_cast<const uint4*>(&tu[0]);\n\
             \x20               *reinterpret_cast<uint4*>(&sBu[r][c16+8u]) = *reinterpret_cast<const uint4*>(&tu[8]);\n\
             \x20           }} else {{\n\
             \x20               uint4 z = {{0,0,0,0}};\n\
             \x20               *reinterpret_cast<uint4*>(&sB[r][c16]) = z; *reinterpret_cast<uint4*>(&sB[r][c16+8u]) = z;\n\
             \x20               *reinterpret_cast<uint4*>(&sBu[r][c16]) = z; *reinterpret_cast<uint4*>(&sBu[r][c16+8u]) = z;\n\
             \x20           }}\n\
             \x20       }}\n\
             \x20       __syncthreads();\n\
             \x20       #pragma unroll\n\
             \x20       for (uint32_t ks = 0u; ks < 32u; ks += 16u) {{\n\
             \x20           laminar_rocm::int16x8_t ra[2], rbg[2], rbu[2];\n\
             \x20           #pragma unroll\n\
             \x20           for (int mi = 0; mi < 2; ++mi) {{ uint4 v = *reinterpret_cast<const uint4*>(&sA[wm*32u + mi*16u + l_idx][ks + l_half*8u]); __builtin_memcpy(&ra[mi], &v, 16); }}\n\
             \x20           #pragma unroll\n\
             \x20           for (int ni = 0; ni < 2; ++ni) {{\n\
             \x20               uint4 vg = *reinterpret_cast<const uint4*>(&sB[wn*32u + ni*16u + l_idx][ks + l_half*8u]); __builtin_memcpy(&rbg[ni], &vg, 16);\n\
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
    } else {
        let _ = writeln!(
            out,
            "    laminar_rocm::float8_t acc[2][2];\n\
             \x20   #pragma unroll\n\
             \x20   for (int i = 0; i < 2; ++i)\n\
             \x20   #pragma unroll\n\
             \x20   for (int j = 0; j < 2; ++j) acc[i][j] = {{0,0,0,0,0,0,0,0}};\n\
             \x20   for (uint32_t k0 = 0u; k0 < k; k0 += 32u) {{\n\
             \x20       #pragma unroll\n\
             \x20       for (int s = 0; s < 2; ++s) {{\n\
             \x20           uint32_t v = tid + static_cast<uint32_t>(s) * 128u;\n\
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
             \x20           laminar_rocm::int16x8_t ra[2], rb[2];\n\
             \x20           #pragma unroll\n\
             \x20           for (int mi = 0; mi < 2; ++mi) {{ uint4 v = *reinterpret_cast<const uint4*>(&sA[wm*32u + mi*16u + l_idx][ks + l_half*8u]); __builtin_memcpy(&ra[mi], &v, 16); }}\n\
             \x20           #pragma unroll\n\
             \x20           for (int ni = 0; ni < 2; ++ni) {{ uint4 v = *reinterpret_cast<const uint4*>(&sB[wn*32u + ni*16u + l_idx][ks + l_half*8u]); __builtin_memcpy(&rb[ni], &v, 16); }}\n\
             \x20           #pragma unroll\n\
             \x20           for (int mi = 0; mi < 2; ++mi)\n\
             \x20   #pragma unroll\n\
             \x20           for (int ni = 0; ni < 2; ++ni)\n\
             \x20               acc[mi][ni] = laminar_rocm::wmma_bf16_16x16x16(ra[mi], rb[ni], acc[mi][ni]);\n\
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
             \x20               if (r < m) y[static_cast<uint64_t>(r) * n + c] = laminar_rocm::f32_to_bf16(acc[mi][ni][i] * gs2);\n\
             \x20           }}\n\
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

fn emit_u32_bf16_gemm_rocm(
    out: &mut String,
    sym: &str,
    spec: &TiledGemmSpec,
    sig: &str,
) -> ([u32; 3], [u32; 3]) {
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
