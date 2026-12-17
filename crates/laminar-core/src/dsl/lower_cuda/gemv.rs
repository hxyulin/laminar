//! Quantized decode GEMV and fused SwiGLU CUDA codegen.

use std::fmt::Write as _;

use crate::dsl::{
    epilogue::{EpilogueContext, EpilogueRequirements, emit_cuda_epilogue},
    schedule::{
        KReductionOrder, LoadPolicy, MmaInst, PdlTrigger, ReduceScope, StagingMode, TargetArch,
    },
    spec::{ArgRole, KernelProgram, QuantEncoding},
};

use super::{
    cluster_attr, launch_bounds_attr, moe::emit_qwen4_experts_gate_up_nvfp4_decode, ptr_param,
};

/// Emits a zero-weight-SMEM register-direct Tensor Core (`mma_bf16_m16n8k16`) small-M GEMV
/// kernel for FP8 E4M3 or BF16 weights with BF16 activations.
///
/// Preloads weight `uint4` chunks directly into warp registers ahead of `pdl_wait()`, feeds
/// `mma.sync.aligned.m16n8k16` directly from registers without weight SMEM or `LDS.128`, and
/// reduces across K-warps with an explicit balanced binary pairwise tree (`RowInvariantTree`)
/// so `B=1` and `B=4`/`W=2..8` stay 0-ULP bit-exact.
#[expect(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    reason = "First-class register-direct zero-SMEM MMA GEMV emitter with row-invariant reduction tree."
)]
fn emit_quant_gemv_mma_reg_direct(
    out: &mut String,
    sym: &str,
    m: usize,
    k: usize,
    weight_enc: QuantEncoding,
    out_enc: QuantEncoding,
    program: &KernelProgram,
    is_sm89: bool,
    pdl_enabled: bool,
    req: EpilogueRequirements,
) -> [u32; 3] {
    let sched = &program.schedule;
    let warps = (sched.block_threads / 32).max(1);
    let k_nt = (sched.tile_n / 8).clamp(1, 2);
    let split_k = sched.split_k.max(1);
    let k_per_split = (k as u32).div_ceil(split_k);
    let k_per_warp = k_per_split.div_ceil(warps);
    let is_fp8 = weight_enc == QuantEncoding::Fp8E4m3;
    let row_invariant = sched.k_reduce == KReductionOrder::RowInvariantTree;

    let grid_x = (m as u32).div_ceil(16);
    let grid_y = 1u32;
    let grid_z = split_k;

    let w_ty = weight_enc.cuda_storage_type();
    let effective_out_enc = req.quantize_out.unwrap_or(out_enc);
    let out_ty = if req.split_k_atomic_add {
        "float"
    } else {
        effective_out_enc.cuda_storage_type()
    };

    let mut params = vec![
        ptr_param(w_ty, "w", ArgRole::ReadOnlyWeight, true, pdl_enabled),
        ptr_param(
            "float",
            "w_scales",
            ArgRole::ReadOnlyWeight,
            true,
            pdl_enabled,
        ),
        ptr_param(
            "__nv_bfloat16",
            "x",
            ArgRole::ActivationIn,
            true,
            pdl_enabled,
        ),
        ptr_param(out_ty, "out", ArgRole::Output, false, pdl_enabled),
    ];
    if req.needs_bias {
        params.push(ptr_param(
            "float",
            "bias",
            ArgRole::ReadOnlyWeight,
            true,
            pdl_enabled,
        ));
    }
    params.push("int M".to_owned());
    params.push("int K".to_owned());
    params.push("int rows".to_owned());
    params.push("int pdl_active".to_owned());

    let reduce_fn_body = if row_invariant && warps == 8 {
        "return ((s_red[0][reg][lane] + s_red[1][reg][lane]) +\n\
                 (s_red[2][reg][lane] + s_red[3][reg][lane])) +\n\
                ((s_red[4][reg][lane] + s_red[5][reg][lane]) +\n\
                 (s_red[6][reg][lane] + s_red[7][reg][lane]));"
            .to_owned()
    } else if row_invariant && warps == 4 {
        "return (s_red[0][reg][lane] + s_red[1][reg][lane]) +\n\
                (s_red[2][reg][lane] + s_red[3][reg][lane]);"
            .to_owned()
    } else {
        format!(
            "float acc_sum = s_red[0][reg][lane];\n\
             #pragma unroll\n\
             for (int rw = 1; rw < {warps}; ++rw) {{ acc_sum += s_red[rw][reg][lane]; }}\n\
             return acc_sum;"
        )
    };

    let pdl_wait_stmt = if pdl_enabled {
        "if (pdl_active) { siphon_dsl::pdl_wait(); }\n    siphon_dsl::pdl_trigger();"
    } else {
        "(void)pdl_active;"
    };

    // Number of 64-element FP8 chunks (or 32-element BF16 chunks) processed per warp.
    let fp8_chunks = (k_per_warp / 64).max(1);
    let bf16_chunks = (k_per_warp / 32).max(1);

    let _ = writeln!(
        out,
        "\n// Zero-SMEM register-direct mma_bf16_m16n8k16 small-M GEMV (row_invariant_tree={row_invariant}, kNT={k_nt}, warps={warps})\n\
         extern \"C\" __global__ {}{}\n\
         void {sym}(\n    {}\n) {{\n\
             constexpr int kWarps = {warps};\n\
             constexpr int kNT = {k_nt};\n\
             constexpr int kSplitK = {split_k};\n\
             constexpr int kDefaultM = {m};\n\
             constexpr int kDefaultK = {k};\n\
             (void)kDefaultM; (void)kDefaultK;\n\
             const int m0 = static_cast<int>(blockIdx.x) * 16;\n\
             const int row_base = static_cast<int>(blockIdx.y) * (kNT * 8);\n\
             const int sp = static_cast<int>(blockIdx.z);\n\
             const int tid = static_cast<int>(threadIdx.x);\n\
             const int warp = tid >> 5;\n\
             const int lane = tid & 31;\n\
             const int g = lane >> 2;\n\
             const int t = lane & 3;\n\
             const int out_ra = m0 + g;\n\
             const int out_rb = m0 + g + 8;\n\
             const int clamped_ra = (out_ra < M) ? out_ra : (M - 1);\n\
             const int clamped_rb = (out_rb < M) ? out_rb : (M - 1);\n\
             const uint64_t pol = siphon_dsl::evict_first_policy();\n\
             const int k_split_len = K / kSplitK;\n\
             const int k_warp_len = k_split_len / kWarps;\n\
             const int k_warp_base = sp * k_split_len + warp * k_warp_len;",
        cluster_attr(sched, is_sm89),
        launch_bounds_attr(sched),
        params.join(",\n    "),
    );

    if is_fp8 {
        let _ = writeln!(
            out,
            "    constexpr int kChunks = {fp8_chunks};\n\
             const uint8_t* ra_ptr = w + static_cast<uint64_t>(clamped_ra) * K + k_warp_base + t * 16;\n\
             const uint8_t* rb_ptr = w + static_cast<uint64_t>(clamped_rb) * K + k_warp_base + t * 16;\n\
             uint4 wa[kChunks], wb[kChunks];\n\
             #pragma unroll\n\
             for (int j = 0; j < kChunks; ++j) {{\n\
                 wa[j] = (j == 0) ? siphon_dsl::load_weight_u4_evict(ra_ptr + j * 64, pol)\n\
                                  : siphon_dsl::load_weight_u4(ra_ptr + j * 64);\n\
                 wb[j] = (j == 0) ? siphon_dsl::load_weight_u4_evict(rb_ptr + j * 64, pol)\n\
                                  : siphon_dsl::load_weight_u4(rb_ptr + j * 64);\n\
             }}\n\
             const float sc_a = (w_scales != nullptr && warp < kNT) ? __ldg(w_scales + clamped_ra) : 1.0f;\n\
             const float sc_b = (w_scales != nullptr && warp < kNT) ? __ldg(w_scales + clamped_rb) : 1.0f;\n\
             {pdl_wait_stmt}\n\
             const uint4* xv4[kNT];\n\
             bool live[kNT];\n\
             #pragma unroll\n\
             for (int nt = 0; nt < kNT; ++nt) {{\n\
                 const int r_idx = row_base + nt * 8 + g;\n\
                 live[nt] = r_idx < rows;\n\
                 xv4[nt] = live[nt] ? reinterpret_cast<const uint4*>(x + static_cast<uint64_t>(r_idx) * K) : nullptr;\n\
             }}\n\
             float acc[kNT][4];\n\
             #pragma unroll\n\
             for (int nt = 0; nt < kNT; ++nt) {{\n\
                 acc[nt][0] = 0.0f; acc[nt][1] = 0.0f; acc[nt][2] = 0.0f; acc[nt][3] = 0.0f;\n\
             }}\n\
             const int x_u4_base = (k_warp_base >> 3) + t * 2;\n\
             #pragma unroll\n\
             for (int j = 0; j < kChunks; ++j) {{\n\
                 const int x_off = x_u4_base + j * 8;\n\
                 uint4 xa[kNT], xb[kNT];\n\
                 #pragma unroll\n\
                 for (int nt = 0; nt < kNT; ++nt) {{\n\
                     xa[nt] = live[nt] ? xv4[nt][x_off] : make_uint4(0u, 0u, 0u, 0u);\n\
                     xb[nt] = live[nt] ? xv4[nt][x_off + 1] : make_uint4(0u, 0u, 0u, 0u);\n\
                 }}\n\
                 const uint32_t aw[4] = {{wa[j].x, wa[j].y, wa[j].z, wa[j].w}};\n\
                 const uint32_t bw[4] = {{wb[j].x, wb[j].y, wb[j].z, wb[j].w}};\n\
                 #pragma unroll\n\
                 for (int q = 0; q < 4; ++q) {{\n\
                     const uint32_t a0 = siphon_dsl::e4m3x2_to_bf16x2(aw[q] & 0xffffu);\n\
                     const uint32_t a1 = siphon_dsl::e4m3x2_to_bf16x2(bw[q] & 0xffffu);\n\
                     const uint32_t a2 = siphon_dsl::e4m3x2_to_bf16x2(aw[q] >> 16);\n\
                     const uint32_t a3 = siphon_dsl::e4m3x2_to_bf16x2(bw[q] >> 16);\n\
                     #pragma unroll\n\
                     for (int nt = 0; nt < kNT; ++nt) {{\n\
                         const uint32_t x0 = (q == 0) ? xa[nt].x : (q == 1) ? xa[nt].z : (q == 2) ? xb[nt].x : xb[nt].z;\n\
                         const uint32_t x1 = (q == 0) ? xa[nt].y : (q == 1) ? xa[nt].w : (q == 2) ? xb[nt].y : xb[nt].w;\n\
                         siphon_dsl::mma_bf16_m16n8k16(acc[nt], a0, a1, a2, a3, x0, x1);\n\
                     }}\n\
                 }}\n\
             }}"
        );
    } else {
        let _ = writeln!(
            out,
            "    constexpr int kChunks = {bf16_chunks};\n\
             const uint4* ra_ptr = reinterpret_cast<const uint4*>(w + static_cast<uint64_t>(clamped_ra) * K) + (k_warp_base >> 3) + t;\n\
             const uint4* rb_ptr = reinterpret_cast<const uint4*>(w + static_cast<uint64_t>(clamped_rb) * K) + (k_warp_base >> 3) + t;\n\
             uint4 wa[kChunks], wb[kChunks];\n\
             #pragma unroll\n\
             for (int j = 0; j < kChunks; ++j) {{\n\
                 wa[j] = (j == 0) ? siphon_dsl::load_weight_u4_evict(ra_ptr + j * 4, pol)\n\
                                  : siphon_dsl::load_weight_u4(ra_ptr + j * 4);\n\
                 wb[j] = (j == 0) ? siphon_dsl::load_weight_u4_evict(rb_ptr + j * 4, pol)\n\
                                  : siphon_dsl::load_weight_u4(rb_ptr + j * 4);\n\
             }}\n\
             const float sc_a = (w_scales != nullptr && warp < kNT) ? __ldg(w_scales + clamped_ra) : 1.0f;\n\
             const float sc_b = (w_scales != nullptr && warp < kNT) ? __ldg(w_scales + clamped_rb) : 1.0f;\n\
             {pdl_wait_stmt}\n\
             const uint4* xv4[kNT];\n\
             bool live[kNT];\n\
             #pragma unroll\n\
             for (int nt = 0; nt < kNT; ++nt) {{\n\
                 const int r_idx = row_base + nt * 8 + g;\n\
                 live[nt] = r_idx < rows;\n\
                 xv4[nt] = live[nt] ? reinterpret_cast<const uint4*>(x + static_cast<uint64_t>(r_idx) * K) : nullptr;\n\
             }}\n\
             float acc[kNT][4];\n\
             #pragma unroll\n\
             for (int nt = 0; nt < kNT; ++nt) {{\n\
                 acc[nt][0] = 0.0f; acc[nt][1] = 0.0f; acc[nt][2] = 0.0f; acc[nt][3] = 0.0f;\n\
             }}\n\
             const int x_u4_base = (k_warp_base >> 3) + t;\n\
             #pragma unroll\n\
             for (int j = 0; j < kChunks; ++j) {{\n\
                 const int x_off = x_u4_base + j * 4;\n\
                 #pragma unroll\n\
                 for (int nt = 0; nt < kNT; ++nt) {{\n\
                     const uint4 xv = live[nt] ? xv4[nt][x_off] : make_uint4(0u, 0u, 0u, 0u);\n\
                     siphon_dsl::mma_bf16_m16n8k16(acc[nt], wa[j].x, wb[j].x, wa[j].y, wb[j].y, xv.x, xv.y);\n\
                     siphon_dsl::mma_bf16_m16n8k16(acc[nt], wa[j].z, wb[j].z, wa[j].w, wb[j].w, xv.z, xv.w);\n\
                 }}\n\
             }}"
        );
    }

    let store_stmt = |row_expr: &str, col_expr: &str, val_expr: &str| -> String {
        if req.split_k_atomic_add {
            format!(
                "atomicAdd(&out[static_cast<uint64_t>({row_expr}) * M + ({col_expr})], {val_expr});"
            )
        } else {
            match effective_out_enc {
                QuantEncoding::Bf16 => format!(
                    "out[static_cast<uint64_t>({row_expr}) * M + ({col_expr})] = siphon_dsl::f32_to_bf16({val_expr});"
                ),
                QuantEncoding::F16 => format!(
                    "out[static_cast<uint64_t>({row_expr}) * M + ({col_expr})] = __float2half_rn({val_expr});"
                ),
                _ => format!(
                    "out[static_cast<uint64_t>({row_expr}) * M + ({col_expr})] = {val_expr};"
                ),
            }
        }
    };
    let s0a = store_stmt("tok0", "out_ra", "sum_k(nt * 4 + 0) * sc_a");
    let s0b = store_stmt("tok0", "out_rb", "sum_k(nt * 4 + 2) * sc_b");
    let s1a = store_stmt("tok1", "out_ra", "sum_k(nt * 4 + 1) * sc_a");
    let s1b = store_stmt("tok1", "out_rb", "sum_k(nt * 4 + 3) * sc_b");

    let _ = writeln!(
        out,
        "    __shared__ float s_red[kWarps][kNT * 4][32];\n\
         #pragma unroll\n\
         for (int nt = 0; nt < kNT; ++nt) {{\n\
             const int tok0 = row_base + nt * 8 + 2 * t;\n\
             const int tok1 = tok0 + 1;\n\
             if (tok0 < rows) {{\n\
                 s_red[warp][nt * 4 + 0][lane] = acc[nt][0];\n\
                 s_red[warp][nt * 4 + 2][lane] = acc[nt][2];\n\
             }}\n\
             if (tok1 < rows) {{\n\
                 s_red[warp][nt * 4 + 1][lane] = acc[nt][1];\n\
                 s_red[warp][nt * 4 + 3][lane] = acc[nt][3];\n\
             }}\n\
         }}\n\
         __syncthreads();\n\
         if (warp < kNT) {{\n\
             const int nt = warp;\n\
             const int tok0 = row_base + nt * 8 + 2 * t;\n\
             const int tok1 = tok0 + 1;\n\
             auto sum_k = [&](int reg) -> float {{\n\
                 {reduce_fn_body}\n\
             }};\n\
             if (tok0 < rows) {{\n\
                 if (out_ra < M) {{ {s0a} }}\n\
                 if (out_rb < M) {{ {s0b} }}\n\
             }}\n\
             if (tok1 < rows) {{\n\
                 if (out_ra < M) {{ {s1a} }}\n\
                 if (out_rb < M) {{ {s1b} }}\n\
             }}\n\
         }}\n\
         }}"
    );

    [grid_x, grid_y, grid_z]
}

#[expect(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    reason = "Passes unpacked KernelBody::QuantGemv fields directly for clear CUDA codegen."
)]
pub(super) fn emit_quant_gemv(
    out: &mut String,
    sym: &str,
    m: usize,
    k: usize,
    weight_enc: QuantEncoding,
    act_enc: QuantEncoding,
    out_enc: QuantEncoding,
    grouped_experts: Option<usize>,
    program: &KernelProgram,
    is_sm89: bool,
    pdl_enabled: bool,
    req: EpilogueRequirements,
) -> [u32; 3] {
    let sched = &program.schedule;
    if sched.staging == StagingMode::RegisterDirect
        && sched.mma == MmaInst::CudaM16n8k16Bf16
        && matches!(weight_enc, QuantEncoding::Fp8E4m3 | QuantEncoding::Bf16)
        && act_enc == QuantEncoding::Bf16
        && grouped_experts.is_none()
    {
        return emit_quant_gemv_mma_reg_direct(
            out,
            sym,
            m,
            k,
            weight_enc,
            out_enc,
            program,
            is_sm89,
            pdl_enabled,
            req,
        );
    }
    let warps = sched.block_threads / 32;
    let rows_per_block = warps * sched.rows_per_warp;
    let cluster_size = match sched.reduce_scope {
        ReduceScope::Cluster { size } if !is_sm89 => Some(size),
        _ => None,
    };
    let grid_x = (m as u32).div_ceil(rows_per_block) * u32::from(cluster_size.unwrap_or(1));
    let grid_y = grouped_experts.unwrap_or(1) as u32;
    let grid_z = if cluster_size.is_some() {
        1
    } else {
        sched.split_k.max(1)
    };
    let use_global_split_k = cluster_size.is_none() && grid_z > 1;
    let splitk_max_m = m.max(1);
    let splitk_max_y = (grid_y as usize).max(1);
    let splitk_total_rows = splitk_max_m.saturating_mul(splitk_max_y);
    let splitk_partials_len = splitk_total_rows.saturating_mul(grid_z as usize);
    let splitk_barriers_len = (grid_x as usize)
        .max(1)
        .saturating_mul(splitk_max_y)
        .saturating_mul((warps as usize).max(1));

    let w_ty = weight_enc.cuda_storage_type();
    let act_ty = act_enc.cuda_storage_type();
    let effective_out_enc = req.quantize_out.unwrap_or(out_enc);
    let out_ty = if req.split_k_atomic_add || req.weighted_scatter_add {
        "float"
    } else {
        effective_out_enc.cuda_storage_type()
    };

    let mut params = vec![
        ptr_param(w_ty, "w", ArgRole::ReadOnlyWeight, true, pdl_enabled),
        ptr_param(
            "uint8_t",
            "w_scales",
            ArgRole::ReadOnlyWeight,
            true,
            pdl_enabled,
        ),
        ptr_param(
            "float",
            "w_outer",
            ArgRole::ReadOnlyWeight,
            true,
            pdl_enabled,
        ),
        ptr_param(act_ty, "x", ArgRole::ActivationIn, true, pdl_enabled),
        ptr_param(out_ty, "out", ArgRole::Output, false, pdl_enabled),
    ];
    if req.needs_residual {
        params.push(ptr_param(
            act_ty,
            "residual",
            ArgRole::ActivationIn,
            true,
            pdl_enabled,
        ));
    }
    if req.needs_bias {
        params.push(ptr_param(
            "float",
            "bias",
            ArgRole::ReadOnlyWeight,
            true,
            pdl_enabled,
        ));
    }
    if req.quantize_out == Some(QuantEncoding::Mxfp8) {
        params.push(ptr_param(
            "uint8_t",
            "out_scales",
            ArgRole::Output,
            false,
            pdl_enabled,
        ));
    }
    if grouped_experts.is_some() {
        params.push(ptr_param(
            "int32_t",
            "expert_ids",
            ArgRole::Metadata,
            true,
            pdl_enabled,
        ));
    }
    if req.weighted_scatter_add {
        params.push(ptr_param(
            "float",
            "expert_weights",
            ArgRole::Metadata,
            true,
            pdl_enabled,
        ));
    }
    params.push("int M".to_owned());
    params.push("int K".to_owned());
    params.push("int pdl_active".to_owned());

    let low_reg_mode = sched.occupancy.max_registers.is_some_and(|r| r <= 64);
    let preload = if pdl_enabled && sched.pdl.wait_after_preload {
        if low_reg_mode {
            1
        } else {
            sched.preload_stages.max(1)
        }
    } else {
        0
    };
    let load_call = match sched.load_policy {
        LoadPolicy::EvictFirstL2 => "siphon_dsl::load_weight_evict(w_vec + idx, l2_policy)",
        LoadPolicy::StreamingCs => "siphon_dsl::load_weight_stream(w_vec + idx)",
        LoadPolicy::CachedCa | LoadPolicy::CpAsync | LoadPolicy::TmaBulk => {
            "siphon_dsl::load_weight_ca(w_vec + idx)"
        }
    };

    if use_global_split_k {
        let _ = writeln!(
            out,
            "\n// Self-contained single-pass global split-K reduction workspace (zero-init .bss,\n\
             // deterministic summation across k_split_id=0..split_k, barrier reset by final CTA).\n\
             static __device__ float {sym}_splitk_partials[{splitk_partials_len}];\n\
             static __device__ uint32_t {sym}_splitk_barriers[{splitk_barriers_len}];"
        );
    }

    let _ = writeln!(
        out,
        "\nextern \"C\" __global__ {}{}\nvoid {sym}(\n    {}\n) {{",
        cluster_attr(sched, is_sm89),
        launch_bounds_attr(sched),
        params.join(",\n    ")
    );
    let _ = writeln!(
        out,
        "    constexpr int kBlockThreads = {};\n\
         constexpr int kWarps = kBlockThreads / 32;\n\
         constexpr int kRowsPerWarp = {};\n\
         constexpr int kPreloadStages = {preload};\n\
         constexpr int kDefaultM = {m};\n\
         constexpr int kDefaultK = {k};\n\
         (void)kWarps;\n\
         (void)kDefaultM;\n\
         (void)kDefaultK;\n\
         const int lane = static_cast<int>(threadIdx.x) & 31;\n\
         const int warp = static_cast<int>(threadIdx.x) >> 5;",
        sched.block_threads, sched.rows_per_warp
    );

    let cluster_guard = cluster_size.map(|sz| {
        if sz > 8 {
            "!SIPHON_SM89 && SIPHON_CLUSTER16"
        } else {
            "!SIPHON_SM89"
        }
    });

    if let (Some(csize), Some(cguard)) = (cluster_size, cluster_guard) {
        let _ = writeln!(
            out,
            "#if {cguard}\n\
             constexpr int kClusterSize = {csize};\n\
             const int cluster_rank = static_cast<int>(siphon_dsl::cluster_cta_rank());\n\
             const int cluster_id = static_cast<int>(blockIdx.x) / kClusterSize;\n\
             const int row_base = (cluster_id * kWarps + warp) * kRowsPerWarp;\n\
             const int k_split_id = cluster_rank;\n\
             const int k_splits = kClusterSize;\n\
             __shared__ float cluster_partials[kWarps * kRowsPerWarp];\n\
             #else\n\
             const int row_base = (static_cast<int>(blockIdx.x) * kWarps + warp) * kRowsPerWarp;\n\
             const int k_split_id = static_cast<int>(blockIdx.z);\n\
             const int k_splits = static_cast<int>(gridDim.z);\n\
             #endif"
        );
    } else {
        let _ = writeln!(
            out,
            "    const int row_base = (static_cast<int>(blockIdx.x) * kWarps + warp) * kRowsPerWarp;\n\
             const int k_split_id = static_cast<int>(blockIdx.z);\n\
             const int k_splits = static_cast<int>(gridDim.z);"
        );
    }

    if grouped_experts.is_some() {
        let _ = writeln!(
            out,
            "    const int expert_slot = static_cast<int>(blockIdx.y);\n\
             const int expert_id = expert_ids ? expert_ids[expert_slot] : expert_slot;\n\
             const size_t expert_row_offset = static_cast<size_t>(expert_id) * static_cast<size_t>(M);"
        );
    } else {
        let _ = writeln!(out, "    const size_t expert_row_offset = 0;");
    }

    if sched.load_policy == LoadPolicy::EvictFirstL2 {
        let _ = writeln!(
            out,
            "    const uint64_t l2_policy = siphon_dsl::evict_first_policy();"
        );
    }

    let row_bytes_expr = match weight_enc {
        QuantEncoding::Nvfp4 | QuantEncoding::Int4G32 | QuantEncoding::Int4G64 => {
            "static_cast<size_t>(K) / 2"
        }
        QuantEncoding::Fp8E4m3 | QuantEncoding::Mxfp8 | QuantEncoding::Int8 | QuantEncoding::U8 => {
            "static_cast<size_t>(K)"
        }
        QuantEncoding::Bf16 | QuantEncoding::F16 => "static_cast<size_t>(K) * 2",
        QuantEncoding::F64
        | QuantEncoding::F32
        | QuantEncoding::U16
        | QuantEncoding::I32
        | QuantEncoding::U32
        | QuantEncoding::I64
        | QuantEncoding::U64 => "static_cast<size_t>(K) * 4",
    };

    let _ = writeln!(
        out,
        "    const size_t row_bytes = {row_bytes_expr};\n\
         const int vecs_per_row = static_cast<int>(row_bytes / 16);\n\
         const int vec_begin = (vecs_per_row * k_split_id) / k_splits;\n\
         const int vec_end = (vecs_per_row * (k_split_id + 1)) / k_splits;\n\
         (void)kPreloadStages;"
    );

    if preload > 0 {
        let _ = writeln!(
            out,
            "    // Stage 1: Preload read-only weight vectors & outer scale BEFORE pdl_wait().\n\
             uint4 w_preload[kRowsPerWarp][kPreloadStages];\n\
             float outer_preload[kRowsPerWarp];\n\
             #pragma unroll\n\
             for (int r = 0; r < kRowsPerWarp; ++r) {{\n\
                 const int row = row_base + r;\n\
                 const bool live = row < M;\n\
                 const uint8_t* w_row_bytes = reinterpret_cast<const uint8_t*>(w) + (expert_row_offset + static_cast<size_t>(live ? row : 0)) * row_bytes;\n\
                 const uint4* w_vec = reinterpret_cast<const uint4*>(w_row_bytes);\n\
                 outer_preload[r] = (live && w_outer != nullptr) ? w_outer[expert_row_offset + static_cast<size_t>(row)] : 1.0f;\n\
                 #pragma unroll\n\
                 for (int s = 0; s < kPreloadStages; ++s) {{\n\
                     const int idx = vec_begin + s * 32 + lane;\n\
                     w_preload[r][s] = (live && idx < vec_end) ? {load_call} : make_uint4(0, 0, 0, 0);\n\
                 }}\n\
             }}"
        );
    }

    if pdl_enabled && sched.pdl.wait_after_preload {
        let _ = writeln!(
            out,
            "\n    // Branch-guarded pdl_wait() prevents ptxas from hoisting wait ahead of weight preloads.\n\
             if (pdl_active) {{\n\
                 siphon_dsl::pdl_wait();\n\
             }}"
        );
    } else {
        let _ = writeln!(out, "    (void)pdl_active;");
    }

    if pdl_enabled && matches!(sched.pdl.trigger, PdlTrigger::EarlyStage(_)) {
        let _ = writeln!(out, "    siphon_dsl::pdl_trigger();");
    }

    let use_int8_smem = weight_enc == QuantEncoding::Int8 && act_enc == QuantEncoding::Int8;
    let use_bf16_x_smem = act_enc == QuantEncoding::Bf16
        && matches!(
            weight_enc,
            QuantEncoding::Bf16
                | QuantEncoding::Fp8E4m3
                | QuantEncoding::Mxfp8
                | QuantEncoding::Int8
        );
    let use_h2_x_smem = matches!(weight_enc, QuantEncoding::Nvfp4 | QuantEncoding::Int4G32);
    // Stage activation x into shared memory AFTER pdl_wait() (vectorized uint4/float4 when aligned).
    let x_smem_decl_and_load = if use_int8_smem {
        "extern __shared__ __align__(16) int8_t x_smem_i8[];\n\
         if ((K & 15) == 0) {\n\
             const int k_vecs = K >> 4;\n\
             const uint4* xv = reinterpret_cast<const uint4*>(x);\n\
             uint4* xs = reinterpret_cast<uint4*>(x_smem_i8);\n\
             for (int v = static_cast<int>(threadIdx.x); v < k_vecs; v += kBlockThreads) {\n\
                 xs[v] = xv[v];\n\
             }\n\
         } else {\n\
             for (int i = static_cast<int>(threadIdx.x); i < K; i += kBlockThreads) {\n\
                 x_smem_i8[i] = x[i];\n\
             }\n\
         }"
    } else if use_h2_x_smem {
        match act_enc {
            QuantEncoding::Bf16 => {
                "extern __shared__ __align__(16) __half2 x_smem_h2[];\n\
                 if ((K & 7) == 0) {\n\
                     const int k_vecs = K >> 3;\n\
                     const uint4* xv = reinterpret_cast<const uint4*>(x);\n\
                     uint4* xs = reinterpret_cast<uint4*>(x_smem_h2);\n\
                     for (int v = static_cast<int>(threadIdx.x); v < k_vecs; v += kBlockThreads) {\n\
                         const uint4 raw = xv[v];\n\
                         const __half2 h0 = __floats2half2_rn(siphon_dsl::bf16_lo(raw.x), siphon_dsl::bf16_hi(raw.x));\n\
                         const __half2 h1 = __floats2half2_rn(siphon_dsl::bf16_lo(raw.y), siphon_dsl::bf16_hi(raw.y));\n\
                         const __half2 h2 = __floats2half2_rn(siphon_dsl::bf16_lo(raw.z), siphon_dsl::bf16_hi(raw.z));\n\
                         const __half2 h3 = __floats2half2_rn(siphon_dsl::bf16_lo(raw.w), siphon_dsl::bf16_hi(raw.w));\n\
                         xs[v] = make_uint4(*reinterpret_cast<const uint32_t*>(&h0), *reinterpret_cast<const uint32_t*>(&h1),\n\
                                            *reinterpret_cast<const uint32_t*>(&h2), *reinterpret_cast<const uint32_t*>(&h3));\n\
                     }\n\
                 } else {\n\
                     for (int i = static_cast<int>(threadIdx.x); i < (K >> 1); i += kBlockThreads) {\n\
                         x_smem_h2[i] = __floats2half2_rn(siphon_dsl::load_act_f32(x, i * 2), siphon_dsl::load_act_f32(x, i * 2 + 1));\n\
                     }\n\
                 }"
            }
            QuantEncoding::F16 => {
                "extern __shared__ __align__(16) __half2 x_smem_h2[];\n\
                 if ((K & 7) == 0) {\n\
                     const int k_vecs = K >> 3;\n\
                     const uint4* xv = reinterpret_cast<const uint4*>(x);\n\
                     uint4* xs = reinterpret_cast<uint4*>(x_smem_h2);\n\
                     for (int v = static_cast<int>(threadIdx.x); v < k_vecs; v += kBlockThreads) {\n\
                         xs[v] = xv[v];\n\
                     }\n\
                 } else {\n\
                     for (int i = static_cast<int>(threadIdx.x); i < (K >> 1); i += kBlockThreads) {\n\
                         x_smem_h2[i] = __floats2half2_rn(siphon_dsl::load_act_f32(x, i * 2), siphon_dsl::load_act_f32(x, i * 2 + 1));\n\
                     }\n\
                 }"
            }
            _ => {
                "extern __shared__ __align__(16) __half2 x_smem_h2[];\n\
                 for (int i = static_cast<int>(threadIdx.x); i < (K >> 1); i += kBlockThreads) {\n\
                     x_smem_h2[i] = __floats2half2_rn(siphon_dsl::load_act_f32(x, i * 2), siphon_dsl::load_act_f32(x, i * 2 + 1));\n\
                 }"
            }
        }
    } else if use_bf16_x_smem {
        "extern __shared__ __align__(16) uint16_t x_smem_bf16[];\n\
         if ((K & 7) == 0) {\n\
             const int k_vecs = K >> 3;\n\
             const uint4* xv = reinterpret_cast<const uint4*>(x);\n\
             uint4* xs = reinterpret_cast<uint4*>(x_smem_bf16);\n\
             for (int v = static_cast<int>(threadIdx.x); v < k_vecs; v += kBlockThreads) {\n\
                 xs[v] = xv[v];\n\
             }\n\
         } else {\n\
             const uint16_t* xu = reinterpret_cast<const uint16_t*>(x);\n\
             for (int i = static_cast<int>(threadIdx.x); i < K; i += kBlockThreads) {\n\
                 x_smem_bf16[i] = xu[i];\n\
             }\n\
         }"
    } else {
        match act_enc {
            QuantEncoding::Bf16 => {
                "extern __shared__ float x_smem[];\n\
                 if ((K & 7) == 0) {\n\
                     const int k_vecs = K >> 3;\n\
                     const uint4* xv = reinterpret_cast<const uint4*>(x);\n\
                     float4* xs = reinterpret_cast<float4*>(x_smem);\n\
                     for (int v = static_cast<int>(threadIdx.x); v < k_vecs; v += kBlockThreads) {\n\
                         const uint4 raw = xv[v];\n\
                         xs[v * 2] = make_float4(siphon_dsl::bf16_lo(raw.x), siphon_dsl::bf16_hi(raw.x),\n\
                                                 siphon_dsl::bf16_lo(raw.y), siphon_dsl::bf16_hi(raw.y));\n\
                         xs[v * 2 + 1] = make_float4(siphon_dsl::bf16_lo(raw.z), siphon_dsl::bf16_hi(raw.z),\n\
                                                     siphon_dsl::bf16_lo(raw.w), siphon_dsl::bf16_hi(raw.w));\n\
                     }\n\
                 } else {\n\
                     for (int i = static_cast<int>(threadIdx.x); i < K; i += kBlockThreads) {\n\
                         x_smem[i] = siphon_dsl::load_act_f32(x, i);\n\
                     }\n\
                 }"
            }
            QuantEncoding::F32 => {
                "extern __shared__ float x_smem[];\n\
                 if ((K & 3) == 0) {\n\
                     const int k_vecs = K >> 2;\n\
                     const float4* xv = reinterpret_cast<const float4*>(x);\n\
                     float4* xs = reinterpret_cast<float4*>(x_smem);\n\
                     for (int v = static_cast<int>(threadIdx.x); v < k_vecs; v += kBlockThreads) {\n\
                         xs[v] = xv[v];\n\
                     }\n\
                 } else {\n\
                     for (int i = static_cast<int>(threadIdx.x); i < K; i += kBlockThreads) {\n\
                         x_smem[i] = siphon_dsl::load_act_f32(x, i);\n\
                     }\n\
                 }"
            }
            _ => {
                "extern __shared__ float x_smem[];\n\
                 for (int i = static_cast<int>(threadIdx.x); i < K; i += kBlockThreads) {\n\
                     x_smem[i] = siphon_dsl::load_act_f32(x, i);\n\
                 }"
            }
        }
    };
    let outer_init = if preload == 0 {
        "    float outer_preload[kRowsPerWarp];\n"
    } else {
        ""
    };
    let outer_load_stmt = if preload == 0 {
        "        outer_preload[r] = (row_live[r] && w_outer != nullptr) ? w_outer[grow] : 1.0f;\n"
    } else {
        ""
    };
    let _ = writeln!(
        out,
        "\n    // Stage 2: Load activation vector x into shared memory (only after pdl_wait).\n\
         {x_smem_decl_and_load}\n\
         __syncthreads();\n\
         \n\
         // Stage 3: Accumulate preloaded + streaming weight chunks, sharing x across kRowsPerWarp rows.\n\
         bool row_live[kRowsPerWarp];\n\
         float acc[kRowsPerWarp];\n\
{outer_init}\
         #pragma unroll\n\
         for (int r = 0; r < kRowsPerWarp; ++r) {{\n\
             const int row = row_base + r;\n\
             row_live[r] = row < M;\n\
             const size_t grow = expert_row_offset + static_cast<size_t>(row_live[r] ? row : 0);\n\
             (void)grow;\n\
{outer_load_stmt}\
             acc[r] = 0.0f;\n\
         }}"
    );

    // Inner dot product for preloaded chunks + remaining chunks (x loaded once per K-chunk, reused across rows).
    let stream_load_call = if weight_enc == QuantEncoding::Nvfp4 {
        match sched.load_policy {
            LoadPolicy::EvictFirstL2 => "siphon_dsl::load_weight_evict(w_row_ptr + idx, l2_policy)",
            LoadPolicy::StreamingCs => "siphon_dsl::load_weight_stream(w_row_ptr + idx)",
            LoadPolicy::CachedCa | LoadPolicy::CpAsync | LoadPolicy::TmaBulk => {
                "siphon_dsl::load_weight_ca(w_row_ptr + idx)"
            }
        }
    } else {
        let _ = writeln!(
            out,
            "    const uint4* w_rows[kRowsPerWarp];\n\
             #pragma unroll\n\
             for (int r = 0; r < kRowsPerWarp; ++r) {{\n\
                 const size_t grow = expert_row_offset + static_cast<size_t>(row_live[r] ? (row_base + r) : 0);\n\
                 w_rows[r] = reinterpret_cast<const uint4*>(reinterpret_cast<const uint8_t*>(w) + grow * row_bytes);\n\
             }}"
        );
        match sched.load_policy {
            LoadPolicy::EvictFirstL2 => "siphon_dsl::load_weight_evict(w_rows[r] + idx, l2_policy)",
            LoadPolicy::StreamingCs => "siphon_dsl::load_weight_stream(w_rows[r] + idx)",
            LoadPolicy::CachedCa | LoadPolicy::CpAsync | LoadPolicy::TmaBulk => {
                "siphon_dsl::load_weight_ca(w_rows[r] + idx)"
            }
        }
    };
    let stream = [CudaDotStream {
        w_sym: "w",
        scales_sym: "w_scales",
        acc: "acc",
        acc_i32: "acc_i32",
        w_base: "w_base_u8",
        sc_base: "sc_base_u8",
        sc_rows: "sc_rows",
        wv_arg: "wvs",
        pre_arr: "w_preload",
        row_ptr: "w_row_ptr",
        load_call: stream_load_call,
    }];
    emit_cuda_dot_chunk_body(
        out,
        weight_enc,
        &stream,
        "K",
        "vec_begin",
        "vec_end",
        preload,
        use_bf16_x_smem,
        use_int8_smem,
        weight_enc == QuantEncoding::Nvfp4,
        if low_reg_mode { 1 } else { 4 },
    );

    let scatter_w = if req.weighted_scatter_add {
        "expert_weights[static_cast<int>(blockIdx.y)]"
    } else {
        "1.0f"
    };
    let epilogue_ctx = EpilogueContext {
        acc: "val",
        gate: "val",
        outer_scale: "outer_scale",
        residual_expr: "siphon_dsl::load_act_f32(residual, out_idx)",
        bias_expr: "bias[out_idx]",
        scatter_weight: scatter_w,
        out_buf: "out",
        out_scale_buf: "out_scales",
        out_idx: "out_idx",
        default_out_enc: effective_out_enc,
        indent: "            ",
    };
    let epilogue_code = emit_cuda_epilogue(&program.epilogue, &epilogue_ctx);

    if let Some(cguard) = cluster_guard {
        let _ = writeln!(
            out,
            "    #pragma unroll\n\
             for (int r = 0; r < kRowsPerWarp; ++r) {{\n\
                 if (!row_live[r]) continue;\n\
                 const int row = row_base + r;\n\
                 float val = siphon_dsl::warp_reduce_sum(acc[r]);"
        );
        let _ = writeln!(
            out,
            "#if {cguard}\n\
             if (lane == 0) {{\n\
                 cluster_partials[warp * kRowsPerWarp + r] = val;\n\
             }}\n\
             #else\n\
             const float outer_scale = outer_preload[r];"
        );
        if pdl_enabled && matches!(sched.pdl.trigger, PdlTrigger::BeforeEpilogue) {
            let _ = writeln!(out, "        siphon_dsl::pdl_trigger();");
        }
        let _ = writeln!(
            out,
            "        if (lane == 0) {{\n\
                 const int out_idx = static_cast<int>(expert_row_offset) + row;"
        );
        out.push_str(&epilogue_code);
        let _ = writeln!(out, "        }}\n#endif\n    }}");

        let _ = writeln!(
            out,
            "#if {cguard}\n\
             // Stage 4: Cross-CTA DSMEM cluster split-K reduction via mapa.shared::cluster.u32.\n\
             __syncthreads();\n\
             siphon_dsl::cluster_barrier_arrive();\n\
             siphon_dsl::cluster_barrier_wait();\n\
             if (cluster_rank == 0) {{\n\
                 #pragma unroll\n\
                 for (int r = 0; r < kRowsPerWarp; ++r) {{\n\
                     const int row = row_base + r;\n\
                     if (row >= M) continue;\n\
                     const uint32_t partial_addr = siphon_dsl::smem_addr(&cluster_partials[warp * kRowsPerWarp + r]);\n\
                     const float peer_val = (lane < kClusterSize)\n\
                         ? siphon_dsl::ld_cluster_f32(partial_addr, static_cast<uint32_t>(lane))\n\
                         : 0.0f;\n\
                     float val = siphon_dsl::warp_reduce_sum(peer_val);\n\
                     const float outer_scale = outer_preload[r];"
        );
        if pdl_enabled && matches!(sched.pdl.trigger, PdlTrigger::BeforeEpilogue) {
            let _ = writeln!(out, "            siphon_dsl::pdl_trigger();");
        }
        let _ = writeln!(
            out,
            "            if (lane == 0) {{\n\
                 const int out_idx = static_cast<int>(expert_row_offset) + row;"
        );
        out.push_str(&epilogue_code);
        let _ = writeln!(
            out,
            "            }}\n\
                 }}\n\
             }}\n\
             siphon_dsl::cluster_barrier_arrive();\n\
             siphon_dsl::cluster_barrier_wait();\n\
             #endif"
        );
    } else if use_global_split_k {
        let _ = writeln!(
            out,
            "    // Stage 4: Self-contained single-pass global split-K reduction.\n\
             float partial_vals[kRowsPerWarp];\n\
             #pragma unroll\n\
             for (int r = 0; r < kRowsPerWarp; ++r) {{\n\
                 partial_vals[r] = row_live[r] ? siphon_dsl::warp_reduce_sum(acc[r]) : 0.0f;\n\
             }}\n\
             if (k_splits <= 1) {{\n\
                 #pragma unroll\n\
                 for (int r = 0; r < kRowsPerWarp; ++r) {{\n\
                     if (!row_live[r]) continue;\n\
                     const int row = row_base + r;\n\
                     float val = partial_vals[r];\n\
                     const float outer_scale = outer_preload[r];\n\
                     (void)outer_scale;\n\
                     if (lane == 0) {{\n\
                         const int out_idx = static_cast<int>(expert_row_offset) + row;"
        );
        out.push_str(&epilogue_code);
        let _ = writeln!(
            out,
            "                    }}\n\
                 }}\n\
             }} else if (row_live[0]) {{\n\
                 if (lane == 0) {{\n\
                     constexpr size_t kSplitKMaxSplits = {grid_z};\n\
                     constexpr size_t kSplitKMaxM = {splitk_max_m};\n\
                     constexpr size_t kSplitKTotalRows = {splitk_total_rows};\n\
                     constexpr size_t kSplitKMaxWarps = {splitk_barriers_len};\n\
                     const size_t splitk_slot_y = static_cast<size_t>(blockIdx.y);\n\
                     const size_t slot_base = splitk_slot_y * kSplitKMaxM;\n\
                     const size_t warp_slot = (splitk_slot_y * static_cast<size_t>(gridDim.x) + static_cast<size_t>(blockIdx.x)) * static_cast<size_t>(kWarps) + static_cast<size_t>(warp);\n\
                     if (warp_slot < kSplitKMaxWarps && static_cast<size_t>(k_split_id) < kSplitKMaxSplits) {{\n\
                         #pragma unroll\n\
                         for (int r = 0; r < kRowsPerWarp; ++r) {{\n\
                             if (!row_live[r]) continue;\n\
                             const size_t row_slot = slot_base + static_cast<size_t>(row_base + r);\n\
                             if (row_slot < kSplitKTotalRows) {{\n\
                                 const size_t idx = static_cast<size_t>(k_split_id) * kSplitKTotalRows + row_slot;\n\
                                 siphon_dsl::store_global_cg_f32(&{sym}_splitk_partials[idx], partial_vals[r]);\n\
                             }}\n\
                         }}\n\
                         __threadfence();\n\
                         const uint32_t arrived = atomicAdd(&{sym}_splitk_barriers[warp_slot], 1u) + 1u;\n\
                         if (arrived == static_cast<uint32_t>(k_splits)) {{\n\
                             #pragma unroll\n\
                             for (int r = 0; r < kRowsPerWarp; ++r) {{\n\
                                 if (!row_live[r]) continue;\n\
                                 const int row = row_base + r;\n\
                                 const size_t row_slot = slot_base + static_cast<size_t>(row);\n\
                                 float val = 0.0f;\n\
                                 if (row_slot < kSplitKTotalRows) {{\n\
                                     const int eff_splits = (k_splits <= static_cast<int>(kSplitKMaxSplits)) ? k_splits : static_cast<int>(kSplitKMaxSplits);\n\
                                     for (int s = 0; s < eff_splits; ++s) {{\n\
                                         const size_t idx = static_cast<size_t>(s) * kSplitKTotalRows + row_slot;\n\
                                         val += siphon_dsl::load_global_cg_f32(&{sym}_splitk_partials[idx]);\n\
                                     }}\n\
                                 }}\n\
                                 const float outer_scale = outer_preload[r];\n\
                                 (void)outer_scale;\n\
                                 const int out_idx = static_cast<int>(expert_row_offset) + row;"
        );
        out.push_str(&epilogue_code);
        let _ = writeln!(
            out,
            "                            }}\n\
                             atomicExch(&{sym}_splitk_barriers[warp_slot], 0u);\n\
                         }}\n\
                     }}\n\
                 }}\n\
             }}"
        );
        if pdl_enabled && matches!(sched.pdl.trigger, PdlTrigger::BeforeEpilogue) {
            let _ = writeln!(out, "    __syncthreads();\n    siphon_dsl::pdl_trigger();");
        }
    } else {
        let _ = writeln!(
            out,
            "    #pragma unroll\n\
             for (int r = 0; r < kRowsPerWarp; ++r) {{\n\
                 if (!row_live[r]) continue;\n\
                 const int row = row_base + r;\n\
                 float val = siphon_dsl::warp_reduce_sum(acc[r]);\n\
                 const float outer_scale = outer_preload[r];\n\
                 (void)outer_scale;"
        );
        if pdl_enabled && matches!(sched.pdl.trigger, PdlTrigger::BeforeEpilogue) {
            let _ = writeln!(out, "        siphon_dsl::pdl_trigger();");
        }
        let _ = writeln!(out, "        if (lane == 0) {{");
        let _ = writeln!(
            out,
            "            const int out_idx = static_cast<int>(expert_row_offset) + row;"
        );
        out.push_str(&epilogue_code);
        let _ = writeln!(out, "        }}");
        let _ = writeln!(out, "    }}");
    }

    if pdl_enabled && matches!(sched.pdl.trigger, PdlTrigger::AfterStore) {
        let _ = writeln!(out, "    siphon_dsl::pdl_trigger();");
    }

    let _ = writeln!(out, "}}");
    [grid_x, grid_y, grid_z]
}

struct CudaDotStream<'a> {
    w_sym: &'a str,
    scales_sym: &'a str,
    acc: &'a str,
    acc_i32: &'a str,
    w_base: &'a str,
    sc_base: &'a str,
    sc_rows: &'a str,
    wv_arg: &'a str,
    pre_arr: &'a str,
    row_ptr: &'a str,
    load_call: &'a str,
}

#[expect(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    reason = "Unified multi-row single/dual-stream quantized dot-product CUDA emitter for GEMV and SwiGLU."
)]
fn emit_cuda_dot_chunk_body(
    out: &mut String,
    weight_enc: QuantEncoding,
    streams: &[CudaDotStream<'_>],
    k_sym: &str,
    vec_begin: &str,
    vec_end: &str,
    preload: u32,
    use_bf16_x_smem: bool,
    use_int8_smem: bool,
    use_base_ptr: bool,
    unroll_hint: u32,
) {
    let lambda_params = streams
        .iter()
        .map(|s| format!("const uint4 (&{})[kRowsPerWarp]", s.wv_arg))
        .collect::<Vec<_>>()
        .join(", ");
    let lambda_args = streams
        .iter()
        .map(|s| s.wv_arg)
        .collect::<Vec<_>>()
        .join(", ");
    if use_base_ptr {
        for s in streams {
            let _ = writeln!(
                out,
                "    const uint8_t* {wb} = reinterpret_cast<const uint8_t*>({w}) + (expert_row_offset + static_cast<size_t>(row_base)) * row_bytes;\n\
                 (void){wb};",
                wb = s.w_base,
                w = s.w_sym,
            );
        }
    }
    match weight_enc {
        QuantEncoding::Nvfp4 => {
            let _ = writeln!(
                out,
                "    const size_t sc_stride = static_cast<size_t>({k_sym} >> 4);"
            );
            for s in streams {
                let _ = writeln!(
                    out,
                    "    const uint8_t* {sb} = ({sc} != nullptr) ? ({sc} + (expert_row_offset + static_cast<size_t>(row_base)) * sc_stride) : nullptr;",
                    sb = s.sc_base,
                    sc = s.scales_sym,
                );
            }
            let _ = writeln!(
                out,
                "    auto accumulate_multi = [&]({lambda_params}, int vec_idx) {{\n\
                     const __half2* xh = x_smem_h2 + vec_idx * 16;\n\
                     const __half2 h0 = xh[0], h1 = xh[1], h2 = xh[2], h3 = xh[3];\n\
                     const __half2 h4 = xh[4], h5 = xh[5], h6 = xh[6], h7 = xh[7];\n\
                     #pragma unroll\n\
                     for (int r = 0; r < kRowsPerWarp; ++r) {{"
            );
            for (i, s) in streams.iter().enumerate() {
                let _ = writeln!(
                    out,
                    "        const float sc0_{i} = ({sb} != nullptr && row_live[r]) ? siphon_dsl::e4m3_to_f32({sb}[static_cast<size_t>(r) * sc_stride + vec_idx * 2]) : 1.0f;\n\
                             const __half2 g0_{i} = __hadd2(siphon_dsl::dot8_e2m1_h2({wv}[r].x, h0, h1, h2, h3),\n\
                                                            siphon_dsl::dot8_e2m1_h2({wv}[r].y, h4, h5, h6, h7));\n\
                             {acc}[r] = fmaf(sc0_{i}, __low2float(g0_{i}) + __high2float(g0_{i}), {acc}[r]);",
                    sb = s.sc_base,
                    wv = s.wv_arg,
                    acc = s.acc,
                );
            }
            let _ = writeln!(
                out,
                "    }}\n\
                     const __half2 h8 = xh[8], h9 = xh[9], ha = xh[10], hb = xh[11];\n\
                     const __half2 hc = xh[12], hd = xh[13], he = xh[14], hf = xh[15];\n\
                     #pragma unroll\n\
                     for (int r = 0; r < kRowsPerWarp; ++r) {{"
            );
            for (i, s) in streams.iter().enumerate() {
                let _ = writeln!(
                    out,
                    "        const float sc1_{i} = ({sb} != nullptr && row_live[r]) ? siphon_dsl::e4m3_to_f32({sb}[static_cast<size_t>(r) * sc_stride + vec_idx * 2 + 1]) : 1.0f;\n\
                             const __half2 g1_{i} = __hadd2(siphon_dsl::dot8_e2m1_h2({wv}[r].z, h8, h9, ha, hb),\n\
                                                            siphon_dsl::dot8_e2m1_h2({wv}[r].w, hc, hd, he, hf));\n\
                             {acc}[r] = fmaf(sc1_{i}, __low2float(g1_{i}) + __high2float(g1_{i}), {acc}[r]);",
                    sb = s.sc_base,
                    wv = s.wv_arg,
                    acc = s.acc,
                );
            }
            let _ = writeln!(out, "    }}\n    }};");
        }
        QuantEncoding::Int4G64 => {
            for s in streams {
                let _ = writeln!(out, "    const __half2* {}[kRowsPerWarp];", s.sc_rows);
            }
            let _ = writeln!(
                out,
                "    const size_t sb_stride = static_cast<size_t>({k_sym} >> 6);\n\
                 #pragma unroll\n\
                 for (int r = 0; r < kRowsPerWarp; ++r) {{\n\
                     const size_t grow = expert_row_offset + static_cast<size_t>(row_live[r] ? (row_base + r) : 0);"
            );
            for s in streams {
                let _ = writeln!(
                    out,
                    "    {sr}[r] = ({sc} != nullptr) ? (reinterpret_cast<const __half2*>({sc}) + grow * sb_stride) : nullptr;",
                    sr = s.sc_rows,
                    sc = s.scales_sym,
                );
            }
            let _ = writeln!(
                out,
                "}}\n\
                 auto accumulate_multi = [&]({lambda_params}, int vec_idx) {{\n\
                     const float4* xf4 = reinterpret_cast<const float4*>(x_smem + vec_idx * 32);\n\
                     const float4 x0 = xf4[0], x1 = xf4[1], x2 = xf4[2], x3 = xf4[3];\n\
                     const float4 x4 = xf4[4], x5 = xf4[5], x6 = xf4[6], x7 = xf4[7];\n\
                     const float xsum = (x0.x + x0.y + x0.z + x0.w) + (x1.x + x1.y + x1.z + x1.w) +\n\
                                        (x2.x + x2.y + x2.z + x2.w) + (x3.x + x3.y + x3.z + x3.w) +\n\
                                        (x4.x + x4.y + x4.z + x4.w) + (x5.x + x5.y + x5.z + x5.w) +\n\
                                        (x6.x + x6.y + x6.z + x6.w) + (x7.x + x7.y + x7.z + x7.w);\n\
                     const int g = vec_idx >> 1;\n\
                     #pragma unroll\n\
                     for (int r = 0; r < kRowsPerWarp; ++r) {{"
            );
            for (i, s) in streams.iter().enumerate() {
                let _ = writeln!(
                    out,
                    "        const float2 sb_{i} = ({sr}[r] != nullptr) ? __half22float2({sr}[r][g]) : make_float2(1.0f, -8.0f);\n\
                             const float d_{i} = (siphon_dsl::dot8_q4_f4({wv}[r].x, x0, x1) + siphon_dsl::dot8_q4_f4({wv}[r].y, x2, x3)) +\n\
                                                 (siphon_dsl::dot8_q4_f4({wv}[r].z, x4, x5) + siphon_dsl::dot8_q4_f4({wv}[r].w, x6, x7));\n\
                             {acc}[r] = fmaf(d_{i}, sb_{i}.x, fmaf(xsum, sb_{i}.y, {acc}[r]));",
                    sr = s.sc_rows,
                    wv = s.wv_arg,
                    acc = s.acc,
                );
            }
            let _ = writeln!(out, "    }}\n    }};");
        }
        QuantEncoding::Int4G32 => {
            for s in streams {
                let _ = writeln!(out, "    const __half* {}[kRowsPerWarp];", s.sc_rows);
            }
            let _ = writeln!(
                out,
                "    const size_t sc_stride = static_cast<size_t>({k_sym} >> 5);\n\
                 #pragma unroll\n\
                 for (int r = 0; r < kRowsPerWarp; ++r) {{\n\
                     const size_t grow = expert_row_offset + static_cast<size_t>(row_live[r] ? (row_base + r) : 0);"
            );
            for s in streams {
                let _ = writeln!(
                    out,
                    "    {sr}[r] = ({sc} != nullptr) ? (reinterpret_cast<const __half*>({sc}) + grow * sc_stride) : nullptr;",
                    sr = s.sc_rows,
                    sc = s.scales_sym,
                );
            }
            let _ = writeln!(
                out,
                "}}\n\
                 auto accumulate_multi = [&]({lambda_params}, int vec_idx) {{\n\
                     const uint4* x4 = reinterpret_cast<const uint4*>(x_smem_h2 + vec_idx * 16);\n\
                     const uint4 xa = x4[0], xb = x4[1], xc = x4[2], xd = x4[3];\n\
                     const __half2* ha = reinterpret_cast<const __half2*>(&xa);\n\
                     const __half2* hb = reinterpret_cast<const __half2*>(&xb);\n\
                     const __half2* hc = reinterpret_cast<const __half2*>(&xc);\n\
                     const __half2* hd = reinterpret_cast<const __half2*>(&xd);\n\
                     #pragma unroll\n\
                     for (int r = 0; r < kRowsPerWarp; ++r) {{"
            );
            for (i, s) in streams.iter().enumerate() {
                let _ = writeln!(
                    out,
                    "        const float sc_{i} = ({sr}[r] != nullptr) ? __half2float({sr}[r][vec_idx]) : 1.0f;\n\
                             const __half2 s0_{i} = __hadd2(siphon_dsl::dot8_q4_h2({wv}[r].x, ha[0], ha[1], ha[2], ha[3]),\n\
                                                            siphon_dsl::dot8_q4_h2({wv}[r].y, hb[0], hb[1], hb[2], hb[3]));\n\
                             const __half2 s1_{i} = __hadd2(siphon_dsl::dot8_q4_h2({wv}[r].z, hc[0], hc[1], hc[2], hc[3]),\n\
                                                            siphon_dsl::dot8_q4_h2({wv}[r].w, hd[0], hd[1], hd[2], hd[3]));\n\
                             const float2 f0_{i} = __half22float2(__hadd2(s0_{i}, s1_{i}));\n\
                             {acc}[r] = fmaf(sc_{i}, f0_{i}.x + f0_{i}.y, {acc}[r]);",
                    sr = s.sc_rows,
                    wv = s.wv_arg,
                    acc = s.acc,
                );
            }
            let _ = writeln!(out, "    }}\n    }};");
        }
        QuantEncoding::Mxfp8 | QuantEncoding::Fp8E4m3 => {
            let is_mx = weight_enc == QuantEncoding::Mxfp8;
            if is_mx {
                for s in streams {
                    let _ = writeln!(out, "    const uint8_t* {}[kRowsPerWarp];", s.sc_rows);
                }
                let _ = writeln!(
                    out,
                    "    const size_t sc_stride = static_cast<size_t>({k_sym} >> 5);\n\
                     #pragma unroll\n\
                     for (int r = 0; r < kRowsPerWarp; ++r) {{\n\
                         const size_t grow = expert_row_offset + static_cast<size_t>(row_live[r] ? (row_base + r) : 0);"
                );
                for s in streams {
                    let _ = writeln!(
                        out,
                        "    {sr}[r] = ({sc} != nullptr) ? ({sc} + grow * sc_stride) : nullptr;",
                        sr = s.sc_rows,
                        sc = s.scales_sym,
                    );
                }
                let _ = writeln!(out, "}}");
            }
            let x_load = if use_bf16_x_smem {
                "const uint4* xv = reinterpret_cast<const uint4*>(x_smem_bf16) + vec_idx * 2;\n\
                 const uint4 r0 = xv[0], r1 = xv[1];\n\
                 const float4 x0 = make_float4(siphon_dsl::bf16_lo(r0.x), siphon_dsl::bf16_hi(r0.x), siphon_dsl::bf16_lo(r0.y), siphon_dsl::bf16_hi(r0.y));\n\
                 const float4 x1 = make_float4(siphon_dsl::bf16_lo(r0.z), siphon_dsl::bf16_hi(r0.z), siphon_dsl::bf16_lo(r0.w), siphon_dsl::bf16_hi(r0.w));\n\
                 const float4 x2 = make_float4(siphon_dsl::bf16_lo(r1.x), siphon_dsl::bf16_hi(r1.x), siphon_dsl::bf16_lo(r1.y), siphon_dsl::bf16_hi(r1.y));\n\
                 const float4 x3 = make_float4(siphon_dsl::bf16_lo(r1.z), siphon_dsl::bf16_hi(r1.z), siphon_dsl::bf16_lo(r1.w), siphon_dsl::bf16_hi(r1.w));"
            } else {
                "const float4* xf4 = reinterpret_cast<const float4*>(x_smem + vec_idx * 16);\n\
                 const float4 x0 = xf4[0], x1 = xf4[1], x2 = xf4[2], x3 = xf4[3];"
            };
            let _ = writeln!(
                out,
                "    auto accumulate_multi = [&]({lambda_params}, int vec_idx) {{\n\
                     {x_load}\n\
                     #pragma unroll\n\
                     for (int r = 0; r < kRowsPerWarp; ++r) {{"
            );
            for (i, s) in streams.iter().enumerate() {
                let _ = writeln!(
                    out,
                    "        const float d_{i} = (siphon_dsl::dot4_e4m3_f4({wv}[r].x, x0) + siphon_dsl::dot4_e4m3_f4({wv}[r].y, x1)) +\n\
                                                 (siphon_dsl::dot4_e4m3_f4({wv}[r].z, x2) + siphon_dsl::dot4_e4m3_f4({wv}[r].w, x3));",
                    wv = s.wv_arg,
                );
                if is_mx {
                    let _ = writeln!(
                        out,
                        "        const float sc_{i} = ({sr}[r] != nullptr) ? siphon_dsl::ue8m0_to_f32({sr}[r][vec_idx >> 1]) : 1.0f;\n\
                                 {acc}[r] = fmaf(sc_{i}, d_{i}, {acc}[r]);",
                        sr = s.sc_rows,
                        acc = s.acc,
                    );
                } else {
                    let _ = writeln!(out, "        {}[r] += d_{i};", s.acc);
                }
            }
            let _ = writeln!(out, "    }}\n    }};");
        }
        QuantEncoding::Int8 => {
            if use_int8_smem {
                for s in streams {
                    let _ = writeln!(out, "    int32_t {}[kRowsPerWarp];", s.acc_i32);
                }
                let _ = writeln!(
                    out,
                    "    #pragma unroll\n    for (int r = 0; r < kRowsPerWarp; ++r) {{"
                );
                for s in streams {
                    let _ = writeln!(out, "        {}[r] = 0;", s.acc_i32);
                }
                let _ = writeln!(
                    out,
                    "    }}\n\
                     auto accumulate_multi = [&]({lambda_params}, int vec_idx) {{\n\
                         const uint4 xv = reinterpret_cast<const uint4*>(x_smem_i8)[vec_idx];\n\
                         #pragma unroll\n\
                         for (int r = 0; r < kRowsPerWarp; ++r) {{"
                );
                for s in streams {
                    let _ = writeln!(
                        out,
                        "        {ai}[r] = siphon_dsl::dot16_i8_dp4a({wv}[r], xv, {ai}[r]);",
                        ai = s.acc_i32,
                        wv = s.wv_arg,
                    );
                }
                let _ = writeln!(out, "    }}\n    }};");
            } else {
                let x_load = if use_bf16_x_smem {
                    "const uint4* xv = reinterpret_cast<const uint4*>(x_smem_bf16) + vec_idx * 2;\n\
                     const uint4 r0 = xv[0], r1 = xv[1];\n\
                     const float4 x0 = make_float4(siphon_dsl::bf16_lo(r0.x), siphon_dsl::bf16_hi(r0.x), siphon_dsl::bf16_lo(r0.y), siphon_dsl::bf16_hi(r0.y));\n\
                     const float4 x1 = make_float4(siphon_dsl::bf16_lo(r0.z), siphon_dsl::bf16_hi(r0.z), siphon_dsl::bf16_lo(r0.w), siphon_dsl::bf16_hi(r0.w));\n\
                     const float4 x2 = make_float4(siphon_dsl::bf16_lo(r1.x), siphon_dsl::bf16_hi(r1.x), siphon_dsl::bf16_lo(r1.y), siphon_dsl::bf16_hi(r1.y));\n\
                     const float4 x3 = make_float4(siphon_dsl::bf16_lo(r1.z), siphon_dsl::bf16_hi(r1.z), siphon_dsl::bf16_lo(r1.w), siphon_dsl::bf16_hi(r1.w));"
                } else {
                    "const float4* xf4 = reinterpret_cast<const float4*>(x_smem + vec_idx * 16);\n\
                     const float4 x0 = xf4[0], x1 = xf4[1], x2 = xf4[2], x3 = xf4[3];"
                };
                let _ = writeln!(
                    out,
                    "    auto accumulate_multi = [&]({lambda_params}, int vec_idx) {{\n\
                         {x_load}\n\
                         #pragma unroll\n\
                         for (int r = 0; r < kRowsPerWarp; ++r) {{"
                );
                for (i, s) in streams.iter().enumerate() {
                    let _ = writeln!(
                        out,
                        "        const float d_{i} = (siphon_dsl::dot4_i8_f4({wv}[r].x, x0) + siphon_dsl::dot4_i8_f4({wv}[r].y, x1)) +\n\
                                                     (siphon_dsl::dot4_i8_f4({wv}[r].z, x2) + siphon_dsl::dot4_i8_f4({wv}[r].w, x3));\n\
                                 {acc}[r] += d_{i};",
                        wv = s.wv_arg,
                        acc = s.acc,
                    );
                }
                let _ = writeln!(out, "    }}\n    }};");
            }
        }
        QuantEncoding::Bf16 => {
            let x_load = if use_bf16_x_smem {
                "const uint4 r0 = reinterpret_cast<const uint4*>(x_smem_bf16)[vec_idx];\n\
                 const float4 x0 = make_float4(siphon_dsl::bf16_lo(r0.x), siphon_dsl::bf16_hi(r0.x), siphon_dsl::bf16_lo(r0.y), siphon_dsl::bf16_hi(r0.y));\n\
                 const float4 x1 = make_float4(siphon_dsl::bf16_lo(r0.z), siphon_dsl::bf16_hi(r0.z), siphon_dsl::bf16_lo(r0.w), siphon_dsl::bf16_hi(r0.w));"
            } else {
                "const float4* xf4 = reinterpret_cast<const float4*>(x_smem + vec_idx * 8);\n\
                 const float4 x0 = xf4[0], x1 = xf4[1];"
            };
            let _ = writeln!(
                out,
                "    auto accumulate_multi = [&]({lambda_params}, int vec_idx) {{\n\
                     {x_load}\n\
                     #pragma unroll\n\
                     for (int r = 0; r < kRowsPerWarp; ++r) {{"
            );
            for (i, s) in streams.iter().enumerate() {
                let _ = writeln!(
                    out,
                    "        float a0_{i} = fmaf(siphon_dsl::bf16_lo({wv}[r].x), x0.x, {acc}[r]);\n\
                             float a1_{i} = fmaf(siphon_dsl::bf16_hi({wv}[r].x), x0.y, 0.0f);\n\
                             a0_{i} = fmaf(siphon_dsl::bf16_lo({wv}[r].y), x0.z, a0_{i});\n\
                             a1_{i} = fmaf(siphon_dsl::bf16_hi({wv}[r].y), x0.w, a1_{i});\n\
                             a0_{i} = fmaf(siphon_dsl::bf16_lo({wv}[r].z), x1.x, a0_{i});\n\
                             a1_{i} = fmaf(siphon_dsl::bf16_hi({wv}[r].z), x1.y, a1_{i});\n\
                             a0_{i} = fmaf(siphon_dsl::bf16_lo({wv}[r].w), x1.z, a0_{i});\n\
                             a1_{i} = fmaf(siphon_dsl::bf16_hi({wv}[r].w), x1.w, a1_{i});\n\
                             {acc}[r] = a0_{i} + a1_{i};",
                    wv = s.wv_arg,
                    acc = s.acc,
                );
            }
            let _ = writeln!(out, "    }}\n    }};");
        }
        QuantEncoding::F16 => {
            let _ = writeln!(
                out,
                "    auto accumulate_multi = [&]({lambda_params}, int vec_idx) {{\n\
                     const float4* xf4 = reinterpret_cast<const float4*>(x_smem + vec_idx * 8);\n\
                     const float4 x0 = xf4[0], x1 = xf4[1];\n\
                     #pragma unroll\n\
                     for (int r = 0; r < kRowsPerWarp; ++r) {{"
            );
            for (i, s) in streams.iter().enumerate() {
                let _ = writeln!(
                    out,
                    "        uint32_t wd_{i} = {wv}[r].x; float2 wf_{i} = __half22float2(*reinterpret_cast<const __half2*>(&wd_{i}));\n\
                             float a0_{i} = fmaf(wf_{i}.x, x0.x, {acc}[r]); float a1_{i} = fmaf(wf_{i}.y, x0.y, 0.0f);\n\
                             wd_{i} = {wv}[r].y; wf_{i} = __half22float2(*reinterpret_cast<const __half2*>(&wd_{i}));\n\
                             a0_{i} = fmaf(wf_{i}.x, x0.z, a0_{i}); a1_{i} = fmaf(wf_{i}.y, x0.w, a1_{i});\n\
                             wd_{i} = {wv}[r].z; wf_{i} = __half22float2(*reinterpret_cast<const __half2*>(&wd_{i}));\n\
                             a0_{i} = fmaf(wf_{i}.x, x1.x, a0_{i}); a1_{i} = fmaf(wf_{i}.y, x1.y, a1_{i});\n\
                             wd_{i} = {wv}[r].w; wf_{i} = __half22float2(*reinterpret_cast<const __half2*>(&wd_{i}));\n\
                             a0_{i} = fmaf(wf_{i}.x, x1.z, a0_{i}); a1_{i} = fmaf(wf_{i}.y, x1.w, a1_{i});\n\
                             {acc}[r] = a0_{i} + a1_{i};",
                    wv = s.wv_arg,
                    acc = s.acc,
                );
            }
            let _ = writeln!(out, "    }}\n    }};");
        }
        QuantEncoding::F64
        | QuantEncoding::F32
        | QuantEncoding::U8
        | QuantEncoding::U16
        | QuantEncoding::I32
        | QuantEncoding::U32
        | QuantEncoding::I64
        | QuantEncoding::U64 => {
            let _ = writeln!(
                out,
                "    auto accumulate_multi = [&]({lambda_params}, int vec_idx) {{\n\
                     const float4 x0 = *reinterpret_cast<const float4*>(x_smem + vec_idx * 4);\n\
                     #pragma unroll\n\
                     for (int r = 0; r < kRowsPerWarp; ++r) {{"
            );
            for (i, s) in streams.iter().enumerate() {
                let _ = writeln!(
                    out,
                    "        const float4 wf_{i} = *reinterpret_cast<const float4*>(&{wv}[r]);\n\
                             {acc}[r] = fmaf(wf_{i}.x, x0.x, fmaf(wf_{i}.y, x0.y, fmaf(wf_{i}.z, x0.z, fmaf(wf_{i}.w, x0.w, {acc}[r]))));",
                    wv = s.wv_arg,
                    acc = s.acc,
                );
            }
            let _ = writeln!(out, "    }}\n    }};");
        }
    }

    if preload > 0 {
        let _ = writeln!(
            out,
            "    #pragma unroll\n\
             for (int s = 0; s < kPreloadStages; ++s) {{\n\
                 const int idx = {vec_begin} + s * 32 + lane;\n\
                 if (idx < {vec_end}) {{"
        );
        for s in streams {
            let _ = writeln!(out, "            uint4 {}[kRowsPerWarp];", s.wv_arg);
        }
        let _ = writeln!(
            out,
            "            #pragma unroll\n            for (int r = 0; r < kRowsPerWarp; ++r) {{"
        );
        for s in streams {
            let _ = writeln!(
                out,
                "                {}[r] = {}[r][s];",
                s.wv_arg, s.pre_arr
            );
        }
        let _ = writeln!(
            out,
            "            }}\n\
                     accumulate_multi({lambda_args}, idx);\n\
                 }}\n\
             }}"
        );
    }

    let _ = writeln!(
        out,
        "    #pragma unroll {unroll_hint}\n\
         for (int idx = {vec_begin} + kPreloadStages * 32 + lane; idx < {vec_end}; idx += 32) {{"
    );
    for s in streams {
        let _ = writeln!(out, "        uint4 {}[kRowsPerWarp];", s.wv_arg);
    }
    let _ = writeln!(
        out,
        "        #pragma unroll\n        for (int r = 0; r < kRowsPerWarp; ++r) {{"
    );
    for s in streams {
        if use_base_ptr {
            let _ = writeln!(
                out,
                "            const uint4* {rp} = reinterpret_cast<const uint4*>({wb} + static_cast<size_t>(r) * row_bytes);",
                rp = s.row_ptr,
                wb = s.w_base,
            );
        }
        let _ = writeln!(
            out,
            "            {wv}[r] = row_live[r] ? {lc} : make_uint4(0, 0, 0, 0);",
            wv = s.wv_arg,
            lc = s.load_call,
        );
    }
    let _ = writeln!(
        out,
        "        }}\n\
             accumulate_multi({lambda_args}, idx);\n\
         }}"
    );
    if use_int8_smem {
        let _ = writeln!(
            out,
            "    #pragma unroll\n    for (int r = 0; r < kRowsPerWarp; ++r) {{"
        );
        for s in streams {
            let _ = writeln!(
                out,
                "        {acc}[r] = static_cast<float>({ai}[r]);",
                acc = s.acc,
                ai = s.acc_i32,
            );
        }
        let _ = writeln!(out, "    }}");
    }
}

#[expect(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    reason = "Passes unpacked KernelBody::SwiGluFused fields directly for CUDA codegen."
)]
pub(super) fn emit_swiglu_fused(
    out: &mut String,
    sym: &str,
    hidden: usize,
    intermediate: usize,
    weight_enc: QuantEncoding,
    act_enc: QuantEncoding,
    out_enc: QuantEncoding,
    grouped_experts: Option<usize>,
    program: &KernelProgram,
    arch: TargetArch,
    is_sm89: bool,
    pdl_enabled: bool,
    req: EpilogueRequirements,
) -> [u32; 3] {
    if let Some(top_k) = grouped_experts
        && weight_enc == QuantEncoding::Nvfp4
        && act_enc == QuantEncoding::Bf16
    {
        return emit_qwen4_experts_gate_up_nvfp4_decode(
            out,
            sym,
            top_k,
            hidden,
            intermediate,
            program,
            arch,
            is_sm89,
            pdl_enabled,
        );
    }
    let sched = &program.schedule;
    let warps = sched.block_threads / 32;
    let rows_per_block = warps * sched.rows_per_warp;
    let grid_x = (intermediate as u32).div_ceil(rows_per_block);
    let grid_y = grouped_experts.unwrap_or(1) as u32;

    let w_ty = weight_enc.cuda_storage_type();
    let act_ty = act_enc.cuda_storage_type();
    let effective_out_enc = req.quantize_out.unwrap_or(out_enc);
    let out_ty = effective_out_enc.cuda_storage_type();

    let mut params = vec![
        ptr_param(w_ty, "w_gate", ArgRole::ReadOnlyWeight, true, pdl_enabled),
        ptr_param(
            "uint8_t",
            "gate_scales",
            ArgRole::ReadOnlyWeight,
            true,
            pdl_enabled,
        ),
        ptr_param(
            "float",
            "gate_outer",
            ArgRole::ReadOnlyWeight,
            true,
            pdl_enabled,
        ),
        ptr_param(w_ty, "w_up", ArgRole::ReadOnlyWeight, true, pdl_enabled),
        ptr_param(
            "uint8_t",
            "up_scales",
            ArgRole::ReadOnlyWeight,
            true,
            pdl_enabled,
        ),
        ptr_param(
            "float",
            "up_outer",
            ArgRole::ReadOnlyWeight,
            true,
            pdl_enabled,
        ),
        ptr_param(act_ty, "x", ArgRole::ActivationIn, true, pdl_enabled),
        ptr_param(out_ty, "out", ArgRole::Output, false, pdl_enabled),
    ];
    if grouped_experts.is_some() {
        params.push(ptr_param(
            "int32_t",
            "expert_ids",
            ArgRole::Metadata,
            true,
            pdl_enabled,
        ));
    }
    params.push("int intermediate".to_owned());
    params.push("int hidden".to_owned());
    params.push("int pdl_active".to_owned());

    let low_reg_mode = sched.occupancy.max_registers.is_some_and(|r| r <= 64);
    let preload = if pdl_enabled && sched.pdl.wait_after_preload {
        if low_reg_mode {
            1
        } else {
            sched.preload_stages.max(1)
        }
    } else {
        0
    };
    let load_gate = if sched.load_policy == LoadPolicy::EvictFirstL2 {
        "siphon_dsl::load_weight_evict(wg_vec + idx, l2_policy)"
    } else {
        "siphon_dsl::load_weight_stream(wg_vec + idx)"
    };
    let load_up = if sched.load_policy == LoadPolicy::EvictFirstL2 {
        "siphon_dsl::load_weight_evict(wu_vec + idx, l2_policy)"
    } else {
        "siphon_dsl::load_weight_stream(wu_vec + idx)"
    };
    let row_bytes_expr = match weight_enc {
        QuantEncoding::Nvfp4 | QuantEncoding::Int4G32 | QuantEncoding::Int4G64 => {
            "static_cast<size_t>(hidden) / 2"
        }
        QuantEncoding::Fp8E4m3 | QuantEncoding::Mxfp8 | QuantEncoding::Int8 | QuantEncoding::U8 => {
            "static_cast<size_t>(hidden)"
        }
        QuantEncoding::Bf16 | QuantEncoding::F16 => "static_cast<size_t>(hidden) * 2",
        QuantEncoding::F64
        | QuantEncoding::F32
        | QuantEncoding::U16
        | QuantEncoding::I32
        | QuantEncoding::U32
        | QuantEncoding::I64
        | QuantEncoding::U64 => "static_cast<size_t>(hidden) * 4",
    };

    let _ = writeln!(
        out,
        "\nextern \"C\" __global__ {}{}\nvoid {sym}(\n    {}\n) {{",
        cluster_attr(sched, is_sm89),
        launch_bounds_attr(sched),
        params.join(",\n    ")
    );
    let _ = writeln!(
        out,
        "    constexpr int kBlockThreads = {};\n\
         constexpr int kRowsPerWarp = {};\n\
         constexpr int kPreloadStages = {preload};\n\
         constexpr int kDefaultHidden = {hidden};\n\
         constexpr int kDefaultInter = {intermediate};\n\
         (void)kDefaultHidden; (void)kDefaultInter;\n\
         const int lane = static_cast<int>(threadIdx.x) & 31;\n\
         const int warp = static_cast<int>(threadIdx.x) >> 5;\n\
         const int row_base = (static_cast<int>(blockIdx.x) * (kBlockThreads / 32) + warp) * kRowsPerWarp;\n\
         const size_t row_bytes = {row_bytes_expr};\n\
         const int vecs_per_row = static_cast<int>(row_bytes / 16);",
        sched.block_threads, sched.rows_per_warp
    );
    if grouped_experts.is_some() {
        let _ = writeln!(
            out,
            "    const int expert_slot = static_cast<int>(blockIdx.y);\n\
             const int expert_id = expert_ids ? expert_ids[expert_slot] : expert_slot;\n\
             const size_t expert_row_offset = static_cast<size_t>(expert_id) * static_cast<size_t>(intermediate);\n\
             const size_t out_slot_offset = static_cast<size_t>(expert_slot) * static_cast<size_t>(intermediate);"
        );
    } else {
        let _ = writeln!(
            out,
            "    const size_t expert_row_offset = 0;\n\
             const size_t out_slot_offset = 0;"
        );
    }
    if sched.load_policy == LoadPolicy::EvictFirstL2 {
        let _ = writeln!(
            out,
            "    const uint64_t l2_policy = siphon_dsl::evict_first_policy();"
        );
    }

    if preload > 0 {
        let _ = writeln!(
            out,
            "    uint4 wg_pre[kRowsPerWarp][kPreloadStages];\n\
             uint4 wu_pre[kRowsPerWarp][kPreloadStages];\n\
             #pragma unroll\n\
             for (int r = 0; r < kRowsPerWarp; ++r) {{\n\
                 const int row = row_base + r;\n\
                 const bool live = row < intermediate;\n\
                 const size_t rr = expert_row_offset + static_cast<size_t>(live ? row : 0);\n\
                 const uint4* wg_vec = reinterpret_cast<const uint4*>(reinterpret_cast<const uint8_t*>(w_gate) + rr * row_bytes);\n\
                 const uint4* wu_vec = reinterpret_cast<const uint4*>(reinterpret_cast<const uint8_t*>(w_up) + rr * row_bytes);\n\
                 #pragma unroll\n\
                 for (int s = 0; s < kPreloadStages; ++s) {{\n\
                     const int idx = s * 32 + lane;\n\
                     wg_pre[r][s] = (live && idx < vecs_per_row) ? {load_gate} : make_uint4(0, 0, 0, 0);\n\
                     wu_pre[r][s] = (live && idx < vecs_per_row) ? {load_up} : make_uint4(0, 0, 0, 0);\n\
                 }}\n\
             }}"
        );
    } else {
        let _ = writeln!(out, "    (void)kPreloadStages;");
    }

    if pdl_enabled && sched.pdl.wait_after_preload {
        let _ = writeln!(
            out,
            "    if (pdl_active) {{\n\
                 siphon_dsl::pdl_wait();\n\
             }}"
        );
    } else {
        let _ = writeln!(out, "    (void)pdl_active;");
    }

    let stream_load_gate = if sched.load_policy == LoadPolicy::EvictFirstL2 {
        "siphon_dsl::load_weight_evict(wg_rows[r] + idx, l2_policy)"
    } else {
        "siphon_dsl::load_weight_stream(wg_rows[r] + idx)"
    };
    let stream_load_up = if sched.load_policy == LoadPolicy::EvictFirstL2 {
        "siphon_dsl::load_weight_evict(wu_rows[r] + idx, l2_policy)"
    } else {
        "siphon_dsl::load_weight_stream(wu_rows[r] + idx)"
    };

    let use_int8_smem = weight_enc == QuantEncoding::Int8 && act_enc == QuantEncoding::Int8;
    let use_h2_x_smem = matches!(weight_enc, QuantEncoding::Nvfp4 | QuantEncoding::Int4G32);
    if use_int8_smem {
        let _ = writeln!(
            out,
            "    extern __shared__ __align__(16) int8_t x_smem_i8[];\n\
             if ((hidden & 15) == 0) {{\n\
                 const int h_vecs = hidden >> 4;\n\
                 const uint4* xv = reinterpret_cast<const uint4*>(x);\n\
                 uint4* xs = reinterpret_cast<uint4*>(x_smem_i8);\n\
                 for (int v = static_cast<int>(threadIdx.x); v < h_vecs; v += kBlockThreads) {{\n\
                     xs[v] = xv[v];\n\
                 }}\n\
             }} else {{\n\
                 for (int i = static_cast<int>(threadIdx.x); i < hidden; i += kBlockThreads) {{\n\
                     x_smem_i8[i] = x[i];\n\
                 }}\n\
             }}\n\
             __syncthreads();\n\
             bool row_live[kRowsPerWarp];\n\
             const uint4* wg_rows[kRowsPerWarp];\n\
             const uint4* wu_rows[kRowsPerWarp];\n\
             float acc_g[kRowsPerWarp];\n\
             float acc_u[kRowsPerWarp];\n\
             #pragma unroll\n\
             for (int r = 0; r < kRowsPerWarp; ++r) {{\n\
                 const int row = row_base + r;\n\
                 row_live[r] = row < intermediate;\n\
                 const size_t rr = expert_row_offset + static_cast<size_t>(row_live[r] ? row : 0);\n\
                 wg_rows[r] = reinterpret_cast<const uint4*>(reinterpret_cast<const uint8_t*>(w_gate) + rr * row_bytes);\n\
                 wu_rows[r] = reinterpret_cast<const uint4*>(reinterpret_cast<const uint8_t*>(w_up) + rr * row_bytes);\n\
                 acc_g[r] = 0.0f;\n\
                 acc_u[r] = 0.0f;\n\
             }}"
        );
    } else if use_h2_x_smem {
        let _ = writeln!(
            out,
            "    extern __shared__ __align__(16) __half2 x_smem_h2[];\n\
             for (int i = static_cast<int>(threadIdx.x); i < (hidden >> 1); i += kBlockThreads) {{\n\
                 x_smem_h2[i] = __floats2half2_rn(siphon_dsl::load_act_f32(x, i * 2), siphon_dsl::load_act_f32(x, i * 2 + 1));\n\
             }}\n\
             __syncthreads();\n\
             bool row_live[kRowsPerWarp];\n\
             float acc_g[kRowsPerWarp];\n\
             float acc_u[kRowsPerWarp];\n\
             #pragma unroll\n\
             for (int r = 0; r < kRowsPerWarp; ++r) {{\n\
                 const int row = row_base + r;\n\
                 row_live[r] = row < intermediate;\n\
                 acc_g[r] = 0.0f;\n\
                 acc_u[r] = 0.0f;\n\
             }}"
        );
    } else {
        let _ = writeln!(
            out,
            "    extern __shared__ float x_smem[];\n\
             for (int i = static_cast<int>(threadIdx.x); i < hidden; i += kBlockThreads) {{\n\
                 x_smem[i] = siphon_dsl::load_act_f32(x, i);\n\
             }}\n\
             __syncthreads();\n\
             bool row_live[kRowsPerWarp];\n\
             const uint4* wg_rows[kRowsPerWarp];\n\
             const uint4* wu_rows[kRowsPerWarp];\n\
             float acc_g[kRowsPerWarp];\n\
             float acc_u[kRowsPerWarp];\n\
             #pragma unroll\n\
             for (int r = 0; r < kRowsPerWarp; ++r) {{\n\
                 const int row = row_base + r;\n\
                 row_live[r] = row < intermediate;\n\
                 const size_t rr = expert_row_offset + static_cast<size_t>(row_live[r] ? row : 0);\n\
                 wg_rows[r] = reinterpret_cast<const uint4*>(reinterpret_cast<const uint8_t*>(w_gate) + rr * row_bytes);\n\
                 wu_rows[r] = reinterpret_cast<const uint4*>(reinterpret_cast<const uint8_t*>(w_up) + rr * row_bytes);\n\
                 acc_g[r] = 0.0f;\n\
                 acc_u[r] = 0.0f;\n\
             }}"
        );
    }

    let swiglu_load_gate = if use_h2_x_smem {
        if sched.load_policy == LoadPolicy::EvictFirstL2 {
            "siphon_dsl::load_weight_evict(wg_row_ptr + idx, l2_policy)"
        } else {
            "siphon_dsl::load_weight_stream(wg_row_ptr + idx)"
        }
    } else {
        stream_load_gate
    };
    let swiglu_load_up = if use_h2_x_smem {
        if sched.load_policy == LoadPolicy::EvictFirstL2 {
            "siphon_dsl::load_weight_evict(wu_row_ptr + idx, l2_policy)"
        } else {
            "siphon_dsl::load_weight_stream(wu_row_ptr + idx)"
        }
    } else {
        stream_load_up
    };
    let streams = [
        CudaDotStream {
            w_sym: "w_gate",
            scales_sym: "gate_scales",
            acc: "acc_g",
            acc_i32: "acc_g_i32",
            w_base: "wg_base_u8",
            sc_base: "sg_base_u8",
            sc_rows: "sg_rows",
            wv_arg: "wgs",
            pre_arr: "wg_pre",
            row_ptr: "wg_row_ptr",
            load_call: swiglu_load_gate,
        },
        CudaDotStream {
            w_sym: "w_up",
            scales_sym: "up_scales",
            acc: "acc_u",
            acc_i32: "acc_u_i32",
            w_base: "wu_base_u8",
            sc_base: "su_base_u8",
            sc_rows: "su_rows",
            wv_arg: "wus",
            pre_arr: "wu_pre",
            row_ptr: "wu_row_ptr",
            load_call: swiglu_load_up,
        },
    ];
    emit_cuda_dot_chunk_body(
        out,
        weight_enc,
        &streams,
        "hidden",
        "0",
        "vecs_per_row",
        preload,
        false,
        use_int8_smem,
        use_h2_x_smem,
        1,
    );

    let _ = writeln!(
        out,
        "    #pragma unroll\n\
         for (int r = 0; r < kRowsPerWarp; ++r) {{\n\
             if (!row_live[r]) continue;\n\
             const int row = row_base + r;\n\
             const size_t g_row = expert_row_offset + static_cast<size_t>(row);\n\
             const size_t out_row = out_slot_offset + static_cast<size_t>(row);\n\
             float gate_val = siphon_dsl::warp_reduce_sum(acc_g[r]) * (gate_outer ? gate_outer[g_row] : 1.0f);\n\
             float val = siphon_dsl::warp_reduce_sum(acc_u[r]);\n\
             const float outer_scale = up_outer ? up_outer[g_row] : 1.0f;"
    );

    if pdl_enabled && matches!(sched.pdl.trigger, PdlTrigger::BeforeEpilogue) {
        let _ = writeln!(out, "        siphon_dsl::pdl_trigger();");
    }

    let _ = writeln!(out, "        if (lane == 0) {{");
    let epilogue_ctx = EpilogueContext {
        acc: "val",
        gate: "gate_val",
        outer_scale: "outer_scale",
        residual_expr: "0.0f",
        bias_expr: "0.0f",
        scatter_weight: "1.0f",
        out_buf: "out",
        out_scale_buf: "nullptr",
        out_idx: "out_row",
        default_out_enc: effective_out_enc,
        indent: "            ",
    };
    out.push_str(&emit_cuda_epilogue(&program.epilogue, &epilogue_ctx));
    let _ = writeln!(out, "        }}\n    }}\n}}");
    [grid_x, grid_y, 1]
}
