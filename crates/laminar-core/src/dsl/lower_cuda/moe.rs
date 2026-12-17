//! MoE grouped expert decode, combine, router, and argmax CUDA codegen.

use std::fmt::Write as _;

use crate::dsl::{
    epilogue::{EpilogueContext, EpilogueRequirements, emit_cuda_epilogue},
    schedule::{LoadPolicy, PdlTrigger, TargetArch},
    spec::{ArgRole, KernelProgram, QuantEncoding},
};

use super::{cluster_attr, cuda_store_fn, launch_bounds_attr, ptr_param};

/// Emits a 100% standalone, drop-in ABI-compatible Qwen 4 `B=1` routed expert NVFP4 gate+up+SwiGLU
/// decode kernel (`qwen4_experts_gate_up_nvfp4_decode`) driven by `TileSchedule`:
/// - Exact 12-parameter ABI (`x`, `topk_ids` without `__restrict__`; read-only weights/scales with `__restrict__`)
/// - Zero SMEM, barrier-free direct-L1 `x` reads
/// - Schedule-driven `LoadPolicy` (`EvictFirstL2` -> `L2::evict_first` + `L2::256B`) and `PdlPolicy`
/// - Bit-exact 4-way ILP `dot16_e2m1_bf16` + BF16-rounded `siluf(g_bf) * u_bf` epilogue.
#[expect(
    clippy::too_many_arguments,
    reason = "Delegates Qwen 4 NVFP4 grouped expert gate+up+SwiGLU decode directly through ContractSpec."
)]
pub(super) fn emit_qwen4_experts_gate_up_nvfp4_decode(
    out: &mut String,
    sym: &str,
    default_top_k: usize,
    default_hidden: usize,
    default_inter: usize,
    program: &KernelProgram,
    arch: TargetArch,
    is_sm89: bool,
    pdl_enabled: bool,
) -> [u32; 3] {
    let spec = crate::dsl::contract_ir::ContractSpec::qwen4_experts_gate_up_nvfp4_decode(
        default_hidden,
        default_inter,
        default_top_k,
    );
    crate::dsl::lower_contract_cuda::emit_contract_cuda(
        out,
        sym,
        &spec,
        program,
        arch,
        is_sm89,
        pdl_enabled,
    )
}

#[expect(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    reason = "Passes unpacked KernelBody::MoeCombine fields directly for CUDA codegen."
)]
pub(super) fn emit_moe_combine(
    out: &mut String,
    sym: &str,
    hidden: usize,
    top_k: usize,
    weight_enc: QuantEncoding,
    shared_gate: bool,
    program: &KernelProgram,
    arch: TargetArch,
    is_sm89: bool,
    pdl_enabled: bool,
    req: EpilogueRequirements,
) -> [u32; 3] {
    let sched = &program.schedule;
    let warps = sched.block_threads / 32;
    let rows_per_block = warps * sched.rows_per_warp;
    let grid_x = (hidden as u32).div_ceil(rows_per_block);
    if shared_gate && weight_enc == QuantEncoding::Nvfp4 {
        let spec = crate::dsl::contract_ir::ContractSpec::qwen4_experts_down_combine_nvfp4_decode(
            hidden, 512, top_k,
        );
        return crate::dsl::lower_contract_cuda::emit_contract_cuda(
            out,
            sym,
            &spec,
            program,
            arch,
            is_sm89,
            pdl_enabled,
        );
    }
    let grid_y = top_k as u32;

    let w_ty = weight_enc.cuda_storage_type();
    let params = [
        ptr_param(w_ty, "w_down", ArgRole::ReadOnlyWeight, true, pdl_enabled),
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
        ptr_param(
            "__nv_bfloat16",
            "expert_in",
            ArgRole::ActivationIn,
            true,
            pdl_enabled,
        ),
        ptr_param(
            "int32_t",
            "expert_ids",
            ArgRole::Metadata,
            true,
            pdl_enabled,
        ),
        ptr_param(
            "float",
            "expert_weights",
            ArgRole::Metadata,
            true,
            pdl_enabled,
        ),
        ptr_param("float", "out", ArgRole::Output, false, pdl_enabled),
        "int hidden".to_owned(),
        "int intermediate".to_owned(),
        "int pdl_active".to_owned(),
    ];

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
    let load_w = if sched.load_policy == LoadPolicy::EvictFirstL2 {
        "siphon_dsl::load_weight_evict(w_vec + idx, l2_policy)"
    } else {
        "siphon_dsl::load_weight_stream(w_vec + idx)"
    };

    let _ = writeln!(
        out,
        "\nextern \"C\" __global__ {}{}\nvoid {sym}(\n    {}\n) {{",
        cluster_attr(sched, is_sm89),
        launch_bounds_attr(sched),
        params.join(",\n    ")
    );
    let row_bytes_expr = if weight_enc == QuantEncoding::Int8 {
        "static_cast<size_t>(intermediate)"
    } else {
        "static_cast<size_t>(intermediate) / 2"
    };
    let _ = writeln!(
        out,
        "    constexpr int kBlockThreads = {};\n\
         constexpr int kRowsPerWarp = {};\n\
         constexpr int kPreloadStages = {preload};\n\
         constexpr int kDefaultHidden = {hidden};\n\
         constexpr int kTopK = {top_k};\n\
         (void)kDefaultHidden; (void)kTopK; (void)kPreloadStages;\n\
         const int lane = static_cast<int>(threadIdx.x) & 31;\n\
         const int warp = static_cast<int>(threadIdx.x) >> 5;\n\
         const int row_base = (static_cast<int>(blockIdx.x) * (kBlockThreads / 32) + warp) * kRowsPerWarp;\n\
         const int slot = static_cast<int>(blockIdx.y);\n\
         const size_t row_bytes = {row_bytes_expr};\n\
         const int vecs_per_row = static_cast<int>(row_bytes / 16);",
        sched.block_threads, sched.rows_per_warp
    );
    if sched.load_policy == LoadPolicy::EvictFirstL2 {
        let _ = writeln!(
            out,
            "    const uint64_t l2_policy = siphon_dsl::evict_first_policy();"
        );
    }
    if pdl_enabled && sched.pdl.wait_after_preload {
        let _ = writeln!(out, "    if (pdl_active) {{ siphon_dsl::pdl_wait(); }}");
    } else {
        let _ = writeln!(out, "    (void)pdl_active;");
    }

    let inner_dot = if weight_enc == QuantEncoding::Int8 {
        format!(
            "             for (int idx = lane; idx < vecs_per_row; idx += 32) {{\n\
                 const uint4 wv = {load_w};\n\
                 const uint4* xv = reinterpret_cast<const uint4*>(x_slot) + idx * 2;\n\
                 const uint4 r0 = xv[0], r1 = xv[1];\n\
                 const float4 x0 = make_float4(siphon_dsl::bf16_lo(r0.x), siphon_dsl::bf16_hi(r0.x), siphon_dsl::bf16_lo(r0.y), siphon_dsl::bf16_hi(r0.y));\n\
                 const float4 x1 = make_float4(siphon_dsl::bf16_lo(r0.z), siphon_dsl::bf16_hi(r0.z), siphon_dsl::bf16_lo(r0.w), siphon_dsl::bf16_hi(r0.w));\n\
                 const float4 x2 = make_float4(siphon_dsl::bf16_lo(r1.x), siphon_dsl::bf16_hi(r1.x), siphon_dsl::bf16_lo(r1.y), siphon_dsl::bf16_hi(r1.y));\n\
                 const float4 x3 = make_float4(siphon_dsl::bf16_lo(r1.z), siphon_dsl::bf16_hi(r1.z), siphon_dsl::bf16_lo(r1.w), siphon_dsl::bf16_hi(r1.w));\n\
                 acc += (siphon_dsl::dot4_i8_f4(wv.x, x0) + siphon_dsl::dot4_i8_f4(wv.y, x1)) +\n\
                        (siphon_dsl::dot4_i8_f4(wv.z, x2) + siphon_dsl::dot4_i8_f4(wv.w, x3));\n\
             }}\n\
             (void)w_scales;"
        )
    } else {
        format!(
            "             for (int idx = lane; idx < vecs_per_row; idx += 32) {{\n\
                 const uint4 wv = {load_w};\n\
                 const uint32_t words[4] = {{wv.x, wv.y, wv.z, wv.w}};\n\
                 const size_t sb = global_row * static_cast<size_t>(intermediate / 16) + static_cast<size_t>(idx * 2);\n\
                 const float sc0 = w_scales ? siphon_dsl::e4m3_to_f32(w_scales[sb]) : 1.0f;\n\
                 const float sc1 = w_scales ? siphon_dsl::e4m3_to_f32(w_scales[sb + 1]) : 1.0f;\n\
                 __half2 g0 = __float2half2_rn(0.0f);\n\
                 __half2 g1 = __float2half2_rn(0.0f);\n\
                 #pragma unroll\n\
                 for (int wi = 0; wi < 4; ++wi) {{\n\
                     const uint32_t wd = words[wi];\n\
                     #pragma unroll\n\
                     for (int bi = 0; bi < 4; ++bi) {{\n\
                         const int c = idx * 32 + wi * 8 + bi * 2;\n\
                         const __half2 wh = siphon_dsl::e2m1x2_to_half2((wd >> (bi * 8)) & 0xffu);\n\
                         const __half2 xh = __floats2half2_rn(__bfloat162float(x_slot[c]), __bfloat162float(x_slot[c + 1]));\n\
                         if (wi < 2) g0 = __hfma2(wh, xh, g0); else g1 = __hfma2(wh, xh, g1);\n\
                     }}\n\
                 }}\n\
                 acc = fmaf(sc0, __low2float(g0) + __high2float(g0), acc);\n\
                 acc = fmaf(sc1, __low2float(g1) + __high2float(g1), acc);\n\
             }}"
        )
    };
    let _ = writeln!(
        out,
        "    const int expert_id = expert_ids[slot];\n\
         const float expert_weight = expert_weights[slot];\n\
         const __nv_bfloat16* x_slot = expert_in + static_cast<size_t>(slot) * static_cast<size_t>(intermediate);\n\
         #pragma unroll\n\
         for (int r = 0; r < kRowsPerWarp; ++r) {{\n\
             const int row = row_base + r;\n\
             if (row >= hidden) continue;\n\
             const size_t global_row = static_cast<size_t>(expert_id) * static_cast<size_t>(hidden) + static_cast<size_t>(row);\n\
             const uint4* w_vec = reinterpret_cast<const uint4*>(reinterpret_cast<const uint8_t*>(w_down) + global_row * row_bytes);\n\
             float acc = 0.0f;\n\
{inner_dot}\n\
             float val = siphon_dsl::warp_reduce_sum(acc);\n\
             const float outer_scale = w_outer ? w_outer[global_row] : 1.0f;\n\
             if (lane == 0) {{"
    );

    let epilogue_ctx = EpilogueContext {
        acc: "val",
        gate: "val",
        outer_scale: "outer_scale",
        residual_expr: "0.0f",
        bias_expr: "0.0f",
        scatter_weight: "expert_weight",
        out_buf: "out",
        out_scale_buf: "nullptr",
        out_idx: "row",
        default_out_enc: req.quantize_out.unwrap_or(QuantEncoding::F32),
        indent: "                ",
    };
    out.push_str(&emit_cuda_epilogue(&program.epilogue, &epilogue_ctx));
    let _ = writeln!(out, "            }}\n        }}");

    if pdl_enabled && matches!(sched.pdl.trigger, PdlTrigger::AfterStore) {
        let _ = writeln!(out, "    siphon_dsl::pdl_trigger();");
    }
    let _ = writeln!(out, "}}");
    [grid_x, grid_y, 1]
}

pub(super) fn emit_moe_router_cuda(
    out: &mut String,
    sym: &str,
    num_experts: usize,
    top_k: usize,
    sigmoid_bias: bool,
    program: &KernelProgram,
    is_sm89: bool,
) -> [u32; 3] {
    let sched = &program.schedule;
    let _ = writeln!(
        out,
        "\nstatic __device__ __forceinline__ uint32_t {sym}_f2ord(float x) {{\n\
             const uint32_t u = __float_as_uint(x);\n\
             return (u & 0x80000000u) ? ~u : (u | 0x80000000u);\n\
         }}\n\
         static __device__ __forceinline__ void {sym}_bitonic_desc(uint64_t& key, float& val) {{\n\
             const int lane = threadIdx.x & 31;\n\
         #pragma unroll\n\
             for (int size = 2; size <= 32; size <<= 1) {{\n\
                 const bool dir = (lane & size) == 0;\n\
         #pragma unroll\n\
                 for (int stride = size >> 1; stride > 0; stride >>= 1) {{\n\
                     const uint32_t lo = static_cast<uint32_t>(key);\n\
                     const uint32_t hi = static_cast<uint32_t>(key >> 32);\n\
                     const uint32_t o_lo = __shfl_xor_sync(0xffffffffu, lo, stride);\n\
                     const uint32_t o_hi = __shfl_xor_sync(0xffffffffu, hi, stride);\n\
                     const uint64_t o_key = (static_cast<uint64_t>(o_hi) << 32) | o_lo;\n\
                     const float o_val = __shfl_xor_sync(0xffffffffu, val, stride);\n\
                     const bool swap = ((lane & stride) == 0) == dir ? (o_key > key) : (o_key < key);\n\
                     if (swap) {{ key = o_key; val = o_val; }}\n\
                 }}\n\
             }}\n\
         }}\n\
         extern \"C\" __global__ {}{}\nvoid {sym}(\n\
             const float* logits,\n\
             const float* __restrict__ bias,\n\
             int32_t* indices,\n\
             float* weights,\n\
             int rows,\n\
             float route_scale\n\
         ) {{\n\
             constexpr int kExperts = {num_experts};\n\
             constexpr int kTopK = {top_k};\n\
             (void){sigmoid_bias};\n\
             __shared__ uint64_t top_key[32];\n\
             __shared__ float top_val[32];\n\
             const int row = static_cast<int>(blockIdx.x);\n\
             if (row >= rows) return;\n\
             const int e = static_cast<int>(threadIdx.x);\n\
             const int warp = e >> 5;\n\
             const int lane = e & 31;\n\
             const float b = __ldg(bias + e);\n\
             const float total = logits[static_cast<size_t>(row) * kExperts + e];\n\
             const float y = 1.0f / (1.0f + expf(fabsf(total)));\n\
             const float sc = (total < 0.0f) ? y : (1.0f - y);\n\
             uint64_t key = (static_cast<uint64_t>({sym}_f2ord(sc + b)) << 32) | static_cast<uint32_t>(kExperts - 1 - e);\n\
             float val = sc;\n\
             {sym}_bitonic_desc(key, val);\n\
             if (lane < kTopK) {{\n\
                 top_key[warp * kTopK + lane] = key;\n\
                 top_val[warp * kTopK + lane] = val;\n\
             }}\n\
             __syncthreads();\n\
             if (warp == 0) {{\n\
                 key = top_key[lane];\n\
                 val = top_val[lane];\n\
                 {sym}_bitonic_desc(key, val);\n\
                 float sum = 0.0f;\n\
         #pragma unroll\n\
                 for (int k = 0; k < kTopK; ++k) {{ sum += __shfl_sync(0xffffffffu, val, k); }}\n\
                 if (lane < kTopK) {{\n\
                     indices[static_cast<size_t>(row) * kTopK + lane] = (kExperts - 1) - static_cast<int>(key & 0xffffffffu);\n\
                     weights[static_cast<size_t>(row) * kTopK + lane] = (sum > 0.0f) ? (val / sum) * route_scale : 0.0f;\n\
                 }}\n\
             }}\n\
         }}",
        cluster_attr(sched, is_sm89),
        launch_bounds_attr(sched),
    );
    [1, 1, 1]
}

pub(super) fn emit_argmax_partials_cuda(
    out: &mut String,
    sym: &str,
    block_threads: usize,
    program: &KernelProgram,
    is_sm89: bool,
    pdl_enabled: bool,
) -> [u32; 3] {
    let sched = &program.schedule;
    let threads = block_threads.max(32);
    let warps = threads / 32;
    let pdl_w = if pdl_enabled {
        "siphon_dsl::pdl_wait();"
    } else {
        ""
    };
    let pdl_t = if pdl_enabled {
        "siphon_dsl::pdl_trigger();"
    } else {
        ""
    };
    let _ = writeln!(
        out,
        "\nextern \"C\" __global__ {}{}\nvoid {sym}(\n\
             const float* vals,\n\
             const int32_t* idxs,\n\
             uint32_t* out_ids,\n\
             int rows,\n\
             int count,\n\
             int stride\n\
         ) {{\n\
             const int r = static_cast<int>(blockIdx.x);\n\
             if (r >= rows) return;\n\
             __shared__ float s_val[{warps}];\n\
             __shared__ int s_idx[{warps}];\n\
             const int tid = static_cast<int>(threadIdx.x);\n\
             const int warp = tid >> 5;\n\
             const int lane = tid & 31;\n\
             {pdl_w}\n\
             {pdl_t}\n\
             const float* vrow = vals + static_cast<uint64_t>(r) * stride;\n\
             const int* irow = idxs + static_cast<uint64_t>(r) * stride;\n\
             const float neg_inf = -__int_as_float(0x7f800000);\n\
             const int int_max = 0x7fffffff;\n\
             float best_v = neg_inf;\n\
             int best_i = int_max;\n\
             auto consider = [&](float v, int idx) {{\n\
                 if (siphon_dsl::argmax_better(v, idx, best_v, best_i)) {{ best_v = v; best_i = idx; }}\n\
             }};\n\
             if (((reinterpret_cast<uint64_t>(vrow) & 15ull) == 0ull) &&\n\
                 ((reinterpret_cast<uint64_t>(irow) & 15ull) == 0ull)) {{\n\
                 const int nvecs = count >> 2;\n\
                 const float4* vf4 = reinterpret_cast<const float4*>(vrow);\n\
                 const int4* vi4 = reinterpret_cast<const int4*>(irow);\n\
                 for (int v = tid; v < nvecs; v += {threads}) {{\n\
                     const float4 fv = vf4[v];\n\
                     const int4 iv = vi4[v];\n\
                     consider(fv.x, iv.x); consider(fv.y, iv.y); consider(fv.z, iv.z); consider(fv.w, iv.w);\n\
                 }}\n\
                 const int tail = (nvecs << 2) + tid;\n\
                 if (tail < count) {{ consider(vrow[tail], irow[tail]); }}\n\
             }} else {{\n\
                 for (int i = tid; i < count; i += {threads}) {{ consider(vrow[i], irow[i]); }}\n\
             }}\n\
         #pragma unroll\n\
             for (int offset = 16; offset > 0; offset >>= 1) {{\n\
                 const float ov = __shfl_xor_sync(0xffffffffu, best_v, offset);\n\
                 const int oi = __shfl_xor_sync(0xffffffffu, best_i, offset);\n\
                 consider(ov, oi);\n\
             }}\n\
             if (lane == 0) {{ s_val[warp] = best_v; s_idx[warp] = best_i; }}\n\
             __syncthreads();\n\
             if (warp == 0) {{\n\
                 float bv = (lane < {warps}) ? s_val[lane] : neg_inf;\n\
                 int bi = (lane < {warps}) ? s_idx[lane] : int_max;\n\
         #pragma unroll\n\
                 for (int offset = {half_w}; offset > 0; offset >>= 1) {{\n\
                     const float ov = __shfl_xor_sync(0xffffffffu, bv, offset);\n\
                     const int oi = __shfl_xor_sync(0xffffffffu, bi, offset);\n\
                     if (siphon_dsl::argmax_better(ov, oi, bv, bi)) {{ bv = ov; bi = oi; }}\n\
                 }}\n\
                 if (lane == 0) {{ out_ids[r] = static_cast<uint32_t>(bi); }}\n\
             }}\n\
         }}",
        cluster_attr(sched, is_sm89),
        launch_bounds_attr(sched),
        half_w = (warps / 2).max(1),
    );
    [1, 1, 1]
}

#[expect(
    clippy::too_many_arguments,
    clippy::if_not_else,
    reason = "Direct CUDA codegen for declarative Hint4XlMoe (gate_up first, then down_combine)."
)]
pub(super) fn emit_hint4xl_moe_cuda(
    out: &mut String,
    sym: &str,
    hidden: usize,
    intermediate: usize,
    top_k: usize,
    is_down: bool,
    out_enc: QuantEncoding,
    program: &KernelProgram,
) -> [u32; 3] {
    let threads = program.schedule.block_threads.max(32);
    let warps = (threads / 32).max(1);
    let out_ty = out_enc.cuda_storage_type();
    let store = cuda_store_fn(out_enc);
    if !is_down {
        let grid_x = (intermediate as u32).div_ceil(warps).max(1);
        let _ = writeln!(
            out,
            "\nextern \"C\" __global__ void {sym}(\n\
                 const int8_t* __restrict__ x_i8, const float* __restrict__ x_scales,\n\
                 const int* __restrict__ topk_ids, const uint8_t* __restrict__ w_gu,\n\
                 const uint8_t* __restrict__ sel_gu, const float* __restrict__ sc_gu,\n\
                 const int8_t* __restrict__ lut_table, {out_ty}* __restrict__ mid_out,\n\
                 int hidden, int inter\n\
             ) {{\n\
                 (void){hidden}; int slot = blockIdx.y; int row = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);\n\
                 if (row >= inter) return; int lane = threadIdx.x & 31; int eid = topk_ids[slot];\n\
                 size_t g_row = static_cast<size_t>(eid) * 2 * inter + row; size_t u_row = g_row + inter;\n\
                 float ag = 0.0f, au = 0.0f;\n\
                 for (int blk = lane; blk < (hidden >> 4); blk += 32) {{\n\
                     int og = int(sel_gu[g_row * (hidden >> 4) + blk]) << 4;\n\
                     int ou = int(sel_gu[u_row * (hidden >> 4) + blk]) << 4;\n\
                     int dg = 0, du = 0;\n\
                     for (int j = 0; j < 8; ++j) {{\n\
                         uint8_t bg = w_gu[g_row * (hidden >> 1) + blk * 8 + j];\n\
                         uint8_t bu = w_gu[u_row * (hidden >> 1) + blk * 8 + j];\n\
                         int x0 = int(x_i8[blk * 16 + j * 2]), x1 = int(x_i8[blk * 16 + j * 2 + 1]);\n\
                         dg += x0 * int(lut_table[og | (bg & 15)]) + x1 * int(lut_table[og | (bg >> 4)]);\n\
                         du += x0 * int(lut_table[ou | (bu & 15)]) + x1 * int(lut_table[ou | (bu >> 4)]);\n\
                     }}\n\
                     float xs = x_scales[blk >> 4]; ag += float(dg) * xs; au += float(du) * xs;\n\
                 }}\n\
                 for (int off = 16; off > 0; off >>= 1) {{ ag += __shfl_xor_sync(0xffffffffu, ag, off); au += __shfl_xor_sync(0xffffffffu, au, off); }}\n\
                 if (lane == 0) {{ float g = ag * sc_gu[g_row]; mid_out[static_cast<size_t>(slot) * inter + row] = {store}((g / (1.0f + expf(-g))) * (au * sc_gu[u_row])); }}\n\
             }}"
        );
        [grid_x, top_k as u32, 1]
    } else {
        let grid_x = (hidden as u32).div_ceil(warps).max(1);
        let _ = writeln!(
            out,
            "\nextern \"C\" __global__ void {sym}(\n\
                 const int8_t* __restrict__ mid_i8, const float* __restrict__ mid_scales,\n\
                 const int* __restrict__ topk_ids, const float* __restrict__ topk_weights,\n\
                 const uint8_t* __restrict__ w_down, const uint8_t* __restrict__ sel_down,\n\
                 const float* __restrict__ sc_down, const int8_t* __restrict__ lut_table,\n\
                 {out_ty}* __restrict__ out_buf, int hidden, int inter, int top_k\n\
             ) {{\n\
                 (void){intermediate}; (void){top_k}; int col = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);\n\
                 if (col >= hidden) return; int lane = threadIdx.x & 31; float total = 0.0f;\n\
                 int num_hblks = inter >> 8;\n\
                 for (int slot = 0; slot < top_k; ++slot) {{\n\
                     int eid = topk_ids[slot]; size_t wr = static_cast<size_t>(eid) * hidden + col;\n\
                     float acc = 0.0f;\n\
                     for (int blk = lane; blk < (inter >> 4); blk += 32) {{\n\
                         int o = int(sel_down[wr * (inter >> 4) + blk]) << 4; int d = 0;\n\
                         for (int j = 0; j < 8; ++j) {{\n\
                             uint8_t b = w_down[wr * (inter >> 1) + blk * 8 + j];\n\
                             d += int(mid_i8[static_cast<size_t>(slot) * inter + blk * 16 + j * 2]) * int(lut_table[o | (b & 15)]);\n\
                             d += int(mid_i8[static_cast<size_t>(slot) * inter + blk * 16 + j * 2 + 1]) * int(lut_table[o | (b >> 4)]);\n\
                         }}\n\
                         acc += float(d) * mid_scales[slot * num_hblks + (blk >> 4)];\n\
                     }}\n\
                     total += acc * topk_weights[slot] * sc_down[wr];\n\
                 }}\n\
                 for (int off = 16; off > 0; off >>= 1) total += __shfl_xor_sync(0xffffffffu, total, off);\n\
                 if (lane == 0) out_buf[col] = {store}(total);\n\
             }}"
        );
        [grid_x, 1, 1]
    }
}
