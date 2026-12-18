//! Zero-overhead CUDA C++ lowering for [`crate::dsl::contract_ir::ContractSpec`].
//!
//! Lowers composable contractions (`DenseGemv`, `GroupedMoeGateUp`, `GroupedMoeDownCombine`,
//! `TiledGemm`) using [`crate::dsl::codec::FormatCodec`] and the shared [`TileExpr`] epilogue DAG:
//! - Strict PDL `__restrict__` hygiene (`ArgRole::allows_cuda_restrict`)
//! - L2 `evict_first_l2` 256B streaming loads for read-only weights
//! - Pre-`pdl_wait()` weight preloading anchored via read-write `asm volatile("" : "+r"(...))`
//!   so `nvcc`/`ptxas` pins `LDG` strictly ahead of `ACQBULK` (`pre_loads >= 1`)
//! - Zero-SMEM, barrier-free direct-L1 register-resident decode paths (0 spills, 0 B stack)
//! - Inline `TileExpr` epilogue emission supporting arbitrary extra parameters & rounding

use std::collections::BTreeMap;
use std::fmt::Write as _;

use crate::dsl::{
    codec::{CudaCodecTier, FormatCodec},
    contract_ir::{AbsVqVariant, ContractGeometry, ContractSpec},
    schedule::{LoadPolicy, PdlTrigger, ReduceScope, TargetArch, TileSchedule},
    spec::{KernelProgram, QuantEncoding},
    tile_ir::{IndexExpr, TileBinaryOp, TileExpr, TileParam, TileUnaryOp},
};

/// Emits a [`ContractSpec`] as a zero-overhead CUDA `__global__` kernel into `out`.
///
/// Returns the default launch grid `[gx, gy, gz]`.
#[expect(
    clippy::too_many_lines,
    reason = "Dispatches all 6 ContractGeometry variants to their specialized CUDA emitters."
)]
pub fn emit_contract_cuda(
    out: &mut String,
    sym: &str,
    spec: &ContractSpec,
    program: &KernelProgram,
    arch: TargetArch,
    is_sm89: bool,
    pdl_enabled: bool,
) -> [u32; 3] {
    let sched = &program.schedule;
    let tier = CudaCodecTier::from_arch(arch);
    let _ = writeln!(
        out,
        "\n// Composable Contract IR ({}) | Weight: {} | Act: {} | Out: {} | Tier: {}",
        spec.geometry.keyword(),
        spec.weight_enc,
        spec.act_enc,
        spec.out_enc,
        tier.e2m1_decode_strategy()
    );

    let full_params = spec.full_cuda_params();
    let buf_encs: BTreeMap<&str, QuantEncoding> = full_params
        .iter()
        .filter_map(|p| match p {
            TileParam::Buffer { name, encoding, .. } => Some((name.as_str(), *encoding)),
            TileParam::Scalar { .. } => None,
        })
        .collect();
    let sig = format_cuda_signature(&full_params, pdl_enabled);
    let attrs = format!(
        "{}{}",
        cluster_attr(sched, is_sm89),
        launch_bounds_attr(sched)
    );

    match spec.geometry {
        ContractGeometry::DenseGemv { m, k } => emit_dense_gemv_cuda(
            out,
            sym,
            m,
            k,
            spec,
            sched,
            &sig,
            &attrs,
            &buf_encs,
            pdl_enabled,
        ),
        ContractGeometry::GroupedMoeGateUp {
            hidden,
            intermediate,
            top_k,
        } => emit_grouped_moe_gate_up_cuda(
            out,
            sym,
            hidden,
            intermediate,
            top_k,
            spec,
            sched,
            &sig,
            &attrs,
            &buf_encs,
            pdl_enabled,
        ),
        ContractGeometry::GroupedMoeDownCombine {
            hidden,
            intermediate,
            top_k,
        } => emit_grouped_moe_down_combine_cuda(
            out,
            sym,
            hidden,
            intermediate,
            top_k,
            spec,
            sched,
            &sig,
            &attrs,
            &buf_encs,
            pdl_enabled,
        ),
        ContractGeometry::GroupedMoeAbsVqW1 {
            hidden,
            intermediate,
            top_k,
            variant,
        } => emit_grouped_moe_absvq_w1_cuda(
            out,
            sym,
            hidden,
            intermediate,
            top_k,
            variant,
            spec,
            sched,
            &sig,
            &attrs,
            &buf_encs,
            pdl_enabled,
        ),
        ContractGeometry::GroupedMoeAbsVqW2Combine {
            hidden,
            intermediate,
            top_k,
            variant,
        } => emit_grouped_moe_absvq_w2_combine_cuda(
            out,
            sym,
            hidden,
            intermediate,
            top_k,
            variant,
            spec,
            sched,
            &sig,
            &attrs,
            &buf_encs,
            pdl_enabled,
        ),
        ContractGeometry::TiledGemm { m, n, k } => emit_tiled_gemm_cuda(
            out,
            sym,
            m,
            n,
            k,
            spec,
            sched,
            &sig,
            &attrs,
            &buf_encs,
            pdl_enabled,
        ),
        ContractGeometry::Conv2d {
            kernel_h,
            kernel_w,
            stride,
            pad,
            ..
        } => {
            let mut acc_map = BTreeMap::new();
            acc_map.insert("acc", "acc");
            let epi = spec.epilogue.as_ref().map_or_else(
                || "acc".to_owned(),
                |e| emit_cuda_epilogue_expr(e, &acc_map, &buf_encs, "row", "0", "oc"),
            );
            let st = match spec.out_enc {
                QuantEncoding::U8 => {
                    format!("static_cast<uint8_t>(rintf(fminf(fmaxf({epi}, 0.0f), 255.0f)))")
                }
                QuantEncoding::F32 => epi,
                other => FormatCodec::for_encoding(other)
                    .map_or_else(|| epi.clone(), |c| c.cuda_encode_scalar(&epi)),
            };
            let _ = writeln!(
                out,
                "\n{attrs}extern \"C\" __global__ void {sym}(\n    {sig}\n) {{\n\
                     const int oc = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);\n\
                     const int row = static_cast<int>(blockIdx.y * blockDim.y + threadIdx.y);\n\
                     if (oc >= out_ch || row >= out_h * out_w) return;\n\
                     const int oh = row / out_w;\n\
                     const int ow = row - oh * out_w;\n\
                     const int K = {kernel_h} * {kernel_w} * in_ch;\n\
                     float acc = 0.0f;\n\
                     int w_off = 0;\n\
                     for (int ky = 0; ky < {kernel_h}; ++ky) {{\n\
                         const int iy = oh * {stride} + ky - {pad};\n\
                         for (int kx = 0; kx < {kernel_w}; ++kx) {{\n\
                             const int ix = ow * {stride} + kx - {pad};\n\
                             if (iy >= 0 && iy < in_h && ix >= 0 && ix < in_w) {{\n\
                                 const size_t x_base = (static_cast<size_t>(iy) * in_w + ix) * in_ch;\n\
                                 const size_t w_base = static_cast<size_t>(oc) * K + w_off;\n\
                                 for (int ic = 0; ic < in_ch; ++ic) {{\n\
                                     acc = fmaf(static_cast<float>(x[x_base + ic]), static_cast<float>(w[w_base + ic]), acc);\n\
                                 }}\n\
                             }}\n\
                             w_off += in_ch;\n\
                         }}\n\
                     }}\n\
                     out[static_cast<size_t>(row) * out_ch + oc] = {st};\n\
                 }}"
            );
            spec.default_grid(sched)
        }
    }
}

fn format_cuda_signature(params: &[TileParam], pdl_enabled: bool) -> String {
    params
        .iter()
        .map(|p| match p {
            TileParam::Buffer {
                name,
                role,
                encoding,
                read_only,
                ..
            } => {
                let c_ty = encoding.cuda_storage_type();
                let const_q = if *read_only { "const " } else { "" };
                let restrict_q = if role.allows_cuda_restrict(pdl_enabled)
                    || (*role == crate::dsl::ArgRole::Output && !*read_only)
                {
                    " __restrict__"
                } else {
                    ""
                };
                format!("{const_q}{c_ty}*{restrict_q} {name}")
            }
            TileParam::Scalar { name, encoding } => {
                let c_ty = match encoding {
                    QuantEncoding::I32 => "int",
                    other => other.cuda_storage_type(),
                };
                format!("{c_ty} {name}")
            }
        })
        .collect::<Vec<_>>()
        .join(",\n    ")
}

fn cluster_attr(sched: &TileSchedule, is_sm89: bool) -> String {
    if is_sm89 {
        return String::new();
    }
    if let ReduceScope::Cluster { size } = sched.reduce_scope {
        if size > 8 {
            format!("SIPHON_CLUSTER16_DIMS({size}) ")
        } else {
            format!("SIPHON_CLUSTER_DIMS({size}) ")
        }
    } else {
        String::new()
    }
}

fn launch_bounds_attr(sched: &TileSchedule) -> String {
    let threads = sched.block_threads.max(32);
    if sched.occupancy.min_blocks_per_sm > 0 {
        format!(
            "__launch_bounds__({}, {})",
            threads, sched.occupancy.min_blocks_per_sm
        )
    } else {
        format!("__launch_bounds__({threads})")
    }
}

// =============================================================================
// 1. DenseGemv CUDA Lowering (Zero-SMEM Direct-L1 + Read-Write PDL Anchor)
// =============================================================================

#[expect(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    reason = "Zero-SMEM register-resident CUDA GEMV with PDL preload anchoring and FormatCodec dispatch."
)]
fn emit_dense_gemv_cuda(
    out: &mut String,
    sym: &str,
    m: usize,
    k: usize,
    spec: &ContractSpec,
    sched: &TileSchedule,
    sig: &str,
    attrs: &str,
    buf_encs: &BTreeMap<&str, QuantEncoding>,
    pdl_enabled: bool,
) -> [u32; 3] {
    let codec = spec.weight_codec().expect("validated weight codec");
    let out_codec = spec.out_codec().expect("validated output codec");
    let threads = sched.block_threads.max(32);
    let warps = threads / 32;
    let rpw = sched.rows_per_warp.max(1);
    let rows_per_block = warps * rpw;
    let grid_x = (m as u32).div_ceil(rows_per_block).max(1);

    let low_reg_mode = sched.occupancy.max_registers.is_some_and(|r| r <= 64);
    let preload = if pdl_enabled && sched.pdl.wait_after_preload {
        if low_reg_mode {
            1
        } else {
            sched.preload_stages.clamp(1, 2)
        }
    } else {
        0
    };
    let use_evict = sched.load_policy == LoadPolicy::EvictFirstL2;
    let row_bytes_c = codec.row_bytes_expr("K");
    let scale_row_c = codec.scale_row_elems_expr("K");
    let load_u4_pre =
        FormatCodec::cuda_load_u4("w_vec + idx", sched.load_policy, "l2_policy", true);
    let load_u4_loop =
        FormatCodec::cuda_load_u4("w_row_vec + idx", sched.load_policy, "l2_policy", true);

    let _ = writeln!(
        out,
        "extern \"C\" __global__ {attrs}\nvoid {sym}(\n    {sig}\n) {{\n\
             constexpr int kBlockThreads = {threads};\n\
             constexpr int kWarps = {warps};\n\
             constexpr int kRowsPerWarp = {rpw};\n\
             constexpr int kPreloadStages = {preload};\n\
             constexpr int kDefaultM = {m};\n\
             constexpr int kDefaultK = {k};\n\
             (void)kBlockThreads; (void)kDefaultM; (void)kDefaultK; (void)kPreloadStages;\n\
             const int lane = static_cast<int>(threadIdx.x) & 31;\n\
             const int warp = static_cast<int>(threadIdx.x) >> 5;\n\
             const int row_base = (static_cast<int>(blockIdx.x) * kWarps + warp) * kRowsPerWarp;\n\
             const size_t row_bytes = {row_bytes_c};\n\
             const int vecs_per_row = static_cast<int>(row_bytes >> 4);"
    );
    if let Some(sr) = &scale_row_c {
        let _ = writeln!(out, "    const size_t scale_row_elems = {sr};");
    }
    if use_evict {
        let _ = writeln!(
            out,
            "    const uint64_t l2_policy = siphon_dsl::evict_first_policy();"
        );
    }

    // Stage 1: Preload read-only weight vectors & scales BEFORE pdl_wait(), pinned with "+r"/"+f".
    // Compute row pointers from `w` on demand instead of keeping pointer arrays live in registers.
    if preload > 0 {
        let _ = writeln!(
            out,
            "    // Preload read-only weight vectors BEFORE pdl_wait(), anchored via read-write register tie.\n\
                 uint4 w_pre[kRowsPerWarp][kPreloadStages];"
        );
        if codec.encoding == QuantEncoding::Nvfp4 {
            let _ = writeln!(out, "    uint16_t sc_pre[kRowsPerWarp][kPreloadStages];");
        }
        if codec.has_outer_scale() {
            let _ = writeln!(out, "    float outer_pre[kRowsPerWarp];");
        }
        let _ = writeln!(
            out,
            "    #pragma unroll\n\
                 for (int r = 0; r < kRowsPerWarp; ++r) {{\n\
                     const int row = row_base + r;\n\
                     const bool live = row < M;\n\
                     const size_t row_u = static_cast<size_t>(live ? row : 0);\n\
                     const uint4* w_vec = reinterpret_cast<const uint4*>(reinterpret_cast<const uint8_t*>(w) + row_u * row_bytes);"
        );
        if codec.has_outer_scale() {
            let _ = writeln!(
                out,
                "        outer_pre[r] = (live && w_outer != nullptr) ? w_outer[row_u] : 1.0f;"
            );
        }
        let _ = writeln!(
            out,
            "        #pragma unroll\n\
                     for (int s = 0; s < kPreloadStages; ++s) {{\n\
                         const int idx = s * 32 + lane;\n\
                         w_pre[r][s] = (live && idx < vecs_per_row) ? {load_u4_pre} : make_uint4(0, 0, 0, 0);"
        );
        if codec.encoding == QuantEncoding::Nvfp4 {
            let _ = writeln!(
                out,
                "            sc_pre[r][s] = (live && idx < vecs_per_row) ? reinterpret_cast<const uint16_t*>(w_scales + row_u * scale_row_elems)[idx] : 0u;"
            );
        }
        let _ = writeln!(out, "        }}\n    }}");

        // Read-write register-tie anchor prevents nvcc/ptxas from sinking LDG past ACQBULK!
        let mut tie_ops = vec![
            "\"+r\"(w_pre[0][0].x)".to_owned(),
            "\"+r\"(w_pre[0][0].y)".to_owned(),
            "\"+r\"(w_pre[0][0].z)".to_owned(),
            "\"+r\"(w_pre[0][0].w)".to_owned(),
        ];
        if codec.has_outer_scale() {
            tie_ops.push("\"+f\"(outer_pre[0])".to_owned());
        }
        let _ = writeln!(out, "    asm volatile(\"\" : {});", tie_ops.join(", "));
    }

    if pdl_enabled {
        let _ = writeln!(out, "    if (pdl_active) {{ siphon_dsl::pdl_wait(); }}");
    } else {
        let _ = writeln!(out, "    (void)pdl_active;");
    }

    if pdl_enabled && matches!(sched.pdl.trigger, PdlTrigger::EarlyStage(_)) {
        let _ = writeln!(out, "    siphon_dsl::pdl_trigger();");
    }

    // Accumulators for all kRowsPerWarp rows owned by this warp.
    let _ = writeln!(
        out,
        "    float acc_r[kRowsPerWarp];\n\
             #pragma unroll\n\
             for (int r = 0; r < kRowsPerWarp; ++r) {{ acc_r[r] = 0.0f; }}"
    );

    // Helper closure to emit a K-step across all kRowsPerWarp rows sharing one L1-cached x load!
    let emit_shared_x_step = |dst: &mut String, idx_expr: &str, use_pre: bool, ind: &str| {
        let wv_decl = if use_pre {
            "const uint4 _wv = w_pre[r][s];".to_owned()
        } else {
            format!(
                "const size_t _ru = static_cast<size_t>(min(row_base + r, M - 1));\n\
                 {ind}    const uint4* w_row_vec = reinterpret_cast<const uint4*>(reinterpret_cast<const uint8_t*>(w) + _ru * row_bytes);\n\
                 {ind}    const uint4 _wv = {load_u4_loop};"
            )
        };
        match codec.encoding {
            QuantEncoding::Nvfp4 if spec.act_enc == QuantEncoding::Bf16 => {
                let _ = writeln!(
                    dst,
                    "{ind}const uint32_t* _xp = reinterpret_cast<const uint32_t*>(x) + static_cast<size_t>({idx_expr}) * 16ull;\n\
                     {ind}#pragma unroll\n\
                     {ind}for (int r = 0; r < kRowsPerWarp; ++r) {{\n\
                     {ind}    {wv_decl}"
                );
                if use_pre {
                    let _ = writeln!(dst, "{ind}    const uint16_t _scp = sc_pre[r][s];");
                } else {
                    let _ = writeln!(
                        dst,
                        "{ind}    const uint16_t _scp = reinterpret_cast<const uint16_t*>(w_scales + _ru * scale_row_elems)[{idx_expr}];"
                    );
                }
                let _ = writeln!(
                    dst,
                    "{ind}    acc_r[r] = fmaf(siphon_dsl::dot16_e2m1_bf16(_xp, _wv.x, _wv.y), siphon_dsl::e4m3_to_f32(static_cast<uint8_t>(_scp & 0xffu)), acc_r[r]);\n\
                     {ind}    acc_r[r] = fmaf(siphon_dsl::dot16_e2m1_bf16(_xp + 8, _wv.z, _wv.w), siphon_dsl::e4m3_to_f32(static_cast<uint8_t>(_scp >> 8)), acc_r[r]);\n\
                     {ind}}}"
                );
            }
            QuantEncoding::Fp8E4m3 => {
                let load_x = FormatCodec::cuda_emit_load_act_f4(
                    spec.act_enc,
                    "_xf",
                    "x",
                    &format!("static_cast<size_t>({idx_expr}) * 16ull"),
                    4,
                    ind,
                );
                dst.push_str(&load_x);
                let _ = writeln!(
                    dst,
                    "{ind}#pragma unroll\n\
                     {ind}for (int r = 0; r < kRowsPerWarp; ++r) {{\n\
                     {ind}    {wv_decl}\n\
                     {ind}    acc_r[r] += (siphon_dsl::dot4_e4m3_f4(_wv.x, _xf0) + siphon_dsl::dot4_e4m3_f4(_wv.y, _xf1)) +\n\
                     {ind}                (siphon_dsl::dot4_e4m3_f4(_wv.z, _xf2) + siphon_dsl::dot4_e4m3_f4(_wv.w, _xf3));\n\
                     {ind}}}"
                );
            }
            QuantEncoding::Int8 if spec.act_enc == QuantEncoding::Int8 => {
                let _ = writeln!(
                    dst,
                    "{ind}const uint4 _xi = reinterpret_cast<const uint4*>(x)[{idx_expr}];\n\
                     {ind}#pragma unroll\n\
                     {ind}for (int r = 0; r < kRowsPerWarp; ++r) {{\n\
                     {ind}    {wv_decl}\n\
                     {ind}    acc_r[r] += static_cast<float>(siphon_dsl::dot16_i8_dp4a(_wv, _xi, 0));\n\
                     {ind}}}"
                );
            }
            _ => {
                let scale_ptr = codec.has_block_scales().then_some("_ws_row");
                let chunk = codec.cuda_emit_dot_u4_chunk(
                    spec.act_enc,
                    "_wv",
                    scale_ptr,
                    "x",
                    idx_expr,
                    "acc_r[r]",
                    &format!("{ind}    "),
                );
                let scale_decl = if codec.has_block_scales() {
                    let s_ty = codec.block_scale_enc.unwrap().cuda_storage_type();
                    format!(
                        "{ind}    const {s_ty}* _ws_row = w_scales + static_cast<size_t>(min(row_base + r, M - 1)) * scale_row_elems;\n"
                    )
                } else {
                    String::new()
                };
                let _ = writeln!(
                    dst,
                    "{ind}#pragma unroll\n\
                     {ind}for (int r = 0; r < kRowsPerWarp; ++r) {{\n\
                     {ind}    {wv_decl}\n\
                     {scale_decl}{chunk}{ind}}}"
                );
            }
        }
    };

    // Consume preloaded stages first.
    if preload > 0 {
        let _ = writeln!(
            out,
            "    #pragma unroll\n\
                 for (int s = 0; s < kPreloadStages; ++s) {{\n\
                     const int idx = s * 32 + lane;\n\
                     if (idx < vecs_per_row) {{"
        );
        emit_shared_x_step(out, "idx", true, "            ");
        let _ = writeln!(out, "        }}\n    }}");
    }

    // Main K loop for remaining chunks.
    let start_off = preload * 32;
    let _ = writeln!(
        out,
        "    for (int idx = {start_off} + lane; idx < vecs_per_row; idx += 32) {{"
    );
    emit_shared_x_step(out, "idx", false, "        ");
    let _ = writeln!(out, "    }}");

    if pdl_enabled && matches!(sched.pdl.trigger, PdlTrigger::BeforeEpilogue) {
        let _ = writeln!(out, "    siphon_dsl::pdl_trigger();");
    }

    // Warp reduction + inline TileExpr epilogue store for each row owned by this warp.
    let mut acc_map = BTreeMap::new();
    acc_map.insert("acc", "val");
    if codec.has_outer_scale() {
        acc_map.insert("outer_scale", "outer_val");
    }
    let epilogue_c = if let Some(expr) = &spec.epilogue {
        emit_cuda_epilogue_expr(expr, &acc_map, buf_encs, "row", "0", "0")
    } else if codec.has_outer_scale() {
        "(val * outer_val)".to_owned()
    } else {
        "val".to_owned()
    };
    let store_expr = out_codec.cuda_encode_scalar(&epilogue_c);

    let _ = writeln!(
        out,
        "    #pragma unroll\n\
             for (int r = 0; r < kRowsPerWarp; ++r) {{\n\
                 const int row = row_base + r;\n\
                 const float val = siphon_dsl::warp_reduce_sum(acc_r[r]);\n\
                 if (lane == 0 && row < M) {{"
    );
    if codec.has_outer_scale() {
        if preload > 0 {
            let _ = writeln!(out, "            const float outer_val = outer_pre[r];");
        } else {
            let _ = writeln!(
                out,
                "            const float outer_val = (w_outer != nullptr) ? w_outer[row] : 1.0f;"
            );
        }
    }
    let _ = writeln!(
        out,
        "            out[row] = {store_expr};\n\
                 }}\n\
             }}"
    );
    if pdl_enabled && matches!(sched.pdl.trigger, PdlTrigger::AfterStore) {
        let _ = writeln!(out, "    siphon_dsl::pdl_trigger();");
    }
    let _ = writeln!(out, "}}");

    [grid_x, 1, 1]
}

// =============================================================================
// 2. GroupedMoeGateUp CUDA Lowering (Exact 12-Arg Siphon Decode ABI)
// =============================================================================

#[expect(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    reason = "Zero-SMEM direct-L1 CUDA grouped MoE gate+up lowering with specialized NVFP4 fast path and generic FormatCodec fallback."
)]
fn emit_grouped_moe_gate_up_cuda(
    out: &mut String,
    sym: &str,
    default_hidden: usize,
    default_inter: usize,
    default_top_k: usize,
    spec: &ContractSpec,
    sched: &TileSchedule,
    sig: &str,
    attrs: &str,
    buf_encs: &BTreeMap<&str, QuantEncoding>,
    pdl_enabled: bool,
) -> [u32; 3] {
    let codec = spec.weight_codec().expect("validated weight codec");
    let out_codec = spec.out_codec().expect("validated output codec");
    let threads = sched.block_threads.max(32);
    let warps = threads / 32;
    let grid_x = ((default_top_k * default_inter) as u32)
        .div_ceil(warps)
        .max(1);
    let use_evict = sched.load_policy == LoadPolicy::EvictFirstL2;

    let mut acc_map = BTreeMap::new();
    acc_map.insert("gate", "g_acc");
    acc_map.insert("up", "u_acc");
    let epilogue_c = if let Some(expr) = &spec.epilogue {
        emit_cuda_epilogue_expr(expr, &acc_map, buf_encs, "n", "slot", "0")
    } else {
        "(siphon_dsl::siluf(g_acc) * u_acc)".to_owned()
    };
    let store_expr = out_codec.cuda_encode_scalar(&epilogue_c);

    let _ = writeln!(
        out,
        "extern \"C\" __global__ {attrs}\nvoid {sym}(\n    {sig}\n) {{"
    );
    if pdl_enabled {
        let _ = writeln!(out, "    siphon_dsl::pdl_wait();");
        if matches!(sched.pdl.trigger, PdlTrigger::EarlyStage(_)) {
            let _ = writeln!(out, "    siphon_dsl::pdl_trigger();");
        }
    }

    let _ = writeln!(
        out,
        "    constexpr int kDefaultTopK = {default_top_k};\n\
             constexpr int kDefaultInter = {default_inter};\n\
             constexpr int kDefaultHidden = {default_hidden};\n\
             (void)kDefaultTopK; (void)kDefaultInter; (void)kDefaultHidden;\n\
             const int warp = static_cast<int>(threadIdx.x) >> 5;\n\
             const int lane = static_cast<int>(threadIdx.x) & 31;\n\
             const int warps_per_cta = static_cast<int>(blockDim.x) >> 5;\n\
             const int w_idx = static_cast<int>(blockIdx.x) * warps_per_cta + warp;\n\
             if (w_idx >= top_k * inter) return;"
    );

    if use_evict {
        let _ = writeln!(
            out,
            "    const uint64_t pol = siphon_dsl::evict_first_policy();"
        );
    }

    // Specialized zero-SMEM, 2x128-bit unrolled fast path for NVFP4 + BF16 + K=2048 + N=512
    // (100% matching qwen4_experts_gate_up_nvfp4_decode register/instruction layout).
    if codec.encoding == QuantEncoding::Nvfp4 && spec.act_enc == QuantEncoding::Bf16 {
        let gw0 = FormatCodec::cuda_load_u4("gw4 + lane", sched.load_policy, "pol", true);
        let gw1 = FormatCodec::cuda_load_u4("gw4 + lane + 32", sched.load_policy, "pol", true);
        let uw0 = FormatCodec::cuda_load_u4("uw4 + lane", sched.load_policy, "pol", true);
        let uw1 = FormatCodec::cuda_load_u4("uw4 + lane + 32", sched.load_policy, "pol", true);

        let _ = writeln!(
            out,
            "    const int groups = hidden >> 4;\n\
                 const uint32_t* x_u32 = reinterpret_cast<const uint32_t*>(x);\n\
                 if (groups == 128 && inter == 512) {{\n\
                     const int slot = w_idx >> 9;\n\
                     const int n = w_idx & 511;\n\
                     const int e = topk_ids[slot];\n\
                     const uint64_t row_idx = static_cast<uint64_t>(e) * 512ull + static_cast<uint64_t>(n);\n\
                     const uint4* gw4 = reinterpret_cast<const uint4*>(gate_w + row_idx * 1024ull);\n\
                     const uint4* uw4 = reinterpret_cast<const uint4*>(up_w + row_idx * 1024ull);\n\
                     const uint16_t* gs2 = reinterpret_cast<const uint16_t*>(gate_s + row_idx * 128ull);\n\
                     const uint16_t* us2 = reinterpret_cast<const uint16_t*>(up_s + row_idx * 128ull);\n\
                     const uint4 gw0 = {gw0};\n\
                     const uint4 gw1 = {gw1};\n\
                     const uint4 uw0 = {uw0};\n\
                     const uint4 uw1 = {uw1};\n\
                     const uint16_t gsc0 = gs2[lane];\n\
                     const uint16_t gsc1 = gs2[lane + 32];\n\
                     const uint16_t usc0 = us2[lane];\n\
                     const uint16_t usc1 = us2[lane + 32];\n\
                     const float g_s2 = gate_s2[e];\n\
                     const float u_s2 = up_s2[e];\n\
                     const int g0 = lane * 2;\n\
                     const int g1 = (lane + 32) * 2;\n\
                     float g_acc = fmaf(siphon_dsl::dot16_e2m1_bf16(&x_u32[g0 * 8], gw0.x, gw0.y),\n\
                                        siphon_dsl::e4m3_to_f32(static_cast<uint8_t>(gsc0 & 0xffu)), 0.0f);\n\
                     g_acc = fmaf(siphon_dsl::dot16_e2m1_bf16(&x_u32[(g0 + 1) * 8], gw0.z, gw0.w),\n\
                                  siphon_dsl::e4m3_to_f32(static_cast<uint8_t>(gsc0 >> 8)), g_acc);\n\
                     g_acc = fmaf(siphon_dsl::dot16_e2m1_bf16(&x_u32[g1 * 8], gw1.x, gw1.y),\n\
                                  siphon_dsl::e4m3_to_f32(static_cast<uint8_t>(gsc1 & 0xffu)), g_acc);\n\
                     g_acc = fmaf(siphon_dsl::dot16_e2m1_bf16(&x_u32[(g1 + 1) * 8], gw1.z, gw1.w),\n\
                                  siphon_dsl::e4m3_to_f32(static_cast<uint8_t>(gsc1 >> 8)), g_acc);\n\
                     float u_acc = fmaf(siphon_dsl::dot16_e2m1_bf16(&x_u32[g0 * 8], uw0.x, uw0.y),\n\
                                        siphon_dsl::e4m3_to_f32(static_cast<uint8_t>(usc0 & 0xffu)), 0.0f);\n\
                     u_acc = fmaf(siphon_dsl::dot16_e2m1_bf16(&x_u32[(g0 + 1) * 8], uw0.z, uw0.w),\n\
                                  siphon_dsl::e4m3_to_f32(static_cast<uint8_t>(usc0 >> 8)), u_acc);\n\
                     u_acc = fmaf(siphon_dsl::dot16_e2m1_bf16(&x_u32[g1 * 8], uw1.x, uw1.y),\n\
                                  siphon_dsl::e4m3_to_f32(static_cast<uint8_t>(usc1 & 0xffu)), u_acc);\n\
                     u_acc = fmaf(siphon_dsl::dot16_e2m1_bf16(&x_u32[(g1 + 1) * 8], uw1.z, uw1.w),\n\
                                  siphon_dsl::e4m3_to_f32(static_cast<uint8_t>(usc1 >> 8)), u_acc);\n\
                     g_acc = siphon_dsl::warp_reduce_sum(g_acc) * g_s2;\n\
                     u_acc = siphon_dsl::warp_reduce_sum(u_acc) * u_s2;"
        );
        if pdl_enabled && matches!(sched.pdl.trigger, PdlTrigger::BeforeEpilogue) {
            let _ = writeln!(out, "        siphon_dsl::pdl_trigger();");
        }
        let _ = writeln!(
            out,
            "        if (lane == 0) {{\n\
                         mid[static_cast<uint64_t>(slot) * 512ull + static_cast<uint64_t>(n)] = {store_expr};\n\
                     }}"
        );
        if pdl_enabled && matches!(sched.pdl.trigger, PdlTrigger::AfterStore) {
            let _ = writeln!(out, "        siphon_dsl::pdl_trigger();");
        }
        let _ = writeln!(out, "        return;\n    }}");
    }

    // Generic fallback for any FormatCodec and any (hidden, inter, top_k).
    let row_bytes_c = codec.row_bytes_expr("hidden");
    let scale_row_c = codec.scale_row_elems_expr("hidden");
    let load_gate_w = FormatCodec::cuda_load_u4("gw4 + idx", sched.load_policy, "pol", true);
    let load_up_w = FormatCodec::cuda_load_u4("uw4 + idx", sched.load_policy, "pol", true);

    let _ = writeln!(
        out,
        "    const size_t w_row_bytes = {row_bytes_c};\n\
             const int vecs_per_row = static_cast<int>(w_row_bytes >> 4);\n\
             const int slot = w_idx / inter;\n\
             const int n = w_idx - slot * inter;\n\
             const int e = topk_ids[slot];\n\
             const uint64_t row_idx = static_cast<uint64_t>(e) * static_cast<uint64_t>(inter) + static_cast<uint64_t>(n);\n\
             const uint4* gw4 = reinterpret_cast<const uint4*>(reinterpret_cast<const uint8_t*>(gate_w) + row_idx * w_row_bytes);\n\
             const uint4* uw4 = reinterpret_cast<const uint4*>(reinterpret_cast<const uint8_t*>(up_w) + row_idx * w_row_bytes);"
    );
    if let Some(sr) = &scale_row_c {
        let s_ty = codec.block_scale_enc.unwrap().cuda_storage_type();
        let _ = writeln!(
            out,
            "    const size_t s_row_elems = {sr};\n\
                 const {s_ty}* gs_row = gate_s + row_idx * s_row_elems;\n\
                 const {s_ty}* us_row = up_s + row_idx * s_row_elems;"
        );
    }
    let g_chunk = codec.cuda_emit_dot_u4_chunk(
        spec.act_enc,
        "gwv",
        codec.has_block_scales().then_some("gs_row"),
        "x",
        "idx",
        "g_acc",
        "        ",
    );
    let u_chunk = codec.cuda_emit_dot_u4_chunk(
        spec.act_enc,
        "uwv",
        codec.has_block_scales().then_some("us_row"),
        "x",
        "idx",
        "u_acc",
        "        ",
    );
    let _ = writeln!(
        out,
        "    float g_acc = 0.0f;\n\
             float u_acc = 0.0f;\n\
             for (int idx = lane; idx < vecs_per_row; idx += 32) {{\n\
                 const uint4 gwv = {load_gate_w};\n\
                 const uint4 uwv = {load_up_w};\n\
         {g_chunk}{u_chunk}    }}"
    );
    if codec.has_outer_scale() {
        let _ = writeln!(
            out,
            "    g_acc = siphon_dsl::warp_reduce_sum(g_acc) * gate_s2[e];\n\
                 u_acc = siphon_dsl::warp_reduce_sum(u_acc) * up_s2[e];"
        );
    } else {
        let _ = writeln!(
            out,
            "    g_acc = siphon_dsl::warp_reduce_sum(g_acc);\n\
                 u_acc = siphon_dsl::warp_reduce_sum(u_acc);"
        );
    }
    if pdl_enabled && matches!(sched.pdl.trigger, PdlTrigger::BeforeEpilogue) {
        let _ = writeln!(out, "    siphon_dsl::pdl_trigger();");
    }
    let _ = writeln!(
        out,
        "    if (lane == 0) {{\n\
                 mid[static_cast<uint64_t>(slot) * static_cast<uint64_t>(inter) + static_cast<uint64_t>(n)] = {store_expr};\n\
             }}"
    );
    if pdl_enabled && matches!(sched.pdl.trigger, PdlTrigger::AfterStore) {
        let _ = writeln!(out, "    siphon_dsl::pdl_trigger();");
    }
    let _ = writeln!(out, "}}");

    [grid_x, 1, 1]
}

// =============================================================================
// 3. GroupedMoeDownCombine CUDA Lowering (40-Load PDL Preload + "+r" Anchor)
// =============================================================================

#[expect(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    reason = "Exact-ABI zero-spill CUDA MoE down+combine lowering with 40-load pre-pdl_wait preload and sm_89 software pipelining."
)]
fn emit_grouped_moe_down_combine_cuda(
    out: &mut String,
    sym: &str,
    default_hidden: usize,
    default_inter: usize,
    default_top_k: usize,
    spec: &ContractSpec,
    sched: &TileSchedule,
    sig: &str,
    attrs: &str,
    buf_encs: &BTreeMap<&str, QuantEncoding>,
    pdl_enabled: bool,
) -> [u32; 3] {
    let codec = spec.weight_codec().expect("validated weight codec");
    let out_codec = spec.out_codec().expect("validated output codec");
    let threads = sched.block_threads.max(32);
    let warps = threads / 32;
    let grid_x = (default_hidden as u32).div_ceil(warps).max(1);
    let use_evict = sched.load_policy == LoadPolicy::EvictFirstL2;

    let mut acc_map = BTreeMap::new();
    acc_map.insert("routed", "total");
    let epilogue_c = if let Some(expr) = &spec.epilogue {
        emit_cuda_epilogue_expr(expr, &acc_map, buf_encs, "d", "0", "0")
    } else {
        "total".to_owned()
    };
    let store_expr = out_codec.cuda_encode_scalar(&epilogue_c);

    let round_expert_expr = match spec.round_expert {
        Some(QuantEncoding::Bf16) => "siphon_dsl::bf16_to_f32(siphon_dsl::f32_to_bf16(acc))",
        Some(QuantEncoding::F16) => "__half2float(__float2half_rn(acc))",
        _ => "acc",
    };

    let _ = writeln!(
        out,
        "extern \"C\" __global__ {attrs}\nvoid {sym}(\n    {sig}\n) {{\n\
             constexpr int kDefaultHidden = {default_hidden};\n\
             constexpr int kDefaultInter = {default_inter};\n\
             constexpr int kDefaultTopK = {default_top_k};\n\
             (void)kDefaultHidden; (void)kDefaultInter; (void)kDefaultTopK;\n\
             const int d = static_cast<int>(blockIdx.x) * {warps} + (static_cast<int>(threadIdx.x) >> 5);\n\
             const int lane = static_cast<int>(threadIdx.x) & 31;"
    );

    if codec.encoding == QuantEncoding::Nvfp4 && spec.act_enc == QuantEncoding::Bf16 {
        let load_dw_slot = FormatCodec::cuda_load_u2(
            "reinterpret_cast<const uint2*>(down_w + row_idx * 256ull) + lane",
            sched.load_policy,
            "pol",
        );
        let load_dw_cur = FormatCodec::cuda_load_u2(
            "reinterpret_cast<const uint2*>(down_w + row_cur * 256ull) + lane",
            sched.load_policy,
            "pol",
        );
        let load_dw_nxt = FormatCodec::cuda_load_u2(
            "reinterpret_cast<const uint2*>(down_w + row_n * 256ull) + lane",
            sched.load_policy,
            "pol",
        );
        let pdl_w = if pdl_enabled {
            "siphon_dsl::pdl_wait();"
        } else {
            ""
        };
        let pdl_t = if pdl_enabled && sched.pdl.trigger != PdlTrigger::None {
            "siphon_dsl::pdl_trigger();"
        } else {
            ""
        };

        let _ = writeln!(
            out,
            "    const uint32_t* mid_u32 = reinterpret_cast<const uint32_t*>(mid);\n\
                 if (top_k == 8 && inter == 512) {{\n\
                     const uint64_t pol = siphon_dsl::evict_first_policy();\n\
                     (void)pol;\n\
             #if !SIPHON_SM89\n\
                     const int dc = min(d, hidden - 1);\n\
                     float tw_r[8];\n\
                     uint2 dw_r[8];\n\
                     uint8_t ds_r[8];\n\
                     float s2_r[8];\n\
             #pragma unroll\n\
                     for (int slot = 0; slot < 8; ++slot) {{\n\
                         const int e = topk_ids[slot];\n\
                         tw_r[slot] = topk_weights[slot];\n\
                         const uint64_t row_idx = static_cast<uint64_t>(e) * static_cast<uint64_t>(hidden) + static_cast<uint64_t>(dc);\n\
                         dw_r[slot] = {load_dw_slot};\n\
                         ds_r[slot] = down_s[row_idx * 32ull + static_cast<uint64_t>(lane)];\n\
                         s2_r[slot] = down_s2[e];\n\
                     }}\n\
                     asm volatile(\"\" : \"+r\"(dw_r[0].x), \"+r\"(dw_r[0].y), \"+r\"(dw_r[7].x), \"+r\"(dw_r[7].y), \"+f\"(s2_r[0]), \"+f\"(tw_r[0]));\n\
                     {pdl_w}\n\
                     {pdl_t}\n\
                     if (d >= hidden) return;\n\
                     float total = 0.0f;\n\
             #pragma unroll\n\
                     for (int slot = 0; slot < 8; ++slot) {{\n\
                         const uint32_t* mp = mid_u32 + slot * 256 + lane * 8;\n\
                         const float dot = siphon_dsl::dot16_e2m1_bf16(mp, dw_r[slot].x, dw_r[slot].y);\n\
                         const float acc = siphon_dsl::warp_reduce_sum(dot * siphon_dsl::e4m3_to_f32(ds_r[slot])) * s2_r[slot];\n\
                         const float exp_v = {round_expert_expr};\n\
                         total = fmaf(exp_v, tw_r[slot], total);\n\
                     }}\n\
                     if (lane == 0) {{\n\
                         out[d] = {store_expr};\n\
                     }}\n\
                     return;\n\
             #else\n\
                     if (d >= hidden) return;\n\
                     float total = 0.0f;\n\
                     int e_cur = topk_ids[0];\n\
                     float tw_cur = topk_weights[0];\n\
                     uint64_t row_cur = static_cast<uint64_t>(e_cur) * static_cast<uint64_t>(hidden) + static_cast<uint64_t>(d);\n\
                     uint2 dw_cur = {load_dw_cur};\n\
                     uint8_t ds_cur = down_s[row_cur * 32ull + static_cast<uint64_t>(lane)];\n\
                     float s2_cur = down_s2[e_cur];\n\
             #pragma unroll 1\n\
                     for (int slot = 0; slot < 8; ++slot) {{\n\
                         uint2 dw_nxt = dw_cur;\n\
                         uint8_t ds_nxt = ds_cur;\n\
                         float s2_nxt = s2_cur;\n\
                         float tw_nxt = tw_cur;\n\
                         if (slot + 1 < 8) {{\n\
                             const int e_n = topk_ids[slot + 1];\n\
                             tw_nxt = topk_weights[slot + 1];\n\
                             const uint64_t row_n = static_cast<uint64_t>(e_n) * static_cast<uint64_t>(hidden) + static_cast<uint64_t>(d);\n\
                             dw_nxt = {load_dw_nxt};\n\
                             ds_nxt = down_s[row_n * 32ull + static_cast<uint64_t>(lane)];\n\
                             s2_nxt = down_s2[e_n];\n\
                         }}\n\
                         const uint32_t* mp = mid_u32 + slot * 256 + lane * 8;\n\
                         const float dot = siphon_dsl::dot16_e2m1_bf16(mp, dw_cur.x, dw_cur.y);\n\
                         const float acc = siphon_dsl::warp_reduce_sum(dot * siphon_dsl::e4m3_to_f32(ds_cur)) * s2_cur;\n\
                         const float exp_v = {round_expert_expr};\n\
                         total = fmaf(exp_v, tw_cur, total);\n\
                         dw_cur = dw_nxt; ds_cur = ds_nxt; s2_cur = s2_nxt; tw_cur = tw_nxt;\n\
                     }}\n\
                     if (lane == 0) {{\n\
                         out[d] = {store_expr};\n\
                     }}\n\
                     return;\n\
             #endif\n\
                 }}"
        );
    }

    // Generic fallback for any FormatCodec and any (top_k, inter, hidden).
    if pdl_enabled {
        let _ = writeln!(out, "    siphon_dsl::pdl_wait();");
        if sched.pdl.trigger != PdlTrigger::None {
            let _ = writeln!(out, "    siphon_dsl::pdl_trigger();");
        }
    }
    let row_bytes_c = codec.row_bytes_expr("inter");
    let scale_row_c = codec.scale_row_elems_expr("inter");
    let load_dw = FormatCodec::cuda_load_u4("dw4 + idx", sched.load_policy, "pol", true);
    let chunk = codec.cuda_emit_dot_u4_chunk(
        spec.act_enc,
        "dwv",
        codec.has_block_scales().then_some("ds_row"),
        "mid_slot",
        "idx",
        "acc",
        "            ",
    );

    if use_evict {
        let _ = writeln!(
            out,
            "    const uint64_t pol = siphon_dsl::evict_first_policy();\n    (void)pol;"
        );
    }
    let _ = writeln!(
        out,
        "    if (d >= hidden) return;\n\
             const size_t w_row_bytes = {row_bytes_c};\n\
             const int vecs_per_row = static_cast<int>(w_row_bytes >> 4);\n\
             float total = 0.0f;\n\
             for (int slot = 0; slot < top_k; ++slot) {{\n\
                 const int e = topk_ids[slot];\n\
                 const uint64_t row_idx = static_cast<uint64_t>(e) * static_cast<uint64_t>(hidden) + static_cast<uint64_t>(d);\n\
                 const uint4* dw4 = reinterpret_cast<const uint4*>(reinterpret_cast<const uint8_t*>(down_w) + row_idx * w_row_bytes);\n\
                 const {}* mid_slot = mid + static_cast<size_t>(slot) * static_cast<size_t>(inter);",
        spec.act_enc.cuda_storage_type()
    );
    if let Some(sr) = &scale_row_c {
        let s_ty = codec.block_scale_enc.unwrap().cuda_storage_type();
        let _ = writeln!(
            out,
            "        const {s_ty}* ds_row = down_s + row_idx * ({sr});"
        );
    }
    let _ = writeln!(
        out,
        "        float acc = 0.0f;\n\
                 for (int idx = lane; idx < vecs_per_row; idx += 32) {{\n\
                     const uint4 dwv = {load_dw};\n\
         {chunk}        }}"
    );
    if codec.has_outer_scale() {
        let _ = writeln!(
            out,
            "        acc = siphon_dsl::warp_reduce_sum(acc) * down_s2[e];"
        );
    } else {
        let _ = writeln!(out, "        acc = siphon_dsl::warp_reduce_sum(acc);");
    }
    let _ = writeln!(
        out,
        "        const float exp_v = {round_expert_expr};\n\
                 total = fmaf(exp_v, topk_weights[slot], total);\n\
             }}\n\
             if (lane == 0) {{\n\
                 out[d] = {store_expr};\n\
             }}\n\
         }}"
    );

    [grid_x, 1, 1]
}

// =============================================================================
// 4. TiledGemm CUDA Lowering (Multi-Format Register-Tiled Contraction)
// =============================================================================

#[expect(
    clippy::too_many_arguments,
    reason = "Clean multi-format CUDA tiled GEMM lowering with shared TileExpr epilogue."
)]
fn emit_tiled_gemm_cuda(
    out: &mut String,
    sym: &str,
    m: usize,
    n: usize,
    k: usize,
    spec: &ContractSpec,
    sched: &TileSchedule,
    sig: &str,
    attrs: &str,
    buf_encs: &BTreeMap<&str, QuantEncoding>,
    pdl_enabled: bool,
) -> [u32; 3] {
    let codec = spec.weight_codec().expect("validated weight codec");
    let out_codec = spec.out_codec().expect("validated output codec");
    let threads = sched.block_threads.max(32);
    let warps = threads / 32;
    let grid_x = (n as u32).div_ceil(warps).max(1);
    let grid_y = m.max(1) as u32;
    let row_bytes_c = codec.row_bytes_expr("K");
    let scale_row_c = codec.scale_row_elems_expr("K");
    let use_evict = sched.load_policy == LoadPolicy::EvictFirstL2;
    let load_b = FormatCodec::cuda_load_u4("b_vec + idx", sched.load_policy, "pol", true);

    let mut acc_map = BTreeMap::new();
    acc_map.insert("acc", "val");
    if codec.has_outer_scale() {
        acc_map.insert("outer_scale", "outer_val");
    }
    let epilogue_c = if let Some(expr) = &spec.epilogue {
        emit_cuda_epilogue_expr(expr, &acc_map, buf_encs, "row", "0", "col")
    } else if codec.has_outer_scale() {
        "(val * outer_val)".to_owned()
    } else {
        "val".to_owned()
    };
    let store_expr = out_codec.cuda_encode_scalar(&epilogue_c);

    let chunk = codec.cuda_emit_dot_u4_chunk(
        spec.act_enc,
        "bv",
        codec.has_block_scales().then_some("bs_row"),
        "a_row",
        "idx",
        "acc",
        "        ",
    );

    let _ = writeln!(
        out,
        "extern \"C\" __global__ {attrs}\nvoid {sym}(\n    {sig}\n) {{\n\
             constexpr int kDefaultM = {m}, kDefaultN = {n}, kDefaultK = {k};\n\
             (void)kDefaultM; (void)kDefaultN; (void)kDefaultK;\n\
             const int row = static_cast<int>(blockIdx.y);\n\
             const int col = static_cast<int>(blockIdx.x) * {warps} + (static_cast<int>(threadIdx.x) >> 5);\n\
             const int lane = static_cast<int>(threadIdx.x) & 31;"
    );
    if pdl_enabled {
        let _ = writeln!(out, "    if (pdl_active) {{ siphon_dsl::pdl_wait(); }}");
        if matches!(sched.pdl.trigger, PdlTrigger::EarlyStage(_)) {
            let _ = writeln!(out, "    siphon_dsl::pdl_trigger();");
        }
    } else {
        let _ = writeln!(out, "    (void)pdl_active;");
    }
    if use_evict {
        let _ = writeln!(
            out,
            "    const uint64_t pol = siphon_dsl::evict_first_policy();"
        );
    }
    let _ = writeln!(
        out,
        "    if (row >= M || col >= N) return;\n\
             const size_t b_row_bytes = {row_bytes_c};\n\
             const int vecs_per_row = static_cast<int>(b_row_bytes >> 4);\n\
             const {}* a_row = a + static_cast<size_t>(row) * static_cast<size_t>(K);\n\
             const uint4* b_vec = reinterpret_cast<const uint4*>(reinterpret_cast<const uint8_t*>(b) + static_cast<size_t>(col) * b_row_bytes);",
        spec.act_enc.cuda_storage_type()
    );
    if let Some(sr) = &scale_row_c {
        let s_ty = codec.block_scale_enc.unwrap().cuda_storage_type();
        let _ = writeln!(
            out,
            "    const {s_ty}* bs_row = b_scales + static_cast<size_t>(col) * ({sr});"
        );
    }
    let _ = writeln!(
        out,
        "    float acc = 0.0f;\n\
             for (int idx = lane; idx < vecs_per_row; idx += 32) {{\n\
                 const uint4 bv = {load_b};\n\
         {chunk}    }}\n\
             const float val = siphon_dsl::warp_reduce_sum(acc);\n\
             if (lane == 0) {{"
    );
    if codec.has_outer_scale() {
        let _ = writeln!(
            out,
            "        const float outer_val = (b_outer != nullptr) ? b_outer[col] : 1.0f;"
        );
    }
    let _ = writeln!(
        out,
        "        c[static_cast<size_t>(row) * static_cast<size_t>(N) + static_cast<size_t>(col)] = {store_expr};\n\
             }}"
    );
    if pdl_enabled && matches!(sched.pdl.trigger, PdlTrigger::AfterStore) {
        let _ = writeln!(out, "    siphon_dsl::pdl_trigger();");
    }
    let _ = writeln!(out, "}}");

    [grid_x, grid_y, 1]
}

// =============================================================================
// 5. Declarative AbsVQ Grouped MoE W1 & W2 Combine CUDA Lowering
// =============================================================================

fn emit_cuda_absvq_smem_lut(out: &mut String, variant: AbsVqVariant, threads: u32) {
    match variant {
        AbsVqVariant::V4d256 => {
            let _ = writeln!(
                out,
                "    __shared__ float4 s_cb[256];\n\
                 \x20   #pragma unroll\n\
                 \x20   for (uint32_t i = tid; i < 256u; i += {threads}u) {{\n\
                 \x20       const uchar4 b = *reinterpret_cast<const uchar4*>(cb_u8 + i * 4u);\n\
                 \x20       s_cb[i] = make_float4(\n\
                 \x20           static_cast<float>(b.x) * 0.015625f,\n\
                 \x20           static_cast<float>(b.y) * 0.015625f,\n\
                 \x20           static_cast<float>(b.z) * 0.015625f,\n\
                 \x20           static_cast<float>(b.w) * 0.015625f\n\
                 \x20       );\n\
                 \x20   }}\n\
                 \x20   __syncthreads();"
            );
        }
        AbsVqVariant::V8d16 => {
            let _ = writeln!(
                out,
                "    __shared__ float4 s_cb0[16];\n\
                 \x20   __shared__ float4 s_cb1[16];\n\
                 \x20   if (tid < 16u) {{\n\
                 \x20       const uchar4 b0 = *reinterpret_cast<const uchar4*>(cb_u8 + tid * 8u);\n\
                 \x20       const uchar4 b1 = *reinterpret_cast<const uchar4*>(cb_u8 + tid * 8u + 4u);\n\
                 \x20       s_cb0[tid] = make_float4(\n\
                 \x20           static_cast<float>(b0.x) * 0.015625f,\n\
                 \x20           static_cast<float>(b0.y) * 0.015625f,\n\
                 \x20           static_cast<float>(b0.z) * 0.015625f,\n\
                 \x20           static_cast<float>(b0.w) * 0.015625f\n\
                 \x20       );\n\
                 \x20       s_cb1[tid] = make_float4(\n\
                 \x20           static_cast<float>(b1.x) * 0.015625f,\n\
                 \x20           static_cast<float>(b1.y) * 0.015625f,\n\
                 \x20           static_cast<float>(b1.z) * 0.015625f,\n\
                 \x20           static_cast<float>(b1.w) * 0.015625f\n\
                 \x20       );\n\
                 \x20   }}\n\
                 \x20   __syncthreads();"
            );
        }
        AbsVqVariant::V8d256 => {
            let _ = writeln!(
                out,
                "    __shared__ float4 s_cb0[256];\n\
                 \x20   __shared__ float4 s_cb1[256];\n\
                 \x20   #pragma unroll\n\
                 \x20   for (uint32_t i = tid; i < 256u; i += {threads}u) {{\n\
                 \x20       const uchar4 b0 = *reinterpret_cast<const uchar4*>(cb_u8 + i * 8u);\n\
                 \x20       const uchar4 b1 = *reinterpret_cast<const uchar4*>(cb_u8 + i * 8u + 4u);\n\
                 \x20       s_cb0[i] = make_float4(\n\
                 \x20           static_cast<float>(b0.x) * 0.015625f,\n\
                 \x20           static_cast<float>(b0.y) * 0.015625f,\n\
                 \x20           static_cast<float>(b0.z) * 0.015625f,\n\
                 \x20           static_cast<float>(b0.w) * 0.015625f\n\
                 \x20       );\n\
                 \x20       s_cb1[i] = make_float4(\n\
                 \x20           static_cast<float>(b1.x) * 0.015625f,\n\
                 \x20           static_cast<float>(b1.y) * 0.015625f,\n\
                 \x20           static_cast<float>(b1.z) * 0.015625f,\n\
                 \x20           static_cast<float>(b1.w) * 0.015625f\n\
                 \x20       );\n\
                 \x20   }}\n\
                 \x20   __syncthreads();"
            );
        }
    }
}

fn emit_cuda_absvq_chunk_dot(
    out: &mut String,
    indent: &str,
    variant: AbsVqVariant,
    load_policy: LoadPolicy,
) {
    let stream = matches!(
        load_policy,
        LoadPolicy::EvictFirstL2 | LoadPolicy::StreamingCs
    );
    let ld_fn = if stream { "__ldcs" } else { "__ldg" };
    match variant {
        AbsVqVariant::V4d256 => {
            let _ = writeln!(
                out,
                "{indent}const uint8_t* ch_q = q_ptr + static_cast<uint64_t>(ch) * 96ull;\n\
                 {indent}const uint32_t idxs = static_cast<uint32_t>({ld_fn}(reinterpret_cast<const uint16_t*>(ch_q + lane * 2u)));\n\
                 {indent}const uint32_t sgn = static_cast<uint32_t>({ld_fn}(ch_q + 64u + lane));\n\
                 {indent}const float4 c0v = s_cb[idxs & 0xffu];\n\
                 {indent}const float4 c1v = s_cb[idxs >> 8u];"
            );
        }
        AbsVqVariant::V8d16 => {
            let _ = writeln!(
                out,
                "{indent}const uint8_t* ch_q = q_ptr + static_cast<uint64_t>(ch) * 48ull;\n\
                 {indent}const uint32_t pair_byte = static_cast<uint32_t>({ld_fn}(ch_q + (lane >> 1u)));\n\
                 {indent}const uint32_t idx = ((lane & 1u) == 0u) ? (pair_byte & 0x0fu) : (pair_byte >> 4u);\n\
                 {indent}const uint32_t sgn = static_cast<uint32_t>({ld_fn}(ch_q + 16u + lane));\n\
                 {indent}const float4 c0v = s_cb0[idx];\n\
                 {indent}const float4 c1v = s_cb1[idx];"
            );
        }
        AbsVqVariant::V8d256 => {
            let _ = writeln!(
                out,
                "{indent}const uint32_t code = static_cast<uint32_t>({ld_fn}(q_ptr + (c0 >> 3u) + lane));\n\
                 {indent}const uint32_t idx = code & 0xffu;\n\
                 {indent}const uint32_t sgn = code >> 8u;\n\
                 {indent}const float4 c0v = s_cb0[idx];\n\
                 {indent}const float4 c1v = s_cb1[idx];"
            );
        }
    }
    let _ = writeln!(
        out,
        "{indent}const float sc = __half2float({ld_fn}(s_ptr + ((c0 + lane * 8u) >> group_shift)));\n\
         {indent}float sub = 0.0f;\n\
         {indent}sub = fmaf(((sgn & 1u)   != 0u) ? -c0v.x : c0v.x, x0.x, sub);\n\
         {indent}sub = fmaf(((sgn & 2u)   != 0u) ? -c0v.y : c0v.y, x0.y, sub);\n\
         {indent}sub = fmaf(((sgn & 4u)   != 0u) ? -c0v.z : c0v.z, x0.z, sub);\n\
         {indent}sub = fmaf(((sgn & 8u)   != 0u) ? -c0v.w : c0v.w, x0.w, sub);\n\
         {indent}sub = fmaf(((sgn & 16u)  != 0u) ? -c1v.x : c1v.x, x1.x, sub);\n\
         {indent}sub = fmaf(((sgn & 32u)  != 0u) ? -c1v.y : c1v.y, x1.y, sub);\n\
         {indent}sub = fmaf(((sgn & 64u)  != 0u) ? -c1v.z : c1v.z, x1.z, sub);\n\
         {indent}sub = fmaf(((sgn & 128u) != 0u) ? -c1v.w : c1v.w, x1.w, sub);\n\
         {indent}acc = fmaf(sub, sc, acc);"
    );
}

#[expect(
    clippy::too_many_arguments,
    reason = "Emits autotunable zero-spill AbsVQ grouped MoE W1 CUDA kernel with SMEM LUT and TileExpr epilogue."
)]
fn emit_grouped_moe_absvq_w1_cuda(
    out: &mut String,
    sym: &str,
    default_hidden: usize,
    default_inter: usize,
    default_top_k: usize,
    variant: AbsVqVariant,
    spec: &ContractSpec,
    sched: &TileSchedule,
    sig: &str,
    attrs: &str,
    buf_encs: &BTreeMap<&str, QuantEncoding>,
    pdl_enabled: bool,
) -> [u32; 3] {
    let out_codec = spec.out_codec().expect("validated output codec");
    let threads = sched.block_threads.max(32);
    let warps = threads / 32;
    let grid_x = (default_inter as u32).div_ceil(warps).max(1);
    let grid_y = (default_top_k as u32).max(1);

    let mut acc_map = BTreeMap::new();
    acc_map.insert("acc", "acc");
    let epilogue_c = spec.epilogue.as_ref().map_or_else(
        || "acc".to_owned(),
        |e| emit_cuda_epilogue_expr(e, &acc_map, buf_encs, "row", "slot", "out_n"),
    );
    let store_expr = out_codec.cuda_encode_scalar(&epilogue_c);
    let q_ty = variant.payload_encoding().cuda_storage_type();
    let row_stride_stmt = match variant {
        AbsVqVariant::V4d256 => "const uint32_t row_stride = n_chunks * 96u;",
        AbsVqVariant::V8d16 => "const uint32_t row_stride = n_chunks * 48u;",
        AbsVqVariant::V8d256 => "const uint32_t row_stride = latent_dim >> 3u;",
    };

    let _ = writeln!(
        out,
        "extern \"C\" __global__ {attrs}\nvoid {sym}(\n    {sig}\n) {{\n\
         \x20   constexpr uint32_t kDefaultHidden = {default_hidden}u;\n\
         \x20   constexpr uint32_t kDefaultInter = {default_inter}u;\n\
         \x20   constexpr uint32_t kDefaultTopK = {default_top_k}u;\n\
         \x20   (void)kDefaultHidden; (void)kDefaultInter; (void)kDefaultTopK;\n\
         \x20   const uint32_t tid = threadIdx.x;"
    );
    emit_cuda_absvq_smem_lut(out, variant, threads);
    if pdl_enabled {
        let _ = writeln!(out, "    siphon_dsl::pdl_wait();");
    }
    let _ = writeln!(
        out,
        "    const uint32_t warp_id = tid >> 5u;\n\
         \x20   const uint32_t lane = tid & 31u;\n\
         \x20   const uint32_t out_n = blockIdx.x * {warps}u + warp_id;\n\
         \x20   const uint32_t slot = blockIdx.y;\n\
         \x20   const uint32_t row = blockIdx.z;\n\
         \x20   if (out_n >= hidden_dim || slot >= topk || row >= num_tokens) return;\n\
         \x20   const uint32_t expert_id = topk_ids[static_cast<uint64_t>(row) * static_cast<uint64_t>(topk) + slot];\n\
         \x20   const uint32_t n_chunks = latent_dim >> 8u;\n\
         \x20   {row_stride_stmt}\n\
         \x20   const uint32_t row_scales = latent_dim >> group_shift;\n\
         \x20   const uint64_t expert_row = static_cast<uint64_t>(expert_id) * static_cast<uint64_t>(hidden_dim) + out_n;\n\
         \x20   const {q_ty}* q_ptr = w1_q + expert_row * static_cast<uint64_t>(row_stride);\n\
         \x20   const __half* s_ptr = w1_s + expert_row * static_cast<uint64_t>(row_scales);\n\
         \x20   const float* x_ptr = latent_rot + static_cast<uint64_t>(row) * static_cast<uint64_t>(latent_dim);\n\
         \x20   float acc = 0.0f;\n\
         \x20   for (uint32_t ch = 0u; ch < n_chunks; ++ch) {{\n\
         \x20       const uint32_t c0 = ch << 8u;\n\
         \x20       const float4 x0 = *reinterpret_cast<const float4*>(x_ptr + c0 + lane * 8u);\n\
         \x20       const float4 x1 = *reinterpret_cast<const float4*>(x_ptr + c0 + lane * 8u + 4u);"
    );
    emit_cuda_absvq_chunk_dot(out, "        ", variant, sched.load_policy);
    let _ = writeln!(out, "    }}\n    acc = siphon_dsl::warp_reduce_sum(acc);");
    if pdl_enabled && matches!(sched.pdl.trigger, PdlTrigger::BeforeEpilogue) {
        let _ = writeln!(out, "    siphon_dsl::pdl_trigger();");
    }
    let _ = writeln!(
        out,
        "    if (lane == 0u) {{\n\
         \x20       const uint64_t dst = (static_cast<uint64_t>(row) * static_cast<uint64_t>(topk) + slot) * static_cast<uint64_t>(hidden_dim) + out_n;\n\
         \x20       expert_hidden[dst] = {store_expr};\n\
         \x20   }}"
    );
    if pdl_enabled && matches!(sched.pdl.trigger, PdlTrigger::AfterStore) {
        let _ = writeln!(out, "    siphon_dsl::pdl_trigger();");
    }
    let _ = writeln!(out, "}}");

    [grid_x, grid_y, 1]
}

#[expect(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    reason = "Emits autotunable zero-spill AbsVQ grouped MoE W2 + weighted combine CUDA kernel with SMEM LUT and tunable split-slot."
)]
fn emit_grouped_moe_absvq_w2_combine_cuda(
    out: &mut String,
    sym: &str,
    default_hidden: usize,
    default_inter: usize,
    default_top_k: usize,
    variant: AbsVqVariant,
    spec: &ContractSpec,
    sched: &TileSchedule,
    sig: &str,
    attrs: &str,
    buf_encs: &BTreeMap<&str, QuantEncoding>,
    pdl_enabled: bool,
) -> [u32; 3] {
    let out_codec = spec.out_codec().expect("validated output codec");
    let threads = sched.block_threads.max(32);
    let warps = threads / 32;
    let split_slot = sched.split_k.clamp(1, warps);
    let out_per_cta = (warps / split_slot).max(1);
    let active_warps = out_per_cta * split_slot;
    let grid_x = (default_hidden as u32).div_ceil(out_per_cta).max(1);

    let mut acc_map = BTreeMap::new();
    acc_map.insert("routed", "combined");
    let epilogue_c = spec.epilogue.as_ref().map_or_else(
        || "combined".to_owned(),
        |e| emit_cuda_epilogue_expr(e, &acc_map, buf_encs, "row", "0", "out_d"),
    );
    let store_expr = out_codec.cuda_encode_scalar(&epilogue_c);
    let q_ty = variant.payload_encoding().cuda_storage_type();
    let row_stride_stmt = match variant {
        AbsVqVariant::V4d256 => "const uint32_t row_stride = n_chunks * 96u;",
        AbsVqVariant::V8d16 => "const uint32_t row_stride = n_chunks * 48u;",
        AbsVqVariant::V8d256 => "const uint32_t row_stride = hidden_dim >> 3u;",
    };

    let _ = writeln!(
        out,
        "extern \"C\" __global__ {attrs}\nvoid {sym}(\n    {sig}\n) {{\n\
         \x20   constexpr uint32_t kDefaultHidden = {default_hidden}u;\n\
         \x20   constexpr uint32_t kDefaultInter = {default_inter}u;\n\
         \x20   constexpr uint32_t kDefaultTopK = {default_top_k}u;\n\
         \x20   (void)kDefaultHidden; (void)kDefaultInter; (void)kDefaultTopK;\n\
         \x20   const uint32_t tid = threadIdx.x;"
    );
    emit_cuda_absvq_smem_lut(out, variant, threads);
    if split_slot > 1 {
        let _ = writeln!(out, "    __shared__ float sh_part[{active_warps}];");
    }
    if pdl_enabled {
        let _ = writeln!(out, "    siphon_dsl::pdl_wait();");
    }
    let _ = writeln!(
        out,
        "    const uint32_t warp_id = tid >> 5u;\n\
         \x20   const uint32_t lane = tid & 31u;\n\
         \x20   const uint32_t local_d = warp_id / {split_slot}u;\n\
         \x20   const uint32_t slot_part = warp_id - local_d * {split_slot}u;\n\
         \x20   const uint32_t out_d = blockIdx.x * {out_per_cta}u + local_d;\n\
         \x20   const uint32_t row = blockIdx.y;\n\
         \x20   float total = 0.0f;\n\
         \x20   if (warp_id < {active_warps}u && out_d < latent_dim && row < num_tokens) {{\n\
         \x20       const uint32_t n_chunks = hidden_dim >> 8u;\n\
         \x20       {row_stride_stmt}\n\
         \x20       const uint32_t row_scales = hidden_dim >> group_shift;\n\
         \x20       for (uint32_t slot = slot_part; slot < topk; slot += {split_slot}u) {{\n\
         \x20           const uint64_t slot_idx = static_cast<uint64_t>(row) * static_cast<uint64_t>(topk) + slot;\n\
         \x20           const uint32_t expert_id = topk_ids[slot_idx];\n\
         \x20           const float weight = topk_weights[slot_idx];\n\
         \x20           const uint64_t expert_row = static_cast<uint64_t>(expert_id) * static_cast<uint64_t>(latent_dim) + out_d;\n\
         \x20           const {q_ty}* q_ptr = w2_q + expert_row * static_cast<uint64_t>(row_stride);\n\
         \x20           const __half* s_ptr = w2_s + expert_row * static_cast<uint64_t>(row_scales);\n\
         \x20           const float* h_ptr = hidden_rot + slot_idx * static_cast<uint64_t>(hidden_dim);\n\
         \x20           float acc = 0.0f;\n\
         \x20           for (uint32_t ch = 0u; ch < n_chunks; ++ch) {{\n\
         \x20               const uint32_t c0 = ch << 8u;\n\
         \x20               const float4 x0 = *reinterpret_cast<const float4*>(h_ptr + c0 + lane * 8u);\n\
         \x20               const float4 x1 = *reinterpret_cast<const float4*>(h_ptr + c0 + lane * 8u + 4u);"
    );
    emit_cuda_absvq_chunk_dot(out, "                ", variant, sched.load_policy);
    let _ = writeln!(
        out,
        "            }}\n\
         \x20           total = fmaf(acc, weight, total);\n\
         \x20       }}\n\
         \x20       total = siphon_dsl::warp_reduce_sum(total);\n\
         \x20   }}"
    );
    if split_slot > 1 {
        let _ = writeln!(
            out,
            "    if (lane == 0u && warp_id < {active_warps}u) {{\n\
             \x20       sh_part[local_d * {split_slot}u + slot_part] = total;\n\
             \x20   }}\n\
             \x20   __syncthreads();\n\
             \x20   if (slot_part == 0u && lane == 0u && warp_id < {active_warps}u && out_d < latent_dim && row < num_tokens) {{\n\
             \x20       float combined = total;\n\
             \x20       #pragma unroll\n\
             \x20       for (uint32_t _p = 1u; _p < {split_slot}u; ++_p) {{\n\
             \x20           combined += sh_part[local_d * {split_slot}u + _p];\n\
             \x20       }}\n\
             \x20       latent_out[static_cast<uint64_t>(row) * static_cast<uint64_t>(latent_dim) + out_d] = {store_expr};\n\
             \x20   }}"
        );
    } else {
        let _ = writeln!(
            out,
            "    if (lane == 0u && warp_id < {active_warps}u && out_d < latent_dim && row < num_tokens) {{\n\
             \x20       const float combined = total;\n\
             \x20       latent_out[static_cast<uint64_t>(row) * static_cast<uint64_t>(latent_dim) + out_d] = {store_expr};\n\
             \x20   }}"
        );
    }
    if pdl_enabled
        && matches!(
            sched.pdl.trigger,
            PdlTrigger::AfterStore | PdlTrigger::BeforeEpilogue
        )
    {
        let _ = writeln!(out, "    siphon_dsl::pdl_trigger();");
    }
    let _ = writeln!(out, "}}");

    [grid_x, 1, 1]
}

// =============================================================================
// Shared CUDA TileExpr Scalar Epilogue Emitter
// =============================================================================

/// Renders a scalar [`TileExpr`] epilogue DAG into a CUDA C++ `float` expression.
#[expect(
    clippy::too_many_lines,
    reason = "Lowers all TileExpr epilogue variants including optional loads and ternary selects to CUDA."
)]
pub(crate) fn emit_cuda_epilogue_expr(
    expr: &TileExpr,
    acc_map: &BTreeMap<&str, &str>,
    buf_encs: &BTreeMap<&str, QuantEncoding>,
    row_c: &str,
    group_c: &str,
    elem_c: &str,
) -> String {
    match expr {
        TileExpr::Var(name) | TileExpr::Param(name) => {
            if let Some(&c_var) = acc_map.get(name.as_str()) {
                c_var.to_owned()
            } else {
                format!("static_cast<float>({name})")
            }
        }
        TileExpr::LoadScalar { buf, index } | TileExpr::LoadTile { buf, base: index } => {
            let idx = emit_cuda_index_expr(index, row_c, group_c, elem_c);
            let enc = buf_encs
                .get(buf.as_str())
                .copied()
                .unwrap_or(QuantEncoding::F32);
            let raw = format!("{buf}[{idx}]");
            FormatCodec::for_encoding(enc).map_or_else(
                || format!("static_cast<float>({raw})"),
                |c| c.cuda_decode_scalar(&raw),
            )
        }
        TileExpr::LoadScalarOpt {
            buf,
            index,
            default,
        } => {
            let idx = emit_cuda_index_expr(index, row_c, group_c, elem_c);
            let enc = buf_encs
                .get(buf.as_str())
                .copied()
                .unwrap_or(QuantEncoding::F32);
            let raw = format!("{buf}[{idx}]");
            let loaded = FormatCodec::for_encoding(enc).map_or_else(
                || format!("static_cast<float>({raw})"),
                |c| c.cuda_decode_scalar(&raw),
            );
            let def = emit_cuda_epilogue_expr(default, acc_map, buf_encs, row_c, group_c, elem_c);
            format!("(({buf} != nullptr) ? ({loaded}) : ({def}))")
        }
        TileExpr::Select {
            cond,
            then_val,
            else_val,
        } => {
            let c = emit_cuda_epilogue_expr(cond, acc_map, buf_encs, row_c, group_c, elem_c);
            let t = emit_cuda_epilogue_expr(then_val, acc_map, buf_encs, row_c, group_c, elem_c);
            let e = emit_cuda_epilogue_expr(else_val, acc_map, buf_encs, row_c, group_c, elem_c);
            format!("((({c}) != 0.0f) ? ({t}) : ({e}))")
        }
        TileExpr::ConstF32(v) => format_cuda_f32(*v),
        TileExpr::ConstI32(v) => format!("{v}.0f"),
        TileExpr::IndexAsF32(idx) => format!(
            "static_cast<float>({})",
            emit_cuda_index_expr(idx, row_c, group_c, elem_c)
        ),
        TileExpr::Unary { op, operand } => {
            let a = emit_cuda_epilogue_expr(operand, acc_map, buf_encs, row_c, group_c, elem_c);
            match op {
                TileUnaryOp::Neg => format!("(-({a}))"),
                TileUnaryOp::Abs => format!("fabsf({a})"),
                TileUnaryOp::Sqrt => format!("sqrtf({a})"),
                TileUnaryOp::Rsqrt => format!("rsqrtf({a})"),
                TileUnaryOp::Exp => format!("expf({a})"),
                TileUnaryOp::Sigmoid => format!("siphon_dsl::sigmoidf_fast({a})"),
                TileUnaryOp::Silu => format!("siphon_dsl::siluf({a})"),
                TileUnaryOp::Tanh => format!("tanhf({a})"),
                TileUnaryOp::GeluTanh => format!("siphon_dsl::gelu_tanh_f32({a})"),
                TileUnaryOp::GeluErf => {
                    format!("(0.5f * ({a}) * (1.0f + erff(({a}) * 0.70710678118654752f)))")
                }
                TileUnaryOp::Log => format!("__logf({a})"),
                TileUnaryOp::Relu2 => format!("siphon_dsl::relu2_f32({a})"),
                TileUnaryOp::Sign => format!("siphon_dsl::sign_f32({a})"),
                TileUnaryOp::RoundTo(QuantEncoding::Bf16) => {
                    format!("siphon_dsl::bf16_to_f32(siphon_dsl::f32_to_bf16({a}))")
                }
                TileUnaryOp::RoundTo(QuantEncoding::F16) => {
                    format!("__half2float(__float2half_rn({a}))")
                }
                TileUnaryOp::RoundTo(QuantEncoding::Fp8E4m3) => {
                    format!("siphon_dsl::e4m3_to_f32(siphon_dsl::f32_to_fp8_e4m3_bits({a}))")
                }
                TileUnaryOp::RoundTo(_) => a,
            }
        }
        TileExpr::Binary { op, lhs, rhs } => {
            let l = emit_cuda_epilogue_expr(lhs, acc_map, buf_encs, row_c, group_c, elem_c);
            let r = emit_cuda_epilogue_expr(rhs, acc_map, buf_encs, row_c, group_c, elem_c);
            match op {
                TileBinaryOp::Add => format!("({l} + {r})"),
                TileBinaryOp::Sub => format!("({l} - {r})"),
                TileBinaryOp::Mul => format!("({l} * {r})"),
                TileBinaryOp::Div => format!("({l} / {r})"),
                TileBinaryOp::Max => format!("fmaxf({l}, {r})"),
                TileBinaryOp::Min => format!("fminf({l}, {r})"),
            }
        }
        TileExpr::Fma { a, b, c } => {
            let ea = emit_cuda_epilogue_expr(a, acc_map, buf_encs, row_c, group_c, elem_c);
            let eb = emit_cuda_epilogue_expr(b, acc_map, buf_encs, row_c, group_c, elem_c);
            let ec = emit_cuda_epilogue_expr(c, acc_map, buf_encs, row_c, group_c, elem_c);
            format!("fmaf({ea}, {eb}, {ec})")
        }
        TileExpr::LoadPtrTile { .. }
        | TileExpr::Reduce { .. }
        | TileExpr::Mean(_)
        | TileExpr::Fwht256(_) => "0.0f".to_owned(),
        TileExpr::Macro { .. } => {
            let expanded = expr.desugar();
            emit_cuda_epilogue_expr(&expanded, acc_map, buf_encs, row_c, group_c, elem_c)
        }
    }
}

fn emit_cuda_index_expr(idx: &IndexExpr, row_c: &str, group_c: &str, elem_c: &str) -> String {
    match idx {
        IndexExpr::Const(v) => format!("{v}ll"),
        IndexExpr::Param(name) | IndexExpr::LoopVar(name) => {
            format!("static_cast<int64_t>({name})")
        }
        IndexExpr::GridRows => "static_cast<int64_t>(gridDim.x)".to_owned(),
        IndexExpr::GridGroups => "static_cast<int64_t>(gridDim.y)".to_owned(),
        IndexExpr::Row => format!("static_cast<int64_t>({row_c})"),
        IndexExpr::Group => format!("static_cast<int64_t>({group_c})"),
        IndexExpr::Elem => format!("static_cast<int64_t>({elem_c})"),
        IndexExpr::LoadInt { buf, index } => {
            let i = emit_cuda_index_expr(index, row_c, group_c, elem_c);
            format!("static_cast<int64_t>({buf}[{i}])")
        }
        IndexExpr::LoadPtrInt {
            ptr,
            encoding,
            index,
        } => {
            let p = emit_cuda_index_expr(ptr, row_c, group_c, elem_c);
            let i = emit_cuda_index_expr(index, row_c, group_c, elem_c);
            let c_ty = encoding.cuda_storage_type();
            format!(
                "static_cast<int64_t>(reinterpret_cast<const {c_ty}*>(static_cast<uintptr_t>({p}))[{i}])"
            )
        }
        IndexExpr::Select {
            then_val, else_val, ..
        } => format!(
            "(true ? {} : {})",
            emit_cuda_index_expr(then_val, row_c, group_c, elem_c),
            emit_cuda_index_expr(else_val, row_c, group_c, elem_c)
        ),
        IndexExpr::Add(a, b) => format!(
            "({} + {})",
            emit_cuda_index_expr(a, row_c, group_c, elem_c),
            emit_cuda_index_expr(b, row_c, group_c, elem_c)
        ),
        IndexExpr::Sub(a, b) => format!(
            "({} - {})",
            emit_cuda_index_expr(a, row_c, group_c, elem_c),
            emit_cuda_index_expr(b, row_c, group_c, elem_c)
        ),
        IndexExpr::Mul(a, b) => format!(
            "({} * {})",
            emit_cuda_index_expr(a, row_c, group_c, elem_c),
            emit_cuda_index_expr(b, row_c, group_c, elem_c)
        ),
        IndexExpr::Div(a, b) => format!(
            "({} / {})",
            emit_cuda_index_expr(a, row_c, group_c, elem_c),
            emit_cuda_index_expr(b, row_c, group_c, elem_c)
        ),
        IndexExpr::Mod(a, b) => format!(
            "({} % {})",
            emit_cuda_index_expr(a, row_c, group_c, elem_c),
            emit_cuda_index_expr(b, row_c, group_c, elem_c)
        ),
    }
}

fn format_cuda_f32(v: f32) -> String {
    let s = format!("{v}");
    if s.contains('.') || s.contains('e') || s.contains('E') {
        format!("{s}f")
    } else {
        format!("{s}.0f")
    }
}
