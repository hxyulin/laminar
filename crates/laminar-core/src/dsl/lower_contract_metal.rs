//! Apple Silicon Metal Shading Language (MSL 3.1) lowering for
//! [`crate::dsl::contract_ir::ContractSpec`].
//!
//! Lowers composable contractions (`DenseGemv`, `GroupedMoeGateUp`, `GroupedMoeDownCombine`,
//! `TiledGemm`) via [`crate::dsl::codec::FormatCodec`] and the shared [`TileExpr`] epilogue DAG:
//! - 128-bit `uint4` vectorized device loads for weights and BF16 activations
//! - 0-select IEEE FP16 E2M1 ALU (`e2m1_u32_dot`) with half-register activation reuse
//! - Branchless ALU FP8 E4M3 (`fp8_u32_dot`), MXFP8 (`ue8m0_to_f32`), INT8 (`i8_u32_dot`),
//!   affine INT4-G64 (`q4_u32_dot`), BF16, F16, and F32 codecs
//! - Unrolled scalar row accumulators (zero Apple AGX stack spills)
//! - `simd_sum` and 16-lane half-warp zero-atomic combine reductions
//! - Inline `TileExpr` epilogue emission

use std::collections::BTreeMap;
use std::fmt::Write as _;

use crate::dsl::{
    codec::FormatCodec,
    contract_ir::{AbsVqVariant, ContractGeometry, ContractSpec},
    epilogue_expr::{IndexExpr, TileBinaryOp, TileExpr, TileParam, TileUnaryOp},
    schedule::TileSchedule,
    spec::{KernelProgram, QuantEncoding},
};

/// Emits a [`ContractSpec`] as an Apple Silicon Metal `kernel void` function into `out`.
///
/// Returns the default threadgroup dispatch grid `[gx, gy, gz]`.
#[expect(
    clippy::too_many_lines,
    reason = "Coordinates MSL param struct synthesis and dispatches all 6 ContractGeometry variants."
)]
pub fn emit_contract_metal(
    out: &mut String,
    sym: &str,
    spec: &ContractSpec,
    program: &KernelProgram,
) -> [u32; 3] {
    let sched = &program.schedule;
    let _ = writeln!(
        out,
        "\n// Composable Contract IR ({}) | Weight: {} | Act: {} | Out: {} | Apple Silicon MSL 3.1",
        spec.geometry.keyword(),
        spec.weight_enc,
        spec.act_enc,
        spec.out_enc,
    );

    let full_params = spec.full_cuda_params();
    let buf_encs: BTreeMap<&str, QuantEncoding> = full_params
        .iter()
        .filter_map(|p| match p {
            TileParam::Buffer { name, encoding, .. } => Some((name.as_str(), *encoding)),
            TileParam::Scalar { .. } => None,
        })
        .collect();

    // Collect buffers and scalars (excluding CUDA-only `pdl_active`) into deterministic Metal ABI.
    let mut buffers: Vec<(&str, QuantEncoding, bool)> = Vec::new();
    let mut scalars: Vec<(&str, QuantEncoding)> = Vec::new();
    for p in &full_params {
        match p {
            TileParam::Buffer {
                name,
                encoding,
                read_only,
                ..
            } => buffers.push((name.as_str(), *encoding, *read_only)),
            TileParam::Scalar { name, encoding } => {
                if name != "pdl_active" {
                    scalars.push((name.as_str(), *encoding));
                }
            }
        }
    }

    // Emit constant params struct.
    let _ = writeln!(out, "struct {sym}_params {{");
    for &(sname, enc) in &scalars {
        let mty = match enc {
            QuantEncoding::I32 | QuantEncoding::U32 => "uint",
            QuantEncoding::F32 => "float",
            other => other.metal_storage_type(),
        };
        let _ = writeln!(out, "    {mty} {sname};");
    }
    let _ = writeln!(out, "}};\n");

    let mut sig_parts = Vec::with_capacity(buffers.len() + 4);
    for (idx, &(bname, enc, ro)) in buffers.iter().enumerate() {
        let const_q = if ro { "const " } else { "" };
        let mty = enc.metal_storage_type();
        sig_parts.push(format!("device {const_q}{mty}* {bname} [[buffer({idx})]]"));
    }
    let param_buf_idx = buffers.len();
    sig_parts.push(format!(
        "constant {sym}_params& p [[buffer({param_buf_idx})]]"
    ));

    match spec.geometry {
        ContractGeometry::DenseGemv { m, k } => {
            emit_dense_gemv_metal(out, sym, m, k, spec, sched, &sig_parts, &buf_encs, &scalars)
        }
        ContractGeometry::GroupedMoeGateUp {
            hidden,
            intermediate,
            top_k,
        } => emit_grouped_moe_gate_up_metal(
            out,
            sym,
            hidden,
            intermediate,
            top_k,
            spec,
            sched,
            &sig_parts,
            &buf_encs,
            &scalars,
        ),
        ContractGeometry::GroupedMoeDownCombine {
            hidden,
            intermediate,
            top_k,
        } => emit_grouped_moe_down_combine_metal(
            out,
            sym,
            hidden,
            intermediate,
            top_k,
            spec,
            sched,
            &sig_parts,
            &buf_encs,
            &scalars,
        ),
        ContractGeometry::GroupedMoeAbsVqW1 {
            hidden,
            intermediate,
            top_k,
            variant,
        } => emit_grouped_moe_absvq_w1_metal(
            out,
            sym,
            hidden,
            intermediate,
            top_k,
            variant,
            spec,
            sched,
            &sig_parts,
            &buf_encs,
            &scalars,
        ),
        ContractGeometry::GroupedMoeAbsVqW2Combine {
            hidden,
            intermediate,
            top_k,
            variant,
        } => emit_grouped_moe_absvq_w2_combine_metal(
            out,
            sym,
            hidden,
            intermediate,
            top_k,
            variant,
            spec,
            sched,
            &sig_parts,
            &buf_encs,
            &scalars,
        ),
        ContractGeometry::TiledGemm { m, n, k } => emit_tiled_gemm_metal(
            out, sym, m, n, k, spec, sched, &sig_parts, &buf_encs, &scalars,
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
                |e| emit_metal_epilogue_expr(e, &acc_map, &buf_encs, &scalars, "row", "0", "oc"),
            );
            let st = match spec.out_enc {
                QuantEncoding::U8 => format!("uchar(rint(clamp({epi}, 0.0f, 255.0f)))"),
                QuantEncoding::F32 => epi,
                other => FormatCodec::for_encoding(other)
                    .map_or_else(|| epi.clone(), |c| c.metal_encode_scalar(&epi)),
            };
            let _ = writeln!(
                out,
                "\nkernel void {sym}(\n    {},\n    uint2 gid [[thread_position_in_grid]]\n) {{\n\
                     const int oc = int(gid.x);\n\
                     const int row = int(gid.y);\n\
                     if (oc >= p.out_ch || row >= p.out_h * p.out_w) return;\n\
                     const int oh = row / p.out_w;\n\
                     const int ow = row - oh * p.out_w;\n\
                     const int K = {kernel_h} * {kernel_w} * p.in_ch;\n\
                     float acc = 0.0f;\n\
                     int w_off = 0;\n\
                     for (int ky = 0; ky < {kernel_h}; ++ky) {{\n\
                         const int iy = oh * {stride} + ky - {pad};\n\
                         for (int kx = 0; kx < {kernel_w}; ++kx) {{\n\
                             const int ix = ow * {stride} + kx - {pad};\n\
                             if (iy >= 0 && iy < p.in_h && ix >= 0 && ix < p.in_w) {{\n\
                                 const size_t x_base = (size_t(iy) * p.in_w + ix) * p.in_ch;\n\
                                 const size_t w_base = size_t(oc) * K + w_off;\n\
                                 for (int ic = 0; ic < p.in_ch; ++ic) {{\n\
                                     acc = fma(float(x[x_base + ic]), float(w[w_base + ic]), acc);\n\
                                 }}\n\
                             }}\n\
                             w_off += p.in_ch;\n\
                         }}\n\
                     }}\n\
                     out[size_t(row) * p.out_ch + oc] = {st};\n\
                 }}",
                sig_parts.join(",\n    ")
            );
            spec.default_grid(sched)
        }
    }
}

// =============================================================================
// 1. DenseGemv Metal Lowering (Peak-BW M5 Max uint4 + 0-select E2M1 / ALU FP8)
// =============================================================================

#[expect(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    clippy::similar_names,
    reason = "Vectorized multi-row uint4 MSL 3.1 GEMV across all 8 FormatCodecs with inline TileExpr epilogue."
)]
fn emit_dense_gemv_metal(
    out: &mut String,
    sym: &str,
    m: usize,
    k: usize,
    spec: &ContractSpec,
    sched: &TileSchedule,
    sig_parts: &[String],
    buf_encs: &BTreeMap<&str, QuantEncoding>,
    scalars: &[(&str, QuantEncoding)],
) -> [u32; 3] {
    let codec = spec.weight_codec().expect("validated weight codec");
    let out_codec = spec.out_codec().expect("validated output codec");
    let sg_count = (sched.block_threads / 32).max(1);
    let rps = sched.rows_per_warp.max(1);
    let grid_x = (m as u32).div_ceil(sg_count * rps).max(1);

    let mut full_sig = sig_parts.to_vec();
    full_sig.push("uint3 tgid [[threadgroup_position_in_grid]]".to_owned());
    full_sig.push("uint sg [[simdgroup_index_in_threadgroup]]".to_owned());
    full_sig.push("uint lane [[thread_index_in_simdgroup]]".to_owned());

    let x_ptrs = FormatCodec::metal_act_ptr_decls(spec.act_enc, "x", "x");
    let _ = writeln!(
        out,
        "kernel void {sym}(\n    {}\n) {{\n\
             constexpr uint kRowsPerSg = {rps}u;\n\
             constexpr uint kSgsPerTg = {sg_count}u;\n\
             constexpr uint kDefaultM = {m}u;\n\
             constexpr uint kDefaultK = {k}u;\n\
             (void)kDefaultM; (void)kDefaultK;\n\
             uint row0 = (tgid.x * kSgsPerTg + sg) * kRowsPerSg;\n\
             if (row0 >= p.M) return;\n\
         {x_ptrs}",
        full_sig.join(",\n    ")
    );

    for r in 0..rps {
        let _ = writeln!(
            out,
            "    bool live_{r} = (row0 + {r}u) < p.M;\n\
                 float acc_{r} = 0.0f;\n\
                 size_t gr_{r} = size_t(live_{r} ? (row0 + {r}u) : row0);"
        );
    }

    match codec.encoding {
        QuantEncoding::Nvfp4 => {
            let load_xl = FormatCodec::metal_emit_load_act_f4(
                spec.act_enc,
                "x",
                "xl",
                "pr * 2u",
                4,
                "            ",
            );
            let load_xh = FormatCodec::metal_emit_load_act_f4(
                spec.act_enc,
                "x",
                "xh",
                "pr * 2u + 1u",
                4,
                "            ",
            );
            let _ = writeln!(
                out,
                "    uint u4_per_row = p.K >> 5;\n\
                     device const uint4* w_u4 = (device const uint4*)w;\n\
                     device const ushort* s_u16 = (device const ushort*)w_scales;"
            );
            for r in 0..rps {
                let _ = writeln!(
                    out,
                    "    device const uint4* wr_{r} = w_u4 + gr_{r} * size_t(u4_per_row);\n\
                         device const ushort* sr_{r} = s_u16 + gr_{r} * size_t(u4_per_row);"
                );
            }
            let _ = writeln!(
                out,
                "    for (uint pr = lane; pr < u4_per_row; pr += 32u) {{"
            );
            for r in 0..rps {
                let _ = writeln!(
                    out,
                    "        uint4 pw_{r} = wr_{r}[pr];\n\
                         ushort ps_{r} = sr_{r}[pr];"
                );
            }
            let _ = writeln!(out, "        {{\n{load_xl}");
            for r in 0..rps {
                let _ = writeln!(
                    out,
                    "            acc_{r} = fma(e2m1_u32_dot(pw_{r}.x, xl0, xl1) + e2m1_u32_dot(pw_{r}.y, xl2, xl3), e4m3_to_f32(uchar(ps_{r} & 0xffu)), acc_{r});"
                );
            }
            let _ = writeln!(out, "        }}\n        {{\n{load_xh}");
            for r in 0..rps {
                let _ = writeln!(
                    out,
                    "            acc_{r} = fma(e2m1_u32_dot(pw_{r}.z, xh0, xh1) + e2m1_u32_dot(pw_{r}.w, xh2, xh3), e4m3_to_f32(uchar(ps_{r} >> 8)), acc_{r});"
                );
            }
            let _ = writeln!(out, "        }}\n    }}");
        }
        QuantEncoding::Int4G64 => {
            let load_xa =
                FormatCodec::metal_emit_load_act_f4(spec.act_enc, "x", "xa", "v", 4, "        ");
            let _ = writeln!(
                out,
                "    uint u2_per_row = p.K >> 4;\n\
                     uint groups_per_row = p.K >> 6;\n\
                     device const uint2* w_u2 = (device const uint2*)w;\n\
                     device const half2* sb_all = (device const half2*)w_scales;"
            );
            for r in 0..rps {
                let _ = writeln!(
                    out,
                    "    device const uint2* wr_{r} = w_u2 + gr_{r} * size_t(u2_per_row);\n\
                         device const half2* sbr_{r} = sb_all + gr_{r} * size_t(groups_per_row);"
                );
            }
            let _ = writeln!(
                out,
                "    for (uint v = lane; v < u2_per_row; v += 32u) {{\n\
                 {load_xa}\
                     float4 xsa = (xa0 + xa1) + (xa2 + xa3);\n\
                     float xsum = (xsa.x + xsa.y) + (xsa.z + xsa.w);\n\
                     uint ga = v >> 2;"
            );
            for r in 0..rps {
                let _ = writeln!(
                    out,
                    "        uint2 wv_{r} = wr_{r}[v];\n\
                         half2 sb_{r} = sbr_{r}[ga];\n\
                         float qd_{r} = q4_u32_dot(wv_{r}.x, xa0, xa1) + q4_u32_dot(wv_{r}.y, xa2, xa3);\n\
                         acc_{r} = fma(qd_{r}, float(sb_{r}.x), fma(xsum, float(sb_{r}.y), acc_{r}));"
                );
            }
            let _ = writeln!(out, "    }}");
        }
        _ => {
            let count_f4 = codec.elems_per_u4 / 4;
            let row_bytes_m = codec.metal_row_bytes_expr("p.K");
            let load_x = FormatCodec::metal_emit_load_act_f4(
                spec.act_enc,
                "x",
                "xv",
                "idx",
                count_f4,
                "        ",
            );
            let _ = writeln!(
                out,
                "    uint u4_per_row = uint({row_bytes_m} >> 4);\n\
                     device const uint4* w_u4 = (device const uint4*)w;"
            );
            if codec.encoding == QuantEncoding::Mxfp8 {
                let _ = writeln!(out, "    uint sc_per_row = p.K >> 5;");
            }
            for r in 0..rps {
                let _ = writeln!(
                    out,
                    "    device const uint4* wr_{r} = w_u4 + gr_{r} * size_t(u4_per_row);"
                );
                if codec.encoding == QuantEncoding::Mxfp8 {
                    let _ = writeln!(
                        out,
                        "    device const uchar* sr_{r} = w_scales + gr_{r} * size_t(sc_per_row);"
                    );
                }
            }
            let _ = writeln!(
                out,
                "    for (uint idx = lane; idx < u4_per_row; idx += 32u) {{\n\
                 {load_x}"
            );
            for r in 0..rps {
                let _ = writeln!(out, "        uint4 wv_{r} = wr_{r}[idx];");
                let sc_expr = (codec.encoding == QuantEncoding::Mxfp8)
                    .then(|| format!("ue8m0_to_f32(sr_{r}[idx >> 1])"));
                let dot_s = codec.metal_emit_dot_u4_preloaded(
                    &format!("wv_{r}"),
                    sc_expr.as_deref(),
                    "xv",
                    &format!("acc_{r}"),
                    "        ",
                );
                out.push_str(&dot_s);
            }
            let _ = writeln!(out, "    }}");
        }
    }

    // Reduction + inline TileExpr epilogue store.
    let mut acc_map = BTreeMap::new();
    acc_map.insert("acc", "val");
    if codec.has_outer_scale() {
        acc_map.insert("outer_scale", "outer_val");
    }
    let epilogue_m = if let Some(expr) = &spec.epilogue {
        emit_metal_epilogue_expr(expr, &acc_map, buf_encs, scalars, "row", "0u", "0u")
    } else if codec.has_outer_scale() {
        "(val * outer_val)".to_owned()
    } else {
        "val".to_owned()
    };
    let store_m = out_codec.metal_encode_scalar(&epilogue_m);

    for r in 0..rps {
        let _ = writeln!(
            out,
            "    acc_{r} = simd_sum(acc_{r});\n\
                 if (lane == 0u && live_{r}) {{\n\
                     uint row = row0 + {r}u;\n\
                     float val = acc_{r};"
        );
        if codec.has_outer_scale() {
            let _ = writeln!(out, "        float outer_val = w_outer[row];");
        }
        let _ = writeln!(out, "        out[row] = {store_m};\n    }}");
    }
    let _ = writeln!(out, "}}");

    [grid_x, 1, 1]
}

// =============================================================================
// 2. GroupedMoeGateUp Metal Lowering
// =============================================================================

#[expect(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    clippy::similar_names,
    reason = "Vectorized MSL 3.1 grouped MoE gate+up lowering with inline TileExpr epilogue."
)]
fn emit_grouped_moe_gate_up_metal(
    out: &mut String,
    sym: &str,
    default_hidden: usize,
    default_inter: usize,
    default_top_k: usize,
    spec: &ContractSpec,
    sched: &TileSchedule,
    sig_parts: &[String],
    buf_encs: &BTreeMap<&str, QuantEncoding>,
    scalars: &[(&str, QuantEncoding)],
) -> [u32; 3] {
    let codec = spec.weight_codec().expect("validated weight codec");
    let out_codec = spec.out_codec().expect("validated output codec");
    let sg_count = (sched.block_threads / 32).max(1);
    let rps = sched.rows_per_warp.max(1);
    let grid_x = ((default_top_k * default_inter) as u32)
        .div_ceil(sg_count * rps)
        .max(1);

    let mut full_sig = sig_parts.to_vec();
    full_sig.push("uint3 tgid [[threadgroup_position_in_grid]]".to_owned());
    full_sig.push("uint sg [[simdgroup_index_in_threadgroup]]".to_owned());
    full_sig.push("uint lane [[thread_index_in_simdgroup]]".to_owned());

    let x_ptrs = FormatCodec::metal_act_ptr_decls(spec.act_enc, "x", "x");
    let row_bytes_m = codec.metal_row_bytes_expr("p.hidden");

    let mut acc_map = BTreeMap::new();
    acc_map.insert("gate", "g_acc");
    acc_map.insert("up", "u_acc");
    let epilogue_m = if let Some(expr) = &spec.epilogue {
        emit_metal_epilogue_expr(expr, &acc_map, buf_encs, scalars, "n", "slot", "0u")
    } else {
        "(silu_f32(g_acc) * u_acc)".to_owned()
    };
    let store_m = out_codec.metal_encode_scalar(&epilogue_m);

    let _ = writeln!(
        out,
        "kernel void {sym}(\n    {}\n) {{\n\
             constexpr uint kDefaultTopK = {default_top_k}u, kDefaultInter = {default_inter}u, kDefaultHidden = {default_hidden}u;\n\
             (void)kDefaultTopK; (void)kDefaultInter; (void)kDefaultHidden;\n\
             uint base_idx = (tgid.x * {sg_count}u + sg) * {rps}u;\n\
             uint total_rows = p.top_k * p.inter;\n\
             if (base_idx >= total_rows) return;\n\
             size_t row_bytes = {row_bytes_m};\n\
             uint u4_per_row = uint(row_bytes >> 4);\n\
         {x_ptrs}",
        full_sig.join(",\n    ")
    );
    let same_slot = (default_inter as u32).is_multiple_of(rps);
    if same_slot {
        let _ = writeln!(
            out,
            "    uint slot = base_idx / p.inter;\n\
                 uint n0 = base_idx - slot * p.inter;\n\
                 uint e = uint(topk_ids[slot]);\n\
                 size_t expert_row_off = size_t(e) * size_t(p.inter);"
        );
    }
    for r in 0..rps {
        if same_slot {
            let _ = writeln!(
                out,
                "    uint n_{r} = n0 + {r}u;\n\
                     bool live_{r} = (n_{r} < p.inter) && (slot < p.top_k);\n\
                     uint slot_{r} = slot;\n\
                     uint e_{r} = e;\n\
                     size_t rr_{r} = expert_row_off + size_t(live_{r} ? n_{r} : n0);\n\
                     device const uint4* gw4_{r} = (device const uint4*)((device const uchar*)gate_w + rr_{r} * row_bytes);\n\
                     device const uint4* uw4_{r} = (device const uint4*)((device const uchar*)up_w + rr_{r} * row_bytes);\n\
                     float g_acc_{r} = 0.0f;\n\
                     float u_acc_{r} = 0.0f;"
            );
        } else {
            let _ = writeln!(
                out,
                "    uint w_idx_{r} = base_idx + {r}u;\n\
                     bool live_{r} = w_idx_{r} < total_rows;\n\
                     uint safe_idx_{r} = live_{r} ? w_idx_{r} : base_idx;\n\
                     uint slot_{r} = safe_idx_{r} / p.inter;\n\
                     uint n_{r} = safe_idx_{r} - slot_{r} * p.inter;\n\
                     uint e_{r} = uint(topk_ids[slot_{r}]);\n\
                     size_t rr_{r} = size_t(e_{r}) * size_t(p.inter) + size_t(n_{r});\n\
                     device const uint4* gw4_{r} = (device const uint4*)((device const uchar*)gate_w + rr_{r} * row_bytes);\n\
                     device const uint4* uw4_{r} = (device const uint4*)((device const uchar*)up_w + rr_{r} * row_bytes);\n\
                     float g_acc_{r} = 0.0f;\n\
                     float u_acc_{r} = 0.0f;"
            );
        }
    }

    if codec.encoding == QuantEncoding::Nvfp4 {
        let load_xl = FormatCodec::metal_emit_load_act_f4(
            spec.act_enc,
            "x",
            "xl",
            "pr * 2u",
            4,
            "            ",
        );
        let load_xh = FormatCodec::metal_emit_load_act_f4(
            spec.act_enc,
            "x",
            "xh",
            "pr * 2u + 1u",
            4,
            "            ",
        );
        for r in 0..rps {
            let _ = writeln!(
                out,
                "    device const ushort* gs2_{r} = (device const ushort*)(gate_s + rr_{r} * (size_t(p.hidden) >> 4));\n\
                     device const ushort* us2_{r} = (device const ushort*)(up_s + rr_{r} * (size_t(p.hidden) >> 4));"
            );
        }
        let _ = writeln!(
            out,
            "    for (uint pr = lane; pr < u4_per_row; pr += 32u) {{"
        );
        for r in 0..rps {
            let _ = writeln!(
                out,
                "        uint4 gw_{r} = gw4_{r}[pr], uw_{r} = uw4_{r}[pr];\n\
                     ushort gsc_{r} = gs2_{r}[pr], usc_{r} = us2_{r}[pr];"
            );
        }
        let _ = writeln!(out, "        {{\n{load_xl}");
        for r in 0..rps {
            let _ = writeln!(
                out,
                "            g_acc_{r} = fma(e2m1_u32_dot(gw_{r}.x, xl0, xl1) + e2m1_u32_dot(gw_{r}.y, xl2, xl3), e4m3_to_f32(uchar(gsc_{r} & 0xffu)), g_acc_{r});\n\
                     u_acc_{r} = fma(e2m1_u32_dot(uw_{r}.x, xl0, xl1) + e2m1_u32_dot(uw_{r}.y, xl2, xl3), e4m3_to_f32(uchar(usc_{r} & 0xffu)), u_acc_{r});"
            );
        }
        let _ = writeln!(out, "        }}\n        {{\n{load_xh}");
        for r in 0..rps {
            let _ = writeln!(
                out,
                "            g_acc_{r} = fma(e2m1_u32_dot(gw_{r}.z, xh0, xh1) + e2m1_u32_dot(gw_{r}.w, xh2, xh3), e4m3_to_f32(uchar(gsc_{r} >> 8)), g_acc_{r});\n\
                     u_acc_{r} = fma(e2m1_u32_dot(uw_{r}.z, xh0, xh1) + e2m1_u32_dot(uw_{r}.w, xh2, xh3), e4m3_to_f32(uchar(usc_{r} >> 8)), u_acc_{r});"
            );
        }
        let _ = writeln!(out, "        }}\n    }}");
        for r in 0..rps {
            let _ = writeln!(
                out,
                "    g_acc_{r} = simd_sum(g_acc_{r}) * gate_s2[e_{r}];\n\
                     u_acc_{r} = simd_sum(u_acc_{r}) * up_s2[e_{r}];"
            );
        }
    } else {
        let count_f4 = (codec.elems_per_u4 / 4).max(1);
        let load_x = FormatCodec::metal_emit_load_act_f4(
            spec.act_enc,
            "x",
            "xv",
            "idx",
            count_f4,
            "        ",
        );
        let _ = writeln!(
            out,
            "    for (uint idx = lane; idx < u4_per_row; idx += 32u) {{\n\
             {load_x}"
        );
        for r in 0..rps {
            let sc_g = (codec.encoding == QuantEncoding::Mxfp8).then(|| {
                format!("ue8m0_to_f32(gate_s[rr_{r} * (size_t(p.hidden) >> 5) + (idx >> 1)])")
            });
            let sc_u = (codec.encoding == QuantEncoding::Mxfp8).then(|| {
                format!("ue8m0_to_f32(up_s[rr_{r} * (size_t(p.hidden) >> 5) + (idx >> 1)])")
            });
            let dot_g = codec.metal_emit_dot_u4_preloaded(
                &format!("gw_{r}"),
                sc_g.as_deref(),
                "xv",
                &format!("g_acc_{r}"),
                "        ",
            );
            let dot_u = codec.metal_emit_dot_u4_preloaded(
                &format!("uw_{r}"),
                sc_u.as_deref(),
                "xv",
                &format!("u_acc_{r}"),
                "        ",
            );
            let _ = writeln!(
                out,
                "        uint4 gw_{r} = gw4_{r}[idx], uw_{r} = uw4_{r}[idx];\n\
                 {dot_g}{dot_u}"
            );
        }
        let _ = writeln!(out, "    }}");
        for r in 0..rps {
            let _ = writeln!(
                out,
                "    g_acc_{r} = simd_sum(g_acc_{r});\n\
                     u_acc_{r} = simd_sum(u_acc_{r});"
            );
        }
    }

    for r in 0..rps {
        let _ = writeln!(
            out,
            "    if (lane == 0u && live_{r}) {{\n\
                     uint slot = slot_{r};\n\
                     uint n = n_{r};\n\
                     float g_acc = g_acc_{r};\n\
                     float u_acc = u_acc_{r};\n\
                     mid[size_t(slot) * size_t(p.inter) + size_t(n)] = {store_m};\n\
                 }}"
        );
    }
    let _ = writeln!(out, "}}");

    [grid_x, 1, 1]
}

// =============================================================================
// 3. GroupedMoeDownCombine Metal Lowering (Zero-Atomic Half-Warp / SIMD Combine)
// =============================================================================

#[expect(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    clippy::similar_names,
    reason = "Zero-atomic 16-lane half-warp and 32-lane MSL 3.1 MoE down+combine lowering."
)]
fn emit_grouped_moe_down_combine_metal(
    out: &mut String,
    sym: &str,
    default_hidden: usize,
    default_inter: usize,
    default_top_k: usize,
    spec: &ContractSpec,
    sched: &TileSchedule,
    sig_parts: &[String],
    buf_encs: &BTreeMap<&str, QuantEncoding>,
    scalars: &[(&str, QuantEncoding)],
) -> [u32; 3] {
    let codec = spec.weight_codec().expect("validated weight codec");
    let out_codec = spec.out_codec().expect("validated output codec");
    let sg_count = (sched.block_threads / 32).max(1);
    let rps = sched.rows_per_warp.max(1);
    let use_halfwarp = codec.encoding == QuantEncoding::Nvfp4
        && spec.act_enc == QuantEncoding::Bf16
        && rps.is_multiple_of(2);
    let effective_rps = if use_halfwarp { rps } else { rps.max(1) };
    let grid_x = (default_hidden as u32)
        .div_ceil(sg_count * effective_rps)
        .max(1);

    let mut full_sig = sig_parts.to_vec();
    full_sig.push("uint3 tgid [[threadgroup_position_in_grid]]".to_owned());
    full_sig.push("uint sg [[simdgroup_index_in_threadgroup]]".to_owned());
    full_sig.push("uint lane [[thread_index_in_simdgroup]]".to_owned());

    let mut acc_map = BTreeMap::new();
    acc_map.insert("routed", "total");
    let epilogue_m = if let Some(expr) = &spec.epilogue {
        emit_metal_epilogue_expr(expr, &acc_map, buf_encs, scalars, "d", "0u", "0u")
    } else {
        "total".to_owned()
    };
    let store_m = out_codec.metal_encode_scalar(&epilogue_m);

    let round_expert_m = match spec.round_expert {
        Some(QuantEncoding::Bf16) => "float(bfloat(acc))",
        Some(QuantEncoding::F16) => "float(half(acc))",
        _ => "acc",
    };

    let _ = writeln!(
        out,
        "kernel void {sym}(\n    {}\n) {{\n\
             constexpr uint kDefaultHidden = {default_hidden}u, kDefaultInter = {default_inter}u, kDefaultTopK = {default_top_k}u;\n\
             (void)kDefaultHidden; (void)kDefaultInter; (void)kDefaultTopK;",
        full_sig.join(",\n    ")
    );

    if use_halfwarp {
        // Peak Apple Silicon M5 Max path: 16-lane half-warp, 128-bit uint4, hoisted 4-step xor!
        let rows_per_hw = effective_rps / 2;
        let _ = writeln!(
            out,
            "    uint half_id = lane >> 4;\n\
                 uint sub_lane = lane & 15u;\n\
                 uint row_base = (tgid.x * {sg_count}u + sg) * {effective_rps}u;\n\
                 uint num_pairs = p.inter >> 5;\n\
                 size_t row_bytes = size_t(p.inter >> 1);\n\
                 size_t sc_bytes = size_t(p.inter >> 4);"
        );
        for hw_r in 0..rows_per_hw {
            let off = hw_r * 2;
            let _ = writeln!(
                out,
                "    uint col_{hw_r} = row_base + {off}u + half_id;\n\
                     bool live_{hw_r} = col_{hw_r} < p.hidden;\n\
                     float total_{hw_r} = 0.0f;"
            );
        }
        let _ = writeln!(
            out,
            "    for (uint slot = 0u; slot < p.top_k; ++slot) {{\n\
                     uint eid = uint(topk_ids[slot]);\n\
                     float rw = topk_weights[slot];\n\
                     float s_slot = rw * down_s2[eid];\n\
                     device const uint4* x_u4 = (device const uint4*)(mid + size_t(slot) * size_t(p.inter));"
        );
        for hw_r in 0..rows_per_hw {
            let _ = writeln!(
                out,
                "        size_t grow_{hw_r} = size_t(eid) * size_t(p.hidden) + size_t(live_{hw_r} ? col_{hw_r} : 0u);\n\
                     device const uint4* wd_{hw_r} = (device const uint4*)((device const uchar*)down_w + grow_{hw_r} * row_bytes);\n\
                     device const ushort* sd_{hw_r} = (device const ushort*)(down_s + grow_{hw_r} * sc_bytes);\n\
                     float acc_{hw_r} = 0.0f;"
            );
        }
        let _ = writeln!(
            out,
            "        for (uint pr = sub_lane; pr < num_pairs; pr += 16u) {{"
        );
        for hw_r in 0..rows_per_hw {
            let _ = writeln!(
                out,
                "            uint4 pk_{hw_r} = wd_{hw_r}[pr];\n\
                     ushort sc_{hw_r} = sd_{hw_r}[pr];"
            );
        }
        let _ = writeln!(
            out,
            "            {{\n\
                     uint4 xu0 = x_u4[pr * 4u + 0u];\n\
                     uint4 xu1 = x_u4[pr * 4u + 1u];\n\
                     float4 x0 = bf16x4_to_f4(xu0.xy), x1 = bf16x4_to_f4(xu0.zw);\n\
                     float4 x2 = bf16x4_to_f4(xu1.xy), x3 = bf16x4_to_f4(xu1.zw);"
        );
        for hw_r in 0..rows_per_hw {
            let _ = writeln!(
                out,
                "                acc_{hw_r} = fma(e2m1_u32_dot(pk_{hw_r}.x, x0, x1) + e2m1_u32_dot(pk_{hw_r}.y, x2, x3), e4m3_to_f32(uchar(sc_{hw_r} & 0xffu)), acc_{hw_r});"
            );
        }
        let _ = writeln!(
            out,
            "            }}\n\
                 {{\n\
                     uint4 xu2 = x_u4[pr * 4u + 2u];\n\
                     uint4 xu3 = x_u4[pr * 4u + 3u];\n\
                     float4 x0 = bf16x4_to_f4(xu2.xy), x1 = bf16x4_to_f4(xu2.zw);\n\
                     float4 x2 = bf16x4_to_f4(xu3.xy), x3 = bf16x4_to_f4(xu3.zw);"
        );
        for hw_r in 0..rows_per_hw {
            let _ = writeln!(
                out,
                "                acc_{hw_r} = fma(e2m1_u32_dot(pk_{hw_r}.z, x0, x1) + e2m1_u32_dot(pk_{hw_r}.w, x2, x3), e4m3_to_f32(uchar(sc_{hw_r} >> 8)), acc_{hw_r});"
            );
        }
        let _ = writeln!(out, "            }}\n        }}");
        for hw_r in 0..rows_per_hw {
            if spec.round_expert.is_some() {
                let _ = writeln!(
                    out,
                    "        acc_{hw_r} += simd_shuffle_xor(acc_{hw_r}, 1);\n\
                         acc_{hw_r} += simd_shuffle_xor(acc_{hw_r}, 2);\n\
                         acc_{hw_r} += simd_shuffle_xor(acc_{hw_r}, 4);\n\
                         acc_{hw_r} += simd_shuffle_xor(acc_{hw_r}, 8);\n\
                         float acc = acc_{hw_r} * down_s2[eid];\n\
                         total_{hw_r} = fma({round_expert_m}, rw, total_{hw_r});"
                );
            } else {
                let _ = writeln!(
                    out,
                    "        total_{hw_r} = fma(acc_{hw_r}, s_slot, total_{hw_r});"
                );
            }
        }
        let _ = writeln!(out, "    }}");
        for hw_r in 0..rows_per_hw {
            if spec.round_expert.is_none() {
                let _ = writeln!(
                    out,
                    "    total_{hw_r} += simd_shuffle_xor(total_{hw_r}, 1);\n\
                         total_{hw_r} += simd_shuffle_xor(total_{hw_r}, 2);\n\
                         total_{hw_r} += simd_shuffle_xor(total_{hw_r}, 4);\n\
                         total_{hw_r} += simd_shuffle_xor(total_{hw_r}, 8);"
                );
            }
            let _ = writeln!(
                out,
                "    if (sub_lane == 0u && live_{hw_r}) {{\n\
                         uint d = col_{hw_r};\n\
                         float total = total_{hw_r};\n\
                         out[d] = {store_m};\n\
                     }}"
            );
        }
        let _ = writeln!(out, "}}");
        return [grid_x, 1, 1];
    }

    // General 32-lane simd_sum path (supports round_expert + all FormatCodecs).
    let row_bytes_m = codec.metal_row_bytes_expr("p.inter");
    let _ = writeln!(
        out,
        "    uint row0 = (tgid.x * {sg_count}u + sg) * {effective_rps}u;\n\
             size_t row_bytes = {row_bytes_m};\n\
             uint u4_per_row = uint(row_bytes >> 4);"
    );
    for r in 0..effective_rps {
        let _ = writeln!(
            out,
            "    uint d_{r} = row0 + {r}u;\n\
                 bool live_{r} = d_{r} < p.hidden;\n\
                 float total_{r} = 0.0f;"
        );
    }
    let _ = writeln!(
        out,
        "    for (uint slot = 0u; slot < p.top_k; ++slot) {{\n\
                 uint eid = uint(topk_ids[slot]);\n\
                 float rw = topk_weights[slot];\n\
                 device const {}* mid_slot = mid + size_t(slot) * size_t(p.inter);",
        spec.act_enc.metal_storage_type()
    );
    let m_ptrs = FormatCodec::metal_act_ptr_decls(spec.act_enc, "mid_slot", "ms");
    let _ = writeln!(out, "{m_ptrs}");

    if codec.encoding == QuantEncoding::Nvfp4 {
        let load_xl = FormatCodec::metal_emit_load_act_f4(
            spec.act_enc,
            "ms",
            "xl",
            "pr * 2u",
            4,
            "                ",
        );
        let load_xh = FormatCodec::metal_emit_load_act_f4(
            spec.act_enc,
            "ms",
            "xh",
            "pr * 2u + 1u",
            4,
            "                ",
        );
        for r in 0..effective_rps {
            let _ = writeln!(
                out,
                "        size_t grow_{r} = size_t(eid) * size_t(p.hidden) + size_t(live_{r} ? d_{r} : 0u);\n\
                     device const uint4* wd_{r} = (device const uint4*)((device const uchar*)down_w + grow_{r} * row_bytes);\n\
                     device const ushort* sd_{r} = (device const ushort*)(down_s + grow_{r} * (size_t(p.inter) >> 4));\n\
                     float acc_{r} = 0.0f;"
            );
        }
        let _ = writeln!(
            out,
            "        for (uint pr = lane; pr < u4_per_row; pr += 32u) {{"
        );
        for r in 0..effective_rps {
            let _ = writeln!(
                out,
                "            uint4 pk_{r} = wd_{r}[pr];\n\
                     ushort sc_{r} = sd_{r}[pr];"
            );
        }
        let _ = writeln!(out, "            {{\n{load_xl}");
        for r in 0..effective_rps {
            let _ = writeln!(
                out,
                "                acc_{r} = fma(e2m1_u32_dot(pk_{r}.x, xl0, xl1) + e2m1_u32_dot(pk_{r}.y, xl2, xl3), e4m3_to_f32(uchar(sc_{r} & 0xffu)), acc_{r});"
            );
        }
        let _ = writeln!(out, "            }}\n            {{\n{load_xh}");
        for r in 0..effective_rps {
            let _ = writeln!(
                out,
                "                acc_{r} = fma(e2m1_u32_dot(pk_{r}.z, xh0, xh1) + e2m1_u32_dot(pk_{r}.w, xh2, xh3), e4m3_to_f32(uchar(sc_{r} >> 8)), acc_{r});"
            );
        }
        let _ = writeln!(out, "            }}\n        }}");
        for r in 0..effective_rps {
            let _ = writeln!(
                out,
                "        float acc = simd_sum(acc_{r}) * down_s2[eid];\n\
                     total_{r} = fma({round_expert_m}, rw, total_{r});"
            );
        }
    } else {
        let count_f4 = (codec.elems_per_u4 / 4).max(1);
        let load_x = FormatCodec::metal_emit_load_act_f4(
            spec.act_enc,
            "ms",
            "xv",
            "idx",
            count_f4,
            "            ",
        );
        for r in 0..effective_rps {
            let _ = writeln!(
                out,
                "        size_t grow_{r} = size_t(eid) * size_t(p.hidden) + size_t(live_{r} ? d_{r} : 0u);\n\
                     device const uint4* wd_{r} = (device const uint4*)((device const uchar*)down_w + grow_{r} * row_bytes);\n\
                     float acc_{r} = 0.0f;"
            );
        }
        let _ = writeln!(
            out,
            "        for (uint idx = lane; idx < u4_per_row; idx += 32u) {{\n\
             {load_x}"
        );
        for r in 0..effective_rps {
            let _ = writeln!(out, "            uint4 wv_{r} = wd_{r}[idx];");
            let sc_expr = (codec.encoding == QuantEncoding::Mxfp8).then(|| {
                format!("ue8m0_to_f32(down_s[grow_{r} * (size_t(p.inter) >> 5) + (idx >> 1)])")
            });
            let dot_s = codec.metal_emit_dot_u4_preloaded(
                &format!("wv_{r}"),
                sc_expr.as_deref(),
                "xv",
                &format!("acc_{r}"),
                "            ",
            );
            out.push_str(&dot_s);
        }
        let _ = writeln!(out, "        }}");
        for r in 0..effective_rps {
            let _ = writeln!(
                out,
                "        float acc = simd_sum(acc_{r});\n\
                     total_{r} = fma({round_expert_m}, rw, total_{r});"
            );
        }
    }
    let _ = writeln!(out, "    }}");

    for r in 0..effective_rps {
        let _ = writeln!(
            out,
            "    if (lane == 0u && live_{r}) {{\n\
                     uint d = d_{r};\n\
                     float total = total_{r};\n\
                     out[d] = {store_m};\n\
                 }}"
        );
    }
    let _ = writeln!(out, "}}");

    [grid_x, 1, 1]
}

// =============================================================================
// 4. TiledGemm Metal Lowering
// =============================================================================

#[expect(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    clippy::similar_names,
    reason = "Clean multi-format MSL 3.1 tiled GEMM lowering with shared TileExpr epilogue."
)]
fn emit_tiled_gemm_metal(
    out: &mut String,
    sym: &str,
    m: usize,
    n: usize,
    k: usize,
    spec: &ContractSpec,
    sched: &TileSchedule,
    sig_parts: &[String],
    buf_encs: &BTreeMap<&str, QuantEncoding>,
    scalars: &[(&str, QuantEncoding)],
) -> [u32; 3] {
    let codec = spec.weight_codec().expect("validated weight codec");
    let out_codec = spec.out_codec().expect("validated output codec");
    let sg_count = (sched.block_threads / 32).max(1);
    let grid_x = (n as u32).div_ceil(sg_count).max(1);
    let grid_y = m.max(1) as u32;

    let mut full_sig = sig_parts.to_vec();
    full_sig.push("uint3 tgid [[threadgroup_position_in_grid]]".to_owned());
    full_sig.push("uint sg [[simdgroup_index_in_threadgroup]]".to_owned());
    full_sig.push("uint lane [[thread_index_in_simdgroup]]".to_owned());

    let mut acc_map = BTreeMap::new();
    acc_map.insert("acc", "val");
    if codec.has_outer_scale() {
        acc_map.insert("outer_scale", "outer_val");
    }
    let epilogue_m = if let Some(expr) = &spec.epilogue {
        emit_metal_epilogue_expr(expr, &acc_map, buf_encs, scalars, "row", "0u", "col")
    } else if codec.has_outer_scale() {
        "(val * outer_val)".to_owned()
    } else {
        "val".to_owned()
    };
    let store_m = out_codec.metal_encode_scalar(&epilogue_m);
    let row_bytes_m = codec.metal_row_bytes_expr("p.K");

    let _ = writeln!(
        out,
        "kernel void {sym}(\n    {}\n) {{\n\
             constexpr uint kDefaultM = {m}u, kDefaultN = {n}u, kDefaultK = {k}u;\n\
             (void)kDefaultM; (void)kDefaultN; (void)kDefaultK;\n\
             uint row = tgid.y;\n\
             uint col = tgid.x * {sg_count}u + sg;\n\
             if (row >= p.M || col >= p.N) return;\n\
             size_t b_row_bytes = {row_bytes_m};\n\
             uint u4_per_row = uint(b_row_bytes >> 4);\n\
             device const {}* a_row = a + size_t(row) * size_t(p.K);\n\
             device const uint4* b_u4 = (device const uint4*)((device const uchar*)b + size_t(col) * b_row_bytes);\n\
             float acc = 0.0f;",
        full_sig.join(",\n    "),
        spec.act_enc.metal_storage_type()
    );
    let a_ptrs = FormatCodec::metal_act_ptr_decls(spec.act_enc, "a_row", "ar");
    let _ = writeln!(out, "{a_ptrs}");

    if codec.encoding == QuantEncoding::Nvfp4 {
        let load_xl = FormatCodec::metal_emit_load_act_f4(
            spec.act_enc,
            "ar",
            "xl",
            "pr * 2u",
            4,
            "            ",
        );
        let load_xh = FormatCodec::metal_emit_load_act_f4(
            spec.act_enc,
            "ar",
            "xh",
            "pr * 2u + 1u",
            4,
            "            ",
        );
        let _ = writeln!(
            out,
            "    device const ushort* bs2 = (device const ushort*)(b_scales + size_t(col) * (size_t(p.K) >> 4));\n\
                 for (uint pr = lane; pr < u4_per_row; pr += 32u) {{\n\
                     uint4 bw = b_u4[pr];\n\
                     ushort bsc = bs2[pr];\n\
                     {{\n\
             {load_xl}\
                         acc = fma(e2m1_u32_dot(bw.x, xl0, xl1) + e2m1_u32_dot(bw.y, xl2, xl3), e4m3_to_f32(uchar(bsc & 0xffu)), acc);\n\
                     }}\n\
                     {{\n\
             {load_xh}\
                         acc = fma(e2m1_u32_dot(bw.z, xh0, xh1) + e2m1_u32_dot(bw.w, xh2, xh3), e4m3_to_f32(uchar(bsc >> 8)), acc);\n\
                     }}\n\
                 }}"
        );
    } else {
        let count_f4 = (codec.elems_per_u4 / 4).max(1);
        let load_x = FormatCodec::metal_emit_load_act_f4(
            spec.act_enc,
            "ar",
            "xv",
            "idx",
            count_f4,
            "        ",
        );
        let sc_b = (codec.encoding == QuantEncoding::Mxfp8)
            .then_some("ue8m0_to_f32(b_scales[size_t(col) * (size_t(p.K) >> 5) + (idx >> 1)])");
        let dot_b = codec.metal_emit_dot_u4_preloaded("bw", sc_b, "xv", "acc", "        ");
        let _ = writeln!(
            out,
            "    for (uint idx = lane; idx < u4_per_row; idx += 32u) {{\n\
             {load_x}\
                     uint4 bw = b_u4[idx];\n\
             {dot_b}    }}"
        );
    }

    let _ = writeln!(
        out,
        "    float val = simd_sum(acc);\n\
             if (lane == 0u) {{"
    );
    if codec.has_outer_scale() {
        let _ = writeln!(out, "        float outer_val = b_outer[col];");
    }
    let _ = writeln!(
        out,
        "        c[size_t(row) * size_t(p.N) + size_t(col)] = {store_m};\n\
             }}\n\
         }}"
    );

    [grid_x, grid_y, 1]
}

// =============================================================================
// 5. Declarative AbsVQ Grouped MoE W1 & W2 Combine Metal MSL Lowering
// =============================================================================

fn emit_metal_absvq_tg_lut(out: &mut String, variant: AbsVqVariant, threads: u32) {
    match variant {
        AbsVqVariant::V4d256 => {
            let _ = writeln!(
                out,
                "    threadgroup float4 s_cb[256];\n\
                 \x20   for (uint i = tid; i < 256u; i += {threads}u) {{\n\
                 \x20       uchar4 b = *(device const uchar4*)(cb_u8 + i * 4u);\n\
                 \x20       s_cb[i] = float4(b) * 0.015625f;\n\
                 \x20   }}\n\
                 \x20   threadgroup_barrier(mem_flags::mem_threadgroup);"
            );
        }
        AbsVqVariant::V8d16 => {
            let _ = writeln!(
                out,
                "    threadgroup float4 s_cb0[16];\n\
                 \x20   threadgroup float4 s_cb1[16];\n\
                 \x20   if (tid < 16u) {{\n\
                 \x20       uchar4 b0 = *(device const uchar4*)(cb_u8 + tid * 8u);\n\
                 \x20       uchar4 b1 = *(device const uchar4*)(cb_u8 + tid * 8u + 4u);\n\
                 \x20       s_cb0[tid] = float4(b0) * 0.015625f;\n\
                 \x20       s_cb1[tid] = float4(b1) * 0.015625f;\n\
                 \x20   }}\n\
                 \x20   threadgroup_barrier(mem_flags::mem_threadgroup);"
            );
        }
        AbsVqVariant::V8d256 => {
            let _ = writeln!(
                out,
                "    threadgroup float4 s_cb0[256];\n\
                 \x20   threadgroup float4 s_cb1[256];\n\
                 \x20   for (uint i = tid; i < 256u; i += {threads}u) {{\n\
                 \x20       uchar4 b0 = *(device const uchar4*)(cb_u8 + i * 8u);\n\
                 \x20       uchar4 b1 = *(device const uchar4*)(cb_u8 + i * 8u + 4u);\n\
                 \x20       s_cb0[i] = float4(b0) * 0.015625f;\n\
                 \x20       s_cb1[i] = float4(b1) * 0.015625f;\n\
                 \x20   }}\n\
                 \x20   threadgroup_barrier(mem_flags::mem_threadgroup);"
            );
        }
    }
}

fn emit_metal_absvq_chunk_dot(out: &mut String, indent: &str, variant: AbsVqVariant) {
    match variant {
        AbsVqVariant::V4d256 => {
            let _ = writeln!(
                out,
                "{indent}device const uchar* ch_q = q_ptr + ulong(ch) * 96ul;\n\
                 {indent}uint idxs = uint(*(device const ushort*)(ch_q + lane * 2u));\n\
                 {indent}uint sgn = uint(ch_q[64u + lane]);\n\
                 {indent}float4 c0v = s_cb[idxs & 0xffu];\n\
                 {indent}float4 c1v = s_cb[idxs >> 8u];"
            );
        }
        AbsVqVariant::V8d16 => {
            let _ = writeln!(
                out,
                "{indent}device const uchar* ch_q = q_ptr + ulong(ch) * 48ul;\n\
                 {indent}uint pair_byte = uint(ch_q[lane >> 1u]);\n\
                 {indent}uint idx = ((lane & 1u) == 0u) ? (pair_byte & 0x0fu) : (pair_byte >> 4u);\n\
                 {indent}uint sgn = uint(ch_q[16u + lane]);\n\
                 {indent}float4 c0v = s_cb0[idx];\n\
                 {indent}float4 c1v = s_cb1[idx];"
            );
        }
        AbsVqVariant::V8d256 => {
            let _ = writeln!(
                out,
                "{indent}uint code = uint(q_ptr[(c0 >> 3u) + lane]);\n\
                 {indent}uint idx = code & 0xffu;\n\
                 {indent}uint sgn = code >> 8u;\n\
                 {indent}float4 c0v = s_cb0[idx];\n\
                 {indent}float4 c1v = s_cb1[idx];"
            );
        }
    }
    let _ = writeln!(
        out,
        "{indent}float sc = float(s_ptr[(c0 + lane * 8u) >> p.group_shift]);\n\
         {indent}float sub = 0.0f;\n\
         {indent}sub = fma(((sgn & 1u)   != 0u) ? -c0v.x : c0v.x, x0.x, sub);\n\
         {indent}sub = fma(((sgn & 2u)   != 0u) ? -c0v.y : c0v.y, x0.y, sub);\n\
         {indent}sub = fma(((sgn & 4u)   != 0u) ? -c0v.z : c0v.z, x0.z, sub);\n\
         {indent}sub = fma(((sgn & 8u)   != 0u) ? -c0v.w : c0v.w, x0.w, sub);\n\
         {indent}sub = fma(((sgn & 16u)  != 0u) ? -c1v.x : c1v.x, x1.x, sub);\n\
         {indent}sub = fma(((sgn & 32u)  != 0u) ? -c1v.y : c1v.y, x1.y, sub);\n\
         {indent}sub = fma(((sgn & 64u)  != 0u) ? -c1v.z : c1v.z, x1.z, sub);\n\
         {indent}sub = fma(((sgn & 128u) != 0u) ? -c1v.w : c1v.w, x1.w, sub);\n\
         {indent}acc = fma(sub, sc, acc);"
    );
}

#[expect(
    clippy::too_many_arguments,
    reason = "Emits autotunable Apple Silicon MSL AbsVQ grouped MoE W1 kernel with threadgroup LUT and TileExpr epilogue."
)]
fn emit_grouped_moe_absvq_w1_metal(
    out: &mut String,
    sym: &str,
    _default_hidden: usize,
    default_inter: usize,
    default_top_k: usize,
    variant: AbsVqVariant,
    spec: &ContractSpec,
    sched: &TileSchedule,
    sig_parts: &[String],
    buf_encs: &BTreeMap<&str, QuantEncoding>,
    scalars: &[(&str, QuantEncoding)],
) -> [u32; 3] {
    let out_codec = spec.out_codec().expect("validated output codec");
    let threads = sched.block_threads.max(32);
    let warps = threads / 32;
    let grid_x = (default_inter as u32).div_ceil(warps).max(1);
    let grid_y = (default_top_k as u32).max(1);

    let mut acc_map = BTreeMap::new();
    acc_map.insert("acc", "acc");
    let epilogue_m = spec.epilogue.as_ref().map_or_else(
        || "acc".to_owned(),
        |e| emit_metal_epilogue_expr(e, &acc_map, buf_encs, scalars, "row", "slot", "out_n"),
    );
    let store_m = out_codec.metal_encode_scalar(&epilogue_m);
    let q_ty = variant.payload_encoding().metal_storage_type();
    let row_stride_stmt = match variant {
        AbsVqVariant::V4d256 => "uint row_stride = n_chunks * 96u;",
        AbsVqVariant::V8d16 => "uint row_stride = n_chunks * 48u;",
        AbsVqVariant::V8d256 => "uint row_stride = p.latent_dim >> 3u;",
    };

    let _ = writeln!(
        out,
        "kernel void {sym}(\n    {},\n    uint3 tgid [[threadgroup_position_in_grid]],\n    uint tid [[thread_index_in_threadgroup]],\n    uint sg [[simdgroup_index_in_threadgroup]],\n    uint lane [[thread_index_in_simdgroup]]\n) {{",
        sig_parts.join(",\n    ")
    );
    emit_metal_absvq_tg_lut(out, variant, threads);
    let _ = writeln!(
        out,
        "    uint out_n = tgid.x * {warps}u + sg;\n\
         \x20   uint slot = tgid.y;\n\
         \x20   uint row = tgid.z;\n\
         \x20   if (out_n >= p.hidden_dim || slot >= p.topk || row >= p.num_tokens) return;\n\
         \x20   uint expert_id = topk_ids[ulong(row) * ulong(p.topk) + ulong(slot)];\n\
         \x20   uint n_chunks = p.latent_dim >> 8u;\n\
         \x20   {row_stride_stmt}\n\
         \x20   uint row_scales = p.latent_dim >> p.group_shift;\n\
         \x20   ulong expert_row = ulong(expert_id) * ulong(p.hidden_dim) + ulong(out_n);\n\
         \x20   device const {q_ty}* q_ptr = w1_q + expert_row * ulong(row_stride);\n\
         \x20   device const half* s_ptr = w1_s + expert_row * ulong(row_scales);\n\
         \x20   device const float* x_ptr = latent_rot + ulong(row) * ulong(p.latent_dim);\n\
         \x20   float acc = 0.0f;\n\
         \x20   for (uint ch = 0u; ch < n_chunks; ++ch) {{\n\
         \x20       uint c0 = ch << 8u;\n\
         \x20       float4 x0 = *(device const float4*)(x_ptr + c0 + lane * 8u);\n\
         \x20       float4 x1 = *(device const float4*)(x_ptr + c0 + lane * 8u + 4u);"
    );
    emit_metal_absvq_chunk_dot(out, "        ", variant);
    let _ = writeln!(
        out,
        "    }}\n\
         \x20   acc = simd_sum(acc);\n\
         \x20   if (lane == 0u) {{\n\
         \x20       ulong dst = (ulong(row) * ulong(p.topk) + ulong(slot)) * ulong(p.hidden_dim) + ulong(out_n);\n\
         \x20       expert_hidden[dst] = {store_m};\n\
         \x20   }}\n\
         }}"
    );

    [grid_x, grid_y, 1]
}

#[expect(
    clippy::too_many_arguments,
    reason = "Emits autotunable Apple Silicon MSL AbsVQ grouped MoE W2 + weighted combine kernel with threadgroup LUT and tunable split-slot."
)]
fn emit_grouped_moe_absvq_w2_combine_metal(
    out: &mut String,
    sym: &str,
    default_hidden: usize,
    _default_inter: usize,
    _default_top_k: usize,
    variant: AbsVqVariant,
    spec: &ContractSpec,
    sched: &TileSchedule,
    sig_parts: &[String],
    buf_encs: &BTreeMap<&str, QuantEncoding>,
    scalars: &[(&str, QuantEncoding)],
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
    let epilogue_m = spec.epilogue.as_ref().map_or_else(
        || "combined".to_owned(),
        |e| emit_metal_epilogue_expr(e, &acc_map, buf_encs, scalars, "row", "0", "out_d"),
    );
    let store_m = out_codec.metal_encode_scalar(&epilogue_m);
    let q_ty = variant.payload_encoding().metal_storage_type();
    let row_stride_stmt = match variant {
        AbsVqVariant::V4d256 => "uint row_stride = n_chunks * 96u;",
        AbsVqVariant::V8d16 => "uint row_stride = n_chunks * 48u;",
        AbsVqVariant::V8d256 => "uint row_stride = p.hidden_dim >> 3u;",
    };

    let _ = writeln!(
        out,
        "kernel void {sym}(\n    {},\n    uint3 tgid [[threadgroup_position_in_grid]],\n    uint tid [[thread_index_in_threadgroup]],\n    uint sg [[simdgroup_index_in_threadgroup]],\n    uint lane [[thread_index_in_simdgroup]]\n) {{",
        sig_parts.join(",\n    ")
    );
    emit_metal_absvq_tg_lut(out, variant, threads);
    if split_slot > 1 {
        let _ = writeln!(out, "    threadgroup float sh_part[{active_warps}];");
    }
    let _ = writeln!(
        out,
        "    uint local_d = sg / {split_slot}u;\n\
         \x20   uint slot_part = sg - local_d * {split_slot}u;\n\
         \x20   uint out_d = tgid.x * {out_per_cta}u + local_d;\n\
         \x20   uint row = tgid.y;\n\
         \x20   float total = 0.0f;\n\
         \x20   if (sg < {active_warps}u && out_d < p.latent_dim && row < p.num_tokens) {{\n\
         \x20       uint n_chunks = p.hidden_dim >> 8u;\n\
         \x20       {row_stride_stmt}\n\
         \x20       uint row_scales = p.hidden_dim >> p.group_shift;\n\
         \x20       for (uint slot = slot_part; slot < p.topk; slot += {split_slot}u) {{\n\
         \x20           ulong slot_idx = ulong(row) * ulong(p.topk) + ulong(slot);\n\
         \x20           uint expert_id = topk_ids[slot_idx];\n\
         \x20           float weight = topk_weights[slot_idx];\n\
         \x20           ulong expert_row = ulong(expert_id) * ulong(p.latent_dim) + ulong(out_d);\n\
         \x20           device const {q_ty}* q_ptr = w2_q + expert_row * ulong(row_stride);\n\
         \x20           device const half* s_ptr = w2_s + expert_row * ulong(row_scales);\n\
         \x20           device const float* h_ptr = hidden_rot + slot_idx * ulong(p.hidden_dim);\n\
         \x20           float acc = 0.0f;\n\
         \x20           for (uint ch = 0u; ch < n_chunks; ++ch) {{\n\
         \x20               uint c0 = ch << 8u;\n\
         \x20               float4 x0 = *(device const float4*)(h_ptr + c0 + lane * 8u);\n\
         \x20               float4 x1 = *(device const float4*)(h_ptr + c0 + lane * 8u + 4u);"
    );
    emit_metal_absvq_chunk_dot(out, "                ", variant);
    let _ = writeln!(
        out,
        "            }}\n\
         \x20           total = fma(acc, weight, total);\n\
         \x20       }}\n\
         \x20       total = simd_sum(total);\n\
         \x20   }}"
    );
    if split_slot > 1 {
        let _ = writeln!(
            out,
            "    if (lane == 0u && sg < {active_warps}u) {{\n\
             \x20       sh_part[local_d * {split_slot}u + slot_part] = total;\n\
             \x20   }}\n\
             \x20   threadgroup_barrier(mem_flags::mem_threadgroup);\n\
             \x20   if (slot_part == 0u && lane == 0u && sg < {active_warps}u && out_d < p.latent_dim && row < p.num_tokens) {{\n\
             \x20       float combined = total;\n\
             \x20       for (uint _p = 1u; _p < {split_slot}u; ++_p) {{\n\
             \x20           combined += sh_part[local_d * {split_slot}u + _p];\n\
             \x20       }}\n\
             \x20       latent_out[ulong(row) * ulong(p.latent_dim) + ulong(out_d)] = {store_m};\n\
             \x20   }}\n\
             }}"
        );
    } else {
        let _ = writeln!(
            out,
            "    if (lane == 0u && sg < {active_warps}u && out_d < p.latent_dim && row < p.num_tokens) {{\n\
             \x20       float combined = total;\n\
             \x20       latent_out[ulong(row) * ulong(p.latent_dim) + ulong(out_d)] = {store_m};\n\
             \x20   }}\n\
             }}"
        );
    }

    [grid_x, 1, 1]
}

// =============================================================================
// Shared Metal MSL TileExpr Scalar Epilogue Emitter
// =============================================================================

#[expect(
    clippy::too_many_lines,
    reason = "Lowers all TileExpr epilogue variants including optional loads and ternary selects to MSL."
)]
pub(crate) fn emit_metal_epilogue_expr(
    expr: &TileExpr,
    acc_map: &BTreeMap<&str, &str>,
    buf_encs: &BTreeMap<&str, QuantEncoding>,
    scalars: &[(&str, QuantEncoding)],
    row_m: &str,
    group_m: &str,
    elem_m: &str,
) -> String {
    match expr {
        TileExpr::Var(name) | TileExpr::Param(name) => {
            if let Some(&m_var) = acc_map.get(name.as_str()) {
                m_var.to_owned()
            } else if scalars.iter().any(|&(s, _)| s == name) {
                format!("float(p.{name})")
            } else {
                format!("float({name})")
            }
        }
        TileExpr::LoadScalar { buf, index } | TileExpr::LoadTile { buf, base: index } => {
            let idx = emit_metal_index_expr(index, scalars, row_m, group_m, elem_m);
            let enc = buf_encs
                .get(buf.as_str())
                .copied()
                .unwrap_or(QuantEncoding::F32);
            let raw = format!("{buf}[{idx}]");
            FormatCodec::for_encoding(enc)
                .map_or_else(|| format!("float({raw})"), |c| c.metal_decode_scalar(&raw))
        }
        TileExpr::LoadScalarOpt {
            buf,
            index,
            default,
        } => {
            let idx = emit_metal_index_expr(index, scalars, row_m, group_m, elem_m);
            let enc = buf_encs
                .get(buf.as_str())
                .copied()
                .unwrap_or(QuantEncoding::F32);
            let raw = format!("{buf}[{idx}]");
            let loaded = FormatCodec::for_encoding(enc)
                .map_or_else(|| format!("float({raw})"), |c| c.metal_decode_scalar(&raw));
            let def = emit_metal_epilogue_expr(
                default, acc_map, buf_encs, scalars, row_m, group_m, elem_m,
            );
            format!("((({buf}) != nullptr) ? ({loaded}) : ({def}))")
        }
        TileExpr::Select {
            cond,
            then_val,
            else_val,
        } => {
            let c =
                emit_metal_epilogue_expr(cond, acc_map, buf_encs, scalars, row_m, group_m, elem_m);
            let t = emit_metal_epilogue_expr(
                then_val, acc_map, buf_encs, scalars, row_m, group_m, elem_m,
            );
            let e = emit_metal_epilogue_expr(
                else_val, acc_map, buf_encs, scalars, row_m, group_m, elem_m,
            );
            format!("((({c}) != 0.0f) ? ({t}) : ({e}))")
        }
        TileExpr::ConstF32(v) => format_msl_f32(*v),
        TileExpr::ConstI32(v) => format!("{v}.0f"),
        TileExpr::IndexAsF32(idx) => format!(
            "float({})",
            emit_metal_index_expr(idx, scalars, row_m, group_m, elem_m)
        ),
        TileExpr::Unary { op, operand } => {
            let a = emit_metal_epilogue_expr(
                operand, acc_map, buf_encs, scalars, row_m, group_m, elem_m,
            );
            match op {
                TileUnaryOp::Neg => format!("(-({a}))"),
                TileUnaryOp::Abs => format!("abs({a})"),
                TileUnaryOp::Sqrt => format!("sqrt({a})"),
                TileUnaryOp::Rsqrt => format!("rsqrt({a})"),
                TileUnaryOp::Exp => format!("exp({a})"),
                TileUnaryOp::Sigmoid => format!("sigmoid_f32({a})"),
                TileUnaryOp::Silu => format!("silu_f32({a})"),
                TileUnaryOp::Tanh => format!("tanh({a})"),
                TileUnaryOp::GeluTanh => format!("gelu_tanh_f32({a})"),
                TileUnaryOp::GeluErf => format!("gelu_erf_f32({a})"),
                TileUnaryOp::Log => format!("log({a})"),
                TileUnaryOp::Relu2 => format!("relu2_f32({a})"),
                TileUnaryOp::Sign => format!("sign_f32({a})"),
                TileUnaryOp::RoundTo(QuantEncoding::Bf16) => format!("float(bfloat({a}))"),
                TileUnaryOp::RoundTo(QuantEncoding::F16) => format!("float(half({a}))"),
                TileUnaryOp::RoundTo(QuantEncoding::Fp8E4m3) => {
                    format!("e4m3_to_f32(f32_to_fp8_e4m3_bits({a}))")
                }
                TileUnaryOp::RoundTo(_) => a,
            }
        }
        TileExpr::Binary { op, lhs, rhs } => {
            let l =
                emit_metal_epilogue_expr(lhs, acc_map, buf_encs, scalars, row_m, group_m, elem_m);
            let r =
                emit_metal_epilogue_expr(rhs, acc_map, buf_encs, scalars, row_m, group_m, elem_m);
            match op {
                TileBinaryOp::Add => format!("({l} + {r})"),
                TileBinaryOp::Sub => format!("({l} - {r})"),
                TileBinaryOp::Mul => format!("({l} * {r})"),
                TileBinaryOp::Div => format!("({l} / {r})"),
                TileBinaryOp::Max => format!("max({l}, {r})"),
                TileBinaryOp::Min => format!("min({l}, {r})"),
            }
        }
        TileExpr::Fma { a, b, c } => {
            let ea =
                emit_metal_epilogue_expr(a, acc_map, buf_encs, scalars, row_m, group_m, elem_m);
            let eb =
                emit_metal_epilogue_expr(b, acc_map, buf_encs, scalars, row_m, group_m, elem_m);
            let ec =
                emit_metal_epilogue_expr(c, acc_map, buf_encs, scalars, row_m, group_m, elem_m);
            format!("fma({ea}, {eb}, {ec})")
        }
        TileExpr::LoadPtrTile { .. }
        | TileExpr::Reduce { .. }
        | TileExpr::Mean(_)
        | TileExpr::Fwht256(_) => "0.0f".to_owned(),
        TileExpr::Macro { .. } => {
            let expanded = expr.desugar();
            emit_metal_epilogue_expr(
                &expanded, acc_map, buf_encs, scalars, row_m, group_m, elem_m,
            )
        }
    }
}

fn emit_metal_index_expr(
    idx: &IndexExpr,
    scalars: &[(&str, QuantEncoding)],
    row_m: &str,
    group_m: &str,
    elem_m: &str,
) -> String {
    match idx {
        IndexExpr::Const(v) => format!("{v}l"),
        IndexExpr::Param(name) => {
            if scalars.iter().any(|&(s, _)| s == name) {
                format!("long(p.{name})")
            } else {
                format!("long({name})")
            }
        }
        IndexExpr::GridRows => "long(tgid.x)".to_owned(),
        IndexExpr::GridGroups => "long(tgid.y)".to_owned(),
        IndexExpr::Row => format!("long({row_m})"),
        IndexExpr::Group => format!("long({group_m})"),
        IndexExpr::Elem => format!("long({elem_m})"),
        IndexExpr::LoopVar(name) => format!("long({name})"),
        IndexExpr::LoadInt { buf, index } => {
            let i = emit_metal_index_expr(index, scalars, row_m, group_m, elem_m);
            format!("long({buf}[{i}])")
        }
        IndexExpr::LoadPtrInt {
            ptr,
            encoding,
            index,
        } => {
            let p = emit_metal_index_expr(ptr, scalars, row_m, group_m, elem_m);
            let i = emit_metal_index_expr(index, scalars, row_m, group_m, elem_m);
            let m_ty = encoding.metal_storage_type();
            format!("long(((const device {m_ty}*)(ulong({p})))[{i}])")
        }
        IndexExpr::Select {
            then_val, else_val, ..
        } => format!(
            "(true ? {} : {})",
            emit_metal_index_expr(then_val, scalars, row_m, group_m, elem_m),
            emit_metal_index_expr(else_val, scalars, row_m, group_m, elem_m)
        ),
        IndexExpr::Add(a, b) => format!(
            "({} + {})",
            emit_metal_index_expr(a, scalars, row_m, group_m, elem_m),
            emit_metal_index_expr(b, scalars, row_m, group_m, elem_m)
        ),
        IndexExpr::Sub(a, b) => format!(
            "({} - {})",
            emit_metal_index_expr(a, scalars, row_m, group_m, elem_m),
            emit_metal_index_expr(b, scalars, row_m, group_m, elem_m)
        ),
        IndexExpr::Mul(a, b) => format!(
            "({} * {})",
            emit_metal_index_expr(a, scalars, row_m, group_m, elem_m),
            emit_metal_index_expr(b, scalars, row_m, group_m, elem_m)
        ),
        IndexExpr::Div(a, b) => format!(
            "({} / {})",
            emit_metal_index_expr(a, scalars, row_m, group_m, elem_m),
            emit_metal_index_expr(b, scalars, row_m, group_m, elem_m)
        ),
        IndexExpr::Mod(a, b) => format!(
            "({} % {})",
            emit_metal_index_expr(a, scalars, row_m, group_m, elem_m),
            emit_metal_index_expr(b, scalars, row_m, group_m, elem_m)
        ),
    }
}

fn format_msl_f32(v: f32) -> String {
    let s = format!("{v}");
    if s.contains('.') || s.contains('e') || s.contains('E') {
        format!("{s}f")
    } else {
        format!("{s}.0f")
    }
}
