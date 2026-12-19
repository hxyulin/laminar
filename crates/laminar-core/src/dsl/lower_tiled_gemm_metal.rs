//! Apple Silicon Metal Shading Language (MSL 3.1) `simdgroup_matrix` lowering for
//! [`crate::dsl::tiled_gemm_ir::TiledGemmSpec`].
//!
//! Lowers composable tiled GEMM descriptors into threadgroup-staged 8x8 `simdgroup_matrix`
//! (`simdgroup_float8x8`) matrix multiply-accumulate kernels supporting BF16, F16, FP8 E4M3,
//! MXFP8, NVFP4, INT8, and F32 operands via [`FormatCodec`] plus inline [`TileExpr`] epilogue DAGs.

use std::collections::BTreeMap;
use std::fmt::Write as _;

use crate::dsl::{
    lower_contract_metal::emit_metal_epilogue_expr,
    spec::{KernelProgram, QuantEncoding},
    tile_ir::TileParam,
    tiled_gemm_ir::TiledGemmSpec,
};

fn pick_sg_grid(m_tiles: u32, n_tiles: u32, num_sgs: u32) -> (u32, u32) {
    let mut best = (1u32, 1u32);
    let mut best_prod = 1u32;
    for sm in 1..=m_tiles {
        if !m_tiles.is_multiple_of(sm) {
            continue;
        }
        for sn in 1..=n_tiles {
            if !n_tiles.is_multiple_of(sn) {
                continue;
            }
            let prod = sm * sn;
            if prod <= num_sgs
                && (prod > best_prod
                    || (prod == best_prod && sm.abs_diff(sn) < best.0.abs_diff(best.1)))
            {
                best = (sm, sn);
                best_prod = prod;
            }
        }
    }
    best
}

/// Emits a [`TiledGemmSpec`] as an Apple Silicon Metal `simdgroup_matrix` kernel into `out`.
///
/// Returns the default threadgroup dispatch grid `[gx, gy, gz]`.
#[expect(
    clippy::too_many_lines,
    clippy::similar_names,
    reason = "Emits threadgroup-staged simdgroup_float8x8 MSL 3.1 tiled GEMM across all FormatCodecs + TileExpr epilogue."
)]
pub fn emit_tiled_gemm_desc_metal(
    out: &mut String,
    sym: &str,
    spec: &TiledGemmSpec,
    program: &KernelProgram,
) -> [u32; 3] {
    let sched = &program.schedule;
    let full_params = spec.full_cuda_params();
    let buf_encs: BTreeMap<&str, QuantEncoding> = full_params
        .iter()
        .filter_map(|p| match p {
            TileParam::Buffer { name, encoding, .. } => Some((name.as_str(), *encoding)),
            TileParam::Scalar { .. } => None,
        })
        .collect();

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
            TileParam::Scalar { name, encoding } => scalars.push((name.as_str(), *encoding)),
        }
    }

    if spec.is_modelopt_nvfp4() {
        return super::lower_tiled_gemm_metal_nvfp4::emit_modelopt_nvfp4_metal(
            out, sym, spec, &buffers, &scalars,
        );
    }

    let _ = writeln!(
        out,
        "\n// Composable TiledGemm IR (simdgroup_matrix) | A: {} | B: {} | C: {} | Apple Silicon MSL 3.1",
        spec.act_enc, spec.weight_enc, spec.out_enc
    );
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

    let mut sig_parts = Vec::with_capacity(buffers.len() + 5);
    for (idx, &(bname, enc, ro)) in buffers.iter().enumerate() {
        let const_q = if ro { "const " } else { "" };
        let mty = enc.metal_storage_type();
        sig_parts.push(format!("device {const_q}{mty}* {bname} [[buffer({idx})]]"));
    }
    let param_buf_idx = buffers.len();
    sig_parts.push(format!(
        "constant {sym}_params& p [[buffer({param_buf_idx})]]"
    ));
    sig_parts.push("uint3 tgid [[threadgroup_position_in_grid]]".to_owned());
    sig_parts.push("uint tid [[thread_index_in_threadgroup]]".to_owned());
    sig_parts.push("uint sg [[simdgroup_index_in_threadgroup]]".to_owned());
    sig_parts.push("uint lane [[thread_index_in_simdgroup]]".to_owned());

    // Cap threadgroup tile to stay well inside Metal's 32 KiB threadgroup memory limit.
    let bm = sched.tile_m.clamp(16, 64).next_multiple_of(8);
    let bn = sched.tile_n.clamp(16, 64).next_multiple_of(8);
    let bk = sched.tile_k.clamp(16, 32).next_multiple_of(8);
    let threads = sched.block_threads.max(32);
    let num_sgs = (threads / 32).max(1);
    let m_tiles = (bm / 8).max(1);
    let n_tiles = (bn / 8).max(1);
    let (sm_sgs, sn_sgs) = pick_sg_grid(m_tiles, n_tiles, num_sgs);
    let active_sgs = sm_sgs * sn_sgs;
    let sg_m = bm / sm_sgs;
    let sg_n = bn / sn_sgs;
    let m_iters = sg_m / 8;
    let n_iters = sg_n / 8;
    let k_iters = bk / 8;

    let (a_name, b_name, c_name, m_name, n_name, k_name) = if spec.interleaved_scales {
        ("x_q", "w_q", "out", "p.m", "p.n", "p.k")
    } else {
        ("a", "b", "c", "p.M", "p.N", "p.K")
    };
    let act_codec = spec.act_codec().expect("validated act codec");
    let weight_codec = spec.weight_codec().expect("validated weight codec");
    let out_codec = spec.out_codec().expect("validated out codec");
    let has_outer = !spec.interleaved_scales && weight_codec.has_outer_scale();

    let raw_a = if spec.trans_a {
        format!("{a_name}[size_t(gk) * size_t({m_name}) + size_t(gm)]")
    } else {
        format!("{a_name}[size_t(gm) * size_t({k_name}) + size_t(gk)]")
    };
    let dec_a = act_codec.metal_decode_scalar(&raw_a);

    let dec_b_stmt = match spec.weight_enc {
        QuantEncoding::Nvfp4 => format!(
            "            uchar pb = {b_name}[size_t(gn) * (size_t({k_name}) >> 1) + size_t(gk >> 1)];\n\
                 uchar nib = ((gk & 1u) == 0u) ? (pb & 0xfu) : (pb >> 4);\n\
                 float sc = e4m3_to_f32(b_scales[size_t(gn) * (size_t({k_name}) >> 4) + size_t(gk >> 4)]);\n\
                 fv = e2m1_decode(nib) * sc;"
        ),
        QuantEncoding::Mxfp8 => format!(
            "            float raw = e4m3_to_f32({b_name}[size_t(gn) * size_t({k_name}) + size_t(gk)]);\n\
                 float sc = ue8m0_to_f32(b_scales[size_t(gn) * (size_t({k_name}) >> 5) + size_t(gk >> 5)]);\n\
                 fv = raw * sc;"
        ),
        _ => {
            let raw_b = if spec.trans_b {
                format!("{b_name}[size_t(gn) * size_t({k_name}) + size_t(gk)]")
            } else {
                format!("{b_name}[size_t(gk) * size_t({n_name}) + size_t(gn)]")
            };
            format!(
                "            fv = {};",
                weight_codec.metal_decode_scalar(&raw_b)
            )
        }
    };

    let mut acc_map = BTreeMap::new();
    acc_map.insert("acc", "val");
    if has_outer {
        acc_map.insert("outer_scale", "outer_val");
    }
    let ep_expr = if let Some(ref expr) = spec.epilogue {
        emit_metal_epilogue_expr(expr, &acc_map, &buf_encs, &scalars, "gr", "0u", "gc")
    } else if has_outer {
        "(val * outer_val)".to_owned()
    } else {
        "val".to_owned()
    };

    let grid_x = (spec.n as u32).div_ceil(bn).max(1);
    let grid_y = (spec.m as u32).div_ceil(bm).max(1);

    let _ = writeln!(
        out,
        "kernel void {sym}(\n    {}\n) {{\n\
             constexpr uint kBm = {bm}u, kBn = {bn}u, kBk = {bk}u;\n\
             constexpr uint kThreads = {threads}u;\n\
             constexpr uint kSmSgs = {sm_sgs}u, kSnSgs = {sn_sgs}u, kActiveSgs = {active_sgs}u;\n\
             constexpr uint kSgM = {sg_m}u, kSgN = {sg_n}u;\n\
             constexpr uint kMIters = {m_iters}u, kNIters = {n_iters}u, kKIters = {k_iters}u;\n\
             constexpr uint kAsStride = kBk + 4u;\n\
             constexpr uint kBsStride = kBn + 4u;\n\
             threadgroup float As[kBm * kAsStride];\n\
             threadgroup float Bs[kBk * kBsStride];\n\
             uint tile_n0 = tgid.x * kBn;\n\
             uint tile_m0 = tgid.y * kBm;\n\
             uint sm = sg / kSnSgs;\n\
             uint sn = sg % kSnSgs;\n\
             bool sg_active = sg < kActiveSgs;\n\
             simdgroup_float8x8 acc[kMIters][kNIters];\n\
             for (uint mi = 0; mi < kMIters; ++mi) {{\n\
                 for (uint ni = 0; ni < kNIters; ++ni) {{\n\
                     acc[mi][ni] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n\
                 }}\n\
             }}\n\
             for (uint k0 = 0; k0 < {k_name}; k0 += kBk) {{\n\
                 for (uint idx = tid; idx < kBm * kBk; idx += kThreads) {{\n\
                     uint r = idx / kBk;\n\
                     uint c = idx % kBk;\n\
                     uint gm = tile_m0 + r;\n\
                     uint gk = k0 + c;\n\
                     As[r * kAsStride + c] = (gm < {m_name} && gk < {k_name}) ? ({dec_a}) : 0.0f;\n\
                 }}\n\
                 for (uint idx = tid; idx < kBk * kBn; idx += kThreads) {{\n\
                     uint kk = idx / kBn;\n\
                     uint nn = idx % kBn;\n\
                     uint gn = tile_n0 + nn;\n\
                     uint gk = k0 + kk;\n\
                     float fv = 0.0f;\n\
                     if (gn < {n_name} && gk < {k_name}) {{\n\
         {dec_b_stmt}\n\
                     }}\n\
                     Bs[kk * kBsStride + nn] = fv;\n\
                 }}\n\
                 threadgroup_barrier(mem_flags::mem_threadgroup);\n\
                 if (sg_active) {{\n\
                     for (uint kk = 0; kk < kKIters; ++kk) {{\n\
                         simdgroup_float8x8 a_frag[kMIters];\n\
                         for (uint mi = 0; mi < kMIters; ++mi) {{\n\
                             simdgroup_load(a_frag[mi], As + (sm * kSgM + mi * 8u) * kAsStride + kk * 8u, kAsStride);\n\
                         }}\n\
                         for (uint ni = 0; ni < kNIters; ++ni) {{\n\
                             simdgroup_float8x8 b_frag;\n\
                             simdgroup_load(b_frag, Bs + (kk * 8u) * kBsStride + (sn * kSgN + ni * 8u), kBsStride);\n\
                             for (uint mi = 0; mi < kMIters; ++mi) {{\n\
                                 simdgroup_multiply_accumulate(acc[mi][ni], a_frag[mi], b_frag, acc[mi][ni]);\n\
                             }}\n\
                         }}\n\
                     }}\n\
                 }}\n\
                 threadgroup_barrier(mem_flags::mem_threadgroup);\n\
             }}",
        sig_parts.join(",\n    ")
    );

    // Stage 8x8 simdgroup outputs through per-simdgroup threadgroup scratch so any arbitrary
    // TileExpr epilogue + out_enc + bounds check executes cleanly with zero out-of-bounds writes.
    let _ = writeln!(
        out,
        "    threadgroup float Cs[kActiveSgs * 64u];\n\
             if (sg_active) {{\n\
                 threadgroup float* c_sg = Cs + sg * 64u;\n\
                 for (uint mi = 0; mi < kMIters; ++mi) {{\n\
                     for (uint ni = 0; ni < kNIters; ++ni) {{\n\
                         simdgroup_store(acc[mi][ni], c_sg, 8u);\n\
                         simdgroup_barrier(mem_flags::mem_threadgroup);\n\
                         for (uint e = lane; e < 64u; e += 32u) {{\n\
                             uint gr = tile_m0 + sm * kSgM + mi * 8u + (e >> 3);\n\
                             uint gc = tile_n0 + sn * kSgN + ni * 8u + (e & 7u);\n\
                             if (gr < {m_name} && gc < {n_name}) {{\n\
                                 float val = c_sg[e];"
    );
    if has_outer {
        let _ = writeln!(
            out,
            "                        float outer_val = b_outer[gc];"
        );
    }
    let _ = writeln!(out, "                        float res = {ep_expr};");
    if spec.accumulate {
        let existing = out_codec.metal_decode_scalar(&format!(
            "{c_name}[size_t(gr) * size_t({n_name}) + size_t(gc)]"
        ));
        let _ = writeln!(out, "                        res += {existing};");
    }
    let encoded = out_codec.metal_encode_scalar("res");
    let _ = writeln!(
        out,
        "                        {c_name}[size_t(gr) * size_t({n_name}) + size_t(gc)] = {encoded};\n\
                             }}\n\
                         }}\n\
                         simdgroup_barrier(mem_flags::mem_threadgroup);\n\
                     }}\n\
                 }}\n\
             }}\n\
         }}"
    );

    [grid_x, grid_y, 1]
}
