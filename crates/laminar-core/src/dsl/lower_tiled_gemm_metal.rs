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

    if spec.is_strided_io() {
        return emit_strided_io_gemm_metal(out, sym, spec, &buffers, &scalars);
    }

    if spec.is_u32_bf16() {
        return emit_u32_bf16_gemm_metal(out, sym, spec, &buffers, &scalars);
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

/// Emits dense BF16 `u32_dims` Metal kernels (`laminar_gemm_bf16` and `laminar_gemm_bf16_small_n`).
#[expect(
    clippy::too_many_lines,
    reason = "Emits exact MSL 3.1 dense BF16 tiled GEMM and small-N K-reduction kernels."
)]
fn emit_u32_bf16_gemm_metal(
    out: &mut String,
    sym: &str,
    spec: &TiledGemmSpec,
    buffers: &[(&str, QuantEncoding, bool)],
    scalars: &[(&str, QuantEncoding)],
) -> [u32; 3] {
    let _ = writeln!(out, "\nstruct {sym}_params {{");
    for &(sname, enc) in scalars {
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
    let sig = sig_parts.join(",\n    ");

    if spec.bm <= 4 && spec.bn <= 8 {
        let _ = writeln!(
            out,
            "// Composable TiledGemm IR (dense BF16 small-N K-reduction, BM=2, BN=4, 8 SGs)\n\
             kernel void {sym}(\n\
                 {sig}\n\
             ) {{\n\
                 uint n0 = tgid.x * 4u;\n\
                 uint m0 = tgid.y * 2u;\n\
                 if (n0 >= p.n || m0 >= p.m) return;\n\
                 float acc[8] = {{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f}};\n\
                 uint mr0 = min(m0 + 0u, p.m - 1u);\n\
                 uint mr1 = min(m0 + 1u, p.m - 1u);\n\
                 device const bfloat* x0 = x + ulong(mr0) * ulong(p.k);\n\
                 device const bfloat* x1 = x + ulong(mr1) * ulong(p.k);\n\
                 device const bfloat* w0 = w + ulong(min(n0 + 0u, p.n - 1u)) * ulong(p.k);\n\
                 device const bfloat* w1 = w + ulong(min(n0 + 1u, p.n - 1u)) * ulong(p.k);\n\
                 device const bfloat* w2 = w + ulong(min(n0 + 2u, p.n - 1u)) * ulong(p.k);\n\
                 device const bfloat* w3 = w + ulong(min(n0 + 3u, p.n - 1u)) * ulong(p.k);\n\
                 if ((p.k & 3u) == 0u) {{\n\
                     uint n4 = p.k >> 2u;\n\
                     device const bfloat4* x0_4 = (device const bfloat4*)x0;\n\
                     device const bfloat4* x1_4 = (device const bfloat4*)x1;\n\
                     device const bfloat4* w0_4 = (device const bfloat4*)w0;\n\
                     device const bfloat4* w1_4 = (device const bfloat4*)w1;\n\
                     device const bfloat4* w2_4 = (device const bfloat4*)w2;\n\
                     device const bfloat4* w3_4 = (device const bfloat4*)w3;\n\
                     for (uint i = tid; i < n4; i += 256u) {{\n\
                         float4 a0 = float4(x0_4[i]);\n\
                         float4 a1 = float4(x1_4[i]);\n\
                         float4 b0 = float4(w0_4[i]);\n\
                         float4 b1 = float4(w1_4[i]);\n\
                         float4 b2 = float4(w2_4[i]);\n\
                         float4 b3 = float4(w3_4[i]);\n\
                         acc[0] += dot(a0, b0); acc[1] += dot(a0, b1); acc[2] += dot(a0, b2); acc[3] += dot(a0, b3);\n\
                         acc[4] += dot(a1, b0); acc[5] += dot(a1, b1); acc[6] += dot(a1, b2); acc[7] += dot(a1, b3);\n\
                     }}\n\
                 }} else {{\n\
                     for (uint c = tid; c < p.k; c += 256u) {{\n\
                         float a0 = float(x0[c]);\n\
                         float a1 = float(x1[c]);\n\
                         float b0 = float(w0[c]), b1 = float(w1[c]), b2 = float(w2[c]), b3 = float(w3[c]);\n\
                         acc[0] = fma(a0, b0, acc[0]); acc[1] = fma(a0, b1, acc[1]); acc[2] = fma(a0, b2, acc[2]); acc[3] = fma(a0, b3, acc[3]);\n\
                         acc[4] = fma(a1, b0, acc[4]); acc[5] = fma(a1, b1, acc[5]); acc[6] = fma(a1, b2, acc[6]); acc[7] = fma(a1, b3, acc[7]);\n\
                     }}\n\
                 }}\n\
                 threadgroup float s_red[8][8];\n\
                 for (uint j = 0u; j < 8u; ++j) {{\n\
                     float v = simd_sum(acc[j]);\n\
                     if (lane == 0u) s_red[sg][j] = v;\n\
                 }}\n\
                 threadgroup_barrier(mem_flags::mem_threadgroup);\n\
                 if (tid < 8u) {{\n\
                     uint mi = tid >> 2u;\n\
                     uint ni = tid & 3u;\n\
                     float tot = 0.0f;\n\
                     for (uint wi = 0u; wi < 8u; ++wi) tot += s_red[wi][tid];\n\
                     if (m0 + mi < p.m && n0 + ni < p.n) {{\n\
                         y[ulong(m0 + mi) * ulong(p.n) + ulong(n0 + ni)] = bfloat(tot);\n\
                     }}\n\
                 }}\n\
             }}"
        );
        return [
            u32::try_from(spec.n.div_ceil(4)).unwrap_or(1).max(1),
            u32::try_from(spec.m.div_ceil(2)).unwrap_or(1).max(1),
            1,
        ];
    }

    let _ = writeln!(
        out,
        "// Composable TiledGemm IR (dense BF16 M=1 GEMV + simdgroup_half8x8 tiled GEMM)\n\
         kernel void {sym}(\n\
             {sig}\n\
         ) {{\n\
             if (p.m == 1u) {{\n\
                 uint row = tgid.x * 4u + sg;\n\
                 if (row >= p.n) return;\n\
                 device const bfloat* wr = w + ulong(row) * ulong(p.k);\n\
                 float acc = 0.0f;\n\
                 if ((p.k & 3u) == 0u) {{\n\
                     uint n4 = p.k >> 2u;\n\
                     device const bfloat4* w4 = (device const bfloat4*)wr;\n\
                     device const bfloat4* x4 = (device const bfloat4*)x;\n\
                     for (uint i = lane; i < n4; i += 32u) acc += dot(float4(w4[i]), float4(x4[i]));\n\
                 }} else {{\n\
                     for (uint c = lane; c < p.k; c += 32u) acc = fma(float(wr[c]), float(x[c]), acc);\n\
                 }}\n\
                 acc = simd_sum(acc);\n\
                 if (lane == 0u) y[row] = bfloat(acc);\n\
                 return;\n\
             }}\n\
             if (p.m <= 16u && p.n <= 512u && p.k >= 1024u) {{\n\
                 uint col = tgid.x;\n\
                 uint row = tgid.y;\n\
                 if (col >= p.n || row >= p.m) return;\n\
                 device const bfloat* xr = x + ulong(row) * ulong(p.k);\n\
                 device const bfloat* wr = w + ulong(col) * ulong(p.k);\n\
                 float acc = 0.0f;\n\
                 if ((p.k & 3u) == 0u) {{\n\
                     uint n4 = p.k >> 2u;\n\
                     device const bfloat4* x4 = (device const bfloat4*)xr;\n\
                     device const bfloat4* w4 = (device const bfloat4*)wr;\n\
                     for (uint i = tid; i < n4; i += 128u) acc += dot(float4(x4[i]), float4(w4[i]));\n\
                 }} else {{\n\
                     for (uint c = tid; c < p.k; c += 128u) acc = fma(float(xr[c]), float(wr[c]), acc);\n\
                 }}\n\
                 acc = simd_sum(acc);\n\
                 threadgroup float s_sg[4];\n\
                 if (lane == 0u) s_sg[sg] = acc;\n\
                 threadgroup_barrier(mem_flags::mem_threadgroup);\n\
                 if (tid == 0u) {{\n\
                     y[ulong(row) * ulong(p.n) + ulong(col)] = bfloat(s_sg[0] + s_sg[1] + s_sg[2] + s_sg[3]);\n\
                 }}\n\
                 return;\n\
             }}\n\
             uint n0 = tgid.x * 32u;\n\
             uint m0 = tgid.y * 16u;\n\
             threadgroup half s_x[16 * 64];\n\
             threadgroup half s_w[32 * 64];\n\
             uint sg_m = sg >> 1u;\n\
             uint sg_n = sg & 1u;\n\
             simdgroup_float8x8 acc0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n\
             simdgroup_float8x8 acc1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n\
             uint xm_l = tid >> 3u;\n\
             uint xk_l = (tid & 7u) * 8u;\n\
             uint xm_g = m0 + xm_l;\n\
             uint w_row_l = tid >> 2u;\n\
             uint w_k_l = (tid & 3u) * 16u;\n\
             uint w_row_g = n0 + w_row_l;\n\
             for (uint k0 = 0u; k0 < p.k; k0 += 64u) {{\n\
                 threadgroup half4* sx4 = (threadgroup half4*)(&s_x[xm_l * 64u + xk_l]);\n\
                 if (xm_g < p.m && k0 + xk_l + 7u < p.k) {{\n\
                     device const bfloat4* xp4 = (device const bfloat4*)(x + ulong(xm_g) * ulong(p.k) + ulong(k0 + xk_l));\n\
                     sx4[0] = half4(xp4[0]);\n\
                     sx4[1] = half4(xp4[1]);\n\
                 }} else {{\n\
                     for (uint j = 0u; j < 8u; ++j) {{\n\
                         s_x[xm_l * 64u + xk_l + j] = (xm_g < p.m && k0 + xk_l + j < p.k)\n\
                             ? half(float(x[ulong(xm_g) * ulong(p.k) + ulong(k0 + xk_l + j)])) : half(0.0h);\n\
                     }}\n\
                 }}\n\
                 threadgroup half4* sw4 = (threadgroup half4*)(&s_w[w_row_l * 64u + w_k_l]);\n\
                 if (w_row_g < p.n && k0 + w_k_l + 15u < p.k) {{\n\
                     device const bfloat4* wp4 = (device const bfloat4*)(w + ulong(w_row_g) * ulong(p.k) + ulong(k0 + w_k_l));\n\
                     sw4[0] = half4(wp4[0]);\n\
                     sw4[1] = half4(wp4[1]);\n\
                     sw4[2] = half4(wp4[2]);\n\
                     sw4[3] = half4(wp4[3]);\n\
                 }} else {{\n\
                     for (uint j = 0u; j < 16u; ++j) {{\n\
                         s_w[w_row_l * 64u + w_k_l + j] = (w_row_g < p.n && k0 + w_k_l + j < p.k)\n\
                             ? half(float(w[ulong(w_row_g) * ulong(p.k) + ulong(k0 + w_k_l + j)])) : half(0.0h);\n\
                     }}\n\
                 }}\n\
                 threadgroup_barrier(mem_flags::mem_threadgroup);\n\
                 for (uint kk = 0u; kk < 64u; kk += 8u) {{\n\
                     simdgroup_half8x8 a_mat, b0_mat, b1_mat;\n\
                     simdgroup_load(a_mat,  s_x + (sg_m * 8u) * 64u + kk, 64u);\n\
                     simdgroup_load(b0_mat, s_w + (sg_n * 16u) * 64u + kk, 64u, ulong2(0, 0), true);\n\
                     simdgroup_load(b1_mat, s_w + (sg_n * 16u + 8u) * 64u + kk, 64u, ulong2(0, 0), true);\n\
                     simdgroup_multiply_accumulate(acc0, a_mat, b0_mat, acc0);\n\
                     simdgroup_multiply_accumulate(acc1, a_mat, b1_mat, acc1);\n\
                 }}\n\
                 threadgroup_barrier(mem_flags::mem_threadgroup);\n\
             }}\n\
             threadgroup float* s_out = (threadgroup float*)s_w;\n\
             simdgroup_store(acc0, s_out + (sg_m * 8u) * 32u + sg_n * 16u, 32u);\n\
             simdgroup_store(acc1, s_out + (sg_m * 8u) * 32u + sg_n * 16u + 8u, 32u);\n\
             threadgroup_barrier(mem_flags::mem_threadgroup);\n\
             for (uint idx = tid; idx < 16u * 32u; idx += 128u) {{\n\
                 uint lm = idx >> 5u;\n\
                 uint ln = idx & 31u;\n\
                 uint gm = m0 + lm;\n\
                 uint gn = n0 + ln;\n\
                 if (gm < p.m && gn < p.n) {{\n\
                     y[ulong(gm) * ulong(p.n) + ulong(gn)] = bfloat(s_out[idx]);\n\
                 }}\n\
             }}\n\
         }}"
    );
    [
        u32::try_from(spec.n.div_ceil(32)).unwrap_or(1).max(1),
        u32::try_from(spec.m.div_ceil(16)).unwrap_or(1).max(1),
        1,
    ]
}

/// Emits strided-slice `BF16` / `MXFP8` / `INT8` multi-row GEMV (`bm <= 8`) and 32x32x32
/// `simdgroup_float8x8` tiled GEMM (`bm == 32`) Metal kernels.
#[expect(
    clippy::too_many_lines,
    reason = "Emits exact Metal multi-row GEMV and 32x32x32 simdgroup_float8x8 GEMM across bf16/mxfp8/int8."
)]
fn emit_strided_io_gemm_metal(
    out: &mut String,
    sym: &str,
    spec: &TiledGemmSpec,
    buffers: &[(&str, QuantEncoding, bool)],
    scalars: &[(&str, QuantEncoding)],
) -> [u32; 3] {
    let _ = writeln!(out, "\nstruct {sym}_params {{");
    for &(sname, enc) in scalars {
        let mty = match enc {
            QuantEncoding::I32 => "int",
            QuantEncoding::U32 => "uint",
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
    sig_parts.push(format!(
        "constant {sym}_params& p [[buffer({})]]",
        buffers.len()
    ));
    sig_parts.push("uint3 tgid [[threadgroup_position_in_grid]]".to_owned());
    sig_parts.push("uint tid [[thread_index_in_threadgroup]]".to_owned());
    sig_parts.push("uint sg [[simdgroup_index_in_threadgroup]]".to_owned());
    sig_parts.push("uint lane [[thread_index_in_simdgroup]]".to_owned());
    let sig = sig_parts.join(",\n    ");

    if spec.bm <= 8 {
        let out_f32 = spec.out_enc == QuantEncoding::F32;
        let cast_y = |expr: &str| {
            if out_f32 {
                expr.to_owned()
            } else {
                format!("bfloat({expr})")
            }
        };
        let row_setup = if spec.bm >= 8 {
            "    uint row0 = tgid.y * 8u;\n\
                 if (row0 >= p.m || out_n >= p.n) return;\n\
                 uint rows = min(8u, p.m - row0);"
        } else {
            "    uint row0 = 0u;\n\
                 if (out_n >= p.n || p.m == 0u) return;\n\
                 uint rows = min(8u, p.m);"
        };
        let y_acc = cast_y("acc");
        let y_s = cast_y("s");
        let y_a0 = cast_y("a0");
        let y_a1 = cast_y("a1");
        let y_a2 = cast_y("a2");
        let y_a3 = cast_y("a3");
        let body = match spec.weight_enc {
            QuantEncoding::Bf16 => format!(
                "    device const bfloat* wr = w + ulong(out_n) * ulong(p.k);\n\
                     uint k_vec = p.k & ~255u;\n\
                     if (rows == 1u) {{\n\
                         device const bfloat* xr = x + ulong(row0) * ulong(p.x_stride) + p.x_col_offset;\n\
                         float acc = 0.0f;\n\
                         for (uint idx = lane * 8u; idx < k_vec; idx += 256u) {{\n\
                             bfloat4 x0 = *(device const bfloat4*)(xr + idx);\n\
                             bfloat4 x1 = *(device const bfloat4*)(xr + idx + 4u);\n\
                             bfloat4 w0 = *(device const bfloat4*)(wr + idx);\n\
                             bfloat4 w1 = *(device const bfloat4*)(wr + idx + 4u);\n\
                             acc += dot(float4(x0), float4(w0)) + dot(float4(x1), float4(w1));\n\
                         }}\n\
                         for (uint c = k_vec + lane; c < p.k; c += 32u) acc = fma(float(xr[c]), float(wr[c]), acc);\n\
                         acc = simd_sum(acc);\n\
                         if (lane == 0u) y[ulong(row0) * ulong(p.y_stride) + p.y_col_offset + out_n] = {y_acc};\n\
                         return;\n\
                     }}\n\
                     float acc[8];\n\
                     for (uint r = 0u; r < rows; ++r) acc[r] = 0.0f;\n\
                     for (uint idx = lane * 8u; idx < k_vec; idx += 256u) {{\n\
                         float4 fw0 = float4(*(device const bfloat4*)(wr + idx));\n\
                         float4 fw1 = float4(*(device const bfloat4*)(wr + idx + 4u));\n\
                         for (uint r = 0u; r < rows; ++r) {{\n\
                             device const bfloat* xr = x + ulong(row0 + r) * ulong(p.x_stride) + p.x_col_offset;\n\
                             acc[r] += dot(float4(*(device const bfloat4*)(xr + idx)), fw0) + dot(float4(*(device const bfloat4*)(xr + idx + 4u)), fw1);\n\
                         }}\n\
                     }}\n\
                     for (uint c = k_vec + lane; c < p.k; c += 32u) {{\n\
                         float fw = float(wr[c]);\n\
                         for (uint r = 0u; r < rows; ++r) {{\n\
                             device const bfloat* xr = x + ulong(row0 + r) * ulong(p.x_stride) + p.x_col_offset;\n\
                             acc[r] = fma(float(xr[c]), fw, acc[r]);\n\
                         }}\n\
                     }}\n\
                     for (uint r = 0u; r < rows; ++r) {{\n\
                         float s = simd_sum(acc[r]);\n\
                         if (lane == 0u) y[ulong(row0 + r) * ulong(p.y_stride) + p.y_col_offset + out_n] = {y_s};\n\
                     }}"
            ),
            QuantEncoding::Mxfp8 => format!(
                "    uint n_blocks = p.k >> 5u;\n\
                     device const uchar* qr = w_q + ulong(out_n) * ulong(p.k);\n\
                     device const uchar* sr = w_s + ulong(out_n) * ulong(n_blocks);\n\
                     uint lane_blk = lane >> 3u;\n\
                     uint lane_off = (lane & 7u) * 4u;\n\
                     if (rows == 1u) {{\n\
                         device const bfloat* xr = x + ulong(row0) * ulong(p.x_stride) + p.x_col_offset;\n\
                         float acc = 0.0f;\n\
                         uint b0 = 0u;\n\
                         for (; b0 + 4u <= n_blocks; b0 += 4u) {{\n\
                             uint b = b0 + lane_blk;\n\
                             float sc = as_type<float>(uint(sr[b]) << 23u);\n\
                             uint elem = b * 32u + lane_off;\n\
                             uchar4 qv = *(device const uchar4*)(qr + elem);\n\
                             bfloat4 xv = *(device const bfloat4*)(xr + elem);\n\
                             float sub = fma(::e4m3_to_f32(qv.x), float(xv.x), fma(::e4m3_to_f32(qv.y), float(xv.y), fma(::e4m3_to_f32(qv.z), float(xv.z), ::e4m3_to_f32(qv.w) * float(xv.w))));\n\
                             acc = fma(sub, sc, acc);\n\
                         }}\n\
                         for (uint b = b0; b < n_blocks; ++b) {{\n\
                             float sc = as_type<float>(uint(sr[b]) << 23u);\n\
                             uint elem = b * 32u + lane;\n\
                             acc = fma(::e4m3_to_f32(qr[elem]) * float(xr[elem]), sc, acc);\n\
                         }}\n\
                         acc = simd_sum(acc);\n\
                         if (lane == 0u) y[ulong(row0) * ulong(p.y_stride) + p.y_col_offset + out_n] = {y_acc};\n\
                         return;\n\
                     }}\n\
                     float acc[8];\n\
                     for (uint r = 0u; r < rows; ++r) acc[r] = 0.0f;\n\
                     uint b0 = 0u;\n\
                     for (; b0 + 4u <= n_blocks; b0 += 4u) {{\n\
                         uint b = b0 + lane_blk;\n\
                         float sc = as_type<float>(uint(sr[b]) << 23u);\n\
                         uint elem = b * 32u + lane_off;\n\
                         uchar4 qv = *(device const uchar4*)(qr + elem);\n\
                         float4 qf = float4(::e4m3_to_f32(qv.x), ::e4m3_to_f32(qv.y), ::e4m3_to_f32(qv.z), ::e4m3_to_f32(qv.w));\n\
                         for (uint r = 0u; r < rows; ++r) {{\n\
                             device const bfloat* xr = x + ulong(row0 + r) * ulong(p.x_stride) + p.x_col_offset;\n\
                             float4 xf = float4(*(device const bfloat4*)(xr + elem));\n\
                             acc[r] = fma(dot(qf, xf), sc, acc[r]);\n\
                         }}\n\
                     }}\n\
                     for (uint b = b0; b < n_blocks; ++b) {{\n\
                         float sc = as_type<float>(uint(sr[b]) << 23u);\n\
                         uint elem = b * 32u + lane;\n\
                         float qf = ::e4m3_to_f32(qr[elem]);\n\
                         for (uint r = 0u; r < rows; ++r) {{\n\
                             device const bfloat* xr = x + ulong(row0 + r) * ulong(p.x_stride) + p.x_col_offset;\n\
                             acc[r] = fma(qf * float(xr[elem]), sc, acc[r]);\n\
                         }}\n\
                     }}\n\
                     for (uint r = 0u; r < rows; ++r) {{\n\
                         float s = simd_sum(acc[r]);\n\
                         if (lane == 0u) y[ulong(row0 + r) * ulong(p.y_stride) + p.y_col_offset + out_n] = {y_s};\n\
                     }}"
            ),
            QuantEncoding::Int8 => format!(
                "    device const char* qr = w_q + ulong(out_n) * ulong(p.k);\n\
                     float row_scale = w_s[out_n];\n\
                     if (rows == 1u) {{\n\
                         device const bfloat* xr = x + ulong(row0) * ulong(p.x_stride) + p.x_col_offset;\n\
                         float acc = 0.0f;\n\
                         for (uint c = lane * 4u; c + 3u < p.k; c += 128u) {{\n\
                             char4 qv = *(device const char4*)(qr + c);\n\
                             bfloat4 xv = *(device const bfloat4*)(xr + c);\n\
                             acc += dot(float4(qv), float4(xv));\n\
                         }}\n\
                         for (uint t = (p.k & ~3u) + lane; t < p.k; t += 32u) acc = fma(float(qr[t]), float(xr[t]), acc);\n\
                         acc = simd_sum(acc) * row_scale;\n\
                         if (lane == 0u) y[ulong(row0) * ulong(p.y_stride) + p.y_col_offset + out_n] = {y_acc};\n\
                         return;\n\
                     }}\n\
                     if (rows == 4u) {{\n\
                         device const bfloat* xr0 = x + ulong(row0 + 0u) * ulong(p.x_stride) + p.x_col_offset;\n\
                         device const bfloat* xr1 = x + ulong(row0 + 1u) * ulong(p.x_stride) + p.x_col_offset;\n\
                         device const bfloat* xr2 = x + ulong(row0 + 2u) * ulong(p.x_stride) + p.x_col_offset;\n\
                         device const bfloat* xr3 = x + ulong(row0 + 3u) * ulong(p.x_stride) + p.x_col_offset;\n\
                         float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;\n\
                         for (uint c = lane * 4u; c + 3u < p.k; c += 128u) {{\n\
                             float4 qf = float4(*(device const char4*)(qr + c));\n\
                             a0 += dot(qf, float4(*(device const bfloat4*)(xr0 + c)));\n\
                             a1 += dot(qf, float4(*(device const bfloat4*)(xr1 + c)));\n\
                             a2 += dot(qf, float4(*(device const bfloat4*)(xr2 + c)));\n\
                             a3 += dot(qf, float4(*(device const bfloat4*)(xr3 + c)));\n\
                         }}\n\
                         a0 = simd_sum(a0) * row_scale; a1 = simd_sum(a1) * row_scale;\n\
                         a2 = simd_sum(a2) * row_scale; a3 = simd_sum(a3) * row_scale;\n\
                         if (lane == 0u) {{\n\
                             y[ulong(row0 + 0u) * ulong(p.y_stride) + p.y_col_offset + out_n] = {y_a0};\n\
                             y[ulong(row0 + 1u) * ulong(p.y_stride) + p.y_col_offset + out_n] = {y_a1};\n\
                             y[ulong(row0 + 2u) * ulong(p.y_stride) + p.y_col_offset + out_n] = {y_a2};\n\
                             y[ulong(row0 + 3u) * ulong(p.y_stride) + p.y_col_offset + out_n] = {y_a3};\n\
                         }}\n\
                         return;\n\
                     }}\n\
                     for (uint r = 0u; r < rows; ++r) {{\n\
                         device const bfloat* xr = x + ulong(row0 + r) * ulong(p.x_stride) + p.x_col_offset;\n\
                         float acc = 0.0f;\n\
                         for (uint c = lane * 4u; c + 3u < p.k; c += 128u) {{\n\
                             acc += dot(float4(*(device const char4*)(qr + c)), float4(*(device const bfloat4*)(xr + c)));\n\
                         }}\n\
                         for (uint t = (p.k & ~3u) + lane; t < p.k; t += 32u) acc = fma(float(qr[t]), float(xr[t]), acc);\n\
                         float s = simd_sum(acc) * row_scale;\n\
                         if (lane == 0u) y[ulong(row0 + r) * ulong(p.y_stride) + p.y_col_offset + out_n] = {y_s};\n\
                     }}"
            ),
            _ => unreachable!("guarded by is_strided_io"),
        };
        let _ = writeln!(
            out,
            "// Composable TiledGemm IR (strided-slice {} GEMV -> {})\n\
             kernel void {sym}(\n\
                 {sig}\n\
             ) {{\n\
                 uint out_n = tgid.x * 4u + sg;\n\
             {row_setup}\n\
             {body}\n\
             }}",
            spec.weight_enc, spec.out_enc
        );
        return [u32::try_from(spec.n.div_ceil(4)).unwrap_or(1).max(1), 1, 1];
    }

    // 32x32x32 Metal simdgroup_float8x8 tiled GEMM with strided slice I/O.
    let (scale_setup, blk_decl, b_load, store_expr) = match spec.weight_enc {
        QuantEncoding::Mxfp8 => (
            "    uint n_blocks = p.k >> 5u;\n",
            "        uint blk = k0 >> 5u;\n",
            "            if (gn < p.n && gk < p.k) {\n\
                             float sc = as_type<float>(uint(w_s[ulong(gn) * ulong(n_blocks) + blk]) << 23u);\n\
                             Bs[lk][ln] = ::e4m3_to_f32(w_q[ulong(gn) * ulong(p.k) + gk]) * sc;\n\
                         } else {\n\
                             Bs[lk][ln] = 0.0f;\n\
                         }",
            "bfloat(As[lm][ln])",
        ),
        QuantEncoding::Int8 => (
            "    threadgroup float Ns[32];\n\
                 if (tid < 32u) { uint gn = n0 + tid; Ns[tid] = (gn < p.n) ? w_s[gn] : 0.0f; }\n\
                 threadgroup_barrier(mem_flags::mem_threadgroup);\n",
            "",
            "            Bs[lk][ln] = (gn < p.n && gk < p.k) ? float(w_q[ulong(gn) * ulong(p.k) + gk]) : 0.0f;",
            "bfloat(As[lm][ln] * Ns[ln])",
        ),
        _ => (
            "",
            "",
            "            Bs[lk][ln] = (gn < p.n && gk < p.k) ? float(w[ulong(gn) * ulong(p.k) + gk]) : 0.0f;",
            "bfloat(As[lm][ln])",
        ),
    };
    let _ = writeln!(
        out,
        "// Composable TiledGemm IR (strided-slice 32x32x32 {} Metal simdgroup_float8x8 GEMM)\n\
         kernel void {sym}(\n\
             {sig}\n\
         ) {{\n\
             uint sg_id = sg;\n\
             uint m0 = tgid.y * 32u;\n\
             uint n0 = tgid.x * 32u;\n\
             threadgroup float As[32][36];\n\
             threadgroup float Bs[32][36];\n\
         {scale_setup}\
             simdgroup_float8x8 acc[2][2];\n\
             for (uint i = 0u; i < 2u; ++i) for (uint j = 0u; j < 2u; ++j) acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n\
             uint sg_m = (sg_id / 2u) * 16u;\n\
             uint sg_n = (sg_id % 2u) * 16u;\n\
             for (uint k0 = 0u; k0 < p.k; k0 += 32u) {{\n\
         {blk_decl}\
                 for (uint t = tid; t < 1024u; t += 128u) {{\n\
                     uint lm = t >> 5u;\n\
                     uint lk = t & 31u;\n\
                     uint gm = m0 + lm;\n\
                     uint gk = k0 + lk;\n\
                     As[lm][lk] = (gm < p.m && gk < p.k) ? float(x[ulong(gm) * ulong(p.x_stride) + p.x_col_offset + gk]) : 0.0f;\n\
                     uint ln = t >> 5u;\n\
                     uint gn = n0 + ln;\n\
         {b_load}\n\
                 }}\n\
                 threadgroup_barrier(mem_flags::mem_threadgroup);\n\
                 for (uint kk = 0u; kk < 32u; kk += 8u) {{\n\
                     simdgroup_float8x8 a0, a1, b0, b1;\n\
                     simdgroup_load(a0, &As[sg_m + 0u][kk], 36);\n\
                     simdgroup_load(a1, &As[sg_m + 8u][kk], 36);\n\
                     simdgroup_load(b0, &Bs[kk][sg_n + 0u], 36);\n\
                     simdgroup_load(b1, &Bs[kk][sg_n + 8u], 36);\n\
                     simdgroup_multiply_accumulate(acc[0][0], a0, b0, acc[0][0]);\n\
                     simdgroup_multiply_accumulate(acc[0][1], a0, b1, acc[0][1]);\n\
                     simdgroup_multiply_accumulate(acc[1][0], a1, b0, acc[1][0]);\n\
                     simdgroup_multiply_accumulate(acc[1][1], a1, b1, acc[1][1]);\n\
                 }}\n\
                 threadgroup_barrier(mem_flags::mem_threadgroup);\n\
             }}\n\
             simdgroup_store(acc[0][0], &As[sg_m + 0u][sg_n + 0u], 36);\n\
             simdgroup_store(acc[0][1], &As[sg_m + 0u][sg_n + 8u], 36);\n\
             simdgroup_store(acc[1][0], &As[sg_m + 8u][sg_n + 0u], 36);\n\
             simdgroup_store(acc[1][1], &As[sg_m + 8u][sg_n + 8u], 36);\n\
             threadgroup_barrier(mem_flags::mem_threadgroup);\n\
             for (uint t = tid; t < 1024u; t += 128u) {{\n\
                 uint lm = t >> 5u;\n\
                 uint ln = t & 31u;\n\
                 uint gm = m0 + lm;\n\
                 uint gn = n0 + ln;\n\
                 if (gm < p.m && gn < p.n) y[ulong(gm) * ulong(p.y_stride) + p.y_col_offset + gn] = {store_expr};\n\
             }}\n\
         }}",
        spec.weight_enc
    );
    [u32::try_from(spec.n.div_ceil(32)).unwrap_or(1).max(1), 1, 1]
}
