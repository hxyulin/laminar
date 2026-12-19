//! Apple Silicon Metal (MSL 3.1/4.0) lowering for [`crate::dsl::utility_ir::UtilitySpec`].

use std::fmt::Write as _;

use crate::dsl::{
    spec::QuantEncoding,
    tile_ir::TileParam,
    utility_ir::{UtilityOp, UtilitySpec},
};

/// Emits a [`UtilitySpec`] as a Metal compute kernel into `out`.
///
/// Returns the default threadgroup dispatch grid `[gx, gy, gz]`.
#[expect(
    clippy::too_many_lines,
    reason = "Emits exact Metal kernels for EmbedQuant, Argmax, QuantActNvfp4, and QuantActFp8E4m3."
)]
pub fn emit_utility_desc_metal(out: &mut String, sym: &str, spec: &UtilitySpec) -> [u32; 3] {
    let full_params = spec.full_cuda_params();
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

    let _ = writeln!(out, "\nstruct {sym}_params {{");
    for &(sname, enc) in &scalars {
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
    let param_buf_idx = buffers.len();
    sig_parts.push(format!(
        "constant {sym}_params& p [[buffer({param_buf_idx})]]"
    ));
    sig_parts.push("uint3 tgid [[threadgroup_position_in_grid]]".to_owned());
    sig_parts.push("uint tid [[thread_index_in_threadgroup]]".to_owned());
    sig_parts.push("uint sg [[simdgroup_index_in_threadgroup]]".to_owned());
    sig_parts.push("uint lane [[thread_index_in_simdgroup]]".to_owned());
    let sig = sig_parts.join(",\n    ");

    match spec.op {
        UtilityOp::EmbedQuant => {
            let _ = writeln!(
                out,
                "// Composable Utility IR (NVFP4 embedding lookup with optional weightless RMSNorm)\n\
                 kernel void {sym}(\n\
                     {sig}\n\
                 ) {{\n\
                     uint row = tgid.x;\n\
                     if (row >= p.n_toks) return;\n\
                     ulong tok = ulong(token_ids[row]);\n\
                     uint half_h = p.hidden >> 1u;\n\
                     uint n_blk = p.hidden >> 4u;\n\
                     device const uchar* w_row = w_u8 + tok * ulong(half_h);\n\
                     device const uchar* s_row = sc_u8 + tok * ulong(n_blk);\n\
                     device bfloat* y_row = y + ulong(row) * ulong(p.hidden);\n\
                     threadgroup float s_sg[8];\n\
                     float ss = 0.0f;\n\
                     for (uint c = tid * 2u; c < p.hidden; c += 512u) {{\n\
                         uchar b = w_row[c >> 1u];\n\
                         float sc = ::e4m3_to_f32(s_row[c >> 4u]) * p.gs2;\n\
                         float v0 = laminar_metal::E2M1_LUT[b & 0xFu] * sc;\n\
                         float v1 = laminar_metal::E2M1_LUT[(b >> 4u) & 0xFu] * sc;\n\
                         y_row[c] = bfloat(v0);\n\
                         y_row[c + 1u] = bfloat(v1);\n\
                         ss = fma(v0, v0, ss);\n\
                         ss = fma(v1, v1, ss);\n\
                     }}\n\
                     if (p.apply_norm != 0u) {{\n\
                         ss = simd_sum(ss);\n\
                         if ((tid & 31u) == 0u) s_sg[tid >> 5u] = ss;\n\
                         threadgroup_barrier(mem_flags::mem_threadgroup);\n\
                         if (tid == 0u) {{\n\
                             float tot = 0.0f;\n\
                             for (uint i = 0u; i < 8u; ++i) tot += s_sg[i];\n\
                             s_sg[0] = rsqrt(tot / float(p.hidden) + p.eps);\n\
                         }}\n\
                         threadgroup_barrier(mem_flags::mem_threadgroup);\n\
                         float inv = s_sg[0];\n\
                         for (uint c = tid; c < p.hidden; c += 256u) {{\n\
                             y_row[c] = bfloat(float(y_row[c]) * inv);\n\
                         }}\n\
                     }}\n\
                 }}"
            );
            [1, 1, 1]
        }
        UtilityOp::Argmax => {
            let _ = writeln!(
                out,
                "// Composable Utility IR (vectorized float4 GPU greedy argmax)\n\
                 kernel void {sym}(\n\
                     {sig}\n\
                 ) {{\n\
                     uint row = tgid.x;\n\
                     if (row >= p.n_rows) return;\n\
                     device const float* lr = logits + ulong(row) * ulong(p.vocab);\n\
                     float best_v = -3.402823466e38f;\n\
                     uint best_i = 0u;\n\
                     uint n4 = p.vocab >> 2u;\n\
                     device const float4* lr4 = (device const float4*)lr;\n\
                     for (uint i = tid; i < n4; i += 256u) {{\n\
                         float4 v = lr4[i];\n\
                         uint b = i * 4u;\n\
                         if (v.x > best_v || (v.x == best_v && b + 0u < best_i)) {{ best_v = v.x; best_i = b + 0u; }}\n\
                         if (v.y > best_v || (v.y == best_v && b + 1u < best_i)) {{ best_v = v.y; best_i = b + 1u; }}\n\
                         if (v.z > best_v || (v.z == best_v && b + 2u < best_i)) {{ best_v = v.z; best_i = b + 2u; }}\n\
                         if (v.w > best_v || (v.w == best_v && b + 3u < best_i)) {{ best_v = v.w; best_i = b + 3u; }}\n\
                     }}\n\
                     for (uint i = n4 * 4u + tid; i < p.vocab; i += 256u) {{\n\
                         float v = lr[i];\n\
                         if (v > best_v || (v == best_v && i < best_i)) {{ best_v = v; best_i = i; }}\n\
                     }}\n\
                     threadgroup float s_v[256];\n\
                     threadgroup uint s_i[256];\n\
                     s_v[tid] = best_v;\n\
                     s_i[tid] = best_i;\n\
                     threadgroup_barrier(mem_flags::mem_threadgroup);\n\
                     for (uint stride = 128u; stride > 0u; stride >>= 1u) {{\n\
                         if (tid < stride) {{\n\
                             float ov = s_v[tid + stride];\n\
                             uint oi = s_i[tid + stride];\n\
                             if (ov > s_v[tid] || (ov == s_v[tid] && oi < s_i[tid])) {{\n\
                                 s_v[tid] = ov;\n\
                                 s_i[tid] = oi;\n\
                             }}\n\
                         }}\n\
                         threadgroup_barrier(mem_flags::mem_threadgroup);\n\
                     }}\n\
                     if (tid == 0u) out_ids[row] = s_i[0];\n\
                 }}"
            );
            [1, 1, 1]
        }
        UtilityOp::QuantActNvfp4 => {
            let _ = writeln!(
                out,
                "// Composable Utility IR (BF16 -> Four-Over-Six NVFP4 activation quantizer)\n\
                 kernel void {sym}(\n\
                     {sig}\n\
                 ) {{\n\
                     uint row = tgid.x;\n\
                     if (row >= p.m) return;\n\
                     device const bfloat* xr = x + ulong(row) * ulong(p.k);\n\
                     device uchar* dst_v = x_u8 + ulong(row) * ulong(p.k >> 1u);\n\
                     device uchar* dst_s = x_sc + ulong(row) * ulong(p.k >> 4u);\n\
                     threadgroup float s_sg[8];\n\
                     float amax = 0.0f;\n\
                     for (uint c = tid; c < p.k; c += 256u) {{\n\
                         amax = max(amax, fabs(float(xr[c])));\n\
                     }}\n\
                     amax = simd_max(amax);\n\
                     if (lane == 0u) s_sg[sg] = amax;\n\
                     threadgroup_barrier(mem_flags::mem_threadgroup);\n\
                     if (tid == 0u) {{\n\
                         float tot = 0.0f;\n\
                         for (uint w = 0u; w < 8u; ++w) tot = max(tot, s_sg[w]);\n\
                         s_sg[0] = tot;\n\
                     }}\n\
                     threadgroup_barrier(mem_flags::mem_threadgroup);\n\
                     float row_amax = s_sg[0];\n\
                     constexpr float FMAX = 3.402823466e38f;\n\
                     float encoder = (row_amax > 0.0f) ? min(1536.0f / row_amax, FMAX) : FMAX;\n\
                     float decoder = 1.0f / encoder;\n\
                     float outer = row_amax * (1.0f / 1536.0f);\n\
                     if (tid == 0u) x_outer[row] = outer;\n\
                     float enc6 = encoder * (1.0f / 6.0f);\n\
                     float enc4 = encoder * 0.25f;\n\
                     uint n_blk = p.k >> 4u;\n\
                     for (uint b = tid; b < n_blk; b += 256u) {{\n\
                         float blk[16];\n\
                         float bmax = 0.0f;\n\
                         for (uint j = 0u; j < 16u; ++j) {{\n\
                             float v = float(xr[b * 16u + j]);\n\
                             blk[j] = v;\n\
                             bmax = max(bmax, fabs(v));\n\
                         }}\n\
                         uchar sc6_b = ::f32_to_fp8_e4m3_bits(min(bmax * enc6, 448.0f));\n\
                         uchar sc4_b = ::f32_to_fp8_e4m3_bits(min(bmax * enc4, 448.0f));\n\
                         float sc6 = ::e4m3_to_f32(sc6_b);\n\
                         float sc4 = ::e4m3_to_f32(sc4_b);\n\
                         float inv6 = (sc6 * decoder > 0.0f) ? min(1.0f / (sc6 * decoder), FMAX) : FMAX;\n\
                         float inv4 = (sc4 * decoder > 0.0f) ? min(1.0f / (sc4 * decoder), FMAX) : FMAX;\n\
                         float e6 = 0.0f, e4 = 0.0f;\n\
                         uchar p6[8], p4[8];\n\
                         for (uint j = 0u; j < 8u; ++j) {{\n\
                             uchar a0 = ::f32_to_e2m1_nibble(blk[2u * j] * inv6);\n\
                             uchar a1 = ::f32_to_e2m1_nibble(blk[2u * j + 1u] * inv6);\n\
                             p6[j] = uchar(a0 | (a1 << 4u));\n\
                             float d0 = laminar_metal::E2M1_LUT[a0] * sc6 * outer - blk[2u * j];\n\
                             float d1 = laminar_metal::E2M1_LUT[a1] * sc6 * outer - blk[2u * j + 1u];\n\
                             e6 = fma(d0, d0, fma(d1, d1, e6));\n\
                             uchar b0 = ::f32_to_e2m1_nibble(blk[2u * j] * inv4);\n\
                             uchar b1 = ::f32_to_e2m1_nibble(blk[2u * j + 1u] * inv4);\n\
                             p4[j] = uchar(b0 | (b1 << 4u));\n\
                             float q0 = laminar_metal::E2M1_LUT[b0] * sc4 * outer - blk[2u * j];\n\
                             float q1 = laminar_metal::E2M1_LUT[b1] * sc4 * outer - blk[2u * j + 1u];\n\
                             e4 = fma(q0, q0, fma(q1, q1, e4));\n\
                         }}\n\
                         bool use4 = (e4 < e6);\n\
                         dst_s[b] = use4 ? sc4_b : sc6_b;\n\
                         for (uint j = 0u; j < 8u; ++j) {{\n\
                             dst_v[b * 8u + j] = use4 ? p4[j] : p6[j];\n\
                         }}\n\
                     }}\n\
                 }}"
            );
            [1, 1, 1]
        }
        UtilityOp::QuantActFp8E4m3 => {
            let _ = writeln!(
                out,
                "// Composable Utility IR (per-row dynamic FP8 E4M3 activation quantizer)\n\
                 kernel void {sym}(\n\
                     {sig}\n\
                 ) {{\n\
                     uint row = tgid.x;\n\
                     if (row >= p.m) return;\n\
                     device const bfloat* xr = x + ulong(row) * ulong(p.k);\n\
                     device uchar* dst = x_fp8 + ulong(row) * ulong(p.k);\n\
                     threadgroup float s_sg[8];\n\
                     float amax = 0.0f;\n\
                     for (uint c = tid; c < p.k; c += 256u) {{\n\
                         amax = max(amax, fabs(float(xr[c])));\n\
                     }}\n\
                     amax = simd_max(amax);\n\
                     if (lane == 0u) s_sg[sg] = amax;\n\
                     threadgroup_barrier(mem_flags::mem_threadgroup);\n\
                     if (tid == 0u) {{\n\
                         float tot = 0.0f;\n\
                         for (uint w = 0u; w < 8u; ++w) tot = max(tot, s_sg[w]);\n\
                         s_sg[0] = tot;\n\
                     }}\n\
                     threadgroup_barrier(mem_flags::mem_threadgroup);\n\
                     float sc = max(s_sg[0] * (1.0f / 240.0f), 1e-12f);\n\
                     float inv_sc = 1.0f / sc;\n\
                     if (tid == 0u) x_scale[row] = sc;\n\
                     for (uint c = tid; c < p.k; c += 256u) {{\n\
                         dst[c] = ::f32_to_fp8_e4m3_bits(float(xr[c]) * inv_sc);\n\
                     }}\n\
                 }}"
            );
            [1, 1, 1]
        }
        UtilityOp::QuantActInt8 => {
            let _ = writeln!(
                out,
                "// Composable Utility IR (per-row symmetric INT8 activation quantizer)\n\
                 kernel void {sym}(\n\
                     {sig}\n\
                 ) {{\n\
                     int row = int(tgid.x) * 8 + int(sg);\n\
                     if (row >= p.rows) return;\n\
                     device const bfloat* sr = src + ulong(row) * ulong(p.k);\n\
                     device char* dr = dst_q + ulong(row) * ulong(p.k);\n\
                     float amax = 0.0f;\n\
                     for (int c = int(lane); c < p.k; c += 32) {{\n\
                         amax = max(amax, fabs(float(sr[c])));\n\
                     }}\n\
                     amax = simd_max(amax);\n\
                     float scale = (amax > 0.0f) ? (amax / 127.0f) : 1.0f;\n\
                     float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;\n\
                     if (lane == 0u) dst_scale[row] = scale;\n\
                     for (int c = int(lane); c < p.k; c += 32) {{\n\
                         int q = clamp(int(rint(float(sr[c]) * inv)), -127, 127);\n\
                         dr[c] = char(q);\n\
                     }}\n\
                 }}"
            );
            [1, 1, 1]
        }
        UtilityOp::EmbedWideInit => {
            let _ = writeln!(
                out,
                "// Composable Utility IR (wide residual stream embedding initialization)\n\
                 kernel void {sym}(\n\
                     {sig}\n\
                 ) {{\n\
                     uint col = tgid.x * 256u + tid;\n\
                     uint row = tgid.y;\n\
                     if (col >= p.dim || row >= p.num_tokens) return;\n\
                     uint tok = token_ids[row];\n\
                     float val = float(embed_table[ulong(tok) * ulong(p.dim) + ulong(col)]);\n\
                     ulong base = ulong(row) * ulong(p.num_streams) * ulong(p.dim) + ulong(col);\n\
                     for (uint s = 0u; s < p.num_streams; ++s) {{\n\
                         streams[base + ulong(s) * ulong(p.dim)] = val;\n\
                     }}\n\
                 }}"
            );
            [12, 1, 1]
        }
        UtilityOp::GemvFp8 | UtilityOp::LinearInt8Dp4a => {
            let _ = writeln!(
                out,
                "// Composable Utility IR (CUDA-specialized FP8/INT8 dp4a GEMV Metal ABI stub)\n\
                 kernel void {sym}(\n\
                     {sig}\n\
                 ) {{\n\
                     (void)tgid; (void)tid; (void)sg; (void)lane; (void)p;\n\
                 }}"
            );
            [1, 1, 1]
        }
    }
}
