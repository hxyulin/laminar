//! H256 FWHT, Hyper-Connections, PLE, and HINT4XL GEMM/MoE Metal MSL codegen.

use std::fmt::Write as _;

use crate::dsl::{spec::KernelProgram, spec::QuantEncoding};

fn emit_metal_h256_helpers(out: &mut String) {
    out.push_str(
        "\n#ifndef LAMINAR_METAL_H256_HELPERS\n\
         #define LAMINAR_METAL_H256_HELPERS 1\n\
         namespace laminar_h256 {\n\
         constant uchar kH256SignMask[512] = {\n\
             0x8b, 0xb8, 0x23, 0x02, 0x3d, 0xd6, 0x45, 0xb3, 0xe7, 0xa6, 0x4b, 0x71, 0x2f, 0xc2, 0xd4, 0x58,\n\
             0x16, 0xdb, 0x96, 0x94, 0xe4, 0x43, 0xeb, 0xe8, 0xba, 0x91, 0xdc, 0x6e, 0x67, 0xd7, 0xb4, 0x68,\n\
             0xd1, 0xbb, 0xc0, 0xb7, 0xf1, 0x02, 0xc5, 0x7b, 0xe4, 0x1c, 0xaf, 0x00, 0x9b, 0x53, 0x08, 0x76,\n\
             0x69, 0xcd, 0x71, 0x98, 0xd8, 0x53, 0xeb, 0x1e, 0x3b, 0x36, 0x47, 0x2a, 0xe8, 0x65, 0x3c, 0x5a,\n\
             0x22, 0x32, 0x2d, 0xe5, 0x68, 0xed, 0x8d, 0x51, 0xb8, 0xaf, 0x00, 0xff, 0x7d, 0x89, 0xd7, 0x8a,\n\
             0x04, 0x9f, 0x4a, 0x81, 0xcd, 0xa6, 0xbb, 0x56, 0x3e, 0x94, 0x52, 0xa4, 0xb7, 0x76, 0x41, 0xa7,\n\
             0x2f, 0x59, 0x60, 0x74, 0xfe, 0xa7, 0x21, 0x98, 0xc8, 0x8c, 0x9a, 0x5b, 0x0b, 0x9b, 0xe1, 0xa6,\n\
             0x81, 0x0b, 0xc2, 0x26, 0x2c, 0x85, 0x74, 0x5f, 0xc0, 0xb8, 0xc7, 0x34, 0x25, 0xe4, 0xc4, 0xba,\n\
             0xe6, 0x06, 0x4d, 0xc6, 0x59, 0xd1, 0xc1, 0x9e, 0x1e, 0xc0, 0x95, 0x86, 0xf9, 0x81, 0x98, 0x50,\n\
             0x3f, 0x10, 0xd1, 0xe7, 0xb3, 0x07, 0x9a, 0x3a, 0xe3, 0x1e, 0x76, 0x15, 0x8e, 0x1d, 0x06, 0x31,\n\
             0x00, 0xae, 0x8d, 0xe8, 0x1f, 0x3f, 0x33, 0xb7, 0xb5, 0x78, 0x7c, 0x77, 0xc6, 0x51, 0x49, 0x3d,\n\
             0x9e, 0xe1, 0x83, 0xd9, 0x4c, 0x89, 0x4e, 0x57, 0x75, 0xd5, 0x5e, 0x14, 0xf1, 0x43, 0xde, 0xd4,\n\
             0xf9, 0x70, 0xfe, 0xa5, 0xc6, 0x64, 0xe1, 0xa6, 0x60, 0x5c, 0x5c, 0x59, 0x8b, 0xa4, 0x17, 0xd7,\n\
             0xf5, 0x84, 0x84, 0xfb, 0x80, 0x54, 0x33, 0xb0, 0x64, 0x98, 0x55, 0x87, 0xc5, 0xe7, 0x9b, 0x4c,\n\
             0x37, 0xf1, 0x28, 0x8a, 0x88, 0x1e, 0x4d, 0xa7, 0x39, 0xea, 0x19, 0xa3, 0xea, 0xd0, 0x0b, 0x19,\n\
             0xa5, 0x60, 0xfe, 0xa8, 0x80, 0x25, 0xc3, 0x1f, 0x07, 0xed, 0xc9, 0xa1, 0xe3, 0xa7, 0x79, 0x1e,\n\
             0xee, 0x53, 0x05, 0x09, 0xc3, 0xbd, 0x77, 0x44, 0x3f, 0xe3, 0x63, 0xd3, 0xc5, 0xae, 0x39, 0x07,\n\
             0x98, 0x22, 0xcd, 0x9b, 0xbf, 0x1f, 0xa0, 0x7d, 0xe5, 0x10, 0x9b, 0x05, 0xbf, 0x8d, 0x45, 0x3b,\n\
             0xbe, 0x63, 0xcd, 0x55, 0xb0, 0x20, 0x85, 0xcf, 0xa8, 0x50, 0xbd, 0x4b, 0xab, 0xf1, 0xa2, 0x44,\n\
             0x71, 0x7d, 0x55, 0x14, 0x1b, 0x0d, 0x5b, 0xd2, 0x0e, 0xba, 0x5f, 0xc3, 0x14, 0xec, 0xf0, 0xaf,\n\
             0xde, 0x16, 0x2d, 0xc9, 0x2f, 0x66, 0x5f, 0x06, 0x23, 0xf9, 0xcf, 0x48, 0x4d, 0xc0, 0xfe, 0xcc,\n\
             0x3f, 0x9d, 0xa2, 0x67, 0x52, 0x32, 0x12, 0xcb, 0x9b, 0x30, 0xf1, 0xa1, 0xca, 0x5b, 0x65, 0x9d,\n\
             0x0e, 0x2f, 0xbe, 0xfe, 0x4c, 0x52, 0xce, 0xa7, 0xd6, 0xfd, 0x53, 0xfc, 0x58, 0xeb, 0xf7, 0x14,\n\
             0x05, 0xec, 0x24, 0xf2, 0xbb, 0x64, 0x84, 0xe6, 0x06, 0xdc, 0x71, 0x1e, 0xce, 0xc4, 0x53, 0x36,\n\
             0x5e, 0xb1, 0x70, 0xe9, 0x6e, 0xc5, 0x2d, 0x34, 0xb4, 0x03, 0x94, 0x51, 0x92, 0x7a, 0x85, 0xe4,\n\
             0x42, 0xcd, 0x90, 0x6f, 0x3f, 0x66, 0x22, 0x44, 0xc9, 0x67, 0x8b, 0xd7, 0xbf, 0xd0, 0xb1, 0x08,\n\
             0xc8, 0x48, 0xb2, 0x74, 0x3d, 0x17, 0x40, 0xa9, 0x9f, 0x83, 0x77, 0x7f, 0xfd, 0x35, 0x37, 0xdb,\n\
             0x36, 0x8e, 0x19, 0x5b, 0x68, 0x02, 0x32, 0x7f, 0x9c, 0x7b, 0xc5, 0x73, 0xf2, 0xda, 0x40, 0xaa,\n\
             0xa7, 0x75, 0x46, 0x96, 0x97, 0xdd, 0x7c, 0xfc, 0x6d, 0x63, 0xb7, 0xf4, 0x8d, 0xac, 0x7f, 0x8a,\n\
             0x18, 0xd4, 0x37, 0x1b, 0xca, 0xb0, 0xa1, 0x8e, 0x20, 0xe7, 0xca, 0x76, 0x5a, 0x96, 0x90, 0xa2,\n\
             0xe1, 0x1f, 0x1f, 0x66, 0xbd, 0x30, 0xf0, 0x29, 0xe8, 0x08, 0xc5, 0xf9, 0xc9, 0x94, 0x41, 0xf2,\n\
             0xdd, 0x22, 0xbd, 0x85, 0xc2, 0xd7, 0xa6, 0x22, 0x58, 0x28, 0x28, 0xe3, 0xfa, 0x51, 0x44, 0xfe\n\
         };\n\
         static inline float h256_sign(ulong k) {\n\
             ulong z = k + 0x9e3779b97f4a7c15ul;\n\
             z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ul;\n\
             z = (z ^ (z >> 27)) * 0x94d049bb133111ebul;\n\
             z = z ^ (z >> 31);\n\
             return (z & 1ul) ? -1.0f : 1.0f;\n\
         }\n\
         static inline void simd_h256_fwht(thread float (&v)[8], uint k_base, uint lane) {\n\
             if (k_base < 4096u) {\n\
                 uint mask = uint(kH256SignMask[k_base >> 3]);\n\
                 #pragma unroll\n\
                 for (uint i = 0u; i < 8u; ++i) {\n\
                     v[i] = as_type<float>(as_type<uint>(v[i]) ^ (((mask >> i) & 1u) << 31u));\n\
                 }\n\
             } else {\n\
                 #pragma unroll\n\
                 for (uint i = 0u; i < 8u; ++i) v[i] *= h256_sign(ulong(k_base + i));\n\
             }\n\
             #pragma unroll\n\
             for (uint i = 0u; i < 8u; i += 2u) { float a = v[i], b = v[i + 1u]; v[i] = a + b; v[i + 1u] = a - b; }\n\
             #pragma unroll\n\
             for (uint i = 0u; i < 8u; i += 4u) {\n\
                 float a0 = v[i], b0 = v[i + 2u], a1 = v[i + 1u], b1 = v[i + 3u];\n\
                 v[i] = a0 + b0; v[i + 2u] = a0 - b0; v[i + 1u] = a1 + b1; v[i + 3u] = a1 - b1;\n\
             }\n\
             #pragma unroll\n\
             for (uint i = 0u; i < 4u; ++i) { float a = v[i], b = v[i + 4u]; v[i] = a + b; v[i + 4u] = a - b; }\n\
             #pragma unroll\n\
             for (ushort mask = 1u; mask < 32u; mask <<= 1u) {\n\
                 bool upper = (lane & uint(mask)) != 0u;\n\
                 #pragma unroll\n\
                 for (uint i = 0u; i < 8u; ++i) {\n\
                     float peer = simd_shuffle_xor(v[i], mask);\n\
                     v[i] = upper ? (peer - v[i]) : (v[i] + peer);\n\
                 }\n\
             }\n\
             #pragma unroll\n\
             for (uint i = 0u; i < 8u; ++i) v[i] *= 0.0625f;\n\
         }\n\
         static inline int dp4a_i8(char4 a, char4 b) {\n\
             return int(a.x) * int(b.x) + int(a.y) * int(b.y) + int(a.z) * int(b.z) + int(a.w) * int(b.w);\n\
         }\n\
         } // namespace laminar_h256\n\
         #endif\n",
    );
}

#[expect(
    clippy::too_many_arguments,
    reason = "Passes unpacked HyperConnectionsMix fields to ScalarKernel delegation and down-mix MSL codegen."
)]
pub(super) fn emit_hyper_connections_mix(
    out: &mut String,
    sym: &str,
    hidden: usize,
    streams: usize,
    is_down: bool,
    _eps: f32,
    act_enc: QuantEncoding,
    program: &KernelProgram,
) -> [u32; 3] {
    if !is_down {
        let sk = crate::dsl::scalar_ir::ScalarKernelSpec::hc_up_mix(streams, act_enc);
        let _ = crate::dsl::scalar_helpers::emit_scalar_helper_metal(out, sym, &sk, program);
        return [1, 1, 1];
    }
    let threads = program.schedule.block_threads.max(32);
    let ty = act_enc.metal_storage_type();
    {
        let grid_x = ((hidden / 4) as u32).div_ceil(threads).max(1);
        let _ = writeln!(
            out,
            "\nstruct {sym}_params {{ uint rows; uint hidden; }};\n\
             kernel void {sym}(\n\
                 device {ty}* hyper [[buffer(0)]],\n\
                 device const {ty}* branch_out [[buffer(1)]],\n\
                 device const float* h_res [[buffer(2)]],\n\
                 device const float* h_post [[buffer(3)]],\n\
                 constant {sym}_params& p [[buffer(4)]],\n\
                 uint3 tgid [[threadgroup_position_in_grid]],\n\
                 uint tid [[thread_index_in_threadgroup]]\n\
             ) {{\n\
                 constexpr uint kStreams = {streams}u;\n\
                 uint row = tgid.y;\n\
                 if (row >= p.rows) return;\n\
                 uint vec_idx = tgid.x * {threads}u + tid;\n\
                 uint vec_n = p.hidden >> 2;\n\
                 if (vec_idx >= vec_n) return;\n\
                 uint c = vec_idx << 2;\n\
                 device {ty}* h_base = hyper + ulong(row) * ulong(kStreams * p.hidden);\n\
                 float4 s_in[kStreams];\n\
                 for (uint s = 0u; s < kStreams; ++s) {{\n\
                     device const {ty}* hs = h_base + ulong(s) * ulong(p.hidden) + c;\n\
                     s_in[s] = float4(*((device const {ty}4*)hs));\n\
                 }}\n\
                 device const {ty}* br = branch_out + ulong(row) * ulong(p.hidden) + c;\n\
                 float4 b = float4(*((device const {ty}4*)br));\n\
                 device const float* hr = h_res + ulong(row) * ulong(kStreams * kStreams);\n\
                 device const float* hp = h_post + ulong(row) * ulong(kStreams);\n\
                 for (uint s = 0u; s < kStreams; ++s) {{\n\
                     float4 acc = b * hp[s];\n\
                     for (uint k = 0u; k < kStreams; ++k) acc = fma(s_in[k], float4(hr[s * kStreams + k]), acc);\n\
                     device {ty}* dst = h_base + ulong(s) * ulong(p.hidden) + c;\n\
                     *((device {ty}4*)dst) = {ty}4(acc);\n\
                 }}\n\
             }}"
        );
        [grid_x, 1, 1]
    }
}

pub(super) fn emit_ple_gather_add(
    out: &mut String,
    sym: &str,
    hidden: usize,
    act_enc: QuantEncoding,
    program: &KernelProgram,
) -> [u32; 3] {
    let threads = program.schedule.block_threads.max(32);
    let ty = act_enc.metal_storage_type();
    let grid_x = (hidden as u32).div_ceil(threads).max(1);
    let _ = writeln!(
        out,
        "\nstruct {sym}_params {{ uint rows; uint hidden; float scale; }};\n\
         kernel void {sym}(\n\
             device {ty}* x [[buffer(0)]],\n\
             device const {ty}* ple_table [[buffer(1)]],\n\
             device const int* ple_ids [[buffer(2)]],\n\
             constant {sym}_params& p [[buffer(3)]],\n\
             uint3 tgid [[threadgroup_position_in_grid]],\n\
             uint tid [[thread_index_in_threadgroup]]\n\
         ) {{\n\
             uint row = tgid.y;\n\
             uint c = tgid.x * {threads}u + tid;\n\
             if (row >= p.rows || c >= p.hidden) return;\n\
             int pid = ple_ids[row];\n\
             ulong dst_idx = ulong(row) * ulong(p.hidden) + ulong(c);\n\
             float xv = float(x[dst_idx]);\n\
             float pv = float(ple_table[ulong(pid) * ulong(p.hidden) + ulong(c)]);\n\
             x[dst_idx] = {ty}(fma(pv, p.scale, xv));\n\
         }}"
    );
    [grid_x, 1, 1]
}

pub(super) fn emit_h256_quant_b256f(
    out: &mut String,
    sym: &str,
    cols: usize,
    act_enc: QuantEncoding,
    program: &KernelProgram,
) -> [u32; 3] {
    emit_metal_h256_helpers(out);
    let threads = program.schedule.block_threads.max(32);
    let sgs = (threads / 32).max(1);
    let ty = act_enc.metal_storage_type();
    let grid_x = ((cols / 256) as u32).div_ceil(sgs).max(1);
    let _ = writeln!(
        out,
        "\nstruct {sym}_params {{ uint rows; uint K; }};\n\
         kernel void {sym}(\n\
             device const {ty}* x_in [[buffer(0)]],\n\
             device char* x_i8 [[buffer(1)]],\n\
             device float* x_scales [[buffer(2)]],\n\
             constant {sym}_params& p [[buffer(3)]],\n\
             uint3 tgid [[threadgroup_position_in_grid]],\n\
             uint sg [[simdgroup_index_in_threadgroup]],\n\
             uint lane [[thread_index_in_simdgroup]]\n\
         ) {{\n\
             uint num_hblks = p.K >> 8;\n\
             uint total_blks = p.rows * num_hblks;\n\
             uint gb = tgid.x * {sgs}u + sg;\n\
             if (gb >= total_blks) return;\n\
             uint row = gb / num_hblks;\n\
             uint hb = gb - row * num_hblks;\n\
             uint k_base = (hb << 8) + (lane << 3);\n\
             device const {ty}* src = x_in + ulong(row) * ulong(p.K) + k_base;\n\
             float4 a4 = float4(*((device const {ty}4*)(src + 0u)));\n\
             float4 b4 = float4(*((device const {ty}4*)(src + 4u)));\n\
             float v[8] = {{ a4.x, a4.y, a4.z, a4.w, b4.x, b4.y, b4.z, b4.w }};\n\
             laminar_h256::simd_h256_fwht(v, k_base, lane);\n\
             float amax = 0.0f;\n\
             #pragma unroll\n\
             for (uint i = 0u; i < 8u; ++i) amax = max(amax, abs(v[i]));\n\
             amax = simd_max(amax);\n\
             float inv_s = (amax > 1e-8f) ? (127.0f / amax) : 0.0f;\n\
             if (lane == 0u) x_scales[gb] = amax / 127.0f;\n\
             device char* dst = x_i8 + ulong(row) * ulong(p.K) + k_base;\n\
             *((device char4*)(dst + 0u)) = char4(int8_t(rint(v[0]*inv_s)), int8_t(rint(v[1]*inv_s)), int8_t(rint(v[2]*inv_s)), int8_t(rint(v[3]*inv_s)));\n\
             *((device char4*)(dst + 4u)) = char4(int8_t(rint(v[4]*inv_s)), int8_t(rint(v[5]*inv_s)), int8_t(rint(v[6]*inv_s)), int8_t(rint(v[7]*inv_s)));\n\
         }}"
    );
    [grid_x, 1, 1]
}

#[expect(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    reason = "Emits Metal 4.1 MPP 8sg 128x64x128 DEV-A x TG-B HINT4XL INT8 GEMM (B256F & per-row) with M1-M4 fallback."
)]
pub(super) fn emit_hint4xl_gemm(
    out: &mut String,
    sym: &str,
    m: usize,
    n: usize,
    k: usize,
    per_row: bool,
    out_enc: QuantEncoding,
    _program: &KernelProgram,
) -> [u32; 3] {
    let out_ty = out_enc.metal_storage_type();
    let grid_x = (n as u32).div_ceil(64).max(1);
    let grid_y = (m as u32).div_ceil(128).max(1);
    let _ = writeln!(
        out,
        "\nstruct {sym}_params {{ uint M; uint N; uint K; }};\n\
         kernel void {sym}(\n\
             device const char* a_i8 [[buffer(0)]],\n\
             device const float* a_scales [[buffer(1)]],\n\
             device const uchar* codes [[buffer(2)]],\n\
             device const uchar* sels [[buffer(3)]],\n\
             device const float* w_scales [[buffer(4)]],\n\
             device const char* lut_table [[buffer(5)]],\n\
             device {out_ty}* c_out [[buffer(6)]],\n\
             constant {sym}_params& p [[buffer(7)]],\n\
             uint3 tgid [[threadgroup_position_in_grid]],\n\
             uint tid [[thread_index_in_threadgroup]]\n\
         ) {{\n\
             (void){k}u;\n\
             uint m0 = tgid.y * 128u;\n\
             uint n0 = tgid.x * 64u;\n\
         #if SIPHON_HAS_METAL4_MPP\n\
             threadgroup int8_t b_tg[64 * 128];\n\
             tensor<device int8_t, dextents<int32_t, 2>, tensor_inline> tA((device int8_t*)(a_i8), dextents<int32_t, 2>(int32_t(p.K), int32_t(p.M)));\n\
             tensor<threadgroup int8_t, dextents<int32_t, 2>, tensor_inline> tB(b_tg, dextents<int32_t, 2>(128, 64));\n\
             tensor<device {out_ty}, dextents<int32_t, 2>, tensor_inline> tC(c_out, dextents<int32_t, 2>(int32_t(p.N), int32_t(p.M)));\n\
             constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(128, 64, 128, false, true, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);\n\
             mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroups<8>> mm_op;\n\
             auto mA0 = tA.slice(0, int32_t(m0));"
    );
    if per_row {
        let _ = writeln!(
            out,
            "    auto cBlk = mm_op.get_destination_cooperative_tensor<decltype(mA0), decltype(tB), int32_t>();\n\
             #pragma clang loop unroll(full)\n\
             for (uint16_t i = 0; i < cBlk.get_capacity(); ++i) {{ if (cBlk.is_valid_element(i)) cBlk[i] = 0; }}\n\
             for (uint k0 = 0u; k0 < p.K; k0 += 128u) {{\n\
                 for (uint i = tid; i < 64u * 8u; i += 256u) {{\n\
                     uint r = i >> 3; uint c16 = (i & 7u) << 4;\n\
                     char4 v0(0), v1(0), v2(0), v3(0);\n\
                     if (n0 + r < p.N && k0 + c16 + 15u < p.K) {{\n\
                         uint2 pk = *((device const uint2*)(codes + ulong(n0 + r) * ulong(p.K >> 1) + ulong((k0 + c16) >> 1)));\n\
                         uint sel = uint(sels[ulong(n0 + r) * ulong(p.K >> 4) + ulong((k0 + c16) >> 4)]) << 4;\n\
                         v0 = char4(lut_table[sel | (pk.x & 0xfu)], lut_table[sel | ((pk.x >> 4u) & 0xfu)], lut_table[sel | ((pk.x >> 8u) & 0xfu)], lut_table[sel | ((pk.x >> 12u) & 0xfu)]);\n\
                         v1 = char4(lut_table[sel | ((pk.x >> 16u) & 0xfu)], lut_table[sel | ((pk.x >> 20u) & 0xfu)], lut_table[sel | ((pk.x >> 24u) & 0xfu)], lut_table[sel | ((pk.x >> 28u) & 0xfu)]);\n\
                         v2 = char4(lut_table[sel | (pk.y & 0xfu)], lut_table[sel | ((pk.y >> 4u) & 0xfu)], lut_table[sel | ((pk.y >> 8u) & 0xfu)], lut_table[sel | ((pk.y >> 12u) & 0xfu)]);\n\
                         v3 = char4(lut_table[sel | ((pk.y >> 16u) & 0xfu)], lut_table[sel | ((pk.y >> 20u) & 0xfu)], lut_table[sel | ((pk.y >> 24u) & 0xfu)], lut_table[sel | ((pk.y >> 28u) & 0xfu)]);\n\
                     }}\n\
                     threadgroup char4* dst = (threadgroup char4*)(b_tg + r * 128u + c16);\n\
                     dst[0] = v0; dst[1] = v1; dst[2] = v2; dst[3] = v3;\n\
                 }}\n\
                 threadgroup_barrier(mem_flags::mem_threadgroup);\n\
                 auto sA = tA.slice(int32_t(k0), int32_t(m0));\n\
                 mm_op.run(sA, tB, cBlk);\n\
                 threadgroup_barrier(mem_flags::mem_threadgroup);\n\
             }}\n\
             auto cOut = mm_op.get_destination_cooperative_tensor<decltype(mA0), decltype(tB), {out_ty}>();\n\
             #pragma clang loop unroll(full)\n\
             for (uint16_t i = 0; i < cBlk.get_capacity(); ++i) {{\n\
                 if (cBlk.is_valid_element(i)) {{\n\
                     auto idx = cBlk.get_multidimensional_index(i);\n\
                     uint col = n0 + uint(idx[0]); uint row = m0 + uint(idx[1]);\n\
                     cOut[i] = {out_ty}((row < p.M && col < p.N) ? (float(cBlk[i]) * a_scales[row] * w_scales[col]) : 0.0f);\n\
                 }}\n\
             }}\n\
             auto sC = tC.slice(int32_t(n0), int32_t(m0));\n\
             cOut.store(sC);\n\
         #else\n\
             for (uint i = tid; i < 128u * 64u; i += 256u) {{\n\
                 uint r = m0 + (i >> 6); uint c = n0 + (i & 63u);\n\
                 if (r < p.M && c < p.N) {{\n\
                     int dot = 0;\n\
                     for (uint k0 = 0u; k0 < p.K; k0 += 16u) {{\n\
                         uint sel = uint(sels[ulong(c) * ulong(p.K >> 4) + ulong(k0 >> 4)]) << 4;\n\
                         for (uint j = 0u; j < 8u; ++j) {{\n\
                             uchar b = codes[ulong(c) * ulong(p.K >> 1) + ulong((k0 >> 1) + j)];\n\
                             dot += int(a_i8[ulong(r) * ulong(p.K) + ulong(k0 + 2u * j)]) * int(lut_table[sel | (b & 0xfu)]);\n\
                             dot += int(a_i8[ulong(r) * ulong(p.K) + ulong(k0 + 2u * j + 1u)]) * int(lut_table[sel | (b >> 4u)]);\n\
                         }}\n\
                     }}\n\
                     c_out[ulong(r) * ulong(p.N) + ulong(c)] = {out_ty}(float(dot) * a_scales[r] * w_scales[c]);\n\
                 }}\n\
             }}\n\
         #endif\n\
         }}"
        );
    } else {
        let _ = writeln!(
            out,
            "    uint num_hblks = p.K >> 8;\n\
             threadgroup float tg_asc[128];\n\
             auto cAcc = mm_op.get_destination_cooperative_tensor<decltype(mA0), decltype(tB), float>();\n\
             auto cBlk = mm_op.get_destination_cooperative_tensor<decltype(mA0), decltype(tB), int32_t>();\n\
             #pragma clang loop unroll(full)\n\
             for (uint16_t i = 0; i < cAcc.get_capacity(); ++i) {{ if (cAcc.is_valid_element(i)) cAcc[i] = 0.0f; }}\n\
             for (uint hb = 0u; hb < num_hblks; ++hb) {{\n\
                 if (tid < 128u) {{ uint r = m0 + tid; tg_asc[tid] = (r < p.M) ? a_scales[ulong(r) * ulong(num_hblks) + ulong(hb)] : 0.0f; }}\n\
                 #pragma clang loop unroll(full)\n\
                 for (uint16_t i = 0; i < cBlk.get_capacity(); ++i) {{ if (cBlk.is_valid_element(i)) cBlk[i] = 0; }}\n\
                 uint k_blk = hb << 8;\n\
                 for (uint sub = 0u; sub < 256u; sub += 128u) {{\n\
                     uint k0 = k_blk + sub;\n\
                     for (uint i = tid; i < 64u * 8u; i += 256u) {{\n\
                         uint r = i >> 3; uint c16 = (i & 7u) << 4;\n\
                         char4 v0(0), v1(0), v2(0), v3(0);\n\
                         if (n0 + r < p.N && k0 + c16 + 15u < p.K) {{\n\
                             uint2 pk = *((device const uint2*)(codes + ulong(n0 + r) * ulong(p.K >> 1) + ulong((k0 + c16) >> 1)));\n\
                             uint sel = uint(sels[ulong(n0 + r) * ulong(p.K >> 4) + ulong((k0 + c16) >> 4)]) << 4;\n\
                             v0 = char4(lut_table[sel | (pk.x & 0xfu)], lut_table[sel | ((pk.x >> 4u) & 0xfu)], lut_table[sel | ((pk.x >> 8u) & 0xfu)], lut_table[sel | ((pk.x >> 12u) & 0xfu)]);\n\
                             v1 = char4(lut_table[sel | ((pk.x >> 16u) & 0xfu)], lut_table[sel | ((pk.x >> 20u) & 0xfu)], lut_table[sel | ((pk.x >> 24u) & 0xfu)], lut_table[sel | ((pk.x >> 28u) & 0xfu)]);\n\
                             v2 = char4(lut_table[sel | (pk.y & 0xfu)], lut_table[sel | ((pk.y >> 4u) & 0xfu)], lut_table[sel | ((pk.y >> 8u) & 0xfu)], lut_table[sel | ((pk.y >> 12u) & 0xfu)]);\n\
                             v3 = char4(lut_table[sel | ((pk.y >> 16u) & 0xfu)], lut_table[sel | ((pk.y >> 20u) & 0xfu)], lut_table[sel | ((pk.y >> 24u) & 0xfu)], lut_table[sel | ((pk.y >> 28u) & 0xfu)]);\n\
                         }}\n\
                         threadgroup char4* dst = (threadgroup char4*)(b_tg + r * 128u + c16);\n\
                         dst[0] = v0; dst[1] = v1; dst[2] = v2; dst[3] = v3;\n\
                     }}\n\
                     threadgroup_barrier(mem_flags::mem_threadgroup);\n\
                     auto sA = tA.slice(int32_t(k0), int32_t(m0));\n\
                     mm_op.run(sA, tB, cBlk);\n\
                     threadgroup_barrier(mem_flags::mem_threadgroup);\n\
                 }}\n\
                 #pragma clang loop unroll(full)\n\
                 for (uint16_t i = 0; i < cAcc.get_capacity(); ++i) {{\n\
                     if (cAcc.is_valid_element(i)) {{ auto idx = cAcc.get_multidimensional_index(i); cAcc[i] = fma(float(cBlk[i]), tg_asc[uint(idx[1])], cAcc[i]); }}\n\
                 }}\n\
             }}\n\
             auto cOut = mm_op.get_destination_cooperative_tensor<decltype(mA0), decltype(tB), {out_ty}>();\n\
             #pragma clang loop unroll(full)\n\
             for (uint16_t i = 0; i < cAcc.get_capacity(); ++i) {{\n\
                 if (cAcc.is_valid_element(i)) {{\n\
                     auto idx = cAcc.get_multidimensional_index(i);\n\
                     uint col = n0 + uint(idx[0]);\n\
                     cOut[i] = {out_ty}((col < p.N) ? (cAcc[i] * w_scales[col]) : 0.0f);\n\
                 }}\n\
             }}\n\
             auto sC = tC.slice(int32_t(n0), int32_t(m0));\n\
             cOut.store(sC);\n\
         #else\n\
             uint num_hblks = p.K >> 8;\n\
             for (uint i = tid; i < 128u * 64u; i += 256u) {{\n\
                 uint r = m0 + (i >> 6); uint c = n0 + (i & 63u);\n\
                 if (r < p.M && c < p.N) {{\n\
                     float acc = 0.0f;\n\
                     for (uint hb = 0u; hb < num_hblks; ++hb) {{\n\
                         int blk_dot = 0;\n\
                         for (uint k_off = 0u; k_off < 256u; k_off += 16u) {{\n\
                             uint k0 = (hb << 8) + k_off;\n\
                             uint sel = uint(sels[ulong(c) * ulong(p.K >> 4) + ulong(k0 >> 4)]) << 4;\n\
                             for (uint j = 0u; j < 8u; ++j) {{\n\
                                 uchar b = codes[ulong(c) * ulong(p.K >> 1) + ulong((k0 >> 1) + j)];\n\
                                 blk_dot += int(a_i8[ulong(r) * ulong(p.K) + ulong(k0 + 2u * j)]) * int(lut_table[sel | (b & 0xfu)]);\n\
                                 blk_dot += int(a_i8[ulong(r) * ulong(p.K) + ulong(k0 + 2u * j + 1u)]) * int(lut_table[sel | (b >> 4u)]);\n\
                             }}\n\
                         }}\n\
                         acc = fma(float(blk_dot), a_scales[ulong(r) * ulong(num_hblks) + ulong(hb)], acc);\n\
                     }}\n\
                     c_out[ulong(r) * ulong(p.N) + ulong(c)] = {out_ty}(acc * w_scales[c]);\n\
                 }}\n\
             }}\n\
         #endif\n\
         }}"
        );
    }
    [grid_x, grid_y, 1]
}

#[expect(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    clippy::if_not_else,
    reason = "Emits HINT4XL top-k MoE Gate+Up+SwiGLU (smem_lut + uint2) first, then Down+Combine (L1 LUT + hoisted simd_sum)."
)]
pub(super) fn emit_hint4xl_moe(
    out: &mut String,
    sym: &str,
    hidden: usize,
    intermediate: usize,
    top_k: usize,
    is_down: bool,
    out_enc: QuantEncoding,
    program: &KernelProgram,
) -> [u32; 3] {
    emit_metal_h256_helpers(out);
    let threads = program.schedule.block_threads.max(32);
    let sgs = (threads / 32).max(1);
    let rps = program.schedule.rows_per_warp.max(1);
    let out_ty = out_enc.metal_storage_type();
    if !is_down {
        let grid_x = (intermediate as u32).div_ceil(sgs * rps).max(1);
        let _ = writeln!(
            out,
            "\nstruct {sym}_params {{ uint hidden; uint inter; }};\n\
             kernel void {sym}(\n\
                 device const char* x_i8 [[buffer(0)]],\n\
                 device const float* x_scales [[buffer(1)]],\n\
                 device const int* topk_ids [[buffer(2)]],\n\
                 device const uchar* w_gu [[buffer(3)]],\n\
                 device const uchar* sel_gu [[buffer(4)]],\n\
                 device const float* sc_gu [[buffer(5)]],\n\
                 device const char* lut_table [[buffer(6)]],\n\
                 device {out_ty}* mid_out [[buffer(7)]],\n\
                 constant {sym}_params& p [[buffer(8)]],\n\
                 uint3 tgid [[threadgroup_position_in_grid]],\n\
                 uint tid [[thread_index_in_threadgroup]],\n\
                 uint sg [[simdgroup_index_in_threadgroup]],\n\
                 uint lane [[thread_index_in_simdgroup]]\n\
             ) {{\n\
                 (void){hidden}u;\n\
                 uint slot = tgid.y;\n\
                 uint row0 = (tgid.x * {sgs}u + sg) * {rps}u;\n\
                 threadgroup int8_t smem_lut[4096];\n\
                 {{\n\
                     device const uint4* lut_u4 = (device const uint4*)lut_table;\n\
                     threadgroup uint4* dst_u4 = (threadgroup uint4*)smem_lut;\n\
                     for (uint i = tid; i < 256u; i += {threads}u) dst_u4[i] = lut_u4[i];\n\
                 }}\n\
                 threadgroup_barrier(mem_flags::mem_threadgroup);\n\
                 if (row0 >= p.inter) return;\n\
                 int eid = topk_ids[slot];\n\
                 ulong row_bytes = ulong(p.hidden >> 1);\n\
                 ulong sel_bytes = ulong(p.hidden >> 4);\n\
                 ulong expert_rows = ulong(2u * p.inter);\n\
                 uint num_blk16 = p.hidden >> 4;"
        );
        for r in 0..rps {
            let _ = writeln!(
                out,
                "    bool live_{r} = (row0 + {r}u) < p.inter;\n\
                 ulong g_row_{r} = ulong(eid) * expert_rows + ulong(live_{r} ? (row0 + {r}u) : row0);\n\
                 ulong u_row_{r} = g_row_{r} + ulong(p.inter);\n\
                 device const uint2* wg_{r} = (device const uint2*)(w_gu + g_row_{r} * row_bytes);\n\
                 device const uint2* wu_{r} = (device const uint2*)(w_gu + u_row_{r} * row_bytes);\n\
                 device const uchar* selg_{r} = sel_gu + g_row_{r} * sel_bytes;\n\
                 device const uchar* selu_{r} = sel_gu + u_row_{r} * sel_bytes;\n\
                 float acc_g_{r} = 0.0f, acc_u_{r} = 0.0f;"
            );
        }
        let _ = writeln!(
            out,
            "    for (uint blk16 = lane; blk16 < num_blk16; blk16 += 32u) {{\n\
                 uint4 x_raw = *((device const uint4*)(x_i8 + (blk16 << 4)));\n\
                 char4 x0 = as_type<char4>(x_raw.x), x1 = as_type<char4>(x_raw.y), x2 = as_type<char4>(x_raw.z), x3 = as_type<char4>(x_raw.w);\n\
                 float xs = x_scales[blk16 >> 4];"
        );
        for r in 0..rps {
            let _ = writeln!(
                out,
                "        {{\n\
                     uint2 pg = wg_{r}[blk16], pu = wu_{r}[blk16];\n\
                     uint og = uint(selg_{r}[blk16]) << 4, ou = uint(selu_{r}[blk16]) << 4;\n\
                     int dg = laminar_h256::dp4a_i8(x0, char4(smem_lut[og | (pg.x & 0xfu)], smem_lut[og | ((pg.x >> 4u) & 0xfu)], smem_lut[og | ((pg.x >> 8u) & 0xfu)], smem_lut[og | ((pg.x >> 12u) & 0xfu)]))\n\
                            + laminar_h256::dp4a_i8(x1, char4(smem_lut[og | ((pg.x >> 16u) & 0xfu)], smem_lut[og | ((pg.x >> 20u) & 0xfu)], smem_lut[og | ((pg.x >> 24u) & 0xfu)], smem_lut[og | ((pg.x >> 28u) & 0xfu)]))\n\
                            + laminar_h256::dp4a_i8(x2, char4(smem_lut[og | (pg.y & 0xfu)], smem_lut[og | ((pg.y >> 4u) & 0xfu)], smem_lut[og | ((pg.y >> 8u) & 0xfu)], smem_lut[og | ((pg.y >> 12u) & 0xfu)]))\n\
                            + laminar_h256::dp4a_i8(x3, char4(smem_lut[og | ((pg.y >> 16u) & 0xfu)], smem_lut[og | ((pg.y >> 20u) & 0xfu)], smem_lut[og | ((pg.y >> 24u) & 0xfu)], smem_lut[og | ((pg.y >> 28u) & 0xfu)]));\n\
                     int du = laminar_h256::dp4a_i8(x0, char4(smem_lut[ou | (pu.x & 0xfu)], smem_lut[ou | ((pu.x >> 4u) & 0xfu)], smem_lut[ou | ((pu.x >> 8u) & 0xfu)], smem_lut[ou | ((pu.x >> 12u) & 0xfu)]))\n\
                            + laminar_h256::dp4a_i8(x1, char4(smem_lut[ou | ((pu.x >> 16u) & 0xfu)], smem_lut[ou | ((pu.x >> 20u) & 0xfu)], smem_lut[ou | ((pu.x >> 24u) & 0xfu)], smem_lut[ou | ((pu.x >> 28u) & 0xfu)]))\n\
                            + laminar_h256::dp4a_i8(x2, char4(smem_lut[ou | (pu.y & 0xfu)], smem_lut[ou | ((pu.y >> 4u) & 0xfu)], smem_lut[ou | ((pu.y >> 8u) & 0xfu)], smem_lut[ou | ((pu.y >> 12u) & 0xfu)]))\n\
                            + laminar_h256::dp4a_i8(x3, char4(smem_lut[ou | ((pu.y >> 16u) & 0xfu)], smem_lut[ou | ((pu.y >> 20u) & 0xfu)], smem_lut[ou | ((pu.y >> 24u) & 0xfu)], smem_lut[ou | ((pu.y >> 28u) & 0xfu)]));\n\
                     acc_g_{r} = fma(float(dg), xs, acc_g_{r});\n\
                     acc_u_{r} = fma(float(du), xs, acc_u_{r});\n\
                 }}"
            );
        }
        let _ = writeln!(out, "    }}");
        for r in 0..rps {
            let _ = writeln!(
                out,
                "    acc_g_{r} = simd_sum(acc_g_{r}) * sc_gu[g_row_{r}];\n\
                 acc_u_{r} = simd_sum(acc_u_{r}) * sc_gu[u_row_{r}];\n\
                 if (lane == 0u && live_{r}) mid_out[ulong(slot) * ulong(p.inter) + ulong(row0 + {r}u)] = {out_ty}(silu_f32(acc_g_{r}) * acc_u_{r});"
            );
        }
        let _ = writeln!(out, "}}");
        [grid_x, top_k as u32, 1]
    } else {
        let grid_x = (hidden as u32).div_ceil(sgs * rps).max(1);
        let _ = writeln!(
            out,
            "\nstruct {sym}_params {{ uint hidden; uint inter; uint top_k; }};\n\
             kernel void {sym}(\n\
                 device const char* mid_i8 [[buffer(0)]],\n\
                 device const float* mid_scales [[buffer(1)]],\n\
                 device const int* topk_ids [[buffer(2)]],\n\
                 device const float* topk_weights [[buffer(3)]],\n\
                 device const uchar* w_down [[buffer(4)]],\n\
                 device const uchar* sel_down [[buffer(5)]],\n\
                 device const float* sc_down [[buffer(6)]],\n\
                 device const char* lut_table [[buffer(7)]],\n\
                 device {out_ty}* out_buf [[buffer(8)]],\n\
                 constant {sym}_params& p [[buffer(9)]],\n\
                 uint3 tgid [[threadgroup_position_in_grid]],\n\
                 uint sg [[simdgroup_index_in_threadgroup]],\n\
                 uint lane [[thread_index_in_simdgroup]]\n\
             ) {{\n\
                 (void){intermediate}u; (void){top_k}u;\n\
                 uint col0 = (tgid.x * {sgs}u + sg) * {rps}u;\n\
                 if (col0 >= p.hidden) return;\n\
                 uint num_blk16 = p.inter >> 4;\n\
                 uint num_hblks = p.inter >> 8;\n\
                 ulong row_bytes = ulong(p.inter >> 1);\n\
                 ulong sel_bytes = ulong(p.inter >> 4);"
        );
        for r in 0..rps {
            let _ = writeln!(
                out,
                "    bool live_{r} = (col0 + {r}u) < p.hidden;\n\
                 float total_{r} = 0.0f;"
            );
        }
        let _ = writeln!(
            out,
            "    for (uint slot = 0u; slot < p.top_k; ++slot) {{\n\
                 int eid = topk_ids[slot];\n\
                 float rw = topk_weights[slot];\n\
                 device const char* m_row = mid_i8 + ulong(slot) * ulong(p.inter);"
        );
        for r in 0..rps {
            let _ = writeln!(
                out,
                "        ulong w_row_{r} = ulong(eid) * ulong(p.hidden) + ulong(live_{r} ? (col0 + {r}u) : col0);\n\
                 device const uint2* wd_{r} = (device const uint2*)(w_down + w_row_{r} * row_bytes);\n\
                 device const uchar* seld_{r} = sel_down + w_row_{r} * sel_bytes;\n\
                 float s_slot_{r} = rw * sc_down[w_row_{r}];\n\
                 float acc_{r} = 0.0f;"
            );
        }
        let _ = writeln!(
            out,
            "        for (uint blk16 = lane; blk16 < num_blk16; blk16 += 32u) {{\n\
                 uint4 x_raw = *((device const uint4*)(m_row + (blk16 << 4)));\n\
                 char4 x0 = as_type<char4>(x_raw.x), x1 = as_type<char4>(x_raw.y), x2 = as_type<char4>(x_raw.z), x3 = as_type<char4>(x_raw.w);\n\
                 float ms = mid_scales[slot * num_hblks + (blk16 >> 4)];"
        );
        for r in 0..rps {
            let _ = writeln!(
                out,
                "            {{\n\
                     uint2 pk = wd_{r}[blk16];\n\
                     uint o = uint(seld_{r}[blk16]) << 4;\n\
                     int d = laminar_h256::dp4a_i8(x0, char4(lut_table[o | (pk.x & 0xfu)], lut_table[o | ((pk.x >> 4u) & 0xfu)], lut_table[o | ((pk.x >> 8u) & 0xfu)], lut_table[o | ((pk.x >> 12u) & 0xfu)]))\n\
                           + laminar_h256::dp4a_i8(x1, char4(lut_table[o | ((pk.x >> 16u) & 0xfu)], lut_table[o | ((pk.x >> 20u) & 0xfu)], lut_table[o | ((pk.x >> 24u) & 0xfu)], lut_table[o | ((pk.x >> 28u) & 0xfu)]))\n\
                           + laminar_h256::dp4a_i8(x2, char4(lut_table[o | (pk.y & 0xfu)], lut_table[o | ((pk.y >> 4u) & 0xfu)], lut_table[o | ((pk.y >> 8u) & 0xfu)], lut_table[o | ((pk.y >> 12u) & 0xfu)]))\n\
                           + laminar_h256::dp4a_i8(x3, char4(lut_table[o | ((pk.y >> 16u) & 0xfu)], lut_table[o | ((pk.y >> 20u) & 0xfu)], lut_table[o | ((pk.y >> 24u) & 0xfu)], lut_table[o | ((pk.y >> 28u) & 0xfu)]));\n\
                     acc_{r} = fma(float(d), ms, acc_{r});\n\
                 }}"
            );
        }
        let _ = writeln!(out, "        }}");
        for r in 0..rps {
            let _ = writeln!(
                out,
                "        total_{r} = fma(acc_{r}, s_slot_{r}, total_{r});"
            );
        }
        let _ = writeln!(out, "    }}");
        for r in 0..rps {
            let _ = writeln!(
                out,
                "    total_{r} = simd_sum(total_{r});\n\
                 if (lane == 0u && live_{r}) out_buf[col0 + {r}u] = {out_ty}(total_{r});"
            );
        }
        let _ = writeln!(out, "}}");
        [grid_x, 1, 1]
    }
}
