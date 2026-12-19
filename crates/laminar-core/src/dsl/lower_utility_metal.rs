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
    reason = "Emits Metal kernels for QuantActInt8, EmbedWideInit, and CUDA-specialized utility stubs."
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
        UtilityOp::EmbedQuant
        | UtilityOp::Argmax
        | UtilityOp::QuantActNvfp4
        | UtilityOp::QuantActFp8E4m3 => unreachable!("lowered by BlockIr Phase 1"),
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
