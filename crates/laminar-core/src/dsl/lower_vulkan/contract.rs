//! Declarative TiledGemmDesc and CUDA-only Scan Vulkan GLSL fallback codegen.
//!
//! All `ContractSpec` geometries and all portable `ScanSpec` modes are lowered via universal
//! `BlockIr` (`try_lower_to_block_ir` -> `emit_block_vulkan.rs`).

use std::fmt::Write as _;

use crate::dsl::spec::{KernelProgram, QuantEncoding};

/// Lowers [`crate::dsl::tiled_gemm_ir::TiledGemmSpec`] into a Vulkan 1.3 GLSL 4.60 compute shader.
pub(super) fn emit_tiled_gemm_desc_vulkan(
    out: &mut String,
    spec: &crate::dsl::tiled_gemm_ir::TiledGemmSpec,
    program: &KernelProgram,
) -> [u32; 3] {
    use crate::dsl::epilogue_expr::TileParam;

    let threads = program.schedule.block_threads.clamp(32, 256);
    let _ = writeln!(
        out,
        "#version 460\nlayout(local_size_x = 16, local_size_y = 16, local_size_z = 1) in;"
    );
    let full = spec.full_cuda_params();
    let mut binding = 0u32;
    let mut push_fields = Vec::new();
    for p in &full {
        match p {
            TileParam::Buffer {
                name,
                encoding,
                read_only,
                ..
            } => {
                let ro = if *read_only { "readonly " } else { "" };
                let gty = match encoding {
                    QuantEncoding::I32 => "int",
                    QuantEncoding::F32 | QuantEncoding::Bf16 | QuantEncoding::F16 => "float",
                    _ => "uint",
                };
                let _ = writeln!(
                    out,
                    "layout(std430, set = 0, binding = {binding}) {ro}buffer Buf_{name} {{ {gty} buf_{name}[]; }};"
                );
                binding += 1;
            }
            TileParam::Scalar { name, encoding } => {
                let gty = match encoding {
                    QuantEncoding::F32 => "float",
                    QuantEncoding::U32 => "uint",
                    _ => "int",
                };
                push_fields.push(format!("    {gty} {name};"));
            }
        }
    }
    if !push_fields.is_empty() {
        let _ = writeln!(out, "layout(push_constant) uniform PushParams {{");
        for f in &push_fields {
            let _ = writeln!(out, "{f}");
        }
        let _ = writeln!(out, "}} pc;");
    }
    let (a_name, b_name, c_name, m_name, n_name, k_name) = if spec.interleaved_scales {
        ("x_q", "w_q", "out", "pc.m", "pc.n", "pc.k")
    } else {
        ("a", "b", "c", "pc.M", "pc.N", "pc.K")
    };
    let _ = writeln!(
        out,
        "void main() {{\n\
             // Composable TiledGemm IR ({}x{}x{}) | A={} B={} C={}\n\
             int col = int(gl_GlobalInvocationID.x);\n\
             int row = int(gl_GlobalInvocationID.y);\n\
             if (row >= {m_name} || col >= {n_name}) return;\n\
             float acc = 0.0;\n\
             for (int k = 0; k < {k_name}; ++k) {{\n\
                 acc += float(buf_{a_name}[row * {k_name} + k]) * float(buf_{b_name}[col * {k_name} + k]);\n\
             }}\n\
             buf_{c_name}[row * {n_name} + col] = acc;\n\
         }}",
        spec.bm, spec.bn, spec.bk, spec.act_enc, spec.weight_enc, spec.out_enc
    );
    let _ = threads;
    [
        (spec.n as u32).div_ceil(16).max(1),
        (spec.m as u32).div_ceil(16).max(1),
        1,
    ]
}

/// Vulkan GLSL 4.60 ABI stub for CUDA-specific indirect/commit-replay [`crate::dsl::scan_ir::ScanSpec`]
/// modes (all portable `ScanSpec` modes are lowered via universal `BlockIr`).
pub(super) fn emit_scan_vulkan(
    out: &mut String,
    spec: &crate::dsl::scan_ir::ScanSpec,
    program: &KernelProgram,
) -> [u32; 3] {
    use crate::dsl::epilogue_expr::TileParam;

    let threads = program.schedule.block_threads.clamp(32, 256);
    let _ = writeln!(
        out,
        "#version 460\nlayout(local_size_x = {threads}, local_size_y = 1, local_size_z = 1) in;"
    );
    let mut binding = 0u32;
    let mut push_fields = Vec::new();
    for p in &spec.params {
        match p {
            TileParam::Buffer {
                name,
                encoding,
                read_only,
                ..
            } => {
                let ro = if *read_only { "readonly " } else { "" };
                let gty = match encoding {
                    QuantEncoding::I32 => "int",
                    QuantEncoding::F32 | QuantEncoding::Bf16 | QuantEncoding::F16 => "float",
                    _ => "uint",
                };
                let _ = writeln!(
                    out,
                    "layout(std430, set = 0, binding = {binding}) {ro}buffer Buf_{name} {{ {gty} buf_{name}[]; }};"
                );
                binding += 1;
            }
            TileParam::Scalar { name, encoding } => {
                let gty = match encoding {
                    QuantEncoding::F32 => "float",
                    QuantEncoding::U32 => "uint",
                    _ => "int",
                };
                push_fields.push(format!("    {gty} {name};"));
            }
        }
    }
    if !push_fields.is_empty() {
        let _ = writeln!(out, "layout(push_constant) uniform PushParams {{");
        for f in &push_fields {
            let _ = writeln!(out, "{f}");
        }
        let _ = writeln!(out, "}} pc;");
    }
    let ch_p = format!("pc.{}", spec.channels_param);
    let _ = writeln!(
        out,
        "void main() {{\n\
             // CUDA-specific indirect/commit-replay Scan IR ({}, mode={}) Vulkan ABI stub\n\
             int c = int(gl_GlobalInvocationID.x);\n\
             if (c >= {ch_p}) return;\n\
         }}",
        spec.kind.keyword(),
        spec.mode.keyword(),
    );
    [
        (spec.nominal_channels as u32).div_ceil(threads).max(1),
        1,
        1,
    ]
}
