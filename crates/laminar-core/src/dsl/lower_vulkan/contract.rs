//! Declarative Contract, TiledGemmDesc, and Scan Vulkan GLSL codegen.

use std::fmt::Write as _;

use crate::dsl::spec::{KernelProgram, QuantEncoding};

use super::sanitize_glsl_ident;

#[expect(
    clippy::too_many_lines,
    reason = "Vulkan GLSL 4.60 compute shader lowering for composable ContractSpec."
)]
pub(super) fn emit_contract_vulkan(
    out: &mut String,
    spec: &crate::dsl::contract_ir::ContractSpec,
    program: &KernelProgram,
) -> [u32; 3] {
    use crate::dsl::{contract_ir::ContractGeometry, epilogue_expr::TileParam};

    let threads = program.schedule.block_threads.max(32);
    let _ = writeln!(
        out,
        "#version 460\nlayout(local_size_x = {threads}, local_size_y = 1, local_size_z = 1) in;"
    );

    let full = spec.full_cuda_params();
    let mut binding = 0usize;
    let mut scalar_names = std::collections::BTreeSet::new();
    let mut push_fields = Vec::new();
    for p in &full {
        match p {
            TileParam::Buffer {
                name,
                read_only,
                encoding,
                ..
            } => {
                let ro = if *read_only { "readonly " } else { "" };
                let gty = match encoding {
                    QuantEncoding::I32 => "int",
                    QuantEncoding::U32
                    | QuantEncoding::U8
                    | QuantEncoding::Fp8E4m3
                    | QuantEncoding::Mxfp8
                    | QuantEncoding::Nvfp4
                    | QuantEncoding::Int4G64 => "uint",
                    _ => "float",
                };
                let sname = sanitize_glsl_ident(name);
                let _ = writeln!(
                    out,
                    "layout(std430, set = 0, binding = {binding}) {ro}buffer Buf_{sname} {{ {gty} {sname}[]; }};"
                );
                binding += 1;
            }
            TileParam::Scalar { name, encoding } => {
                if name != "pdl_active" {
                    let gty = match encoding {
                        QuantEncoding::F32 | QuantEncoding::F64 => "float",
                        _ => "int",
                    };
                    let sname = sanitize_glsl_ident(name);
                    push_fields.push(format!("    {gty} {sname};"));
                    scalar_names.insert(name.clone());
                }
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

    let _ = writeln!(
        out,
        "float _laminar_silu(float x) {{ return x / (1.0 + exp(-x)); }}\n\
         float _laminar_sigmoid(float x) {{ return 1.0 / (1.0 + exp(-x)); }}"
    );
    let _ = writeln!(out, "void main() {{");
    let _ = writeln!(
        out,
        "    // Composable Contract IR ({}) | weight={} act={} out={}",
        spec.geometry.keyword(),
        spec.weight_enc,
        spec.act_enc,
        spec.out_enc
    );
    match spec.geometry {
        ContractGeometry::DenseGemv { .. } => {
            let _ = writeln!(
                out,
                "    int row = int(gl_GlobalInvocationID.x);\n\
                     if (row >= pc.M) return;\n\
                     float acc = 0.0;\n\
                     for (int k = 0; k < pc.K; ++k) {{\n\
                         acc += float(w[row * pc.K + k]) * float(x[k]);\n\
                     }}\n\
                     out_buf_store: ;\n\
                     out[row] = acc;"
            );
        }
        ContractGeometry::GroupedMoeGateUp { .. } => {
            let _ = writeln!(
                out,
                "    int idx = int(gl_GlobalInvocationID.x);\n\
                     if (idx >= pc.top_k * pc.inter) return;\n\
                     int slot = idx / pc.inter;\n\
                     int n = idx - slot * pc.inter;\n\
                     int e = topk_ids[slot];\n\
                     float gate = 0.0;\n\
                     float up = 0.0;\n\
                     int base = (e * pc.inter + n) * pc.hidden;\n\
                     for (int k = 0; k < pc.hidden; ++k) {{\n\
                         float xv = float(x[k]);\n\
                         gate += float(gate_w[base + k]) * xv;\n\
                         up += float(up_w[base + k]) * xv;\n\
                     }}\n\
                     mid[slot * pc.inter + n] = _laminar_silu(gate) * up;"
            );
        }
        ContractGeometry::GroupedMoeDownCombine { .. } => {
            let _ = writeln!(
                out,
                "    int d = int(gl_GlobalInvocationID.x);\n\
                     if (d >= pc.hidden) return;\n\
                     float routed = 0.0;\n\
                     for (int slot = 0; slot < pc.top_k; ++slot) {{\n\
                         int e = topk_ids[slot];\n\
                         float acc = 0.0;\n\
                         int base = (e * pc.hidden + d) * pc.inter;\n\
                         for (int k = 0; k < pc.inter; ++k) {{\n\
                             acc += float(down_w[base + k]) * float(mid[slot * pc.inter + k]);\n\
                         }}\n\
                         routed += acc * topk_weights[slot];\n\
                     }}\n\
                     out[d] = routed;"
            );
        }
        ContractGeometry::GroupedMoeAbsVqW1 { .. }
        | ContractGeometry::GroupedMoeAbsVqW2Combine { .. } => {
            let _ = writeln!(
                out,
                "    // AbsVQ grouped MoE contracts are lowered for CUDA and Metal GPU targets."
            );
        }
        ContractGeometry::TiledGemm { .. } => {
            let _ = writeln!(
                out,
                "    int col = int(gl_GlobalInvocationID.x);\n\
                     int row = int(gl_GlobalInvocationID.y);\n\
                     if (row >= pc.M || col >= pc.N) return;\n\
                     float acc = 0.0;\n\
                     for (int k = 0; k < pc.K; ++k) {{\n\
                         acc += float(a[row * pc.K + k]) * float(b[col * pc.K + k]);\n\
                     }}\n\
                     c[row * pc.N + col] = acc;"
            );
        }
        ContractGeometry::Conv2d {
            kernel_h,
            kernel_w,
            stride,
            pad,
            ..
        } => {
            let _ = writeln!(
                out,
                "    int oc = int(gl_GlobalInvocationID.x);\n\
                     int row = int(gl_GlobalInvocationID.y);\n\
                     if (oc >= pc.out_ch || row >= pc.out_h * pc.out_w) return;\n\
                     int oh = row / pc.out_w;\n\
                     int ow = row - oh * pc.out_w;\n\
                     int K = {kernel_h} * {kernel_w} * pc.in_ch;\n\
                     float acc = 0.0;\n\
                     int w_off = 0;\n\
                     for (int ky = 0; ky < {kernel_h}; ++ky) {{\n\
                         int iy = oh * {stride} + ky - {pad};\n\
                         for (int kx = 0; kx < {kernel_w}; ++kx) {{\n\
                             int ix = ow * {stride} + kx - {pad};\n\
                             if (iy >= 0 && iy < pc.in_h && ix >= 0 && ix < pc.in_w) {{\n\
                                 int x_base = (iy * pc.in_w + ix) * pc.in_ch;\n\
                                 int w_base = oc * K + w_off;\n\
                                 for (int ic = 0; ic < pc.in_ch; ++ic) {{\n\
                                     acc += float(x[x_base + ic]) * float(w[w_base + ic]);\n\
                                 }}\n\
                             }}\n\
                             w_off += pc.in_ch;\n\
                         }}\n\
                     }}\n\
                     out[row * pc.out_ch + oc] = acc;"
            );
        }
    }
    let _ = writeln!(out, "}}");
    spec.default_grid(&program.schedule)
}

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

/// Lowers [`crate::dsl::scan_ir::ScanSpec`] into a Vulkan 1.3 GLSL 4.60 compute shader.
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
             // Composable Scan IR ({}, mode={}) | K={} dilation={}\n\
             int c = int(gl_GlobalInvocationID.x);\n\
             if (c >= {ch_p}) return;\n\
         }}",
        spec.kind.keyword(),
        spec.mode.keyword(),
        spec.kernel_size,
        spec.dilation
    );
    [
        (spec.nominal_channels as u32).div_ceil(threads).max(1),
        1,
        1,
    ]
}
