//! Apple Silicon Metal Shading Language (MSL 3.1) ABI stub for CUDA-specific indirect,
//! nullable-branch-parent, and Qwen4 GDN commit-replay [`crate::dsl::scan_ir::ScanSpec`] modes.
//!
//! All portable `ScanSpec` families (`LinearRecurrence`, `CausalConv1d` `Sequential` /
//! `Parallel` / `UpdateStateOnly` / `VerifyHistory` / `InPlaceSnapshots`, and `DeltaRule`
//! `Sequential` rank `1..=4` across `F32`/`F16`/`Bf16`/`Fp8E4m3`) now lower universally via
//! `BlockIr` (`try_lower_to_block_ir` -> `emit_block_metal.rs`).

use std::fmt::Write as _;

use crate::dsl::{
    epilogue_expr::TileParam,
    scan_ir::{ScanKind, ScanSpec},
    spec::{KernelProgram, QuantEncoding},
};

/// Emits a compile-clean MSL 3.1 ABI stub for CUDA-specific indirect/commit-replay `ScanSpec`s.
pub fn emit_scan_metal(
    out: &mut String,
    sym: &str,
    spec: &ScanSpec,
    program: &KernelProgram,
) -> [u32; 3] {
    let threads = program.schedule.block_threads.max(32);
    let mut buffers: Vec<(&str, QuantEncoding, bool)> = Vec::new();
    let mut scalars: Vec<(&str, QuantEncoding)> = Vec::new();
    for p in &spec.params {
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

    let _ = writeln!(
        out,
        "\n// CUDA-specific indirect/commit-replay Scan IR ({}, mode={}) Metal ABI stub",
        spec.kind.keyword(),
        spec.mode.keyword(),
    );
    let _ = writeln!(out, "struct {sym}_params {{");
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
    sig_parts.push("uint3 gid [[thread_position_in_grid]]".to_owned());
    sig_parts.push("uint3 tgid [[threadgroup_position_in_grid]]".to_owned());
    sig_parts.push("uint tid [[thread_index_in_threadgroup]]".to_owned());

    let _ = writeln!(
        out,
        "kernel void {sym}(\n    {}\n) {{\n\
             (void)gid; (void)tgid; (void)tid; (void)p;\n\
             // CUDA-specific indirect / nullable-branch / GDN commit-replay scan mode.\n\
         }}",
        sig_parts.join(",\n    ")
    );

    if spec.kind == ScanKind::DeltaRule {
        [spec.nominal_channels.clamp(1, 256) as u32, 1, 1]
    } else {
        [
            (spec.nominal_channels as u32).div_ceil(threads).max(1),
            1,
            1,
        ]
    }
}
