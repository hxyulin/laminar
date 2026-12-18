//! Apple Silicon Metal Shading Language (MSL 3.1) lowering for
//! [`crate::dsl::scan_ir::ScanSpec`].
//!
//! Lowers causal / dilated 1D convolutions (`Sequential`, `Parallel`, `UpdateStateOnly`,
//! `VerifyHistory`) and first-order linear state-decay recurrences into register-resident
//! MSL 3.1 compute kernels with inline [`TileExpr`] epilogue DAGs.

use std::collections::BTreeMap;
use std::fmt::Write as _;

use crate::dsl::{
    codec::FormatCodec,
    lower_contract_metal::emit_metal_epilogue_expr,
    scan_ir::{ScanExecMode, ScanKind, ScanSpec},
    spec::{KernelProgram, QuantEncoding},
    tile_ir::TileParam,
};

fn decode_metal(enc: QuantEncoding, raw: &str) -> String {
    FormatCodec::for_encoding(enc)
        .map_or_else(|| format!("float({raw})"), |c| c.metal_decode_scalar(raw))
}

fn encode_metal(enc: QuantEncoding, val: &str) -> String {
    FormatCodec::for_encoding(enc).map_or_else(
        || format!("{}({val})", enc.metal_storage_type()),
        |c| c.metal_encode_scalar(val),
    )
}

fn conv_dot_metal(k: usize, dilation: usize, x_var: &str) -> String {
    let mut expr = format!("(_sw[{}] * {x_var})", k - 1);
    for tap in (0..(k - 1)).rev() {
        let s_idx = tap * dilation;
        expr = format!("fma(_sw[{tap}], s[{s_idx}], {expr})");
    }
    expr
}

/// Emits a [`ScanSpec`] as an Apple Silicon Metal `kernel void` function into `out`.
///
/// Returns the default threadgroup dispatch grid `[gx, gy, gz]`.
#[expect(
    clippy::too_many_lines,
    reason = "Lowers CausalConv1d and LinearRecurrence ScanSpec descriptors to MSL 3.1 across scan execution modes."
)]
pub fn emit_scan_metal(
    out: &mut String,
    sym: &str,
    spec: &ScanSpec,
    program: &KernelProgram,
) -> [u32; 3] {
    let sched = &program.schedule;
    let threads = sched.block_threads.max(32);
    let buf_encs: BTreeMap<&str, QuantEncoding> = spec
        .params
        .iter()
        .filter_map(|p| match p {
            TileParam::Buffer { name, encoding, .. } => Some((name.as_str(), *encoding)),
            TileParam::Scalar { .. } => None,
        })
        .collect();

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
        "\n// Composable Scan IR ({}, mode={}) | K={} dilation={} | Apple Silicon MSL 3.1",
        spec.kind.keyword(),
        spec.mode.keyword(),
        spec.kernel_size,
        spec.dilation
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

    let mut sig_parts = Vec::with_capacity(buffers.len() + 3);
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

    let in_buf = spec.input_buf.as_str();
    let in_enc = spec.primary_encoding();
    let out_enc = spec.output_encoding();
    let st_enc = spec.state_encoding();
    let ch_p = format!("p.{}", spec.channels_param);
    let k = spec.kernel_size;
    let dil = spec.dilation;
    let st_len = spec.state_len();
    let default_gx = (spec.nominal_channels as u32).div_ceil(threads).max(1);

    let mut acc_map = BTreeMap::new();
    acc_map.insert("acc", "acc");
    let ep_expr_for = |row_c: &str, off_c: &str| -> String {
        if let Some(ref ep) = spec.epilogue {
            emit_metal_epilogue_expr(ep, &acc_map, &buf_encs, &scalars, row_c, "0u", off_c)
        } else {
            "acc".to_owned()
        }
    };

    let _ = writeln!(
        out,
        "kernel void {sym}(\n    {}\n) {{",
        sig_parts.join(",\n    ")
    );

    if spec.kind == ScanKind::LinearRecurrence {
        let decay_buf = spec.decay_buf.as_deref().expect("validated decay_buf");
        let decay_enc = buf_encs
            .get(decay_buf)
            .copied()
            .unwrap_or(QuantEncoding::F32);
        let st_buf = spec.state_buf.as_deref().expect("validated state_buf");
        let out_buf = spec.output_buf.as_deref().expect("validated output_buf");
        let rows_p = format!("p.{}", spec.rows_param.as_deref().expect("validated rows"));
        let ep_c = ep_expr_for("r", "off");
        let load_h = decode_metal(st_enc, &format!("{st_buf}[c]"));
        let load_x = decode_metal(in_enc, &format!("{in_buf}[off]"));
        let load_d = decode_metal(decay_enc, &format!("{decay_buf}[off]"));
        let store_out = encode_metal(out_enc, &ep_c);
        let store_h = encode_metal(st_enc, "h");
        let _ = writeln!(
            out,
            "    int c = int(gid.x);\n\
                 if (c >= {ch_p}) return;\n\
                 float h = {load_h};\n\
                 for (int r = 0; r < {rows_p}; ++r) {{\n\
                     size_t off = size_t(r) * size_t({ch_p}) + size_t(c);\n\
                     float x_cur = {load_x};\n\
                     float d_cur = {load_d};\n\
                     h = fma(d_cur, h, x_cur);\n\
                     float acc = h;\n\
                     {out_buf}[off] = {store_out};\n\
                 }}\n\
                 {st_buf}[c] = {store_h};\n\
             }}"
        );
        return [default_gx, 1, 1];
    }

    match spec.mode {
        ScanExecMode::Sequential => {
            let w_buf = spec.weight_buf.as_deref().expect("validated weight");
            let w_enc = buf_encs.get(w_buf).copied().unwrap_or(QuantEncoding::Bf16);
            let st_buf = spec.state_buf.as_deref().expect("validated state");
            let out_buf = spec.output_buf.as_deref().expect("validated output");
            let rows_p = format!("p.{}", spec.rows_param.as_deref().expect("validated rows"));
            let ep_c = ep_expr_for("r", "off");
            let dot_c = conv_dot_metal(k, dil, "x_cur");
            let load_st = decode_metal(
                st_enc,
                &format!("{st_buf}[size_t(i) * size_t({ch_p}) + size_t(c)]"),
            );
            let load_x = decode_metal(in_enc, &format!("{in_buf}[off]"));
            let store_out = encode_metal(out_enc, &ep_c);
            let store_st = encode_metal(st_enc, "s[i]");

            let _ = writeln!(
                out,
                "    int c = int(gid.x);\n\
                     if (c >= {ch_p}) return;\n\
                     float _sw[{k}];"
            );
            for i in 0..k {
                let dec_w = decode_metal(w_enc, &format!("{w_buf}[size_t(c) * {k}u + {i}u]"));
                let _ = writeln!(out, "    _sw[{i}] = {dec_w};");
            }
            let _ = writeln!(
                out,
                "    float s[{st_len}];\n\
                     for (int i = 0; i < {st_len}; ++i) s[i] = {load_st};\n\
                     for (int r = 0; r < {rows_p}; ++r) {{\n\
                         size_t off = size_t(r) * size_t({ch_p}) + size_t(c);\n\
                         float x_cur = {load_x};\n\
                         float acc = {dot_c};\n\
                         {out_buf}[off] = {store_out};\n\
                         for (int i = 0; i < {}; ++i) s[i] = s[i + 1];\n\
                         s[{}] = x_cur;\n\
                     }}\n\
                     for (int i = 0; i < {st_len}; ++i) {{\n\
                         {st_buf}[size_t(i) * size_t({ch_p}) + size_t(c)] = {store_st};\n\
                     }}\n\
                 }}",
                st_len - 1,
                st_len - 1
            );
            [default_gx, 1, 1]
        }

        ScanExecMode::Parallel { rows_per_block } => {
            let w_buf = spec.weight_buf.as_deref().expect("validated weight");
            let w_enc = buf_encs.get(w_buf).copied().unwrap_or(QuantEncoding::Bf16);
            let st_buf = spec.state_buf.as_deref().expect("validated state");
            let out_buf = spec.output_buf.as_deref().expect("validated output");
            let rows_p = format!("p.{}", spec.rows_param.as_deref().expect("validated rows"));
            let ep_c = ep_expr_for("r", "off");
            let load_st = decode_metal(
                st_enc,
                &format!("{st_buf}[size_t(idx + {st_len}) * size_t({ch_p}) + size_t(c)]"),
            );
            let load_in = decode_metal(
                in_enc,
                &format!("{in_buf}[size_t(idx) * size_t({ch_p}) + size_t(c)]"),
            );
            let load_x = decode_metal(in_enc, &format!("{in_buf}[off]"));
            let store_out = encode_metal(out_enc, &ep_c);

            let _ = writeln!(
                out,
                "    constexpr int kRowsPerBlock = {rows_per_block};\n\
                     int r_base = int(tgid.x) * kRowsPerBlock;\n\
                     int c = int(tgid.y) * {threads} + int(tid);\n\
                     if (r_base >= {rows_p} || c >= {ch_p}) return;\n\
                     int r_end = min({rows_p}, r_base + kRowsPerBlock);\n\
                     float _sw[{k}];"
            );
            for i in 0..k {
                let dec_w = decode_metal(w_enc, &format!("{w_buf}[size_t(c) * {k}u + {i}u]"));
                let _ = writeln!(out, "    _sw[{i}] = {dec_w};");
            }
            let mut dot = format!("(_sw[{}] * x_cur)", k - 1);
            for tap in (0..(k - 1)).rev() {
                let lag = (k - 1 - tap) * dil;
                dot = format!("fma(_sw[{tap}], t_{tap}, {dot})");
                let _ = writeln!(out, "    // tap {tap} lag {lag}");
            }
            let _ = writeln!(out, "    for (int r = r_base; r < r_end; ++r) {{");
            for tap in 0..(k - 1) {
                let lag = (k - 1 - tap) * dil;
                let _ = writeln!(
                    out,
                    "        int idx_{tap} = r - {lag};\n\
                         float t_{tap} = (idx_{tap} < 0) ? ({}) : ({});",
                    load_st.replace("idx", &format!("idx_{tap}")),
                    load_in.replace("idx", &format!("idx_{tap}"))
                );
            }
            let _ = writeln!(
                out,
                "        size_t off = size_t(r) * size_t({ch_p}) + size_t(c);\n\
                         float x_cur = {load_x};\n\
                         float acc = {dot};\n\
                         {out_buf}[off] = {store_out};\n\
                     }}\n\
                 }}"
            );
            let gx = (spec.nominal_rows as u32).div_ceil(rows_per_block).max(1);
            [gx, default_gx, 1]
        }

        ScanExecMode::UpdateStateOnly => {
            let st_buf = spec.state_buf.as_deref().expect("validated state");
            let rows_p = format!("p.{}", spec.rows_param.as_deref().expect("validated rows"));
            let st_ty = st_enc.metal_storage_type();
            let _ = writeln!(
                out,
                "    int c = int(gid.x);\n\
                     if (c >= {ch_p}) return;\n\
                     {st_ty} s[{st_len}];\n\
                     for (int t = 0; t < {st_len}; ++t) {{\n\
                         int src = {rows_p} - {st_len} + t;\n\
                         s[t] = (src < 0)\n\
                             ? {st_buf}[size_t(src + {st_len}) * size_t({ch_p}) + size_t(c)]\n\
                             : {in_buf}[size_t(src) * size_t({ch_p}) + size_t(c)];\n\
                     }}\n\
                     for (int t = 0; t < {st_len}; ++t) {{\n\
                         {st_buf}[size_t(t) * size_t({ch_p}) + size_t(c)] = s[t];\n\
                     }}\n\
                 }}"
            );
            [default_gx, 1, 1]
        }

        ScanExecMode::VerifyHistory => {
            let w_buf = spec.weight_buf.as_deref().expect("validated weight");
            let w_enc = buf_encs.get(w_buf).copied().unwrap_or(QuantEncoding::Bf16);
            let st_buf = spec.state_buf.as_deref().expect("validated state");
            let hist_buf = spec.hist_buf.as_deref().expect("validated hist");
            let hist_enc = buf_encs.get(hist_buf).copied().unwrap_or(st_enc);
            let out_buf = spec.output_buf.as_deref().expect("validated output");
            let rows_p = format!("p.{}", spec.rows_param.as_deref().expect("validated rows"));
            let ep_c = ep_expr_for("r", "off");
            let dot_c = conv_dot_metal(k, dil, "x_cur");
            let load_st = decode_metal(
                st_enc,
                &format!("{st_buf}[size_t(i) * size_t({ch_p}) + size_t(c)]"),
            );
            let load_x = decode_metal(in_enc, &format!("{in_buf}[off]"));
            let store_out = encode_metal(out_enc, &ep_c);
            let store_hist = encode_metal(hist_enc, "s[i]");

            let _ = writeln!(
                out,
                "    int c = int(gid.x);\n\
                     if (c >= {ch_p}) return;\n\
                     float _sw[{k}];"
            );
            for i in 0..k {
                let dec_w = decode_metal(w_enc, &format!("{w_buf}[size_t(c) * {k}u + {i}u]"));
                let _ = writeln!(out, "    _sw[{i}] = {dec_w};");
            }
            let _ = writeln!(
                out,
                "    float s[{st_len}];\n\
                     for (int i = 0; i < {st_len}; ++i) s[i] = {load_st};\n\
                     size_t hist_stride = size_t({st_len}) * size_t({ch_p});\n\
                     for (int r = 0; r < {rows_p}; ++r) {{\n\
                         size_t off = size_t(r) * size_t({ch_p}) + size_t(c);\n\
                         float x_cur = {load_x};\n\
                         float acc = {dot_c};\n\
                         {out_buf}[off] = {store_out};\n\
                         for (int i = 0; i < {}; ++i) s[i] = s[i + 1];\n\
                         s[{}] = x_cur;\n\
                         for (int i = 0; i < {st_len}; ++i) {{\n\
                             {hist_buf}[size_t(r) * hist_stride + size_t(i) * size_t({ch_p}) + size_t(c)] = {store_hist};\n\
                         }}\n\
                     }}\n\
                 }}",
                st_len - 1,
                st_len - 1
            );
            [default_gx, 1, 1]
        }

        // Pointer-table indirect batched modes are CUDA-specific (raw u64 GPU pointers);
        // on Metal emit a valid compile-clean stub preserving exact buffer bindings.
        ScanExecMode::BatchIndirect { .. } | ScanExecMode::BatchVerifyIndirect { .. } => {
            let _ = writeln!(
                out,
                "    (void)gid; (void)tgid; (void)tid; (void)p;\n\
                     // Pointer-table indirect batched scan uses raw 64-bit device pointers (CUDA-only).\n\
                 }}"
            );
            [default_gx, 1, 1]
        }
    }
}
