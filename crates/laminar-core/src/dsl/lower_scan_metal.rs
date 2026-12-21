//! Apple Silicon Metal Shading Language (MSL 3.1) lowering for
//! [`crate::dsl::scan_ir::ScanSpec`].
//!
//! Lowers causal / dilated 1D convolutions (`Sequential`, `Parallel`, `UpdateStateOnly`,
//! `VerifyHistory`) and first-order linear state-decay recurrences into register-resident
//! MSL 3.1 compute kernels with inline [`crate::dsl::epilogue_expr::TileExpr`] epilogue DAGs.

use std::collections::BTreeMap;
use std::fmt::Write as _;

use crate::dsl::{
    codec::FormatCodec,
    epilogue_expr::TileParam,
    lower_contract_metal::emit_metal_epilogue_expr,
    scan_ir::{ScanExecMode, ScanKind, ScanSpec},
    spec::{KernelProgram, QuantEncoding},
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
    if spec.kind == ScanKind::DeltaRule {
        sig_parts.push("uint sg [[simdgroup_index_in_threadgroup]]".to_owned());
        sig_parts.push("uint lane [[thread_index_in_simdgroup]]".to_owned());
    }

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
        let rank = spec.householder_rank;
        let update_step = if rank == 1 {
            "h = fma(d_cur, h, x_cur);".to_owned()
        } else {
            let mut s = String::new();
            for j in 0..rank {
                let _ = write!(
                    s,
                    "{}h = fma(d_cur, h, x_cur * {:.6}f);",
                    if j == 0 { "" } else { " " },
                    1.0f32 / (rank as f32)
                );
            }
            s
        };
        let _ = writeln!(
            out,
            "    int c = int(gid.x);\n\
                 if (c >= {ch_p}) return;\n\
                 float h = {load_h};\n\
                 for (int r = 0; r < {rows_p}; ++r) {{\n\
                     size_t off = size_t(r) * size_t({ch_p}) + size_t(c);\n\
                     float x_cur = {load_x};\n\
                     float d_cur = {load_d};\n\
                     {update_step}\n\
                     float acc = h;\n\
                     {out_buf}[off] = {store_out};\n\
                 }}\n\
                 {st_buf}[c] = {store_h};\n\
             }}"
        );
        return [default_gx, 1, 1];
    }

    if spec.kind == ScanKind::DeltaRule {
        return emit_delta_rule_metal(out, spec, &buf_encs, &scalars);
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

        // Pointer-table indirect batched & GDN commit/verify modes are CUDA-specific;
        // on Metal emit a valid compile-clean stub preserving exact buffer bindings.
        ScanExecMode::BatchIndirect { .. }
        | ScanExecMode::BatchVerifyIndirect { .. }
        | ScanExecMode::VerifyRecord
        | ScanExecMode::CommitReplay
        | ScanExecMode::CommitReplayBatch
        | ScanExecMode::CommitReplayMultiSlot => {
            let _ = writeln!(
                out,
                "    (void)gid; (void)tgid; (void)tid; (void)p;\n\
                     // CUDA-specific indirect/commit-replay scan mode.\n\
                 }}"
            );
            [default_gx, 1, 1]
        }
        ScanExecMode::InPlaceSnapshots => {
            let w_buf = spec.weight_buf.as_deref().expect("validated weight");
            let w_enc = buf_encs.get(w_buf).copied().unwrap_or(QuantEncoding::Bf16);
            let st_buf = spec.state_buf.as_deref().expect("validated state");
            let hist_buf = spec.hist_buf.as_deref().expect("validated hist");
            let rows_p = format!("p.{}", spec.rows_param.as_deref().expect("validated rows"));
            let stride_p = spec
                .input_stride_param
                .as_deref()
                .map_or_else(|| ch_p.clone(), |s| format!("p.{s}"));
            let snap_p = spec
                .save_snapshots_param
                .as_deref()
                .map(|s| format!("p.{s}"));
            let load_w = decode_metal(w_enc, &format!("{w_buf}[w_base + ulong(i)]"));
            let load_s = decode_metal(st_enc, &format!("{st_buf}[s_base + ulong(i)]"));
            let load_x = decode_metal(in_enc, &format!("{in_buf}[idx]"));
            let dot_c = conv_dot_metal(k, dil, "x_cur");
            let ep_c = ep_expr_for("t", "idx");
            let store_in = encode_metal(in_enc, &ep_c);
            let store_s = encode_metal(st_enc, "s[i]");
            let snap_block = if let Some(sp) = snap_p {
                format!(
                    "        if ({sp} != 0u) {{\n\
                             ulong sb = ulong(t) * snap_stride + s_base;\n\
                             for (int i = 0; i < {st_len}; ++i) {hist_buf}[sb + ulong(i)] = s[i];\n\
                         }}\n"
                )
            } else {
                String::new()
            };
            let _ = writeln!(
                out,
                "    uint c = tgid.x * {threads}u + tid;\n\
                     if (c >= uint({ch_p})) return;\n\
                     ulong w_base = ulong(c) * {k}ul;\n\
                     float _sw[{k}];\n\
                     for (int i = 0; i < {k}; ++i) _sw[i] = {load_w};\n\
                     ulong s_base = ulong(c) * {st_len}ul;\n\
                     float s[{st_len}];\n\
                     for (int i = 0; i < {st_len}; ++i) s[i] = {load_s};\n\
                     ulong snap_stride = ulong({ch_p}) * {st_len}ul;\n\
                     for (uint t = 0u; t < uint({rows_p}); ++t) {{\n\
                         ulong idx = ulong(t) * ulong({stride_p}) + ulong(c);\n\
                         float x_cur = {load_x};\n\
                         float acc = {dot_c};\n\
                         for (int i = 0; i < {}; ++i) s[i] = s[i + 1];\n\
                         s[{}] = x_cur;\n\
                         {in_buf}[idx] = {store_in};\n\
                 {snap_block}\
                     }}\n\
                     for (int i = 0; i < {st_len}; ++i) {st_buf}[s_base + ulong(i)] = {store_s};\n\
                 }}",
                st_len - 1,
                st_len - 1
            );
            [default_gx, 1, 1]
        }
    }
}

/// Lowers [`ScanKind::DeltaRule`] (`householder_rank in 1..=4`, `state_enc in {F32, F16, Bf16, Fp8E4m3}`)
/// into a register-resident Apple Silicon MSL 3.1 recurrence kernel.
#[expect(
    clippy::too_many_lines,
    reason = "Emits exact parameterized Householder-r GDN/GDP recurrence across F32/F16/Bf16/Fp8E4m3 states on Metal."
)]
fn emit_delta_rule_metal(
    out: &mut String,
    spec: &ScanSpec,
    buf_encs: &BTreeMap<&str, QuantEncoding>,
    scalars: &[(&str, QuantEncoding)],
) -> [u32; 3] {
    if buf_encs.contains_key("b_in")
        || matches!(
            spec.mode,
            ScanExecMode::BatchIndirect { .. }
                | ScanExecMode::BatchVerifyIndirect { .. }
                | ScanExecMode::VerifyRecord
                | ScanExecMode::CommitReplay
                | ScanExecMode::CommitReplayBatch
                | ScanExecMode::CommitReplayMultiSlot
        )
    {
        let _ = writeln!(
            out,
            "    (void)gid; (void)tgid; (void)tid; (void)sg; (void)lane; (void)p;\n\
                 // Qwen 4 GDN CUDA-specific recurrence/verify/commit-replay kernel.\n\
             }}"
        );
        return [spec.nominal_channels.clamp(1, 256) as u32, 1, 1];
    }
    let rank = spec.householder_rank;
    let st_enc = spec.state_encoding();
    let in_buf = spec.input_buf.as_str();
    let decay_buf = spec.decay_buf.as_deref().expect("validated decay_buf");
    let st_buf = spec.state_buf.as_deref().expect("validated state_buf");
    let out_buf = spec.output_buf.as_deref().expect("validated output_buf");
    let heads_p = format!("p.{}", spec.channels_param);
    let rows_p = format!("p.{}", spec.rows_param.as_deref().expect("validated rows"));
    let has_buf = |n: &str| buf_encs.contains_key(n);
    let has_scalar = |n: &str| scalars.iter().any(|&(sn, _)| sn == n);

    let qk_dim_expr = if has_scalar("qk_head_dim") {
        "p.qk_head_dim"
    } else {
        "128u"
    };
    let v_dim_expr = if has_scalar("v_head_dim") {
        "p.v_head_dim"
    } else {
        "64u"
    };
    let nh_expr = if has_scalar("num_householder") {
        "p.num_householder"
    } else {
        &format!("{rank}u")
    };
    let qkv_stride_expr = if has_scalar("qkv_stride") {
        "p.qkv_stride"
    } else {
        "(q_dim + k_dim + n_heads_u * num_h_u * v_dim_u)"
    };
    let db_stride_expr = if has_scalar("decay_beta_stride") {
        "p.decay_beta_stride"
    } else {
        "(n_heads_u * (1u + num_h_u))"
    };
    let q_scale_expr = if has_scalar("q_scale") {
        "p.q_scale"
    } else {
        "0.08838834764831845f"
    };
    let a_val_expr = if has_buf("a_log") {
        "exp(a_log[head])"
    } else {
        "1.0f"
    };
    let dt_b_expr = if has_buf("dt_bias") {
        "dt_bias[head]"
    } else {
        "0.0f"
    };

    let (state_ptr_decl, load_s_stmt, store_s_stmt) = match st_enc {
        QuantEncoding::F16 => (
            format!("device half4* state_head = (device half4*)({st_buf} + ulong(head) * 64ul * 128ul);"),
            "s_reg[r] = float4(state_head[v_row * 32u + lane]);".to_owned(),
            "state_head[v_row * 32u + lane] = half4(s_reg[r]);".to_owned(),
        ),
        QuantEncoding::Bf16 => (
            format!("device bfloat4* state_head = (device bfloat4*)({st_buf} + ulong(head) * 64ul * 128ul);"),
            "s_reg[r] = float4(state_head[v_row * 32u + lane]);".to_owned(),
            "state_head[v_row * 32u + lane] = bfloat4(s_reg[r]);".to_owned(),
        ),
        QuantEncoding::Fp8E4m3 => (
            format!("device uchar4* state_head = (device uchar4*)({st_buf} + ulong(head) * 64ul * 128ul);"),
            "uchar4 raw_s = state_head[v_row * 32u + lane];\n\
             s_reg[r] = float4(::e4m3_to_f32(raw_s.x), ::e4m3_to_f32(raw_s.y), ::e4m3_to_f32(raw_s.z), ::e4m3_to_f32(raw_s.w));"
                .to_owned(),
            "state_head[v_row * 32u + lane] = uchar4(::f32_to_fp8_e4m3_bits(s_reg[r].x), ::f32_to_fp8_e4m3_bits(s_reg[r].y), ::f32_to_fp8_e4m3_bits(s_reg[r].z), ::f32_to_fp8_e4m3_bits(s_reg[r].w));"
                .to_owned(),
        ),
        _ => (
            format!("device float4* state_head = (device float4*)({st_buf} + ulong(head) * 64ul * 128ul);"),
            "s_reg[r] = state_head[v_row * 32u + lane];".to_owned(),
            "state_head[v_row * 32u + lane] = s_reg[r];".to_owned(),
        ),
    };

    let _ = writeln!(
        out,
        "    (void)gid;\n\
             uint head = tgid.x;\n\
             uint sg_id = sg;\n\
             uint n_heads_u = uint({heads_p});\n\
             if (head >= n_heads_u) return;\n\
             uint qk_dim_u = uint({qk_dim_expr});\n\
             uint v_dim_u = uint({v_dim_expr});\n\
             uint num_h_u = uint({nh_expr});\n\
             uint q_dim = n_heads_u * qk_dim_u;\n\
             uint k_dim = n_heads_u * num_h_u * qk_dim_u;\n\
             uint out_dim = n_heads_u * v_dim_u;\n\
             {state_ptr_decl}\n\
             float4 s_reg[16];\n\
             for (uint r = 0u; r < 16u; ++r) {{\n\
                 uint v_row = sg_id + r * 4u;\n\
                 {load_s_stmt}\n\
             }}\n\
             float a_val = {a_val_expr};\n\
             float dt_b = {dt_b_expr};\n\
             threadgroup float tg_q[128];\n\
             threadgroup float tg_k[{rank}][128];\n\
             threadgroup float tg_v[{rank}][64];\n\
             threadgroup float tg_q_sq[4];\n\
             threadgroup float tg_k_sq[{rank}][4];\n\
             for (uint t = 0u; t < uint({rows_p}); ++t) {{\n\
                 device const bfloat* row_qkv = {in_buf} + ulong(t) * ulong({qkv_stride_expr});\n\
                 device const bfloat* row_db = {decay_buf} + ulong(t) * ulong({db_stride_expr});\n\
                 float q_elem = float(row_qkv[head * 128u + tid]);\n\
                 float q_sq = simd_sum(q_elem * q_elem);\n\
                 if (lane == 0u) tg_q_sq[sg_id] = q_sq;\n\
                 float k_elem[{rank}];\n\
                 for (uint j = 0u; j < {rank}u; ++j) {{\n\
                     k_elem[j] = float(row_qkv[q_dim + (head * {rank}u + j) * 128u + tid]);\n\
                     float k_sq = simd_sum(k_elem[j] * k_elem[j]);\n\
                     if (lane == 0u) tg_k_sq[j][sg_id] = k_sq;\n\
                     if (tid < 64u) tg_v[j][tid] = float(row_qkv[q_dim + k_dim + (head * {rank}u + j) * 64u + tid]);\n\
                 }}\n\
                 threadgroup_barrier(mem_flags::mem_threadgroup);\n\
                 float q_tot = tg_q_sq[0] + tg_q_sq[1] + tg_q_sq[2] + tg_q_sq[3];\n\
                 tg_q[tid] = q_elem * rsqrt(q_tot + 1e-6f) * ({q_scale_expr});\n\
                 for (uint j = 0u; j < {rank}u; ++j) {{\n\
                     float k_tot = tg_k_sq[j][0] + tg_k_sq[j][1] + tg_k_sq[j][2] + tg_k_sq[j][3];\n\
                     tg_k[j][tid] = k_elem[j] * rsqrt(k_tot + 1e-6f);\n\
                 }}\n\
                 threadgroup_barrier(mem_flags::mem_threadgroup);\n\
                 float decay_logit = float(row_db[head]);\n\
                 float g = exp(-a_val * ::softplus_f32(decay_logit + dt_b));"
    );
    for j in 0..rank {
        let _ = writeln!(
            out,
            "        float beta{j} = ::sigmoid_f32(float(row_db[n_heads_u + head * {rank}u + {j}u]));\n\
                     float4 k{j} = *(threadgroup float4*)(&tg_k[{j}][lane * 4u]);"
        );
    }
    let _ = writeln!(
        out,
        "        float4 qv = *(threadgroup float4*)(&tg_q[lane * 4u]);\n\
                 for (uint r = 0u; r < 16u; ++r) {{\n\
                     uint v_row = sg_id + r * 4u;\n\
                     float4 s = s_reg[r] * g;"
    );
    for j in 0..rank {
        let _ = writeln!(
            out,
            "            float d{j} = simd_sum(s.x * k{j}.x + s.y * k{j}.y + s.z * k{j}.z + s.w * k{j}.w);\n\
                         s += (beta{j} * (tg_v[{j}][v_row] - d{j})) * k{j};"
        );
    }
    let snap_store = if let Some(ref hb) = spec.hist_buf {
        if has_scalar("save_snapshots") {
            format!(
                "            if (p.save_snapshots != 0u) {{\n\
                                 ulong snap_head = (ulong(t) * ulong(n_heads_u) + ulong(head)) * 64ul * 128ul;\n\
                                 ((device float4*)({hb} + snap_head))[v_row * 32u + lane] = s;\n\
                             }}\n"
            )
        } else {
            String::new()
        }
    } else {
        String::new()
    };
    let _ = writeln!(
        out,
        "            s_reg[r] = s;\n\
                     float y_val = simd_sum(s.x * qv.x + s.y * qv.y + s.z * qv.z + s.w * qv.w);\n\
                     if (lane == 0u) {{\n\
                         {out_buf}[ulong(t) * ulong(out_dim) + head * 64u + v_row] = bfloat(y_val);\n\
                     }}\n\
         {snap_store}\
                 }}\n\
                 threadgroup_barrier(mem_flags::mem_threadgroup);\n\
             }}\n\
             for (uint r = 0u; r < 16u; ++r) {{\n\
                 uint v_row = sg_id + r * 4u;\n\
                 {store_s_stmt}\n\
             }}\n\
         }}"
    );
    [spec.nominal_channels.clamp(1, 256) as u32, 1, 1]
}
