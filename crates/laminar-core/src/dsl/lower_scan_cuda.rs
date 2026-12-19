//! Zero-overhead CUDA C++ lowering for [`crate::dsl::scan_ir::ScanSpec`].
//!
//! Lowers causal/dilated 1D convolutions and first-order linear state-decay recurrences
//! across all 6 [`ScanExecMode`]s (`Sequential`, `Parallel`, `UpdateStateOnly`, `VerifyHistory`,
//! `BatchIndirect`, `BatchVerifyIndirect`) with:
//! - Exact C ABI preservation (`params: Vec<TileParam>`)
//! - Strict PDL `__restrict__` hygiene and read-only weight preload ahead of `pdl_wait()`
//! - Vectorized 8-channel `uint4` fast paths for BF16 `dilation == 1, kernel_size == 4` SiLU scans
//! - Inline [`TileExpr`] epilogue DAG emission
//! - Guaranteed 0 register spills and 0 B local stack frame on `sm_120a` and `sm_89`

use std::collections::BTreeMap;
use std::fmt::Write as _;

use crate::dsl::{
    codec::FormatCodec,
    lower_contract_cuda::emit_cuda_epilogue_expr,
    scan_ir::{ScanExecMode, ScanKind, ScanSpec},
    schedule::{PdlTrigger, ReduceScope, TargetArch, TileSchedule},
    spec::{KernelProgram, QuantEncoding},
    tile_ir::{TileExpr, TileParam, TileUnaryOp},
};

fn format_cuda_signature(params: &[TileParam], pdl_enabled: bool) -> String {
    params
        .iter()
        .map(|p| match p {
            TileParam::Buffer {
                name,
                role,
                encoding,
                read_only,
                ..
            } => {
                let c_ty = encoding.cuda_storage_type();
                let const_q = if *read_only { "const " } else { "" };
                let restrict_q = if role.allows_cuda_restrict(pdl_enabled) {
                    " __restrict__"
                } else {
                    ""
                };
                format!("{const_q}{c_ty}*{restrict_q} {name}")
            }
            TileParam::Scalar { name, encoding } => {
                let c_ty = match encoding {
                    QuantEncoding::I32 => "int",
                    other => other.cuda_storage_type(),
                };
                format!("{c_ty} {name}")
            }
        })
        .collect::<Vec<_>>()
        .join(",\n    ")
}

fn attrs_for(sched: &TileSchedule, is_sm89: bool) -> String {
    let cluster = if is_sm89 {
        String::new()
    } else if let ReduceScope::Cluster { size } = sched.reduce_scope {
        if size > 8 {
            format!("SIPHON_CLUSTER16_DIMS({size}) ")
        } else {
            format!("SIPHON_CLUSTER_DIMS({size}) ")
        }
    } else {
        String::new()
    };
    let threads = sched.block_threads.max(32);
    if sched.occupancy.min_blocks_per_sm > 0 {
        format!(
            "{cluster}__launch_bounds__({}, {})",
            threads, sched.occupancy.min_blocks_per_sm
        )
    } else {
        format!("{cluster}__launch_bounds__({threads})")
    }
}

fn is_pure_silu_acc(epilogue: Option<&TileExpr>) -> bool {
    matches!(
        epilogue,
        Some(TileExpr::Unary {
            op: TileUnaryOp::Silu,
            operand,
        }) if matches!(operand.as_ref(), TileExpr::Var(v) if v == "acc")
    )
}

fn is_weight_ro(spec: &ScanSpec, buf_name: &str) -> bool {
    spec.params.iter().any(|p| {
        matches!(
            p,
            TileParam::Buffer { name, role, .. }
                if name == buf_name && role.safe_before_pdl_wait()
        )
    })
}

fn decode_expr(enc: QuantEncoding, raw: &str) -> String {
    FormatCodec::for_encoding(enc).map_or_else(
        || format!("static_cast<float>({raw})"),
        |c| c.cuda_decode_scalar(raw),
    )
}

fn encode_expr(enc: QuantEncoding, val: &str) -> String {
    FormatCodec::for_encoding(enc).map_or_else(
        || format!("static_cast<{}>({val})", enc.cuda_storage_type()),
        |c| c.cuda_encode_scalar(val),
    )
}

fn conv_dot_expr(k: usize, dilation: usize, x_var: &str) -> String {
    // Nested FMA matching exact Siphon GDN & PLE tap evaluation order:
    // fmaf(_sw[0], s[0], fmaf(_sw[1], s[d], ..., _sw[k-1] * x_cur))
    let mut expr = format!("(_sw[{}] * {x_var})", k - 1);
    for tap in (0..(k - 1)).rev() {
        let s_idx = tap * dilation;
        expr = format!("fmaf(_sw[{tap}], s[{s_idx}], {expr})");
    }
    expr
}

fn conv_dot_tap_fn(k: usize, dilation: usize, row_var: &str, x_var: &str) -> String {
    let mut expr = format!("(_sw[{}] * {x_var})", k - 1);
    for tap in (0..(k - 1)).rev() {
        let lag = (k - 1 - tap) * dilation;
        expr = format!("fmaf(_sw[{tap}], tap({row_var} - {lag}), {expr})");
    }
    expr
}

/// Emits a [`ScanSpec`] as a zero-overhead CUDA `__global__` kernel into `out`.
///
/// Returns the default launch grid `[gx, gy, gz]`.
#[expect(
    clippy::too_many_lines,
    reason = "Lowers CausalConv1d and LinearRecurrence across all 6 ScanExecMode variants with vectorized fast paths and PDL."
)]
pub fn emit_scan_cuda(
    out: &mut String,
    sym: &str,
    spec: &ScanSpec,
    program: &KernelProgram,
    arch: TargetArch,
    is_sm89: bool,
    pdl_enabled: bool,
) -> [u32; 3] {
    let sched = &program.schedule;
    let threads = sched.block_threads.max(32);
    let sig = format_cuda_signature(&spec.params, pdl_enabled);
    let attrs = attrs_for(sched, is_sm89);
    let buf_encs: BTreeMap<&str, QuantEncoding> = spec
        .params
        .iter()
        .filter_map(|p| match p {
            TileParam::Buffer { name, encoding, .. } => Some((name.as_str(), *encoding)),
            TileParam::Scalar { .. } => None,
        })
        .collect();
    let emit_trigger = arch.has_hopper_isa() && sched.pdl.trigger != PdlTrigger::None;

    let _ = writeln!(
        out,
        "\n// Composable Scan IR ({}, mode={}) | K={} dilation={} | Input: {}",
        spec.kind.keyword(),
        spec.mode.keyword(),
        spec.kernel_size,
        spec.dilation,
        spec.primary_encoding()
    );
    let _ = writeln!(
        out,
        "extern \"C\" __global__ {attrs}\nvoid {sym}(\n    {sig}\n) {{"
    );

    let in_buf = spec.input_buf.as_str();
    let in_enc = spec.primary_encoding();
    let out_enc = spec.output_encoding();
    let st_enc = spec.state_encoding();
    let ch_p = spec.channels_param.as_str();
    let k = spec.kernel_size;
    let dil = spec.dilation;
    let st_len = spec.state_len();

    let mut acc_map = BTreeMap::new();
    acc_map.insert("acc", "acc");
    let ep_expr_for = |row_c: &str, off_c: &str| -> String {
        if let Some(ref ep) = spec.epilogue {
            emit_cuda_epilogue_expr(ep, &acc_map, &buf_encs, row_c, "0", off_c)
        } else {
            "acc".to_owned()
        }
    };

    let default_gx = (spec.nominal_channels as u32).div_ceil(threads).max(1);

    match spec.kind {
        ScanKind::LinearRecurrence => {
            let decay_buf = spec.decay_buf.as_deref().expect("validated decay_buf");
            let decay_enc = buf_encs
                .get(decay_buf)
                .copied()
                .unwrap_or(QuantEncoding::F32);
            let st_buf = spec.state_buf.as_deref().expect("validated state_buf");
            let out_buf = spec.output_buf.as_deref().expect("validated output_buf");
            let rows_p = spec.rows_param.as_deref().expect("validated rows_param");
            let ep_c = ep_expr_for("r", "off");
            let _ = writeln!(
                out,
                "    const int c = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + static_cast<int>(threadIdx.x);\n\
                     if (c >= {ch_p}) return;"
            );
            if pdl_enabled {
                let _ = writeln!(out, "    siphon_dsl::pdl_wait();");
                if emit_trigger && matches!(sched.pdl.trigger, PdlTrigger::EarlyStage(_)) {
                    let _ = writeln!(out, "    siphon_dsl::pdl_trigger();");
                }
            }
            let load_h = decode_expr(st_enc, &format!("{st_buf}[c]"));
            let load_x = decode_expr(in_enc, &format!("{in_buf}[off]"));
            let load_d = decode_expr(decay_enc, &format!("{decay_buf}[off]"));
            let store_out = encode_expr(out_enc, &ep_c);
            let store_h = encode_expr(st_enc, "h");
            let rank = spec.householder_rank;
            let update_step = if rank == 1 {
                "h = fmaf(d_cur, h, x_cur);".to_owned()
            } else {
                let mut s = String::new();
                for j in 0..rank {
                    let _ = write!(
                        s,
                        "{}h = fmaf(d_cur, h, x_cur * {:.6}f);",
                        if j == 0 { "" } else { " " },
                        1.0f32 / (rank as f32)
                    );
                }
                s
            };
            let _ = writeln!(
                out,
                "    float h = {load_h};\n\
                     for (int r = 0; r < {rows_p}; ++r) {{\n\
                         const size_t off = static_cast<size_t>(r) * static_cast<size_t>({ch_p}) + static_cast<size_t>(c);\n\
                         const float x_cur = {load_x};\n\
                         const float d_cur = {load_d};\n\
                         {update_step}\n\
                         const float acc = h;\n\
                         {out_buf}[off] = {store_out};\n\
                     }}\n\
                     {st_buf}[c] = {store_h};"
            );
            if pdl_enabled && emit_trigger && matches!(sched.pdl.trigger, PdlTrigger::AfterStore) {
                let _ = writeln!(out, "    siphon_dsl::pdl_trigger();");
            }
            let _ = writeln!(out, "}}");
            return [default_gx, 1, 1];
        }
        ScanKind::DeltaRule => {
            let is_qwen4_gdn = buf_encs.contains_key("b_in")
                || matches!(
                    spec.mode,
                    ScanExecMode::BatchIndirect { .. }
                        | ScanExecMode::BatchVerifyIndirect { .. }
                        | ScanExecMode::VerifyRecord
                        | ScanExecMode::CommitReplay
                        | ScanExecMode::CommitReplayBatch
                        | ScanExecMode::CommitReplayMultiSlot
                );
            if is_qwen4_gdn {
                return super::lower_scan_cuda_gdn::emit_qwen4_gdn_delta_cuda(
                    out,
                    spec,
                    pdl_enabled,
                    sched,
                );
            }
            return emit_delta_rule_cuda(out, spec, &buf_encs, pdl_enabled, emit_trigger, sched);
        }
        ScanKind::CausalConv1d => {}
    }

    match spec.mode {
        ScanExecMode::Sequential => {
            let w_buf = spec.weight_buf.as_deref().expect("validated weight");
            let w_enc = buf_encs.get(w_buf).copied().unwrap_or(QuantEncoding::Bf16);
            let st_buf = spec.state_buf.as_deref().expect("validated state");
            let out_buf = spec.output_buf.as_deref().expect("validated output");
            let rows_p = spec.rows_param.as_deref().expect("validated rows");
            let ep_c = ep_expr_for("r", "off");
            let dot_c = conv_dot_expr(k, dil, "x_cur");

            let _ = writeln!(
                out,
                "    const int c = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + static_cast<int>(threadIdx.x);\n\
                     if (c >= {ch_p}) return;\n\
                     float _sw[{k}];"
            );
            let w_preload = pdl_enabled && is_weight_ro(spec, w_buf);
            if w_preload {
                for i in 0..k {
                    let dec_w = decode_expr(
                        w_enc,
                        &format!("{w_buf}[static_cast<size_t>(c) * {k} + {i}]"),
                    );
                    let _ = writeln!(out, "    _sw[{i}] = {dec_w};");
                }
                let _ = writeln!(out, "    siphon_dsl::pdl_wait();");
                if emit_trigger && matches!(sched.pdl.trigger, PdlTrigger::EarlyStage(_)) {
                    let _ = writeln!(out, "    siphon_dsl::pdl_trigger();");
                }
            } else {
                if pdl_enabled {
                    let _ = writeln!(out, "    siphon_dsl::pdl_wait();");
                    if emit_trigger && matches!(sched.pdl.trigger, PdlTrigger::EarlyStage(_)) {
                        let _ = writeln!(out, "    siphon_dsl::pdl_trigger();");
                    }
                }
                for i in 0..k {
                    let dec_w = decode_expr(
                        w_enc,
                        &format!("{w_buf}[static_cast<size_t>(c) * {k} + {i}]"),
                    );
                    let _ = writeln!(out, "    _sw[{i}] = {dec_w};");
                }
            }

            let load_st = decode_expr(
                st_enc,
                &format!(
                    "{st_buf}[static_cast<size_t>(i) * static_cast<size_t>({ch_p}) + static_cast<size_t>(c)]"
                ),
            );
            let load_x = decode_expr(in_enc, &format!("{in_buf}[off]"));
            let store_out = encode_expr(out_enc, &ep_c);
            let store_st = encode_expr(st_enc, "s[i]");
            let _ = writeln!(
                out,
                "    float s[{st_len}];\n\
                 #pragma unroll\n\
                     for (int i = 0; i < {st_len}; ++i) {{\n\
                         s[i] = {load_st};\n\
                     }}\n\
                     for (int r = 0; r < {rows_p}; ++r) {{\n\
                         const size_t off = static_cast<size_t>(r) * static_cast<size_t>({ch_p}) + static_cast<size_t>(c);\n\
                         const float x_cur = {load_x};\n\
                         const float acc = {dot_c};\n\
                         {out_buf}[off] = {store_out};\n\
                 #pragma unroll\n\
                         for (int i = 0; i < {}; ++i) {{ s[i] = s[i + 1]; }}\n\
                         s[{}] = x_cur;\n\
                     }}\n\
                 #pragma unroll\n\
                     for (int i = 0; i < {st_len}; ++i) {{\n\
                         {st_buf}[static_cast<size_t>(i) * static_cast<size_t>({ch_p}) + static_cast<size_t>(c)] = {store_st};\n\
                     }}",
                st_len - 1,
                st_len - 1
            );
            if pdl_enabled && emit_trigger && matches!(sched.pdl.trigger, PdlTrigger::AfterStore) {
                let _ = writeln!(out, "    siphon_dsl::pdl_trigger();");
            }
            let _ = writeln!(out, "}}");
            [default_gx, 1, 1]
        }

        ScanExecMode::Parallel { rows_per_block } => {
            let w_buf = spec.weight_buf.as_deref().expect("validated weight");
            let w_enc = buf_encs.get(w_buf).copied().unwrap_or(QuantEncoding::Bf16);
            let st_buf = spec.state_buf.as_deref().expect("validated state");
            let out_buf = spec.output_buf.as_deref().expect("validated output");
            let rows_p = spec.rows_param.as_deref().expect("validated rows");

            let _ = writeln!(
                out,
                "    constexpr int kRowsPerBlock = {rows_per_block};\n\
                     const int r_base = static_cast<int>(blockIdx.x) * kRowsPerBlock;\n\
                     if (r_base >= {rows_p}) return;\n\
                     const int r_end = ({rows_p} < r_base + kRowsPerBlock) ? {rows_p} : (r_base + kRowsPerBlock);"
            );

            // Vectorized 8-channel uint4 fast path for BF16 dilation=1, K=4 SiLU (matches GDN parallel peak BW).
            if dil == 1
                && k == 4
                && in_enc == QuantEncoding::Bf16
                && w_enc == QuantEncoding::Bf16
                && st_enc == QuantEncoding::Bf16
                && out_enc == QuantEncoding::Bf16
                && is_pure_silu_acc(spec.epilogue.as_ref())
            {
                let _ = writeln!(
                    out,
                    "    if (({ch_p} & 7) == 0) {{\n\
                             const int vec8 = {ch_p} >> 3;\n\
                             const int v = static_cast<int>(blockIdx.y) * static_cast<int>(blockDim.x) + static_cast<int>(threadIdx.x);\n\
                             if (v >= vec8) return;\n\
                             const int c0 = v * 8;\n\
                             const uint4* wv = reinterpret_cast<const uint4*>({w_buf} + static_cast<size_t>(c0) * 4);\n\
                             const uint4 wp0 = wv[0], wp1 = wv[1], wp2 = wv[2], wp3 = wv[3];\n\
                             auto load_row = [&](int idx) -> uint4 {{\n\
                                 if (idx < 0) return reinterpret_cast<const uint4*>({st_buf} + static_cast<size_t>(idx + 3) * static_cast<size_t>({ch_p}))[v];\n\
                                 return reinterpret_cast<const uint4*>({in_buf} + static_cast<size_t>(idx) * static_cast<size_t>({ch_p}))[v];\n\
                             }};\n\
                             auto pack2 = [](float a, float b) -> uint32_t {{\n\
                                 const __nv_bfloat162 p = __floats2bfloat162_rn(a, b);\n\
                                 return *reinterpret_cast<const uint32_t*>(&p);\n\
                             }};\n\
                             auto conv_ch = [](uint32_t w01, uint32_t w23, float a0, float a1, float a2, float a3) -> float {{\n\
                                 const float acc = fmaf(siphon_dsl::bf16_lo(w01), a0, fmaf(siphon_dsl::bf16_hi(w01), a1, fmaf(siphon_dsl::bf16_lo(w23), a2, siphon_dsl::bf16_hi(w23) * a3)));\n\
                                 return siphon_dsl::siluf(acc);\n\
                             }};\n\
                             uint4 s0 = load_row(r_base - 3), s1 = load_row(r_base - 2), s2 = load_row(r_base - 1);\n\
                     #pragma unroll 4\n\
                             for (int r = r_base; r < r_end; ++r) {{\n\
                                 const uint4 xc = __ldcs(&reinterpret_cast<const uint4*>({in_buf} + static_cast<size_t>(r) * static_cast<size_t>({ch_p}))[v]);\n\
                                 uint4 ov;\n\
                                 ov.x = pack2(conv_ch(wp0.x, wp0.y, siphon_dsl::bf16_lo(s0.x), siphon_dsl::bf16_lo(s1.x), siphon_dsl::bf16_lo(s2.x), siphon_dsl::bf16_lo(xc.x)),\n\
                                              conv_ch(wp0.z, wp0.w, siphon_dsl::bf16_hi(s0.x), siphon_dsl::bf16_hi(s1.x), siphon_dsl::bf16_hi(s2.x), siphon_dsl::bf16_hi(xc.x)));\n\
                                 ov.y = pack2(conv_ch(wp1.x, wp1.y, siphon_dsl::bf16_lo(s0.y), siphon_dsl::bf16_lo(s1.y), siphon_dsl::bf16_lo(s2.y), siphon_dsl::bf16_lo(xc.y)),\n\
                                              conv_ch(wp1.z, wp1.w, siphon_dsl::bf16_hi(s0.y), siphon_dsl::bf16_hi(s1.y), siphon_dsl::bf16_hi(s2.y), siphon_dsl::bf16_hi(xc.y)));\n\
                                 ov.z = pack2(conv_ch(wp2.x, wp2.y, siphon_dsl::bf16_lo(s0.z), siphon_dsl::bf16_lo(s1.z), siphon_dsl::bf16_lo(s2.z), siphon_dsl::bf16_lo(xc.z)),\n\
                                              conv_ch(wp2.z, wp2.w, siphon_dsl::bf16_hi(s0.z), siphon_dsl::bf16_hi(s1.z), siphon_dsl::bf16_hi(s2.z), siphon_dsl::bf16_hi(xc.z)));\n\
                                 ov.w = pack2(conv_ch(wp3.x, wp3.y, siphon_dsl::bf16_lo(s0.w), siphon_dsl::bf16_lo(s1.w), siphon_dsl::bf16_lo(s2.w), siphon_dsl::bf16_lo(xc.w)),\n\
                                              conv_ch(wp3.z, wp3.w, siphon_dsl::bf16_hi(s0.w), siphon_dsl::bf16_hi(s1.w), siphon_dsl::bf16_hi(s2.w), siphon_dsl::bf16_hi(xc.w)));\n\
                                 reinterpret_cast<uint4*>({out_buf} + static_cast<size_t>(r) * static_cast<size_t>({ch_p}))[v] = ov;\n\
                                 s0 = s1; s1 = s2; s2 = xc;\n\
                             }}\n\
                             return;\n\
                         }}"
                );
            }

            let ep_c = ep_expr_for("r", "off");
            let dot_c = conv_dot_tap_fn(k, dil, "r", "x_cur");
            let load_st_tap = decode_expr(
                st_enc,
                &format!(
                    "{st_buf}[static_cast<size_t>(idx + {st_len}) * static_cast<size_t>({ch_p}) + static_cast<size_t>(c)]"
                ),
            );
            let load_in_tap = decode_expr(
                in_enc,
                &format!(
                    "{in_buf}[static_cast<size_t>(idx) * static_cast<size_t>({ch_p}) + static_cast<size_t>(c)]"
                ),
            );
            let load_x = decode_expr(in_enc, &format!("{in_buf}[off]"));
            let store_out = encode_expr(out_enc, &ep_c);
            let _ = writeln!(
                out,
                "    const int c = static_cast<int>(blockIdx.y) * static_cast<int>(blockDim.x) + static_cast<int>(threadIdx.x);\n\
                     if (c >= {ch_p}) return;\n\
                     float _sw[{k}];"
            );
            for i in 0..k {
                let dec_w = decode_expr(
                    w_enc,
                    &format!("{w_buf}[static_cast<size_t>(c) * {k} + {i}]"),
                );
                let _ = writeln!(out, "    _sw[{i}] = {dec_w};");
            }
            let _ = writeln!(
                out,
                "    auto tap = [&](int idx) -> float {{\n\
                         if (idx < 0) return {load_st_tap};\n\
                         return {load_in_tap};\n\
                     }};\n\
                     for (int r = r_base; r < r_end; ++r) {{\n\
                         const size_t off = static_cast<size_t>(r) * static_cast<size_t>({ch_p}) + static_cast<size_t>(c);\n\
                         const float x_cur = {load_x};\n\
                         const float acc = {dot_c};\n\
                         {out_buf}[off] = {store_out};\n\
                     }}\n\
                 }}"
            );
            let gx = (spec.nominal_rows as u32).div_ceil(rows_per_block).max(1);
            [gx, default_gx, 1]
        }

        ScanExecMode::UpdateStateOnly => {
            let st_buf = spec.state_buf.as_deref().expect("validated state");
            let rows_p = spec.rows_param.as_deref().expect("validated rows");
            let st_ty = st_enc.cuda_storage_type();
            let _ = writeln!(
                out,
                "    const int c = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + static_cast<int>(threadIdx.x);\n\
                     if (c >= {ch_p}) return;\n\
                     {st_ty} s[{st_len}];\n\
                 #pragma unroll\n\
                     for (int t = 0; t < {st_len}; ++t) {{\n\
                         const int src = {rows_p} - {st_len} + t;\n\
                         s[t] = (src < 0)\n\
                             ? {st_buf}[static_cast<size_t>(src + {st_len}) * static_cast<size_t>({ch_p}) + static_cast<size_t>(c)]\n\
                             : {in_buf}[static_cast<size_t>(src) * static_cast<size_t>({ch_p}) + static_cast<size_t>(c)];\n\
                     }}\n\
                 #pragma unroll\n\
                     for (int t = 0; t < {st_len}; ++t) {{\n\
                         {st_buf}[static_cast<size_t>(t) * static_cast<size_t>({ch_p}) + static_cast<size_t>(c)] = s[t];\n\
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
            let rows_p = spec.rows_param.as_deref().expect("validated rows");
            let ep_c = ep_expr_for("r", "off");
            let dot_c = conv_dot_expr(k, dil, "x_cur");

            let _ = writeln!(
                out,
                "    const int c = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + static_cast<int>(threadIdx.x);\n\
                     if (c >= {ch_p}) return;\n\
                     float _sw[{k}];"
            );
            if pdl_enabled && is_weight_ro(spec, w_buf) {
                for i in 0..k {
                    let dec_w = decode_expr(
                        w_enc,
                        &format!("{w_buf}[static_cast<size_t>(c) * {k} + {i}]"),
                    );
                    let _ = writeln!(out, "    _sw[{i}] = {dec_w};");
                }
                let _ = writeln!(out, "    siphon_dsl::pdl_wait();");
                if emit_trigger && matches!(sched.pdl.trigger, PdlTrigger::EarlyStage(_)) {
                    let _ = writeln!(out, "    siphon_dsl::pdl_trigger();");
                }
            } else {
                if pdl_enabled {
                    let _ = writeln!(out, "    siphon_dsl::pdl_wait();");
                    if emit_trigger && matches!(sched.pdl.trigger, PdlTrigger::EarlyStage(_)) {
                        let _ = writeln!(out, "    siphon_dsl::pdl_trigger();");
                    }
                }
                for i in 0..k {
                    let dec_w = decode_expr(
                        w_enc,
                        &format!("{w_buf}[static_cast<size_t>(c) * {k} + {i}]"),
                    );
                    let _ = writeln!(out, "    _sw[{i}] = {dec_w};");
                }
            }

            if let Some(ref bp_buf) = spec.branch_parent_buf {
                let _ = writeln!(
                    out,
                    "    const int bp = ({bp_buf} != nullptr) ? {bp_buf}[0] : ({rows_p} - 2);\n\
                         const bool has_branch = (bp >= 0 && bp < {rows_p} - 2);"
                );
            } else {
                let _ = writeln!(
                    out,
                    "    const int bp = -1;\n\
                         const bool has_branch = false;"
                );
            }

            let load_st = decode_expr(
                st_enc,
                &format!(
                    "{st_buf}[static_cast<size_t>(i) * static_cast<size_t>({ch_p}) + static_cast<size_t>(c)]"
                ),
            );
            let load_x = decode_expr(in_enc, &format!("{in_buf}[off]"));
            let store_out = encode_expr(out_enc, &ep_c);
            let store_hist = encode_expr(hist_enc, "s[i]");
            let hist_ty = hist_enc.cuda_storage_type();

            let _ = writeln!(
                out,
                "    float s[{st_len}], s_bp[{st_len}];\n\
                 #pragma unroll\n\
                     for (int i = 0; i < {st_len}; ++i) {{\n\
                         s[i] = {load_st};\n\
                         s_bp[i] = s[i];\n\
                     }}\n\
                     const size_t hist_stride = static_cast<size_t>({st_len}) * static_cast<size_t>({ch_p});\n\
                     for (int r = 0; r < {rows_p}; ++r) {{\n\
                         if (has_branch && r == {rows_p} - 1) {{\n\
                 #pragma unroll\n\
                             for (int i = 0; i < {st_len}; ++i) s[i] = s_bp[i];\n\
                         }}\n\
                         const size_t off = static_cast<size_t>(r) * static_cast<size_t>({ch_p}) + static_cast<size_t>(c);\n\
                         const float x_cur = {load_x};\n\
                         const float acc = {dot_c};\n\
                         {out_buf}[off] = {store_out};\n\
                 #pragma unroll\n\
                         for (int i = 0; i < {}; ++i) s[i] = s[i + 1];\n\
                         s[{}] = x_cur;\n\
                         if (has_branch && r == bp) {{\n\
                 #pragma unroll\n\
                             for (int i = 0; i < {st_len}; ++i) s_bp[i] = s[i];\n\
                         }}\n\
                         {hist_ty}* dst = {hist_buf} + static_cast<size_t>(r) * hist_stride;\n\
                 #pragma unroll\n\
                         for (int i = 0; i < {st_len}; ++i) {{\n\
                             dst[static_cast<size_t>(i) * static_cast<size_t>({ch_p}) + static_cast<size_t>(c)] = {store_hist};\n\
                         }}\n\
                     }}",
                st_len - 1,
                st_len - 1
            );
            if pdl_enabled && emit_trigger && matches!(sched.pdl.trigger, PdlTrigger::AfterStore) {
                let _ = writeln!(out, "    siphon_dsl::pdl_trigger();");
            }
            let _ = writeln!(out, "}}");
            [default_gx, 1, 1]
        }

        ScanExecMode::BatchIndirect { batch_on_y } => {
            let w_buf = spec.weight_buf.as_deref().expect("validated weight");
            let w_enc = buf_encs.get(w_buf).copied().unwrap_or(QuantEncoding::Bf16);
            let ptrs_buf = spec.ptrs_buf.as_deref().expect("validated ptrs");
            let slots_buf = spec.slot_ids_buf.as_deref().expect("validated slot_ids");
            let out_buf = spec.output_buf.as_deref().expect("validated output");
            let batch_p = spec.batch_param.as_deref().expect("validated batch");
            let ep_c = ep_expr_for("r", "off");
            let dot_c = conv_dot_expr(k, dil, "x_cur");
            let st_ty = st_enc.cuda_storage_type();

            let (r_blk, c_blk) = if batch_on_y {
                ("blockIdx.y", "blockIdx.x")
            } else {
                ("blockIdx.x", "blockIdx.y")
            };

            // Vectorized 8-channel uint4 fast path for BF16 dilation=1, K=4 SiLU with batch on grid.y.
            if batch_on_y
                && dil == 1
                && k == 4
                && in_enc == QuantEncoding::Bf16
                && w_enc == QuantEncoding::Bf16
                && st_enc == QuantEncoding::Bf16
                && out_enc == QuantEncoding::Bf16
                && is_pure_silu_acc(spec.epilogue.as_ref())
            {
                let pdl_block = if pdl_enabled {
                    let trig =
                        if emit_trigger && matches!(sched.pdl.trigger, PdlTrigger::EarlyStage(_)) {
                            "\n        siphon_dsl::pdl_trigger();"
                        } else {
                            ""
                        };
                    format!("\n        siphon_dsl::pdl_wait();{trig}")
                } else {
                    String::new()
                };
                let after_trig = if pdl_enabled
                    && emit_trigger
                    && matches!(sched.pdl.trigger, PdlTrigger::AfterStore)
                {
                    "\n        siphon_dsl::pdl_trigger();"
                } else {
                    ""
                };
                let _ = writeln!(
                    out,
                    "    const int r = static_cast<int>(blockIdx.y);\n\
                         const int tid = static_cast<int>(threadIdx.x);\n\
                         if (({ch_p} & 7) == 0) {{\n\
                             const int vec8_total = {ch_p} >> 3;\n\
                             const int c8 = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + tid;\n\
                             if (r >= {batch_p} || c8 >= vec8_total) return;\n\
                             const uint4* w4 = reinterpret_cast<const uint4*>({w_buf}) + c8 * 4;\n\
                             const uint4 wv0 = __ldg(w4 + 0);\n\
                             const uint4 wv1 = __ldg(w4 + 1);\n\
                             const uint4 wv2 = __ldg(w4 + 2);\n\
                             const uint4 wv3 = __ldg(w4 + 3);\n\
                             asm volatile(\"\" : : \"r\"(wv0.x), \"r\"(wv1.x), \"r\"(wv2.x), \"r\"(wv3.x));{pdl_block}\n\
                             uint4* conv_u4 = reinterpret_cast<uint4*>({ptrs_buf}[{slots_buf}[r]]);\n\
                             const size_t row_u4 = static_cast<size_t>(vec8_total);\n\
                             const uint4 s0_v = conv_u4[0 * row_u4 + c8];\n\
                             const uint4 s1_v = conv_u4[1 * row_u4 + c8];\n\
                             const uint4 s2_v = conv_u4[2 * row_u4 + c8];\n\
                             const uint4 x_v = reinterpret_cast<const uint4*>({in_buf} + static_cast<size_t>(r) * static_cast<size_t>({ch_p}))[c8];\n\
                             auto conv_pair = [](uint32_t s0p, uint32_t s1p, uint32_t s2p, uint32_t xp, uint4 wp) -> uint32_t {{\n\
                                 const float a0 = fmaf(siphon_dsl::bf16_lo(wp.x), siphon_dsl::bf16_lo(s0p), fmaf(siphon_dsl::bf16_hi(wp.x), siphon_dsl::bf16_lo(s1p), fmaf(siphon_dsl::bf16_lo(wp.y), siphon_dsl::bf16_lo(s2p), siphon_dsl::bf16_hi(wp.y) * siphon_dsl::bf16_lo(xp))));\n\
                                 const float a1 = fmaf(siphon_dsl::bf16_lo(wp.z), siphon_dsl::bf16_hi(s0p), fmaf(siphon_dsl::bf16_hi(wp.z), siphon_dsl::bf16_hi(s1p), fmaf(siphon_dsl::bf16_lo(wp.w), siphon_dsl::bf16_hi(s2p), siphon_dsl::bf16_hi(wp.w) * siphon_dsl::bf16_hi(xp))));\n\
                                 const __nv_bfloat162 p = __floats2bfloat162_rn(siphon_dsl::siluf(a0), siphon_dsl::siluf(a1));\n\
                                 return *reinterpret_cast<const uint32_t*>(&p);\n\
                             }};\n\
                             uint4 out_v;\n\
                             out_v.x = conv_pair(s0_v.x, s1_v.x, s2_v.x, x_v.x, wv0);\n\
                             out_v.y = conv_pair(s0_v.y, s1_v.y, s2_v.y, x_v.y, wv1);\n\
                             out_v.z = conv_pair(s0_v.z, s1_v.z, s2_v.z, x_v.z, wv2);\n\
                             out_v.w = conv_pair(s0_v.w, s1_v.w, s2_v.w, x_v.w, wv3);\n\
                             reinterpret_cast<uint4*>({out_buf} + static_cast<size_t>(r) * static_cast<size_t>({ch_p}))[c8] = out_v;\n\
                             conv_u4[0 * row_u4 + c8] = s1_v;\n\
                             conv_u4[1 * row_u4 + c8] = s2_v;\n\
                             conv_u4[2 * row_u4 + c8] = x_v;{after_trig}\n\
                             return;\n\
                         }}\n\
                         const int c = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + tid;\n\
                         if (r >= {batch_p} || c >= {ch_p}) return;\n\
                         float _sw[{k}];"
                );
            } else {
                let _ = writeln!(
                    out,
                    "    const int r = static_cast<int>({r_blk});\n\
                         const int c = static_cast<int>({c_blk}) * static_cast<int>(blockDim.x) + static_cast<int>(threadIdx.x);\n\
                         if (r >= {batch_p} || c >= {ch_p}) return;\n\
                         float _sw[{k}];"
                );
            }
            if pdl_enabled && is_weight_ro(spec, w_buf) {
                for i in 0..k {
                    let dec_w = decode_expr(
                        w_enc,
                        &format!("{w_buf}[static_cast<size_t>(c) * {k} + {i}]"),
                    );
                    let _ = writeln!(out, "    _sw[{i}] = {dec_w};");
                }
                let _ = writeln!(out, "    siphon_dsl::pdl_wait();");
                if emit_trigger && matches!(sched.pdl.trigger, PdlTrigger::EarlyStage(_)) {
                    let _ = writeln!(out, "    siphon_dsl::pdl_trigger();");
                }
            } else {
                if pdl_enabled {
                    let _ = writeln!(out, "    siphon_dsl::pdl_wait();");
                    if emit_trigger && matches!(sched.pdl.trigger, PdlTrigger::EarlyStage(_)) {
                        let _ = writeln!(out, "    siphon_dsl::pdl_trigger();");
                    }
                }
                for i in 0..k {
                    let dec_w = decode_expr(
                        w_enc,
                        &format!("{w_buf}[static_cast<size_t>(c) * {k} + {i}]"),
                    );
                    let _ = writeln!(out, "    _sw[{i}] = {dec_w};");
                }
            }

            let load_st = decode_expr(
                st_enc,
                &format!(
                    "conv_state[static_cast<size_t>(i) * static_cast<size_t>({ch_p}) + static_cast<size_t>(c)]"
                ),
            );
            let load_x = decode_expr(in_enc, &format!("{in_buf}[off]"));
            let store_out = encode_expr(out_enc, &ep_c);
            let store_st_next = encode_expr(st_enc, "s[i + 1]");
            let store_st_last = encode_expr(st_enc, "x_cur");

            let _ = writeln!(
                out,
                "    {st_ty}* conv_state = reinterpret_cast<{st_ty}*>({ptrs_buf}[{slots_buf}[r]]);\n\
                     float s[{st_len}];\n\
                 #pragma unroll\n\
                     for (int i = 0; i < {st_len}; ++i) s[i] = {load_st};\n\
                     const size_t off = static_cast<size_t>(r) * static_cast<size_t>({ch_p}) + static_cast<size_t>(c);\n\
                     const float x_cur = {load_x};\n\
                     const float acc = {dot_c};\n\
                     {out_buf}[off] = {store_out};\n\
                 #pragma unroll\n\
                     for (int i = 0; i < {}; ++i) {{\n\
                         conv_state[static_cast<size_t>(i) * static_cast<size_t>({ch_p}) + static_cast<size_t>(c)] = {store_st_next};\n\
                     }}\n\
                     conv_state[static_cast<size_t>({}) * static_cast<size_t>({ch_p}) + static_cast<size_t>(c)] = {store_st_last};",
                st_len - 1,
                st_len - 1
            );
            if pdl_enabled && emit_trigger && matches!(sched.pdl.trigger, PdlTrigger::AfterStore) {
                let _ = writeln!(out, "    siphon_dsl::pdl_trigger();");
            }
            let _ = writeln!(out, "}}");
            if batch_on_y {
                [default_gx, 1, 1]
            } else {
                [1, default_gx, 1]
            }
        }

        ScanExecMode::BatchVerifyIndirect { batch_on_y } => {
            let w_buf = spec.weight_buf.as_deref().expect("validated weight");
            let w_enc = buf_encs.get(w_buf).copied().unwrap_or(QuantEncoding::Bf16);
            let ptrs_buf = spec.ptrs_buf.as_deref().expect("validated ptrs");
            let slots_buf = spec.slot_ids_buf.as_deref().expect("validated slot_ids");
            let hist_buf = spec.hist_buf.as_deref().expect("validated hist");
            let out_buf = spec.output_buf.as_deref().expect("validated output");
            let batch_p = spec.batch_param.as_deref().expect("validated batch");
            let win_p = spec.window_param.as_deref().expect("validated window");
            let ep_c = ep_expr_for("(b * w_win + j)", "off");
            let dot_c = conv_dot_expr(k, dil, "x_cur");
            let st_ty = st_enc.cuda_storage_type();
            let in_ty = in_enc.cuda_storage_type();

            let (b_blk, c_blk) = if batch_on_y {
                ("blockIdx.y", "blockIdx.x")
            } else {
                ("blockIdx.x", "blockIdx.y")
            };

            // Vectorized 8-channel uint4 fast path for BF16 dilation=1, K=4 SiLU with batch on grid.y.
            if batch_on_y
                && dil == 1
                && k == 4
                && in_enc == QuantEncoding::Bf16
                && w_enc == QuantEncoding::Bf16
                && st_enc == QuantEncoding::Bf16
                && out_enc == QuantEncoding::Bf16
                && is_pure_silu_acc(spec.epilogue.as_ref())
            {
                let pdl_block = if pdl_enabled {
                    let trig =
                        if emit_trigger && matches!(sched.pdl.trigger, PdlTrigger::EarlyStage(_)) {
                            "\n        siphon_dsl::pdl_trigger();"
                        } else {
                            ""
                        };
                    format!("\n        siphon_dsl::pdl_wait();{trig}")
                } else {
                    String::new()
                };
                let after_trig = if pdl_enabled
                    && emit_trigger
                    && matches!(sched.pdl.trigger, PdlTrigger::AfterStore)
                {
                    "\n        siphon_dsl::pdl_trigger();"
                } else {
                    ""
                };
                let _ = writeln!(
                    out,
                    "    const int b = static_cast<int>(blockIdx.y);\n\
                         const int tid = static_cast<int>(threadIdx.x);\n\
                         const int w_win = {win_p};\n\
                         if (({ch_p} & 7) == 0) {{\n\
                             const int vec8_total = {ch_p} >> 3;\n\
                             const int c8 = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + tid;\n\
                             if (b >= {batch_p} || c8 >= vec8_total) return;\n\
                             const uint4* w4 = reinterpret_cast<const uint4*>({w_buf}) + c8 * 4;\n\
                             const uint4 wv0 = __ldg(w4 + 0);\n\
                             const uint4 wv1 = __ldg(w4 + 1);\n\
                             const uint4 wv2 = __ldg(w4 + 2);\n\
                             const uint4 wv3 = __ldg(w4 + 3);\n\
                             asm volatile(\"\" : : \"r\"(wv0.x), \"r\"(wv1.x), \"r\"(wv2.x), \"r\"(wv3.x));{pdl_block}\n\
                             const uint4* conv_u4 = reinterpret_cast<const uint4*>({ptrs_buf}[{slots_buf}[b]]);\n\
                             const size_t row_u4 = static_cast<size_t>(vec8_total);\n\
                             uint4 s0_v = conv_u4[0 * row_u4 + c8];\n\
                             uint4 s1_v = conv_u4[1 * row_u4 + c8];\n\
                             uint4 s2_v = conv_u4[2 * row_u4 + c8];\n\
                             auto conv_pair = [](uint32_t s0p, uint32_t s1p, uint32_t s2p, uint32_t xp, uint4 wp) -> uint32_t {{\n\
                                 const float a0 = fmaf(siphon_dsl::bf16_lo(wp.x), siphon_dsl::bf16_lo(s0p), fmaf(siphon_dsl::bf16_hi(wp.x), siphon_dsl::bf16_lo(s1p), fmaf(siphon_dsl::bf16_lo(wp.y), siphon_dsl::bf16_lo(s2p), siphon_dsl::bf16_hi(wp.y) * siphon_dsl::bf16_lo(xp))));\n\
                                 const float a1 = fmaf(siphon_dsl::bf16_lo(wp.z), siphon_dsl::bf16_hi(s0p), fmaf(siphon_dsl::bf16_hi(wp.z), siphon_dsl::bf16_hi(s1p), fmaf(siphon_dsl::bf16_lo(wp.w), siphon_dsl::bf16_hi(s2p), siphon_dsl::bf16_hi(wp.w) * siphon_dsl::bf16_hi(xp))));\n\
                                 const __nv_bfloat162 p = __floats2bfloat162_rn(siphon_dsl::siluf(a0), siphon_dsl::siluf(a1));\n\
                                 return *reinterpret_cast<const uint32_t*>(&p);\n\
                             }};\n\
                             for (int j = 0; j < w_win; ++j) {{\n\
                                 const size_t row_off = static_cast<size_t>(b * w_win + j) * static_cast<size_t>({ch_p});\n\
                                 const uint4 x_v = reinterpret_cast<const uint4*>({in_buf} + row_off)[c8];\n\
                                 reinterpret_cast<uint4*>({hist_buf} + row_off)[c8] = x_v;\n\
                                 uint4 out_v;\n\
                                 out_v.x = conv_pair(s0_v.x, s1_v.x, s2_v.x, x_v.x, wv0);\n\
                                 out_v.y = conv_pair(s0_v.y, s1_v.y, s2_v.y, x_v.y, wv1);\n\
                                 out_v.z = conv_pair(s0_v.z, s1_v.z, s2_v.z, x_v.z, wv2);\n\
                                 out_v.w = conv_pair(s0_v.w, s1_v.w, s2_v.w, x_v.w, wv3);\n\
                                 reinterpret_cast<uint4*>({out_buf} + row_off)[c8] = out_v;\n\
                                 s0_v = s1_v; s1_v = s2_v; s2_v = x_v;\n\
                             }}{after_trig}\n\
                             return;\n\
                         }}\n\
                         const int c = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + tid;\n\
                         if (b >= {batch_p} || c >= {ch_p}) return;\n\
                         float _sw[{k}];"
                );
            } else {
                let _ = writeln!(
                    out,
                    "    const int b = static_cast<int>({b_blk});\n\
                         const int c = static_cast<int>({c_blk}) * static_cast<int>(blockDim.x) + static_cast<int>(threadIdx.x);\n\
                         if (b >= {batch_p} || c >= {ch_p}) return;\n\
                         const int w_win = {win_p};\n\
                         float _sw[{k}];"
                );
            }
            if pdl_enabled && is_weight_ro(spec, w_buf) {
                for i in 0..k {
                    let dec_w = decode_expr(
                        w_enc,
                        &format!("{w_buf}[static_cast<size_t>(c) * {k} + {i}]"),
                    );
                    let _ = writeln!(out, "    _sw[{i}] = {dec_w};");
                }
                let _ = writeln!(out, "    siphon_dsl::pdl_wait();");
                if emit_trigger && matches!(sched.pdl.trigger, PdlTrigger::EarlyStage(_)) {
                    let _ = writeln!(out, "    siphon_dsl::pdl_trigger();");
                }
            } else {
                if pdl_enabled {
                    let _ = writeln!(out, "    siphon_dsl::pdl_wait();");
                    if emit_trigger && matches!(sched.pdl.trigger, PdlTrigger::EarlyStage(_)) {
                        let _ = writeln!(out, "    siphon_dsl::pdl_trigger();");
                    }
                }
                for i in 0..k {
                    let dec_w = decode_expr(
                        w_enc,
                        &format!("{w_buf}[static_cast<size_t>(c) * {k} + {i}]"),
                    );
                    let _ = writeln!(out, "    _sw[{i}] = {dec_w};");
                }
            }

            let load_st = decode_expr(
                st_enc,
                &format!(
                    "conv_state[static_cast<size_t>(i) * static_cast<size_t>({ch_p}) + static_cast<size_t>(c)]"
                ),
            );
            let load_x_raw = decode_expr(in_enc, "x_raw");
            let store_out = encode_expr(out_enc, &ep_c);

            let _ = writeln!(
                out,
                "    const {st_ty}* conv_state = reinterpret_cast<const {st_ty}*>({ptrs_buf}[{slots_buf}[b]]);\n\
                     float s[{st_len}];\n\
                 #pragma unroll\n\
                     for (int i = 0; i < {st_len}; ++i) s[i] = {load_st};\n\
                     for (int j = 0; j < w_win; ++j) {{\n\
                         const size_t off = static_cast<size_t>(b * w_win + j) * static_cast<size_t>({ch_p}) + static_cast<size_t>(c);\n\
                         const {in_ty} x_raw = {in_buf}[off];\n\
                         {hist_buf}[off] = x_raw;\n\
                         const float x_cur = {load_x_raw};\n\
                         const float acc = {dot_c};\n\
                         {out_buf}[off] = {store_out};\n\
                 #pragma unroll\n\
                         for (int i = 0; i < {}; ++i) s[i] = s[i + 1];\n\
                         s[{}] = x_cur;\n\
                     }}",
                st_len - 1,
                st_len - 1
            );
            if pdl_enabled && emit_trigger && matches!(sched.pdl.trigger, PdlTrigger::AfterStore) {
                let _ = writeln!(out, "    siphon_dsl::pdl_trigger();");
            }
            let _ = writeln!(out, "}}");
            if batch_on_y {
                [default_gx, 1, 1]
            } else {
                [1, default_gx, 1]
            }
        }
        ScanExecMode::InPlaceSnapshots => {
            let w_buf = spec.weight_buf.as_deref().expect("validated weight");
            let w_enc = buf_encs.get(w_buf).copied().unwrap_or(QuantEncoding::Bf16);
            let st_buf = spec.state_buf.as_deref().expect("validated state");
            let hist_buf = spec.hist_buf.as_deref().expect("validated hist");
            let rows_p = spec.rows_param.as_deref().expect("validated rows");
            let stride_p = spec.input_stride_param.as_deref().unwrap_or(ch_p);
            let snap_p = spec.save_snapshots_param.as_deref();
            let _ = writeln!(
                out,
                "    const uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;\n\
                     if (c >= static_cast<uint32_t>({ch_p})) return;"
            );
            let load_w = decode_expr(w_enc, &format!("{w_buf}[w_base + i]"));
            let load_s = decode_expr(st_enc, &format!("{st_buf}[s_base + i]"));
            let load_x = decode_expr(in_enc, &format!("{in_buf}[idx]"));
            let dot_c = conv_dot_expr(k, dil, "x_cur");
            let ep_c = ep_expr_for("t", "idx");
            let store_in = encode_expr(in_enc, &ep_c);
            let store_s = encode_expr(st_enc, "s[i]");
            let snap_block = if let Some(sp) = snap_p {
                format!(
                    "        if ({sp} != 0u) {{\n\
                             const uint64_t sb = static_cast<uint64_t>(t) * snap_stride + s_base;\n\
                     #pragma unroll\n\
                             for (int i = 0; i < {st_len}; ++i) {hist_buf}[sb + i] = s[i];\n\
                         }}\n"
                )
            } else {
                String::new()
            };
            let _ = writeln!(
                out,
                "    const uint64_t w_base = static_cast<uint64_t>(c) * {k}ull;\n\
                     float _sw[{k}];\n\
                 #pragma unroll\n\
                     for (int i = 0; i < {k}; ++i) _sw[i] = {load_w};\n\
                     const uint64_t s_base = static_cast<uint64_t>(c) * {st_len}ull;\n\
                     float s[{st_len}];\n\
                 #pragma unroll\n\
                     for (int i = 0; i < {st_len}; ++i) s[i] = {load_s};\n\
                     const uint64_t snap_stride = static_cast<uint64_t>({ch_p}) * {st_len}ull;\n\
                     for (uint32_t t = 0u; t < static_cast<uint32_t>({rows_p}); ++t) {{\n\
                         const uint64_t idx = static_cast<uint64_t>(t) * static_cast<uint64_t>({stride_p}) + c;\n\
                         const float x_cur = {load_x};\n\
                         const float acc = {dot_c};\n\
                 #pragma unroll\n\
                         for (int i = 0; i < {}; ++i) s[i] = s[i + 1];\n\
                         s[{}] = x_cur;\n\
                         {in_buf}[idx] = {store_in};\n\
                 {snap_block}\
                     }}\n\
                 #pragma unroll\n\
                     for (int i = 0; i < {st_len}; ++i) {st_buf}[s_base + i] = {store_s};\n\
                 }}",
                st_len - 1,
                st_len - 1
            );
            [default_gx, 1, 1]
        }
        ScanExecMode::VerifyRecord
        | ScanExecMode::CommitReplay
        | ScanExecMode::CommitReplayBatch
        | ScanExecMode::CommitReplayMultiSlot => {
            unreachable!("delta_rule-only scan mode handled before causal_conv1d dispatch")
        }
    }
}

/// Re-exports the lazy Qwen 4 GDN `DeltaRule` CUDA device helper prelude.
pub fn emit_scan_delta_cuda_prelude(out: &mut String) {
    super::lower_scan_cuda_gdn::emit_scan_delta_cuda_prelude(out);
}

/// Lowers [`ScanKind::DeltaRule`] (`householder_rank in 1..=4`, `state_enc in {F32, F16, Bf16, Fp8E4m3}`)
/// into a zero-spill register-resident CUDA recurrence kernel.
#[expect(
    clippy::too_many_lines,
    reason = "Emits exact parameterized Householder-r GDN/GDP recurrence across F32/F16/Bf16/Fp8E4m3 states with 0B spills."
)]
fn emit_delta_rule_cuda(
    out: &mut String,
    spec: &ScanSpec,
    buf_encs: &BTreeMap<&str, QuantEncoding>,
    pdl_enabled: bool,
    emit_trigger: bool,
    sched: &TileSchedule,
) -> [u32; 3] {
    let rank = spec.householder_rank;
    let st_enc = spec.state_encoding();
    let in_buf = spec.input_buf.as_str();
    let decay_buf = spec.decay_buf.as_deref().expect("validated decay_buf");
    let st_buf = spec.state_buf.as_deref().expect("validated state_buf");
    let out_buf = spec.output_buf.as_deref().expect("validated output_buf");
    let heads_p = spec.channels_param.as_str();
    let rows_p = spec.rows_param.as_deref().expect("validated rows_param");
    let has_buf = |n: &str| buf_encs.contains_key(n);
    let has_scalar = |n: &str| {
        spec.params
            .iter()
            .any(|p| matches!(p, TileParam::Scalar { name, .. } if name == n))
    };

    let qk_dim_expr = if has_scalar("qk_head_dim") {
        "qk_head_dim"
    } else {
        "128u"
    };
    let v_dim_expr = if has_scalar("v_head_dim") {
        "v_head_dim"
    } else {
        "64u"
    };
    let nh_expr = if has_scalar("num_householder") {
        "num_householder"
    } else {
        &format!("{rank}u")
    };
    let qkv_stride_expr = if has_scalar("qkv_stride") {
        "qkv_stride"
    } else {
        "(q_dim + k_dim + n_heads_u * num_h_u * v_dim_u)"
    };
    let db_stride_expr = if has_scalar("decay_beta_stride") {
        "decay_beta_stride"
    } else {
        "(n_heads_u * (1u + num_h_u))"
    };
    let q_scale_expr = if has_scalar("q_scale") {
        "q_scale"
    } else {
        "0.08838834764831845f"
    };
    let a_val_expr = if has_buf("a_log") {
        "__expf(a_log[head])"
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
            format!(
                "uint2* state_head = reinterpret_cast<uint2*>({st_buf} + static_cast<uint64_t>(head) * 64ull * 128ull);"
            ),
            "const uint2 raw_s = state_head[v_row * 32u + lane];\n\
             const __half2 h0 = *reinterpret_cast<const __half2*>(&raw_s.x);\n\
             const __half2 h1 = *reinterpret_cast<const __half2*>(&raw_s.y);\n\
             s_reg[r] = make_float4(__low2float(h0), __high2float(h0), __low2float(h1), __high2float(h1));"
                .to_owned(),
            "const __half2 h0 = __floats2half2_rn(s_reg[r].x, s_reg[r].y);\n\
             const __half2 h1 = __floats2half2_rn(s_reg[r].z, s_reg[r].w);\n\
             state_head[v_row * 32u + lane] = make_uint2(*reinterpret_cast<const uint32_t*>(&h0), *reinterpret_cast<const uint32_t*>(&h1));"
                .to_owned(),
        ),
        QuantEncoding::Bf16 => (
            format!(
                "uint2* state_head = reinterpret_cast<uint2*>({st_buf} + static_cast<uint64_t>(head) * 64ull * 128ull);"
            ),
            "const uint2 raw_s = state_head[v_row * 32u + lane];\n\
             s_reg[r] = make_float4(siphon_dsl::bf16_lo(raw_s.x), siphon_dsl::bf16_hi(raw_s.x), siphon_dsl::bf16_lo(raw_s.y), siphon_dsl::bf16_hi(raw_s.y));"
                .to_owned(),
            "state_head[v_row * 32u + lane] = make_uint2(siphon_dsl::pack_bf16x2(s_reg[r].x, s_reg[r].y), siphon_dsl::pack_bf16x2(s_reg[r].z, s_reg[r].w));"
                .to_owned(),
        ),
        QuantEncoding::Fp8E4m3 => (
            format!(
                "uint32_t* state_head = reinterpret_cast<uint32_t*>({st_buf} + static_cast<uint64_t>(head) * 64ull * 128ull);"
            ),
            "const uint32_t raw_s = state_head[v_row * 32u + lane];\n\
             s_reg[r] = make_float4(siphon_dsl::e4m3_to_f32(raw_s & 0xFFu), siphon_dsl::e4m3_to_f32((raw_s >> 8u) & 0xFFu), siphon_dsl::e4m3_to_f32((raw_s >> 16u) & 0xFFu), siphon_dsl::e4m3_to_f32((raw_s >> 24u) & 0xFFu));"
                .to_owned(),
            "const uint32_t pk = static_cast<uint32_t>(siphon_dsl::f32_to_fp8_e4m3_bits(s_reg[r].x))\n\
                 | (static_cast<uint32_t>(siphon_dsl::f32_to_fp8_e4m3_bits(s_reg[r].y)) << 8u)\n\
                 | (static_cast<uint32_t>(siphon_dsl::f32_to_fp8_e4m3_bits(s_reg[r].z)) << 16u)\n\
                 | (static_cast<uint32_t>(siphon_dsl::f32_to_fp8_e4m3_bits(s_reg[r].w)) << 24u);\n\
             state_head[v_row * 32u + lane] = pk;"
                .to_owned(),
        ),
        _ => (
            format!(
                "float4* state_head = reinterpret_cast<float4*>({st_buf} + static_cast<uint64_t>(head) * 64ull * 128ull);"
            ),
            "s_reg[r] = state_head[v_row * 32u + lane];".to_owned(),
            "state_head[v_row * 32u + lane] = s_reg[r];".to_owned(),
        ),
    };

    let _ = writeln!(
        out,
        "    const uint32_t head = blockIdx.x;\n\
             const uint32_t tid = threadIdx.x;\n\
             const uint32_t warp_id = tid >> 5u;\n\
             const uint32_t lane = tid & 31u;\n\
             const uint32_t n_heads_u = static_cast<uint32_t>({heads_p});\n\
             if (head >= n_heads_u) return;\n\
             const uint32_t qk_dim_u = static_cast<uint32_t>({qk_dim_expr});\n\
             const uint32_t v_dim_u = static_cast<uint32_t>({v_dim_expr});\n\
             const uint32_t num_h_u = static_cast<uint32_t>({nh_expr});\n\
             const uint32_t q_dim = n_heads_u * qk_dim_u;\n\
             const uint32_t k_dim = n_heads_u * num_h_u * qk_dim_u;\n\
             const uint32_t out_dim = n_heads_u * v_dim_u;\n\
             const float a_val = {a_val_expr};\n\
             const float dt_b = {dt_b_expr};"
    );
    if pdl_enabled {
        let _ = writeln!(out, "    siphon_dsl::pdl_wait();");
        if emit_trigger && matches!(sched.pdl.trigger, PdlTrigger::EarlyStage(_)) {
            let _ = writeln!(out, "    siphon_dsl::pdl_trigger();");
        }
    }
    let _ = writeln!(
        out,
        "    {state_ptr_decl}\n\
             float4 s_reg[16];\n\
             #pragma unroll\n\
             for (int r = 0; r < 16; ++r) {{\n\
                 const uint32_t v_row = warp_id + static_cast<uint32_t>(r) * 4u;\n\
                 {load_s_stmt}\n\
             }}\n\
             __shared__ float sh_q[128];\n\
             __shared__ float sh_k[{rank}][128];\n\
             __shared__ float sh_v[{rank}][64];\n\
             __shared__ float sh_q_sq[4];\n\
             __shared__ float sh_k_sq[{rank}][4];\n\
             for (uint32_t t = 0u; t < static_cast<uint32_t>({rows_p}); ++t) {{\n\
                 const __nv_bfloat16* row_qkv = {in_buf} + static_cast<uint64_t>(t) * static_cast<uint64_t>({qkv_stride_expr});\n\
                 const __nv_bfloat16* row_db = {decay_buf} + static_cast<uint64_t>(t) * static_cast<uint64_t>({db_stride_expr});\n\
                 const float q_elem = __bfloat162float(row_qkv[head * 128u + tid]);\n\
                 const float q_sq = siphon_dsl::warp_sum_f32(q_elem * q_elem);\n\
                 if (lane == 0u) sh_q_sq[warp_id] = q_sq;"
    );
    for j in 0..rank {
        let _ = writeln!(
            out,
            "        const float k_e{j} = __bfloat162float(row_qkv[q_dim + (head * {rank}u + {j}u) * 128u + tid]);\n\
                     const float k_sq{j} = siphon_dsl::warp_sum_f32(k_e{j} * k_e{j});\n\
                     if (lane == 0u) sh_k_sq[{j}][warp_id] = k_sq{j};"
        );
    }
    let _ = writeln!(out, "        if (tid < 64u) {{");
    for j in 0..rank {
        let _ = writeln!(
            out,
            "            sh_v[{j}][tid] = __bfloat162float(row_qkv[q_dim + k_dim + (head * {rank}u + {j}u) * 64u + tid]);"
        );
    }
    let _ = writeln!(
        out,
        "        }}\n\
                 __syncthreads();\n\
                 const float q_tot = sh_q_sq[0] + sh_q_sq[1] + sh_q_sq[2] + sh_q_sq[3];\n\
                 sh_q[tid] = q_elem * rsqrtf(q_tot + 1e-6f) * ({q_scale_expr});"
    );
    for j in 0..rank {
        let _ = writeln!(
            out,
            "        const float k_tot{j} = sh_k_sq[{j}][0] + sh_k_sq[{j}][1] + sh_k_sq[{j}][2] + sh_k_sq[{j}][3];\n\
                     sh_k[{j}][tid] = k_e{j} * rsqrtf(k_tot{j} + 1e-6f);"
        );
    }
    let _ = writeln!(
        out,
        "        __syncthreads();\n\
                 const float decay_logit = __bfloat162float(row_db[head]);\n\
                 const float sp_in = decay_logit + dt_b;\n\
                 const float sp_val = (sp_in > 20.0f) ? sp_in : log1pf(__expf(sp_in));\n\
                 const float g = __expf(-a_val * sp_val);"
    );
    for j in 0..rank {
        let _ = writeln!(
            out,
            "        const float beta{j} = siphon_dsl::fast_sigmoid_f32(__bfloat162float(row_db[n_heads_u + head * {rank}u + {j}u]));\n\
                     const float4 k{j} = *reinterpret_cast<const float4*>(&sh_k[{j}][lane * 4u]);"
        );
    }
    let _ = writeln!(
        out,
        "        const float4 qv = *reinterpret_cast<const float4*>(&sh_q[lane * 4u]);"
    );
    let snap_decl = if let Some(ref hb) = spec.hist_buf {
        if has_scalar("save_snapshots") {
            format!(
                "        const uint64_t snap_head = (static_cast<uint64_t>(t) * static_cast<uint64_t>(n_heads_u) + head) * 64ull * 128ull;\n\
                         float4* snap_ptr = reinterpret_cast<float4*>({hb} + snap_head);\n"
            )
        } else {
            String::new()
        }
    } else {
        String::new()
    };
    out.push_str(&snap_decl);
    let _ = writeln!(
        out,
        "        #pragma unroll\n\
                 for (int r = 0; r < 16; ++r) {{\n\
                     const uint32_t v_row = warp_id + static_cast<uint32_t>(r) * 4u;\n\
                     float4 s;\n\
                     s.x = s_reg[r].x * g; s.y = s_reg[r].y * g; s.z = s_reg[r].z * g; s.w = s_reg[r].w * g;"
    );
    for j in 0..rank {
        let _ = writeln!(
            out,
            "            const float d{j} = siphon_dsl::warp_sum_f32(fmaf(s.x, k{j}.x, fmaf(s.y, k{j}.y, fmaf(s.z, k{j}.z, s.w * k{j}.w))));\n\
                         const float c{j} = beta{j} * (sh_v[{j}][v_row] - d{j});\n\
                         s.x = fmaf(c{j}, k{j}.x, s.x); s.y = fmaf(c{j}, k{j}.y, s.y); s.z = fmaf(c{j}, k{j}.z, s.z); s.w = fmaf(c{j}, k{j}.w, s.w);"
        );
    }
    let snap_store = if spec.hist_buf.is_some() && has_scalar("save_snapshots") {
        "            if (save_snapshots != 0u) { snap_ptr[v_row * 32u + lane] = s; }\n"
    } else {
        ""
    };
    let _ = writeln!(
        out,
        "            s_reg[r] = s;\n\
                     const float y_val = siphon_dsl::warp_sum_f32(fmaf(s.x, qv.x, fmaf(s.y, qv.y, fmaf(s.z, qv.z, s.w * qv.w))));\n\
                     if (lane == 0u) {{\n\
                         {out_buf}[static_cast<uint64_t>(t) * static_cast<uint64_t>(out_dim) + head * 64u + v_row] = __float2bfloat16_rn(y_val);\n\
                     }}\n\
         {snap_store}\
                 }}\n\
                 __syncthreads();\n\
             }}\n\
             #pragma unroll\n\
             for (int r = 0; r < 16; ++r) {{\n\
                 const uint32_t v_row = warp_id + static_cast<uint32_t>(r) * 4u;\n\
                 {store_s_stmt}\n\
             }}"
    );
    if pdl_enabled && emit_trigger && matches!(sched.pdl.trigger, PdlTrigger::AfterStore) {
        let _ = writeln!(out, "    siphon_dsl::pdl_trigger();");
    }
    let _ = writeln!(out, "}}");
    [spec.nominal_channels.clamp(1, 256) as u32, 1, 1]
}
