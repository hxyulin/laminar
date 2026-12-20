//! C++20 CPU SIMD lowerer targeting x86-64 AVX-512, x86-64 AVX2+FMA, and AArch64 ARM NEON.
//!
//! Emits standalone C++20 kernels with target-specific SIMD attributes/intrinsics, block-quant
//! unpackers (NVFP4 E2M1, MXFP8/FP8 E4M3, Int4G32, BF16/F16), and fused inline epilogues.

use std::fmt::Write as _;

use crate::{
    dsl::{
        EmittedKernelSource,
        cpu_microkernels::{
            CPU_SIMD_DOT_CPP, cpu_mma_shape, emit_cpu_hybrid_and_microkernels, resolve_cpu_mma,
        },
        epilogue::{EpilogueContext, EpilogueRequirements, emit_cpu_epilogue},
        ext::{CustomKernelOp, InlineTarget},
        schedule::{MmaInst, TargetArch},
        spec::{ArgRole, KernelBody, KernelProgram, QuantEncoding},
    },
    dtype::{PointwiseOp, PointwiseStep},
};

/// Lowers `program` into C++20 SIMD source for `arch` (`CpuAvx512`, `CpuAvx2`, or `CpuNeon`).
pub fn emit_cpu(program: &KernelProgram, arch: TargetArch) -> anyhow::Result<EmittedKernelSource> {
    let entry_symbol = resolve_cpu_entry_symbol(program);

    let mut src = String::with_capacity(6144);
    emit_header(&mut src, program, arch);

    let launch_grid = emit_cpu_program_body(&mut src, &entry_symbol, program, arch)?;
    let wants_vnni = program.schedule.mma.is_cpu_vnni();
    let compile_flags = cpu_compile_flags(arch, wants_vnni);

    Ok(EmittedKernelSource {
        program_name: program.name.clone(),
        arch,
        file_ext: arch.file_ext().to_owned(),
        entry_symbol,
        source: src,
        compile_flags,
        launch_grid,
        launch_block: [1, 1, 1],
        dynamic_smem_bytes: 0,
        pdl_safe: true,
    })
}

/// Lowers a slice of declarative [`KernelProgram`]s into a single self-contained C++20 shared
/// library sharing one `KernelHybridPool` and exposing both per-kernel `extern "C"` symbols and
/// single-dispatch multi-op graph execution (`laminar_cpu_bundle_run_graph` with sense-reversing
/// `SpinBarrier` between ops and zero inter-layer pool wakeups).
pub fn emit_cpu_bundle(
    bundle_name: &str,
    programs: &[KernelProgram],
    arch: TargetArch,
) -> anyhow::Result<EmittedKernelSource> {
    anyhow::ensure!(
        !programs.is_empty(),
        "emit_cpu_bundle requires at least one KernelProgram"
    );
    let mut src = String::with_capacity(16384 + programs.len() * 4096);
    emit_header(&mut src, &programs[0], arch);

    let mut wants_vnni = false;
    for prog in programs {
        if prog.schedule.mma.is_cpu_vnni() {
            wants_vnni = true;
        }
        let sym = resolve_cpu_entry_symbol(prog);
        let _ = emit_cpu_program_body(&mut src, &sym, prog, arch)?;
        emit_cpu_bundle_thunk(&mut src, &sym, prog);
    }

    let _ = writeln!(
        src,
        "\nstruct LaminarCpuFusedStripPair {{\n\
             void (*prod_fn)(const void*);\n\
             const void* prod_args;\n\
             void (*cons_fn)(const void*);\n\
             const void* cons_args;\n\
             int32_t out_h;\n\
             int32_t prod_h;\n\
             int32_t prod_stride;\n\
             int32_t cons_pad;\n\
             int32_t cons_kh;\n\
             int32_t strip_rows;\n\
             int32_t use_ecores;\n\
         }};\n\
         \n\
         extern \"C\" void laminar_cpu_bundle_run_fused_pair(\n\
             const LaminarCpuFusedStripPair* pair,\n\
             int32_t req_threads\n\
         ) {{\n\
             if (!pair || !pair->prod_fn || !pair->cons_fn || pair->out_h <= 0) return;\n\
             const int32_t chunk = (pair->strip_rows > 0) ? pair->strip_rows : 8;\n\
             const int32_t e_tail = std::min(pair->out_h / 3, 16);\n\
             get_kernel_hybrid_pool().parallel_for(\n\
                 pair->out_h, chunk, e_tail, pair->use_ecores != 0,\n\
                 [pair](int32_t y_lo, int32_t y_hi) {{\n\
                     const int32_t in_lo = std::max(0, y_lo * pair->prod_stride - pair->cons_pad);\n\
                     const int32_t in_hi = std::min(pair->prod_h, (y_hi - 1) * pair->prod_stride + pair->cons_kh - pair->cons_pad);\n\
                     if (in_hi > in_lo) {{\n\
                         RowSliceGuard pg(in_lo, in_hi, 0, 0);\n\
                         pair->prod_fn(pair->prod_args);\n\
                     }}\n\
                     RowSliceGuard cg(y_lo, y_hi, 0, 0);\n\
                     pair->cons_fn(pair->cons_args);\n\
                 }}\n\
             );\n\
             (void)req_threads;\n\
         }}\n\
         \n\
         extern \"C\" void laminar_cpu_bundle_run_graph(\n\
             const LaminarCpuBundleOp* ops,\n\
             int32_t num_ops,\n\
             int32_t req_threads\n\
         ) {{\n\
             get_kernel_hybrid_pool().run_graph(ops, num_ops, req_threads);\n\
         }}\n\
         \n\
         extern \"C\" int32_t laminar_cpu_bundle_topology(int32_t* pcores, int32_t* ecores) {{\n\
             auto& pool = get_kernel_hybrid_pool();\n\
             if (pcores) *pcores = pool.total_pcores;\n\
             if (ecores) *ecores = pool.total_ecores;\n\
             return pool.max_workers;\n\
         }}"
    );

    Ok(EmittedKernelSource {
        program_name: bundle_name.to_owned(),
        arch,
        file_ext: arch.file_ext().to_owned(),
        entry_symbol: "laminar_cpu_bundle_run_graph".to_owned(),
        source: src,
        compile_flags: cpu_compile_flags(arch, wants_vnni),
        launch_grid: [1, 1, 1],
        launch_block: [1, 1, 1],
        dynamic_smem_bytes: 0,
        pdl_safe: true,
    })
}

fn resolve_cpu_entry_symbol(program: &KernelProgram) -> String {
    if let Some(entry) = &program.entry_symbol
        && !entry.trim().is_empty()
    {
        sanitize_ident(entry)
    } else {
        match &program.body {
            KernelBody::Custom(custom) if !custom.op_name.trim().is_empty() => {
                sanitize_ident(&custom.op_name)
            }
            _ => sanitize_ident(&program.name),
        }
    }
}

fn cpu_compile_flags(arch: TargetArch, wants_vnni: bool) -> Vec<String> {
    match arch {
        TargetArch::CpuAvx512 => {
            let mut flags = vec![
                "-std=c++20".to_owned(),
                "-O3".to_owned(),
                "-pthread".to_owned(),
                "-fno-trapping-math".to_owned(),
                "-fno-math-errno".to_owned(),
                "-mavx512f".to_owned(),
                "-mavx512bw".to_owned(),
                "-mavx512vl".to_owned(),
                "-mfma".to_owned(),
            ];
            if wants_vnni {
                flags.push("-mavx512vnni".to_owned());
            }
            flags
        }
        TargetArch::CpuAvx2 => {
            let mut flags = vec![
                "-std=c++20".to_owned(),
                "-O3".to_owned(),
                "-pthread".to_owned(),
                "-fno-trapping-math".to_owned(),
                "-fno-math-errno".to_owned(),
                "-mavx2".to_owned(),
                "-mfma".to_owned(),
                "-mprefer-vector-width=256".to_owned(),
            ];
            if wants_vnni {
                flags.push("-mavxvnni".to_owned());
            }
            flags
        }
        _ => vec![
            "-std=c++20".to_owned(),
            "-O3".to_owned(),
            "-pthread".to_owned(),
            "-fno-trapping-math".to_owned(),
            "-fno-math-errno".to_owned(),
        ],
    }
}

fn emit_cpu_bundle_thunk(out: &mut String, sym: &str, program: &KernelProgram) {
    use crate::dsl::tile_ir::TileParam;

    let params: Vec<TileParam> = match &program.body {
        KernelBody::Contract(c) => c.full_cuda_params(),
        KernelBody::TileProgram(tp) => tp.params.clone(),
        KernelBody::ScalarKernel(s) => s.params.clone(),
        KernelBody::TiledGemmDesc(g) => g.full_cuda_params(),
        KernelBody::AttentionDesc(a) => a.full_cuda_params(),
        KernelBody::MoeDesc(m) => m.full_cuda_params(),
        KernelBody::UtilityDesc(u) => u.full_cuda_params(),
        KernelBody::DflashDesc(d) => d.full_cuda_params(),
        _ => return,
    };

    let mut args = Vec::with_capacity(params.len());
    for (idx, p) in params.iter().enumerate() {
        match p {
            TileParam::Buffer {
                encoding,
                read_only,
                ..
            } => {
                let cq = if *read_only { "const " } else { "" };
                let cty = match encoding {
                    QuantEncoding::Bf16 | QuantEncoding::F16 | QuantEncoding::U16 => "uint16_t",
                    QuantEncoding::F32 => "float",
                    QuantEncoding::F64 => "double",
                    QuantEncoding::I32 => "int",
                    QuantEncoding::U32 => "uint32_t",
                    QuantEncoding::I64 => "int64_t",
                    QuantEncoding::U64 => "uint64_t",
                    QuantEncoding::Int8 => "int8_t",
                    _ => "uint8_t",
                };
                args.push(format!(
                    "reinterpret_cast<{cq}{cty}*>(static_cast<uintptr_t>(_a[{idx}]))"
                ));
            }
            TileParam::Scalar { encoding, .. } => match encoding {
                QuantEncoding::F32 => args.push(format!(
                    "([](uint64_t _v) {{ uint32_t _u = static_cast<uint32_t>(_v); float _f; std::memcpy(&_f, &_u, 4); return _f; }}(_a[{idx}]))"
                )),
                QuantEncoding::F64 => args.push(format!(
                    "([](uint64_t _v) {{ double _d; std::memcpy(&_d, &_v, 8); return _d; }}(_a[{idx}]))"
                )),
                QuantEncoding::I32 => args.push(format!("static_cast<int>(_a[{idx}])")),
                QuantEncoding::U32 => args.push(format!("static_cast<uint32_t>(_a[{idx}])")),
                QuantEncoding::I64 => args.push(format!("static_cast<int64_t>(_a[{idx}])")),
                QuantEncoding::U64 => args.push(format!("_a[{idx}]")),
                other => args.push(format!(
                    "static_cast<{}>(_a[{idx}])",
                    other.cpp_storage_type()
                )),
            },
        }
    }

    let _ = writeln!(
        out,
        "\nextern \"C\" void {sym}_thunk(const void* _raw_args) {{\n\
             const uint64_t* _a = reinterpret_cast<const uint64_t*>(_raw_args);\n\
             {sym}(\n        {}\n    );\n\
         }}",
        args.join(",\n        ")
    );
}

#[expect(
    clippy::too_many_lines,
    reason = "Dispatches all KernelBody variants into C++20 SIMD codegen."
)]
pub(crate) fn emit_cpu_program_body(
    src: &mut String,
    entry_symbol: &str,
    program: &KernelProgram,
    arch: TargetArch,
) -> anyhow::Result<[u32; 3]> {
    let req = EpilogueRequirements::analyze(&program.epilogue);
    let launch_grid = match &program.body {
        KernelBody::QuantGemv {
            m,
            k,
            weight_enc,
            act_enc,
            out_enc,
            grouped_experts,
        } => emit_quant_gemv(
            src,
            entry_symbol,
            *m,
            *k,
            *weight_enc,
            *act_enc,
            *out_enc,
            *grouped_experts,
            program,
            arch,
            req,
        ),
        KernelBody::TiledGemm {
            m,
            n,
            k,
            weight_enc,
            act_enc,
            out_enc,
            trans_a,
            trans_b,
            accumulate,
        } => emit_tiled_gemm(
            src,
            entry_symbol,
            *m,
            *n,
            *k,
            *weight_enc,
            *act_enc,
            *out_enc,
            *trans_a,
            *trans_b,
            *accumulate,
            program,
            arch,
            req,
        ),
        KernelBody::RmsNorm {
            hidden,
            eps,
            one_plus_weight,
            residual_add,
            ..
        } => emit_rms_norm(
            src,
            entry_symbol,
            *hidden,
            *eps,
            *one_plus_weight,
            *residual_add,
            program,
            arch,
            req,
        ),
        KernelBody::SwiGluFused {
            hidden,
            intermediate,
            weight_enc,
            act_enc,
            out_enc,
            ..
        } => emit_swiglu_fused(
            src,
            entry_symbol,
            *hidden,
            *intermediate,
            *weight_enc,
            *act_enc,
            *out_enc,
            program,
            arch,
            req,
        ),
        KernelBody::MoeCombine {
            hidden,
            top_k,
            weight_enc,
            shared_gate,
        } => emit_moe_combine(
            src,
            entry_symbol,
            *hidden,
            *top_k,
            *weight_enc,
            *shared_gate,
            program,
            arch,
            req,
        ),
        KernelBody::AttentionDecode {
            head_dim,
            num_q_heads,
            num_kv_heads,
            kv_enc,
            split_kv,
            sliding_window,
            sink_tokens,
            logit_softcap,
            gqa_group_shared,
            output_gate,
            paged_block_size,
        } => emit_attention_decode(
            src,
            entry_symbol,
            *head_dim,
            *num_q_heads,
            *num_kv_heads,
            *kv_enc,
            *split_kv,
            *sliding_window,
            *sink_tokens,
            *logit_softcap,
            *gqa_group_shared,
            *output_gate,
            *paged_block_size,
            program,
            arch,
            req,
        ),
        KernelBody::AttentionSplitReduce {
            head_dim,
            num_q_heads,
            split_kv,
            out_enc,
            ..
        } => emit_attention_split_reduce(
            src,
            entry_symbol,
            *head_dim,
            *num_q_heads,
            *split_kv,
            *out_enc,
            program,
            arch,
            req,
        ),
        KernelBody::AttentionPrefill {
            head_dim,
            num_q_heads,
            num_kv_heads,
            sliding_window,
            logit_softcap,
            causal,
            ..
        } => emit_attention_prefill(
            src,
            entry_symbol,
            *head_dim,
            *num_q_heads,
            *num_kv_heads,
            *sliding_window,
            *logit_softcap,
            *causal,
            program,
            arch,
            req,
        ),
        KernelBody::MlaDecode {
            kv_lora_rank,
            qk_rope_head_dim,
            v_head_dim,
            num_q_heads,
            kv_enc,
            split_kv,
        } => emit_mla_decode(
            src,
            entry_symbol,
            *kv_lora_rank,
            *qk_rope_head_dim,
            *v_head_dim,
            *num_q_heads,
            *kv_enc,
            *split_kv,
            program,
            arch,
            req,
        ),
        KernelBody::RecurrentGdnStep {
            head_dim,
            num_heads,
            state_enc,
            num_k_heads,
            l2_norm_qk,
            gated_rmsnorm,
        } => emit_recurrent_gdn(
            src,
            entry_symbol,
            *head_dim,
            *num_heads,
            *state_enc,
            *num_k_heads,
            *l2_norm_qk,
            *gated_rmsnorm,
            program,
            arch,
            req,
        ),
        KernelBody::CausalConv1dStep {
            channels,
            kernel_size,
            silu,
            act_enc,
        } => emit_causal_conv1d(
            src,
            entry_symbol,
            *channels,
            *kernel_size,
            *silu,
            *act_enc,
            program,
            arch,
            req,
        ),
        KernelBody::RecurrentSsmStep {
            num_heads,
            head_dim,
            d_state,
            state_enc,
        } => emit_recurrent_ssm(
            src,
            entry_symbol,
            *num_heads,
            *head_dim,
            *d_state,
            *state_enc,
            program,
            arch,
            req,
        ),
        KernelBody::RopeQkNormKvWrite {
            head_dim,
            num_q_heads,
            num_kv_heads,
            rot_dim,
            rope_theta,
            one_plus_weight,
            qk_norm,
            kv_enc,
        } => emit_rope_qknorm_kv_write(
            src,
            entry_symbol,
            *head_dim,
            *num_q_heads,
            *num_kv_heads,
            *rot_dim,
            *rope_theta,
            *one_plus_weight,
            *qk_norm,
            *kv_enc,
            program,
            arch,
            req,
        ),
        KernelBody::CrossEntropyLoss {
            vocab_size,
            act_enc,
            backward,
        } => emit_cross_entropy_loss(src, entry_symbol, *vocab_size, *act_enc, *backward),
        KernelBody::RmsNormBwd {
            hidden,
            eps,
            one_plus_weight,
            act_enc,
        } => emit_rms_norm_bwd(src, entry_symbol, *hidden, *eps, *one_plus_weight, *act_enc),
        KernelBody::SiluMulBwd { hidden, act_enc } => {
            emit_silu_mul_bwd(src, entry_symbol, *hidden, *act_enc)
        }
        KernelBody::RopeBwd {
            head_dim,
            rot_dim,
            rope_theta,
            act_enc,
            ..
        } => emit_rope_bwd(
            src,
            entry_symbol,
            *head_dim,
            *rot_dim,
            *rope_theta,
            *act_enc,
        ),
        KernelBody::AttentionBwd {
            head_dim,
            causal,
            sliding_window,
            act_enc,
            ..
        } => emit_attention_bwd(
            src,
            entry_symbol,
            *head_dim,
            *causal,
            *sliding_window,
            *act_enc,
        ),
        KernelBody::AdamWStep {
            num_elems,
            param_enc,
            state_enc,
            ..
        } => emit_adamw_step(src, entry_symbol, *num_elems, *param_enc, *state_enc),
        KernelBody::FusedElementwise {
            num_inputs,
            steps,
            output_steps,
            act_enc,
        } => emit_fused_elementwise(
            src,
            entry_symbol,
            *num_inputs,
            steps,
            output_steps,
            *act_enc,
        ),
        KernelBody::EmbedLookup {
            vocab_size,
            hidden,
            weight_enc,
            out_enc,
        } => emit_embed_lookup(
            src,
            entry_symbol,
            *vocab_size,
            *hidden,
            *weight_enc,
            *out_enc,
        ),
        KernelBody::EmbedBwd {
            vocab_size,
            hidden,
            act_enc,
        } => emit_embed_bwd(src, entry_symbol, *vocab_size, *hidden, *act_enc),
        KernelBody::GradClipNorm {
            num_elems,
            max_norm,
            act_enc,
        } => emit_grad_clip_norm(src, entry_symbol, *num_elems, *max_norm, *act_enc),
        KernelBody::LayerNorm {
            hidden,
            eps,
            has_bias,
            act_enc,
        } => emit_layer_norm(src, entry_symbol, *hidden, *eps, *has_bias, *act_enc),
        KernelBody::LayerNormBwd {
            hidden,
            eps,
            has_bias,
            act_enc,
        } => emit_layer_norm_bwd(src, entry_symbol, *hidden, *eps, *has_bias, *act_enc),
        KernelBody::Softmax {
            cols,
            act_enc,
            backward,
        } => emit_softmax(src, entry_symbol, *cols, *act_enc, *backward),
        KernelBody::QuantizeMxfp8 { cols, act_enc } => {
            emit_quantize_mxfp8(src, entry_symbol, *cols, *act_enc)
        }
        KernelBody::HyperConnectionsMix {
            hidden,
            streams,
            is_down,
            eps,
            ..
        } => {
            let _ = writeln!(
                src,
                "\nextern \"C\" void {entry_symbol}(float* hyper, const float* aux, const float* w, float* out, int rows) {{\n\
                     (void)hyper; (void)aux; (void)w; (void)out; (void)rows; (void){hidden}; (void){streams}; (void){is_down}; (void){eps:?}f;\n\
                 }}"
            );
            [1, 1, 1]
        }
        KernelBody::PleGatherAdd { hidden, .. } => {
            let _ = writeln!(
                src,
                "\nextern \"C\" void {entry_symbol}(float* x, const float* table, const int* ids, int rows, float scale) {{\n\
                     for (int r = 0; r < rows; ++r) for (int c = 0; c < {hidden}; ++c) x[static_cast<size_t>(r)*{hidden}+c] += scale * table[static_cast<size_t>(ids[r])*{hidden}+c];\n\
                 }}"
            );
            [1, 1, 1]
        }
        KernelBody::MoeRouter {
            num_experts, top_k, ..
        } => {
            let _ = writeln!(
                src,
                "\nextern \"C\" void {entry_symbol}(const float* logits, const float* bias, int32_t* indices, float* weights, int rows, float route_scale) {{\n\
                     (void)logits; (void)bias; (void)indices; (void)weights; (void)rows; (void)route_scale; (void){num_experts}; (void){top_k};\n\
                 }}"
            );
            [1, 1, 1]
        }
        KernelBody::ArgmaxPartials { block_threads } => {
            let _ = writeln!(
                src,
                "\nextern \"C\" void {entry_symbol}(const float* vals, const int32_t* idxs, uint32_t* out_ids, int rows, int count, int stride) {{\n\
                     (void)vals; (void)idxs; (void)out_ids; (void)rows; (void)count; (void)stride; (void){block_threads};\n\
                 }}"
            );
            [1, 1, 1]
        }
        KernelBody::H256QuantB256f { cols, .. } => {
            let _ = writeln!(
                src,
                "\nextern \"C\" void {entry_symbol}(const float* x, int8_t* q, float* sc, int rows) {{\n\
                     (void)x; (void)q; (void)sc; (void)rows; (void){cols};\n\
                 }}"
            );
            [1, 1, 1]
        }
        KernelBody::Hint4XlGemm { m, n, k, .. } => {
            let _ = writeln!(
                src,
                "\nextern \"C\" void {entry_symbol}(const int8_t* a, const float* asc, const uint8_t* codes, const uint8_t* sels, const float* wsc, const int8_t* lut, float* out) {{\n\
                     (void)a; (void)asc; (void)codes; (void)sels; (void)wsc; (void)lut; (void)out; (void){m}; (void){n}; (void){k};\n\
                 }}"
            );
            [1, 1, 1]
        }
        KernelBody::Hint4XlMoe {
            hidden,
            intermediate,
            top_k,
            ..
        } => {
            let _ = writeln!(
                src,
                "\nextern \"C\" void {entry_symbol}(const int8_t* x, const float* xsc, const int* ids, const uint8_t* w, const uint8_t* sel, const float* sc, const int8_t* lut, float* out) {{\n\
                     (void)x; (void)xsc; (void)ids; (void)w; (void)sel; (void)sc; (void)lut; (void)out; (void){hidden}; (void){intermediate}; (void){top_k};\n\
                 }}"
            );
            [1, 1, 1]
        }
        KernelBody::TileProgram(tp) => emit_tile_program_cpu(src, entry_symbol, tp, program),
        KernelBody::ScalarKernel(spec) => {
            let (mut kernel, _report) = super::lower_to_block_ir::try_lower_to_block_ir(program)
                .ok_or_else(|| {
                anyhow::anyhow!("ScalarKernel `{entry_symbol}` failed to lower to BlockIr")
            })??;
            entry_symbol.clone_into(&mut kernel.name);
            let grid_exprs = super::emit_block_cpu::scalar_kernel_cpu_grid_exprs(
                spec,
                kernel.launch.block_dim[0],
                program.schedule.reduce_scope,
            );
            super::emit_block_cpu::emit_block_kernel_cpu(
                src,
                &kernel,
                [&grid_exprs[0], &grid_exprs[1], &grid_exprs[2]],
            )
        }
        KernelBody::Contract(c) => emit_contract_cpu(src, entry_symbol, c, program, arch),
        KernelBody::TiledGemmDesc(g) => {
            if g.is_modelopt_nvfp4() || g.is_u32_bf16() || g.is_strided_io() {
                anyhow::bail!(
                    "canonical TiledGemmDesc `{entry_symbol}` C++ CPU lowering has been retired; use `laminar_runtime::cpu_rust::RustCpuRuntime`"
                );
            }
            emit_tiled_gemm_desc_cpu(src, entry_symbol, g, program, arch)
        }
        KernelBody::Scan(s) => emit_scan_cpu(src, entry_symbol, s, program),
        KernelBody::AttentionDesc(_) => {
            anyhow::bail!(
                "canonical AttentionDesc `{entry_symbol}` C++ CPU lowering has been retired; use `laminar_runtime::cpu_rust::RustCpuRuntime`"
            );
        }
        KernelBody::DflashDesc(_) => {
            anyhow::bail!(
                "canonical DflashDesc `{entry_symbol}` C++ CPU lowering has been retired; use `laminar_runtime::cpu_rust::RustCpuRuntime`"
            );
        }
        KernelBody::UtilityDesc(u)
            if matches!(
                u.op,
                crate::dsl::utility_ir::UtilityOp::Fwht256Bf16ToF32
                    | crate::dsl::utility_ir::UtilityOp::Fwht256Bf16
            ) =>
        {
            let (mut kernel, _report) = super::lower_to_block_ir::try_lower_to_block_ir(program)
                .ok_or_else(|| {
                anyhow::anyhow!("UtilityDesc `{entry_symbol}` failed to lower to BlockIr")
            })??;
            entry_symbol.clone_into(&mut kernel.name);
            super::emit_block_cpu::emit_block_kernel_cpu(src, &kernel, ["(k / 256u)", "rows", "1u"])
        }
        KernelBody::UtilityDesc(_) => {
            anyhow::bail!(
                "canonical UtilityDesc `{entry_symbol}` C++ CPU lowering has been retired; use `laminar_runtime::cpu_rust::RustCpuRuntime`"
            );
        }
        KernelBody::MoeDesc(_) => {
            anyhow::bail!(
                "canonical MoeDesc `{entry_symbol}` C++ CPU lowering has been retired; use `laminar_runtime::cpu_rust::RustCpuRuntime`"
            );
        }
        KernelBody::Custom(custom) => {
            if custom.resolve_target(arch).is_none()
                && let Some(fallback) = &custom.fallback_op
            {
                let mut fb_prog = program.clone();
                entry_symbol.clone_into(&mut fb_prog.name);
                fb_prog.body = (**fallback).clone();
                return emit_cpu_program_body(src, entry_symbol, &fb_prog, arch);
            }
            emit_custom_cpu(src, entry_symbol, custom, program, arch, req)?
        }
    };

    Ok(launch_grid)
}

fn sanitize_ident(name: &str) -> String {
    let mut out = String::with_capacity(name.len());
    for (idx, ch) in name.chars().enumerate() {
        if ch.is_ascii_alphanumeric() || ch == '_' {
            if idx == 0 && ch.is_ascii_digit() {
                out.push('_');
            }
            out.push(ch);
        } else {
            out.push('_');
        }
    }
    if out.is_empty() {
        "siphon_cpu_kernel".to_owned()
    } else {
        out
    }
}

const fn target_attr(arch: TargetArch) -> &'static str {
    match arch {
        TargetArch::CpuAvx512 => "__attribute__((target(\"avx512f,avx512vl,avx512bw,fma\"))) ",
        TargetArch::CpuAvx2 => "__attribute__((target(\"avx2,fma\"))) ",
        _ => "",
    }
}

#[expect(
    clippy::too_many_lines,
    reason = "Emits self-contained C++20 SIMD dot-product and quantization helpers."
)]
fn emit_header(out: &mut String, program: &KernelProgram, arch: TargetArch) {
    let simd_inc = "#if defined(__x86_64__) || defined(_M_X64)\n#include <immintrin.h>\n#elif defined(__aarch64__) || defined(__ARM_NEON)\n#include <arm_neon.h>\n#endif";
    let simd_dot_impl = CPU_SIMD_DOT_CPP;

    let _ = writeln!(
        out,
        "// Auto-generated by Siphon Tile-Schedule Kernel DSL (C++20 CPU SIMD: {arch})\n\
         // Program: {} ({})\n\
         // Description: {}\n\
         \n\
         #include <algorithm>\n\
         #include <atomic>\n\
         #include <cmath>\n\
         #include <cstddef>\n\
         #include <cstdint>\n\
         #include <cstring>\n\
         #include <fstream>\n\
         #include <mutex>\n\
         #include <sstream>\n\
         #include <string>\n\
         #include <thread>\n\
         #include <type_traits>\n\
         #include <vector>\n\
         #if defined(__linux__)\n\
         #include <pthread.h>\n\
         #include <sched.h>\n\
         #endif\n\
         {simd_inc}\n\
         \n\
         namespace {{\n\
         \n\
         constexpr float kE2m1Lut[16] = {{\n\
              0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,\n\
             -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f\n\
         }};\n\
         \n\
         [[maybe_unused]] static inline float bf16_to_f32(uint16_t bits) {{\n\
             uint32_t u = static_cast<uint32_t>(bits) << 16;\n\
             float f;\n\
             std::memcpy(&f, &u, sizeof(f));\n\
             return f;\n\
         }}\n\
         \n\
         [[maybe_unused]] static inline float f16_to_f32(uint16_t bits) {{\n\
             uint32_t sign = (static_cast<uint32_t>(bits) & 0x8000u) << 16;\n\
             uint32_t exp_v = (bits >> 10) & 0x1fu;\n\
             uint32_t mant = bits & 0x3ffu;\n\
             uint32_t u = 0u;\n\
             if (exp_v == 0u) {{\n\
                 if (mant != 0u) {{\n\
                     float v = std::ldexp(static_cast<float>(mant), -24);\n\
                     return sign ? -v : v;\n\
                 }}\n\
                 u = sign;\n\
             }} else if (exp_v == 31u) {{\n\
                 u = sign | 0x7f800000u | (mant << 13);\n\
             }} else {{\n\
                 u = sign | ((exp_v + 112u) << 23) | (mant << 13);\n\
             }}\n\
             float f;\n\
             std::memcpy(&f, &u, sizeof(f));\n\
             return f;\n\
         }}\n\
         \n\
         [[maybe_unused]] static inline uint16_t f32_to_bf16_bits(float v) {{\n\
             uint32_t u;\n\
             std::memcpy(&u, &v, sizeof(u));\n\
             return static_cast<uint16_t>((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);\n\
         }}\n\
         \n\
         [[maybe_unused]] static inline uint16_t f32_to_f16_bits(float v) {{\n\
             uint32_t u;\n\
             std::memcpy(&u, &v, sizeof(u));\n\
             uint32_t sign = (u >> 16) & 0x8000u;\n\
             int32_t exp_v = static_cast<int32_t>((u >> 23) & 0xffu) - 112;\n\
             uint32_t mant = u & 0x7fffffu;\n\
             if (exp_v <= 0) return static_cast<uint16_t>(sign);\n\
             if (exp_v >= 31) return static_cast<uint16_t>(sign | 0x7bffu);\n\
             return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp_v) << 10) | ((mant + 0x1000u) >> 13));\n\
         }}\n\
         \n\
         [[maybe_unused]] static inline float e4m3_to_f32_slow(uint8_t bits) {{\n\
             uint32_t sign = (bits >> 7) & 1u;\n\
             uint32_t exp_v = (bits >> 3) & 0xfu;\n\
             uint32_t mant = bits & 0x7u;\n\
             float val = (exp_v == 0u)\n\
                 ? std::ldexp(static_cast<float>(mant), -9)\n\
                 : ((exp_v == 15u && mant == 7u) ? 0.0f : std::ldexp(1.0f + static_cast<float>(mant) * 0.125f, static_cast<int>(exp_v) - 7));\n\
             return sign ? -val : val;\n\
         }}\n\
         \n\
         [[maybe_unused]] static inline const float* e4m3_lut() {{\n\
             static float lut[256];\n\
             static bool init = false;\n\
             if (!init) {{\n\
                 for (int i = 0; i < 256; ++i) lut[i] = e4m3_to_f32_slow(static_cast<uint8_t>(i));\n\
                 init = true;\n\
             }}\n\
             return lut;\n\
         }}\n\
         \n\
         [[maybe_unused]] static inline float e4m3_to_f32(uint8_t bits) {{ return e4m3_lut()[bits]; }}\n\
         \n\
         [[maybe_unused]] static inline float ue8m0_to_f32(uint8_t bits) {{\n\
             uint32_t u = bits == 0u ? 0x00400000u : (static_cast<uint32_t>(bits) << 23);\n\
             float f;\n\
             std::memcpy(&f, &u, sizeof(f));\n\
             return f;\n\
         }}\n\
         \n\
         [[maybe_unused]] static inline uint8_t amax_to_ue8m0(float amax) {{\n\
             float scaled = std::max(amax / 448.0f, 1.17549435e-38f);\n\
             uint32_t bits;\n\
             std::memcpy(&bits, &scaled, sizeof(bits));\n\
             uint32_t exp_u = (bits >> 23) & 0xffu;\n\
             if ((bits & 0x7fffffu) != 0u && exp_u < 254u) exp_u += 1u;\n\
             return static_cast<uint8_t>(exp_u);\n\
         }}\n\
         \n\
         [[maybe_unused]] static inline uint8_t f32_to_fp8_e4m3_bits(float v) {{\n\
             uint32_t sign = (v < 0.0f) ? 0x80u : 0u;\n\
             float a = std::clamp(std::fabs(v), 0.0f, 448.0f);\n\
             if (a < 0.015625f) {{\n\
                 int sm = static_cast<int>(std::nearbyint(a * 512.0f));\n\
                 if (sm <= 0) return static_cast<uint8_t>(sign);\n\
                 if (sm >= 8) return static_cast<uint8_t>(sign | (1u << 3));\n\
                 return static_cast<uint8_t>(sign | static_cast<uint32_t>(sm));\n\
             }}\n\
             int e;\n\
             float m = std::frexp(a, &e);\n\
             int exp_biased = e + 6;\n\
             int mant = static_cast<int>(std::nearbyint((m * 2.0f - 1.0f) * 8.0f));\n\
             if (mant >= 8) {{ mant = 0; exp_biased += 1; }}\n\
             if (exp_biased >= 15) {{ exp_biased = 15; if (mant > 6) mant = 6; }}\n\
             return static_cast<uint8_t>(sign | (static_cast<uint32_t>(exp_biased) << 3) | static_cast<uint32_t>(mant));\n\
         }}\n\
         \n\
         [[maybe_unused]] static inline uint8_t f32_to_e2m1_nibble(float v) {{\n\
             uint8_t sign = v < 0.0f ? 8u : 0u;\n\
             float a = std::min(std::fabs(v), 6.0f);\n\
             uint8_t code = (a < 0.25f) ? 0u : (a < 0.75f) ? 1u : (a < 1.25f) ? 2u :\n\
                            (a < 1.75f) ? 3u : (a < 2.50f) ? 4u : (a < 3.50f) ? 5u :\n\
                            (a < 5.00f) ? 6u : 7u;\n\
             return static_cast<uint8_t>(sign | code);\n\
         }}\n\
         \n\
         [[maybe_unused]] static inline float sigmoid_f32(float x) {{ return 1.0f / (1.0f + std::exp(-x)); }}\n\
         [[maybe_unused]] static inline float silu_f32(float x) {{ return x * sigmoid_f32(x); }}\n\
         [[maybe_unused]] static inline float softplus_f32(float x) {{ return (x > 20.0f) ? x : std::log1p(std::exp(x)); }}\n\
         \n\
         {simd_dot_impl}\n\
         \n\
         [[maybe_unused]] static inline float simd_dot16_f32(const float* a, const float* b) {{\n\
             return simd_dot_f32(a, b, 16);\n\
         }}\n\
         \n\
         [[maybe_unused]] static inline float dot_nvfp4_row(const uint8_t* wr, const uint8_t* sr, const float* xf, int K) {{\n\
             const float* lut = e4m3_lut();\n\
             float acc = 0.0f;\n\
             alignas(64) float tmp[16];\n\
             const int groups = K >> 4;\n\
             for (int g = 0; g < groups; ++g) {{\n\
                 const float sc = sr ? lut[sr[g]] : 1.0f;\n\
                 const uint8_t* gp = wr + static_cast<size_t>(g) * 8;\n\
                 for (int bi = 0; bi < 8; ++bi) {{\n\
                     const uint8_t pk = gp[bi];\n\
                     tmp[bi * 2] = kE2m1Lut[pk & 0xfu];\n\
                     tmp[bi * 2 + 1] = kE2m1Lut[pk >> 4];\n\
                 }}\n\
                 acc = std::fma(sc, simd_dot16_f32(tmp, xf + g * 16), acc);\n\
             }}\n\
             return acc;\n\
         }}\n\
         \n\
         [[maybe_unused]] static inline float dot_q4g64_row(const uint8_t* wr, const uint16_t* sb, const float* xf, int K) {{\n\
             float acc = 0.0f;\n\
             alignas(64) float tmp[64];\n\
             const int groups = K >> 6;\n\
             for (int g = 0; g < groups; ++g) {{\n\
                 const float sc = sb ? f16_to_f32(sb[g * 2]) : 1.0f;\n\
                 const float bi = sb ? f16_to_f32(sb[g * 2 + 1]) : -8.0f;\n\
                 const uint8_t* gp = wr + static_cast<size_t>(g) * 32;\n\
                 for (int i = 0; i < 32; ++i) {{\n\
                     const uint8_t pk = gp[i];\n\
                     tmp[i * 2] = static_cast<float>(pk & 0xfu) * sc + bi;\n\
                     tmp[i * 2 + 1] = static_cast<float>(pk >> 4) * sc + bi;\n\
                 }}\n\
                 acc += simd_dot_f32(tmp, xf + g * 64, 64);\n\
             }}\n\
             return acc;\n\
         }}\n\
         \n\
         [[maybe_unused]] static inline float dot_q4g32_row(const uint8_t* wr, const uint16_t* sr, const float* xf, int K) {{\n\
             float acc = 0.0f;\n\
             alignas(64) float tmp[32];\n\
             const int groups = K >> 5;\n\
             for (int g = 0; g < groups; ++g) {{\n\
                 const float sc = sr ? f16_to_f32(sr[g]) : 1.0f;\n\
                 const uint8_t* gp = wr + static_cast<size_t>(g) * 16;\n\
                 for (int i = 0; i < 16; ++i) {{\n\
                     const uint8_t pk = gp[i];\n\
                     tmp[i * 2] = static_cast<float>(static_cast<int>(pk & 0xfu) - 8);\n\
                     tmp[i * 2 + 1] = static_cast<float>(static_cast<int>(pk >> 4) - 8);\n\
                 }}\n\
                 acc = std::fma(sc, simd_dot_f32(tmp, xf + g * 32, 32), acc);\n\
             }}\n\
             return acc;\n\
         }}\n\
         \n\
         [[maybe_unused]] static inline float dot_fp8_row(const uint8_t* wr, const uint8_t* sr, const float* xf, int K, bool is_mx) {{\n\
             const float* lut = e4m3_lut();\n\
             float acc = 0.0f;\n\
             alignas(64) float tmp[32];\n\
             int c = 0;\n\
             for (; c + 32 <= K; c += 32) {{\n\
                 for (int i = 0; i < 32; ++i) tmp[i] = lut[wr[c + i]];\n\
                 const float sc = (is_mx && sr) ? ue8m0_to_f32(sr[c >> 5]) : 1.0f;\n\
                 acc = std::fma(sc, simd_dot_f32(tmp, xf + c, 32), acc);\n\
             }}\n\
             for (; c < K; ++c) acc = std::fma(lut[wr[c]], xf[c], acc);\n\
             return acc;\n\
         }}\n\
         \n\
         [[maybe_unused]] static inline float dot_i8_row(const int8_t* wr, const float* xf, int K) {{\n\
             float acc = 0.0f;\n\
             alignas(64) float tmp[32];\n\
             int c = 0;\n\
             for (; c + 32 <= K; c += 32) {{\n\
                 for (int i = 0; i < 32; ++i) tmp[i] = static_cast<float>(wr[c + i]);\n\
                 acc += simd_dot_f32(tmp, xf + c, 32);\n\
             }}\n\
             for (; c < K; ++c) acc = std::fma(static_cast<float>(wr[c]), xf[c], acc);\n\
             return acc;\n\
         }}\n\
         \n\
         [[maybe_unused]] static inline float dot_bf16_row(const uint16_t* wr, const float* xf, int K) {{\n\
             float acc = 0.0f;\n\
             alignas(64) float tmp[32];\n\
             int c = 0;\n\
             for (; c + 32 <= K; c += 32) {{\n\
                 for (int i = 0; i < 32; ++i) tmp[i] = bf16_to_f32(wr[c + i]);\n\
                 acc += simd_dot_f32(tmp, xf + c, 32);\n\
             }}\n\
             for (; c < K; ++c) acc = std::fma(bf16_to_f32(wr[c]), xf[c], acc);\n\
             return acc;\n\
         }}\n\
         \n\
         [[maybe_unused]] static inline float dot_f16_row(const uint16_t* wr, const float* xf, int K) {{\n\
             float acc = 0.0f;\n\
             alignas(64) float tmp[32];\n\
             int c = 0;\n\
             for (; c + 32 <= K; c += 32) {{\n\
                 for (int i = 0; i < 32; ++i) tmp[i] = f16_to_f32(wr[c + i]);\n\
                 acc += simd_dot_f32(tmp, xf + c, 32);\n\
             }}\n\
             for (; c < K; ++c) acc = std::fma(f16_to_f32(wr[c]), xf[c], acc);\n\
             return acc;\n\
         }}\n\
         \n\
         }}  // namespace\n",
        program.name,
        program.body.kind_name(),
        program.description,
    );
    out.push_str("\nnamespace {\n");
    emit_cpu_hybrid_and_microkernels(out);
    out.push_str("}  // namespace\n");
}

#[expect(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    reason = "Passes unpacked KernelBody::QuantGemv fields directly for C++ SIMD codegen."
)]
fn emit_quant_gemv(
    out: &mut String,
    sym: &str,
    m: usize,
    k: usize,
    weight_enc: QuantEncoding,
    act_enc: QuantEncoding,
    out_enc: QuantEncoding,
    _grouped_experts: Option<usize>,
    program: &KernelProgram,
    arch: TargetArch,
    req: EpilogueRequirements,
) -> [u32; 3] {
    let w_ty = weight_enc.cpp_storage_type();
    let act_ty = act_enc.cpp_storage_type();
    let effective_out = req.quantize_out.unwrap_or(out_enc);
    let out_ty = if req.split_k_atomic_add || req.weighted_scatter_add {
        "float"
    } else {
        effective_out.cpp_storage_type()
    };
    let act_load = match act_enc {
        QuantEncoding::Bf16 => "bf16_to_f32(x[c])",
        QuantEncoding::F16 => "f16_to_f32(x[c])",
        QuantEncoding::Fp8E4m3 | QuantEncoding::Mxfp8 => "e4m3_to_f32(x[c])",
        _ => "static_cast<float>(x[c])",
    };
    let res_load = match act_enc {
        QuantEncoding::Bf16 => "bf16_to_f32(residual[row])",
        QuantEncoding::F16 => "f16_to_f32(residual[row])",
        _ => "static_cast<float>(residual[row])",
    };

    let is_f32_weights = matches!(
        weight_enc,
        QuantEncoding::F64
            | QuantEncoding::F32
            | QuantEncoding::U8
            | QuantEncoding::U16
            | QuantEncoding::I32
            | QuantEncoding::U32
            | QuantEncoding::I64
            | QuantEncoding::U64
    );
    let _ = writeln!(
        out,
        "extern \"C\" {}void {sym}(\n\
             const {w_ty}* w,\n\
             const uint8_t* w_scales,\n\
             const float* w_outer,\n\
             const {act_ty}* x,\n\
             {out_ty}* out,\n\
             const {act_ty}* residual,\n\
             const float* bias,\n\
             uint8_t* out_scales,\n\
             int M,\n\
             int K\n\
         ) {{\n\
             (void)w_scales; (void)bias; (void)out_scales; (void)residual;\n\
             constexpr int kDefaultM = {m};\n\
             constexpr int kDefaultK = {k};\n\
             (void)kDefaultM; (void)kDefaultK;\n\
             if (M <= 0 || K <= 0) return;",
        target_attr(arch)
    );
    if act_enc == QuantEncoding::F32 {
        let _ = writeln!(out, "    const float* x_ptr = x;");
    } else {
        let _ = writeln!(
            out,
            "    thread_local std::vector<float> x_f32;\n\
                 if (x_f32.size() < static_cast<size_t>(K)) x_f32.resize(static_cast<size_t>(K));\n\
                 for (int c = 0; c < K; ++c) x_f32[static_cast<size_t>(c)] = {act_load};\n\
                 const float* x_ptr = x_f32.data();"
        );
    }
    let _ = writeln!(
        out,
        "    const float inv_block_scale = 1.0f;\n\
             const uint8_t block_ue8m0 = 127u;\n\
             (void)inv_block_scale; (void)block_ue8m0;\n\
             const int n_groups = (M + 3) / 4;\n\
             auto run_groups = [&](int32_t gb, int32_t ge) {{\n\
                 for (int32_t g = gb; g < ge; ++g) {{\n\
                     const int r0 = g * 4;\n\
                     const int rm = std::min(4, M - r0);"
    );

    let val_expr = match weight_enc {
        QuantEncoding::Nvfp4 => {
            "dot_nvfp4_row(\n\
                 reinterpret_cast<const uint8_t*>(w) + static_cast<size_t>(row) * static_cast<size_t>(K >> 1),\n\
                 w_scales ? (w_scales + static_cast<size_t>(row) * static_cast<size_t>(K >> 4)) : nullptr,\n\
                 x_ptr, K)"
        }
        QuantEncoding::Int4G64 => {
            "dot_q4g64_row(\n\
                 reinterpret_cast<const uint8_t*>(w) + static_cast<size_t>(row) * static_cast<size_t>(K >> 1),\n\
                 w_scales ? (reinterpret_cast<const uint16_t*>(w_scales) + static_cast<size_t>(row) * static_cast<size_t>(K >> 5)) : nullptr,\n\
                 x_ptr, K)"
        }
        QuantEncoding::Int4G32 => {
            "dot_q4g32_row(\n\
                 reinterpret_cast<const uint8_t*>(w) + static_cast<size_t>(row) * static_cast<size_t>(K >> 1),\n\
                 w_scales ? (reinterpret_cast<const uint16_t*>(w_scales) + static_cast<size_t>(row) * static_cast<size_t>(K >> 5)) : nullptr,\n\
                 x_ptr, K)"
        }
        QuantEncoding::Mxfp8 => {
            "dot_fp8_row(\n\
                 reinterpret_cast<const uint8_t*>(w) + static_cast<size_t>(row) * static_cast<size_t>(K),\n\
                 w_scales ? (w_scales + static_cast<size_t>(row) * static_cast<size_t>(K >> 5)) : nullptr,\n\
                 x_ptr, K, true)"
        }
        QuantEncoding::Fp8E4m3 => {
            "dot_fp8_row(\n\
                 reinterpret_cast<const uint8_t*>(w) + static_cast<size_t>(row) * static_cast<size_t>(K),\n\
                 nullptr, x_ptr, K, false)"
        }
        QuantEncoding::Int8 => {
            "dot_i8_row(\n\
                 reinterpret_cast<const int8_t*>(w) + static_cast<size_t>(row) * static_cast<size_t>(K),\n\
                 x_ptr, K)"
        }
        QuantEncoding::Bf16 => {
            "dot_bf16_row(\n\
                 reinterpret_cast<const uint16_t*>(w) + static_cast<size_t>(row) * static_cast<size_t>(K),\n\
                 x_ptr, K)"
        }
        QuantEncoding::F16 => {
            "dot_f16_row(\n\
                 reinterpret_cast<const uint16_t*>(w) + static_cast<size_t>(row) * static_cast<size_t>(K),\n\
                 x_ptr, K)"
        }
        QuantEncoding::F64
        | QuantEncoding::F32
        | QuantEncoding::U8
        | QuantEncoding::U16
        | QuantEncoding::I32
        | QuantEncoding::U32
        | QuantEncoding::I64
        | QuantEncoding::U64 => {
            "simd_dot_f32(\n\
                 reinterpret_cast<const float*>(w) + static_cast<size_t>(row) * static_cast<size_t>(K),\n\
                 x_ptr, K)"
        }
    };

    let epilogue_ctx = EpilogueContext {
        acc: "val",
        gate: "val",
        outer_scale: "outer_scale",
        residual_expr: res_load,
        bias_expr: "bias[row]",
        scatter_weight: "1.0f",
        out_buf: "out",
        out_scale_buf: "out_scales",
        out_idx: "row",
        default_out_enc: effective_out,
        indent: "                ",
    };
    let ep_code = emit_cpu_epilogue(&program.epilogue, &epilogue_ctx);
    if is_f32_weights && weight_enc == QuantEncoding::F32 {
        let _ = writeln!(
            out,
            "            if (rm == 4) {{\n\
                             float acc4[4];\n\
                             const float* wf = reinterpret_cast<const float*>(w) + static_cast<size_t>(r0) * static_cast<size_t>(K);\n\
                             gemv_dot4_f32(wf, wf + K, wf + static_cast<size_t>(2) * K, wf + static_cast<size_t>(3) * K, x_ptr, K, acc4);\n\
                             for (int ri = 0; ri < 4; ++ri) {{\n\
                                 const int row = r0 + ri;\n\
                                 float val = acc4[ri];\n\
                                 const float outer_scale = w_outer ? w_outer[row] : 1.0f;\n\
             {ep_code}\n\
                             }}\n\
                         }} else {{\n\
                             for (int ri = 0; ri < rm; ++ri) {{\n\
                                 const int row = r0 + ri;\n\
                                 float val = {val_expr};\n\
                                 const float outer_scale = w_outer ? w_outer[row] : 1.0f;\n\
             {ep_code}\n\
                             }}\n\
                         }}"
        );
    } else {
        let _ = writeln!(
            out,
            "            for (int ri = 0; ri < rm; ++ri) {{\n\
                             const int row = r0 + ri;\n\
                             float val = {val_expr};\n\
                             const float outer_scale = w_outer ? w_outer[row] : 1.0f;\n\
             {ep_code}\n\
                         }}"
        );
    }
    let _ = writeln!(
        out,
        "        }}\n\
             }};\n\
             const int64_t total_macs = static_cast<int64_t>(M) * static_cast<int64_t>(K);\n\
             if (total_macs >= 32768LL && n_groups >= 4) {{\n\
                 const bool use_e = (total_macs >= 262144LL);\n\
                 const int32_t e_tail = std::min(n_groups / 3, 16);\n\
                 get_kernel_hybrid_pool().parallel_for(n_groups, 2, e_tail, use_e, run_groups);\n\
             }} else {{\n\
                 run_groups(0, n_groups);\n\
             }}\n\
         }}"
    );
    [1, 1, 1]
}

#[expect(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    reason = "Emits HybridPool + CpuMma FP32 and VNNI INT8 tiled GEMM C++ SIMD codegen."
)]
fn emit_tiled_gemm(
    out: &mut String,
    sym: &str,
    m: usize,
    n: usize,
    k: usize,
    weight_enc: QuantEncoding,
    act_enc: QuantEncoding,
    out_enc: QuantEncoding,
    trans_a: bool,
    trans_b: bool,
    accumulate: bool,
    program: &KernelProgram,
    arch: TargetArch,
    req: EpilogueRequirements,
) -> [u32; 3] {
    if trans_a || !trans_b || accumulate {
        return emit_tiled_gemm_general(
            out, sym, m, n, k, weight_enc, act_enc, out_enc, trans_a, trans_b, accumulate,
        );
    }
    let act_ty = act_enc.cpp_storage_type();
    let w_ty = weight_enc.cpp_storage_type();
    let effective_out = req.quantize_out.unwrap_or(out_enc);
    let out_ty = effective_out.cpp_storage_type();
    let a_load = match act_enc {
        QuantEncoding::Bf16 => "bf16_to_f32(a[static_cast<size_t>(r) * K + kk])",
        QuantEncoding::F16 => "f16_to_f32(a[static_cast<size_t>(r) * K + kk])",
        QuantEncoding::Fp8E4m3 | QuantEncoding::Mxfp8 => {
            "e4m3_to_f32(a[static_cast<size_t>(r) * K + kk])"
        }
        _ => "static_cast<float>(a[static_cast<size_t>(r) * K + kk])",
    };
    let b_load = match weight_enc {
        QuantEncoding::Bf16 => "bf16_to_f32(b[static_cast<size_t>(c) * K + kk])",
        QuantEncoding::F16 => "f16_to_f32(b[static_cast<size_t>(c) * K + kk])",
        QuantEncoding::Fp8E4m3 | QuantEncoding::Mxfp8 => {
            "e4m3_to_f32(b[static_cast<size_t>(c) * K + kk])"
        }
        _ => "static_cast<float>(b[static_cast<size_t>(c) * K + kk])",
    };
    let res_load = match act_enc {
        QuantEncoding::Bf16 => "bf16_to_f32(residual[out_idx])",
        QuantEncoding::F16 => "f16_to_f32(residual[out_idx])",
        _ => "static_cast<float>(residual[out_idx])",
    };

    let mma = resolve_cpu_mma(arch, program.schedule.mma, act_enc, weight_enc);
    let shape = cpu_mma_shape(mma);
    let use_vnni = shape.is_vnni
        && matches!(act_enc, QuantEncoding::U8 | QuantEncoding::Int8)
        && weight_enc == QuantEncoding::Int8;

    let epilogue_ctx = EpilogueContext {
        acc: "val",
        gate: "val",
        outer_scale: "1.0f",
        residual_expr: res_load,
        bias_expr: "0.0f",
        scatter_weight: "1.0f",
        out_buf: "out",
        out_scale_buf: "nullptr",
        out_idx: "out_idx",
        default_out_enc: effective_out,
        indent: "                        ",
    };
    let ep_code = emit_cpu_epilogue(&program.epilogue, &epilogue_ctx);

    let _ = writeln!(
        out,
        "// CpuMma={mma:?} (Mr={}, Nr={}, vnni={use_vnni}) + KernelHybridPool\n\
         extern \"C\" {}void {sym}(\n\
             const {act_ty}* a,\n\
             const {w_ty}* b,\n\
             {out_ty}* out,\n\
             const {act_ty}* residual,\n\
             int M,\n\
             int N,\n\
             int K\n\
         ) {{\n\
             (void)residual;\n\
             constexpr int kDefaultM = {m};\n\
             constexpr int kDefaultN = {n};\n\
             constexpr int kDefaultK = {k};\n\
             constexpr int kMr = {};\n\
             constexpr int kNr = {};\n\
             (void)kDefaultM; (void)kDefaultN; (void)kDefaultK;\n\
             if (M <= 0 || N <= 0 || K <= 0) return;\n\
             const float inv_block_scale = 1.0f;\n\
             const uint8_t block_ue8m0 = 127u;\n\
             (void)inv_block_scale; (void)block_ue8m0;\n\
             const int n_blocks = (N + kNr - 1) / kNr;\n\
             const int m_strip = kMr * 8;\n\
             const int m_chunks = (n_blocks >= 16) ? 1 : std::max(1, (M + m_strip - 1) / m_strip);\n\
             const int total_tiles = m_chunks * n_blocks;",
        shape.mr,
        shape.nr,
        target_attr(arch),
        shape.mr,
        shape.nr,
    );

    if use_vnni {
        let is_signed_a = act_enc == QuantEncoding::Int8;
        let is_8x12 = mma == MmaInst::CpuAvx2Vnni8x12;
        let pack_b_stride = if is_8x12 { 32 } else { 64 };
        let micro_call = if is_8x12 {
            "gemm_micro_vnni_12x8(a_strip, k_pad, b_panel.data(), k_pad, rm, c_tile, 32);"
        } else {
            "gemm_micro_vnni_6x16(a_strip, k_pad, b_panel.data(), k_pad, rm, c_tile);"
        };
        let _ = writeln!(
            out,
            "    const int k_pad = (K + 3) & ~3;\n\
                 const int kg_n = k_pad >> 2;\n\
                 auto run_tiles = [&](int32_t tb, int32_t te) {{\n\
                     thread_local std::vector<int8_t> b_panel;\n\
                     thread_local std::vector<uint8_t> a_pack;\n\
                     const size_t bp_bytes = static_cast<size_t>(kg_n) * {pack_b_stride};\n\
                     if (b_panel.size() < bp_bytes) b_panel.resize(bp_bytes);\n\
                     const size_t ap_bytes = static_cast<size_t>(kMr) * static_cast<size_t>(k_pad);\n\
                     if (a_pack.size() < ap_bytes) a_pack.resize(ap_bytes);\n\
                     alignas(64) int32_t c_tile[kMr * kNr];\n\
                     int32_t b_col_sum[kNr];\n\
                     for (int32_t tile = tb; tile < te; ++tile) {{\n\
                         const int mc = tile / n_blocks;\n\
                         const int nb = tile % n_blocks;\n\
                         const int c0 = nb * kNr;\n\
                         const int cn = std::min(kNr, N - c0);\n\
                         const int m_lo = (m_chunks == 1) ? 0 : (mc * m_strip);\n\
                         const int m_hi = (m_chunks == 1) ? M : std::min(M, m_lo + m_strip);\n\
                         std::memset(b_panel.data(), 0, bp_bytes);\n\
                         for (int ci = 0; ci < kNr; ++ci) b_col_sum[ci] = 0;\n\
                         for (int ci = 0; ci < cn; ++ci) {{\n\
                             const int8_t* brow = reinterpret_cast<const int8_t*>(b) + static_cast<size_t>(c0 + ci) * static_cast<size_t>(K);\n\
                             int32_t csum = 0;\n\
                             const int half = ci >> 3;\n\
                             const int ol = ci & 7;\n\
                             for (int kk = 0; kk < K; ++kk) {{\n\
                                 const int8_t bv = brow[kk];\n\
                                 csum += static_cast<int32_t>(bv);\n\
                                 b_panel[static_cast<size_t>(kk >> 2) * {pack_b_stride} + static_cast<size_t>(half) * 32 + static_cast<size_t>(ol) * 4 + static_cast<size_t>(kk & 3)] = bv;\n\
                             }}\n\
                             b_col_sum[ci] = csum;\n\
                         }}\n\
                         for (int r0 = m_lo; r0 < m_hi; r0 += kMr) {{\n\
                             const int rm = std::min(kMr, m_hi - r0);\n\
                             const uint8_t* a_strip = nullptr;\n\
                             if (!{is_signed_a} && (K == k_pad)) {{\n\
                                 a_strip = reinterpret_cast<const uint8_t*>(a) + static_cast<size_t>(r0) * static_cast<size_t>(K);\n\
                             }} else {{\n\
                                 for (int ri = 0; ri < rm; ++ri) {{\n\
                                     const uint8_t* src = reinterpret_cast<const uint8_t*>(a) + static_cast<size_t>(r0 + ri) * static_cast<size_t>(K);\n\
                                     uint8_t* dst = a_pack.data() + static_cast<size_t>(ri) * static_cast<size_t>(k_pad);\n\
                                     if ({is_signed_a}) {{\n\
                                         for (int kk = 0; kk < K; ++kk) dst[kk] = static_cast<uint8_t>(src[kk] ^ 0x80u);\n\
                                     }} else {{\n\
                                         std::memcpy(dst, src, static_cast<size_t>(K));\n\
                                     }}\n\
                                     for (int kk = K; kk < k_pad; ++kk) dst[kk] = 0u;\n\
                                 }}\n\
                                 a_strip = a_pack.data();\n\
                             }}\n\
                             {micro_call}\n\
                             for (int ri = 0; ri < rm; ++ri) {{\n\
                                 const size_t row_off = static_cast<size_t>(r0 + ri) * static_cast<size_t>(N) + static_cast<size_t>(c0);\n\
                                 for (int ci = 0; ci < cn; ++ci) {{\n\
                                     int32_t acc_i32 = c_tile[ri * kNr + ci];\n\
                                     if ({is_signed_a}) acc_i32 -= 128 * b_col_sum[ci];\n\
                                     float val = static_cast<float>(acc_i32);\n\
                                     const size_t out_idx = row_off + static_cast<size_t>(ci);\n\
             {ep_code}\n\
                                 }}\n\
                             }}\n\
                         }}\n\
                     }}\n\
                 }};\n\
                 const int64_t total_macs = static_cast<int64_t>(M) * static_cast<int64_t>(N) * static_cast<int64_t>(K);\n\
                 if (total_macs >= 65536LL && total_tiles >= 2) {{\n\
                     const bool use_e = (total_macs >= 8000000LL);\n\
                     const int32_t e_tail = std::min(total_tiles / 3, 12);\n\
                     get_kernel_hybrid_pool().parallel_for(total_tiles, 1, e_tail, use_e, run_tiles);\n\
                 }} else {{\n\
                     run_tiles(0, total_tiles);\n\
                 }}\n\
             }}"
        );
    } else {
        let micro_call = match mma {
            MmaInst::CpuAvx512Fma32x6 => {
                "gemm_micro_f32_6x32(a_strip, K, b_panel.data(), K, rm, c_tile);"
            }
            MmaInst::CpuNeonFma8x4 => {
                "gemm_micro_f32_4x8(a_strip, K, b_panel.data(), K, rm, c_tile);"
            }
            _ => "gemm_micro_f32_4x16(a_strip, K, b_panel.data(), K, rm, c_tile);",
        };
        let is_f32_a = act_enc == QuantEncoding::F32;
        let _ = writeln!(
            out,
            "    auto run_tiles = [&](int32_t tb, int32_t te) {{\n\
                     thread_local std::vector<float> b_panel;\n\
                     thread_local std::vector<float> a_pack;\n\
                     const size_t bp_elems = static_cast<size_t>(K) * static_cast<size_t>(kNr);\n\
                     if (b_panel.size() < bp_elems) b_panel.resize(bp_elems);\n\
                     const size_t ap_elems = static_cast<size_t>(kMr) * static_cast<size_t>(K);\n\
                     if (!{is_f32_a} && a_pack.size() < ap_elems) a_pack.resize(ap_elems);\n\
                     alignas(64) float c_tile[kMr * kNr];\n\
                     for (int32_t tile = tb; tile < te; ++tile) {{\n\
                         const int mc = tile / n_blocks;\n\
                         const int nb = tile % n_blocks;\n\
                         const int c0 = nb * kNr;\n\
                         const int cn = std::min(kNr, N - c0);\n\
                         const int m_lo = (m_chunks == 1) ? 0 : (mc * m_strip);\n\
                         const int m_hi = (m_chunks == 1) ? M : std::min(M, m_lo + m_strip);\n\
                         for (int kk = 0; kk < K; ++kk) {{\n\
                             float* bp = b_panel.data() + static_cast<size_t>(kk) * static_cast<size_t>(kNr);\n\
                             for (int ci = 0; ci < cn; ++ci) {{\n\
                                 const int c = c0 + ci;\n\
                                 bp[ci] = {b_load};\n\
                             }}\n\
                             for (int ci = cn; ci < kNr; ++ci) bp[ci] = 0.0f;\n\
                         }}\n\
                         for (int r0 = m_lo; r0 < m_hi; r0 += kMr) {{\n\
                             const int rm = std::min(kMr, m_hi - r0);\n\
                             const float* a_strip = nullptr;\n\
                             if ({is_f32_a}) {{\n\
                                 a_strip = reinterpret_cast<const float*>(a) + static_cast<size_t>(r0) * static_cast<size_t>(K);\n\
                             }} else {{\n\
                                 for (int ri = 0; ri < rm; ++ri) {{\n\
                                     const int r = r0 + ri;\n\
                                     float* dst = a_pack.data() + static_cast<size_t>(ri) * static_cast<size_t>(K);\n\
                                     for (int kk = 0; kk < K; ++kk) dst[kk] = {a_load};\n\
                                 }}\n\
                                 a_strip = a_pack.data();\n\
                             }}\n\
                             {micro_call}\n\
                             for (int ri = 0; ri < rm; ++ri) {{\n\
                                 const size_t row_off = static_cast<size_t>(r0 + ri) * static_cast<size_t>(N) + static_cast<size_t>(c0);\n\
                                 for (int ci = 0; ci < cn; ++ci) {{\n\
                                     float val = c_tile[ri * kNr + ci];\n\
                                     const size_t out_idx = row_off + static_cast<size_t>(ci);\n\
             {ep_code}\n\
                                 }}\n\
                             }}\n\
                         }}\n\
                     }}\n\
                 }};\n\
                 const int64_t total_macs = static_cast<int64_t>(M) * static_cast<int64_t>(N) * static_cast<int64_t>(K);\n\
                 if (total_macs >= 32768LL && total_tiles >= 2) {{\n\
                     const bool use_e = (total_macs >= 1500000LL);\n\
                     const int32_t e_tail = std::min(total_tiles / 3, 12);\n\
                     get_kernel_hybrid_pool().parallel_for(total_tiles, 1, e_tail, use_e, run_tiles);\n\
                 }} else {{\n\
                     run_tiles(0, total_tiles);\n\
                 }}\n\
             }}"
        );
    }
    [1, 1, 1]
}

#[expect(
    clippy::too_many_arguments,
    reason = "Passes unpacked KernelBody::RmsNorm fields directly for C++ SIMD codegen."
)]
fn emit_rms_norm(
    out: &mut String,
    sym: &str,
    hidden: usize,
    eps: f32,
    one_plus_weight: bool,
    residual_add: bool,
    program: &KernelProgram,
    arch: TargetArch,
    req: EpilogueRequirements,
) -> [u32; 3] {
    let effective_out = req.quantize_out.unwrap_or(QuantEncoding::Bf16);
    let out_ty = effective_out.cpp_storage_type();
    let weight_expr = if one_plus_weight {
        "1.0f + bf16_to_f32(weight[c])"
    } else {
        "bf16_to_f32(weight[c])"
    };

    let _ = writeln!(
        out,
        "extern \"C\" {}void {sym}(\n\
             uint16_t* x,\n\
             const uint16_t* weight,\n\
             {out_ty}* out,\n\
             const uint16_t* residual,\n\
             uint8_t* out_scales,\n\
             int rows,\n\
             int hidden\n\
         ) {{\n\
             (void)residual; (void)out_scales;\n\
             constexpr int kDefaultHidden = {hidden};\n\
             constexpr float kEps = {eps:.8e}f;\n\
             (void)kDefaultHidden;\n\
             std::vector<float> buf(static_cast<size_t>(hidden));\n\
             for (int row = 0; row < rows; ++row) {{\n\
                 const size_t base = static_cast<size_t>(row) * static_cast<size_t>(hidden);\n\
                 for (int c = 0; c < hidden; ++c) {{\n\
                     float xv = bf16_to_f32(x[base + c]);",
        target_attr(arch)
    );
    if residual_add {
        let _ = writeln!(
            out,
            "            xv += bf16_to_f32(residual[base + c]);\n\
             x[base + c] = f32_to_bf16_bits(xv);"
        );
    }
    let _ = writeln!(
        out,
        "            buf[c] = xv;\n\
         }}\n\
         const float sum_sq = simd_dot_f32(buf.data(), buf.data(), hidden);\n\
         const float inv_rms = 1.0f / std::sqrt(sum_sq / static_cast<float>(hidden) + kEps);\n\
         for (int blk = 0; blk < hidden; blk += 32) {{\n\
             const int end = std::min(blk + 32, hidden);\n\
             float amax = 0.0f;\n\
             for (int c = blk; c < end; ++c) {{\n\
                 buf[c] = buf[c] * inv_rms * ({weight_expr});\n\
                 amax = std::max(amax, std::fabs(buf[c]));\n\
             }}\n\
             const uint8_t block_ue8m0 = amax_to_ue8m0(amax);\n\
             const float inv_block_scale = 1.0f / ue8m0_to_f32(block_ue8m0);\n\
             (void)block_ue8m0; (void)inv_block_scale;\n\
             for (int c = blk; c < end; ++c) {{\n\
                 const size_t out_idx = base + static_cast<size_t>(c);\n\
                 float val = buf[c];"
    );
    let epilogue_ctx = EpilogueContext {
        acc: "val",
        gate: "val",
        outer_scale: "1.0f",
        residual_expr: "0.0f",
        bias_expr: "0.0f",
        scatter_weight: "1.0f",
        out_buf: "out",
        out_scale_buf: "out_scales",
        out_idx: "out_idx",
        default_out_enc: effective_out,
        indent: "                ",
    };
    out.push_str(&emit_cpu_epilogue(&program.epilogue, &epilogue_ctx));
    let _ = writeln!(out, "            }}\n        }}\n    }}\n}}");
    [1, 1, 1]
}

#[expect(
    clippy::too_many_arguments,
    reason = "Passes unpacked KernelBody::SwiGluFused fields directly for C++ SIMD codegen."
)]
fn emit_swiglu_fused(
    out: &mut String,
    sym: &str,
    hidden: usize,
    intermediate: usize,
    weight_enc: QuantEncoding,
    act_enc: QuantEncoding,
    out_enc: QuantEncoding,
    program: &KernelProgram,
    arch: TargetArch,
    req: EpilogueRequirements,
) -> [u32; 3] {
    let w_ty = weight_enc.cpp_storage_type();
    let act_ty = act_enc.cpp_storage_type();
    let effective_out = req.quantize_out.unwrap_or(out_enc);
    let out_ty = effective_out.cpp_storage_type();

    let act_load = match act_enc {
        QuantEncoding::Bf16 => "bf16_to_f32(static_cast<uint16_t>(x[c]))",
        QuantEncoding::F16 => "f16_to_f32(static_cast<uint16_t>(x[c]))",
        QuantEncoding::Fp8E4m3 | QuantEncoding::Mxfp8 => "e4m3_to_f32(static_cast<uint8_t>(x[c]))",
        _ => "static_cast<float>(x[c])",
    };
    let (gate_dot, up_dot) = match weight_enc {
        QuantEncoding::Nvfp4 => (
            "dot_nvfp4_row(reinterpret_cast<const uint8_t*>(w_gate) + static_cast<size_t>(row) * static_cast<size_t>(hidden >> 1), gate_scales ? (gate_scales + static_cast<size_t>(row) * static_cast<size_t>(hidden >> 4)) : nullptr, xf.data(), hidden)",
            "dot_nvfp4_row(reinterpret_cast<const uint8_t*>(w_up) + static_cast<size_t>(row) * static_cast<size_t>(hidden >> 1), up_scales ? (up_scales + static_cast<size_t>(row) * static_cast<size_t>(hidden >> 4)) : nullptr, xf.data(), hidden)",
        ),
        QuantEncoding::Int4G64 => (
            "dot_q4g64_row(reinterpret_cast<const uint8_t*>(w_gate) + static_cast<size_t>(row) * static_cast<size_t>(hidden >> 1), gate_scales ? (reinterpret_cast<const uint16_t*>(gate_scales) + static_cast<size_t>(row) * static_cast<size_t>(hidden >> 5)) : nullptr, xf.data(), hidden)",
            "dot_q4g64_row(reinterpret_cast<const uint8_t*>(w_up) + static_cast<size_t>(row) * static_cast<size_t>(hidden >> 1), up_scales ? (reinterpret_cast<const uint16_t*>(up_scales) + static_cast<size_t>(row) * static_cast<size_t>(hidden >> 5)) : nullptr, xf.data(), hidden)",
        ),
        QuantEncoding::Int4G32 => (
            "dot_q4g32_row(reinterpret_cast<const uint8_t*>(w_gate) + static_cast<size_t>(row) * static_cast<size_t>(hidden >> 1), gate_scales ? (reinterpret_cast<const uint16_t*>(gate_scales) + static_cast<size_t>(row) * static_cast<size_t>(hidden >> 5)) : nullptr, xf.data(), hidden)",
            "dot_q4g32_row(reinterpret_cast<const uint8_t*>(w_up) + static_cast<size_t>(row) * static_cast<size_t>(hidden >> 1), up_scales ? (reinterpret_cast<const uint16_t*>(up_scales) + static_cast<size_t>(row) * static_cast<size_t>(hidden >> 5)) : nullptr, xf.data(), hidden)",
        ),
        QuantEncoding::Mxfp8 => (
            "dot_fp8_row(reinterpret_cast<const uint8_t*>(w_gate) + static_cast<size_t>(row) * static_cast<size_t>(hidden), gate_scales ? (gate_scales + static_cast<size_t>(row) * static_cast<size_t>(hidden >> 5)) : nullptr, xf.data(), hidden, true)",
            "dot_fp8_row(reinterpret_cast<const uint8_t*>(w_up) + static_cast<size_t>(row) * static_cast<size_t>(hidden), up_scales ? (up_scales + static_cast<size_t>(row) * static_cast<size_t>(hidden >> 5)) : nullptr, xf.data(), hidden, true)",
        ),
        QuantEncoding::Fp8E4m3 => (
            "dot_fp8_row(reinterpret_cast<const uint8_t*>(w_gate) + static_cast<size_t>(row) * static_cast<size_t>(hidden), nullptr, xf.data(), hidden, false)",
            "dot_fp8_row(reinterpret_cast<const uint8_t*>(w_up) + static_cast<size_t>(row) * static_cast<size_t>(hidden), nullptr, xf.data(), hidden, false)",
        ),
        QuantEncoding::Int8 => (
            "dot_i8_row(reinterpret_cast<const int8_t*>(w_gate) + static_cast<size_t>(row) * static_cast<size_t>(hidden), xf.data(), hidden)",
            "dot_i8_row(reinterpret_cast<const int8_t*>(w_up) + static_cast<size_t>(row) * static_cast<size_t>(hidden), xf.data(), hidden)",
        ),
        QuantEncoding::Bf16 => (
            "dot_bf16_row(reinterpret_cast<const uint16_t*>(w_gate) + static_cast<size_t>(row) * static_cast<size_t>(hidden), xf.data(), hidden)",
            "dot_bf16_row(reinterpret_cast<const uint16_t*>(w_up) + static_cast<size_t>(row) * static_cast<size_t>(hidden), xf.data(), hidden)",
        ),
        QuantEncoding::F16 => (
            "dot_f16_row(reinterpret_cast<const uint16_t*>(w_gate) + static_cast<size_t>(row) * static_cast<size_t>(hidden), xf.data(), hidden)",
            "dot_f16_row(reinterpret_cast<const uint16_t*>(w_up) + static_cast<size_t>(row) * static_cast<size_t>(hidden), xf.data(), hidden)",
        ),
        _ => (
            "simd_dot_f32(reinterpret_cast<const float*>(w_gate) + static_cast<size_t>(row) * static_cast<size_t>(hidden), xf.data(), hidden)",
            "simd_dot_f32(reinterpret_cast<const float*>(w_up) + static_cast<size_t>(row) * static_cast<size_t>(hidden), xf.data(), hidden)",
        ),
    };

    let _ = writeln!(
        out,
        "extern \"C\" {}void {sym}(\n\
             const {w_ty}* w_gate,\n\
             const uint8_t* gate_scales,\n\
             const float* gate_outer,\n\
             const {w_ty}* w_up,\n\
             const uint8_t* up_scales,\n\
             const float* up_outer,\n\
             const {act_ty}* x,\n\
             {out_ty}* out,\n\
             int intermediate,\n\
             int hidden\n\
         ) {{\n\
             (void)gate_scales; (void)up_scales;\n\
             constexpr int kDefaultHidden = {hidden};\n\
             constexpr int kDefaultInter = {intermediate};\n\
             (void)kDefaultHidden; (void)kDefaultInter;\n\
             std::vector<float> xf(static_cast<size_t>(hidden));\n\
             for (int c = 0; c < hidden; ++c) xf[c] = {act_load};\n\
             const float inv_block_scale = 1.0f;\n\
             const uint8_t block_ue8m0 = 127u;\n\
             (void)inv_block_scale; (void)block_ue8m0;\n\
             for (int row = 0; row < intermediate; ++row) {{\n\
                 float gate_val = {gate_dot} * (gate_outer ? gate_outer[row] : 1.0f);\n\
                 float val = {up_dot};\n\
                 const float outer_scale = up_outer ? up_outer[row] : 1.0f;",
        target_attr(arch)
    );
    let epilogue_ctx = EpilogueContext {
        acc: "val",
        gate: "gate_val",
        outer_scale: "outer_scale",
        residual_expr: "0.0f",
        bias_expr: "0.0f",
        scatter_weight: "1.0f",
        out_buf: "out",
        out_scale_buf: "nullptr",
        out_idx: "row",
        default_out_enc: effective_out,
        indent: "        ",
    };
    out.push_str(&emit_cpu_epilogue(&program.epilogue, &epilogue_ctx));
    let _ = writeln!(out, "    }}\n}}");
    [1, 1, 1]
}

#[expect(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    reason = "Passes unpacked KernelBody::MoeCombine fields directly for C++ SIMD codegen."
)]
fn emit_moe_combine(
    out: &mut String,
    sym: &str,
    hidden: usize,
    top_k: usize,
    weight_enc: QuantEncoding,
    shared_gate: bool,
    program: &KernelProgram,
    arch: TargetArch,
    req: EpilogueRequirements,
) -> [u32; 3] {
    if shared_gate {
        let _ = writeln!(
            out,
            "extern \"C\" {}void {sym}(\n\
                 const uint16_t* mid,\n\
                 const int32_t* topk_ids,\n\
                 const float* topk_weights,\n\
                 const uint8_t* down_w,\n\
                 const uint8_t* down_s,\n\
                 const float* down_s2,\n\
                 const uint16_t* shared_out,\n\
                 const uint16_t* shared_gate,\n\
                 uint16_t* out,\n\
                 int top_k,\n\
                 int inter,\n\
                 int hidden\n\
             ) {{\n\
                 (void){hidden}; (void){top_k};\n\
                 const int groups = inter / 16;\n\
                 const size_t w_row_bytes = static_cast<size_t>(inter / 2);\n\
                 const size_t s_row_bytes = static_cast<size_t>(groups);\n\
                 std::vector<float> xf(static_cast<size_t>(inter));\n\
                 std::vector<float> wf(static_cast<size_t>(inter));\n\
                 const float sg = 1.0f / (1.0f + std::exp(-bf16_to_f32(shared_gate[0])));\n\
                 for (int d = 0; d < hidden; ++d) {{\n\
                     float total = 0.0f;\n\
                     for (int slot = 0; slot < top_k; ++slot) {{\n\
                         const int e = topk_ids[slot];\n\
                         const size_t row_idx = static_cast<size_t>(e) * static_cast<size_t>(hidden) + static_cast<size_t>(d);\n\
                         const uint8_t* wr = down_w + row_idx * w_row_bytes;\n\
                         const uint8_t* sr = down_s + row_idx * s_row_bytes;\n\
                         for (int c = 0; c < inter; ++c) xf[c] = bf16_to_f32(mid[static_cast<size_t>(slot) * inter + c]);\n\
                         for (int g = 0; g < groups; ++g) {{\n\
                             const float sc = e4m3_to_f32(sr[g]);\n\
                             for (int bi = 0; bi < 8; ++bi) {{\n\
                                 const uint8_t pk = wr[g * 8 + bi];\n\
                                 wf[g * 16 + bi * 2] = kE2m1Lut[pk & 0xfu] * sc;\n\
                                 wf[g * 16 + bi * 2 + 1] = kE2m1Lut[pk >> 4] * sc;\n\
                             }}\n\
                         }}\n\
                         const float acc = simd_dot_f32(wf.data(), xf.data(), inter) * down_s2[e];\n\
                         const float exp_bf = bf16_to_f32(f32_to_bf16_bits(acc));\n\
                         total += exp_bf * topk_weights[slot];\n\
                     }}\n\
                     out[d] = f32_to_bf16_bits(total + sg * bf16_to_f32(shared_out[d]));\n\
                 }}\n\
             }}",
            target_attr(arch)
        );
        return [1, 1, 1];
    }
    let w_ty = weight_enc.cpp_storage_type();
    let _ = writeln!(
        out,
        "extern \"C\" {}void {sym}(\n\
             const {w_ty}* w_down,\n\
             const uint8_t* w_scales,\n\
             const float* w_outer,\n\
             const uint16_t* expert_in,\n\
             const int32_t* expert_ids,\n\
             const float* expert_weights,\n\
             float* out,\n\
             int hidden,\n\
             int intermediate\n\
         ) {{\n\
             constexpr int kDefaultHidden = {hidden};\n\
             constexpr int kTopK = {top_k};\n\
             (void)kDefaultHidden;\n\
             std::vector<float> xf(static_cast<size_t>(intermediate));\n\
             std::vector<float> wf(static_cast<size_t>(intermediate));\n\
             const float inv_block_scale = 1.0f;\n\
             const uint8_t block_ue8m0 = 127u;\n\
             (void)inv_block_scale; (void)block_ue8m0;\n\
             for (int slot = 0; slot < kTopK; ++slot) {{\n\
                 const int expert_id = expert_ids[slot];\n\
                 const float expert_weight = expert_weights[slot];\n\
                 for (int c = 0; c < intermediate; ++c) xf[c] = bf16_to_f32(expert_in[static_cast<size_t>(slot) * intermediate + c]);\n\
                 for (int row = 0; row < hidden; ++row) {{\n\
                     const size_t grow = static_cast<size_t>(expert_id) * static_cast<size_t>(hidden) + static_cast<size_t>(row);\n\
                     const uint8_t* wr = reinterpret_cast<const uint8_t*>(w_down) + grow * static_cast<size_t>(intermediate / 2);\n\
                     for (int g = 0; g < intermediate / 16; ++g) {{\n\
                         const float sc = w_scales ? e4m3_to_f32(w_scales[grow * static_cast<size_t>(intermediate / 16) + g]) : 1.0f;\n\
                         for (int bi = 0; bi < 8; ++bi) {{\n\
                             const uint8_t pk = wr[g * 8 + bi];\n\
                             wf[g * 16 + bi * 2] = kE2m1Lut[pk & 0xfu] * sc;\n\
                             wf[g * 16 + bi * 2 + 1] = kE2m1Lut[pk >> 4] * sc;\n\
                         }}\n\
                     }}\n\
                     float val = simd_dot_f32(wf.data(), xf.data(), intermediate);\n\
                     const float outer_scale = w_outer ? w_outer[grow] : 1.0f;",
        target_attr(arch)
    );
    let epilogue_ctx = EpilogueContext {
        acc: "val",
        gate: "val",
        outer_scale: "outer_scale",
        residual_expr: "0.0f",
        bias_expr: "0.0f",
        scatter_weight: "expert_weight",
        out_buf: "out",
        out_scale_buf: "nullptr",
        out_idx: "row",
        default_out_enc: req.quantize_out.unwrap_or(QuantEncoding::F32),
        indent: "            ",
    };
    out.push_str(&emit_cpu_epilogue(&program.epilogue, &epilogue_ctx));
    let _ = writeln!(out, "        }}\n    }}\n}}");
    [1, 1, 1]
}

fn cpp_load_fn(enc: QuantEncoding) -> &'static str {
    match enc {
        QuantEncoding::Fp8E4m3 | QuantEncoding::Mxfp8 => "e4m3_to_f32",
        QuantEncoding::Bf16 => "bf16_to_f32",
        QuantEncoding::F16 => "f16_to_f32",
        _ => "static_cast<float>",
    }
}

fn cpp_store_expr(enc: QuantEncoding, val: &str) -> String {
    match enc {
        QuantEncoding::Fp8E4m3 | QuantEncoding::Mxfp8 => format!("f32_to_fp8_e4m3_bits({val})"),
        QuantEncoding::Int8 => {
            format!(
                "static_cast<int8_t>(std::lrintf(std::fmin(std::fmax({val}, -127.0f), 127.0f)))"
            )
        }
        QuantEncoding::Bf16 => format!("f32_to_bf16_bits({val})"),
        QuantEncoding::F16 => format!("f32_to_f16_bits({val})"),
        _ => format!("static_cast<{}>({val})", enc.cpp_storage_type()),
    }
}

#[expect(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    reason = "Passes unpacked KernelBody::AttentionDecode fields directly for C++ SIMD codegen."
)]
fn emit_attention_decode(
    out: &mut String,
    sym: &str,
    head_dim: usize,
    num_q_heads: usize,
    num_kv_heads: usize,
    kv_enc: QuantEncoding,
    split_kv: usize,
    sliding_window: Option<usize>,
    sink_tokens: usize,
    logit_softcap: Option<f32>,
    gqa_group_shared: bool,
    output_gate: bool,
    paged_block_size: Option<usize>,
    program: &KernelProgram,
    arch: TargetArch,
    req: EpilogueRequirements,
) -> [u32; 3] {
    let kv_ty = kv_enc.cpp_storage_type();
    let kv_load = cpp_load_fn(kv_enc);
    let gqa_ratio = (num_q_heads / num_kv_heads.max(1)).max(1);

    let mut params = vec![
        "const uint16_t* q".to_owned(),
        format!("const {kv_ty}* k_cache"),
        format!("const {kv_ty}* v_cache"),
        "const float* kv_scales".to_owned(),
        "float* out_partial".to_owned(),
        "float* lse_partial".to_owned(),
    ];
    if output_gate {
        params.push("const uint16_t* gate".to_owned());
    }
    if paged_block_size.is_some() {
        params.push("const int32_t* block_table".to_owned());
    }
    params.push("int seq_len".to_owned());
    params.push("float inv_sqrt_d".to_owned());

    let _ = writeln!(
        out,
        "extern \"C\" {}void {sym}(\n    {}\n) {{\n\
             constexpr int kHeadDim = {head_dim};\n\
             constexpr int kNumQHeads = {num_q_heads};\n\
             constexpr int kNumKvHeads = {num_kv_heads};\n\
             constexpr int kGqaRatio = {gqa_ratio};\n\
             constexpr int kSplitKv = {split_kv};\n\
             const float inv_block_scale = 1.0f;\n\
             const uint8_t block_ue8m0 = 127u;\n\
             (void)inv_block_scale; (void)block_ue8m0;",
        target_attr(arch),
        params.join(",\n    ")
    );

    if let Some(win) = sliding_window {
        let _ = writeln!(
            out,
            "    const int win_start = (seq_len > {win}) ? (seq_len - {win}) : 0;\n\
             const int sinks = ({sink_tokens} < win_start) ? {sink_tokens} : win_start;\n\
             const int active_len = sinks + (seq_len - win_start);"
        );
    } else {
        let _ = writeln!(out, "    const int active_len = seq_len;");
    }

    let logical_t_expr = if sliding_window.is_some() {
        "((i < sinks) ? i : (win_start + (i - sinks)))"
    } else {
        "i"
    };
    let phys_t_stmt = if let Some(bs) = paged_block_size {
        format!(
            "const int logical_t = {logical_t_expr};\n\
             const int phys_t = block_table[logical_t / {bs}] * {bs} + (logical_t % {bs});"
        )
    } else {
        format!("const int phys_t = {logical_t_expr};")
    };
    let softcap_stmt = if let Some(cap) = logit_softcap {
        format!("qk = {cap:?}f * std::tanh(qk / {cap:?}f);")
    } else {
        String::new()
    };

    if gqa_group_shared {
        let _ = writeln!(
            out,
            "    std::vector<float> qf(kGqaRatio * kHeadDim);\n\
             std::vector<float> kf(kHeadDim);\n\
             std::vector<float> vf(kHeadDim);\n\
             std::vector<float> acc_o(kGqaRatio * kHeadDim);\n\
             std::vector<float> m_i(kGqaRatio);\n\
             std::vector<float> l_i(kGqaRatio);\n\
             for (int kvh = 0; kvh < kNumKvHeads; ++kvh) {{\n\
                 const int q_base_h = kvh * kGqaRatio;\n\
                 for (int g = 0; g < kGqaRatio; ++g) {{\n\
                     for (int d = 0; d < kHeadDim; ++d) {{\n\
                         qf[g * kHeadDim + d] = bf16_to_f32(q[(q_base_h + g) * kHeadDim + d]);\n\
                     }}\n\
                 }}\n\
                 for (int sp = 0; sp < kSplitKv; ++sp) {{\n\
                     const int i0 = (active_len * sp) / kSplitKv;\n\
                     const int i1 = (active_len * (sp + 1)) / kSplitKv;\n\
                     std::fill(m_i.begin(), m_i.end(), -1.0e30f);\n\
                     std::fill(l_i.begin(), l_i.end(), 0.0f);\n\
                     std::fill(acc_o.begin(), acc_o.end(), 0.0f);\n\
                     for (int i = i0; i < i1; ++i) {{\n\
                         {phys_t_stmt}\n\
                         const size_t base = (static_cast<size_t>(phys_t) * kNumKvHeads + kvh) * kHeadDim;\n\
                         const float sc = kv_scales ? kv_scales[static_cast<size_t>(phys_t) * kNumKvHeads + kvh] : 1.0f;\n\
                         for (int d = 0; d < kHeadDim; ++d) {{\n\
                             kf[d] = {kv_load}(k_cache[base + d]) * sc;\n\
                             vf[d] = {kv_load}(v_cache[base + d]) * sc;\n\
                         }}\n\
                         for (int g = 0; g < kGqaRatio; ++g) {{\n\
                             float qk = simd_dot_f32(qf.data() + g * kHeadDim, kf.data(), kHeadDim) * inv_sqrt_d;\n\
                             {softcap_stmt}\n\
                             const float m_new = std::max(m_i[g], qk);\n\
                             const float alpha = std::exp(m_i[g] - m_new);\n\
                             const float pv = std::exp(qk - m_new);\n\
                             l_i[g] = l_i[g] * alpha + pv;\n\
                             float* og = acc_o.data() + g * kHeadDim;\n\
                             for (int d = 0; d < kHeadDim; ++d) og[d] = og[d] * alpha + pv * vf[d];\n\
                             m_i[g] = m_new;\n\
                         }}\n\
                     }}\n\
                     for (int g = 0; g < kGqaRatio; ++g) {{\n\
                         const int qh = q_base_h + g;\n\
                         for (int d = 0; d < kHeadDim; ++d) {{\n\
                             const size_t out_idx = static_cast<size_t>((sp * kNumQHeads + qh) * kHeadDim + d);\n\
                             float val = (l_i[g] > 0.0f) ? (acc_o[g * kHeadDim + d] / l_i[g]) : 0.0f;"
        );
        if output_gate {
            let _ = writeln!(
                out,
                "                    val *= sigmoid_f32(bf16_to_f32(gate[qh * kHeadDim + d]));"
            );
        }
        let epilogue_ctx = EpilogueContext {
            acc: "val",
            gate: "val",
            outer_scale: "1.0f",
            residual_expr: "0.0f",
            bias_expr: "0.0f",
            scatter_weight: "1.0f",
            out_buf: "out_partial",
            out_scale_buf: "nullptr",
            out_idx: "out_idx",
            default_out_enc: req.quantize_out.unwrap_or(QuantEncoding::F32),
            indent: "                    ",
        };
        out.push_str(&emit_cpu_epilogue(&program.epilogue, &epilogue_ctx));
        let _ = writeln!(
            out,
            "                }}\n\
                 lse_partial[sp * kNumQHeads + qh] = m_i[g] + std::log(std::max(l_i[g], 1.0e-30f));\n\
             }}\n\
         }}\n\
     }}\n\
 }}"
        );
    } else {
        let _ = writeln!(
            out,
            "    std::vector<float> qf(kHeadDim);\n\
             std::vector<float> kf(kHeadDim);\n\
             std::vector<float> acc_o(kHeadDim);\n\
             for (int qh = 0; qh < kNumQHeads; ++qh) {{\n\
                 const int kvh = qh / kGqaRatio;\n\
                 for (int d = 0; d < kHeadDim; ++d) qf[d] = bf16_to_f32(q[qh * kHeadDim + d]);\n\
                 for (int sp = 0; sp < kSplitKv; ++sp) {{\n\
                     const int i0 = (active_len * sp) / kSplitKv;\n\
                     const int i1 = (active_len * (sp + 1)) / kSplitKv;\n\
                     float m_i = -1.0e30f;\n\
                     float l_i = 0.0f;\n\
                     std::fill(acc_o.begin(), acc_o.end(), 0.0f);\n\
                     for (int i = i0; i < i1; ++i) {{\n\
                         {phys_t_stmt}\n\
                         const size_t base = (static_cast<size_t>(phys_t) * kNumKvHeads + kvh) * kHeadDim;\n\
                         const float sc = kv_scales ? kv_scales[static_cast<size_t>(phys_t) * kNumKvHeads + kvh] : 1.0f;\n\
                         for (int d = 0; d < kHeadDim; ++d) kf[d] = {kv_load}(k_cache[base + d]) * sc;\n\
                         float qk = simd_dot_f32(qf.data(), kf.data(), kHeadDim) * inv_sqrt_d;\n\
                         {softcap_stmt}\n\
                         const float m_new = std::max(m_i, qk);\n\
                         const float alpha = std::exp(m_i - m_new);\n\
                         const float pv = std::exp(qk - m_new);\n\
                         l_i = l_i * alpha + pv;\n\
                         for (int d = 0; d < kHeadDim; ++d) {{\n\
                             acc_o[d] = acc_o[d] * alpha + pv * ({kv_load}(v_cache[base + d]) * sc);\n\
                         }}\n\
                         m_i = m_new;\n\
                     }}\n\
                     for (int d = 0; d < kHeadDim; ++d) {{\n\
                         const size_t out_idx = static_cast<size_t>((sp * kNumQHeads + qh) * kHeadDim + d);\n\
                         float val = (l_i > 0.0f) ? (acc_o[d] / l_i) : 0.0f;"
        );
        if output_gate {
            let _ = writeln!(
                out,
                "                val *= sigmoid_f32(bf16_to_f32(gate[qh * kHeadDim + d]));"
            );
        }
        let epilogue_ctx = EpilogueContext {
            acc: "val",
            gate: "val",
            outer_scale: "1.0f",
            residual_expr: "0.0f",
            bias_expr: "0.0f",
            scatter_weight: "1.0f",
            out_buf: "out_partial",
            out_scale_buf: "nullptr",
            out_idx: "out_idx",
            default_out_enc: req.quantize_out.unwrap_or(QuantEncoding::F32),
            indent: "                ",
        };
        out.push_str(&emit_cpu_epilogue(&program.epilogue, &epilogue_ctx));
        let _ = writeln!(
            out,
            "            }}\n\
             lse_partial[sp * kNumQHeads + qh] = m_i + std::log(std::max(l_i, 1.0e-30f));\n\
         }}\n\
     }}\n\
 }}"
        );
    }
    [1, 1, 1]
}

#[expect(
    clippy::too_many_arguments,
    reason = "Passes unpacked KernelBody::AttentionSplitReduce fields directly for C++ SIMD codegen."
)]
fn emit_attention_split_reduce(
    out: &mut String,
    sym: &str,
    head_dim: usize,
    num_q_heads: usize,
    split_kv: usize,
    out_enc: QuantEncoding,
    program: &KernelProgram,
    arch: TargetArch,
    req: EpilogueRequirements,
) -> [u32; 3] {
    let out_ty = out_enc.cpp_storage_type();
    let _ = writeln!(
        out,
        "extern \"C\" {}void {sym}(\n\
             const float* out_partial,\n\
             const float* lse_partial,\n\
             {out_ty}* out,\n\
             int num_splits\n\
         ) {{\n\
             constexpr int kHeadDim = {head_dim};\n\
             constexpr int kNumQHeads = {num_q_heads};\n\
             constexpr int kMaxSplits = {split_kv};\n\
             const int splits = (num_splits > 0 && num_splits <= kMaxSplits) ? num_splits : kMaxSplits;\n\
             const float inv_block_scale = 1.0f;\n\
             const uint8_t block_ue8m0 = 127u;\n\
             (void)inv_block_scale; (void)block_ue8m0;\n\
             std::vector<float> w_buf(splits);\n\
             for (int qh = 0; qh < kNumQHeads; ++qh) {{\n\
                 float m_max = -1.0e30f;\n\
                 for (int s = 0; s < splits; ++s) {{\n\
                     m_max = std::max(m_max, lse_partial[s * kNumQHeads + qh]);\n\
                 }}\n\
                 float sum_exp = 0.0f;\n\
                 for (int s = 0; s < splits; ++s) {{\n\
                     w_buf[s] = std::exp(lse_partial[s * kNumQHeads + qh] - m_max);\n\
                     sum_exp += w_buf[s];\n\
                 }}\n\
                 const float inv_sum = (sum_exp > 0.0f) ? (1.0f / sum_exp) : 0.0f;\n\
                 for (int d = 0; d < kHeadDim; ++d) {{\n\
                     float acc = 0.0f;\n\
                     for (int s = 0; s < splits; ++s) {{\n\
                         acc += w_buf[s] * out_partial[(s * kNumQHeads + qh) * kHeadDim + d];\n\
                     }}\n\
                     float val = acc * inv_sum;\n\
                     const size_t out_idx = static_cast<size_t>(qh * kHeadDim + d);",
        target_attr(arch)
    );
    let epilogue_ctx = EpilogueContext {
        acc: "val",
        gate: "val",
        outer_scale: "1.0f",
        residual_expr: "0.0f",
        bias_expr: "0.0f",
        scatter_weight: "1.0f",
        out_buf: "out",
        out_scale_buf: "nullptr",
        out_idx: "out_idx",
        default_out_enc: req.quantize_out.unwrap_or(out_enc),
        indent: "            ",
    };
    out.push_str(&emit_cpu_epilogue(&program.epilogue, &epilogue_ctx));
    let _ = writeln!(out, "        }}\n    }}\n}}");
    [1, 1, 1]
}

#[expect(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    reason = "Emits GQA-reused cache-blocked FlashAttention prefill C++ SIMD kernel."
)]
fn emit_attention_prefill(
    out: &mut String,
    sym: &str,
    head_dim: usize,
    num_q_heads: usize,
    num_kv_heads: usize,
    sliding_window: Option<usize>,
    logit_softcap: Option<f32>,
    causal: bool,
    program: &KernelProgram,
    arch: TargetArch,
    req: EpilogueRequirements,
) -> [u32; 3] {
    let gqa_ratio = (num_q_heads / num_kv_heads.max(1)).max(1);
    let kv_max_expr = if causal {
        "std::min(seq_kv, q_offset + q_pos + 1)"
    } else {
        "seq_kv"
    };
    let kv_min_expr = if let Some(win) = sliding_window {
        format!("std::max(0, kv_max - {win})")
    } else {
        "0".to_owned()
    };
    let softcap_stmt = if let Some(cap) = logit_softcap {
        format!("qk = {cap:?}f * std::tanh(qk / {cap:?}f);")
    } else {
        String::new()
    };
    let _ = writeln!(
        out,
        "extern \"C\" {}void {sym}(\n\
             const uint16_t* q,\n\
             const uint16_t* k,\n\
             const uint16_t* v,\n\
             float* out,\n\
             int seq_q,\n\
             int seq_kv,\n\
             int q_offset,\n\
             float inv_sqrt_d\n\
         ) {{\n\
             constexpr int kHeadDim = {head_dim};\n\
             constexpr int kNumQHeads = {num_q_heads};\n\
             constexpr int kNumKvHeads = {num_kv_heads};\n\
             constexpr int kGqaRatio = {gqa_ratio};\n\
             constexpr int kBc = 32;\n\
             const float inv_block_scale = 1.0f;\n\
             const uint8_t block_ue8m0 = 127u;\n\
             (void)inv_block_scale; (void)block_ue8m0; (void)q_offset;\n\
             // Cache-blocked FlashAttention prefill with GQA K/V reuse across kGqaRatio Q heads.\n\
             std::vector<float> qf(static_cast<size_t>(kGqaRatio) * kHeadDim);\n\
             std::vector<float> kf_tile(static_cast<size_t>(kBc) * kHeadDim);\n\
             std::vector<float> vf_tile(static_cast<size_t>(kBc) * kHeadDim);\n\
             std::vector<float> acc_o(static_cast<size_t>(kGqaRatio) * kHeadDim);\n\
             std::vector<float> m_i(kGqaRatio), l_i(kGqaRatio);\n\
             for (int q_pos = 0; q_pos < seq_q; ++q_pos) {{\n\
                 const int kv_max = {kv_max_expr};\n\
                 const int kv_min = {kv_min_expr};\n\
                 for (int kvh = 0; kvh < kNumKvHeads; ++kvh) {{\n\
                     const int qh0 = kvh * kGqaRatio;\n\
                     for (int g = 0; g < kGqaRatio; ++g) {{\n\
                         const size_t q_base = (static_cast<size_t>(q_pos) * kNumQHeads + (qh0 + g)) * kHeadDim;\n\
                         for (int d = 0; d < kHeadDim; ++d) qf[g * kHeadDim + d] = bf16_to_f32(q[q_base + d]);\n\
                         m_i[g] = -1.0e30f;\n\
                         l_i[g] = 0.0f;\n\
                     }}\n\
                     std::fill(acc_o.begin(), acc_o.end(), 0.0f);\n\
                     for (int kv0 = kv_min; kv0 < kv_max; kv0 += kBc) {{\n\
                         const int tlen = std::min(kBc, kv_max - kv0);\n\
                         for (int t = 0; t < tlen; ++t) {{\n\
                             const size_t kv_base = (static_cast<size_t>(kv0 + t) * kNumKvHeads + kvh) * kHeadDim;\n\
                             float* kp = kf_tile.data() + static_cast<size_t>(t) * kHeadDim;\n\
                             float* vp = vf_tile.data() + static_cast<size_t>(t) * kHeadDim;\n\
                             for (int d = 0; d < kHeadDim; ++d) {{\n\
                                 kp[d] = bf16_to_f32(k[kv_base + d]);\n\
                                 vp[d] = bf16_to_f32(v[kv_base + d]);\n\
                             }}\n\
                         }}\n\
                         for (int g = 0; g < kGqaRatio; ++g) {{\n\
                             const float* qp = qf.data() + static_cast<size_t>(g) * kHeadDim;\n\
                             float* op = acc_o.data() + static_cast<size_t>(g) * kHeadDim;\n\
                             float scores[kBc];\n\
                             float m_tile = -1.0e30f;\n\
                             for (int t = 0; t < tlen; ++t) {{\n\
                                 float qk = simd_dot_f32(qp, kf_tile.data() + static_cast<size_t>(t) * kHeadDim, kHeadDim) * inv_sqrt_d;\n\
                                 {softcap_stmt}\n\
                                 scores[t] = qk;\n\
                                 m_tile = std::max(m_tile, qk);\n\
                             }}\n\
                             const float m_new = std::max(m_i[g], m_tile);\n\
                             const float alpha = (l_i[g] > 0.0f) ? std::exp(m_i[g] - m_new) : 0.0f;\n\
                             for (int d = 0; d < kHeadDim; ++d) op[d] *= alpha;\n\
                             float l_tile = 0.0f;\n\
                             for (int t = 0; t < tlen; ++t) {{\n\
                                 const float pv = std::exp(scores[t] - m_new);\n\
                                 l_tile += pv;\n\
                                 const float* vp = vf_tile.data() + static_cast<size_t>(t) * kHeadDim;\n\
                                 for (int d = 0; d < kHeadDim; ++d) op[d] = std::fma(pv, vp[d], op[d]);\n\
                             }}\n\
                             l_i[g] = l_i[g] * alpha + l_tile;\n\
                             m_i[g] = m_new;\n\
                         }}\n\
                     }}\n\
                     for (int g = 0; g < kGqaRatio; ++g) {{\n\
                         const size_t q_base = (static_cast<size_t>(q_pos) * kNumQHeads + (qh0 + g)) * kHeadDim;\n\
                         const float inv_l = (l_i[g] > 0.0f) ? (1.0f / l_i[g]) : 0.0f;\n\
                         const float* op = acc_o.data() + static_cast<size_t>(g) * kHeadDim;\n\
                         for (int d = 0; d < kHeadDim; ++d) {{\n\
                             const size_t out_idx = q_base + d;\n\
                             float val = op[d] * inv_l;",
        target_attr(arch)
    );
    let epilogue_ctx = EpilogueContext {
        acc: "val",
        gate: "val",
        outer_scale: "1.0f",
        residual_expr: "0.0f",
        bias_expr: "0.0f",
        scatter_weight: "1.0f",
        out_buf: "out",
        out_scale_buf: "nullptr",
        out_idx: "out_idx",
        default_out_enc: req.quantize_out.unwrap_or(QuantEncoding::F32),
        indent: "                    ",
    };
    out.push_str(&emit_cpu_epilogue(&program.epilogue, &epilogue_ctx));
    let _ = writeln!(
        out,
        "                }}\n            }}\n        }}\n    }}\n}}"
    );
    [1, 1, 1]
}

#[expect(
    clippy::too_many_arguments,
    reason = "Passes unpacked KernelBody::MlaDecode fields directly for C++ SIMD codegen."
)]
fn emit_mla_decode(
    out: &mut String,
    sym: &str,
    kv_lora_rank: usize,
    qk_rope_head_dim: usize,
    v_head_dim: usize,
    num_q_heads: usize,
    kv_enc: QuantEncoding,
    split_kv: usize,
    program: &KernelProgram,
    arch: TargetArch,
    req: EpilogueRequirements,
) -> [u32; 3] {
    let kv_ty = kv_enc.cpp_storage_type();
    let kv_load = cpp_load_fn(kv_enc);
    let _ = writeln!(
        out,
        "extern \"C\" {}void {sym}(\n\
             const uint16_t* q_nope,\n\
             const uint16_t* q_pe,\n\
             const {kv_ty}* c_kv,\n\
             const {kv_ty}* k_pe,\n\
             const float* kv_scales,\n\
             float* out_partial,\n\
             float* lse_partial,\n\
             int seq_len,\n\
             float inv_sqrt_d\n\
         ) {{\n\
             constexpr int kKvLoraRank = {kv_lora_rank};\n\
             constexpr int kQkRopeDim = {qk_rope_head_dim};\n\
             constexpr int kVHeadDim = {v_head_dim};\n\
             constexpr int kNumQHeads = {num_q_heads};\n\
             constexpr int kSplitKv = {split_kv};\n\
             (void)kVHeadDim;\n\
             const float inv_block_scale = 1.0f;\n\
             const uint8_t block_ue8m0 = 127u;\n\
             (void)inv_block_scale; (void)block_ue8m0;\n\
             std::vector<float> qn(kKvLoraRank), qp(kQkRopeDim), cf(kKvLoraRank), pf(kQkRopeDim), acc_o(kKvLoraRank);\n\
             for (int qh = 0; qh < kNumQHeads; ++qh) {{\n\
                 for (int r = 0; r < kKvLoraRank; ++r) qn[r] = bf16_to_f32(q_nope[qh * kKvLoraRank + r]);\n\
                 for (int d = 0; d < kQkRopeDim; ++d) qp[d] = bf16_to_f32(q_pe[qh * kQkRopeDim + d]);\n\
                 for (int sp = 0; sp < kSplitKv; ++sp) {{\n\
                     const int t0 = (seq_len * sp) / kSplitKv;\n\
                     const int t1 = (seq_len * (sp + 1)) / kSplitKv;\n\
                     float m_i = -1.0e30f;\n\
                     float l_i = 0.0f;\n\
                     std::fill(acc_o.begin(), acc_o.end(), 0.0f);\n\
                     for (int t = t0; t < t1; ++t) {{\n\
                         const size_t c_base = static_cast<size_t>(t) * kKvLoraRank;\n\
                         const size_t pe_base = static_cast<size_t>(t) * kQkRopeDim;\n\
                         const float sc = kv_scales ? kv_scales[t] : 1.0f;\n\
                         for (int r = 0; r < kKvLoraRank; ++r) cf[r] = {kv_load}(c_kv[c_base + r]) * sc;\n\
                         for (int d = 0; d < kQkRopeDim; ++d) pf[d] = {kv_load}(k_pe[pe_base + d]) * sc;\n\
                         const float qk = (simd_dot_f32(qn.data(), cf.data(), kKvLoraRank)\n\
                                         + simd_dot_f32(qp.data(), pf.data(), kQkRopeDim)) * inv_sqrt_d;\n\
                         const float m_new = std::max(m_i, qk);\n\
                         const float alpha = std::exp(m_i - m_new);\n\
                         const float pv = std::exp(qk - m_new);\n\
                         l_i = l_i * alpha + pv;\n\
                         for (int r = 0; r < kKvLoraRank; ++r) acc_o[r] = acc_o[r] * alpha + pv * cf[r];\n\
                         m_i = m_new;\n\
                     }}\n\
                     for (int r = 0; r < kKvLoraRank; ++r) {{\n\
                         const size_t out_idx = static_cast<size_t>((sp * kNumQHeads + qh) * kKvLoraRank + r);\n\
                         float val = (l_i > 0.0f) ? (acc_o[r] / l_i) : 0.0f;",
        target_attr(arch)
    );
    let epilogue_ctx = EpilogueContext {
        acc: "val",
        gate: "val",
        outer_scale: "1.0f",
        residual_expr: "0.0f",
        bias_expr: "0.0f",
        scatter_weight: "1.0f",
        out_buf: "out_partial",
        out_scale_buf: "nullptr",
        out_idx: "out_idx",
        default_out_enc: req.quantize_out.unwrap_or(QuantEncoding::F32),
        indent: "                ",
    };
    out.push_str(&emit_cpu_epilogue(&program.epilogue, &epilogue_ctx));
    let _ = writeln!(
        out,
        "            }}\n\
             lse_partial[sp * kNumQHeads + qh] = m_i + std::log(std::max(l_i, 1.0e-30f));\n\
         }}\n\
     }}\n\
 }}"
    );
    [1, 1, 1]
}

#[expect(
    clippy::too_many_arguments,
    reason = "Passes unpacked KernelBody::RecurrentGdnStep fields directly for C++ SIMD codegen."
)]
fn emit_recurrent_gdn(
    out: &mut String,
    sym: &str,
    head_dim: usize,
    num_heads: usize,
    state_enc: QuantEncoding,
    num_k_heads: usize,
    l2_norm_qk: bool,
    gated_rmsnorm: bool,
    program: &KernelProgram,
    arch: TargetArch,
    req: EpilogueRequirements,
) -> [u32; 3] {
    let st_ty = state_enc.cpp_storage_type();
    let st_load = cpp_load_fn(state_enc);
    let st_store = cpp_store_expr(state_enc, "sf[col]");
    let eff_k_heads = if num_k_heads == 0 {
        num_heads
    } else {
        num_k_heads
    };
    let head_ratio = (num_heads / eff_k_heads).max(1);

    let mut params = vec![
        "const uint16_t* q".to_owned(),
        "const uint16_t* k".to_owned(),
        "const uint16_t* v".to_owned(),
        "const float* alpha_gate".to_owned(),
        "const float* beta_gate".to_owned(),
        format!("{st_ty}* state"),
        "float* out".to_owned(),
    ];
    if gated_rmsnorm {
        params.push("const uint16_t* z_gate".to_owned());
        params.push("const uint16_t* norm_weight".to_owned());
    }

    let _ = writeln!(
        out,
        "extern \"C\" {}void {sym}(\n    {}\n) {{\n\
             constexpr int kHeadDim = {head_dim};\n\
             constexpr int kNumHeads = {num_heads};\n\
             constexpr int kHeadRatio = {head_ratio};\n\
             std::vector<float> kf(kHeadDim), qf(kHeadDim), sf(kHeadDim), of(kHeadDim);\n\
             const float inv_block_scale = 1.0f;\n\
             const uint8_t block_ue8m0 = 127u;\n\
             (void)inv_block_scale; (void)block_ue8m0;\n\
             for (int h = 0; h < kNumHeads; ++h) {{\n\
                 const int k_head = h / kHeadRatio;\n\
                 for (int d = 0; d < kHeadDim; ++d) {{\n\
                     kf[d] = bf16_to_f32(k[k_head * kHeadDim + d]);\n\
                     qf[d] = bf16_to_f32(q[k_head * kHeadDim + d]);\n\
                 }}",
        target_attr(arch),
        params.join(",\n    ")
    );
    if l2_norm_qk {
        let _ = writeln!(
            out,
            "        const float inv_k = 1.0f / std::sqrt(simd_dot_f32(kf.data(), kf.data(), kHeadDim) + 1.0e-6f);\n\
             const float inv_q = 1.0f / std::sqrt(simd_dot_f32(qf.data(), qf.data(), kHeadDim) + 1.0e-6f);\n\
             for (int d = 0; d < kHeadDim; ++d) {{ kf[d] *= inv_k; qf[d] *= inv_q; }}"
        );
    }
    let _ = writeln!(
        out,
        "        const float alpha = alpha_gate[h];\n\
         const float beta = beta_gate[h];\n\
         for (int row = 0; row < kHeadDim; ++row) {{\n\
             const size_t s_base = static_cast<size_t>((h * kHeadDim + row) * kHeadDim);\n\
             for (int col = 0; col < kHeadDim; ++col) sf[col] = alpha * {st_load}(state[s_base + col]);\n\
             const float pred = simd_dot_f32(sf.data(), kf.data(), kHeadDim);\n\
             const float delta = beta * (bf16_to_f32(v[h * kHeadDim + row]) - pred);\n\
             for (int col = 0; col < kHeadDim; ++col) {{\n\
                 sf[col] += delta * kf[col];\n\
                 state[s_base + col] = {st_store};\n\
             }}\n\
             of[row] = simd_dot_f32(sf.data(), qf.data(), kHeadDim);\n\
         }}"
    );
    if gated_rmsnorm {
        let _ = writeln!(
            out,
            "        const float inv_rms = 1.0f / std::sqrt(simd_dot_f32(of.data(), of.data(), kHeadDim) / static_cast<float>(kHeadDim) + 1.0e-6f);\n\
             for (int row = 0; row < kHeadDim; ++row) {{\n\
                 const float z_val = bf16_to_f32(z_gate[h * kHeadDim + row]);\n\
                 float val = of[row] * inv_rms * bf16_to_f32(norm_weight[row]) * silu_f32(z_val);\n\
                 const size_t out_idx = static_cast<size_t>(h * kHeadDim + row);"
        );
    } else {
        let _ = writeln!(
            out,
            "        for (int row = 0; row < kHeadDim; ++row) {{\n\
                 float val = of[row];\n\
                 const size_t out_idx = static_cast<size_t>(h * kHeadDim + row);"
        );
    }
    let epilogue_ctx = EpilogueContext {
        acc: "val",
        gate: "val",
        outer_scale: "1.0f",
        residual_expr: "0.0f",
        bias_expr: "0.0f",
        scatter_weight: "1.0f",
        out_buf: "out",
        out_scale_buf: "nullptr",
        out_idx: "out_idx",
        default_out_enc: req.quantize_out.unwrap_or(QuantEncoding::F32),
        indent: "            ",
    };
    out.push_str(&emit_cpu_epilogue(&program.epilogue, &epilogue_ctx));
    let _ = writeln!(out, "        }}\n    }}\n}}");
    [1, 1, 1]
}

#[expect(
    clippy::too_many_arguments,
    reason = "Passes unpacked KernelBody::CausalConv1dStep fields directly for C++ SIMD codegen."
)]
fn emit_causal_conv1d(
    out: &mut String,
    sym: &str,
    channels: usize,
    kernel_size: usize,
    silu: bool,
    act_enc: QuantEncoding,
    program: &KernelProgram,
    arch: TargetArch,
    req: EpilogueRequirements,
) -> [u32; 3] {
    let act_ty = act_enc.cpp_storage_type();
    let act_load = cpp_load_fn(act_enc);
    let _ = writeln!(
        out,
        "extern \"C\" {}void {sym}(\n\
             const {act_ty}* x,\n\
             const float* weight,\n\
             const float* bias,\n\
             float* conv_state,\n\
             {act_ty}* out\n\
         ) {{\n\
             constexpr int kChannels = {channels};\n\
             constexpr int kKernelSize = {kernel_size};\n\
             const float inv_block_scale = 1.0f;\n\
             const uint8_t block_ue8m0 = 127u;\n\
             (void)inv_block_scale; (void)block_ue8m0;\n\
             for (int c = 0; c < kChannels; ++c) {{\n\
                 float acc = bias ? bias[c] : 0.0f;\n\
                 const int w_base = c * kKernelSize;",
        target_attr(arch)
    );
    if kernel_size > 1 {
        let state_len = kernel_size - 1;
        let _ = writeln!(
            out,
            "        const int st_base = c * {state_len};\n\
             for (int k = 0; k < {state_len}; ++k) {{\n\
                 const float s_k = conv_state[st_base + k];\n\
                 acc += s_k * weight[w_base + k];\n\
                 if (k + 1 < {state_len}) conv_state[st_base + k] = conv_state[st_base + k + 1];\n\
             }}\n\
             const float x_cur = {act_load}(x[c]);\n\
             acc += x_cur * weight[w_base + {state_len}];\n\
             conv_state[st_base + {}] = x_cur;",
            state_len - 1
        );
    } else {
        let _ = writeln!(
            out,
            "        (void)conv_state;\n\
             const float x_cur = {act_load}(x[c]);\n\
             acc += x_cur * weight[w_base];"
        );
    }
    if silu {
        let _ = writeln!(out, "        acc = silu_f32(acc);");
    }
    let _ = writeln!(
        out,
        "        const size_t out_idx = static_cast<size_t>(c);"
    );
    let epilogue_ctx = EpilogueContext {
        acc: "acc",
        gate: "acc",
        outer_scale: "1.0f",
        residual_expr: "0.0f",
        bias_expr: "0.0f",
        scatter_weight: "1.0f",
        out_buf: "out",
        out_scale_buf: "nullptr",
        out_idx: "out_idx",
        default_out_enc: req.quantize_out.unwrap_or(act_enc),
        indent: "        ",
    };
    out.push_str(&emit_cpu_epilogue(&program.epilogue, &epilogue_ctx));
    let _ = writeln!(out, "    }}\n}}");
    [1, 1, 1]
}

#[expect(
    clippy::too_many_arguments,
    reason = "Passes unpacked KernelBody::RecurrentSsmStep fields directly for C++ SIMD codegen."
)]
fn emit_recurrent_ssm(
    out: &mut String,
    sym: &str,
    num_heads: usize,
    head_dim: usize,
    d_state: usize,
    state_enc: QuantEncoding,
    program: &KernelProgram,
    arch: TargetArch,
    req: EpilogueRequirements,
) -> [u32; 3] {
    let st_ty = state_enc.cpp_storage_type();
    let st_load = cpp_load_fn(state_enc);
    let st_store = cpp_store_expr(state_enc, "hf[s]");
    let _ = writeln!(
        out,
        "extern \"C\" {}void {sym}(\n\
             const uint16_t* x,\n\
             const float* dt_in,\n\
             const float* dt_bias,\n\
             const float* a_param,\n\
             const float* b_in,\n\
             const float* c_in,\n\
             const float* d_skip,\n\
             {st_ty}* state,\n\
             float* out\n\
         ) {{\n\
             constexpr int kNumHeads = {num_heads};\n\
             constexpr int kHeadDim = {head_dim};\n\
             constexpr int kDState = {d_state};\n\
             const float inv_block_scale = 1.0f;\n\
             const uint8_t block_ue8m0 = 127u;\n\
             (void)inv_block_scale; (void)block_ue8m0;\n\
             std::vector<float> hf(kDState);\n\
             for (int h = 0; h < kNumHeads; ++h) {{\n\
                 const float dt = softplus_f32(dt_in[h] + dt_bias[h]);\n\
                 const float decay = std::exp(a_param[h] * dt);\n\
                 const float d_val = d_skip[h];\n\
                 const float* b_h = b_in + h * kDState;\n\
                 const float* c_h = c_in + h * kDState;\n\
                 for (int p = 0; p < kHeadDim; ++p) {{\n\
                     const float x_val = bf16_to_f32(x[h * kHeadDim + p]);\n\
                     const float dt_x = dt * x_val;\n\
                     const size_t s_base = (static_cast<size_t>(h) * kHeadDim + p) * kDState;\n\
                     for (int s = 0; s < kDState; ++s) {{\n\
                         hf[s] = decay * {st_load}(state[s_base + s]) + dt_x * b_h[s];\n\
                         state[s_base + s] = {st_store};\n\
                     }}\n\
                     float y = d_val * x_val + simd_dot_f32(c_h, hf.data(), kDState);\n\
                     const size_t out_idx = static_cast<size_t>(h * kHeadDim + p);",
        target_attr(arch)
    );
    let epilogue_ctx = EpilogueContext {
        acc: "y",
        gate: "y",
        outer_scale: "1.0f",
        residual_expr: "0.0f",
        bias_expr: "0.0f",
        scatter_weight: "1.0f",
        out_buf: "out",
        out_scale_buf: "nullptr",
        out_idx: "out_idx",
        default_out_enc: req.quantize_out.unwrap_or(QuantEncoding::F32),
        indent: "            ",
    };
    out.push_str(&emit_cpu_epilogue(&program.epilogue, &epilogue_ctx));
    let _ = writeln!(out, "        }}\n    }}\n}}");
    [1, 1, 1]
}

#[expect(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    reason = "Passes unpacked KernelBody::RopeQkNormKvWrite fields directly for C++ SIMD codegen."
)]
fn emit_rope_qknorm_kv_write(
    out: &mut String,
    sym: &str,
    head_dim: usize,
    num_q_heads: usize,
    num_kv_heads: usize,
    rot_dim: usize,
    rope_theta: f32,
    one_plus_weight: bool,
    qk_norm: bool,
    kv_enc: QuantEncoding,
    _program: &KernelProgram,
    arch: TargetArch,
    _req: EpilogueRequirements,
) -> [u32; 3] {
    let kv_ty = kv_enc.cpp_storage_type();
    let is_8bit_kv = matches!(
        kv_enc,
        QuantEncoding::Fp8E4m3 | QuantEncoding::Mxfp8 | QuantEncoding::Int8
    );
    let kv_quant_max = if kv_enc == QuantEncoding::Int8 {
        "127.0f"
    } else {
        "448.0f"
    };
    let mut params = vec![
        "uint16_t* q".to_owned(),
        "const uint16_t* k".to_owned(),
        "const uint16_t* v".to_owned(),
    ];
    if qk_norm {
        params.push("const uint16_t* q_norm_w".to_owned());
        params.push("const uint16_t* k_norm_w".to_owned());
    }
    params.push(format!("{kv_ty}* k_cache"));
    params.push(format!("{kv_ty}* v_cache"));
    params.push("float* kv_scales".to_owned());
    params.push("int pos".to_owned());
    params.push("float eps".to_owned());

    let _ = writeln!(
        out,
        "extern \"C\" {}void {sym}(\n    {}\n) {{\n\
             constexpr int kHeadDim = {head_dim};\n\
             constexpr int kNumQHeads = {num_q_heads};\n\
             constexpr int kNumKvHeads = {num_kv_heads};\n\
             constexpr int kRotDim = {rot_dim};\n\
             constexpr int kHalfRot = kRotDim / 2;\n\
             constexpr float kRopeTheta = {rope_theta:?}f;\n\
             (void)kHalfRot; (void)kRopeTheta; (void)eps;\n\
             std::vector<float> buf(kHeadDim), vbuf(kHeadDim);\n\
             auto apply_rope = [&](std::vector<float>& vec) {{\n\
                 for (int i = 0; i < kHalfRot; ++i) {{\n\
                     const float freq = std::pow(kRopeTheta, -2.0f * static_cast<float>(i) / static_cast<float>(kRotDim));\n\
                     const float angle = static_cast<float>(pos) * freq;\n\
                     const float s = std::sin(angle);\n\
                     const float c = std::cos(angle);\n\
                     const float x0 = vec[i];\n\
                     const float x1 = vec[i + kHalfRot];\n\
                     vec[i] = x0 * c - x1 * s;\n\
                     vec[i + kHalfRot] = x0 * s + x1 * c;\n\
                 }}\n\
             }};",
        target_attr(arch),
        params.join(",\n    ")
    );

    let q_norm_block = if qk_norm {
        let w_expr = if one_plus_weight {
            "(1.0f + bf16_to_f32(q_norm_w[d]))"
        } else {
            "bf16_to_f32(q_norm_w[d])"
        };
        format!(
            "        const float inv_rms = 1.0f / std::sqrt(simd_dot_f32(buf.data(), buf.data(), kHeadDim) / static_cast<float>(kHeadDim) + eps);\n\
             for (int d = 0; d < kHeadDim; ++d) buf[d] *= inv_rms * {w_expr};"
        )
    } else {
        String::new()
    };
    let k_norm_block = if qk_norm {
        let w_expr = if one_plus_weight {
            "(1.0f + bf16_to_f32(k_norm_w[d]))"
        } else {
            "bf16_to_f32(k_norm_w[d])"
        };
        format!(
            "        const float inv_rms = 1.0f / std::sqrt(simd_dot_f32(buf.data(), buf.data(), kHeadDim) / static_cast<float>(kHeadDim) + eps);\n\
             for (int d = 0; d < kHeadDim; ++d) buf[d] *= inv_rms * {w_expr};"
        )
    } else {
        String::new()
    };

    let _ = writeln!(
        out,
        "    for (int qh = 0; qh < kNumQHeads; ++qh) {{\n\
             for (int d = 0; d < kHeadDim; ++d) buf[d] = bf16_to_f32(q[qh * kHeadDim + d]);\n\
             {q_norm_block}\n\
             if (kHalfRot > 0) apply_rope(buf);\n\
             for (int d = 0; d < kHeadDim; ++d) q[qh * kHeadDim + d] = f32_to_bf16_bits(buf[d]);\n\
         }}\n\
         for (int kvh = 0; kvh < kNumKvHeads; ++kvh) {{\n\
             for (int d = 0; d < kHeadDim; ++d) {{\n\
                 buf[d] = bf16_to_f32(k[kvh * kHeadDim + d]);\n\
                 vbuf[d] = bf16_to_f32(v[kvh * kHeadDim + d]);\n\
             }}\n\
             {k_norm_block}\n\
             if (kHalfRot > 0) apply_rope(buf);\n\
             const size_t kv_base = (static_cast<size_t>(pos) * kNumKvHeads + kvh) * kHeadDim;"
    );

    if is_8bit_kv {
        let k_st = cpp_store_expr(kv_enc, "buf[d] * inv_sc");
        let v_st = cpp_store_expr(kv_enc, "vbuf[d] * inv_sc");
        let _ = writeln!(
            out,
            "        float amax = 0.0f;\n\
             for (int d = 0; d < kHeadDim; ++d) amax = std::max(amax, std::max(std::fabs(buf[d]), std::fabs(vbuf[d])));\n\
             const float sc = std::max(amax / {kv_quant_max}, 1.0e-6f);\n\
             const float inv_sc = 1.0f / sc;\n\
             if (kv_scales) kv_scales[static_cast<size_t>(pos) * kNumKvHeads + kvh] = sc;\n\
             for (int d = 0; d < kHeadDim; ++d) {{\n\
                 k_cache[kv_base + d] = {k_st};\n\
                 v_cache[kv_base + d] = {v_st};\n\
             }}"
        );
    } else {
        let k_st = cpp_store_expr(kv_enc, "buf[d]");
        let v_st = cpp_store_expr(kv_enc, "vbuf[d]");
        let _ = writeln!(
            out,
            "        if (kv_scales) kv_scales[static_cast<size_t>(pos) * kNumKvHeads + kvh] = 1.0f;\n\
             for (int d = 0; d < kHeadDim; ++d) {{\n\
                 k_cache[kv_base + d] = {k_st};\n\
                 v_cache[kv_base + d] = {v_st};\n\
             }}"
        );
    }
    let _ = writeln!(out, "    }}\n}}");
    [1, 1, 1]
}

fn emit_custom_cpu(
    out: &mut String,
    sym: &str,
    custom: &CustomKernelOp,
    program: &KernelProgram,
    arch: TargetArch,
    req: EpilogueRequirements,
) -> anyhow::Result<[u32; 3]> {
    let Some(InlineTarget::CpuSimd {
        target_attr: attr_override,
        includes,
        helper_code,
        body_code,
    }) = custom.resolve_target(arch)
    else {
        anyhow::bail!(
            "CustomKernelOp {} missing CpuSimd target for {arch}",
            custom.op_name
        );
    };

    for inc in includes {
        let trimmed = inc.trim();
        if trimmed.starts_with('<') || trimmed.starts_with('"') {
            let _ = writeln!(out, "#include {trimmed}");
        } else {
            let _ = writeln!(out, "#include \"{trimmed}\"");
        }
    }

    if !custom.doc.is_empty() {
        let _ = writeln!(out, "\n// CustomKernelOp: {}", custom.op_name);
        for line in custom.doc.lines() {
            let _ = writeln!(out, "// {line}");
        }
    }

    if !helper_code.trim().is_empty() {
        let _ = writeln!(out, "\n{helper_code}");
    }

    let attr_str = match attr_override {
        Some(spec) if !spec.trim().is_empty() => {
            if spec.trim().starts_with("__attribute__") {
                format!("{spec} ")
            } else {
                format!("__attribute__((target(\"{spec}\"))) ")
            }
        }
        _ => target_attr(arch).to_owned(),
    };

    let mut params: Vec<String> = custom
        .args
        .iter()
        .map(|arg| {
            let cv = if arg.read_only { "const " } else { "" };
            let ty = arg.encoding.cpp_storage_type();
            format!("{cv}{ty}* {}", arg.name)
        })
        .collect();
    for (ty, name) in &custom.scalar_params {
        params.push(format!("{ty} {name}"));
    }

    let _ = writeln!(
        out,
        "\nextern \"C\" {attr_str}void {sym}(\n    {}\n) {{",
        params.join(",\n    ")
    );

    let default_out_enc = req
        .quantize_out
        .or_else(|| {
            custom
                .args
                .iter()
                .find(|a| a.role == ArgRole::Output)
                .map(|a| a.encoding)
        })
        .unwrap_or(QuantEncoding::F32);
    let out_buf_name = custom
        .args
        .iter()
        .find(|a| a.role == ArgRole::Output)
        .map_or("out", |a| a.name.as_str());

    if body_code.contains("// @EPILOGUE") && !program.epilogue.is_empty() {
        let epilogue_ctx = EpilogueContext {
            acc: "val",
            gate: "gate_val",
            outer_scale: "outer_scale",
            residual_expr: "residual_val",
            bias_expr: "bias_val",
            scatter_weight: "scatter_weight",
            out_buf: out_buf_name,
            out_scale_buf: "out_scales",
            out_idx: "out_idx",
            default_out_enc,
            indent: "    ",
        };
        let epilogue_code = emit_cpu_epilogue(&program.epilogue, &epilogue_ctx);
        let spliced = body_code.replace("// @EPILOGUE", epilogue_code.trim_end());
        let _ = writeln!(out, "{spliced}");
    } else {
        let _ = writeln!(out, "{body_code}");
    }
    let _ = writeln!(out, "}}");
    Ok([1, 1, 1])
}

#[expect(
    clippy::too_many_arguments,
    reason = "General transposed/accumulating C++20 tiled GEMM for training dX and dW."
)]
fn emit_tiled_gemm_general(
    out: &mut String,
    sym: &str,
    m: usize,
    n: usize,
    k: usize,
    weight_enc: QuantEncoding,
    act_enc: QuantEncoding,
    out_enc: QuantEncoding,
    trans_a: bool,
    trans_b: bool,
    accumulate: bool,
) -> [u32; 3] {
    let act_ty = act_enc.cpp_storage_type();
    let w_ty = weight_enc.cpp_storage_type();
    let out_ty = out_enc.cpp_storage_type();
    let al = cpp_load_fn(act_enc);
    let bl = cpp_load_fn(weight_enc);
    let cl = cpp_load_fn(out_enc);
    let cs = cpp_store_expr(out_enc, "val");
    let ta_lit = if trans_a { "true" } else { "false" };
    let tb_lit = if trans_b { "true" } else { "false" };
    let acc_lit = if accumulate { "true" } else { "false" };
    let _ = writeln!(
        out,
        "\nextern \"C\" void {sym}(\n\
             const {act_ty}* __restrict a,\n\
             const {w_ty}* __restrict b,\n\
             {out_ty}* __restrict out,\n\
             int M, int N, int K\n\
         ) {{\n\
             constexpr bool kTransA = {ta_lit}, kTransB = {tb_lit}, kAccum = {acc_lit};\n\
             (void)sizeof(int[{m}]); (void)sizeof(int[{n}]); (void)sizeof(int[{k}]);\n\
             for (int r = 0; r < M; ++r) {{\n\
                 for (int c = 0; c < N; ++c) {{\n\
                     float acc = 0.0f;\n\
                     for (int kk = 0; kk < K; ++kk) {{\n\
                         float av = kTransA ? {al}(a[static_cast<size_t>(kk) * M + r]) : {al}(a[static_cast<size_t>(r) * K + kk]);\n\
                         float bv = kTransB ? {bl}(b[static_cast<size_t>(c) * K + kk]) : {bl}(b[static_cast<size_t>(kk) * N + c]);\n\
                         acc += av * bv;\n\
                     }}\n\
                     size_t idx = static_cast<size_t>(r) * N + c;\n\
                     float val = kAccum ? ({cl}(out[idx]) + acc) : acc;\n\
                     out[idx] = {cs};\n\
                 }}\n\
             }}\n\
         }}"
    );
    [1, 1, 1]
}

fn emit_cross_entropy_loss(
    out: &mut String,
    sym: &str,
    vocab_size: usize,
    act_enc: QuantEncoding,
    backward: bool,
) -> [u32; 3] {
    let ty = act_enc.cpp_storage_type();
    let lf = cpp_load_fn(act_enc);
    let sf = cpp_store_expr(act_enc, "g");
    let bwd_lit = if backward { "true" } else { "false" };
    let _ = writeln!(
        out,
        "\nextern \"C\" void {sym}(\n\
             const {ty}* __restrict logits,\n\
             const uint32_t* __restrict targets,\n\
             float* __restrict loss_out,\n\
             {ty}* __restrict d_logits,\n\
             int num_rows, int vocab_size, uint32_t ignore_index, float grad_scale\n\
         ) {{\n\
             constexpr bool kBackward = {bwd_lit};\n\
             (void)sizeof(int[{vocab_size}]);\n\
             for (int r = 0; r < num_rows; ++r) {{\n\
                 uint32_t tgt = targets[r];\n\
                 const {ty}* lrow = logits + static_cast<size_t>(r) * vocab_size;\n\
                 if (tgt == ignore_index || static_cast<int>(tgt) >= vocab_size) {{\n\
                     loss_out[r] = 0.0f;\n\
                     if (kBackward) {{\n\
                         {ty}* drow = d_logits + static_cast<size_t>(r) * vocab_size;\n\
                         float g = 0.0f;\n\
                         for (int c = 0; c < vocab_size; ++c) drow[c] = {sf};\n\
                     }}\n\
                     continue;\n\
                 }}\n\
                 float rmax = -1e30f;\n\
                 for (int c = 0; c < vocab_size; ++c) rmax = std::max(rmax, {lf}(lrow[c]));\n\
                 double sum_exp = 0.0;\n\
                 for (int c = 0; c < vocab_size; ++c) sum_exp += std::exp(static_cast<double>({lf}(lrow[c]) - rmax));\n\
                 loss_out[r] = static_cast<float>(static_cast<double>(rmax) + std::log(sum_exp) - static_cast<double>({lf}(lrow[tgt])));\n\
                 if (kBackward) {{\n\
                     double inv_s = 1.0 / sum_exp;\n\
                     {ty}* drow = d_logits + static_cast<size_t>(r) * vocab_size;\n\
                     for (int c = 0; c < vocab_size; ++c) {{\n\
                         double p = std::exp(static_cast<double>({lf}(lrow[c]) - rmax)) * inv_s;\n\
                         float g = static_cast<float>((c == static_cast<int>(tgt) ? (p - 1.0) : p) * static_cast<double>(grad_scale));\n\
                         drow[c] = {sf};\n\
                     }}\n\
                 }}\n\
             }}\n\
         }}"
    );
    [1, 1, 1]
}

fn emit_rms_norm_bwd(
    out: &mut String,
    sym: &str,
    hidden: usize,
    eps: f32,
    one_plus_weight: bool,
    act_enc: QuantEncoding,
) -> [u32; 3] {
    let ty = act_enc.cpp_storage_type();
    let lf = cpp_load_fn(act_enc);
    let sf = cpp_store_expr(act_enc, "dxv");
    let opw_lit = if one_plus_weight { "true" } else { "false" };
    let _ = writeln!(
        out,
        "\nextern \"C\" void {sym}(\n\
             const {ty}* __restrict d_y,\n\
             const {ty}* __restrict x,\n\
             const {ty}* __restrict weight,\n\
             {ty}* __restrict d_x,\n\
             float* __restrict d_w,\n\
             int num_rows, int hidden, float eps\n\
         ) {{\n\
             constexpr bool kOnePlusWeight = {opw_lit};\n\
             (void)sizeof(int[{hidden}]); (void){eps:?}f;\n\
             for (int r = 0; r < num_rows; ++r) {{\n\
                 const {ty}* xr = x + static_cast<size_t>(r) * hidden;\n\
                 const {ty}* dyr = d_y + static_cast<size_t>(r) * hidden;\n\
                 {ty}* dxr = d_x + static_cast<size_t>(r) * hidden;\n\
                 double sq = 0.0, dot = 0.0;\n\
                 for (int c = 0; c < hidden; ++c) {{\n\
                     double xv = {lf}(xr[c]), dyv = {lf}(dyr[c]), wv = {lf}(weight[c]);\n\
                     double ew = kOnePlusWeight ? (1.0 + wv) : wv;\n\
                     sq += xv * xv;\n\
                     dot += dyv * ew * xv;\n\
                 }}\n\
                 double inv_rms = 1.0 / std::sqrt(sq / static_cast<double>(hidden) + static_cast<double>(eps));\n\
                 double coeff = dot * inv_rms * inv_rms * inv_rms / static_cast<double>(hidden);\n\
                 for (int c = 0; c < hidden; ++c) {{\n\
                     double xv = {lf}(xr[c]), dyv = {lf}(dyr[c]), wv = {lf}(weight[c]);\n\
                     double ew = kOnePlusWeight ? (1.0 + wv) : wv;\n\
                     float dxv = static_cast<float>(dyv * ew * inv_rms - xv * coeff);\n\
                     dxr[c] = {sf};\n\
                     d_w[c] += static_cast<float>(dyv * xv * inv_rms);\n\
                 }}\n\
             }}\n\
         }}"
    );
    [1, 1, 1]
}

fn emit_silu_mul_bwd(
    out: &mut String,
    sym: &str,
    hidden: usize,
    act_enc: QuantEncoding,
) -> [u32; 3] {
    let ty = act_enc.cpp_storage_type();
    let lf = cpp_load_fn(act_enc);
    let sdg = cpp_store_expr(act_enc, "dg");
    let sdu = cpp_store_expr(act_enc, "du");
    let _ = writeln!(
        out,
        "\nextern \"C\" void {sym}(\n\
             const {ty}* __restrict d_y,\n\
             const {ty}* __restrict gate,\n\
             const {ty}* __restrict up,\n\
             {ty}* __restrict d_gate,\n\
             {ty}* __restrict d_up,\n\
             int num_elems\n\
         ) {{\n\
             (void)sizeof(int[{hidden}]);\n\
             for (int i = 0; i < num_elems; ++i) {{\n\
                 float dy = {lf}(d_y[i]), g = {lf}(gate[i]), u = {lf}(up[i]);\n\
                 float sig = 1.0f / (1.0f + std::exp(-g));\n\
                 float s = g * sig;\n\
                 float dg = dy * u * sig * (1.0f + g * (1.0f - sig));\n\
                 float du = dy * s;\n\
                 d_gate[i] = {sdg};\n\
                 d_up[i] = {sdu};\n\
             }}\n\
         }}"
    );
    [1, 1, 1]
}

fn emit_rope_bwd(
    out: &mut String,
    sym: &str,
    head_dim: usize,
    rot_dim: usize,
    rope_theta: f32,
    act_enc: QuantEncoding,
) -> [u32; 3] {
    let ty = act_enc.cpp_storage_type();
    let lf = cpp_load_fn(act_enc);
    let s0 = cpp_store_expr(act_enc, "o0");
    let s1 = cpp_store_expr(act_enc, "o1");
    let _ = writeln!(
        out,
        "\nextern \"C\" void {sym}(\n\
             const {ty}* __restrict d_q,\n\
             const {ty}* __restrict d_k,\n\
             {ty}* __restrict d_q_in,\n\
             {ty}* __restrict d_k_in,\n\
             int batch, int seq_len, int num_q_heads, int num_kv_heads, int head_dim, int rot_dim, float rope_theta\n\
         ) {{\n\
             (void)sizeof(int[{head_dim}]); (void)sizeof(int[{rot_dim}]); (void){rope_theta:?}f;\n\
             int half_r = rot_dim / 2;\n\
             auto run_one = [&](const {ty}* src_all, {ty}* dst_all, int heads) {{\n\
                 for (int b = 0; b < batch; ++b) {{\n\
                     for (int s = 0; s < seq_len; ++s) {{\n\
                         int row = b * seq_len + s;\n\
                         for (int h = 0; h < heads; ++h) {{\n\
                             const {ty}* src = src_all + (static_cast<size_t>(row) * heads + h) * head_dim;\n\
                             {ty}* dst = dst_all + (static_cast<size_t>(row) * heads + h) * head_dim;\n\
                             for (int i = 0; i < half_r; ++i) {{\n\
                                 double freq = 1.0 / std::pow(static_cast<double>(rope_theta), static_cast<double>(2 * i) / static_cast<double>(rot_dim));\n\
                                 double angle = static_cast<double>(s) * freq;\n\
                                 float ca = static_cast<float>(std::cos(angle)), sa = static_cast<float>(std::sin(angle));\n\
                                 float dy0 = {lf}(src[i]), dy1 = {lf}(src[i + half_r]);\n\
                                 float o0 = dy0 * ca + dy1 * sa;\n\
                                 float o1 = -dy0 * sa + dy1 * ca;\n\
                                 dst[i] = {s0}; dst[i + half_r] = {s1};\n\
                             }}\n\
                             for (int i = rot_dim; i < head_dim; ++i) dst[i] = src[i];\n\
                         }}\n\
                     }}\n\
                 }}\n\
             }};\n\
             run_one(d_q, d_q_in, num_q_heads);\n\
             run_one(d_k, d_k_in, num_kv_heads);\n\
         }}"
    );
    [1, 1, 1]
}

fn emit_attention_bwd(
    out: &mut String,
    sym: &str,
    head_dim: usize,
    causal: bool,
    sliding_window: Option<usize>,
    act_enc: QuantEncoding,
) -> [u32; 3] {
    let ty = act_enc.cpp_storage_type();
    let lf = cpp_load_fn(act_enc);
    let sdq = cpp_store_expr(act_enc, "dqv");
    let causal_lit = if causal { "true" } else { "false" };
    let sw = sliding_window.unwrap_or(0);
    let _ = writeln!(
        out,
        "\nextern \"C\" void {sym}(\n\
             const {ty}* __restrict d_out,\n\
             const {ty}* __restrict q,\n\
             const {ty}* __restrict k,\n\
             const {ty}* __restrict v,\n\
             const {ty}* __restrict fwd_out,\n\
             {ty}* __restrict d_q,\n\
             float* __restrict d_k,\n\
             float* __restrict d_v,\n\
             int batch, int seq_len, int num_q_heads, int num_kv_heads, int head_dim, int sliding_window\n\
         ) {{\n\
             constexpr bool kCausal = {causal_lit};\n\
             (void)sizeof(int[{head_dim}]); (void){sw};\n\
             int group = num_q_heads / num_kv_heads;\n\
             double scale = 1.0 / std::sqrt(static_cast<double>(head_dim));\n\
             for (int b = 0; b < batch; ++b) {{\n\
                 for (int qp = 0; qp < seq_len; ++qp) {{\n\
                     int k_end = kCausal ? (qp + 1) : seq_len;\n\
                     int k_start = (sliding_window > 0 && k_end > sliding_window) ? (k_end - sliding_window) : 0;\n\
                     for (int qh = 0; qh < num_q_heads; ++qh) {{\n\
                         int kvh = qh / group;\n\
                         size_t q_off = (static_cast<size_t>(b * seq_len + qp) * num_q_heads + qh) * head_dim;\n\
                         double d_scalar = 0.0;\n\
                         for (int d = 0; d < head_dim; ++d) d_scalar += static_cast<double>({lf}(d_out[q_off + d])) * static_cast<double>({lf}(fwd_out[q_off + d]));\n\
                         double max_s = -1e30;\n\
                         for (int kp = k_start; kp < k_end; ++kp) {{\n\
                             size_t kv_off = (static_cast<size_t>(b * seq_len + kp) * num_kv_heads + kvh) * head_dim;\n\
                             double dot = 0.0;\n\
                             for (int d = 0; d < head_dim; ++d) dot += static_cast<double>({lf}(q[q_off + d])) * static_cast<double>({lf}(k[kv_off + d]));\n\
                             max_s = std::max(max_s, dot * scale);\n\
                         }}\n\
                         double sum_exp = 0.0;\n\
                         for (int kp = k_start; kp < k_end; ++kp) {{\n\
                             size_t kv_off = (static_cast<size_t>(b * seq_len + kp) * num_kv_heads + kvh) * head_dim;\n\
                             double dot = 0.0;\n\
                             for (int d = 0; d < head_dim; ++d) dot += static_cast<double>({lf}(q[q_off + d])) * static_cast<double>({lf}(k[kv_off + d]));\n\
                             sum_exp += std::exp(dot * scale - max_s);\n\
                         }}\n\
                         double dq_acc[256];\n\
                         for (int d = 0; d < head_dim; ++d) dq_acc[d] = 0.0;\n\
                         for (int kp = k_start; kp < k_end; ++kp) {{\n\
                             size_t kv_off = (static_cast<size_t>(b * seq_len + kp) * num_kv_heads + kvh) * head_dim;\n\
                             double dot = 0.0, dp = 0.0;\n\
                             for (int d = 0; d < head_dim; ++d) {{\n\
                                 dot += static_cast<double>({lf}(q[q_off + d])) * static_cast<double>({lf}(k[kv_off + d]));\n\
                                 dp += static_cast<double>({lf}(d_out[q_off + d])) * static_cast<double>({lf}(v[kv_off + d]));\n\
                             }}\n\
                             double prob = std::exp(dot * scale - max_s) / sum_exp;\n\
                             double ds = prob * (dp - d_scalar) * scale;\n\
                             for (int d = 0; d < head_dim; ++d) {{\n\
                                 dq_acc[d] += ds * static_cast<double>({lf}(k[kv_off + d]));\n\
                                 d_k[kv_off + d] += static_cast<float>(ds * static_cast<double>({lf}(q[q_off + d])));\n\
                                 d_v[kv_off + d] += static_cast<float>(prob * static_cast<double>({lf}(d_out[q_off + d])));\n\
                             }}\n\
                         }}\n\
                         for (int d = 0; d < head_dim; ++d) {{ float dqv = static_cast<float>(dq_acc[d]); d_q[q_off + d] = {sdq}; }}\n\
                     }}\n\
                 }}\n\
             }}\n\
         }}"
    );
    [1, 1, 1]
}

fn emit_adamw_step(
    out: &mut String,
    sym: &str,
    num_elems: usize,
    param_enc: QuantEncoding,
    state_enc: QuantEncoding,
) -> [u32; 3] {
    let p_ty = param_enc.cpp_storage_type();
    let s_ty = state_enc.cpp_storage_type();
    let pl = cpp_load_fn(param_enc);
    let sl = cpp_load_fn(state_enc);
    let ps = cpp_store_expr(param_enc, "w");
    let ms = cpp_store_expr(state_enc, "m");
    let vs = cpp_store_expr(state_enc, "v");
    let _ = writeln!(
        out,
        "\nextern \"C\" void {sym}(\n\
             {p_ty}* __restrict param,\n\
             const {p_ty}* __restrict grad,\n\
             {s_ty}* __restrict exp_avg,\n\
             {s_ty}* __restrict exp_avg_sq,\n\
             int num_elems, float lr, float beta1, float beta2, float eps, float weight_decay, float inv_bc1, float inv_bc2\n\
         ) {{\n\
             (void)sizeof(int[{num_elems}]);\n\
             for (int i = 0; i < num_elems; ++i) {{\n\
                 float w = {pl}(param[i]), g = {pl}(grad[i]);\n\
                 float m = beta1 * {sl}(exp_avg[i]) + (1.0f - beta1) * g;\n\
                 float v = beta2 * {sl}(exp_avg_sq[i]) + (1.0f - beta2) * g * g;\n\
                 float m_hat = m * inv_bc1;\n\
                 float v_hat = v * inv_bc2;\n\
                 w = w * (1.0f - lr * weight_decay) - lr * m_hat / (std::sqrt(v_hat) + eps);\n\
                 param[i] = {ps};\n\
                 exp_avg[i] = {ms};\n\
                 exp_avg_sq[i] = {vs};\n\
             }}\n\
         }}"
    );
    [1, 1, 1]
}

fn cpp_pointwise_expr(op: PointwiseOp, args: &[String]) -> String {
    match op {
        PointwiseOp::Neg => format!("(-{})", args[0]),
        PointwiseOp::Abs => format!("std::fabs({})", args[0]),
        PointwiseOp::Exp => format!("std::exp({})", args[0]),
        PointwiseOp::Log => format!("std::log({})", args[0]),
        PointwiseOp::Sqrt => format!("std::sqrt({})", args[0]),
        PointwiseOp::Rsqrt => format!("(1.0f / std::sqrt({}))", args[0]),
        PointwiseOp::Sin => format!("std::sin({})", args[0]),
        PointwiseOp::Cos => format!("std::cos({})", args[0]),
        PointwiseOp::Tanh => format!("std::tanh({})", args[0]),
        PointwiseOp::Sigmoid => format!("(1.0f / (1.0f + std::exp(-{})))", args[0]),
        PointwiseOp::Relu => format!("({a} > 0.0f ? {a} : 0.0f)", a = args[0]),
        PointwiseOp::Relu2 => format!("({a} > 0.0f ? ({a} * {a}) : 0.0f)", a = args[0]),
        PointwiseOp::Silu => format!("({a} / (1.0f + std::exp(-{a})))", a = args[0]),
        PointwiseOp::Gelu => format!(
            "(0.5f * {a} * (1.0f + std::tanh(0.7978845608f * ({a} + 0.044715f * {a} * {a} * {a}))))",
            a = args[0]
        ),
        PointwiseOp::Square => format!("({a} * {a})", a = args[0]),
        PointwiseOp::Recip => format!("(1.0f / {})", args[0]),
        PointwiseOp::Scale(c) => format!("({} * {c:?}f)", args[0]),
        PointwiseOp::AddScalar(c) => format!("({} + {c:?}f)", args[0]),
        PointwiseOp::Clamp { min, max } => {
            format!("std::min(std::max({}, {min:?}f), {max:?}f)", args[0])
        }
        PointwiseOp::LeakyRelu(alpha) => {
            format!("({a} >= 0.0f ? {a} : ({a} * {alpha:?}f))", a = args[0])
        }
        PointwiseOp::Cast(_) => args[0].clone(),
        PointwiseOp::Add => format!("({} + {})", args[0], args[1]),
        PointwiseOp::Sub => format!("({} - {})", args[0], args[1]),
        PointwiseOp::Mul => format!("({} * {})", args[0], args[1]),
        PointwiseOp::Div => format!("({} / {})", args[0], args[1]),
        PointwiseOp::Max => format!("std::max({}, {})", args[0], args[1]),
        PointwiseOp::Min => format!("std::min({}, {})", args[0], args[1]),
        PointwiseOp::Pow => format!("std::pow({}, {})", args[0], args[1]),
        PointwiseOp::Where => format!("({} != 0.0f ? {} : {})", args[0], args[1], args[2]),
    }
}

fn emit_fused_elementwise(
    out: &mut String,
    sym: &str,
    num_inputs: usize,
    steps: &[PointwiseStep],
    output_steps: &[usize],
    act_enc: QuantEncoding,
) -> [u32; 3] {
    let ty = act_enc.cpp_storage_type();
    let load = cpp_load_fn(act_enc);
    let mut params = Vec::new();
    for i in 0..num_inputs {
        params.push(format!("const {ty}* __restrict in_{i}"));
    }
    for o in 0..output_steps.len() {
        params.push(format!("{ty}* __restrict out_{o}"));
    }
    params.push("int num_elems".to_owned());

    let mut body = String::new();
    for i in 0..num_inputs {
        let _ = writeln!(body, "        float v{i} = {load}(in_{i}[i]);");
    }
    for (si, step) in steps.iter().enumerate() {
        let vid = num_inputs + si;
        let arg_names: Vec<String> = step.args.iter().map(|&a| format!("v{a}")).collect();
        let expr = cpp_pointwise_expr(step.op, &arg_names);
        let _ = writeln!(body, "        float v{vid} = {expr};");
    }
    for (oi, &ostep) in output_steps.iter().enumerate() {
        let vid = num_inputs + ostep;
        let store = cpp_store_expr(act_enc, &format!("v{vid}"));
        let _ = writeln!(body, "        out_{oi}[i] = {store};");
    }
    let _ = writeln!(
        out,
        "\nextern \"C\" void {sym}(\n    {}\n) {{\n    for (int i = 0; i < num_elems; ++i) {{\n{body}    }}\n}}",
        params.join(",\n    ")
    );
    [1, 1, 1]
}

fn emit_embed_lookup(
    out: &mut String,
    sym: &str,
    vocab_size: usize,
    hidden: usize,
    weight_enc: QuantEncoding,
    out_enc: QuantEncoding,
) -> [u32; 3] {
    let w_ty = weight_enc.cpp_storage_type();
    let o_ty = out_enc.cpp_storage_type();
    let w_load = cpp_load_fn(weight_enc);
    let o_store = cpp_store_expr(out_enc, "v");
    let _ = writeln!(
        out,
        "\nextern \"C\" void {sym}(\n\
             const uint32_t* __restrict token_ids,\n\
             const {w_ty}* __restrict weight,\n\
             {o_ty}* __restrict out,\n\
             int num_tokens, int hidden, int vocab_size\n\
         ) {{\n\
             (void)sizeof(int[{vocab_size}]); (void)sizeof(int[{hidden}]);\n\
             for (int r = 0; r < num_tokens; ++r) {{\n\
                 uint32_t tok = token_ids[r];\n\
                 if (static_cast<int>(tok) >= vocab_size) continue;\n\
                 for (int d = 0; d < hidden; ++d) {{\n\
                     float v = {w_load}(weight[static_cast<size_t>(tok) * hidden + d]);\n\
                     out[static_cast<size_t>(r) * hidden + d] = {o_store};\n\
                 }}\n\
             }}\n\
         }}"
    );
    [1, 1, 1]
}

fn emit_embed_bwd(
    out: &mut String,
    sym: &str,
    vocab_size: usize,
    hidden: usize,
    act_enc: QuantEncoding,
) -> [u32; 3] {
    let ty = act_enc.cpp_storage_type();
    let load = cpp_load_fn(act_enc);
    let _ = writeln!(
        out,
        "\nextern \"C\" void {sym}(\n\
             const {ty}* __restrict d_out,\n\
             const uint32_t* __restrict token_ids,\n\
             float* __restrict d_weight,\n\
             int num_tokens, int hidden, int vocab_size\n\
         ) {{\n\
             (void)sizeof(int[{vocab_size}]); (void)sizeof(int[{hidden}]);\n\
             for (int r = 0; r < num_tokens; ++r) {{\n\
                 uint32_t tok = token_ids[r];\n\
                 if (static_cast<int>(tok) >= vocab_size) continue;\n\
                 for (int d = 0; d < hidden; ++d) {{\n\
                     d_weight[static_cast<size_t>(tok) * hidden + d] += {load}(d_out[static_cast<size_t>(r) * hidden + d]);\n\
                 }}\n\
             }}\n\
         }}"
    );
    [1, 1, 1]
}

fn emit_grad_clip_norm(
    out: &mut String,
    sym: &str,
    num_elems: usize,
    max_norm: f32,
    act_enc: QuantEncoding,
) -> [u32; 3] {
    let ty = act_enc.cpp_storage_type();
    let load = cpp_load_fn(act_enc);
    let store = cpp_store_expr(act_enc, "val");
    let _ = writeln!(
        out,
        "\nextern \"C\" void {sym}(\n\
             const {ty}* __restrict grad, {ty}* __restrict out_grad,\n\
             int num_elems, float max_norm\n\
         ) {{\n\
             (void)sizeof(int[{num_elems}]); (void){max_norm:?}f;\n\
             double sq = 0.0;\n\
             for (int i = 0; i < num_elems; ++i) {{ double v = {load}(grad[i]); sq += v * v; }}\n\
             float norm = static_cast<float>(std::sqrt(sq));\n\
             float scale = (norm > max_norm && norm > 1e-6f) ? (max_norm / (norm + 1e-6f)) : 1.0f;\n\
             for (int i = 0; i < num_elems; ++i) {{ float val = {load}(grad[i]) * scale; out_grad[i] = {store}; }}\n\
         }}"
    );
    [1, 1, 1]
}

fn emit_layer_norm(
    out: &mut String,
    sym: &str,
    hidden: usize,
    eps: f32,
    has_bias: bool,
    act_enc: QuantEncoding,
) -> [u32; 3] {
    let ty = act_enc.cpp_storage_type();
    let load = cpp_load_fn(act_enc);
    let store = cpp_store_expr(act_enc, "val");
    let b_param = if has_bias {
        format!(", const {ty}* __restrict bias")
    } else {
        String::new()
    };
    let b_add = if has_bias {
        format!(" + {load}(bias[d])")
    } else {
        String::new()
    };
    let _ = writeln!(
        out,
        "\nextern \"C\" void {sym}(\n\
             const {ty}* __restrict x, const {ty}* __restrict weight{b_param},\n\
             {ty}* __restrict out, int num_rows, int hidden, float eps\n\
         ) {{\n\
             (void)sizeof(int[{hidden}]); (void){eps:?}f;\n\
             for (int r = 0; r < num_rows; ++r) {{\n\
                 const {ty}* rx = x + static_cast<size_t>(r) * hidden;\n\
                 {ty}* ro = out + static_cast<size_t>(r) * hidden;\n\
                 double s = 0.0, q = 0.0;\n\
                 for (int d = 0; d < hidden; ++d) {{ double v = {load}(rx[d]); s += v; q += v * v; }}\n\
                 float mean = static_cast<float>(s / hidden);\n\
                 float var = static_cast<float>(q / hidden) - mean * mean;\n\
                 float inv = 1.0f / std::sqrt((var > 0.0f ? var : 0.0f) + eps);\n\
                 for (int d = 0; d < hidden; ++d) {{\n\
                     float val = ({load}(rx[d]) - mean) * inv * {load}(weight[d]){b_add};\n\
                     ro[d] = {store};\n\
                 }}\n\
             }}\n\
         }}"
    );
    [1, 1, 1]
}

fn emit_layer_norm_bwd(
    out: &mut String,
    sym: &str,
    hidden: usize,
    eps: f32,
    has_bias: bool,
    act_enc: QuantEncoding,
) -> [u32; 3] {
    let ty = act_enc.cpp_storage_type();
    let load = cpp_load_fn(act_enc);
    let store = cpp_store_expr(act_enc, "dx_v");
    let b_param = if has_bias {
        ", float* __restrict d_b"
    } else {
        ""
    };
    let b_add = if has_bias { "d_b[d] += dy_v;" } else { "" };
    let _ = writeln!(
        out,
        "\nextern \"C\" void {sym}(\n\
             const {ty}* __restrict d_y, const {ty}* __restrict x, const {ty}* __restrict weight,\n\
             {ty}* __restrict d_x, float* __restrict d_w{b_param},\n\
             int num_rows, int hidden, float eps\n\
         ) {{\n\
             (void)sizeof(int[{hidden}]); (void){eps:?}f;\n\
             for (int r = 0; r < num_rows; ++r) {{\n\
                 const {ty}* rx = x + static_cast<size_t>(r) * hidden;\n\
                 const {ty}* rdy = d_y + static_cast<size_t>(r) * hidden;\n\
                 {ty}* rdx = d_x + static_cast<size_t>(r) * hidden;\n\
                 double s = 0.0, q = 0.0;\n\
                 for (int d = 0; d < hidden; ++d) {{ double v = {load}(rx[d]); s += v; q += v * v; }}\n\
                 float mean = static_cast<float>(s / hidden);\n\
                 float var = static_cast<float>(q / hidden) - mean * mean;\n\
                 float inv = 1.0f / std::sqrt((var > 0.0f ? var : 0.0f) + eps);\n\
                 double s1 = 0.0, s2 = 0.0;\n\
                 for (int d = 0; d < hidden; ++d) {{\n\
                     float xh = ({load}(rx[d]) - mean) * inv;\n\
                     float dy_v = {load}(rdy[d]);\n\
                     float dyw = dy_v * {load}(weight[d]);\n\
                     s1 += dyw; s2 += dyw * xh;\n\
                     d_w[d] += dy_v * xh; {b_add}\n\
                 }}\n\
                 float m1 = static_cast<float>(s1 / hidden), m2 = static_cast<float>(s2 / hidden);\n\
                 for (int d = 0; d < hidden; ++d) {{\n\
                     float xh = ({load}(rx[d]) - mean) * inv;\n\
                     float dx_v = inv * ({load}(rdy[d]) * {load}(weight[d]) - m1 - xh * m2);\n\
                     rdx[d] = {store};\n\
                 }}\n\
             }}\n\
         }}"
    );
    [1, 1, 1]
}

fn emit_quantize_mxfp8(
    out: &mut String,
    sym: &str,
    cols: usize,
    act_enc: QuantEncoding,
) -> [u32; 3] {
    let ty = act_enc.cpp_storage_type();
    let load_fn = cpp_load_fn(act_enc);
    let load = format!("{load_fn}(x[base + i])");
    let _ = writeln!(
        out,
        "\nextern \"C\" void {sym}(const {ty}* x, uint8_t* out_q, uint8_t* out_scales, int rows, int cols) {{\n\
             (void)sizeof(int[{cols}]);\n\
             const int total_blocks = (rows * cols) / 32;\n\
             for (int blk = 0; blk < total_blocks; ++blk) {{\n\
                 const size_t base = static_cast<size_t>(blk) * 32;\n\
                 float amax = 0.0f;\n\
                 for (int i = 0; i < 32; ++i) amax = std::fmax(amax, std::fabs({load}));\n\
                 float scaled = std::fmax(amax / 448.0f, 1.17549435e-38f);\n\
                 uint32_t bits = 0;\n\
                 std::memcpy(&bits, &scaled, sizeof(bits));\n\
                 uint32_t exp_u = (bits >> 23) & 0xffu;\n\
                 if ((bits & 0x7fffffu) != 0u && exp_u < 254u) exp_u += 1u;\n\
                 out_scales[blk] = static_cast<uint8_t>(exp_u);\n\
                 uint32_t sc_bits = (exp_u == 0u) ? 0x00400000u : (exp_u << 23);\n\
                 float sc = 1.0f;\n\
                 std::memcpy(&sc, &sc_bits, sizeof(sc));\n\
                 float inv_sc = 1.0f / sc;\n\
                 for (int i = 0; i < 32; ++i) out_q[base + i] = f32_to_fp8_e4m3_bits(({load}) * inv_sc);\n\
             }}\n\
         }}"
    );
    [1, 1, 1]
}

fn emit_softmax(
    out: &mut String,
    sym: &str,
    cols: usize,
    act_enc: QuantEncoding,
    backward: bool,
) -> [u32; 3] {
    let ty = act_enc.cpp_storage_type();
    let load = cpp_load_fn(act_enc);
    let store = cpp_store_expr(act_enc, "val");
    if backward {
        let _ = writeln!(
            out,
            "\nextern \"C\" void {sym}(\n\
                 const {ty}* __restrict d_y, const {ty}* __restrict y, {ty}* __restrict d_x,\n\
                 int num_rows, int cols\n\
             ) {{\n\
                 (void)sizeof(int[{cols}]);\n\
                 for (int r = 0; r < num_rows; ++r) {{\n\
                     const {ty}* rdy = d_y + static_cast<size_t>(r) * cols;\n\
                     const {ty}* ry = y + static_cast<size_t>(r) * cols;\n\
                     {ty}* rdx = d_x + static_cast<size_t>(r) * cols;\n\
                     double dot = 0.0;\n\
                     for (int c = 0; c < cols; ++c) dot += {load}(rdy[c]) * {load}(ry[c]);\n\
                     float rd = static_cast<float>(dot);\n\
                     for (int c = 0; c < cols; ++c) {{ float val = {load}(ry[c]) * ({load}(rdy[c]) - rd); rdx[c] = {store}; }}\n\
                 }}\n\
             }}"
        );
    } else {
        let _ = writeln!(
            out,
            "\nextern \"C\" void {sym}(\n\
                 const {ty}* __restrict x, {ty}* __restrict out, int num_rows, int cols\n\
             ) {{\n\
                 (void)sizeof(int[{cols}]);\n\
                 for (int r = 0; r < num_rows; ++r) {{\n\
                     const {ty}* rx = x + static_cast<size_t>(r) * cols;\n\
                     {ty}* ro = out + static_cast<size_t>(r) * cols;\n\
                     float mx = -3.402823466e+38f;\n\
                     for (int c = 0; c < cols; ++c) {{ float v = {load}(rx[c]); if (v > mx) mx = v; }}\n\
                     double denom = 0.0;\n\
                     for (int c = 0; c < cols; ++c) denom += std::exp({load}(rx[c]) - mx);\n\
                     float inv = 1.0f / static_cast<float>(denom > 1e-30 ? denom : 1e-30);\n\
                     for (int c = 0; c < cols; ++c) {{ float val = std::exp({load}(rx[c]) - mx) * inv; ro[c] = {store}; }}\n\
                 }}\n\
             }}"
        );
    }
    [1, 1, 1]
}

#[expect(
    clippy::too_many_lines,
    reason = "C++20 CPU lowering for composable TileProgramSpec supporting all domains, reductions, and unrolled loops."
)]
fn emit_tile_program_cpu(
    out: &mut String,
    sym: &str,
    spec: &crate::dsl::tile_ir::TileProgramSpec,
    program: &KernelProgram,
) -> [u32; 3] {
    use crate::dsl::tile_ir::{
        IndexExpr, TileBinaryOp, TileDomain, TileExpr, TileParam, TileReduceKind, TileStmt,
        TileStoreOp, TileUnaryOp, ValueKind,
    };

    fn cpu_c_ty(enc: QuantEncoding) -> &'static str {
        match enc {
            QuantEncoding::Bf16 | QuantEncoding::F16 | QuantEncoding::U16 => "uint16_t",
            QuantEncoding::F32 => "float",
            QuantEncoding::F64 => "double",
            QuantEncoding::I32 => "int",
            QuantEncoding::U32 => "uint32_t",
            QuantEncoding::I64 => "int64_t",
            QuantEncoding::U64 => "uint64_t",
            QuantEncoding::Int8 => "int8_t",
            _ => "uint8_t",
        }
    }

    fn cpu_load(buf: &str, enc: QuantEncoding, idx: &str) -> String {
        match enc {
            QuantEncoding::Bf16 => format!("bf16_to_f32({buf}[static_cast<size_t>({idx})])"),
            QuantEncoding::F16 => format!("f16_to_f32({buf}[static_cast<size_t>({idx})])"),
            QuantEncoding::F32 => format!("{buf}[static_cast<size_t>({idx})]"),
            _ => format!("static_cast<float>({buf}[static_cast<size_t>({idx})])"),
        }
    }

    fn cpu_store(val: &str, enc: QuantEncoding) -> String {
        match enc {
            QuantEncoding::Bf16 => format!("f32_to_bf16_bits({val})"),
            QuantEncoding::F16 => format!("f32_to_f16_bits({val})"),
            QuantEncoding::F32 => val.to_owned(),
            QuantEncoding::U8 => {
                format!("static_cast<uint8_t>(std::min(std::max(({val}), 0.0f), 255.0f) + 0.5f)")
            }
            other => format!("static_cast<{}>({val})", cpu_c_ty(other)),
        }
    }

    fn cpu_cond(cond: &crate::dsl::tile_ir::IndexCond, elem_name: &str) -> String {
        use crate::dsl::tile_ir::IndexCond;
        match cond {
            IndexCond::NonNull(buf) => format!("({buf} != nullptr)"),
            IndexCond::Cmp { op, lhs, rhs } => format!(
                "({} {} {})",
                cpu_idx(lhs, elem_name),
                op.as_str(),
                cpu_idx(rhs, elem_name)
            ),
            IndexCond::And(a, b) => {
                format!("({} && {})", cpu_cond(a, elem_name), cpu_cond(b, elem_name))
            }
            IndexCond::Or(a, b) => {
                format!("({} || {})", cpu_cond(a, elem_name), cpu_cond(b, elem_name))
            }
        }
    }

    fn cpu_idx(expr: &IndexExpr, elem_name: &str) -> String {
        match expr {
            IndexExpr::Const(v) => format!("{v}LL"),
            IndexExpr::Param(n) | IndexExpr::LoopVar(n) => format!("static_cast<int64_t>({n})"),
            IndexExpr::GridRows | IndexExpr::GridGroups => "1LL".to_owned(),
            IndexExpr::Row => "static_cast<int64_t>(row)".to_owned(),
            IndexExpr::Group => "static_cast<int64_t>(group)".to_owned(),
            IndexExpr::Elem => format!("static_cast<int64_t>({elem_name})"),
            IndexExpr::LoadInt { buf, index } => {
                format!(
                    "static_cast<int64_t>({buf}[static_cast<size_t>({})])",
                    cpu_idx(index, elem_name)
                )
            }
            IndexExpr::LoadPtrInt {
                ptr,
                encoding,
                index,
            } => format!(
                "static_cast<int64_t>(reinterpret_cast<const {}*>(static_cast<uintptr_t>({}))[static_cast<size_t>({})])",
                cpu_c_ty(*encoding),
                cpu_idx(ptr, elem_name),
                cpu_idx(index, elem_name)
            ),
            IndexExpr::Select {
                cond,
                then_val,
                else_val,
            } => format!(
                "({} ? {} : {})",
                cpu_cond(cond, elem_name),
                cpu_idx(then_val, elem_name),
                cpu_idx(else_val, elem_name)
            ),
            IndexExpr::Add(a, b) => {
                format!("({} + {})", cpu_idx(a, elem_name), cpu_idx(b, elem_name))
            }
            IndexExpr::Sub(a, b) => {
                format!("({} - {})", cpu_idx(a, elem_name), cpu_idx(b, elem_name))
            }
            IndexExpr::Mul(a, b) => {
                format!("({} * {})", cpu_idx(a, elem_name), cpu_idx(b, elem_name))
            }
            IndexExpr::Div(a, b) => {
                format!("({} / {})", cpu_idx(a, elem_name), cpu_idx(b, elem_name))
            }
            IndexExpr::Mod(a, b) => {
                format!("({} % {})", cpu_idx(a, elem_name), cpu_idx(b, elem_name))
            }
        }
    }

    fn cpu_unary(op: TileUnaryOp, x: &str) -> String {
        match op {
            TileUnaryOp::Neg => format!("(-({x}))"),
            TileUnaryOp::Abs => format!("std::fabs({x})"),
            TileUnaryOp::Sqrt => format!("std::sqrt({x})"),
            TileUnaryOp::Rsqrt => format!("(1.0f / std::sqrt({x}))"),
            TileUnaryOp::Exp => format!("std::exp({x})"),
            TileUnaryOp::Sigmoid => format!("(1.0f / (1.0f + std::exp(-({x}))))"),
            TileUnaryOp::Silu => format!("(({x}) / (1.0f + std::exp(-({x}))))"),
            TileUnaryOp::Tanh => format!("std::tanh({x})"),
            TileUnaryOp::GeluTanh => format!(
                "([](float _g) {{ return 0.5f * _g * (1.0f + std::tanh(0.7978845608028654f * (_g + 0.044715f * _g * _g * _g))); }}({x}))"
            ),
            TileUnaryOp::GeluErf => format!(
                "([](float _g) {{ return 0.5f * _g * (1.0f + std::erf(_g * 0.70710678118654752f)); }}({x}))"
            ),
            TileUnaryOp::Log => format!("std::log({x})"),
            TileUnaryOp::Relu2 => {
                format!("([](float _r) {{ float _p = std::max(_r, 0.0f); return _p * _p; }}({x}))")
            }
            TileUnaryOp::Sign => format!(
                "([](float _s) {{ return (_s > 0.0f) ? 1.0f : ((_s < 0.0f) ? -1.0f : 0.0f); }}({x}))"
            ),
            TileUnaryOp::RoundTo(QuantEncoding::Bf16) => {
                format!("bf16_to_f32(f32_to_bf16_bits({x}))")
            }
            TileUnaryOp::RoundTo(QuantEncoding::F16) => {
                format!("f16_to_f32(f32_to_f16_bits({x}))")
            }
            TileUnaryOp::RoundTo(_) => x.to_owned(),
        }
    }

    fn cpu_binary(op: TileBinaryOp, a: &str, b: &str) -> String {
        match op {
            TileBinaryOp::Add => format!("({a} + {b})"),
            TileBinaryOp::Sub => format!("({a} - {b})"),
            TileBinaryOp::Mul => format!("({a} * {b})"),
            TileBinaryOp::Div => format!("({a} / {b})"),
            TileBinaryOp::Max => format!("std::max({a}, {b})"),
            TileBinaryOp::Min => format!("std::min({a}, {b})"),
        }
    }

    fn cpu_expr(
        expr: &TileExpr,
        spec: &crate::dsl::tile_ir::TileProgramSpec,
        kinds: &std::collections::BTreeMap<String, ValueKind>,
        elem_var: &str,
        red_map: &std::collections::BTreeMap<usize, String>,
    ) -> String {
        let _ = red_map;
        match expr {
            TileExpr::LoadTile { buf, base } => {
                let enc = spec
                    .buffer_param(buf)
                    .map_or(QuantEncoding::F32, |(_, e, _, _)| e);
                let idx = format!("({}) + ({elem_var})", cpu_idx(base, elem_var));
                cpu_load(buf, enc, &idx)
            }
            TileExpr::LoadPtrTile {
                ptr,
                encoding,
                base,
            } => {
                let ptr_c = cpu_idx(ptr, elem_var);
                let buf_expr = format!(
                    "reinterpret_cast<const {}*>(static_cast<uintptr_t>({ptr_c}))",
                    cpu_c_ty(*encoding)
                );
                let idx = format!("({}) + ({elem_var})", cpu_idx(base, elem_var));
                cpu_load(&buf_expr, *encoding, &idx)
            }
            TileExpr::LoadScalar { buf, index } => {
                let enc = spec
                    .buffer_param(buf)
                    .map_or(QuantEncoding::F32, |(_, e, _, _)| e);
                let idx = cpu_idx(index, elem_var);
                cpu_load(buf, enc, &idx)
            }
            TileExpr::LoadScalarOpt {
                buf,
                index,
                default,
            } => {
                let enc = spec
                    .buffer_param(buf)
                    .map_or(QuantEncoding::F32, |(_, e, _, _)| e);
                let idx = cpu_idx(index, elem_var);
                let loaded = cpu_load(buf, enc, &idx);
                let def = cpu_expr(default, spec, kinds, elem_var, red_map);
                format!("(({buf} != nullptr) ? ({loaded}) : ({def}))")
            }
            TileExpr::Select {
                cond,
                then_val,
                else_val,
            } => format!(
                "((({}) != 0.0f) ? ({}) : ({}))",
                cpu_expr(cond, spec, kinds, elem_var, red_map),
                cpu_expr(then_val, spec, kinds, elem_var, red_map),
                cpu_expr(else_val, spec, kinds, elem_var, red_map)
            ),
            TileExpr::Param(n) => format!("static_cast<float>({n})"),
            TileExpr::Var(n) => {
                if kinds.get(n).copied() == Some(ValueKind::Tile) {
                    format!("{n}[static_cast<size_t>({elem_var})]")
                } else {
                    n.clone()
                }
            }
            TileExpr::ConstF32(v) => format!("{v:.8e}f"),
            TileExpr::ConstI32(v) => format!("{v}.0f"),
            TileExpr::IndexAsF32(idx) => {
                format!("static_cast<float>({})", cpu_idx(idx, elem_var))
            }
            TileExpr::Unary { op, operand } => {
                cpu_unary(*op, &cpu_expr(operand, spec, kinds, elem_var, red_map))
            }
            TileExpr::Binary { op, lhs, rhs } => cpu_binary(
                *op,
                &cpu_expr(lhs, spec, kinds, elem_var, red_map),
                &cpu_expr(rhs, spec, kinds, elem_var, red_map),
            ),
            TileExpr::Fma { a, b, c } => format!(
                "(({}) * ({}) + ({}))",
                cpu_expr(a, spec, kinds, elem_var, red_map),
                cpu_expr(b, spec, kinds, elem_var, red_map),
                cpu_expr(c, spec, kinds, elem_var, red_map)
            ),
            TileExpr::Reduce { .. }
            | TileExpr::Mean(_)
            | TileExpr::Fwht256(_)
            | TileExpr::Macro { .. } => "0.0f".to_owned(),
        }
    }

    fn extract_cpu_reds(
        expr: &TileExpr,
        out_reds: &mut Vec<(usize, TileReduceKind, bool, TileExpr)>,
        next_id: &mut usize,
    ) -> TileExpr {
        match expr {
            TileExpr::Reduce { kind, expr: inner } => {
                let id = *next_id;
                *next_id += 1;
                out_reds.push((id, *kind, false, (**inner).clone()));
                TileExpr::Var(format!("_red_{id}"))
            }
            TileExpr::Mean(inner) => {
                let id = *next_id;
                *next_id += 1;
                out_reds.push((id, TileReduceKind::Sum, true, (**inner).clone()));
                TileExpr::Var(format!("_red_{id}"))
            }
            TileExpr::Fwht256(inner) => {
                TileExpr::fwht256(extract_cpu_reds(inner, out_reds, next_id))
            }
            TileExpr::Unary { op, operand } => TileExpr::Unary {
                op: *op,
                operand: Box::new(extract_cpu_reds(operand, out_reds, next_id)),
            },
            TileExpr::Binary { op, lhs, rhs } => TileExpr::Binary {
                op: *op,
                lhs: Box::new(extract_cpu_reds(lhs, out_reds, next_id)),
                rhs: Box::new(extract_cpu_reds(rhs, out_reds, next_id)),
            },
            TileExpr::Fma { a, b, c } => TileExpr::Fma {
                a: Box::new(extract_cpu_reds(a, out_reds, next_id)),
                b: Box::new(extract_cpu_reds(b, out_reds, next_id)),
                c: Box::new(extract_cpu_reds(c, out_reds, next_id)),
            },
            other => other.clone(),
        }
    }

    fn emit_cpu_stmts(
        out: &mut String,
        indent: &str,
        stmts: &[TileStmt],
        spec: &crate::dsl::tile_ir::TileProgramSpec,
        kinds: &std::collections::BTreeMap<String, ValueKind>,
        extent_var: &str,
        red_id: &mut usize,
    ) {
        let empty = std::collections::BTreeMap::new();
        for stmt in stmts {
            match stmt {
                TileStmt::Let {
                    name,
                    mutable,
                    expr,
                } => {
                    let mut reds = Vec::new();
                    let rew = extract_cpu_reds(expr, &mut reds, red_id);
                    for (id, kind, is_mean, inner) in reds {
                        // Fast path: `reduce_sum(a * b)` where operands are contiguous f32/u8 tile
                        // reads/locals -> dispatch to AVX2/NEON `simd_dot_f32` or `simd_dot_u8_f32`.
                        let dot_call = if matches!(kind, TileReduceKind::Sum) {
                            if let TileExpr::Binary {
                                op: TileBinaryOp::Mul,
                                lhs,
                                rhs,
                            } = &inner
                            {
                                let tile_typed_ptr =
                                    |e: &TileExpr| -> Option<(QuantEncoding, String)> {
                                        match e {
                                            TileExpr::Var(vn)
                                                if kinds.get(vn).copied()
                                                    == Some(ValueKind::Tile) =>
                                            {
                                                Some((QuantEncoding::F32, vn.clone()))
                                            }
                                            TileExpr::LoadTile { buf, base } => {
                                                let (_, enc, _, _) = spec.buffer_param(buf)?;
                                                if enc == QuantEncoding::F32
                                                    || enc == QuantEncoding::U8
                                                {
                                                    let b = cpu_idx(base, "0");
                                                    Some((
                                                        enc,
                                                        format!(
                                                            "({buf} + static_cast<size_t>({b}))"
                                                        ),
                                                    ))
                                                } else {
                                                    None
                                                }
                                            }
                                            _ => None,
                                        }
                                    };
                                match (tile_typed_ptr(lhs), tile_typed_ptr(rhs)) {
                                    (
                                        Some((QuantEncoding::F32, pa)),
                                        Some((QuantEncoding::F32, pb)),
                                    ) => Some(format!(
                                        "simd_dot_f32({pa}, {pb}, static_cast<int32_t>({extent_var}))"
                                    )),
                                    (
                                        Some((QuantEncoding::U8, pa)),
                                        Some((QuantEncoding::F32, pb)),
                                    )
                                    | (
                                        Some((QuantEncoding::F32, pb)),
                                        Some((QuantEncoding::U8, pa)),
                                    ) => Some(format!(
                                        "simd_dot_u8_f32({pa}, {pb}, static_cast<int32_t>({extent_var}))"
                                    )),
                                    _ => None,
                                }
                            } else {
                                None
                            }
                        } else {
                            None
                        };
                        if let Some(call_c) = dot_call {
                            let _ = writeln!(out, "{indent}const float _acc_{id} = {call_c};");
                        } else {
                            let init = match kind {
                                TileReduceKind::Sum => "0.0f",
                                TileReduceKind::Max => "-3.402823466e+38f",
                                TileReduceKind::Min => "3.402823466e+38f",
                            };
                            let _ = writeln!(out, "{indent}float _acc_{id} = {init};");
                            let _ = writeln!(
                                out,
                                "{indent}for (int64_t _e = 0; _e < {extent_var}; ++_e) {{"
                            );
                            let val_c = cpu_expr(&inner, spec, kinds, "_e", &empty);
                            match kind {
                                TileReduceKind::Sum => {
                                    let _ = writeln!(out, "{indent}    _acc_{id} += ({val_c});");
                                }
                                TileReduceKind::Max => {
                                    let _ = writeln!(
                                        out,
                                        "{indent}    float _v = ({val_c}); if (_v > _acc_{id}) _acc_{id} = _v;"
                                    );
                                }
                                TileReduceKind::Min => {
                                    let _ = writeln!(
                                        out,
                                        "{indent}    float _v = ({val_c}); if (_v < _acc_{id}) _acc_{id} = _v;"
                                    );
                                }
                            }
                            let _ = writeln!(out, "{indent}}}");
                        }
                        if is_mean {
                            let _ = writeln!(
                                out,
                                "{indent}const float _red_{id} = _acc_{id} / static_cast<float>({extent_var});"
                            );
                        } else {
                            let _ = writeln!(out, "{indent}const float _red_{id} = _acc_{id};");
                        }
                    }

                    if kinds.get(name).copied() == Some(ValueKind::Tile) {
                        let _ = writeln!(
                            out,
                            "{indent}alignas(32) float _stk_{name}[512];\n\
                             {indent}float* __restrict__ {name} = _stk_{name};\n\
                             {indent}if (__builtin_expect({extent_var} > 512, 0)) {{\n\
                             {indent}    thread_local std::vector<float> _heap_{name};\n\
                             {indent}    if (_heap_{name}.size() < static_cast<size_t>({extent_var})) _heap_{name}.resize(static_cast<size_t>({extent_var}));\n\
                             {indent}    {name} = _heap_{name}.data();\n\
                             {indent}}}"
                        );
                        let _ = writeln!(
                            out,
                            "{indent}for (int64_t _e = 0; _e < {extent_var}; ++_e) {{"
                        );
                        let rhs_c = cpu_expr(&rew, spec, kinds, "_e", &empty);
                        let _ = writeln!(
                            out,
                            "{indent}    {name}[static_cast<size_t>(_e)] = {rhs_c};"
                        );
                        let _ = writeln!(out, "{indent}}}");
                    } else {
                        let const_q = if *mutable { "" } else { "const " };
                        let rhs_c = cpu_expr(&rew, spec, kinds, "0", &empty);
                        let _ = writeln!(out, "{indent}{const_q}float {name} = {rhs_c};");
                    }
                }
                TileStmt::Assign { name, expr, op } => {
                    if kinds.get(name).copied() == Some(ValueKind::Tile) {
                        let _ = writeln!(
                            out,
                            "{indent}for (int64_t _e = 0; _e < {extent_var}; ++_e) {{"
                        );
                        let rhs_c = cpu_expr(expr, spec, kinds, "_e", &empty);
                        match op {
                            TileStoreOp::Assign => {
                                let _ = writeln!(
                                    out,
                                    "{indent}    {name}[static_cast<size_t>(_e)] = {rhs_c};"
                                );
                            }
                            TileStoreOp::AddAssign => {
                                let _ = writeln!(
                                    out,
                                    "{indent}    {name}[static_cast<size_t>(_e)] += {rhs_c};"
                                );
                            }
                        }
                        let _ = writeln!(out, "{indent}}}");
                    } else {
                        let rhs_c = cpu_expr(expr, spec, kinds, "0", &empty);
                        match op {
                            TileStoreOp::Assign => {
                                let _ = writeln!(out, "{indent}{name} = {rhs_c};");
                            }
                            TileStoreOp::AddAssign => {
                                let _ = writeln!(out, "{indent}{name} += {rhs_c};");
                            }
                        }
                    }
                }
                TileStmt::Store {
                    buf,
                    base,
                    value,
                    op,
                } => {
                    let Some((_, enc, _, _)) = spec.buffer_param(buf) else {
                        continue;
                    };
                    if enc == QuantEncoding::U8 && matches!(op, TileStoreOp::Assign) {
                        // Fast path: direct register-only AVX2 linear combination of u8 tile loads
                        // (`sum_k (scalar_k * load_tile(u8_buf_k, base_k))`), zero stack bounce!
                        fn collect_u8_linear_terms(
                            e: &TileExpr,
                            spec: &crate::dsl::tile_ir::TileProgramSpec,
                            kinds: &std::collections::BTreeMap<String, ValueKind>,
                            out_terms: &mut Vec<(String, String)>,
                        ) -> bool {
                            let empty = std::collections::BTreeMap::new();
                            let is_scalar = |ex: &TileExpr| {
                                matches!(
                                    ex,
                                    TileExpr::Var(n) if kinds.get(n).copied() != Some(ValueKind::Tile)
                                ) || matches!(
                                    ex,
                                    TileExpr::Param(_)
                                        | TileExpr::ConstF32(_)
                                        | TileExpr::ConstI32(_)
                                )
                            };
                            let as_u8_tile_ptr = |ex: &TileExpr| -> Option<String> {
                                if let TileExpr::LoadTile { buf, base } = ex
                                    && spec
                                        .buffer_param(buf)
                                        .is_some_and(|(_, e, _, _)| e == QuantEncoding::U8)
                                {
                                    let b = cpu_idx(base, "0");
                                    return Some(format!("({buf} + static_cast<size_t>({b}))"));
                                }
                                None
                            };
                            match e {
                                TileExpr::Fma { a, b, c } => {
                                    let ok_ab = if is_scalar(a) {
                                        if let Some(ptr) = as_u8_tile_ptr(b) {
                                            out_terms
                                                .push((cpu_expr(a, spec, kinds, "0", &empty), ptr));
                                            true
                                        } else {
                                            false
                                        }
                                    } else if is_scalar(b) {
                                        if let Some(ptr) = as_u8_tile_ptr(a) {
                                            out_terms
                                                .push((cpu_expr(b, spec, kinds, "0", &empty), ptr));
                                            true
                                        } else {
                                            false
                                        }
                                    } else {
                                        false
                                    };
                                    ok_ab && collect_u8_linear_terms(c, spec, kinds, out_terms)
                                }
                                TileExpr::Binary {
                                    op: TileBinaryOp::Add,
                                    lhs,
                                    rhs,
                                } => {
                                    collect_u8_linear_terms(lhs, spec, kinds, out_terms)
                                        && collect_u8_linear_terms(rhs, spec, kinds, out_terms)
                                }
                                TileExpr::Binary {
                                    op: TileBinaryOp::Mul,
                                    lhs,
                                    rhs,
                                } => {
                                    if is_scalar(lhs)
                                        && let Some(ptr) = as_u8_tile_ptr(rhs)
                                    {
                                        out_terms
                                            .push((cpu_expr(lhs, spec, kinds, "0", &empty), ptr));
                                        true
                                    } else if is_scalar(rhs)
                                        && let Some(ptr) = as_u8_tile_ptr(lhs)
                                    {
                                        out_terms
                                            .push((cpu_expr(rhs, spec, kinds, "0", &empty), ptr));
                                        true
                                    } else {
                                        false
                                    }
                                }
                                _ => {
                                    if let Some(ptr) = as_u8_tile_ptr(e) {
                                        out_terms.push(("1.0f".to_owned(), ptr));
                                        true
                                    } else {
                                        false
                                    }
                                }
                            }
                        }

                        let base_c = cpu_idx(base, "0");
                        let rhs_c = cpu_expr(value, spec, kinds, "_e", &empty);
                        let mut lin_terms = Vec::new();
                        if collect_u8_linear_terms(value, spec, kinds, &mut lin_terms)
                            && !lin_terms.is_empty()
                            && lin_terms.len() <= 6
                        {
                            let _ = writeln!(out, "{indent}{{");
                            let _ = writeln!(
                                out,
                                "{indent}    uint8_t* __restrict__ _u8_dst = {buf} + static_cast<size_t>({base_c});"
                            );
                            for (ti, (sc_c, ptr_c)) in lin_terms.iter().enumerate() {
                                let _ = writeln!(
                                    out,
                                    "{indent}    const float _ls_{ti} = ({sc_c});\n\
                                     {indent}    const uint8_t* __restrict__ _lp_{ti} = {ptr_c};"
                                );
                            }
                            let _ = writeln!(
                                out,
                                "{indent}    int64_t _ue = 0;\n\
                                 {indent}#if defined(__AVX2__) && defined(__FMA__)\n\
                                 {indent}    const __m256 _vzero = _mm256_setzero_ps();\n\
                                 {indent}    const __m256 _v255 = _mm256_set1_ps(255.0f);"
                            );
                            for ti in 0..lin_terms.len() {
                                let _ = writeln!(
                                    out,
                                    "{indent}    const __m256 _vw_{ti} = _mm256_set1_ps(_ls_{ti});"
                                );
                            }
                            let _ = writeln!(
                                out,
                                "{indent}    for (; _ue + 16 <= {extent_var}; _ue += 16) {{\n\
                                 {indent}        __m128i _b0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(_lp_0 + _ue));\n\
                                 {indent}        __m256 _a0 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_b0)), _vw_0);\n\
                                 {indent}        __m256 _a1 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(_b0, 8))), _vw_0);"
                            );
                            for ti in 1..lin_terms.len() {
                                let _ = writeln!(
                                    out,
                                    "{indent}        {{\n\
                                     {indent}            __m128i _bt = _mm_loadu_si128(reinterpret_cast<const __m128i*>(_lp_{ti} + _ue));\n\
                                     {indent}            _a0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_bt)), _vw_{ti}, _a0);\n\
                                     {indent}            _a1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(_bt, 8))), _vw_{ti}, _a1);\n\
                                     {indent}        }}"
                                );
                            }
                            let _ = writeln!(
                                out,
                                "{indent}        _a0 = _mm256_min_ps(_mm256_max_ps(_a0, _vzero), _v255);\n\
                                 {indent}        _a1 = _mm256_min_ps(_mm256_max_ps(_a1, _vzero), _v255);\n\
                                 {indent}        __m256i _p16 = _mm256_permute4x64_epi64(_mm256_packus_epi32(_mm256_cvtps_epi32(_a0), _mm256_cvtps_epi32(_a1)), 0xD8);\n\
                                 {indent}        _mm_storeu_si128(reinterpret_cast<__m128i*>(_u8_dst + _ue), _mm_packus_epi16(_mm256_castsi256_si128(_p16), _mm256_extracti128_si256(_p16, 1)));\n\
                                 {indent}    }}\n\
                                 {indent}    for (; _ue + 8 <= {extent_var}; _ue += 8) {{\n\
                                 {indent}        __m256 _a0 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(_lp_0 + _ue)))), _vw_0);"
                            );
                            for ti in 1..lin_terms.len() {
                                let _ = writeln!(
                                    out,
                                    "{indent}        _a0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(_lp_{ti} + _ue)))), _vw_{ti}, _a0);"
                                );
                            }
                            let _ = writeln!(
                                out,
                                "{indent}        _a0 = _mm256_min_ps(_mm256_max_ps(_a0, _vzero), _v255);\n\
                                 {indent}        __m256i _i32 = _mm256_cvtps_epi32(_a0);\n\
                                 {indent}        __m128i _p16 = _mm_packus_epi32(_mm256_castsi256_si128(_i32), _mm256_extracti128_si256(_i32, 1));\n\
                                 {indent}        _mm_storel_epi64(reinterpret_cast<__m128i*>(_u8_dst + _ue), _mm_packus_epi16(_p16, _p16));\n\
                                 {indent}    }}\n\
                                 {indent}#endif\n\
                                 {indent}    for (; _ue < {extent_var}; ++_ue) {{\n\
                                 {indent}        float _q = static_cast<float>(_lp_0[_ue]) * _ls_0;"
                            );
                            for ti in 1..lin_terms.len() {
                                let _ = writeln!(
                                    out,
                                    "{indent}        _q += static_cast<float>(_lp_{ti}[_ue]) * _ls_{ti};"
                                );
                            }
                            let _ = writeln!(
                                out,
                                "{indent}        _q = (_q > 0.0f) ? _q : 0.0f;\n\
                                 {indent}        _q = (_q < 255.0f) ? _q : 255.0f;\n\
                                 {indent}        _u8_dst[_ue] = static_cast<uint8_t>(_q + 0.5f);\n\
                                 {indent}    }}\n\
                                 {indent}}}"
                            );
                        } else {
                            let _ = writeln!(
                                out,
                                "{indent}if (__builtin_expect({extent_var} <= 256, 1)) {{\n\
                                 {indent}    alignas(32) float _u8_tmp[256];\n\
                                 {indent}#if defined(__GNUC__) && !defined(__clang__)\n\
                                 {indent}#pragma GCC ivdep\n\
                                 {indent}#endif\n\
                                 {indent}    for (int64_t _e = 0; _e < {extent_var}; ++_e) {{\n\
                                 {indent}        _u8_tmp[_e] = ({rhs_c});\n\
                                 {indent}    }}\n\
                                 {indent}    uint8_t* __restrict__ _u8_dst = {buf} + static_cast<size_t>({base_c});\n\
                                 {indent}    int64_t _ue = 0;\n\
                                 {indent}    for (; _ue + 16 <= {extent_var}; _ue += 16) store_f32x16_to_u8(_u8_tmp + _ue, _u8_dst + _ue);\n\
                                 {indent}    for (; _ue + 8 <= {extent_var}; _ue += 8) store_f32x8_to_u8(_u8_tmp + _ue, _u8_dst + _ue);\n\
                                 {indent}    for (; _ue < {extent_var}; ++_ue) {{\n\
                                 {indent}        float _q = _u8_tmp[_ue];\n\
                                 {indent}        _q = (_q > 0.0f) ? _q : 0.0f;\n\
                                 {indent}        _q = (_q < 255.0f) ? _q : 255.0f;\n\
                                 {indent}        _u8_dst[_ue] = static_cast<uint8_t>(_q + 0.5f);\n\
                                 {indent}    }}\n\
                                 {indent}}} else {{\n\
                                 {indent}    for (int64_t _e = 0; _e < {extent_var}; ++_e) {{\n\
                                 {indent}        float _q = ({rhs_c});\n\
                                 {indent}        _q = (_q > 0.0f) ? _q : 0.0f;\n\
                                 {indent}        _q = (_q < 255.0f) ? _q : 255.0f;\n\
                                 {indent}        {buf}[static_cast<size_t>(({base_c}) + _e)] = static_cast<uint8_t>(_q + 0.5f);\n\
                                 {indent}    }}\n\
                                 {indent}}}"
                            );
                        }
                    } else {
                        let _ = writeln!(
                            out,
                            "{indent}#if defined(__GNUC__) && !defined(__clang__)\n\
                             {indent}#pragma GCC ivdep\n\
                             {indent}#endif\n\
                             {indent}for (int64_t _e = 0; _e < {extent_var}; ++_e) {{"
                        );
                        let idx_c = format!("({}) + _e", cpu_idx(base, "_e"));
                        let rhs_c = cpu_expr(value, spec, kinds, "_e", &empty);
                        let final_val = match op {
                            TileStoreOp::Assign => rhs_c,
                            TileStoreOp::AddAssign => {
                                format!("({} + {rhs_c})", cpu_load(buf, enc, &idx_c))
                            }
                        };
                        let stored = cpu_store(&final_val, enc);
                        let _ = writeln!(
                            out,
                            "{indent}    {buf}[static_cast<size_t>({idx_c})] = {stored};"
                        );
                        let _ = writeln!(out, "{indent}}}");
                    }
                }
                TileStmt::StoreScalar {
                    buf,
                    index,
                    value,
                    op,
                } => {
                    let Some((_, enc, _, _)) = spec.buffer_param(buf) else {
                        continue;
                    };
                    let mut reds = Vec::new();
                    let rew = extract_cpu_reds(value, &mut reds, red_id);
                    for (id, kind, is_mean, inner) in reds {
                        let init = match kind {
                            TileReduceKind::Sum => "0.0f",
                            TileReduceKind::Max => "-3.402823466e+38f",
                            TileReduceKind::Min => "3.402823466e+38f",
                        };
                        let _ = writeln!(out, "{indent}float _acc_{id} = {init};");
                        let _ = writeln!(
                            out,
                            "{indent}for (int64_t _e = 0; _e < {extent_var}; ++_e) {{"
                        );
                        let val_c = cpu_expr(&inner, spec, kinds, "_e", &empty);
                        match kind {
                            TileReduceKind::Sum => {
                                let _ = writeln!(out, "{indent}    _acc_{id} += ({val_c});");
                            }
                            TileReduceKind::Max => {
                                let _ = writeln!(
                                    out,
                                    "{indent}    float _v = ({val_c}); if (_v > _acc_{id}) _acc_{id} = _v;"
                                );
                            }
                            TileReduceKind::Min => {
                                let _ = writeln!(
                                    out,
                                    "{indent}    float _v = ({val_c}); if (_v < _acc_{id}) _acc_{id} = _v;"
                                );
                            }
                        }
                        let _ = writeln!(out, "{indent}}}");
                        if is_mean {
                            let _ = writeln!(
                                out,
                                "{indent}const float _red_{id} = _acc_{id} / static_cast<float>({extent_var});"
                            );
                        } else {
                            let _ = writeln!(out, "{indent}const float _red_{id} = _acc_{id};");
                        }
                    }
                    let idx_c = cpu_idx(index, "0");
                    let rhs_c = cpu_expr(&rew, spec, kinds, "0", &empty);
                    let final_val = match op {
                        TileStoreOp::Assign => rhs_c,
                        TileStoreOp::AddAssign => {
                            format!("({} + {rhs_c})", cpu_load(buf, enc, &idx_c))
                        }
                    };
                    let stored = cpu_store(&final_val, enc);
                    let _ = writeln!(
                        out,
                        "{indent}{buf}[static_cast<size_t>({idx_c})] = {stored};"
                    );
                }
                TileStmt::LetInt {
                    name,
                    mutable,
                    expr,
                } => {
                    let const_q = if *mutable { "" } else { "const " };
                    let v = cpu_idx(expr, "0");
                    let _ = writeln!(out, "{indent}{const_q}int64_t {name} = {v};");
                }
                TileStmt::AssignInt { name, expr } => {
                    let v = cpu_idx(expr, "0");
                    let _ = writeln!(out, "{indent}{name} = {v};");
                }
                TileStmt::StoreInt { buf, index, value } => {
                    let Some((_, enc, _, _)) = spec.buffer_param(buf) else {
                        continue;
                    };
                    let idx_c = cpu_idx(index, "0");
                    let val_c = cpu_idx(value, "0");
                    let _ = writeln!(
                        out,
                        "{indent}{buf}[static_cast<size_t>({idx_c})] = static_cast<{}>({val_c});",
                        cpu_c_ty(enc)
                    );
                }
                TileStmt::StorePtrInt {
                    ptr,
                    encoding,
                    index,
                    value,
                } => {
                    let ptr_c = cpu_idx(ptr, "0");
                    let idx_c = cpu_idx(index, "0");
                    let val_c = cpu_idx(value, "0");
                    let c_ty = cpu_c_ty(*encoding);
                    let _ = writeln!(
                        out,
                        "{indent}reinterpret_cast<{c_ty}*>(static_cast<uintptr_t>({ptr_c}))[static_cast<size_t>({idx_c})] = static_cast<{c_ty}>({val_c});"
                    );
                }
                TileStmt::StorePtrTile {
                    ptr,
                    encoding,
                    base,
                    value,
                    op,
                } => {
                    let ptr_c = cpu_idx(ptr, "0");
                    let buf_expr = format!(
                        "reinterpret_cast<{}*>(static_cast<uintptr_t>({ptr_c}))",
                        cpu_c_ty(*encoding)
                    );
                    let _ = writeln!(
                        out,
                        "{indent}#if defined(__GNUC__) && !defined(__clang__)\n\
                         {indent}#pragma GCC ivdep\n\
                         {indent}#endif\n\
                         {indent}for (int64_t _e = 0; _e < {extent_var}; ++_e) {{"
                    );
                    let idx_c = format!("({}) + _e", cpu_idx(base, "_e"));
                    let rhs_c = cpu_expr(value, spec, kinds, "_e", &empty);
                    let final_val = match op {
                        TileStoreOp::Assign => rhs_c,
                        TileStoreOp::AddAssign => {
                            format!("({} + {rhs_c})", cpu_load(&buf_expr, *encoding, &idx_c))
                        }
                    };
                    let stored = cpu_store(&final_val, *encoding);
                    let _ = writeln!(
                        out,
                        "{indent}    {buf_expr}[static_cast<size_t>({idx_c})] = {stored};"
                    );
                    let _ = writeln!(out, "{indent}}}");
                }
                TileStmt::If {
                    cond,
                    then_body,
                    else_body,
                } => {
                    let c = cpu_cond(cond, "0");
                    let _ = writeln!(out, "{indent}if ({c}) {{");
                    emit_cpu_stmts(
                        out,
                        &format!("{indent}    "),
                        then_body,
                        spec,
                        kinds,
                        extent_var,
                        red_id,
                    );
                    if !else_body.is_empty() {
                        let _ = writeln!(out, "{indent}}} else {{");
                        emit_cpu_stmts(
                            out,
                            &format!("{indent}    "),
                            else_body,
                            spec,
                            kinds,
                            extent_var,
                            red_id,
                        );
                    }
                    let _ = writeln!(out, "{indent}}}");
                }
                TileStmt::Once { body } => {
                    emit_cpu_stmts(out, indent, body, spec, kinds, extent_var, red_id);
                }
                TileStmt::ForUnroll {
                    var,
                    start,
                    bound,
                    body,
                } => {
                    struct Dot4LoopMatch {
                        x_enc: QuantEncoding,
                        x_buf: String,
                        xb_c: String,
                        xs_c: String,
                        w_buf: String,
                        wb_c: String,
                        dst_buf: String,
                        db_c: String,
                        scale_opt: Option<String>,
                        bias_c: String,
                    }
                    let s_c = start
                        .as_ref()
                        .map_or_else(|| "0".to_owned(), |s| cpu_idx(s, "0"));
                    let b_c = cpu_idx(bound, "0");

                    // Fast path: 4-pixel-unrolled SIMD dot loop (`let dot = reduce_sum(load_tile(x, xb + var * xs) * load_tile(w, wb)); store_scalar(dst, db + var, fma(dot, sc, bv) | bv + dot);`).
                    let dot4_match = (|| -> Option<Dot4LoopMatch> {
                        if body.len() != 2 {
                            return None;
                        }
                        let TileStmt::Let {
                            name: dot_name,
                            mutable: false,
                            expr:
                                TileExpr::Reduce {
                                    kind: TileReduceKind::Sum,
                                    expr: mul_expr,
                                },
                        } = &body[0]
                        else {
                            return None;
                        };
                        let TileExpr::Binary {
                            op: TileBinaryOp::Mul,
                            lhs,
                            rhs,
                        } = mul_expr.as_ref()
                        else {
                            return None;
                        };
                        let TileExpr::LoadTile {
                            buf: x_buf,
                            base: x_base_idx,
                        } = lhs.as_ref()
                        else {
                            return None;
                        };
                        let TileExpr::LoadTile {
                            buf: w_buf,
                            base: w_base_idx,
                        } = rhs.as_ref()
                        else {
                            return None;
                        };
                        let (_, x_enc, _, _) = spec.buffer_param(x_buf)?;
                        let (_, w_enc, _, _) = spec.buffer_param(w_buf)?;
                        if w_enc != QuantEncoding::F32
                            || (x_enc != QuantEncoding::U8 && x_enc != QuantEncoding::F32)
                        {
                            return None;
                        }
                        let idx_mentions = |ix: &IndexExpr, v: &str| -> bool {
                            fn has_v(ix: &IndexExpr, v: &str) -> bool {
                                match ix {
                                    IndexExpr::LoopVar(n) | IndexExpr::Param(n) => n == v,
                                    IndexExpr::Add(a, b)
                                    | IndexExpr::Sub(a, b)
                                    | IndexExpr::Mul(a, b)
                                    | IndexExpr::Div(a, b)
                                    | IndexExpr::Mod(a, b) => has_v(a, v) || has_v(b, v),
                                    IndexExpr::LoadInt { index, .. }
                                    | IndexExpr::LoadPtrInt { index, .. } => has_v(index, v),
                                    IndexExpr::Select {
                                        then_val, else_val, ..
                                    } => has_v(then_val, v) || has_v(else_val, v),
                                    _ => false,
                                }
                            }
                            has_v(ix, v)
                        };
                        if idx_mentions(w_base_idx, var) {
                            return None;
                        }
                        // Match `x_base + var * x_stride`
                        let IndexExpr::Add(xb_e, xmul_e) = x_base_idx else {
                            return None;
                        };
                        let IndexExpr::Mul(xm_l, xm_r) = xmul_e.as_ref() else {
                            return None;
                        };
                        let x_stride_e = if matches!(xm_l.as_ref(), IndexExpr::LoopVar(n) if n == var)
                        {
                            xm_r.as_ref()
                        } else if matches!(xm_r.as_ref(), IndexExpr::LoopVar(n) if n == var) {
                            xm_l.as_ref()
                        } else {
                            return None;
                        };
                        if idx_mentions(xb_e, var) || idx_mentions(x_stride_e, var) {
                            return None;
                        }
                        let TileStmt::StoreScalar {
                            buf: dst_buf,
                            index: dst_idx,
                            value: st_val,
                            op: TileStoreOp::Assign,
                        } = &body[1]
                        else {
                            return None;
                        };
                        let (_, dst_enc, _, _) = spec.buffer_param(dst_buf)?;
                        if dst_enc != QuantEncoding::F32 {
                            return None;
                        }
                        let IndexExpr::Add(dst_base_e, dst_var_e) = dst_idx else {
                            return None;
                        };
                        if !matches!(dst_var_e.as_ref(), IndexExpr::LoopVar(n) if n == var)
                            || idx_mentions(dst_base_e, var)
                        {
                            return None;
                        }
                        let (scale_opt, bias_c) = match st_val {
                            TileExpr::Fma { a, b, c } if matches!(a.as_ref(), TileExpr::Var(n) if n == dot_name) => {
                                (
                                    Some(cpu_expr(b, spec, kinds, "0", &empty)),
                                    cpu_expr(c, spec, kinds, "0", &empty),
                                )
                            }
                            TileExpr::Fma { a, b, c } if matches!(b.as_ref(), TileExpr::Var(n) if n == dot_name) => {
                                (
                                    Some(cpu_expr(a, spec, kinds, "0", &empty)),
                                    cpu_expr(c, spec, kinds, "0", &empty),
                                )
                            }
                            TileExpr::Binary {
                                op: TileBinaryOp::Add,
                                lhs: al,
                                rhs: ar,
                            } if matches!(ar.as_ref(), TileExpr::Var(n) if n == dot_name) => {
                                (None, cpu_expr(al, spec, kinds, "0", &empty))
                            }
                            TileExpr::Binary {
                                op: TileBinaryOp::Add,
                                lhs: al,
                                rhs: ar,
                            } if matches!(al.as_ref(), TileExpr::Var(n) if n == dot_name) => {
                                (None, cpu_expr(ar, spec, kinds, "0", &empty))
                            }
                            _ => return None,
                        };
                        Some(Dot4LoopMatch {
                            x_enc,
                            x_buf: x_buf.clone(),
                            xb_c: cpu_idx(xb_e, "0"),
                            xs_c: cpu_idx(x_stride_e, "0"),
                            w_buf: w_buf.clone(),
                            wb_c: cpu_idx(w_base_idx, "0"),
                            dst_buf: dst_buf.clone(),
                            db_c: cpu_idx(dst_base_e, "0"),
                            scale_opt,
                            bias_c,
                        })
                    })();

                    if let Some(Dot4LoopMatch {
                        x_enc,
                        x_buf,
                        xb_c,
                        xs_c,
                        w_buf,
                        wb_c,
                        dst_buf,
                        db_c,
                        scale_opt,
                        bias_c,
                    }) = dot4_match
                    {
                        let (fn4, fn1, x_cty) = if x_enc == QuantEncoding::U8 {
                            ("simd_dot4_u8_f32", "simd_dot_u8_f32", "uint8_t")
                        } else {
                            ("simd_dot4_f32", "simd_dot_f32", "float")
                        };
                        let sc_expr = scale_opt.as_deref().unwrap_or("1.0f");
                        let _ = writeln!(
                            out,
                            "{indent}{{\n\
                             {indent}    const {x_cty}* __restrict__ _d4_x = {x_buf} + static_cast<size_t>({xb_c});\n\
                             {indent}    const size_t _d4_xs = static_cast<size_t>({xs_c});\n\
                             {indent}    const float* __restrict__ _d4_w = {w_buf} + static_cast<size_t>({wb_c});\n\
                             {indent}    float* __restrict__ _d4_dst = {dst_buf} + static_cast<size_t>({db_c});\n\
                             {indent}    const float _d4_sc = ({sc_expr});\n\
                             {indent}    const float _d4_bv = ({bias_c});\n\
                             {indent}    const int32_t _d4_n = static_cast<int32_t>({extent_var});\n\
                             {indent}    int64_t {var} = {s_c};\n\
                             {indent}    const int64_t _d4_end = {b_c};\n\
                             {indent}    for (; {var} + 4 <= _d4_end; {var} += 4) {{\n\
                             {indent}        float _d4_o[4];\n\
                             {indent}        {fn4}(\n\
                             {indent}            _d4_x + static_cast<size_t>({var} + 0) * _d4_xs,\n\
                             {indent}            _d4_x + static_cast<size_t>({var} + 1) * _d4_xs,\n\
                             {indent}            _d4_x + static_cast<size_t>({var} + 2) * _d4_xs,\n\
                             {indent}            _d4_x + static_cast<size_t>({var} + 3) * _d4_xs,\n\
                             {indent}            _d4_w, _d4_n, _d4_o\n\
                             {indent}        );\n\
                             {indent}        _d4_dst[{var} + 0] = _d4_o[0] * _d4_sc + _d4_bv;\n\
                             {indent}        _d4_dst[{var} + 1] = _d4_o[1] * _d4_sc + _d4_bv;\n\
                             {indent}        _d4_dst[{var} + 2] = _d4_o[2] * _d4_sc + _d4_bv;\n\
                             {indent}        _d4_dst[{var} + 3] = _d4_o[3] * _d4_sc + _d4_bv;\n\
                             {indent}    }}\n\
                             {indent}    for (; {var} < _d4_end; ++{var}) {{\n\
                             {indent}        _d4_dst[{var}] = {fn1}(_d4_x + static_cast<size_t>({var}) * _d4_xs, _d4_w, _d4_n) * _d4_sc + _d4_bv;\n\
                             {indent}    }}\n\
                             {indent}}}"
                        );
                    } else {
                        let _ = writeln!(
                            out,
                            "{indent}for (int64_t {var} = {s_c}; {var} < {b_c}; ++{var}) {{"
                        );
                        emit_cpu_stmts(
                            out,
                            &format!("{indent}    "),
                            body,
                            spec,
                            kinds,
                            extent_var,
                            red_id,
                        );
                        let _ = writeln!(out, "{indent}}}");
                    }
                }
            }
        }
    }

    let lowered = spec.lowered_form();
    let spec = &lowered;
    let kinds = spec.infer_value_kinds();
    let mut sig_params = Vec::with_capacity(spec.params.len());
    let mut lambda_binds = String::new();
    for p in &spec.params {
        match p {
            TileParam::Buffer {
                name,
                encoding,
                read_only,
                ..
            } => {
                let c_ty = cpu_c_ty(*encoding);
                let const_q = if *read_only { "const " } else { "" };
                sig_params.push(format!("{const_q}{c_ty}* __restrict__ _p_{name}"));
                let _ = writeln!(
                    lambda_binds,
                    "        {const_q}{c_ty}* __restrict__ {name} = _p_{name};"
                );
            }
            TileParam::Scalar { name, encoding } => {
                sig_params.push(format!("{} {name}", cpu_c_ty(*encoding)));
            }
        }
    }
    let _ = writeln!(
        out,
        "\nextern \"C\" void {sym}(\n    {}\n) {{",
        sig_params.join(",\n    ")
    );
    let mut red_id = 0usize;
    match &spec.domain {
        TileDomain::RowParallel { rows, width } | TileDomain::WarpRowParallel { rows, width } => {
            let rows_c = cpu_idx(rows, "0");
            let width_c = cpu_idx(width, "0");
            let _ = writeln!(out, "    const int64_t _rows = {rows_c};");
            let _ = writeln!(out, "    const int64_t _width = {width_c};");
            let _ = writeln!(
                out,
                "    auto _run_rows = [=](int32_t _rb, int32_t _re) {{\n\
{lambda_binds}\
                      for (int64_t row = _rb; row < _re; ++row) {{"
            );
            emit_cpu_stmts(
                out,
                "            ",
                &spec.stmts,
                spec,
                &kinds,
                "_width",
                &mut red_id,
            );
            let _ = writeln!(
                out,
                "        }}\n\
                     }};\n\
                     if (tl_row_slice.row_lo >= 0) {{\n\
                         const int32_t _lo = tl_row_slice.row_lo;\n\
                         const int32_t _hi = std::min(tl_row_slice.row_hi, static_cast<int32_t>(_rows));\n\
                         if (_hi > _lo) _run_rows(_lo, _hi);\n\
                     }} else if ((tl_active_graph_ctx != nullptr && _rows > 0 && _rows <= 2147483647LL) || (_rows >= 4 && _rows * _width >= 16384LL && _rows <= 2147483647LL)) {{\n\
                         const int32_t _n = static_cast<int32_t>(_rows);\n\
                         const int32_t _p_chunk = (_n >= 64) ? 4 : ((_n >= 32) ? 2 : 1);\n\
                         const bool _use_e = (_rows * _width >= 262144LL);\n\
                         get_kernel_hybrid_pool().parallel_for(_n, _p_chunk, std::min(_n / 3, 12), _use_e, _run_rows);\n\
                     }} else if (_rows > 0) {{\n\
                         _run_rows(0, static_cast<int32_t>(_rows));\n\
                     }}"
            );
        }
        TileDomain::GroupRowParallel {
            rows,
            groups,
            group_width,
        } => {
            let rows_c = cpu_idx(rows, "0");
            let groups_c = cpu_idx(groups, "0");
            let width_c = cpu_idx(group_width, "0");
            let _ = writeln!(out, "    const int64_t _rows = {rows_c};");
            let _ = writeln!(out, "    const int64_t _groups = {groups_c};");
            let _ = writeln!(out, "    const int64_t _width = {width_c};");
            let _ = writeln!(
                out,
                "    auto _run_rows = [=](int32_t _rb, int32_t _re) {{\n\
{lambda_binds}\
                      for (int64_t row = _rb; row < _re; ++row) {{\n\
                          for (int64_t group = 0; group < _groups; ++group) {{"
            );
            emit_cpu_stmts(
                out,
                "                ",
                &spec.stmts,
                spec,
                &kinds,
                "_width",
                &mut red_id,
            );
            let _ = writeln!(
                out,
                "            }}\n\
                         }}\n\
                     }};\n\
                     if ((tl_active_graph_ctx != nullptr && _rows > 0 && _rows <= 2147483647LL) || (_rows >= 4 && _rows * _groups * _width >= 16384LL && _rows <= 2147483647LL)) {{\n\
                         const int32_t _n = static_cast<int32_t>(_rows);\n\
                         const int32_t _p_chunk = (_n >= 64) ? 4 : ((_n >= 32) ? 2 : 1);\n\
                         const bool _use_e = (_rows * _groups * _width >= 262144LL);\n\
                         get_kernel_hybrid_pool().parallel_for(_n, _p_chunk, std::min(_n / 3, 12), _use_e, _run_rows);\n\
                     }} else if (_rows > 0) {{\n\
                         _run_rows(0, static_cast<int32_t>(_rows));\n\
                     }}"
            );
        }
        TileDomain::ElementParallel { count } => {
            let count_c = cpu_idx(count, "0");
            let _ = writeln!(out, "{lambda_binds}");
            let _ = writeln!(out, "    const int64_t _count = {count_c};");
            emit_cpu_stmts(
                out,
                "    ",
                &spec.stmts,
                spec,
                &kinds,
                "_count",
                &mut red_id,
            );
        }
    }
    let _ = writeln!(out, "}}");
    spec.default_grid(program.schedule.block_threads.max(32))
}

#[expect(
    clippy::too_many_lines,
    reason = "C++20 CPU reference lowering for composable ContractSpec across all geometries and formats."
)]
fn emit_contract_cpu(
    out: &mut String,
    sym: &str,
    spec: &crate::dsl::contract_ir::ContractSpec,
    program: &KernelProgram,
    arch: TargetArch,
) -> [u32; 3] {
    use crate::dsl::{contract_ir::ContractGeometry, tile_ir::TileParam};
    use std::collections::BTreeMap;

    let full = spec.full_cuda_params();
    let is_conv2d_contract = matches!(spec.geometry, ContractGeometry::Conv2d { .. });
    let mut sig = Vec::with_capacity(full.len());
    let mut buf_encs: BTreeMap<&str, QuantEncoding> = BTreeMap::new();
    let mut conv_epilogue_binds = String::new();
    for p in &full {
        match p {
            TileParam::Buffer {
                name,
                encoding,
                read_only,
                ..
            } => {
                buf_encs.insert(name.as_str(), *encoding);
                let cq = if *read_only { "const " } else { "" };
                let is_ep = is_conv2d_contract && !matches!(name.as_str(), "x" | "w" | "out");
                if is_ep {
                    sig.push(format!(
                        "{cq}{}* __restrict__ _arg_{name}",
                        encoding.cpp_storage_type()
                    ));
                    let _ = writeln!(
                        conv_epilogue_binds,
                        "        {cq}{}* __restrict__ {name} = _arg_{name};",
                        encoding.cpp_storage_type()
                    );
                } else {
                    sig.push(format!(
                        "{cq}{}* __restrict__ {name}",
                        encoding.cpp_storage_type()
                    ));
                }
            }
            TileParam::Scalar { name, encoding } => {
                let ty = match encoding {
                    QuantEncoding::I32 => "int",
                    other => other.cpp_storage_type(),
                };
                if is_conv2d_contract {
                    sig.push(format!("{ty} _arg_{name}"));
                    let _ = writeln!(
                        conv_epilogue_binds,
                        "        const {ty} {name} = _arg_{name};"
                    );
                } else {
                    sig.push(format!("{ty} {name}"));
                }
            }
        }
    }

    let _ = writeln!(
        out,
        "\n// Composable Contract IR CPU reference ({})\nextern \"C\" void {sym}(\n    {}\n) {{",
        spec.geometry.keyword(),
        sig.join(",\n    ")
    );
    let cpu_load_w = |w_buf: &str,
                      s_buf: Option<&str>,
                      row_expr: &str,
                      k_expr: &str,
                      k_len: &str|
     -> String {
        match spec.weight_enc {
            QuantEncoding::Nvfp4 => {
                let sb = s_buf.unwrap_or("nullptr");
                format!(
                    "(siphon_cpu::e2m1_decode(({w_buf}[({row_expr}) * (static_cast<size_t>({k_len}) >> 1) + (({k_expr}) >> 1)] >> ((({k_expr}) & 1) * 4)) & 0xfu) * siphon_cpu::e4m3_to_f32({sb}[({row_expr}) * (static_cast<size_t>({k_len}) >> 4) + (({k_expr}) >> 4)]))"
                )
            }
            QuantEncoding::Fp8E4m3 => {
                format!(
                    "siphon_cpu::e4m3_to_f32({w_buf}[({row_expr}) * static_cast<size_t>({k_len}) + ({k_expr})])"
                )
            }
            QuantEncoding::Mxfp8 => {
                let sb = s_buf.unwrap_or("nullptr");
                format!(
                    "(siphon_cpu::e4m3_to_f32({w_buf}[({row_expr}) * static_cast<size_t>({k_len}) + ({k_expr})]) * siphon_cpu::ue8m0_to_f32({sb}[({row_expr}) * (static_cast<size_t>({k_len}) >> 5) + (({k_expr}) >> 5)]))"
                )
            }
            QuantEncoding::Bf16 => {
                format!(
                    "siphon_cpu::bf16_to_f32({w_buf}[({row_expr}) * static_cast<size_t>({k_len}) + ({k_expr})])"
                )
            }
            QuantEncoding::F16 => {
                format!(
                    "siphon_cpu::f16_to_f32({w_buf}[({row_expr}) * static_cast<size_t>({k_len}) + ({k_expr})])"
                )
            }
            _ => {
                format!(
                    "static_cast<float>({w_buf}[({row_expr}) * static_cast<size_t>({k_len}) + ({k_expr})])"
                )
            }
        }
    };
    let cpu_load_act = |buf: &str, idx: &str| -> String {
        match spec.act_enc {
            QuantEncoding::Bf16 => format!("siphon_cpu::bf16_to_f32({buf}[{idx}])"),
            QuantEncoding::F16 => format!("siphon_cpu::f16_to_f32({buf}[{idx}])"),
            QuantEncoding::Fp8E4m3 | QuantEncoding::Mxfp8 => {
                format!("siphon_cpu::e4m3_to_f32({buf}[{idx}])")
            }
            _ => format!("static_cast<float>({buf}[{idx}])"),
        }
    };
    let cpu_store_out = |val: &str| -> String {
        match spec.out_enc {
            QuantEncoding::Bf16 => format!("siphon_cpu::f32_to_bf16({val})"),
            QuantEncoding::F16 => format!("siphon_cpu::f32_to_f16({val})"),
            QuantEncoding::F32 => val.to_owned(),
            QuantEncoding::U8 => {
                format!(
                    "([](float _q) noexcept -> uint8_t {{ _q = (_q > 0.0f) ? _q : 0.0f; _q = (_q < 255.0f) ? _q : 255.0f; return static_cast<uint8_t>(_q + 0.5f); }}({val}))"
                )
            }
            other => format!("static_cast<{}>({val})", other.cpp_storage_type()),
        }
    };

    let has_outer = spec
        .weight_codec()
        .is_some_and(crate::dsl::codec::FormatCodec::has_outer_scale);
    let has_scales = spec
        .weight_codec()
        .is_some_and(crate::dsl::codec::FormatCodec::has_block_scales);

    match spec.geometry {
        ContractGeometry::DenseGemv { .. } => {
            let wv = cpu_load_w(
                "w",
                has_scales.then_some("w_scales"),
                "static_cast<size_t>(row)",
                "static_cast<size_t>(k)",
                "K",
            );
            let xv = cpu_load_act("x", "static_cast<size_t>(k)");
            let mut acc_map = BTreeMap::new();
            acc_map.insert("acc", "acc");
            if has_outer {
                acc_map.insert("outer_scale", "outer_val");
            }
            let epi = spec.epilogue.as_ref().map_or_else(
                || {
                    if has_outer {
                        "(acc * outer_val)".to_owned()
                    } else {
                        "acc".to_owned()
                    }
                },
                |e| emit_cpu_contract_expr(e, &acc_map, &buf_encs, "row", "0", "0"),
            );
            let st = cpu_store_out(&epi);
            let _ = writeln!(
                out,
                "    (void)pdl_active;\n\
                     auto _run_rows = [&](int32_t _rb, int32_t _re) {{\n\
                         for (int row = _rb; row < _re; ++row) {{\n\
                             float acc = 0.0f;\n\
                             for (int k = 0; k < K; ++k) {{ acc += {wv} * {xv}; }}"
            );
            if has_outer {
                let _ = writeln!(
                    out,
                    "            const float outer_val = w_outer ? w_outer[row] : 1.0f;"
                );
            }
            let _ = writeln!(
                out,
                "            out[row] = {st};\n\
                         }}\n\
                     }};\n\
                     const int64_t _macs = static_cast<int64_t>(M) * static_cast<int64_t>(K);\n\
                     if (_macs >= 32768LL && M >= 8) {{\n\
                         get_kernel_hybrid_pool().parallel_for(M, 4, std::min(M / 3, 16), _macs >= 262144LL, _run_rows);\n\
                     }} else {{\n\
                         _run_rows(0, M);\n\
                     }}"
            );
        }
        ContractGeometry::GroupedMoeGateUp { .. } => {
            let gw = cpu_load_w(
                "gate_w",
                has_scales.then_some("gate_s"),
                "row_idx",
                "static_cast<size_t>(k)",
                "hidden",
            );
            let uw = cpu_load_w(
                "up_w",
                has_scales.then_some("up_s"),
                "row_idx",
                "static_cast<size_t>(k)",
                "hidden",
            );
            let xv = cpu_load_act("x", "static_cast<size_t>(k)");
            let mut acc_map = BTreeMap::new();
            acc_map.insert("gate", "g_acc");
            acc_map.insert("up", "u_acc");
            let epi = spec.epilogue.as_ref().map_or_else(
                || "(siphon_cpu::silu(g_acc) * u_acc)".to_owned(),
                |e| emit_cpu_contract_expr(e, &acc_map, &buf_encs, "n", "slot", "0"),
            );
            let st = cpu_store_out(&epi);
            let _ = writeln!(
                out,
                "    for (int slot = 0; slot < top_k; ++slot) {{\n\
                         const int e = topk_ids[slot];\n\
                         for (int n = 0; n < inter; ++n) {{\n\
                             const size_t row_idx = static_cast<size_t>(e) * static_cast<size_t>(inter) + static_cast<size_t>(n);\n\
                             float g_acc = 0.0f, u_acc = 0.0f;\n\
                             for (int k = 0; k < hidden; ++k) {{\n\
                                 const float xv = {xv};\n\
                                 g_acc += {gw} * xv;\n\
                                 u_acc += {uw} * xv;\n\
                             }}"
            );
            if has_outer {
                let _ = writeln!(out, "            g_acc *= gate_s2[e]; u_acc *= up_s2[e];");
            }
            let _ = writeln!(
                out,
                "            mid[static_cast<size_t>(slot) * static_cast<size_t>(inter) + static_cast<size_t>(n)] = {st};\n\
                         }}\n\
                     }}"
            );
        }
        ContractGeometry::GroupedMoeDownCombine { .. } => {
            let dw = cpu_load_w(
                "down_w",
                has_scales.then_some("down_s"),
                "row_idx",
                "static_cast<size_t>(k)",
                "inter",
            );
            let mv = cpu_load_act(
                "mid",
                "static_cast<size_t>(slot) * static_cast<size_t>(inter) + static_cast<size_t>(k)",
            );
            let mut acc_map = BTreeMap::new();
            acc_map.insert("routed", "routed");
            let epi = spec.epilogue.as_ref().map_or_else(
                || "routed".to_owned(),
                |e| emit_cpu_contract_expr(e, &acc_map, &buf_encs, "d", "0", "0"),
            );
            let st = cpu_store_out(&epi);
            let round_exp = match spec.round_expert {
                Some(QuantEncoding::Bf16) => {
                    "siphon_cpu::bf16_to_f32(siphon_cpu::f32_to_bf16(acc))"
                }
                Some(QuantEncoding::F16) => "siphon_cpu::f16_to_f32(siphon_cpu::f32_to_f16(acc))",
                _ => "acc",
            };
            let _ = writeln!(
                out,
                "    for (int d = 0; d < hidden; ++d) {{\n\
                         float routed = 0.0f;\n\
                         for (int slot = 0; slot < top_k; ++slot) {{\n\
                             const int e = topk_ids[slot];\n\
                             const size_t row_idx = static_cast<size_t>(e) * static_cast<size_t>(hidden) + static_cast<size_t>(d);\n\
                             float acc = 0.0f;\n\
                             for (int k = 0; k < inter; ++k) {{ acc += {dw} * {mv}; }}"
            );
            if has_outer {
                let _ = writeln!(out, "            acc *= down_s2[e];");
            }
            let _ = writeln!(
                out,
                "            routed += ({round_exp}) * topk_weights[slot];\n\
                         }}\n\
                         out[d] = {st};\n\
                     }}"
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
            let bv = cpu_load_w(
                "b",
                has_scales.then_some("b_scales"),
                "static_cast<size_t>(col)",
                "static_cast<size_t>(k)",
                "K",
            );
            let av = cpu_load_act(
                "a",
                "static_cast<size_t>(row) * static_cast<size_t>(K) + static_cast<size_t>(k)",
            );
            let mut acc_map = BTreeMap::new();
            acc_map.insert("acc", "acc");
            if has_outer {
                acc_map.insert("outer_scale", "outer_val");
            }
            let epi = spec.epilogue.as_ref().map_or_else(
                || {
                    if has_outer {
                        "(acc * outer_val)".to_owned()
                    } else {
                        "acc".to_owned()
                    }
                },
                |e| emit_cpu_contract_expr(e, &acc_map, &buf_encs, "row", "0", "col"),
            );
            let st = cpu_store_out(&epi);
            let _ = writeln!(
                out,
                "    (void)pdl_active;\n\
                     for (int row = 0; row < M; ++row) {{\n\
                         for (int col = 0; col < N; ++col) {{\n\
                             float acc = 0.0f;\n\
                             for (int k = 0; k < K; ++k) {{ acc += {av} * {bv}; }}"
            );
            if has_outer {
                let _ = writeln!(
                    out,
                    "            const float outer_val = b_outer ? b_outer[col] : 1.0f;"
                );
            }
            let _ = writeln!(
                out,
                "            c[static_cast<size_t>(row) * static_cast<size_t>(N) + static_cast<size_t>(col)] = {st};\n\
                         }}\n\
                     }}"
            );
        }
        ContractGeometry::Conv2d {
            kernel_h,
            kernel_w,
            stride,
            pad,
            packed_weights,
            ..
        } => {
            let mut acc_map = BTreeMap::new();
            acc_map.insert("acc", "acc");
            let epi = spec.epilogue.as_ref().map_or_else(
                || "acc".to_owned(),
                |e| emit_cpu_contract_expr(e, &acc_map, &buf_encs, "row", "0", "col"),
            );
            let st = cpu_store_out(&epi);
            let mma = resolve_cpu_mma(arch, program.schedule.mma, spec.act_enc, spec.weight_enc);
            let shape = cpu_mma_shape(mma);
            let use_vnni = shape.is_vnni
                && matches!(spec.act_enc, QuantEncoding::U8 | QuantEncoding::Int8)
                && spec.weight_enc == QuantEncoding::Int8;
            let is_pointwise = kernel_h == 1 && kernel_w == 1 && stride == 1 && pad == 0;

            let _ = writeln!(
                out,
                "    // Conv2d ({kernel_h}x{kernel_w} s={stride} p={pad} packed={packed_weights}) | CpuMma={mma:?} + KernelHybridPool\n\
                     const int in_h = _arg_in_h;\n\
                     const int in_w = _arg_in_w;\n\
                     const int in_ch = _arg_in_ch;\n\
                     const int out_ch = _arg_out_ch;\n\
                     const int out_h = _arg_out_h;\n\
                     const int out_w = _arg_out_w;\n\
                     constexpr int kKh = {kernel_h};\n\
                     constexpr int kKw = {kernel_w};\n\
                     constexpr int kStride = {stride};\n\
                     constexpr int kPad = {pad};\n\
                     if (in_h <= 0 || in_w <= 0 || in_ch <= 0 || out_ch <= 0 || out_h <= 0 || out_w <= 0) return;\n\
                     const int M = out_h * out_w;\n\
                     const int K = kKh * kKw * in_ch;"
            );

            if use_vnni {
                let is_signed_a = spec.act_enc == QuantEncoding::Int8;
                let is_8x12 = mma == MmaInst::CpuAvx2Vnni8x12;
                let pack_b_stride = if is_8x12 { 32 } else { 64 };
                let micro_call = if is_8x12 {
                    "gemm_micro_vnni_12x8(a_strip, k_pad, bp_nb, k_pad, rm, c_tile, 32);"
                } else {
                    "gemm_micro_vnni_6x16(a_strip, k_pad, bp_nb, k_pad, rm, c_tile);"
                };
                let hoisted_u8 = if spec.out_enc == QuantEncoding::U8 {
                    match_hoisted_u8_affine_epilogue(spec.epilogue.as_ref(), &buf_encs)
                } else {
                    None
                };
                let avx2_lo = if hoisted_u8.is_some() {
                    None
                } else {
                    emit_cpu_contract_expr_avx2(
                        spec.epilogue.as_ref(),
                        &buf_encs,
                        "ct",
                        "row",
                        0,
                        spec.out_enc == QuantEncoding::U8,
                    )
                };
                let avx2_hi = if hoisted_u8.is_some() {
                    None
                } else {
                    emit_cpu_contract_expr_avx2(
                        spec.epilogue.as_ref(),
                        &buf_encs,
                        "ct",
                        "row",
                        8,
                        spec.out_enc == QuantEncoding::U8,
                    )
                };
                let mut hoist_setup = String::new();
                if let Some(ref h) = hoisted_u8 {
                    if let Some(ref inv_out) = h.inv_out_expr {
                        let _ = writeln!(
                            hoist_setup,
                            "    struct _HoistGuard {{ float* p = nullptr; ~_HoistGuard() noexcept {{ if (__builtin_expect(p != nullptr, 0)) delete[] p; }} }} _hg;\n\
                                 alignas(32) float _hoist_sc_stk[256];\n\
                                 alignas(32) float _hoist_b_stk[256];\n\
                                 float* _esc_ptr_mut = _hoist_sc_stk;\n\
                                 float* _eb_ptr_mut = _hoist_b_stk;\n\
                                 if (__builtin_expect(out_ch > 256, 0)) {{\n\
                                     _hg.p = new float[static_cast<size_t>(out_ch) * 2];\n\
                                     _esc_ptr_mut = _hg.p;\n\
                                     _eb_ptr_mut = _esc_ptr_mut + out_ch;\n\
                                 }}\n\
                                 const float _inv_out_v = {inv_out};\n\
                                 for (int _hc = 0; _hc < out_ch; ++_hc) {{\n\
                                     _esc_ptr_mut[_hc] = static_cast<float>(_arg_{sc}[_hc]) * _inv_out_v;\n\
                                     _eb_ptr_mut[_hc] = static_cast<float>(_arg_{b}[_hc]) * _inv_out_v;\n\
                                 }}\n\
                                 const float* const _esc_ptr = _esc_ptr_mut;\n\
                                 const float* const _eb_ptr = _eb_ptr_mut;",
                            sc = h.scale_buf,
                            b = h.bias_buf,
                        );
                        if let Some((_, ref res_s)) = h.residual {
                            let _ = writeln!(
                                hoist_setup,
                                "    const float _eff_res_s = ({res_s}) * _inv_out_v;"
                            );
                        }
                    } else {
                        let _ = writeln!(
                            hoist_setup,
                            "    const float* const _esc_ptr = _arg_{sc};\n\
                                 const float* const _eb_ptr = _arg_{b};",
                            sc = h.scale_buf,
                            b = h.bias_buf,
                        );
                        if let Some((_, ref res_s)) = h.residual {
                            let _ = writeln!(hoist_setup, "    const float _eff_res_s = {res_s};");
                        }
                    }
                }

                // Isolated `[[gnu::noinline]]` AVX-VNNI micro-row / strip helpers when the hoisted
                // affine u8 epilogue matches. Keeping each `asm volatile` loop in its own tiny
                // (<1 KB) noinline function guarantees zero outer-loop register spills and keeps
                // every hot inner loop inside Raptor Lake's DSB uop cache.
                let mut vnni_iso_struct = String::new();
                if let Some(ref h) = hoisted_u8 {
                    let has_res = h.residual.is_some();
                    let res_fma16 = if has_res {
                        "const __m128i _rb = _mm_loadu_si128(reinterpret_cast<const __m128i*>(_rp));\n\
                         _f0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_rb)), _vres, _f0);\n\
                         _f1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(_rb, 8))), _vres, _f1);\n\
                         _rp += out_ch;\n"
                    } else {
                        ""
                    };
                    let res_fma8_pair = if has_res {
                        "const __m128i _rb0 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(_rp));\n\
                         const __m128i _rb1 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(_rp + out_ch));\n\
                         _f0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_rb0)), _vres, _f0);\n\
                         _f1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_rb1)), _vres, _f1);\n\
                         _rp += static_cast<size_t>(out_ch) * 2;\n"
                    } else {
                        ""
                    };
                    let res_fma8_single = if has_res {
                        "const __m128i _rb0 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(_rp));\n\
                         _f0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_rb0)), _vres, _f0);\n"
                    } else {
                        ""
                    };
                    let res_init16_row = if has_res {
                        "const __m256 _vres = _mm256_set1_ps(eff_res_s);\n\
                         const uint8_t* __restrict__ _rp = res_c0 + static_cast<size_t>(ow0) * static_cast<size_t>(out_ch);\n"
                    } else {
                        "(void)res_c0; (void)eff_res_s;\n"
                    };
                    let res_init_pw = if has_res {
                        "const __m256 _vres = _mm256_set1_ps(eff_res_s);\n\
                         const uint8_t* __restrict__ _rp = res_c0 + static_cast<size_t>(r_sub) * static_cast<size_t>(out_ch);\n"
                    } else {
                        "(void)res_c0; (void)eff_res_s;\n"
                    };
                    let res_init_pw8 = if has_res {
                        "const __m256 _vres = _mm256_set1_ps(eff_res_s);\n\
                         const uint8_t* __restrict__ _rp = res_c0 + static_cast<size_t>(r0) * static_cast<size_t>(out_ch);\n"
                    } else {
                        "(void)res_c0; (void)eff_res_s;\n"
                    };
                    let res_px16 = if has_res {
                        "const __m256 _vres = _mm256_set1_ps(eff_res_s);\n\
                         const __m128i _rb = _mm_loadu_si128(reinterpret_cast<const __m128i*>(res_px));\n\
                         _f0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_rb)), _vres, _f0);\n\
                         _f1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(_rb, 8))), _vres, _f1);\n"
                    } else {
                        "(void)res_px; (void)eff_res_s;\n"
                    };
                    let res_px8 = if has_res {
                        "const __m256 _vres = _mm256_set1_ps(eff_res_s);\n\
                         const __m128i _rb = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(res_px));\n\
                         _f0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_rb)), _vres, _f0);\n"
                    } else {
                        "(void)res_px; (void)eff_res_s;\n"
                    };
                    let _ = writeln!(
                        vnni_iso_struct,
                        "#if defined(__AVXVNNI__) && defined(__x86_64__)\n\
                         struct _VnniIso {{\n\
                             [[gnu::noinline]] static int direct_16x6(\n\
                                 const uint8_t* const* __restrict__ sp_rows,\n\
                                 int ow0, int ox_e, int in_ch, int out_ch,\n\
                                 const int8_t* __restrict__ bp_nb,\n\
                                 const float* __restrict__ esc_p,\n\
                                 const float* __restrict__ eb_p,\n\
                                 const uint8_t* __restrict__ res_c0,\n\
                                 float eff_res_s,\n\
                                 uint8_t* __restrict__ out_c0\n\
                             ) {{\n\
                                 const int64_t ic4_64 = static_cast<int64_t>(in_ch >> 2) * 64;\n\
                                 const int64_t x_step = static_cast<int64_t>(kStride) * static_cast<int64_t>(in_ch);\n\
                                 alignas(64) int32_t c_tile[96];\n\
                                 for (; ow0 + 6 <= ox_e; ow0 += 6) {{\n\
                                     const int ix0_strip = ow0 * kStride - kPad;\n\
                                     VnniAsmArgs dargs{{sp_rows, kKh, static_cast<int64_t>(ix0_strip) * static_cast<int64_t>(in_ch), static_cast<int64_t>(in_ch), x_step, static_cast<int64_t>(in_ch), ic4_64, bp_nb, reinterpret_cast<__m256i*>(c_tile)}};\n\
                                     vnni_accum_16x6_asm(&dargs);\n\
                                     const __m256 _v255 = _mm256_set1_ps(255.0f);\n\
                                     const __m256 _vsc0 = _mm256_loadu_ps(esc_p);\n\
                                     const __m256 _vb0 = _mm256_loadu_ps(eb_p);\n\
                                     const __m256 _vsc1 = _mm256_loadu_ps(esc_p + 8);\n\
                                     const __m256 _vb1 = _mm256_loadu_ps(eb_p + 8);\n\
                                     {res_init16_row}\
                                     uint8_t* __restrict__ _op = out_c0 + static_cast<size_t>(ow0) * static_cast<size_t>(out_ch);\n\
                                     for (int _ri = 0; _ri < 6; ++_ri) {{\n\
                                         const int32_t* __restrict__ _ct = c_tile + _ri * 16;\n\
                                         __m256 _f0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_load_si256(reinterpret_cast<const __m256i*>(_ct))), _vsc0, _vb0);\n\
                                         __m256 _f1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_load_si256(reinterpret_cast<const __m256i*>(_ct + 8))), _vsc1, _vb1);\n\
                                         {res_fma16}\
                                         _f0 = _mm256_min_ps(_f0, _v255);\n\
                                         _f1 = _mm256_min_ps(_f1, _v255);\n\
                                         __m256i _p16 = _mm256_permute4x64_epi64(_mm256_packus_epi32(_mm256_cvtps_epi32(_f0), _mm256_cvtps_epi32(_f1)), 0xD8);\n\
                                         __m128i _p8 = _mm_packus_epi16(_mm256_castsi256_si128(_p16), _mm256_extracti128_si256(_p16, 1));\n\
                                         _mm_storeu_si128(reinterpret_cast<__m128i*>(_op), _p8);\n\
                                         _op += out_ch;\n\
                                     }}\n\
                                 }}\n\
                                 return ow0;\n\
                             }}\n\
                             [[gnu::noinline]] static int direct_8x12(\n\
                                 const uint8_t* const* __restrict__ sp_rows,\n\
                                 int ow0, int ox_e, int in_ch, int out_ch,\n\
                                 const int8_t* __restrict__ bp_nb,\n\
                                 const float* __restrict__ esc_p,\n\
                                 const float* __restrict__ eb_p,\n\
                                 const uint8_t* __restrict__ res_c0,\n\
                                 float eff_res_s,\n\
                                 uint8_t* __restrict__ out_c0\n\
                             ) {{\n\
                                 const int64_t ic4_64 = static_cast<int64_t>(in_ch >> 2) * 64;\n\
                                 const int64_t x_step = static_cast<int64_t>(kStride) * static_cast<int64_t>(in_ch);\n\
                                 alignas(64) int32_t c_tile[96];\n\
                                 for (; ow0 + 12 <= ox_e; ow0 += 12) {{\n\
                                     const int ix0_strip = ow0 * kStride - kPad;\n\
                                     VnniAsmArgs dargs{{sp_rows, kKh, static_cast<int64_t>(ix0_strip) * static_cast<int64_t>(in_ch), static_cast<int64_t>(in_ch), x_step, static_cast<int64_t>(in_ch), ic4_64, bp_nb, reinterpret_cast<__m256i*>(c_tile)}};\n\
                                     vnni_accum_8x12_asm(&dargs);\n\
                                     const __m256 _v255 = _mm256_set1_ps(255.0f);\n\
                                     const __m256 _vsc0 = _mm256_loadu_ps(esc_p);\n\
                                     const __m256 _vb0 = _mm256_loadu_ps(eb_p);\n\
                                     {res_init16_row}\
                                     uint8_t* __restrict__ _op = out_c0 + static_cast<size_t>(ow0) * static_cast<size_t>(out_ch);\n\
                                     for (int _ri = 0; _ri < 12; _ri += 2) {{\n\
                                         const int32_t* __restrict__ _ct = c_tile + _ri * 8;\n\
                                         __m256 _f0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_load_si256(reinterpret_cast<const __m256i*>(_ct))), _vsc0, _vb0);\n\
                                         __m256 _f1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_load_si256(reinterpret_cast<const __m256i*>(_ct + 8))), _vsc0, _vb0);\n\
                                         {res_fma8_pair}\
                                         _f0 = _mm256_min_ps(_f0, _v255);\n\
                                         _f1 = _mm256_min_ps(_f1, _v255);\n\
                                         __m256i _p16 = _mm256_permute4x64_epi64(_mm256_packus_epi32(_mm256_cvtps_epi32(_f0), _mm256_cvtps_epi32(_f1)), 0xD8);\n\
                                         __m128i _p8 = _mm_packus_epi16(_mm256_castsi256_si128(_p16), _mm256_extracti128_si256(_p16, 1));\n\
                                         _mm_storel_epi64(reinterpret_cast<__m128i*>(_op), _p8);\n\
                                         _mm_storel_epi64(reinterpret_cast<__m128i*>(_op + out_ch), _mm_srli_si128(_p8, 8));\n\
                                         _op += static_cast<size_t>(out_ch) * 2;\n\
                                     }}\n\
                                 }}\n\
                                 return ow0;\n\
                             }}\n\
                             [[gnu::noinline]] static void direct_px16(\n\
                                 const uint8_t* const* __restrict__ sp_rows,\n\
                                 int ow, int in_w, int in_ch,\n\
                                 const int8_t* __restrict__ bp_nb,\n\
                                 const float* __restrict__ esc_p,\n\
                                 const float* __restrict__ eb_p,\n\
                                 const uint8_t* __restrict__ res_px,\n\
                                 float eff_res_s,\n\
                                 uint8_t* __restrict__ out_px\n\
                             ) {{\n\
                                 const int ic4 = in_ch >> 2;\n\
                                 __m256i a0 = _mm256_setzero_si256();\n\
                                 __m256i a1 = _mm256_setzero_si256();\n\
                                 const int ix0 = ow * kStride - kPad;\n\
                                 for (int ky = 0; ky < kKh; ++ky) {{\n\
                                     const uint8_t* xrow = sp_rows[ky];\n\
                                     if (!xrow) continue;\n\
                                     for (int kx = 0; kx < kKw; ++kx) {{\n\
                                         const int ix = ix0 + kx;\n\
                                         if (static_cast<unsigned>(ix) >= static_cast<unsigned>(in_w)) continue;\n\
                                         const uint8_t* px = xrow + static_cast<size_t>(ix) * static_cast<size_t>(in_ch);\n\
                                         const int8_t* wp = bp_nb + static_cast<size_t>(ky * kKw + kx) * static_cast<size_t>(ic4) * 64;\n\
                                         for (int ig = 0; ig < ic4; ++ig) {{\n\
                                             int32_t xv_i;\n\
                                             std::memcpy(&xv_i, px + ig * 4, 4);\n\
                                             __m256i xv = _mm256_set1_epi32(xv_i);\n\
                                             a0 = _mm256_dpbusd_epi32(a0, xv, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(wp + ig * 64)));\n\
                                             a1 = _mm256_dpbusd_epi32(a1, xv, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(wp + ig * 64 + 32)));\n\
                                         }}\n\
                                     }}\n\
                                 }}\n\
                                 const __m256 _v255 = _mm256_set1_ps(255.0f);\n\
                                 __m256 _f0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(a0), _mm256_loadu_ps(esc_p), _mm256_loadu_ps(eb_p));\n\
                                 __m256 _f1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(a1), _mm256_loadu_ps(esc_p + 8), _mm256_loadu_ps(eb_p + 8));\n\
                                 {res_px16}\
                                 _f0 = _mm256_min_ps(_f0, _v255);\n\
                                 _f1 = _mm256_min_ps(_f1, _v255);\n\
                                 __m256i _p16 = _mm256_permute4x64_epi64(_mm256_packus_epi32(_mm256_cvtps_epi32(_f0), _mm256_cvtps_epi32(_f1)), 0xD8);\n\
                                 __m128i _p8 = _mm_packus_epi16(_mm256_castsi256_si128(_p16), _mm256_extracti128_si256(_p16, 1));\n\
                                 _mm_storeu_si128(reinterpret_cast<__m128i*>(out_px), _p8);\n\
                             }}\n\
                             [[gnu::noinline]] static void direct_px8(\n\
                                 const uint8_t* const* __restrict__ sp_rows,\n\
                                 int ow, int in_w, int in_ch,\n\
                                 const int8_t* __restrict__ bp_nb,\n\
                                 const float* __restrict__ esc_p,\n\
                                 const float* __restrict__ eb_p,\n\
                                 const uint8_t* __restrict__ res_px,\n\
                                 float eff_res_s,\n\
                                 uint8_t* __restrict__ out_px\n\
                             ) {{\n\
                                 const int ic4 = in_ch >> 2;\n\
                                 __m256i a0 = _mm256_setzero_si256();\n\
                                 const int ix0 = ow * kStride - kPad;\n\
                                 for (int ky = 0; ky < kKh; ++ky) {{\n\
                                     const uint8_t* xrow = sp_rows[ky];\n\
                                     if (!xrow) continue;\n\
                                     for (int kx = 0; kx < kKw; ++kx) {{\n\
                                         const int ix = ix0 + kx;\n\
                                         if (static_cast<unsigned>(ix) >= static_cast<unsigned>(in_w)) continue;\n\
                                         const uint8_t* px = xrow + static_cast<size_t>(ix) * static_cast<size_t>(in_ch);\n\
                                         const int8_t* wp = bp_nb + static_cast<size_t>(ky * kKw + kx) * static_cast<size_t>(ic4) * 64;\n\
                                         for (int ig = 0; ig < ic4; ++ig) {{\n\
                                             int32_t xv_i;\n\
                                             std::memcpy(&xv_i, px + ig * 4, 4);\n\
                                             a0 = _mm256_dpbusd_epi32(a0, _mm256_set1_epi32(xv_i), _mm256_loadu_si256(reinterpret_cast<const __m256i*>(wp + ig * 64)));\n\
                                         }}\n\
                                     }}\n\
                                 }}\n\
                                 const __m256 _v255 = _mm256_set1_ps(255.0f);\n\
                                 __m256 _f0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(a0), _mm256_loadu_ps(esc_p), _mm256_loadu_ps(eb_p));\n\
                                 {res_px8}\
                                 _f0 = _mm256_min_ps(_f0, _v255);\n\
                                 __m256i _q0 = _mm256_cvtps_epi32(_f0);\n\
                                 __m256i _p16 = _mm256_permute4x64_epi64(_mm256_packus_epi32(_q0, _q0), 0xD8);\n\
                                 __m128i _p8 = _mm_packus_epi16(_mm256_castsi256_si128(_p16), _mm256_castsi256_si128(_p16));\n\
                                 _mm_storel_epi64(reinterpret_cast<__m128i*>(out_px), _p8);\n\
                             }}\n\
                             [[gnu::noinline]] static void pw_16x6(\n\
                                 const uint8_t* __restrict__ x_base,\n\
                                 int32_t t_lo, int32_t t_hi, int M, int K, int k_pad, int out_ch,\n\
                                 const int8_t* __restrict__ bp_nb,\n\
                                 const float* __restrict__ esc_p,\n\
                                 const float* __restrict__ eb_p,\n\
                                 const uint8_t* __restrict__ res_c0,\n\
                                 float eff_res_s,\n\
                                 uint8_t* __restrict__ out_c0\n\
                             ) {{\n\
                                 alignas(64) int32_t c_tile[96];\n\
                                 for (int32_t t = t_lo; t < t_hi; ++t) {{\n\
                                     const int r0 = t * 12;\n\
                                     const int rm12 = std::min(12, M - r0);\n\
                                     for (int sub = 0; sub < rm12; sub += 6) {{\n\
                                         const int r_sub = r0 + sub;\n\
                                         const int rm6 = std::min(6, rm12 - sub);\n\
                                         if (rm6 == 6) {{\n\
                                             GemmVnniAsmArgs gargs{{x_base + static_cast<size_t>(r_sub) * static_cast<size_t>(K), K, bp_nb, k_pad, c_tile, 64}};\n\
                                             gemm_vnni_6x16_asm_impl(&gargs);\n\
                                         }} else {{\n\
                                             gemm_micro_vnni_6x16(x_base + static_cast<size_t>(r_sub) * static_cast<size_t>(K), K, bp_nb, k_pad, rm6, c_tile);\n\
                                         }}\n\
                                         const __m256 _v255 = _mm256_set1_ps(255.0f);\n\
                                         const __m256 _vsc0 = _mm256_loadu_ps(esc_p);\n\
                                         const __m256 _vb0 = _mm256_loadu_ps(eb_p);\n\
                                         const __m256 _vsc1 = _mm256_loadu_ps(esc_p + 8);\n\
                                         const __m256 _vb1 = _mm256_loadu_ps(eb_p + 8);\n\
                                         {res_init_pw}\
                                         uint8_t* __restrict__ _op = out_c0 + static_cast<size_t>(r_sub) * static_cast<size_t>(out_ch);\n\
                                         for (int _ri = 0; _ri < rm6; ++_ri) {{\n\
                                             const int32_t* __restrict__ _ct = c_tile + _ri * 16;\n\
                                             __m256 _f0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_load_si256(reinterpret_cast<const __m256i*>(_ct))), _vsc0, _vb0);\n\
                                             __m256 _f1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_load_si256(reinterpret_cast<const __m256i*>(_ct + 8))), _vsc1, _vb1);\n\
                                             {res_fma16}\
                                             _f0 = _mm256_min_ps(_f0, _v255);\n\
                                             _f1 = _mm256_min_ps(_f1, _v255);\n\
                                             __m256i _p16 = _mm256_permute4x64_epi64(_mm256_packus_epi32(_mm256_cvtps_epi32(_f0), _mm256_cvtps_epi32(_f1)), 0xD8);\n\
                                             __m128i _p8 = _mm_packus_epi16(_mm256_castsi256_si128(_p16), _mm256_extracti128_si256(_p16, 1));\n\
                                             _mm_storeu_si128(reinterpret_cast<__m128i*>(_op), _p8);\n\
                                             _op += out_ch;\n\
                                         }}\n\
                                     }}\n\
                                 }}\n\
                             }}\n\
                             [[gnu::noinline]] static void pw_8x12(\n\
                                 const uint8_t* __restrict__ x_base,\n\
                                 int32_t t_lo, int32_t t_hi, int M, int K, int k_pad, int out_ch,\n\
                                 const int8_t* __restrict__ bp_nb,\n\
                                 const float* __restrict__ esc_p,\n\
                                 const float* __restrict__ eb_p,\n\
                                 const uint8_t* __restrict__ res_c0,\n\
                                 float eff_res_s,\n\
                                 uint8_t* __restrict__ out_c0\n\
                             ) {{\n\
                                 alignas(64) int32_t c_tile[96];\n\
                                 for (int32_t t = t_lo; t < t_hi; ++t) {{\n\
                                     const int r0 = t * 12;\n\
                                     const int rm12 = std::min(12, M - r0);\n\
                                     if (rm12 == 12) {{\n\
                                         GemmVnniAsmArgs gargs{{x_base + static_cast<size_t>(r0) * static_cast<size_t>(K), K, bp_nb, k_pad, c_tile, 64}};\n\
                                         gemm_vnni_12x8_asm_impl(&gargs);\n\
                                     }} else {{\n\
                                         gemm_micro_vnni_12x8(x_base + static_cast<size_t>(r0) * static_cast<size_t>(K), K, bp_nb, k_pad, rm12, c_tile, 64);\n\
                                     }}\n\
                                     const __m256 _v255 = _mm256_set1_ps(255.0f);\n\
                                     const __m256 _vsc0 = _mm256_loadu_ps(esc_p);\n\
                                     const __m256 _vb0 = _mm256_loadu_ps(eb_p);\n\
                                     {res_init_pw8}\
                                     uint8_t* __restrict__ _op = out_c0 + static_cast<size_t>(r0) * static_cast<size_t>(out_ch);\n\
                                     int _ri = 0;\n\
                                     for (; _ri + 2 <= rm12; _ri += 2) {{\n\
                                         const int32_t* __restrict__ _ct = c_tile + _ri * 8;\n\
                                         __m256 _f0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_load_si256(reinterpret_cast<const __m256i*>(_ct))), _vsc0, _vb0);\n\
                                         __m256 _f1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_load_si256(reinterpret_cast<const __m256i*>(_ct + 8))), _vsc0, _vb0);\n\
                                         {res_fma8_pair}\
                                         _f0 = _mm256_min_ps(_f0, _v255);\n\
                                         _f1 = _mm256_min_ps(_f1, _v255);\n\
                                         __m256i _p16 = _mm256_permute4x64_epi64(_mm256_packus_epi32(_mm256_cvtps_epi32(_f0), _mm256_cvtps_epi32(_f1)), 0xD8);\n\
                                         __m128i _p8 = _mm_packus_epi16(_mm256_castsi256_si128(_p16), _mm256_extracti128_si256(_p16, 1));\n\
                                         _mm_storel_epi64(reinterpret_cast<__m128i*>(_op), _p8);\n\
                                         _mm_storel_epi64(reinterpret_cast<__m128i*>(_op + out_ch), _mm_srli_si128(_p8, 8));\n\
                                         _op += static_cast<size_t>(out_ch) * 2;\n\
                                     }}\n\
                                     if (_ri < rm12) {{\n\
                                         const int32_t* __restrict__ _ct = c_tile + _ri * 8;\n\
                                         __m256 _f0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_load_si256(reinterpret_cast<const __m256i*>(_ct))), _vsc0, _vb0);\n\
                                         {res_fma8_single}\
                                         _f0 = _mm256_min_ps(_f0, _v255);\n\
                                         __m256i _q0 = _mm256_cvtps_epi32(_f0);\n\
                                         __m256i _p16 = _mm256_permute4x64_epi64(_mm256_packus_epi32(_q0, _q0), 0xD8);\n\
                                         __m128i _p8 = _mm_packus_epi16(_mm256_castsi256_si128(_p16), _mm256_castsi256_si128(_p16));\n\
                                         _mm_storel_epi64(reinterpret_cast<__m128i*>(_op), _p8);\n\
                                     }}\n\
                                 }}\n\
                             }}\n\
                         }};\n\
                         #endif"
                    );
                }

                // Helper closures to emit fast hoisted or fallback tile store loops for `cn == 8` and `cn == 16`.
                let emit_tile8_loop = |ct_buf: &str, r0_expr: &str, rm_expr: &str| -> String {
                    if let Some(ref h) = hoisted_u8 {
                        let (res_init, res_fma_pair, res_fma_single) = if let Some((
                            ref res_buf,
                            _,
                        )) = h.residual
                        {
                            (
                                format!(
                                    "const __m256 _vres = _mm256_set1_ps(_eff_res_s);\n\
                                     const uint8_t* __restrict__ _rp = {res_buf} + static_cast<size_t>({r0_expr}) * static_cast<size_t>(out_ch) + static_cast<size_t>(c0);\n"
                                ),
                                "const __m128i _rb0 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(_rp));\n\
                                 const __m128i _rb1 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(_rp + out_ch));\n\
                                 _f0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_rb0)), _vres, _f0);\n\
                                 _f1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_rb1)), _vres, _f1);\n\
                                 _rp += static_cast<size_t>(out_ch) * 2;\n"
                                    .to_owned(),
                                "const __m128i _rb0 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(_rp));\n\
                                 _f0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_rb0)), _vres, _f0);\n\
                                 _rp += out_ch;\n"
                                    .to_owned(),
                            )
                        } else {
                            (String::new(), String::new(), String::new())
                        };
                        format!(
                            "#if defined(__AVX2__) && defined(__FMA__)\n\
                             {{\n\
                                 const __m256 _v255 = _mm256_set1_ps(255.0f);\n\
                                 const __m256 _vsc0 = _mm256_loadu_ps(_esc_ptr + c0);\n\
                                 const __m256 _vb0 = _mm256_loadu_ps(_eb_ptr + c0);\n\
                                 {res_init}\
                                 auto* __restrict__ _op = out_ptr + static_cast<size_t>({r0_expr}) * static_cast<size_t>(out_ch) + static_cast<size_t>(c0);\n\
                                 int _ri = 0;\n\
                                 for (; _ri + 2 <= {rm_expr}; _ri += 2) {{\n\
                                     const int32_t* __restrict__ _ct0 = {ct_buf} + _ri * 8;\n\
                                     __m256 _f0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(_ct0))), _vsc0, _vb0);\n\
                                     __m256 _f1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(_ct0 + 8))), _vsc0, _vb0);\n\
                                     {res_fma_pair}\
                                     _f0 = _mm256_min_ps(_f0, _v255);\n\
                                     _f1 = _mm256_min_ps(_f1, _v255);\n\
                                     __m256i _p16 = _mm256_permute4x64_epi64(_mm256_packus_epi32(_mm256_cvtps_epi32(_f0), _mm256_cvtps_epi32(_f1)), 0xD8);\n\
                                     __m128i _p8 = _mm_packus_epi16(_mm256_castsi256_si128(_p16), _mm256_extracti128_si256(_p16, 1));\n\
                                     _mm_storel_epi64(reinterpret_cast<__m128i*>(_op), _p8);\n\
                                     _mm_storel_epi64(reinterpret_cast<__m128i*>(_op + out_ch), _mm_srli_si128(_p8, 8));\n\
                                     _op += static_cast<size_t>(out_ch) * 2;\n\
                                 }}\n\
                                 if (_ri < {rm_expr}) {{\n\
                                     const int32_t* __restrict__ _ct0 = {ct_buf} + _ri * 8;\n\
                                     __m256 _f0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(_ct0))), _vsc0, _vb0);\n\
                                     {res_fma_single}\
                                     _f0 = _mm256_min_ps(_f0, _v255);\n\
                                     __m256i _q0 = _mm256_cvtps_epi32(_f0);\n\
                                     __m256i _p16 = _mm256_permute4x64_epi64(_mm256_packus_epi32(_q0, _q0), 0xD8);\n\
                                     __m128i _p8 = _mm_packus_epi16(_mm256_castsi256_si128(_p16), _mm256_castsi256_si128(_p16));\n\
                                     _mm_storel_epi64(reinterpret_cast<__m128i*>(_op), _p8);\n\
                                 }}\n\
                             }}\n\
                             #else\n\
                             for (int ri = 0; ri < {rm_expr}; ++ri) {{\n\
                                 const int row = {r0_expr} + ri;\n\
                                 auto* __restrict__ out_p = out_ptr + static_cast<size_t>(row) * static_cast<size_t>(out_ch) + static_cast<size_t>(c0);\n\
                                 const int32_t* __restrict__ ct = {ct_buf} + ri * 8;\n\
                                 alignas(32) float _fv[8];\n\
                                 for (int ci = 0; ci < 8; ++ci) {{\n\
                                     const int col = c0 + ci;\n\
                                     float acc = static_cast<float>(ct[ci]);\n\
                                     _fv[ci] = {epi};\n\
                                 }}\n\
                                 store_f32x8_to_u8(_fv, out_p);\n\
                             }}\n\
                             #endif"
                        )
                    } else if spec.out_enc == QuantEncoding::U8 {
                        let inner = if let Some(ref vlo) = avx2_lo {
                            format!(
                                "#if defined(__AVX2__) && defined(__FMA__)\n\
                                 {{\n\
                                     const __m256 _v255 = _mm256_set1_ps(255.0f);\n\
                                     __m256 _f0 = _mm256_min_ps({vlo}, _v255);\n\
                                     __m256i _q0 = _mm256_cvtps_epi32(_f0);\n\
                                     __m256i _p16 = _mm256_permute4x64_epi64(_mm256_packus_epi32(_q0, _q0), 0xD8);\n\
                                     __m128i _p8 = _mm_packus_epi16(_mm256_castsi256_si128(_p16), _mm256_castsi256_si128(_p16));\n\
                                     _mm_storel_epi64(reinterpret_cast<__m128i*>(out_p), _p8);\n\
                                 }}\n\
                                 #else\n\
                                 alignas(32) float _fv[8];\n\
                                 for (int ci = 0; ci < 8; ++ci) {{\n\
                                     const int col = c0 + ci;\n\
                                     float acc = static_cast<float>(ct[ci]);\n\
                                     _fv[ci] = {epi};\n\
                                 }}\n\
                                 store_f32x8_to_u8(_fv, out_p);\n\
                                 #endif"
                            )
                        } else {
                            format!(
                                "alignas(32) float _fv[8];\n\
                                 for (int ci = 0; ci < 8; ++ci) {{\n\
                                     const int col = c0 + ci;\n\
                                     float acc = static_cast<float>(ct[ci]);\n\
                                     _fv[ci] = {epi};\n\
                                 }}\n\
                                 store_f32x8_to_u8(_fv, out_p);"
                            )
                        };
                        format!(
                            "for (int ri = 0; ri < {rm_expr}; ++ri) {{\n\
                                 const int row = {r0_expr} + ri;\n\
                                 auto* __restrict__ out_p = out_ptr + static_cast<size_t>(row) * static_cast<size_t>(out_ch) + static_cast<size_t>(c0);\n\
                                 const int32_t* __restrict__ ct = {ct_buf} + ri * 8;\n\
                                 {inner}\n\
                             }}"
                        )
                    } else {
                        format!(
                            "for (int ri = 0; ri < {rm_expr}; ++ri) {{\n\
                                 const int row = {r0_expr} + ri;\n\
                                 auto* __restrict__ out_p = out_ptr + static_cast<size_t>(row) * static_cast<size_t>(out_ch) + static_cast<size_t>(c0);\n\
                                 const int32_t* __restrict__ ct = {ct_buf} + ri * 8;\n\
                                 for (int ci = 0; ci < 8; ++ci) {{\n\
                                     const int col = c0 + ci;\n\
                                     float acc = static_cast<float>(ct[ci]);\n\
                                     out_p[ci] = {st};\n\
                                 }}\n\
                             }}"
                        )
                    }
                };
                let emit_tile16_loop = |ct_buf: &str, r0_expr: &str, rm_expr: &str| -> String {
                    if let Some(ref h) = hoisted_u8 {
                        let (res_init, res_fma) = if let Some((ref res_buf, _)) = h.residual {
                            (
                                format!(
                                    "const __m256 _vres = _mm256_set1_ps(_eff_res_s);\n\
                                     const uint8_t* __restrict__ _rp = {res_buf} + static_cast<size_t>({r0_expr}) * static_cast<size_t>(out_ch) + static_cast<size_t>(c0);\n"
                                ),
                                "const __m128i _rb = _mm_loadu_si128(reinterpret_cast<const __m128i*>(_rp));\n\
                                 _f0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_rb)), _vres, _f0);\n\
                                 _f1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(_rb, 8))), _vres, _f1);\n\
                                 _rp += out_ch;\n"
                                    .to_owned(),
                            )
                        } else {
                            (String::new(), String::new())
                        };
                        format!(
                            "#if defined(__AVX2__) && defined(__FMA__)\n\
                             {{\n\
                                 const __m256 _v255 = _mm256_set1_ps(255.0f);\n\
                                 const __m256 _vsc0 = _mm256_loadu_ps(_esc_ptr + c0);\n\
                                 const __m256 _vb0 = _mm256_loadu_ps(_eb_ptr + c0);\n\
                                 const __m256 _vsc1 = _mm256_loadu_ps(_esc_ptr + c0 + 8);\n\
                                 const __m256 _vb1 = _mm256_loadu_ps(_eb_ptr + c0 + 8);\n\
                                 {res_init}\
                                 auto* __restrict__ _op = out_ptr + static_cast<size_t>({r0_expr}) * static_cast<size_t>(out_ch) + static_cast<size_t>(c0);\n\
                                 for (int _ri = 0; _ri < {rm_expr}; ++_ri) {{\n\
                                     const int32_t* __restrict__ _ct = {ct_buf} + _ri * 16;\n\
                                     __m256 _f0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(_ct))), _vsc0, _vb0);\n\
                                     __m256 _f1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(_ct + 8))), _vsc1, _vb1);\n\
                                     {res_fma}\
                                     _f0 = _mm256_min_ps(_f0, _v255);\n\
                                     _f1 = _mm256_min_ps(_f1, _v255);\n\
                                     __m256i _p16 = _mm256_permute4x64_epi64(_mm256_packus_epi32(_mm256_cvtps_epi32(_f0), _mm256_cvtps_epi32(_f1)), 0xD8);\n\
                                     __m128i _p8 = _mm_packus_epi16(_mm256_castsi256_si128(_p16), _mm256_extracti128_si256(_p16, 1));\n\
                                     _mm_storeu_si128(reinterpret_cast<__m128i*>(_op), _p8);\n\
                                     _op += out_ch;\n\
                                 }}\n\
                             }}\n\
                             #else\n\
                             for (int ri = 0; ri < {rm_expr}; ++ri) {{\n\
                                 const int row = {r0_expr} + ri;\n\
                                 auto* __restrict__ out_p = out_ptr + static_cast<size_t>(row) * static_cast<size_t>(out_ch) + static_cast<size_t>(c0);\n\
                                 const int32_t* __restrict__ ct = {ct_buf} + ri * 16;\n\
                                 alignas(32) float _fv[16];\n\
                                 for (int ci = 0; ci < 16; ++ci) {{\n\
                                     const int col = c0 + ci;\n\
                                     float acc = static_cast<float>(ct[ci]);\n\
                                     _fv[ci] = {epi};\n\
                                 }}\n\
                                 store_f32x16_to_u8(_fv, out_p);\n\
                             }}\n\
                             #endif"
                        )
                    } else if spec.out_enc == QuantEncoding::U8 {
                        let inner = if let (Some(vlo), Some(vhi)) = (&avx2_lo, &avx2_hi) {
                            format!(
                                "#if defined(__AVX2__) && defined(__FMA__)\n\
                                 {{\n\
                                     const __m256 _v255 = _mm256_set1_ps(255.0f);\n\
                                     __m256 _f0 = _mm256_min_ps({vlo}, _v255);\n\
                                     __m256 _f1 = _mm256_min_ps({vhi}, _v255);\n\
                                     __m256i _p16 = _mm256_permute4x64_epi64(\n\
                                         _mm256_packus_epi32(_mm256_cvtps_epi32(_f0), _mm256_cvtps_epi32(_f1)), 0xD8);\n\
                                     __m128i _p8 = _mm_packus_epi16(_mm256_castsi256_si128(_p16), _mm256_extracti128_si256(_p16, 1));\n\
                                     _mm_storeu_si128(reinterpret_cast<__m128i*>(out_p), _p8);\n\
                                 }}\n\
                                 #else\n\
                                 alignas(32) float _fv[16];\n\
                                 for (int ci = 0; ci < 16; ++ci) {{\n\
                                     const int col = c0 + ci;\n\
                                     float acc = static_cast<float>(ct[ci]);\n\
                                     _fv[ci] = {epi};\n\
                                 }}\n\
                                 store_f32x16_to_u8(_fv, out_p);\n\
                                 #endif"
                            )
                        } else {
                            format!(
                                "alignas(32) float _fv[16];\n\
                                 for (int ci = 0; ci < 16; ++ci) {{\n\
                                     const int col = c0 + ci;\n\
                                     float acc = static_cast<float>(ct[ci]);\n\
                                     _fv[ci] = {epi};\n\
                                 }}\n\
                                 store_f32x16_to_u8(_fv, out_p);"
                            )
                        };
                        format!(
                            "for (int ri = 0; ri < {rm_expr}; ++ri) {{\n\
                                 const int row = {r0_expr} + ri;\n\
                                 auto* __restrict__ out_p = out_ptr + static_cast<size_t>(row) * static_cast<size_t>(out_ch) + static_cast<size_t>(c0);\n\
                                 const int32_t* __restrict__ ct = {ct_buf} + ri * 16;\n\
                                 {inner}\n\
                             }}"
                        )
                    } else {
                        format!(
                            "for (int ri = 0; ri < {rm_expr}; ++ri) {{\n\
                                 const int row = {r0_expr} + ri;\n\
                                 auto* __restrict__ out_p = out_ptr + static_cast<size_t>(row) * static_cast<size_t>(out_ch) + static_cast<size_t>(c0);\n\
                                 const int32_t* __restrict__ ct = {ct_buf} + ri * 16;\n\
                                 for (int ci = 0; ci < 16; ++ci) {{\n\
                                     const int col = c0 + ci;\n\
                                     float acc = static_cast<float>(ct[ci]);\n\
                                     out_p[ci] = {st};\n\
                                 }}\n\
                             }}"
                        )
                    }
                };
                let pw_store8 = emit_tile8_loop("c_tile8", "r0", "rm12");
                let pw_store16 = emit_tile16_loop("c_tile16", "r_sub", "rm6");
                let dir_store8 = emit_tile8_loop("c_tile", "r0", "12");
                let dir_store16 = emit_tile16_loop("c_tile", "r0", "6");
                let dir_px8_store = emit_tile8_loop("_px_ct", "row", "1");
                let dir_px16_store = emit_tile16_loop("_px_ct", "row", "1");
                let (pw_fast_body, direct_fast_dispatch) = if let Some(ref h) = hoisted_u8 {
                    let (res_ptr_pw, res_ptr_dir, res_s_expr) = if let Some((ref res_buf, _)) =
                        h.residual
                    {
                        (
                            format!(
                                "{res_buf} + static_cast<size_t>(_pw_lo) * static_cast<size_t>(out_w) * static_cast<size_t>(out_ch) + c0"
                            ),
                            format!("_arg_{res_buf}"),
                            "_eff_res_s".to_owned(),
                        )
                    } else {
                        (
                            "nullptr".to_owned(),
                            "static_cast<const uint8_t*>(nullptr)".to_owned(),
                            "0.0f".to_owned(),
                        )
                    };
                    let pw_body = format!(
                        "#if defined(__AVXVNNI__) && defined(__x86_64__)\n\
                         if ((out_ch & 7) == 0) {{\n\
                             for (int nb = 0; nb < n_blocks; ++nb) {{\n\
                                 const int c0 = nb * 16;\n\
                                 const int cn = std::min(16, out_ch - c0);\n\
                                 const int8_t* bp_nb = b_all_ptr + static_cast<size_t>(nb) * nb_bytes;\n\
                                 if (cn == 8) {{\n\
                                     _VnniIso::pw_8x12(x_base, t_lo, t_hi, M, K, k_pad, out_ch, bp_nb, _esc_ptr + c0, _eb_ptr + c0, {res_ptr_pw}, {res_s_expr}, out_ptr + c0);\n\
                                 }} else {{\n\
                                     _VnniIso::pw_16x6(x_base, t_lo, t_hi, M, K, k_pad, out_ch, bp_nb, _esc_ptr + c0, _eb_ptr + c0, {res_ptr_pw}, {res_s_expr}, out_ptr + c0);\n\
                                 }}\n\
                             }}\n\
                             return;\n\
                         }}\n\
                         #endif\n"
                    );
                    let dir_body = format!(
                        "if ((out_ch & 7) == 0) {{\n\
                             const uint8_t* const _res_base = {res_ptr_dir};\n\
                             const float _res_s_val = {res_s_expr};\n\
                             const bool _is_sliced = (tl_row_slice.row_lo >= 0);\n\
                             const int32_t _in_rb = _is_sliced ? tl_row_slice.in_row_base : 0;\n\
                             const int32_t _out_rb = _is_sliced ? tl_row_slice.out_row_base : 0;\n\
                             auto run_direct_iso = [=](int32_t y_lo, int32_t y_hi) {{\n\
                                 uint8_t* __restrict__ out_ptr = out;\n\
                                 for (int32_t oh = y_lo; oh < y_hi; ++oh) {{\n\
                                     const uint8_t* sp_rows[kKh];\n\
                                     for (int ky = 0; ky < kKh; ++ky) {{\n\
                                         const int iy = oh * kStride + ky - kPad;\n\
                                         sp_rows[ky] = (static_cast<unsigned>(iy) < static_cast<unsigned>(in_h))\n\
                                             ? (x_base + static_cast<size_t>(iy - _in_rb) * x_row_bytes) : nullptr;\n\
                                     }}\n\
                                     const size_t out_row_off = static_cast<size_t>(oh - _out_rb) * static_cast<size_t>(out_w) * static_cast<size_t>(out_ch);\n\
                                     const size_t res_row_off = static_cast<size_t>(oh) * static_cast<size_t>(out_w) * static_cast<size_t>(out_ch);\n\
                                     uint8_t* __restrict__ out_row = out_ptr + out_row_off;\n\
                                     const uint8_t* __restrict__ res_row = _res_base ? (_res_base + res_row_off) : nullptr;\n\
                                     if (ox_lo > 0) {{\n\
                                         for (int nb = 0; nb < n_blocks; ++nb) {{\n\
                                             const int c0 = nb * 16;\n\
                                             const int cn = std::min(16, out_ch - c0);\n\
                                             const int8_t* bp_nb = b_all_ptr + static_cast<size_t>(nb) * nb_bytes;\n\
                                             if (cn == 8) {{\n\
                                                 for (int ow = 0; ow < ox_lo; ++ow)\n\
                                                     _VnniIso::direct_px8(sp_rows, ow, in_w, in_ch, bp_nb, _esc_ptr + c0, _eb_ptr + c0, res_row ? (res_row + static_cast<size_t>(ow) * static_cast<size_t>(out_ch) + c0) : nullptr, _res_s_val, out_row + static_cast<size_t>(ow) * static_cast<size_t>(out_ch) + c0);\n\
                                             }} else {{\n\
                                                 for (int ow = 0; ow < ox_lo; ++ow)\n\
                                                     _VnniIso::direct_px16(sp_rows, ow, in_w, in_ch, bp_nb, _esc_ptr + c0, _eb_ptr + c0, res_row ? (res_row + static_cast<size_t>(ow) * static_cast<size_t>(out_ch) + c0) : nullptr, _res_s_val, out_row + static_cast<size_t>(ow) * static_cast<size_t>(out_ch) + c0);\n\
                                             }}\n\
                                         }}\n\
                                     }}\n\
                                     for (int ox_s = ox_lo; ox_s < ox_hi; ox_s += ox_tile) {{\n\
                                         const int ox_e = std::min(ox_hi, ox_s + ox_tile);\n\
                                         const bool is_last = (ox_e >= ox_hi);\n\
                                         for (int nb = 0; nb < n_blocks; ++nb) {{\n\
                                             const int c0 = nb * 16;\n\
                                             const int cn = std::min(16, out_ch - c0);\n\
                                             const int8_t* bp_nb = b_all_ptr + static_cast<size_t>(nb) * nb_bytes;\n\
                                             const uint8_t* res_c0 = res_row ? (res_row + c0) : nullptr;\n\
                                             uint8_t* out_c0 = out_row + c0;\n\
                                             if (cn == 8) {{\n\
                                                 int ow0 = _VnniIso::direct_8x12(sp_rows, ox_s, ox_e, in_ch, out_ch, bp_nb, _esc_ptr + c0, _eb_ptr + c0, res_c0, _res_s_val, out_c0);\n\
                                                 if (is_last) {{\n\
                                                     for (; ow0 < out_w; ++ow0)\n\
                                                         _VnniIso::direct_px8(sp_rows, ow0, in_w, in_ch, bp_nb, _esc_ptr + c0, _eb_ptr + c0, res_c0 ? (res_c0 + static_cast<size_t>(ow0) * static_cast<size_t>(out_ch)) : nullptr, _res_s_val, out_c0 + static_cast<size_t>(ow0) * static_cast<size_t>(out_ch));\n\
                                                 }}\n\
                                             }} else {{\n\
                                                 int ow0 = _VnniIso::direct_16x6(sp_rows, ox_s, ox_e, in_ch, out_ch, bp_nb, _esc_ptr + c0, _eb_ptr + c0, res_c0, _res_s_val, out_c0);\n\
                                                 if (is_last) {{\n\
                                                     for (; ow0 < out_w; ++ow0)\n\
                                                         _VnniIso::direct_px16(sp_rows, ow0, in_w, in_ch, bp_nb, _esc_ptr + c0, _eb_ptr + c0, res_c0 ? (res_c0 + static_cast<size_t>(ow0) * static_cast<size_t>(out_ch)) : nullptr, _res_s_val, out_c0 + static_cast<size_t>(ow0) * static_cast<size_t>(out_ch));\n\
                                                 }}\n\
                                             }}\n\
                                         }}\n\
                                     }}\n\
                                     if (ox_hi <= ox_lo) {{\n\
                                         for (int nb = 0; nb < n_blocks; ++nb) {{\n\
                                             const int c0 = nb * 16;\n\
                                             const int cn = std::min(16, out_ch - c0);\n\
                                             const int8_t* bp_nb = b_all_ptr + static_cast<size_t>(nb) * nb_bytes;\n\
                                             if (cn == 8) {{\n\
                                                 for (int ow = ox_lo; ow < out_w; ++ow)\n\
                                                     _VnniIso::direct_px8(sp_rows, ow, in_w, in_ch, bp_nb, _esc_ptr + c0, _eb_ptr + c0, res_row ? (res_row + static_cast<size_t>(ow) * static_cast<size_t>(out_ch) + c0) : nullptr, _res_s_val, out_row + static_cast<size_t>(ow) * static_cast<size_t>(out_ch) + c0);\n\
                                             }} else {{\n\
                                                 for (int ow = ox_lo; ow < out_w; ++ow)\n\
                                                     _VnniIso::direct_px16(sp_rows, ow, in_w, in_ch, bp_nb, _esc_ptr + c0, _eb_ptr + c0, res_row ? (res_row + static_cast<size_t>(ow) * static_cast<size_t>(out_ch) + c0) : nullptr, _res_s_val, out_row + static_cast<size_t>(ow) * static_cast<size_t>(out_ch) + c0);\n\
                                             }}\n\
                                         }}\n\
                                     }}\n\
                                 }}\n\
                             }};\n\
                             if (_is_sliced) {{\n\
                                 const int32_t _lo = tl_row_slice.row_lo;\n\
                                 const int32_t _hi = std::min(tl_row_slice.row_hi, out_h);\n\
                                 if (_hi > _lo) run_direct_iso(_lo, _hi);\n\
                             }} else if (tl_active_graph_ctx != nullptr || (total_macs >= 65536LL && out_h >= 4)) {{\n\
                                 const int32_t p_chunk = (out_h >= 160) ? 4 : ((out_h >= 64) ? 2 : 1);\n\
                                 get_kernel_hybrid_pool().parallel_for(out_h, p_chunk, std::min(out_h / 3, 24), total_macs >= 8000000LL, run_direct_iso);\n\
                             }} else {{\n\
                                 run_direct_iso(0, out_h);\n\
                             }}\n\
                             return;\n\
                         }}\n"
                    );
                    (pw_body, dir_body)
                } else {
                    (String::new(), String::new())
                };
                let _ = writeln!(
                    out,
                    "    constexpr int kMr = {};\n\
                         constexpr int kNr = {};\n\
                         const int k_pad = (K + 3) & ~3;\n\
                         const int kg_n = k_pad >> 2;\n\
                         const int n_blocks = (out_ch + kNr - 1) / kNr;\n\
                         const size_t nb_bytes = static_cast<size_t>(kg_n) * {pack_b_stride};\n\
                         const bool use_prepacked = ({packed_weights}) && (!{is_signed_a}) && (!{is_8x12}) && ((in_ch & 3) == 0);\n\
                         const int8_t* b_all_ptr = nullptr;\n\
                         const int32_t* b_sum_ptr = nullptr;\n\
                         if (use_prepacked) {{\n\
                             b_all_ptr = reinterpret_cast<const int8_t*>(w);\n\
                         }} else {{\n\
                             thread_local std::vector<int8_t> b_all;\n\
                             thread_local std::vector<int32_t> b_col_sum;\n\
                             if (b_all.size() < static_cast<size_t>(n_blocks) * nb_bytes) b_all.resize(static_cast<size_t>(n_blocks) * nb_bytes);\n\
                             if ({is_signed_a} && b_col_sum.size() < static_cast<size_t>(out_ch)) b_col_sum.resize(static_cast<size_t>(out_ch));\n\
                             std::memset(b_all.data(), 0, static_cast<size_t>(n_blocks) * nb_bytes);\n\
                             for (int nb = 0; nb < n_blocks; ++nb) {{\n\
                                 const int c0 = nb * kNr;\n\
                                 const int cn = std::min(kNr, out_ch - c0);\n\
                                 int8_t* bp = b_all.data() + static_cast<size_t>(nb) * nb_bytes;\n\
                                 for (int ci = 0; ci < cn; ++ci) {{\n\
                                     const int8_t* wrow = reinterpret_cast<const int8_t*>(w) + static_cast<size_t>(c0 + ci) * static_cast<size_t>(K);\n\
                                     int32_t csum = 0;\n\
                                     const int half = ci >> 3;\n\
                                     const int ol = ci & 7;\n\
                                     for (int kk = 0; kk < K; ++kk) {{\n\
                                         const int8_t bv = wrow[kk];\n\
                                         if ({is_signed_a}) csum += static_cast<int32_t>(bv);\n\
                                         bp[static_cast<size_t>(kk >> 2) * {pack_b_stride} + static_cast<size_t>(half) * 32 + static_cast<size_t>(ol) * 4 + static_cast<size_t>(kk & 3)] = bv;\n\
                                     }}\n\
                                     if ({is_signed_a}) b_col_sum[static_cast<size_t>(c0 + ci)] = csum;\n\
                                 }}\n\
                             }}\n\
                             b_all_ptr = b_all.data();\n\
                             b_sum_ptr = {is_signed_a} ? b_col_sum.data() : nullptr;\n\
                         }}\n\
{hoist_setup}\
{vnni_iso_struct}\
                         const int64_t total_macs = static_cast<int64_t>(M) * static_cast<int64_t>(out_ch) * static_cast<int64_t>(K);\n\
                         if ({is_pointwise} && !{is_signed_a} && !{is_8x12} && ((in_ch & 3) == 0)) {{\n\
                             const bool _pw_sliced = (tl_row_slice.row_lo >= 0);\n\
                             const int32_t _pw_lo = _pw_sliced ? tl_row_slice.row_lo : 0;\n\
                             const int32_t _pw_hi = _pw_sliced ? std::min(tl_row_slice.row_hi, out_h) : out_h;\n\
                             if (_pw_hi <= _pw_lo) return;\n\
                             const int32_t _pw_in_rb = _pw_sliced ? tl_row_slice.in_row_base : 0;\n\
                             const int32_t _pw_out_rb = _pw_sliced ? tl_row_slice.out_row_base : 0;\n\
                             const uint8_t* const x_base = reinterpret_cast<const uint8_t*>(x) + static_cast<size_t>(_pw_lo - _pw_in_rb) * static_cast<size_t>(out_w) * static_cast<size_t>(K);\n\
                             auto* const out_pw_base = out + static_cast<size_t>(_pw_lo - _pw_out_rb) * static_cast<size_t>(out_w) * static_cast<size_t>(out_ch);\n\
                             const int M_pw = (_pw_hi - _pw_lo) * out_w;\n\
                             const int32_t n_m12 = (M_pw + 11) / 12;\n\
                             auto run_pw_tiles = [=](int32_t t_lo, int32_t t_hi) {{\n\
                                 auto* __restrict__ out_ptr = out_pw_base;\n\
                                 const int M = M_pw;\n\
{conv_epilogue_binds}\
{pw_fast_body}\
                                 alignas(64) int32_t c_tile16[6 * 16];\n\
                                 alignas(64) int32_t c_tile8[12 * 8];\n\
                                 for (int nb = 0; nb < n_blocks; ++nb) {{\n\
                                     const int c0 = nb * 16;\n\
                                     const int cn = std::min(16, out_ch - c0);\n\
                                     const int8_t* bp_nb = b_all_ptr + static_cast<size_t>(nb) * nb_bytes;\n\
                                     if (cn <= 8) {{\n\
                                         for (int32_t t = t_lo; t < t_hi; ++t) {{\n\
                                             const int r0 = t * 12;\n\
                                             const int rm12 = std::min(12, M - r0);\n\
                                             #if defined(__x86_64__) && (defined(__AVXVNNI__) || defined(__AVX512VNNI__))\n\
                                             if (rm12 == 12) {{\n\
                                                 GemmVnniAsmArgs gargs{{x_base + static_cast<size_t>(r0) * static_cast<size_t>(K), K, bp_nb, k_pad, c_tile8, 64}};\n\
                                                 gemm_vnni_12x8_asm_impl(&gargs);\n\
                                             }} else {{\n\
                                                 gemm_micro_vnni_12x8(x_base + static_cast<size_t>(r0) * static_cast<size_t>(K), K, bp_nb, k_pad, rm12, c_tile8, 64);\n\
                                             }}\n\
                                             #else\n\
                                             gemm_micro_vnni_12x8(x_base + static_cast<size_t>(r0) * static_cast<size_t>(K), K, bp_nb, k_pad, rm12, c_tile8, 64);\n\
                                             #endif\n\
                                             if (cn == 8) {{\n\
                                                 {pw_store8}\n\
                                             }} else {{\n\
                                                 for (int ri = 0; ri < rm12; ++ri) {{\n\
                                                     const int row = r0 + ri;\n\
                                                     auto* __restrict__ out_p = out_ptr + static_cast<size_t>(row) * static_cast<size_t>(out_ch) + static_cast<size_t>(c0);\n\
                                                     const int32_t* __restrict__ ct = c_tile8 + ri * 8;\n\
                                                     for (int ci = 0; ci < cn; ++ci) {{\n\
                                                         const int col = c0 + ci;\n\
                                                         float acc = static_cast<float>(ct[ci]);\n\
                                                         out_p[ci] = {st};\n\
                                                     }}\n\
                                                 }}\n\
                                             }}\n\
                                         }}\n\
                                     }} else {{\n\
                                         for (int32_t t = t_lo; t < t_hi; ++t) {{\n\
                                             const int r0 = t * 12;\n\
                                             const int rm12 = std::min(12, M - r0);\n\
                                             for (int sub = 0; sub < rm12; sub += 6) {{\n\
                                                 const int r_sub = r0 + sub;\n\
                                                 const int rm6 = std::min(6, rm12 - sub);\n\
                                                 #if defined(__x86_64__) && (defined(__AVXVNNI__) || defined(__AVX512VNNI__))\n\
                                                 if (rm6 == 6) {{\n\
                                                     GemmVnniAsmArgs gargs{{x_base + static_cast<size_t>(r_sub) * static_cast<size_t>(K), K, bp_nb, k_pad, c_tile16, 64}};\n\
                                                     gemm_vnni_6x16_asm_impl(&gargs);\n\
                                                 }} else {{\n\
                                                     gemm_micro_vnni_6x16(x_base + static_cast<size_t>(r_sub) * static_cast<size_t>(K), K, bp_nb, k_pad, rm6, c_tile16);\n\
                                                 }}\n\
                                                 #else\n\
                                                 gemm_micro_vnni_6x16(x_base + static_cast<size_t>(r_sub) * static_cast<size_t>(K), K, bp_nb, k_pad, rm6, c_tile16);\n\
                                                 #endif\n\
                                                 if (cn == 16) {{\n\
                                                     {pw_store16}\n\
                                                 }} else {{\n\
                                                     for (int ri = 0; ri < rm6; ++ri) {{\n\
                                                         const int row = r_sub + ri;\n\
                                                         auto* __restrict__ out_p = out_ptr + static_cast<size_t>(row) * static_cast<size_t>(out_ch) + static_cast<size_t>(c0);\n\
                                                         const int32_t* __restrict__ ct = c_tile16 + ri * 16;\n\
                                                         for (int ci = 0; ci < cn; ++ci) {{\n\
                                                             const int col = c0 + ci;\n\
                                                             float acc = static_cast<float>(ct[ci]);\n\
                                                             out_p[ci] = {st};\n\
                                                         }}\n\
                                                     }}\n\
                                                 }}\n\
                                             }}\n\
                                         }}\n\
                                     }}\n\
                                 }}\n\
                             }};\n\
                             if (_pw_sliced) {{\n\
                                 run_pw_tiles(0, n_m12);\n\
                             }} else if (tl_active_graph_ctx != nullptr || (total_macs >= 65536LL && n_m12 >= 8)) {{\n\
                                 const int32_t p_chunk = std::max(4, std::min(8, n_m12 / 32));\n\
                                 get_kernel_hybrid_pool().parallel_for(n_m12, p_chunk, std::min(n_m12 / 3, 32), total_macs >= 8000000LL, run_pw_tiles);\n\
                             }} else {{\n\
                                 run_pw_tiles(0, n_m12);\n\
                             }}\n\
                             return;\n\
                         }}\n\
                         #if defined(__AVXVNNI__) && defined(__x86_64__)\n\
                         const bool can_direct_vnni = (!{is_signed_a}) && (kKh == kKw) && ((in_ch & 3) == 0) && (!{is_8x12});\n\
                         if (can_direct_vnni) {{\n\
                             const uint8_t* const x_base = reinterpret_cast<const uint8_t*>(x);\n\
                             const size_t x_row_bytes = static_cast<size_t>(in_w) * static_cast<size_t>(in_ch);\n\
                             const int ic4 = in_ch >> 2;\n\
                             const int ox_lo = std::min(out_w, (kPad + kStride - 1) / kStride);\n\
                             const int ox_hi = (in_w + kPad >= kKw) ? std::min(out_w, (in_w + kPad - kKw) / kStride + 1) : ox_lo;\n\
                             const int row_in_bytes = kKh * in_w * in_ch;\n\
                             const int ox_tile = (n_blocks > 1 && row_in_bytes > 18432) ? 60 : out_w;\n\
{direct_fast_dispatch}\
                             auto run_direct_rows = [=](int32_t y_lo, int32_t y_hi) {{\n\
                                 auto* __restrict__ out_ptr = out;\n\
{conv_epilogue_binds}\
                                 alignas(64) int32_t c_tile[96];\n\
                                 for (int32_t oh = y_lo; oh < y_hi; ++oh) {{\n\
                                     const uint8_t* sp_rows[kKh];\n\
                                     for (int ky = 0; ky < kKh; ++ky) {{\n\
                                         const int iy = oh * kStride + ky - kPad;\n\
                                         sp_rows[ky] = (static_cast<unsigned>(iy) < static_cast<unsigned>(in_h))\n\
                                             ? (x_base + static_cast<size_t>(iy) * x_row_bytes) : nullptr;\n\
                                     }}\n\
                                     auto do_px8 = [&](int ow, int c0, int cn, const int8_t* bp_nb) {{\n\
                                         __m256i a0 = _mm256_setzero_si256();\n\
                                         const int ix0 = ow * kStride - kPad;\n\
                                         for (int ky = 0; ky < kKh; ++ky) {{\n\
                                             const uint8_t* xrow = sp_rows[ky];\n\
                                             if (!xrow) continue;\n\
                                             for (int kx = 0; kx < kKw; ++kx) {{\n\
                                                 const int ix = ix0 + kx;\n\
                                                 if (static_cast<unsigned>(ix) >= static_cast<unsigned>(in_w)) continue;\n\
                                                 const uint8_t* px = xrow + static_cast<size_t>(ix) * static_cast<size_t>(in_ch);\n\
                                                 const int8_t* wp = bp_nb + static_cast<size_t>(ky * kKw + kx) * static_cast<size_t>(ic4) * 64;\n\
                                                 for (int ig = 0; ig < ic4; ++ig) {{\n\
                                                     int32_t xv_i;\n\
                                                     std::memcpy(&xv_i, px + ig * 4, 4);\n\
                                                     a0 = _mm256_dpbusd_epi32(a0, _mm256_set1_epi32(xv_i),\n\
                                                         _mm256_loadu_si256(reinterpret_cast<const __m256i*>(wp + ig * 64)));\n\
                                                 }}\n\
                                             }}\n\
                                         }}\n\
                                         alignas(32) int32_t _px_ct[8];\n\
                                         _mm256_store_si256(reinterpret_cast<__m256i*>(_px_ct), a0);\n\
                                         const int row = oh * out_w + ow;\n\
                                         if (cn == 8) {{\n\
                                             {dir_px8_store}\n\
                                         }} else {{\n\
                                             auto* __restrict__ out_p = out_ptr + static_cast<size_t>(row) * static_cast<size_t>(out_ch) + static_cast<size_t>(c0);\n\
                                             for (int ci = 0; ci < cn; ++ci) {{\n\
                                                 const int col = c0 + ci;\n\
                                                 float acc = static_cast<float>(_px_ct[ci]);\n\
                                                 out_p[ci] = {st};\n\
                                             }}\n\
                                         }}\n\
                                     }};\n\
                                     auto do_px16 = [&](int ow, int c0, int cn, const int8_t* bp_nb) {{\n\
                                         __m256i a0 = _mm256_setzero_si256();\n\
                                         __m256i a1 = _mm256_setzero_si256();\n\
                                         const int ix0 = ow * kStride - kPad;\n\
                                         for (int ky = 0; ky < kKh; ++ky) {{\n\
                                             const uint8_t* xrow = sp_rows[ky];\n\
                                             if (!xrow) continue;\n\
                                             for (int kx = 0; kx < kKw; ++kx) {{\n\
                                                 const int ix = ix0 + kx;\n\
                                                 if (static_cast<unsigned>(ix) >= static_cast<unsigned>(in_w)) continue;\n\
                                                 const uint8_t* px = xrow + static_cast<size_t>(ix) * static_cast<size_t>(in_ch);\n\
                                                 const int8_t* wp = bp_nb + static_cast<size_t>(ky * kKw + kx) * static_cast<size_t>(ic4) * 64;\n\
                                                 for (int ig = 0; ig < ic4; ++ig) {{\n\
                                                     int32_t xv_i;\n\
                                                     std::memcpy(&xv_i, px + ig * 4, 4);\n\
                                                     __m256i xv = _mm256_set1_epi32(xv_i);\n\
                                                     a0 = _mm256_dpbusd_epi32(a0, xv, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(wp + ig * 64)));\n\
                                                     a1 = _mm256_dpbusd_epi32(a1, xv, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(wp + ig * 64 + 32)));\n\
                                                 }}\n\
                                             }}\n\
                                         }}\n\
                                         alignas(32) int32_t _px_ct[16];\n\
                                         _mm256_store_si256(reinterpret_cast<__m256i*>(_px_ct), a0);\n\
                                         _mm256_store_si256(reinterpret_cast<__m256i*>(_px_ct + 8), a1);\n\
                                         const int row = oh * out_w + ow;\n\
                                         if (cn == 16) {{\n\
                                             {dir_px16_store}\n\
                                         }} else {{\n\
                                             auto* __restrict__ out_p = out_ptr + static_cast<size_t>(row) * static_cast<size_t>(out_ch) + static_cast<size_t>(c0);\n\
                                             for (int ci = 0; ci < cn; ++ci) {{\n\
                                                 const int col = c0 + ci;\n\
                                                 float acc = static_cast<float>(_px_ct[ci]);\n\
                                                 out_p[ci] = {st};\n\
                                             }}\n\
                                         }}\n\
                                     }};\n\
                                     if (ox_lo > 0) {{\n\
                                         for (int nb = 0; nb < n_blocks; ++nb) {{\n\
                                             const int c0 = nb * 16;\n\
                                             const int cn = std::min(16, out_ch - c0);\n\
                                             const int8_t* bp_nb = b_all_ptr + static_cast<size_t>(nb) * nb_bytes;\n\
                                             if (cn <= 8) {{\n\
                                                 for (int ow = 0; ow < ox_lo; ++ow) do_px8(ow, c0, cn, bp_nb);\n\
                                             }} else {{\n\
                                                 for (int ow = 0; ow < ox_lo; ++ow) do_px16(ow, c0, cn, bp_nb);\n\
                                             }}\n\
                                         }}\n\
                                     }}\n\
                                     for (int ox_s = ox_lo; ox_s < ox_hi; ox_s += ox_tile) {{\n\
                                         const int ox_e = std::min(ox_hi, ox_s + ox_tile);\n\
                                         const bool is_last = (ox_e >= ox_hi);\n\
                                         for (int nb = 0; nb < n_blocks; ++nb) {{\n\
                                             const int c0 = nb * 16;\n\
                                             const int cn = std::min(16, out_ch - c0);\n\
                                             const int8_t* bp_nb = b_all_ptr + static_cast<size_t>(nb) * nb_bytes;\n\
                                             if (cn <= 8) {{\n\
                                                 int ow0 = ox_s;\n\
                                                 for (; ow0 + 12 <= ox_e; ow0 += 12) {{\n\
                                                     const int ix0_strip = ow0 * kStride - kPad;\n\
                                                     VnniAsmArgs dargs{{sp_rows, kKh, static_cast<int64_t>(ix0_strip) * static_cast<int64_t>(in_ch), static_cast<int64_t>(in_ch), static_cast<int64_t>(kStride) * static_cast<int64_t>(in_ch), static_cast<int64_t>(in_ch), static_cast<int64_t>(ic4) * 64, bp_nb, reinterpret_cast<__m256i*>(c_tile)}};\n\
                                                     vnni_accum_8x12_asm(&dargs);\n\
                                                     const int r0 = oh * out_w + ow0;\n\
                                                     if (cn == 8) {{\n\
                                                         {dir_store8}\n\
                                                     }} else {{\n\
                                                         for (int ri = 0; ri < 12; ++ri) {{\n\
                                                             const int row = r0 + ri;\n\
                                                             auto* __restrict__ out_p = out_ptr + static_cast<size_t>(row) * static_cast<size_t>(out_ch) + static_cast<size_t>(c0);\n\
                                                             const int32_t* __restrict__ ct = c_tile + ri * 8;\n\
                                                             for (int ci = 0; ci < cn; ++ci) {{\n\
                                                                 const int col = c0 + ci;\n\
                                                                 float acc = static_cast<float>(ct[ci]);\n\
                                                                 out_p[ci] = {st};\n\
                                                             }}\n\
                                                         }}\n\
                                                     }}\n\
                                                 }}\n\
                                                 if (is_last) {{\n\
                                                     for (; ow0 < out_w; ++ow0) do_px8(ow0, c0, cn, bp_nb);\n\
                                                 }}\n\
                                             }} else {{\n\
                                                 int ow0 = ox_s;\n\
                                                 for (; ow0 + 6 <= ox_e; ow0 += 6) {{\n\
                                                     const int ix0_strip = ow0 * kStride - kPad;\n\
                                                     VnniAsmArgs dargs{{sp_rows, kKh, static_cast<int64_t>(ix0_strip) * static_cast<int64_t>(in_ch), static_cast<int64_t>(in_ch), static_cast<int64_t>(kStride) * static_cast<int64_t>(in_ch), static_cast<int64_t>(in_ch), static_cast<int64_t>(ic4) * 64, bp_nb, reinterpret_cast<__m256i*>(c_tile)}};\n\
                                                     vnni_accum_16x6_asm(&dargs);\n\
                                                     const int r0 = oh * out_w + ow0;\n\
                                                     if (cn == 16) {{\n\
                                                         {dir_store16}\n\
                                                     }} else {{\n\
                                                         for (int ri = 0; ri < 6; ++ri) {{\n\
                                                             const int row = r0 + ri;\n\
                                                             auto* __restrict__ out_p = out_ptr + static_cast<size_t>(row) * static_cast<size_t>(out_ch) + static_cast<size_t>(c0);\n\
                                                             const int32_t* __restrict__ ct = c_tile + ri * 16;\n\
                                                             for (int ci = 0; ci < cn; ++ci) {{\n\
                                                                 const int col = c0 + ci;\n\
                                                                 float acc = static_cast<float>(ct[ci]);\n\
                                                                 out_p[ci] = {st};\n\
                                                             }}\n\
                                                         }}\n\
                                                     }}\n\
                                                 }}\n\
                                                 if (is_last) {{\n\
                                                     for (; ow0 < out_w; ++ow0) do_px16(ow0, c0, cn, bp_nb);\n\
                                                 }}\n\
                                             }}\n\
                                         }}\n\
                                     }}\n\
                                     if (ox_hi <= ox_lo) {{\n\
                                         for (int nb = 0; nb < n_blocks; ++nb) {{\n\
                                             const int c0 = nb * 16;\n\
                                             const int cn = std::min(16, out_ch - c0);\n\
                                             const int8_t* bp_nb = b_all_ptr + static_cast<size_t>(nb) * nb_bytes;\n\
                                             if (cn <= 8) {{\n\
                                                 for (int ow = ox_lo; ow < out_w; ++ow) do_px8(ow, c0, cn, bp_nb);\n\
                                             }} else {{\n\
                                                 for (int ow = ox_lo; ow < out_w; ++ow) do_px16(ow, c0, cn, bp_nb);\n\
                                             }}\n\
                                         }}\n\
                                     }}\n\
                                 }}\n\
                             }};\n\
                             if (tl_active_graph_ctx != nullptr || (total_macs >= 65536LL && out_h >= 4)) {{\n\
                                 const int32_t p_chunk = (out_h >= 160) ? 4 : ((out_h >= 64) ? 2 : 1);\n\
                                 get_kernel_hybrid_pool().parallel_for(out_h, p_chunk, std::min(out_h / 3, 16), total_macs >= 8000000LL, run_direct_rows);\n\
                             }} else {{\n\
                                 run_direct_rows(0, out_h);\n\
                             }}\n\
                             return;\n\
                         }}\n\
                         #endif\n\
                         const bool _fb_sliced = (tl_row_slice.row_lo >= 0);\n\
                         const int32_t _fb_in_rb = _fb_sliced ? tl_row_slice.in_row_base : 0;\n\
                         const int32_t _fb_out_rb = _fb_sliced ? tl_row_slice.out_row_base : 0;\n\
                         auto run_rows = [=](int32_t y_lo, int32_t y_hi) {{\n\
                             auto* __restrict__ out_ptr = out;\n\
{conv_epilogue_binds}\
                             thread_local std::vector<uint8_t> a_patch;\n\
                             const size_t ap_bytes = static_cast<size_t>(std::max(12, kMr)) * static_cast<size_t>(k_pad);\n\
                             if (a_patch.size() < ap_bytes) a_patch.resize(ap_bytes);\n\
                             uint8_t* const a_patch_ptr = a_patch.data();\n\
                             alignas(64) int32_t c_tile[kMr * kNr];\n\
                             const uint8_t* const x_base = reinterpret_cast<const uint8_t*>(x);\n\
                             const size_t x_row_bytes = static_cast<size_t>(in_w) * static_cast<size_t>(in_ch);\n\
                             for (int32_t oh = y_lo; oh < y_hi; ++oh) {{",
                    shape.mr, shape.nr,
                );
                let _ = writeln!(
                    out,
                    "                                 for (int ow0 = 0; ow0 < out_w; ow0 += kMr) {{\n\
                                     const int rm = std::min(kMr, out_w - ow0);\n\
                                     const int r0 = oh * out_w + ow0;\n\
                                     const int out_r0 = (oh - _fb_out_rb) * out_w + ow0;\n\
                                     const uint8_t* a_strip = nullptr;\n\
                                     if ({is_pointwise} && !{is_signed_a} && (K == k_pad)) {{\n\
                                         a_strip = x_base + static_cast<size_t>((oh - _fb_in_rb) * out_w + ow0) * static_cast<size_t>(in_ch);\n\
                                     }} else {{\n\
                                         for (int ri = 0; ri < rm; ++ri) {{\n\
                                             const int ow = ow0 + ri;\n\
                                             uint8_t* dst = a_patch_ptr + static_cast<size_t>(ri) * static_cast<size_t>(k_pad);\n\
                                             int off = 0;\n\
                                             for (int ky = 0; ky < kKh; ++ky) {{\n\
                                                 const int iy = oh * kStride + ky - kPad;\n\
                                                 if (static_cast<unsigned>(iy) >= static_cast<unsigned>(in_h)) {{\n\
                                                     std::memset(dst + off, {pad_byte}, static_cast<size_t>(kKw) * static_cast<size_t>(in_ch));\n\
                                                     off += kKw * in_ch;\n\
                                                     continue;\n\
                                                 }}\n\
                                                 const uint8_t* xrow = x_base + static_cast<size_t>(iy - _fb_in_rb) * x_row_bytes;\n\
                                                 const int ix0 = ow * kStride - kPad;\n\
                                                 if (!{is_signed_a} && ix0 >= 0 && ix0 + kKw <= in_w) {{\n\
                                                     std::memcpy(dst + off, xrow + static_cast<size_t>(ix0) * static_cast<size_t>(in_ch), static_cast<size_t>(kKw) * static_cast<size_t>(in_ch));\n\
                                                     off += kKw * in_ch;\n\
                                                 }} else {{\n\
                                                     for (int kx = 0; kx < kKw; ++kx) {{\n\
                                                         const int ix = ix0 + kx;\n\
                                                         if (static_cast<unsigned>(ix) < static_cast<unsigned>(in_w)) {{\n\
                                                             const uint8_t* src = xrow + static_cast<size_t>(ix) * static_cast<size_t>(in_ch);\n\
                                                             if ({is_signed_a}) {{\n\
                                                                 for (int ic = 0; ic < in_ch; ++ic) dst[off + ic] = static_cast<uint8_t>(src[ic] ^ 0x80u);\n\
                                                             }} else {{\n\
                                                                 std::memcpy(dst + off, src, static_cast<size_t>(in_ch));\n\
                                                             }}\n\
                                                         }} else {{\n\
                                                             std::memset(dst + off, {pad_byte}, static_cast<size_t>(in_ch));\n\
                                                         }}\n\
                                                         off += in_ch;\n\
                                                     }}\n\
                                                 }}\n\
                                             }}\n\
                                             for (int kk = K; kk < k_pad; ++kk) dst[kk] = 0u;\n\
                                         }}\n\
                                         a_strip = a_patch_ptr;\n\
                                     }}\n\
                                     for (int nb = 0; nb < n_blocks; ++nb) {{\n\
                                         const int c0 = nb * kNr;\n\
                                         const int cn = std::min(kNr, out_ch - c0);\n\
                                         const int8_t* bp_nb = b_all_ptr + static_cast<size_t>(nb) * nb_bytes;\n\
                                         {micro_call}\n\
                                         if (cn == kNr) {{\n\
                                             for (int ri = 0; ri < rm; ++ri) {{\n\
                                                 const int row = r0 + ri;\n\
                                                 auto* __restrict__ out_p = out_ptr + static_cast<size_t>(out_r0 + ri) * static_cast<size_t>(out_ch) + static_cast<size_t>(c0);\n\
                                                 const int32_t* __restrict__ ct = c_tile + ri * kNr;\n\
                                                 #if defined(__GNUC__) && !defined(__clang__)\n\
                                                 #pragma GCC ivdep\n\
                                                 #endif\n\
                                                 for (int ci = 0; ci < kNr; ++ci) {{\n\
                                                     const int col = c0 + ci;\n\
                                                     int32_t acc_i32 = ct[ci];\n\
                                                     if ({is_signed_a}) acc_i32 -= 128 * b_sum_ptr[col];\n\
                                                     float acc = static_cast<float>(acc_i32);\n\
                                                     out_p[ci] = {st};\n\
                                                 }}\n\
                                             }}\n\
                                         }} else {{\n\
                                             for (int ri = 0; ri < rm; ++ri) {{\n\
                                                 const int row = r0 + ri;\n\
                                                 auto* __restrict__ out_p = out_ptr + static_cast<size_t>(out_r0 + ri) * static_cast<size_t>(out_ch) + static_cast<size_t>(c0);\n\
                                                 const int32_t* __restrict__ ct = c_tile + ri * kNr;\n\
                                                 for (int ci = 0; ci < cn; ++ci) {{\n\
                                                     const int col = c0 + ci;\n\
                                                     int32_t acc_i32 = ct[ci];\n\
                                                     if ({is_signed_a}) acc_i32 -= 128 * b_sum_ptr[col];\n\
                                                     float acc = static_cast<float>(acc_i32);\n\
                                                     out_p[ci] = {st};\n\
                                                 }}\n\
                                             }}\n\
                                         }}\n\
                                     }}\n\
                                 }}\n\
                             }}\n\
                         }};\n\
                         if (_fb_sliced) {{\n\
                             const int32_t _lo = tl_row_slice.row_lo;\n\
                             const int32_t _hi = std::min(tl_row_slice.row_hi, out_h);\n\
                             if (_hi > _lo) run_rows(_lo, _hi);\n\
                         }} else if (tl_active_graph_ctx != nullptr || (total_macs >= 65536LL && out_h >= 4)) {{\n\
                             const int32_t p_chunk = (out_h >= 160) ? 4 : ((out_h >= 64) ? 2 : 1);\n\
                             get_kernel_hybrid_pool().parallel_for(out_h, p_chunk, std::min(out_h / 3, 16), total_macs >= 8000000LL, run_rows);\n\
                         }} else {{\n\
                             run_rows(0, out_h);\n\
                         }}",
                    pad_byte = if is_signed_a { "0x80" } else { "0" },
                );
            } else {
                let f32_mma = if shape.is_vnni {
                    resolve_cpu_mma(arch, MmaInst::None, QuantEncoding::F32, QuantEncoding::F32)
                } else {
                    mma
                };
                let f32_shape = cpu_mma_shape(f32_mma);
                let micro_call = match f32_mma {
                    MmaInst::CpuAvx512Fma32x6 => {
                        "gemm_micro_f32_6x32(a_strip, K, bp_nb, K, rm, c_tile);"
                    }
                    MmaInst::CpuNeonFma8x4 => {
                        "gemm_micro_f32_4x8(a_strip, K, bp_nb, K, rm, c_tile);"
                    }
                    _ => "gemm_micro_f32_4x16(a_strip, K, bp_nb, K, rm, c_tile);",
                };
                let w_elem = if packed_weights && spec.weight_enc == QuantEncoding::Int8 {
                    if is_pointwise {
                        "static_cast<float>(reinterpret_cast<const int8_t*>(w)[(static_cast<size_t>((c0 + ci) >> 4) * static_cast<size_t>((in_ch + 3) >> 2) + static_cast<size_t>(kk >> 2)) * 64 + static_cast<size_t>(((c0 + ci) & 15) >> 3) * 32 + static_cast<size_t>((c0 + ci) & 7) * 4 + static_cast<size_t>(kk & 3)])".to_owned()
                    } else {
                        "static_cast<float>(reinterpret_cast<const int8_t*>(w)[(((static_cast<size_t>((c0 + ci) >> 4) * static_cast<size_t>(kKh * kKw) + static_cast<size_t>(kk / in_ch)) * static_cast<size_t>((in_ch + 3) >> 2) + static_cast<size_t>((kk % in_ch) >> 2)) * 64) + static_cast<size_t>(((c0 + ci) & 15) >> 3) * 32 + static_cast<size_t>((c0 + ci) & 7) * 4 + static_cast<size_t>((kk % in_ch) & 3)])".to_owned()
                    }
                } else if packed_weights && spec.weight_enc == QuantEncoding::F32 {
                    "reinterpret_cast<const float*>(w)[(static_cast<size_t>((c0 + ci) >> 3) * static_cast<size_t>(K) + static_cast<size_t>(kk)) * 8 + static_cast<size_t>((c0 + ci) & 7)]".to_owned()
                } else {
                    cpu_load_w(
                        "w",
                        None,
                        "static_cast<size_t>(c0 + ci)",
                        "static_cast<size_t>(kk)",
                        "K",
                    )
                };
                if packed_weights
                    && spec.weight_enc == QuantEncoding::F32
                    && spec.act_enc == QuantEncoding::F32
                    && spec.out_enc == QuantEncoding::F32
                    && kernel_h == kernel_w
                    && let Some(fp32_epi) =
                        match_fp32_conv_epilogue(spec.epilogue.as_ref(), &buf_encs)
                {
                    let bias_load0 = fp32_epi.bias_buf.as_ref().map_or_else(
                        || "_mm256_setzero_ps()".to_owned(),
                        |b| format!("_mm256_loadu_ps(_arg_{b} + ob * 8)"),
                    );
                    let bias_load1 = fp32_epi.bias_buf.as_ref().map_or_else(
                        || "_mm256_setzero_ps()".to_owned(),
                        |b| format!("_mm256_loadu_ps(_arg_{b} + (ob + 1) * 8)"),
                    );
                    let (res_row_decl, res_add_pair, res_add_single) = if let Some(ref rb) =
                        fp32_epi.res_buf
                    {
                        (
                            format!(
                                "const float* __restrict__ res_row = _arg_{rb} + static_cast<size_t>(oh) * static_cast<size_t>(out_w) * static_cast<size_t>(out_ch);"
                            ),
                            "a0 = _mm256_add_ps(a0, _mm256_loadu_ps(res_row + off0));\n\
                                 a1 = _mm256_add_ps(a1, _mm256_loadu_ps(res_row + off0 + 8));"
                                .to_owned(),
                            "a0 = _mm256_add_ps(a0, _mm256_loadu_ps(res_row + off0));".to_owned(),
                        )
                    } else {
                        (String::new(), String::new(), String::new())
                    };
                    let relu_pair = if fp32_epi.relu {
                        "a0 = _mm256_max_ps(a0, vzero); a1 = _mm256_max_ps(a1, vzero);"
                    } else {
                        ""
                    };
                    let relu_single = if fp32_epi.relu {
                        "a0 = _mm256_max_ps(a0, vzero);"
                    } else {
                        ""
                    };
                    let _ = writeln!(
                        out,
                        "#if defined(__AVX2__) && defined(__FMA__)\n\
                         if ((out_ch & 7) == 0) {{\n\
                             const int oc_blocks = out_ch >> 3;\n\
                             const size_t w_ob_stride = static_cast<size_t>(kKh * kKw) * static_cast<size_t>(in_ch) * 8;\n\
                             const size_t x_step = static_cast<size_t>(kStride) * static_cast<size_t>(in_ch);\n\
                             const int ox_lo = (kPad + kStride - 1) / kStride;\n\
                             const int ox_hi = std::min(out_w, (in_w + kPad - kKw) / kStride + 1);\n\
                             const float* __restrict__ in_base = reinterpret_cast<const float*>(x);\n\
                             const float* __restrict__ w_p = reinterpret_cast<const float*>(w);\n\
                             float* __restrict__ out_base = reinterpret_cast<float*>(out);\n\
                             auto run_fp32_direct = [=](int32_t y_lo, int32_t y_hi) {{\n\
                                 const __m256 vzero = _mm256_setzero_ps();\n\
                                 for (int32_t oh = y_lo; oh < y_hi; ++oh) {{\n\
                                     float* __restrict__ out_row = out_base + static_cast<size_t>(oh) * static_cast<size_t>(out_w) * static_cast<size_t>(out_ch);\n\
                                     {res_row_decl}\n\
                                     const float* in_rows[kKh];\n\
                                     for (int ky = 0; ky < kKh; ++ky) {{\n\
                                         const int iy = oh * kStride + ky - kPad;\n\
                                         in_rows[ky] = (static_cast<unsigned>(iy) < static_cast<unsigned>(in_h))\n\
                                             ? (in_base + static_cast<size_t>(iy) * static_cast<size_t>(in_w) * static_cast<size_t>(in_ch)) : nullptr;\n\
                                     }}\n\
                                     auto store_pair = [&](int ox, int ob, __m256 a0, __m256 a1) {{\n\
                                         const size_t off0 = static_cast<size_t>(ox) * static_cast<size_t>(out_ch) + static_cast<size_t>(ob) * 8;\n\
                                         {res_add_pair}\n\
                                         {relu_pair}\n\
                                         _mm256_storeu_ps(out_row + off0, a0);\n\
                                         _mm256_storeu_ps(out_row + off0 + 8, a1);\n\
                                     }};\n\
                                     int ob = 0;\n\
                                     for (; ob + 1 < oc_blocks; ob += 2) {{\n\
                                         const float* __restrict__ wb0 = w_p + static_cast<size_t>(ob) * w_ob_stride;\n\
                                         const float* __restrict__ wb1 = wb0 + w_ob_stride;\n\
                                         const __m256 bv0 = {bias_load0};\n\
                                         const __m256 bv1 = {bias_load1};\n\
                                         auto do_px1 = [&](int ox) {{\n\
                                             __m256 a0 = bv0, a1 = bv1;\n\
                                             const int ix0 = ox * kStride - kPad;\n\
                                             for (int ky = 0; ky < kKh; ++ky) {{\n\
                                                 const float* in_row = in_rows[ky];\n\
                                                 if (!in_row) continue;\n\
                                                 for (int kx = 0; kx < kKw; ++kx) {{\n\
                                                     const int ix = ix0 + kx;\n\
                                                     if constexpr (kKw > 1) {{ if (static_cast<unsigned>(ix) >= static_cast<unsigned>(in_w)) continue; }}\n\
                                                     const float* px = in_row + static_cast<size_t>(ix) * static_cast<size_t>(in_ch);\n\
                                                     const float* wp0 = wb0 + static_cast<size_t>(ky * kKw + kx) * static_cast<size_t>(in_ch) * 8;\n\
                                                     const float* wp1 = wb1 + static_cast<size_t>(ky * kKw + kx) * static_cast<size_t>(in_ch) * 8;\n\
                                                     for (int ic = 0; ic < in_ch; ++ic) {{\n\
                                                         __m256 xv = _mm256_broadcast_ss(px + ic);\n\
                                                         a0 = _mm256_fmadd_ps(xv, _mm256_loadu_ps(wp0 + ic * 8), a0);\n\
                                                         a1 = _mm256_fmadd_ps(xv, _mm256_loadu_ps(wp1 + ic * 8), a1);\n\
                                                     }}\n\
                                                 }}\n\
                                             }}\n\
                                             store_pair(ox, ob, a0, a1);\n\
                                         }};\n\
                                         if constexpr (kKh == 3 && kStride == 1 && kPad == 1) {{\n\
                                             if ((out_w % 4 == 0) && out_w <= 32) {{\n\
                                                 for (int ox = 0; ox < out_w; ox += 4) {{\n\
                                                     __m256 a00 = bv0, a01 = bv0, a02 = bv0, a03 = bv0;\n\
                                                     __m256 a10 = bv1, a11 = bv1, a12 = bv1, a13 = bv1;\n\
                                                     const bool has_left = (ox > 0);\n\
                                                     const bool has_right = (ox + 4 < in_w);\n\
                                                     for (int ky = 0; ky < 3; ++ky) {{\n\
                                                         const float* in_row = in_rows[ky];\n\
                                                         if (!in_row) continue;\n\
                                                         {{\n\
                                                             const float* wp0 = wb0 + static_cast<size_t>(ky * 3 + 0) * static_cast<size_t>(in_ch) * 8;\n\
                                                             const float* wp1 = wb1 + static_cast<size_t>(ky * 3 + 0) * static_cast<size_t>(in_ch) * 8;\n\
                                                             const float* p1 = in_row + static_cast<size_t>(ox) * static_cast<size_t>(in_ch);\n\
                                                             const float* p2 = p1 + in_ch;\n\
                                                             const float* p3 = p2 + in_ch;\n\
                                                             if (has_left) {{\n\
                                                                 const float* p0 = p1 - in_ch;\n\
                                                                 for (int ic = 0; ic < in_ch; ++ic) {{\n\
                                                                     __m256 w0 = _mm256_loadu_ps(wp0 + ic * 8), w1 = _mm256_loadu_ps(wp1 + ic * 8), x;\n\
                                                                     x = _mm256_broadcast_ss(p0 + ic); a00 = _mm256_fmadd_ps(x, w0, a00); a10 = _mm256_fmadd_ps(x, w1, a10);\n\
                                                                     x = _mm256_broadcast_ss(p1 + ic); a01 = _mm256_fmadd_ps(x, w0, a01); a11 = _mm256_fmadd_ps(x, w1, a11);\n\
                                                                     x = _mm256_broadcast_ss(p2 + ic); a02 = _mm256_fmadd_ps(x, w0, a02); a12 = _mm256_fmadd_ps(x, w1, a12);\n\
                                                                     x = _mm256_broadcast_ss(p3 + ic); a03 = _mm256_fmadd_ps(x, w0, a03); a13 = _mm256_fmadd_ps(x, w1, a13);\n\
                                                                 }}\n\
                                                             }} else {{\n\
                                                                 for (int ic = 0; ic < in_ch; ++ic) {{\n\
                                                                     __m256 w0 = _mm256_loadu_ps(wp0 + ic * 8), w1 = _mm256_loadu_ps(wp1 + ic * 8), x;\n\
                                                                     x = _mm256_broadcast_ss(p1 + ic); a01 = _mm256_fmadd_ps(x, w0, a01); a11 = _mm256_fmadd_ps(x, w1, a11);\n\
                                                                     x = _mm256_broadcast_ss(p2 + ic); a02 = _mm256_fmadd_ps(x, w0, a02); a12 = _mm256_fmadd_ps(x, w1, a12);\n\
                                                                     x = _mm256_broadcast_ss(p3 + ic); a03 = _mm256_fmadd_ps(x, w0, a03); a13 = _mm256_fmadd_ps(x, w1, a13);\n\
                                                                 }}\n\
                                                             }}\n\
                                                         }}\n\
                                                         {{\n\
                                                             const float* wp0 = wb0 + static_cast<size_t>(ky * 3 + 1) * static_cast<size_t>(in_ch) * 8;\n\
                                                             const float* wp1 = wb1 + static_cast<size_t>(ky * 3 + 1) * static_cast<size_t>(in_ch) * 8;\n\
                                                             const float* p0 = in_row + static_cast<size_t>(ox) * static_cast<size_t>(in_ch);\n\
                                                             const float* p1 = p0 + in_ch, *p2 = p1 + in_ch, *p3 = p2 + in_ch;\n\
                                                             for (int ic = 0; ic < in_ch; ++ic) {{\n\
                                                                 __m256 w0 = _mm256_loadu_ps(wp0 + ic * 8), w1 = _mm256_loadu_ps(wp1 + ic * 8), x;\n\
                                                                 x = _mm256_broadcast_ss(p0 + ic); a00 = _mm256_fmadd_ps(x, w0, a00); a10 = _mm256_fmadd_ps(x, w1, a10);\n\
                                                                 x = _mm256_broadcast_ss(p1 + ic); a01 = _mm256_fmadd_ps(x, w0, a01); a11 = _mm256_fmadd_ps(x, w1, a11);\n\
                                                                 x = _mm256_broadcast_ss(p2 + ic); a02 = _mm256_fmadd_ps(x, w0, a02); a12 = _mm256_fmadd_ps(x, w1, a12);\n\
                                                                 x = _mm256_broadcast_ss(p3 + ic); a03 = _mm256_fmadd_ps(x, w0, a03); a13 = _mm256_fmadd_ps(x, w1, a13);\n\
                                                             }}\n\
                                                         }}\n\
                                                         {{\n\
                                                             const float* wp0 = wb0 + static_cast<size_t>(ky * 3 + 2) * static_cast<size_t>(in_ch) * 8;\n\
                                                             const float* wp1 = wb1 + static_cast<size_t>(ky * 3 + 2) * static_cast<size_t>(in_ch) * 8;\n\
                                                             const float* p0 = in_row + static_cast<size_t>(ox + 1) * static_cast<size_t>(in_ch);\n\
                                                             const float* p1 = p0 + in_ch, *p2 = p1 + in_ch;\n\
                                                             if (has_right) {{\n\
                                                                 const float* p3 = p2 + in_ch;\n\
                                                                 for (int ic = 0; ic < in_ch; ++ic) {{\n\
                                                                     __m256 w0 = _mm256_loadu_ps(wp0 + ic * 8), w1 = _mm256_loadu_ps(wp1 + ic * 8), x;\n\
                                                                     x = _mm256_broadcast_ss(p0 + ic); a00 = _mm256_fmadd_ps(x, w0, a00); a10 = _mm256_fmadd_ps(x, w1, a10);\n\
                                                                     x = _mm256_broadcast_ss(p1 + ic); a01 = _mm256_fmadd_ps(x, w0, a01); a11 = _mm256_fmadd_ps(x, w1, a11);\n\
                                                                     x = _mm256_broadcast_ss(p2 + ic); a02 = _mm256_fmadd_ps(x, w0, a02); a12 = _mm256_fmadd_ps(x, w1, a12);\n\
                                                                     x = _mm256_broadcast_ss(p3 + ic); a03 = _mm256_fmadd_ps(x, w0, a03); a13 = _mm256_fmadd_ps(x, w1, a13);\n\
                                                                 }}\n\
                                                             }} else {{\n\
                                                                 for (int ic = 0; ic < in_ch; ++ic) {{\n\
                                                                     __m256 w0 = _mm256_loadu_ps(wp0 + ic * 8), w1 = _mm256_loadu_ps(wp1 + ic * 8), x;\n\
                                                                     x = _mm256_broadcast_ss(p0 + ic); a00 = _mm256_fmadd_ps(x, w0, a00); a10 = _mm256_fmadd_ps(x, w1, a10);\n\
                                                                     x = _mm256_broadcast_ss(p1 + ic); a01 = _mm256_fmadd_ps(x, w0, a01); a11 = _mm256_fmadd_ps(x, w1, a11);\n\
                                                                     x = _mm256_broadcast_ss(p2 + ic); a02 = _mm256_fmadd_ps(x, w0, a02); a12 = _mm256_fmadd_ps(x, w1, a12);\n\
                                                                 }}\n\
                                                             }}\n\
                                                         }}\n\
                                                     }}\n\
                                                     store_pair(ox + 0, ob, a00, a10);\n\
                                                     store_pair(ox + 1, ob, a01, a11);\n\
                                                     store_pair(ox + 2, ob, a02, a12);\n\
                                                     store_pair(ox + 3, ob, a03, a13);\n\
                                                 }}\n\
                                                 continue;\n\
                                             }}\n\
                                         }}\n\
                                         int ox = 0;\n\
                                         for (; ox < ox_lo && ox < out_w; ++ox) do_px1(ox);\n\
                                         for (; ox + 5 <= ox_hi; ox += 5) {{\n\
                                             __m256 a00 = bv0, a01 = bv0, a02 = bv0, a03 = bv0, a04 = bv0;\n\
                                             __m256 a10 = bv1, a11 = bv1, a12 = bv1, a13 = bv1, a14 = bv1;\n\
                                             const int ix0 = ox * kStride - kPad;\n\
                                             for (int ky = 0; ky < kKh; ++ky) {{\n\
                                                 const float* in_row = in_rows[ky];\n\
                                                 if (!in_row) continue;\n\
                                                 for (int kx = 0; kx < kKw; ++kx) {{\n\
                                                     const float* p0 = in_row + static_cast<size_t>(ix0 + kx) * static_cast<size_t>(in_ch);\n\
                                                     const float* p1 = p0 + x_step, *p2 = p1 + x_step, *p3 = p2 + x_step, *p4 = p3 + x_step;\n\
                                                     const float* wp0 = wb0 + static_cast<size_t>(ky * kKw + kx) * static_cast<size_t>(in_ch) * 8;\n\
                                                     const float* wp1 = wb1 + static_cast<size_t>(ky * kKw + kx) * static_cast<size_t>(in_ch) * 8;\n\
                                                     for (int ic = 0; ic < in_ch; ++ic) {{\n\
                                                         __m256 w0 = _mm256_loadu_ps(wp0 + ic * 8), w1 = _mm256_loadu_ps(wp1 + ic * 8), x;\n\
                                                         x = _mm256_broadcast_ss(p0 + ic); a00 = _mm256_fmadd_ps(x, w0, a00); a10 = _mm256_fmadd_ps(x, w1, a10);\n\
                                                         x = _mm256_broadcast_ss(p1 + ic); a01 = _mm256_fmadd_ps(x, w0, a01); a11 = _mm256_fmadd_ps(x, w1, a11);\n\
                                                         x = _mm256_broadcast_ss(p2 + ic); a02 = _mm256_fmadd_ps(x, w0, a02); a12 = _mm256_fmadd_ps(x, w1, a12);\n\
                                                         x = _mm256_broadcast_ss(p3 + ic); a03 = _mm256_fmadd_ps(x, w0, a03); a13 = _mm256_fmadd_ps(x, w1, a13);\n\
                                                         x = _mm256_broadcast_ss(p4 + ic); a04 = _mm256_fmadd_ps(x, w0, a04); a14 = _mm256_fmadd_ps(x, w1, a14);\n\
                                                     }}\n\
                                                 }}\n\
                                             }}\n\
                                             store_pair(ox + 0, ob, a00, a10);\n\
                                             store_pair(ox + 1, ob, a01, a11);\n\
                                             store_pair(ox + 2, ob, a02, a12);\n\
                                             store_pair(ox + 3, ob, a03, a13);\n\
                                             store_pair(ox + 4, ob, a04, a14);\n\
                                         }}\n\
                                         for (; ox + 4 <= ox_hi; ox += 4) {{\n\
                                             __m256 a00 = bv0, a01 = bv0, a02 = bv0, a03 = bv0;\n\
                                             __m256 a10 = bv1, a11 = bv1, a12 = bv1, a13 = bv1;\n\
                                             const int ix0 = ox * kStride - kPad;\n\
                                             for (int ky = 0; ky < kKh; ++ky) {{\n\
                                                 const float* in_row = in_rows[ky];\n\
                                                 if (!in_row) continue;\n\
                                                 for (int kx = 0; kx < kKw; ++kx) {{\n\
                                                     const float* p0 = in_row + static_cast<size_t>(ix0 + kx) * static_cast<size_t>(in_ch);\n\
                                                     const float* p1 = p0 + x_step, *p2 = p1 + x_step, *p3 = p2 + x_step;\n\
                                                     const float* wp0 = wb0 + static_cast<size_t>(ky * kKw + kx) * static_cast<size_t>(in_ch) * 8;\n\
                                                     const float* wp1 = wb1 + static_cast<size_t>(ky * kKw + kx) * static_cast<size_t>(in_ch) * 8;\n\
                                                     for (int ic = 0; ic < in_ch; ++ic) {{\n\
                                                         __m256 w0 = _mm256_loadu_ps(wp0 + ic * 8), w1 = _mm256_loadu_ps(wp1 + ic * 8), x;\n\
                                                         x = _mm256_broadcast_ss(p0 + ic); a00 = _mm256_fmadd_ps(x, w0, a00); a10 = _mm256_fmadd_ps(x, w1, a10);\n\
                                                         x = _mm256_broadcast_ss(p1 + ic); a01 = _mm256_fmadd_ps(x, w0, a01); a11 = _mm256_fmadd_ps(x, w1, a11);\n\
                                                         x = _mm256_broadcast_ss(p2 + ic); a02 = _mm256_fmadd_ps(x, w0, a02); a12 = _mm256_fmadd_ps(x, w1, a12);\n\
                                                         x = _mm256_broadcast_ss(p3 + ic); a03 = _mm256_fmadd_ps(x, w0, a03); a13 = _mm256_fmadd_ps(x, w1, a13);\n\
                                                     }}\n\
                                                 }}\n\
                                             }}\n\
                                             store_pair(ox + 0, ob, a00, a10);\n\
                                             store_pair(ox + 1, ob, a01, a11);\n\
                                             store_pair(ox + 2, ob, a02, a12);\n\
                                             store_pair(ox + 3, ob, a03, a13);\n\
                                         }}\n\
                                         for (; ox + 2 <= ox_hi; ox += 2) {{\n\
                                             __m256 a00 = bv0, a01 = bv0, a10 = bv1, a11 = bv1;\n\
                                             const int ix0 = ox * kStride - kPad;\n\
                                             for (int ky = 0; ky < kKh; ++ky) {{\n\
                                                 const float* in_row = in_rows[ky];\n\
                                                 if (!in_row) continue;\n\
                                                 for (int kx = 0; kx < kKw; ++kx) {{\n\
                                                     const float* p0 = in_row + static_cast<size_t>(ix0 + kx) * static_cast<size_t>(in_ch);\n\
                                                     const float* p1 = p0 + x_step;\n\
                                                     const float* wp0 = wb0 + static_cast<size_t>(ky * kKw + kx) * static_cast<size_t>(in_ch) * 8;\n\
                                                     const float* wp1 = wb1 + static_cast<size_t>(ky * kKw + kx) * static_cast<size_t>(in_ch) * 8;\n\
                                                     for (int ic = 0; ic < in_ch; ++ic) {{\n\
                                                         __m256 w0 = _mm256_loadu_ps(wp0 + ic * 8), w1 = _mm256_loadu_ps(wp1 + ic * 8);\n\
                                                         __m256 x0 = _mm256_broadcast_ss(p0 + ic); a00 = _mm256_fmadd_ps(x0, w0, a00); a10 = _mm256_fmadd_ps(x0, w1, a10);\n\
                                                         __m256 x1 = _mm256_broadcast_ss(p1 + ic); a01 = _mm256_fmadd_ps(x1, w0, a01); a11 = _mm256_fmadd_ps(x1, w1, a11);\n\
                                                     }}\n\
                                                 }}\n\
                                             }}\n\
                                             store_pair(ox + 0, ob, a00, a10);\n\
                                             store_pair(ox + 1, ob, a01, a11);\n\
                                         }}\n\
                                         for (; ox < out_w; ++ox) do_px1(ox);\n\
                                     }}\n\
                                     if (ob < oc_blocks) {{\n\
                                         const float* __restrict__ wb0 = w_p + static_cast<size_t>(ob) * w_ob_stride;\n\
                                         const __m256 bv0 = {bias_load0};\n\
                                         for (int ox = 0; ox < out_w; ++ox) {{\n\
                                             __m256 a0 = bv0;\n\
                                             const int ix0 = ox * kStride - kPad;\n\
                                             for (int ky = 0; ky < kKh; ++ky) {{\n\
                                                 const float* in_row = in_rows[ky];\n\
                                                 if (!in_row) continue;\n\
                                                 for (int kx = 0; kx < kKw; ++kx) {{\n\
                                                     const int ix = ix0 + kx;\n\
                                                     if constexpr (kKw > 1) {{ if (static_cast<unsigned>(ix) >= static_cast<unsigned>(in_w)) continue; }}\n\
                                                     const float* px = in_row + static_cast<size_t>(ix) * static_cast<size_t>(in_ch);\n\
                                                     const float* wp0 = wb0 + static_cast<size_t>(ky * kKw + kx) * static_cast<size_t>(in_ch) * 8;\n\
                                                     for (int ic = 0; ic < in_ch; ++ic) {{\n\
                                                         a0 = _mm256_fmadd_ps(_mm256_broadcast_ss(px + ic), _mm256_loadu_ps(wp0 + ic * 8), a0);\n\
                                                     }}\n\
                                                 }}\n\
                                             }}\n\
                                             const size_t off0 = static_cast<size_t>(ox) * static_cast<size_t>(out_ch) + static_cast<size_t>(ob) * 8;\n\
                                             {res_add_single}\n\
                                             {relu_single}\n\
                                             _mm256_storeu_ps(out_row + off0, a0);\n\
                                         }}\n\
                                     }}\n\
                                 }}\n\
                             }};\n\
                             const int64_t total_macs = static_cast<int64_t>(M) * static_cast<int64_t>(out_ch) * static_cast<int64_t>(K);\n\
                             if (tl_active_graph_ctx != nullptr || (total_macs >= 32768LL && out_h >= 4)) {{\n\
                                 get_kernel_hybrid_pool().parallel_for(out_h, 2, std::min(out_h / 3, 16), total_macs >= 1500000LL, run_fp32_direct);\n\
                             }} else {{\n\
                                 run_fp32_direct(0, out_h);\n\
                             }}\n\
                             return;\n\
                         }}\n\
                         #endif"
                    );
                }
                let x_elem = cpu_load_act("x", "src_off + static_cast<size_t>(ic)");
                let is_direct_f32 = is_pointwise && spec.act_enc == QuantEncoding::F32;
                let _ = writeln!(
                    out,
                    "    constexpr int kMr = {};\n\
                         constexpr int kNr = {};\n\
                         const int n_blocks = (out_ch + kNr - 1) / kNr;\n\
                         const size_t nb_elems = static_cast<size_t>(K) * static_cast<size_t>(kNr);\n\
                         thread_local std::vector<float> b_all;\n\
                         if (b_all.size() < static_cast<size_t>(n_blocks) * nb_elems) b_all.resize(static_cast<size_t>(n_blocks) * nb_elems);\n\
                         for (int nb = 0; nb < n_blocks; ++nb) {{\n\
                             const int c0 = nb * kNr;\n\
                             const int cn = std::min(kNr, out_ch - c0);\n\
                             float* bp_base = b_all.data() + static_cast<size_t>(nb) * nb_elems;\n\
                             for (int kk = 0; kk < K; ++kk) {{\n\
                                 float* bp = bp_base + static_cast<size_t>(kk) * static_cast<size_t>(kNr);\n\
                                 for (int ci = 0; ci < cn; ++ci) bp[ci] = {w_elem};\n\
                                 for (int ci = cn; ci < kNr; ++ci) bp[ci] = 0.0f;\n\
                             }}\n\
                         }}\n\
                         const float* b_all_ptr = b_all.data();\n\
                         const bool _fb_sliced = (tl_row_slice.row_lo >= 0);\n\
                         const int32_t _fb_in_rb = _fb_sliced ? tl_row_slice.in_row_base : 0;\n\
                         const int32_t _fb_out_rb = _fb_sliced ? tl_row_slice.out_row_base : 0;\n\
                         auto run_rows = [=](int32_t y_lo, int32_t y_hi) {{\n\
                             auto* __restrict__ out_ptr = out;\n\
{conv_epilogue_binds}\
                             thread_local std::vector<float> a_patch;\n\
                             const size_t ap_elems = static_cast<size_t>(kMr) * static_cast<size_t>(K);\n\
                             if (!{is_direct_f32} && a_patch.size() < ap_elems) a_patch.resize(ap_elems);\n\
                             float* const a_patch_ptr = {is_direct_f32} ? nullptr : a_patch.data();\n\
                             alignas(64) float c_tile[kMr * kNr];\n\
                             for (int32_t oh = y_lo; oh < y_hi; ++oh) {{\n\
                                 for (int ow0 = 0; ow0 < out_w; ow0 += kMr) {{\n\
                                     const int rm = std::min(kMr, out_w - ow0);\n\
                                     const int r0 = oh * out_w + ow0;\n\
                                     const int out_r0 = (oh - _fb_out_rb) * out_w + ow0;\n\
                                     const float* a_strip = nullptr;\n\
                                     if ({is_direct_f32}) {{\n\
                                         a_strip = reinterpret_cast<const float*>(x) + static_cast<size_t>((oh - _fb_in_rb) * out_w + ow0) * static_cast<size_t>(in_ch);\n\
                                     }} else {{\n\
                                         for (int ri = 0; ri < rm; ++ri) {{\n\
                                             const int ow = ow0 + ri;\n\
                                             float* dst = a_patch_ptr + static_cast<size_t>(ri) * static_cast<size_t>(K);\n\
                                             int off = 0;\n\
                                             for (int ky = 0; ky < kKh; ++ky) {{\n\
                                                 const int iy = oh * kStride + ky - kPad;\n\
                                                 if (static_cast<unsigned>(iy) >= static_cast<unsigned>(in_h)) {{\n\
                                                     std::memset(dst + off, 0, static_cast<size_t>(kKw) * static_cast<size_t>(in_ch) * sizeof(float));\n\
                                                     off += kKw * in_ch;\n\
                                                     continue;\n\
                                                 }}\n\
                                                 const int ix0 = ow * kStride - kPad;\n\
                                                 if ({is_f32_act} && ix0 >= 0 && ix0 + kKw <= in_w) {{\n\
                                                     const size_t src_off = (static_cast<size_t>(iy - _fb_in_rb) * static_cast<size_t>(in_w) + static_cast<size_t>(ix0)) * static_cast<size_t>(in_ch);\n\
                                                     std::memcpy(dst + off, reinterpret_cast<const float*>(x) + src_off, static_cast<size_t>(kKw) * static_cast<size_t>(in_ch) * sizeof(float));\n\
                                                     off += kKw * in_ch;\n\
                                                 }} else {{\n\
                                                     for (int kx = 0; kx < kKw; ++kx) {{\n\
                                                         const int ix = ix0 + kx;\n\
                                                         if (static_cast<unsigned>(ix) < static_cast<unsigned>(in_w)) {{\n\
                                                             const size_t src_off = (static_cast<size_t>(iy - _fb_in_rb) * static_cast<size_t>(in_w) + static_cast<size_t>(ix)) * static_cast<size_t>(in_ch);\n\
                                                             for (int ic = 0; ic < in_ch; ++ic) dst[off + ic] = {x_elem};\n\
                                                         }} else {{\n\
                                                             std::memset(dst + off, 0, static_cast<size_t>(in_ch) * sizeof(float));\n\
                                                         }}\n\
                                                         off += in_ch;\n\
                                                     }}\n\
                                                 }}\n\
                                             }}\n\
                                         }}\n\
                                         a_strip = a_patch_ptr;\n\
                                     }}\n\
                                     for (int nb = 0; nb < n_blocks; ++nb) {{\n\
                                         const int c0 = nb * kNr;\n\
                                         const int cn = std::min(kNr, out_ch - c0);\n\
                                         const float* bp_nb = b_all_ptr + static_cast<size_t>(nb) * nb_elems;\n\
                                         {micro_call}\n\
                                         if (cn == kNr) {{\n\
                                             for (int ri = 0; ri < rm; ++ri) {{\n\
                                                 const int row = r0 + ri;\n\
                                                 auto* __restrict__ out_p = out_ptr + static_cast<size_t>(out_r0 + ri) * static_cast<size_t>(out_ch) + static_cast<size_t>(c0);\n\
                                                 const float* __restrict__ ct = c_tile + ri * kNr;\n\
                                                 #if defined(__GNUC__) && !defined(__clang__)\n\
                                                 #pragma GCC ivdep\n\
                                                 #endif\n\
                                                 for (int ci = 0; ci < kNr; ++ci) {{\n\
                                                     const int col = c0 + ci;\n\
                                                     float acc = ct[ci];\n\
                                                     out_p[ci] = {st};\n\
                                                 }}\n\
                                             }}\n\
                                         }} else {{\n\
                                             for (int ri = 0; ri < rm; ++ri) {{\n\
                                                 const int row = r0 + ri;\n\
                                                 auto* __restrict__ out_p = out_ptr + static_cast<size_t>(out_r0 + ri) * static_cast<size_t>(out_ch) + static_cast<size_t>(c0);\n\
                                                 const float* __restrict__ ct = c_tile + ri * kNr;\n\
                                                 for (int ci = 0; ci < cn; ++ci) {{\n\
                                                     const int col = c0 + ci;\n\
                                                     float acc = ct[ci];\n\
                                                     out_p[ci] = {st};\n\
                                                 }}\n\
                                             }}\n\
                                         }}\n\
                                     }}\n\
                                 }}\n\
                             }}\n\
                         }};\n\
                         const int64_t total_macs = static_cast<int64_t>(M) * static_cast<int64_t>(out_ch) * static_cast<int64_t>(K);\n\
                         if (_fb_sliced) {{\n\
                             const int32_t _lo = tl_row_slice.row_lo;\n\
                             const int32_t _hi = std::min(tl_row_slice.row_hi, out_h);\n\
                             if (_hi > _lo) run_rows(_lo, _hi);\n\
                         }} else if (tl_active_graph_ctx != nullptr || (total_macs >= 32768LL && out_h >= 4)) {{\n\
                             get_kernel_hybrid_pool().parallel_for(out_h, 2, std::min(out_h / 3, 16), total_macs >= 1500000LL, run_rows);\n\
                         }} else {{\n\
                             run_rows(0, out_h);\n\
                         }}",
                    f32_shape.mr,
                    f32_shape.nr,
                    is_f32_act = spec.act_enc == QuantEncoding::F32,
                );
            }
        }
    }
    let _ = writeln!(out, "}}");
    spec.default_grid(&program.schedule)
}

/// Simple FP32 Conv2d epilogue pattern (`[acc] [+ bias[elem]] [+ res[row*out_ch+elem]]` with
/// optional `relu`), used to lower pre-packed `oc8` FP32 convs directly via AVX2+FMA without
/// weight repacking or im2col copying.
struct Fp32ConvEpilogue {
    bias_buf: Option<String>,
    res_buf: Option<String>,
    relu: bool,
}

fn match_fp32_conv_epilogue(
    epilogue: Option<&crate::dsl::tile_ir::TileExpr>,
    buf_encs: &std::collections::BTreeMap<&str, QuantEncoding>,
) -> Option<Fp32ConvEpilogue> {
    use crate::dsl::tile_ir::{IndexExpr, TileBinaryOp, TileExpr, TileMacroOp};

    fn is_row_mul_out_ch(idx: &IndexExpr) -> bool {
        match idx {
            IndexExpr::Mul(a, b) => {
                (matches!(a.as_ref(), IndexExpr::Row)
                    && matches!(b.as_ref(), IndexExpr::Param(p) if p == "out_ch"))
                    || (matches!(b.as_ref(), IndexExpr::Row)
                        && matches!(a.as_ref(), IndexExpr::Param(p) if p == "out_ch"))
            }
            _ => false,
        }
    }

    fn collect_adds<'a>(expr: &'a TileExpr, out: &mut Vec<&'a TileExpr>) {
        if let TileExpr::Binary {
            op: TileBinaryOp::Add,
            lhs,
            rhs,
        } = expr
        {
            collect_adds(lhs, out);
            collect_adds(rhs, out);
        } else {
            out.push(expr);
        }
    }

    let Some(root) = epilogue else {
        return Some(Fp32ConvEpilogue {
            bias_buf: None,
            res_buf: None,
            relu: false,
        });
    };
    let (inner, relu) = match root {
        TileExpr::Macro {
            op: TileMacroOp::Relu,
            args,
        } if args.len() == 1 => (&args[0], true),
        TileExpr::Binary {
            op: TileBinaryOp::Max,
            lhs,
            rhs,
        } if matches!(rhs.as_ref(), TileExpr::ConstF32(v) if *v == 0.0)
            || matches!(rhs.as_ref(), TileExpr::ConstI32(0)) =>
        {
            (lhs.as_ref(), true)
        }
        other => (other, false),
    };

    let mut terms = Vec::new();
    collect_adds(inner, &mut terms);
    let mut saw_acc = false;
    let mut bias_buf: Option<String> = None;
    let mut res_buf: Option<String> = None;
    for t in terms {
        if matches!(t, TileExpr::Var(n) if n == "acc") {
            if saw_acc {
                return None;
            }
            saw_acc = true;
        } else if let TileExpr::LoadScalar { buf, index } = t
            && buf_encs.get(buf.as_str()).copied() == Some(QuantEncoding::F32)
        {
            if matches!(index, IndexExpr::Elem) && bias_buf.is_none() {
                bias_buf = Some(buf.clone());
            } else if let IndexExpr::Add(a, b) = index
                && res_buf.is_none()
                && ((is_row_mul_out_ch(a) && matches!(b.as_ref(), IndexExpr::Elem))
                    || (is_row_mul_out_ch(b) && matches!(a.as_ref(), IndexExpr::Elem)))
            {
                res_buf = Some(buf.clone());
            } else {
                return None;
            }
        } else {
            return None;
        }
    }
    saw_acc.then_some(Fp32ConvEpilogue {
        bias_buf,
        res_buf,
        relu,
    })
}

/// Loop-invariant affine `u8` epilogue pattern hoisted once per Conv2d invocation.
struct HoistedU8AffineEpilogue {
    scale_buf: String,
    bias_buf: String,
    inv_out_expr: Option<String>,
    residual: Option<(String, String)>,
}

/// Matches a `TileExpr` epilogue of the form:
/// - `requant_u8(relu?(fma(acc, sc[elem], b[elem]) [+ res[row*out_ch+elem] * res_s]), inv_out)`
/// - or pre-scaled `relu?(fma(acc, esc[elem], eb[elem]) [+ res[row*out_ch+elem] * eff_res_s])`
///
/// Hoists `eff_scale[c] = sc[c] * inv_out`, `eff_bias[c] = b[c] * inv_out`, and
/// `eff_res_s = res_s * inv_out` once per layer invocation and broadcasts them into AVX2 registers
/// outside the micro-tile store loop.
#[expect(
    clippy::too_many_lines,
    reason = "Pattern-matches commutative affine/residual requant_u8 TileExpr epilogue forms."
)]
fn match_hoisted_u8_affine_epilogue(
    epilogue: Option<&crate::dsl::tile_ir::TileExpr>,
    buf_encs: &std::collections::BTreeMap<&str, QuantEncoding>,
) -> Option<HoistedU8AffineEpilogue> {
    use crate::dsl::tile_ir::{IndexExpr, TileBinaryOp, TileExpr, TileMacroOp};

    fn scalar_invariant_arg(expr: &TileExpr) -> Option<String> {
        match expr {
            TileExpr::Param(n) => Some(format!("static_cast<float>(_arg_{n})")),
            TileExpr::ConstF32(v) => Some(format!("{v:.8e}f")),
            TileExpr::ConstI32(v) => Some(format!("{v}.0f")),
            _ => None,
        }
    }

    fn is_acc_var(expr: &TileExpr) -> bool {
        matches!(expr, TileExpr::Var(n) if n == "acc")
    }

    fn match_elem_f32_buf(
        expr: &TileExpr,
        buf_encs: &std::collections::BTreeMap<&str, QuantEncoding>,
    ) -> Option<String> {
        if let TileExpr::LoadScalar { buf, index } = expr
            && matches!(index, IndexExpr::Elem)
            && buf_encs.get(buf.as_str()).copied() == Some(QuantEncoding::F32)
        {
            return Some(buf.clone());
        }
        None
    }

    fn is_row_mul_out_ch(idx: &IndexExpr) -> bool {
        match idx {
            IndexExpr::Mul(a, b) => {
                (matches!(a.as_ref(), IndexExpr::Row)
                    && matches!(b.as_ref(), IndexExpr::Param(p) if p == "out_ch"))
                    || (matches!(b.as_ref(), IndexExpr::Row)
                        && matches!(a.as_ref(), IndexExpr::Param(p) if p == "out_ch"))
            }
            _ => false,
        }
    }

    fn match_res_u8_buf(
        expr: &TileExpr,
        buf_encs: &std::collections::BTreeMap<&str, QuantEncoding>,
    ) -> Option<String> {
        if let TileExpr::LoadScalar { buf, index } = expr
            && buf_encs.get(buf.as_str()).copied() == Some(QuantEncoding::U8)
            && let IndexExpr::Add(a, b) = index
        {
            let ok = (is_row_mul_out_ch(a) && matches!(b.as_ref(), IndexExpr::Elem))
                || (is_row_mul_out_ch(b) && matches!(a.as_ref(), IndexExpr::Elem));
            if ok {
                return Some(buf.clone());
            }
        }
        None
    }

    fn match_acc_affine(
        expr: &TileExpr,
        buf_encs: &std::collections::BTreeMap<&str, QuantEncoding>,
    ) -> Option<(String, String)> {
        match expr {
            TileExpr::Fma { a, b, c } => {
                let sc = if is_acc_var(a) {
                    match_elem_f32_buf(b, buf_encs)?
                } else if is_acc_var(b) {
                    match_elem_f32_buf(a, buf_encs)?
                } else {
                    return None;
                };
                let bias = match_elem_f32_buf(c, buf_encs)?;
                Some((sc, bias))
            }
            TileExpr::Binary {
                op: TileBinaryOp::Add,
                lhs,
                rhs,
            } => {
                let try_pair =
                    |mul_side: &TileExpr, bias_side: &TileExpr| -> Option<(String, String)> {
                        if let TileExpr::Binary {
                            op: TileBinaryOp::Mul,
                            lhs: ma,
                            rhs: mb,
                        } = mul_side
                        {
                            let sc = if is_acc_var(ma) {
                                match_elem_f32_buf(mb, buf_encs)?
                            } else if is_acc_var(mb) {
                                match_elem_f32_buf(ma, buf_encs)?
                            } else {
                                return None;
                            };
                            let bias = match_elem_f32_buf(bias_side, buf_encs)?;
                            return Some((sc, bias));
                        }
                        None
                    };
                try_pair(lhs, rhs).or_else(|| try_pair(rhs, lhs))
            }
            _ => None,
        }
    }

    fn match_res_term(
        expr: &TileExpr,
        buf_encs: &std::collections::BTreeMap<&str, QuantEncoding>,
    ) -> Option<(String, String)> {
        if let Some(res_buf) = match_res_u8_buf(expr, buf_encs) {
            return Some((res_buf, "1.0f".to_owned()));
        }
        if let TileExpr::Binary {
            op: TileBinaryOp::Mul,
            lhs,
            rhs,
        } = expr
        {
            if let (Some(rb), Some(rs)) =
                (match_res_u8_buf(lhs, buf_encs), scalar_invariant_arg(rhs))
            {
                return Some((rb, rs));
            }
            if let (Some(rb), Some(rs)) =
                (match_res_u8_buf(rhs, buf_encs), scalar_invariant_arg(lhs))
            {
                return Some((rb, rs));
            }
        }
        None
    }

    fn unwrap_relu(expr: &TileExpr) -> &TileExpr {
        match expr {
            TileExpr::Macro {
                op: TileMacroOp::Relu,
                args,
            } if args.len() == 1 => &args[0],
            TileExpr::Binary {
                op: TileBinaryOp::Max,
                lhs,
                rhs,
            } if matches!(rhs.as_ref(), TileExpr::ConstF32(v) if *v == 0.0)
                || matches!(rhs.as_ref(), TileExpr::ConstI32(0)) =>
            {
                lhs
            }
            TileExpr::Binary {
                op: TileBinaryOp::Max,
                lhs,
                rhs,
            } if matches!(lhs.as_ref(), TileExpr::ConstF32(v) if *v == 0.0)
                || matches!(lhs.as_ref(), TileExpr::ConstI32(0)) =>
            {
                rhs
            }
            other => other,
        }
    }

    let root = epilogue?;
    let (body, inv_out_expr) = match root {
        TileExpr::Macro {
            op: TileMacroOp::RequantU8,
            args,
        } if args.len() == 2 => {
            let inv_s = scalar_invariant_arg(&args[1])?;
            (unwrap_relu(&args[0]), Some(inv_s))
        }
        other => (unwrap_relu(other), None),
    };

    if let Some((scale_buf, bias_buf)) = match_acc_affine(body, buf_encs) {
        return Some(HoistedU8AffineEpilogue {
            scale_buf,
            bias_buf,
            inv_out_expr,
            residual: None,
        });
    }
    if let TileExpr::Fma { a, b, c } = body {
        let res_pair = match_res_u8_buf(a, buf_encs)
            .and_then(|rb| scalar_invariant_arg(b).map(|rs| (rb, rs)))
            .or_else(|| {
                match_res_u8_buf(b, buf_encs)
                    .and_then(|rb| scalar_invariant_arg(a).map(|rs| (rb, rs)))
            });
        if let (Some(residual), Some((scale_buf, bias_buf))) =
            (res_pair, match_acc_affine(c, buf_encs))
        {
            return Some(HoistedU8AffineEpilogue {
                scale_buf,
                bias_buf,
                inv_out_expr,
                residual: Some(residual),
            });
        }
    }
    if let TileExpr::Binary {
        op: TileBinaryOp::Add,
        lhs,
        rhs,
    } = body
    {
        if let (Some((scale_buf, bias_buf)), Some(residual)) = (
            match_acc_affine(lhs, buf_encs),
            match_res_term(rhs, buf_encs),
        ) {
            return Some(HoistedU8AffineEpilogue {
                scale_buf,
                bias_buf,
                inv_out_expr,
                residual: Some(residual),
            });
        }
        if let (Some((scale_buf, bias_buf)), Some(residual)) = (
            match_acc_affine(rhs, buf_encs),
            match_res_term(lhs, buf_encs),
        ) {
            return Some(HoistedU8AffineEpilogue {
                scale_buf,
                bias_buf,
                inv_out_expr,
                residual: Some(residual),
            });
        }
    }
    None
}

/// Attempts to lower a `TileExpr` epilogue DAG into an explicit 256-bit AVX2 `__m256` C++
/// expression over 8 contiguous output channels `[c0 + lane_off .. c0 + lane_off + 8)`.
#[expect(
    clippy::too_many_lines,
    reason = "Lowers TileExpr epilogue variants and contiguous elem-indexed loads to 256-bit AVX2 intrinsics."
)]
fn emit_cpu_contract_expr_avx2(
    epilogue: Option<&crate::dsl::tile_ir::TileExpr>,
    buf_encs: &std::collections::BTreeMap<&str, QuantEncoding>,
    ct_expr: &str,
    row_c: &str,
    lane_off: usize,
    u8_saturating: bool,
) -> Option<String> {
    use crate::dsl::tile_ir::{IndexExpr, TileBinaryOp, TileExpr, TileMacroOp};

    fn index_uses_elem(idx: &IndexExpr) -> bool {
        match idx {
            IndexExpr::Elem => true,
            IndexExpr::Add(lhs, rhs)
            | IndexExpr::Sub(lhs, rhs)
            | IndexExpr::Mul(lhs, rhs)
            | IndexExpr::Div(lhs, rhs)
            | IndexExpr::Mod(lhs, rhs) => index_uses_elem(lhs) || index_uses_elem(rhs),
            IndexExpr::LoadInt { index, .. } => index_uses_elem(index),
            IndexExpr::LoadPtrInt { ptr, index, .. } => {
                index_uses_elem(ptr) || index_uses_elem(index)
            }
            IndexExpr::Select {
                then_val, else_val, ..
            } => index_uses_elem(then_val) || index_uses_elem(else_val),
            _ => false,
        }
    }

    fn split_elem_index(idx: &IndexExpr, row_c: &str) -> Option<String> {
        match idx {
            IndexExpr::Elem => Some("0".to_owned()),
            IndexExpr::Add(lhs, rhs)
                if matches!(**rhs, IndexExpr::Elem) && !index_uses_elem(lhs) =>
            {
                Some(emit_cpu_contract_idx(lhs, row_c, "0", "0"))
            }
            IndexExpr::Add(lhs, rhs)
                if matches!(**lhs, IndexExpr::Elem) && !index_uses_elem(rhs) =>
            {
                Some(emit_cpu_contract_idx(rhs, row_c, "0", "0"))
            }
            _ => None,
        }
    }

    fn lower(
        expr: &TileExpr,
        buf_encs: &std::collections::BTreeMap<&str, QuantEncoding>,
        ct_expr: &str,
        row_c: &str,
        lane_off: usize,
        u8_saturating: bool,
    ) -> Option<String> {
        match expr {
            TileExpr::Var(n) if n == "acc" => Some(format!(
                "_mm256_cvtepi32_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i*>({ct_expr} + {lane_off})))"
            )),
            TileExpr::Param(n) => Some(format!("_mm256_set1_ps(static_cast<float>({n}))")),
            TileExpr::ConstF32(v) => Some(format!("_mm256_set1_ps({v:.8e}f)")),
            TileExpr::ConstI32(v) => Some(format!("_mm256_set1_ps({v}.0f)")),
            TileExpr::LoadScalar { buf, index } => {
                let enc = buf_encs
                    .get(buf.as_str())
                    .copied()
                    .unwrap_or(QuantEncoding::F32);
                if !index_uses_elem(index) {
                    let idx = emit_cpu_contract_idx(index, row_c, "0", "0");
                    return match enc {
                        QuantEncoding::F32
                        | QuantEncoding::U8
                        | QuantEncoding::Int8
                        | QuantEncoding::I32 => {
                            Some(format!("_mm256_set1_ps(static_cast<float>({buf}[{idx}]))"))
                        }
                        _ => None,
                    };
                }
                let base = split_elem_index(index, row_c)?;
                let ptr = if base == "0" {
                    format!("{buf} + static_cast<size_t>(c0 + {lane_off})")
                } else {
                    format!(
                        "{buf} + static_cast<size_t>({base}) + static_cast<size_t>(c0 + {lane_off})"
                    )
                };
                match enc {
                    QuantEncoding::F32 => Some(format!("_mm256_loadu_ps({ptr})")),
                    QuantEncoding::U8 => Some(format!(
                        "_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>({ptr}))))"
                    )),
                    QuantEncoding::Int8 => Some(format!(
                        "_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>({ptr}))))"
                    )),
                    QuantEncoding::I32 => Some(format!(
                        "_mm256_cvtepi32_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i*>({ptr})))"
                    )),
                    _ => None,
                }
            }
            TileExpr::Binary { op, lhs, rhs } => {
                let l = lower(lhs, buf_encs, ct_expr, row_c, lane_off, false)?;
                let r = lower(rhs, buf_encs, ct_expr, row_c, lane_off, false)?;
                let intr = match op {
                    TileBinaryOp::Add => "_mm256_add_ps",
                    TileBinaryOp::Sub => "_mm256_sub_ps",
                    TileBinaryOp::Mul => "_mm256_mul_ps",
                    TileBinaryOp::Div => "_mm256_div_ps",
                    TileBinaryOp::Max => "_mm256_max_ps",
                    TileBinaryOp::Min => "_mm256_min_ps",
                };
                Some(format!("{intr}({l}, {r})"))
            }
            TileExpr::Fma { a, b, c } => {
                let ea = lower(a, buf_encs, ct_expr, row_c, lane_off, false)?;
                let eb = lower(b, buf_encs, ct_expr, row_c, lane_off, false)?;
                let ec = lower(c, buf_encs, ct_expr, row_c, lane_off, false)?;
                Some(format!("_mm256_fmadd_ps({ea}, {eb}, {ec})"))
            }
            TileExpr::Macro {
                op: TileMacroOp::RequantU8,
                args,
            } if u8_saturating && args.len() == 2 => {
                let x = lower(&args[0], buf_encs, ct_expr, row_c, lane_off, false)?;
                let inv_s = lower(&args[1], buf_encs, ct_expr, row_c, lane_off, false)?;
                Some(format!("_mm256_mul_ps({x}, {inv_s})"))
            }
            TileExpr::Macro { .. } => {
                let expanded = expr.desugar();
                lower(&expanded, buf_encs, ct_expr, row_c, lane_off, u8_saturating)
            }
            _ => None,
        }
    }

    match epilogue {
        Some(expr) => lower(expr, buf_encs, ct_expr, row_c, lane_off, u8_saturating),
        None => Some(format!(
            "_mm256_cvtepi32_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i*>({ct_expr} + {lane_off})))"
        )),
    }
}

#[expect(
    clippy::too_many_lines,
    reason = "Lowers all TileExpr epilogue variants including optional loads and ternary selects to C++ CPU reference."
)]
fn emit_cpu_contract_expr(
    expr: &crate::dsl::tile_ir::TileExpr,
    acc_map: &std::collections::BTreeMap<&str, &str>,
    buf_encs: &std::collections::BTreeMap<&str, QuantEncoding>,
    row_c: &str,
    group_c: &str,
    elem_c: &str,
) -> String {
    use crate::dsl::tile_ir::{TileBinaryOp, TileExpr, TileUnaryOp};
    match expr {
        TileExpr::Var(n) | TileExpr::Param(n) => acc_map
            .get(n.as_str())
            .map_or_else(|| format!("static_cast<float>({n})"), |&v| v.to_owned()),
        TileExpr::LoadScalar { buf, index } | TileExpr::LoadTile { buf, base: index } => {
            let idx = emit_cpu_contract_idx(index, row_c, group_c, elem_c);
            let enc = buf_encs
                .get(buf.as_str())
                .copied()
                .unwrap_or(QuantEncoding::F32);
            match enc {
                QuantEncoding::Bf16 => format!("siphon_cpu::bf16_to_f32({buf}[{idx}])"),
                QuantEncoding::F16 => format!("siphon_cpu::f16_to_f32({buf}[{idx}])"),
                QuantEncoding::Fp8E4m3 | QuantEncoding::Mxfp8 => {
                    format!("siphon_cpu::e4m3_to_f32({buf}[{idx}])")
                }
                _ => format!("static_cast<float>({buf}[{idx}])"),
            }
        }
        TileExpr::LoadScalarOpt {
            buf,
            index,
            default,
        } => {
            let idx = emit_cpu_contract_idx(index, row_c, group_c, elem_c);
            let enc = buf_encs
                .get(buf.as_str())
                .copied()
                .unwrap_or(QuantEncoding::F32);
            let loaded = match enc {
                QuantEncoding::Bf16 => format!("siphon_cpu::bf16_to_f32({buf}[{idx}])"),
                QuantEncoding::F16 => format!("siphon_cpu::f16_to_f32({buf}[{idx}])"),
                QuantEncoding::Fp8E4m3 | QuantEncoding::Mxfp8 => {
                    format!("siphon_cpu::e4m3_to_f32({buf}[{idx}])")
                }
                _ => format!("static_cast<float>({buf}[{idx}])"),
            };
            let def = emit_cpu_contract_expr(default, acc_map, buf_encs, row_c, group_c, elem_c);
            format!("(({buf} != nullptr) ? ({loaded}) : ({def}))")
        }
        TileExpr::Select {
            cond,
            then_val,
            else_val,
        } => format!(
            "((({}) != 0.0f) ? ({}) : ({}))",
            emit_cpu_contract_expr(cond, acc_map, buf_encs, row_c, group_c, elem_c),
            emit_cpu_contract_expr(then_val, acc_map, buf_encs, row_c, group_c, elem_c),
            emit_cpu_contract_expr(else_val, acc_map, buf_encs, row_c, group_c, elem_c)
        ),
        TileExpr::ConstF32(v) => format!("{v:.8e}f"),
        TileExpr::ConstI32(v) => format!("{v}.0f"),
        TileExpr::IndexAsF32(idx) => format!(
            "static_cast<float>({})",
            emit_cpu_contract_idx(idx, row_c, group_c, elem_c)
        ),
        TileExpr::Unary { op, operand } => {
            let a = emit_cpu_contract_expr(operand, acc_map, buf_encs, row_c, group_c, elem_c);
            match op {
                TileUnaryOp::Neg => format!("(-({a}))"),
                TileUnaryOp::Abs => format!("std::fabs({a})"),
                TileUnaryOp::Sqrt => format!("std::sqrt({a})"),
                TileUnaryOp::Rsqrt => format!("(1.0f / std::sqrt({a}))"),
                TileUnaryOp::Exp => format!("std::exp({a})"),
                TileUnaryOp::Sigmoid => format!("(1.0f / (1.0f + std::exp(-({a}))))"),
                TileUnaryOp::Silu => format!("siphon_cpu::silu({a})"),
                TileUnaryOp::Tanh => format!("std::tanh({a})"),
                TileUnaryOp::GeluTanh => format!(
                    "([](float _g) {{ return 0.5f * _g * (1.0f + std::tanh(0.7978845608028654f * (_g + 0.044715f * _g * _g * _g))); }}({a}))"
                ),
                TileUnaryOp::GeluErf => format!(
                    "([](float _g) {{ return 0.5f * _g * (1.0f + std::erf(_g * 0.70710678118654752f)); }}({a}))"
                ),
                TileUnaryOp::Log => format!("std::log({a})"),
                TileUnaryOp::Relu2 => format!(
                    "([](float _r) {{ float _p = std::max(_r, 0.0f); return _p * _p; }}({a}))"
                ),
                TileUnaryOp::Sign => format!(
                    "([](float _s) {{ return (_s > 0.0f) ? 1.0f : ((_s < 0.0f) ? -1.0f : 0.0f); }}({a}))"
                ),
                TileUnaryOp::RoundTo(QuantEncoding::Bf16) => {
                    format!("siphon_cpu::bf16_to_f32(siphon_cpu::f32_to_bf16({a}))")
                }
                TileUnaryOp::RoundTo(QuantEncoding::F16) => {
                    format!("siphon_cpu::f16_to_f32(siphon_cpu::f32_to_f16({a}))")
                }
                TileUnaryOp::RoundTo(_) => a,
            }
        }
        TileExpr::Binary { op, lhs, rhs } => {
            let l = emit_cpu_contract_expr(lhs, acc_map, buf_encs, row_c, group_c, elem_c);
            let r = emit_cpu_contract_expr(rhs, acc_map, buf_encs, row_c, group_c, elem_c);
            match op {
                TileBinaryOp::Add => format!("({l} + {r})"),
                TileBinaryOp::Sub => format!("({l} - {r})"),
                TileBinaryOp::Mul => format!("({l} * {r})"),
                TileBinaryOp::Div => format!("({l} / {r})"),
                TileBinaryOp::Max => format!("std::max({l}, {r})"),
                TileBinaryOp::Min => format!("std::min({l}, {r})"),
            }
        }
        TileExpr::Fma { a, b, c } => {
            let ea = emit_cpu_contract_expr(a, acc_map, buf_encs, row_c, group_c, elem_c);
            let eb = emit_cpu_contract_expr(b, acc_map, buf_encs, row_c, group_c, elem_c);
            let ec = emit_cpu_contract_expr(c, acc_map, buf_encs, row_c, group_c, elem_c);
            format!("std::fma({ea}, {eb}, {ec})")
        }
        TileExpr::Reduce { .. }
        | TileExpr::Mean(_)
        | TileExpr::Fwht256(_)
        | TileExpr::LoadPtrTile { .. } => "0.0f".to_owned(),
        TileExpr::Macro { .. } => {
            let expanded = expr.desugar();
            emit_cpu_contract_expr(&expanded, acc_map, buf_encs, row_c, group_c, elem_c)
        }
    }
}

fn emit_cpu_contract_idx(
    idx: &crate::dsl::tile_ir::IndexExpr,
    row_c: &str,
    group_c: &str,
    elem_c: &str,
) -> String {
    use crate::dsl::tile_ir::IndexExpr;
    match idx {
        IndexExpr::Const(v) => format!("{v}ll"),
        IndexExpr::Param(n) | IndexExpr::LoopVar(n) => format!("static_cast<int64_t>({n})"),
        IndexExpr::GridRows | IndexExpr::GridGroups => "1ll".to_owned(),
        IndexExpr::Row => format!("static_cast<int64_t>({row_c})"),
        IndexExpr::Group => format!("static_cast<int64_t>({group_c})"),
        IndexExpr::Elem => format!("static_cast<int64_t>({elem_c})"),
        IndexExpr::LoadInt { buf, index } => format!(
            "static_cast<int64_t>({buf}[{}])",
            emit_cpu_contract_idx(index, row_c, group_c, elem_c)
        ),
        IndexExpr::LoadPtrInt {
            ptr,
            encoding,
            index,
        } => format!(
            "static_cast<int64_t>(reinterpret_cast<const {}*>(static_cast<uintptr_t>({}))[{}])",
            encoding.cpp_storage_type(),
            emit_cpu_contract_idx(ptr, row_c, group_c, elem_c),
            emit_cpu_contract_idx(index, row_c, group_c, elem_c)
        ),
        IndexExpr::Select {
            then_val, else_val, ..
        } => format!(
            "(true ? {} : {})",
            emit_cpu_contract_idx(then_val, row_c, group_c, elem_c),
            emit_cpu_contract_idx(else_val, row_c, group_c, elem_c)
        ),
        IndexExpr::Add(a, b) => format!(
            "({} + {})",
            emit_cpu_contract_idx(a, row_c, group_c, elem_c),
            emit_cpu_contract_idx(b, row_c, group_c, elem_c)
        ),
        IndexExpr::Sub(a, b) => format!(
            "({} - {})",
            emit_cpu_contract_idx(a, row_c, group_c, elem_c),
            emit_cpu_contract_idx(b, row_c, group_c, elem_c)
        ),
        IndexExpr::Mul(a, b) => format!(
            "({} * {})",
            emit_cpu_contract_idx(a, row_c, group_c, elem_c),
            emit_cpu_contract_idx(b, row_c, group_c, elem_c)
        ),
        IndexExpr::Div(a, b) => format!(
            "({} / {})",
            emit_cpu_contract_idx(a, row_c, group_c, elem_c),
            emit_cpu_contract_idx(b, row_c, group_c, elem_c)
        ),
        IndexExpr::Mod(a, b) => format!(
            "({} % {})",
            emit_cpu_contract_idx(a, row_c, group_c, elem_c),
            emit_cpu_contract_idx(b, row_c, group_c, elem_c)
        ),
    }
}

/// Lowers [`crate::dsl::tiled_gemm_ir::TiledGemmSpec`] into a cache-blocked C++20 host kernel.
#[expect(
    clippy::too_many_lines,
    reason = "Emits portable C++20 tiled GEMM across all FormatCodecs with fused TileExpr epilogue."
)]
fn emit_tiled_gemm_desc_cpu(
    out: &mut String,
    sym: &str,
    spec: &crate::dsl::tiled_gemm_ir::TiledGemmSpec,
    program: &KernelProgram,
    arch: TargetArch,
) -> [u32; 3] {
    use crate::dsl::tile_ir::TileParam;

    let full = spec.full_cuda_params();
    let mut buf_encs = std::collections::BTreeMap::new();
    let mut sig_parts = Vec::with_capacity(full.len());
    for p in &full {
        match p {
            TileParam::Buffer {
                name,
                encoding,
                read_only,
                ..
            } => {
                buf_encs.insert(name.as_str(), *encoding);
                let ro = if *read_only { "const " } else { "" };
                sig_parts.push(format!("{ro}{}* {name}", encoding.cpp_storage_type()));
            }
            TileParam::Scalar { name, encoding } => {
                let c_ty = match encoding {
                    QuantEncoding::I32 => "int",
                    other => other.cpp_storage_type(),
                };
                sig_parts.push(format!("{c_ty} {name}"));
            }
        }
    }
    let (a_name, b_name, c_name, m_name, n_name, k_name) = if spec.interleaved_scales {
        ("x_q", "w_q", "out", "m", "n", "k")
    } else {
        ("a", "b", "c", "M", "N", "K")
    };
    let dec_a = cpu_decode_elem(
        spec.act_enc,
        &if spec.trans_a {
            format!(
                "{a_name}[static_cast<size_t>(kk) * static_cast<size_t>({m_name}) + static_cast<size_t>(r)]"
            )
        } else {
            format!(
                "{a_name}[static_cast<size_t>(r) * static_cast<size_t>({k_name}) + static_cast<size_t>(kk)]"
            )
        },
    );
    let dec_b = match spec.weight_enc {
        QuantEncoding::Nvfp4 => format!(
            "(siphon_cpu::e2m1_decode(({b_name}[static_cast<size_t>(c_col) * (static_cast<size_t>({k_name}) >> 1) + static_cast<size_t>(kk >> 1)] >> ((kk & 1) * 4)) & 0xfu) * siphon_cpu::e4m3_to_f32(b_scales[static_cast<size_t>(c_col) * (static_cast<size_t>({k_name}) >> 4) + static_cast<size_t>(kk >> 4)]))"
        ),
        QuantEncoding::Mxfp8 => format!(
            "(siphon_cpu::e4m3_to_f32({b_name}[static_cast<size_t>(c_col) * static_cast<size_t>({k_name}) + static_cast<size_t>(kk)]) * siphon_cpu::ue8m0_to_f32(b_scales[static_cast<size_t>(c_col) * (static_cast<size_t>({k_name}) >> 5) + static_cast<size_t>(kk >> 5)]))"
        ),
        _ => cpu_decode_elem(
            spec.weight_enc,
            &if spec.trans_b {
                format!(
                    "{b_name}[static_cast<size_t>(c_col) * static_cast<size_t>({k_name}) + static_cast<size_t>(kk)]"
                )
            } else {
                format!(
                    "{b_name}[static_cast<size_t>(kk) * static_cast<size_t>({n_name}) + static_cast<size_t>(c_col)]"
                )
            },
        ),
    };
    let has_outer = !spec.interleaved_scales && spec.weight_enc.has_outer_scale();
    let mut acc_map = std::collections::BTreeMap::new();
    acc_map.insert("acc", "acc");
    if has_outer {
        acc_map.insert("outer_scale", "outer_val");
    }
    let ep_expr = if let Some(ref ep) = spec.epilogue {
        emit_cpu_contract_expr(ep, &acc_map, &buf_encs, "r", "0", "c_col")
    } else if has_outer {
        "(acc * outer_val)".to_owned()
    } else {
        "acc".to_owned()
    };
    let store_c = cpu_encode_elem(spec.out_enc, "res");
    let mma = resolve_cpu_mma(arch, program.schedule.mma, spec.act_enc, spec.weight_enc);
    let shape = cpu_mma_shape(mma);
    let use_vnni = !spec.interleaved_scales
        && !spec.trans_a
        && spec.trans_b
        && shape.is_vnni
        && matches!(spec.act_enc, QuantEncoding::U8 | QuantEncoding::Int8)
        && spec.weight_enc == QuantEncoding::Int8;

    let _ = writeln!(
        out,
        "\n// Composable TiledGemm IR ({}x{}x{}) | A={} B={} C={} | CpuMma={mma:?} + KernelHybridPool\n\
         extern \"C\" {}void {sym}(\n    {}\n) {{\n\
             if ({m_name} <= 0 || {n_name} <= 0 || {k_name} <= 0) return;",
        spec.bm,
        spec.bn,
        spec.bk,
        spec.act_enc,
        spec.weight_enc,
        spec.out_enc,
        target_attr(arch),
        sig_parts.join(",\n    ")
    );

    if use_vnni {
        let is_signed_a = spec.act_enc == QuantEncoding::Int8;
        let is_8x12 = mma == MmaInst::CpuAvx2Vnni8x12;
        let pack_b_stride = if is_8x12 { 32 } else { 64 };
        let micro_call = if is_8x12 {
            "gemm_micro_vnni_12x8(a_strip, k_pad, b_panel.data(), k_pad, rm, c_tile, 32);"
        } else {
            "gemm_micro_vnni_6x16(a_strip, k_pad, b_panel.data(), k_pad, rm, c_tile);"
        };
        let _ = writeln!(
            out,
            "    constexpr int kMr = {};\n\
                 constexpr int kNr = {};\n\
                 const int k_pad = ({k_name} + 3) & ~3;\n\
                 const int kg_n = k_pad >> 2;\n\
                 const int n_blocks = ({n_name} + kNr - 1) / kNr;\n\
                 const int m_strip = kMr * 8;\n\
                 const int m_chunks = (n_blocks >= 16) ? 1 : std::max(1, ({m_name} + m_strip - 1) / m_strip);\n\
                 const int total_tiles = m_chunks * n_blocks;\n\
                 auto run_tiles = [&](int32_t tb, int32_t te) {{\n\
                     thread_local std::vector<int8_t> b_panel;\n\
                     thread_local std::vector<uint8_t> a_pack;\n\
                     const size_t bp_bytes = static_cast<size_t>(kg_n) * {pack_b_stride};\n\
                     if (b_panel.size() < bp_bytes) b_panel.resize(bp_bytes);\n\
                     const size_t ap_bytes = static_cast<size_t>(kMr) * static_cast<size_t>(k_pad);\n\
                     if (a_pack.size() < ap_bytes) a_pack.resize(ap_bytes);\n\
                     alignas(64) int32_t c_tile[kMr * kNr];\n\
                     int32_t b_col_sum[kNr];\n\
                     for (int32_t tile = tb; tile < te; ++tile) {{\n\
                         const int mc = tile / n_blocks;\n\
                         const int nb = tile % n_blocks;\n\
                         const int c0 = nb * kNr;\n\
                         const int cn = std::min(kNr, {n_name} - c0);\n\
                         const int m_lo = (m_chunks == 1) ? 0 : (mc * m_strip);\n\
                         const int m_hi = (m_chunks == 1) ? {m_name} : std::min({m_name}, m_lo + m_strip);\n\
                         std::memset(b_panel.data(), 0, bp_bytes);\n\
                         for (int ci = 0; ci < kNr; ++ci) b_col_sum[ci] = 0;\n\
                         for (int ci = 0; ci < cn; ++ci) {{\n\
                             const int8_t* brow = reinterpret_cast<const int8_t*>({b_name}) + static_cast<size_t>(c0 + ci) * static_cast<size_t>({k_name});\n\
                             int32_t csum = 0;\n\
                             const int half = ci >> 3;\n\
                             const int ol = ci & 7;\n\
                             for (int kk = 0; kk < {k_name}; ++kk) {{\n\
                                 const int8_t bv = brow[kk];\n\
                                 csum += static_cast<int32_t>(bv);\n\
                                 b_panel[static_cast<size_t>(kk >> 2) * {pack_b_stride} + static_cast<size_t>(half) * 32 + static_cast<size_t>(ol) * 4 + static_cast<size_t>(kk & 3)] = bv;\n\
                             }}\n\
                             b_col_sum[ci] = csum;\n\
                         }}\n\
                         for (int r0 = m_lo; r0 < m_hi; r0 += kMr) {{\n\
                             const int rm = std::min(kMr, m_hi - r0);\n\
                             const uint8_t* a_strip = nullptr;\n\
                             if (!{is_signed_a} && ({k_name} == k_pad)) {{\n\
                                 a_strip = reinterpret_cast<const uint8_t*>({a_name}) + static_cast<size_t>(r0) * static_cast<size_t>({k_name});\n\
                             }} else {{\n\
                                 for (int ri = 0; ri < rm; ++ri) {{\n\
                                     const uint8_t* src = reinterpret_cast<const uint8_t*>({a_name}) + static_cast<size_t>(r0 + ri) * static_cast<size_t>({k_name});\n\
                                     uint8_t* dst = a_pack.data() + static_cast<size_t>(ri) * static_cast<size_t>(k_pad);\n\
                                     if ({is_signed_a}) {{\n\
                                         for (int kk = 0; kk < {k_name}; ++kk) dst[kk] = static_cast<uint8_t>(src[kk] ^ 0x80u);\n\
                                     }} else {{\n\
                                         std::memcpy(dst, src, static_cast<size_t>({k_name}));\n\
                                     }}\n\
                                     for (int kk = {k_name}; kk < k_pad; ++kk) dst[kk] = 0u;\n\
                                 }}\n\
                                 a_strip = a_pack.data();\n\
                             }}\n\
                             {micro_call}\n\
                             for (int ri = 0; ri < rm; ++ri) {{\n\
                                 const int r = r0 + ri;\n\
                                 for (int ci = 0; ci < cn; ++ci) {{\n\
                                     const int c_col = c0 + ci;\n\
                                     int32_t acc_i32 = c_tile[ri * kNr + ci];\n\
                                     if ({is_signed_a}) acc_i32 -= 128 * b_col_sum[ci];\n\
                                     float acc = static_cast<float>(acc_i32);",
            shape.mr, shape.nr
        );
        if has_outer {
            let _ = writeln!(
                out,
                "                        const float outer_val = (b_outer != nullptr) ? b_outer[c_col] : 1.0f;"
            );
        }
        let _ = writeln!(out, "                        float res = {ep_expr};");
        if spec.accumulate {
            let prev = cpu_decode_elem(
                spec.out_enc,
                &format!(
                    "{c_name}[static_cast<size_t>(r) * static_cast<size_t>({n_name}) + static_cast<size_t>(c_col)]"
                ),
            );
            let _ = writeln!(out, "                        res += {prev};");
        }
        let _ = writeln!(
            out,
            "                        {c_name}[static_cast<size_t>(r) * static_cast<size_t>({n_name}) + static_cast<size_t>(c_col)] = {store_c};\n\
                                 }}\n\
                             }}\n\
                         }}\n\
                     }}\n\
                 }};\n\
                 const int64_t total_macs = static_cast<int64_t>({m_name}) * static_cast<int64_t>({n_name}) * static_cast<int64_t>({k_name});\n\
                 if (total_macs >= 65536LL && total_tiles >= 2) {{\n\
                     get_kernel_hybrid_pool().parallel_for(total_tiles, 1, std::min(total_tiles / 3, 12), total_macs >= 8000000LL, run_tiles);\n\
                 }} else {{\n\
                     run_tiles(0, total_tiles);\n\
                 }}\n\
             }}"
        );
    } else if !spec.interleaved_scales {
        let micro_call = match mma {
            MmaInst::CpuAvx512Fma32x6 => {
                format!(
                    "gemm_micro_f32_6x32(a_strip, {k_name}, b_panel.data(), {k_name}, rm, c_tile);"
                )
            }
            MmaInst::CpuNeonFma8x4 => {
                format!(
                    "gemm_micro_f32_4x8(a_strip, {k_name}, b_panel.data(), {k_name}, rm, c_tile);"
                )
            }
            _ => format!(
                "gemm_micro_f32_4x16(a_strip, {k_name}, b_panel.data(), {k_name}, rm, c_tile);"
            ),
        };
        let f32_shape = if shape.is_vnni {
            cpu_mma_shape(resolve_cpu_mma(
                arch,
                MmaInst::None,
                QuantEncoding::F32,
                QuantEncoding::F32,
            ))
        } else {
            shape
        };
        let is_direct_f32_a = spec.act_enc == QuantEncoding::F32 && !spec.trans_a;
        let _ = writeln!(
            out,
            "    constexpr int kMr = {};\n\
                 constexpr int kNr = {};\n\
                 const int n_blocks = ({n_name} + kNr - 1) / kNr;\n\
                 const int m_strip = kMr * 8;\n\
                 const int m_chunks = (n_blocks >= 16) ? 1 : std::max(1, ({m_name} + m_strip - 1) / m_strip);\n\
                 const int total_tiles = m_chunks * n_blocks;\n\
                 auto run_tiles = [&](int32_t tb, int32_t te) {{\n\
                     thread_local std::vector<float> b_panel;\n\
                     thread_local std::vector<float> a_pack;\n\
                     const size_t bp_elems = static_cast<size_t>({k_name}) * static_cast<size_t>(kNr);\n\
                     if (b_panel.size() < bp_elems) b_panel.resize(bp_elems);\n\
                     const size_t ap_elems = static_cast<size_t>(kMr) * static_cast<size_t>({k_name});\n\
                     if (!{is_direct_f32_a} && a_pack.size() < ap_elems) a_pack.resize(ap_elems);\n\
                     alignas(64) float c_tile[kMr * kNr];\n\
                     for (int32_t tile = tb; tile < te; ++tile) {{\n\
                         const int mc = tile / n_blocks;\n\
                         const int nb = tile % n_blocks;\n\
                         const int c0 = nb * kNr;\n\
                         const int cn = std::min(kNr, {n_name} - c0);\n\
                         const int m_lo = (m_chunks == 1) ? 0 : (mc * m_strip);\n\
                         const int m_hi = (m_chunks == 1) ? {m_name} : std::min({m_name}, m_lo + m_strip);\n\
                         for (int kk = 0; kk < {k_name}; ++kk) {{\n\
                             float* bp = b_panel.data() + static_cast<size_t>(kk) * static_cast<size_t>(kNr);\n\
                             for (int ci = 0; ci < cn; ++ci) {{\n\
                                 const int c_col = c0 + ci;\n\
                                 bp[ci] = {dec_b};\n\
                             }}\n\
                             for (int ci = cn; ci < kNr; ++ci) bp[ci] = 0.0f;\n\
                         }}\n\
                         for (int r0 = m_lo; r0 < m_hi; r0 += kMr) {{\n\
                             const int rm = std::min(kMr, m_hi - r0);\n\
                             const float* a_strip = nullptr;\n\
                             if ({is_direct_f32_a}) {{\n\
                                 a_strip = reinterpret_cast<const float*>({a_name}) + static_cast<size_t>(r0) * static_cast<size_t>({k_name});\n\
                             }} else {{\n\
                                 for (int ri = 0; ri < rm; ++ri) {{\n\
                                     const int r = r0 + ri;\n\
                                     float* dst = a_pack.data() + static_cast<size_t>(ri) * static_cast<size_t>({k_name});\n\
                                     for (int kk = 0; kk < {k_name}; ++kk) dst[kk] = {dec_a};\n\
                                 }}\n\
                                 a_strip = a_pack.data();\n\
                             }}\n\
                             {micro_call}\n\
                             for (int ri = 0; ri < rm; ++ri) {{\n\
                                 const int r = r0 + ri;\n\
                                 for (int ci = 0; ci < cn; ++ci) {{\n\
                                     const int c_col = c0 + ci;\n\
                                     float acc = c_tile[ri * kNr + ci];",
            f32_shape.mr, f32_shape.nr
        );
        if has_outer {
            let _ = writeln!(
                out,
                "                        const float outer_val = (b_outer != nullptr) ? b_outer[c_col] : 1.0f;"
            );
        }
        let _ = writeln!(out, "                        float res = {ep_expr};");
        if spec.accumulate {
            let prev = cpu_decode_elem(
                spec.out_enc,
                &format!(
                    "{c_name}[static_cast<size_t>(r) * static_cast<size_t>({n_name}) + static_cast<size_t>(c_col)]"
                ),
            );
            let _ = writeln!(out, "                        res += {prev};");
        }
        let _ = writeln!(
            out,
            "                        {c_name}[static_cast<size_t>(r) * static_cast<size_t>({n_name}) + static_cast<size_t>(c_col)] = {store_c};\n\
                                 }}\n\
                             }}\n\
                         }}\n\
                     }}\n\
                 }};\n\
                 const int64_t total_macs = static_cast<int64_t>({m_name}) * static_cast<int64_t>({n_name}) * static_cast<int64_t>({k_name});\n\
                 if (total_macs >= 32768LL && total_tiles >= 2) {{\n\
                     get_kernel_hybrid_pool().parallel_for(total_tiles, 1, std::min(total_tiles / 3, 12), total_macs >= 1500000LL, run_tiles);\n\
                 }} else {{\n\
                     run_tiles(0, total_tiles);\n\
                 }}\n\
             }}"
        );
    } else {
        let _ = writeln!(
            out,
            "    auto run_rows = [&](int32_t rb, int32_t re) {{\n\
                     for (int r = rb; r < re; ++r) {{\n\
                         for (int c_col = 0; c_col < {n_name}; ++c_col) {{\n\
                             float acc = 0.0f;\n\
                             for (int kk = 0; kk < {k_name}; ++kk) {{\n\
                                 acc += {dec_a} * {dec_b};\n\
                             }}\n\
                             float res = {ep_expr};"
        );
        if spec.accumulate {
            let prev = cpu_decode_elem(
                spec.out_enc,
                &format!(
                    "{c_name}[static_cast<size_t>(r) * static_cast<size_t>({n_name}) + static_cast<size_t>(c_col)]"
                ),
            );
            let _ = writeln!(out, "                    res += {prev};");
        }
        let _ = writeln!(
            out,
            "                    {c_name}[static_cast<size_t>(r) * static_cast<size_t>({n_name}) + static_cast<size_t>(c_col)] = {store_c};\n\
                         }}\n\
                     }}\n\
                 }};\n\
                 const int64_t total_macs = static_cast<int64_t>({m_name}) * static_cast<int64_t>({n_name}) * static_cast<int64_t>({k_name});\n\
                 if (total_macs >= 32768LL && {m_name} >= 4) {{\n\
                     get_kernel_hybrid_pool().parallel_for({m_name}, 1, std::min({m_name} / 3, 12), total_macs >= 1500000LL, run_rows);\n\
                 }} else {{\n\
                     run_rows(0, {m_name});\n\
                 }}\n\
             }}"
        );
    }
    [1, 1, 1]
}

/// Lowers [`crate::dsl::scan_ir::ScanSpec`] into a portable C++20 host kernel.
#[expect(
    clippy::too_many_lines,
    reason = "Emits portable C++20 causal conv1d and linear recurrence scan loops."
)]
fn emit_scan_cpu(
    out: &mut String,
    sym: &str,
    spec: &crate::dsl::scan_ir::ScanSpec,
    _program: &KernelProgram,
) -> [u32; 3] {
    use crate::dsl::{
        scan_ir::{ScanExecMode, ScanKind},
        tile_ir::TileParam,
    };

    let mut buf_encs = std::collections::BTreeMap::new();
    let mut sig_parts = Vec::with_capacity(spec.params.len());
    for p in &spec.params {
        match p {
            TileParam::Buffer {
                name,
                encoding,
                read_only,
                ..
            } => {
                buf_encs.insert(name.as_str(), *encoding);
                let ro = if *read_only { "const " } else { "" };
                sig_parts.push(format!("{ro}{}* {name}", encoding.cpp_storage_type()));
            }
            TileParam::Scalar { name, encoding } => {
                let c_ty = match encoding {
                    QuantEncoding::I32 => "int",
                    other => other.cpp_storage_type(),
                };
                sig_parts.push(format!("{c_ty} {name}"));
            }
        }
    }

    let _ = writeln!(
        out,
        "\n// Composable Scan IR ({}, mode={}) | K={} dilation={}\n\
         extern \"C\" void {sym}(\n    {}\n) {{",
        spec.kind.keyword(),
        spec.mode.keyword(),
        spec.kernel_size,
        spec.dilation,
        sig_parts.join(",\n    ")
    );
    let ch_p = spec.channels_param.as_str();
    let in_buf = spec.input_buf.as_str();
    let in_enc = spec.primary_encoding();
    let out_enc = spec.output_encoding();
    let st_enc = spec.state_encoding();
    let mut acc_map = std::collections::BTreeMap::new();
    acc_map.insert("acc", "acc");
    let ep_c = if let Some(ref ep) = spec.epilogue {
        emit_cpu_contract_expr(ep, &acc_map, &buf_encs, "r", "0", "off")
    } else {
        "acc".to_owned()
    };

    if spec.kind == ScanKind::DeltaRule {
        let _ = writeln!(
            out,
            "    // Composable DeltaRule scan (rank={}, state_enc={}) CPU fallback\n\
                 (void){ch_p};\n\
             }}",
            spec.householder_rank,
            spec.state_encoding()
        );
        return [1, 1, 1];
    }

    if spec.kind == ScanKind::LinearRecurrence {
        let decay_buf = spec.decay_buf.as_deref().expect("validated decay");
        let decay_enc = buf_encs
            .get(decay_buf)
            .copied()
            .unwrap_or(QuantEncoding::F32);
        let st_buf = spec.state_buf.as_deref().expect("validated state");
        let out_buf = spec.output_buf.as_deref().expect("validated out");
        let rows_p = spec.rows_param.as_deref().expect("validated rows");
        let dec_h = cpu_decode_elem(st_enc, &format!("{st_buf}[c]"));
        let dec_x = cpu_decode_elem(in_enc, &format!("{in_buf}[off]"));
        let dec_d = cpu_decode_elem(decay_enc, &format!("{decay_buf}[off]"));
        let enc_o = cpu_encode_elem(out_enc, &ep_c);
        let enc_h = cpu_encode_elem(st_enc, "h");
        let _ = writeln!(
            out,
            "    for (int c = 0; c < {ch_p}; ++c) {{\n\
                     float h = {dec_h};\n\
                     for (int r = 0; r < {rows_p}; ++r) {{\n\
                         const size_t off = static_cast<size_t>(r) * static_cast<size_t>({ch_p}) + static_cast<size_t>(c);\n\
                         h = std::fma({dec_d}, h, {dec_x});\n\
                         const float acc = h;\n\
                         {out_buf}[off] = {enc_o};\n\
                     }}\n\
                     {st_buf}[c] = {enc_h};\n\
                 }}\n\
             }}"
        );
        return [1, 1, 1];
    }

    if spec.mode == ScanExecMode::Sequential {
        let w_buf = spec.weight_buf.as_deref().expect("validated weight");
        let w_enc = buf_encs.get(w_buf).copied().unwrap_or(QuantEncoding::Bf16);
        let st_buf = spec.state_buf.as_deref().expect("validated state");
        let out_buf = spec.output_buf.as_deref().expect("validated out");
        let rows_p = spec.rows_param.as_deref().expect("validated rows");
        let k = spec.kernel_size;
        let dil = spec.dilation;
        let st_len = spec.state_len();
        let dec_w = cpu_decode_elem(w_enc, &format!("{w_buf}[static_cast<size_t>(c) * {k} + i]"));
        let dec_st = cpu_decode_elem(
            st_enc,
            &format!(
                "{st_buf}[static_cast<size_t>(i) * static_cast<size_t>({ch_p}) + static_cast<size_t>(c)]"
            ),
        );
        let dec_x = cpu_decode_elem(in_enc, &format!("{in_buf}[off]"));
        let enc_o = cpu_encode_elem(out_enc, &ep_c);
        let enc_st = cpu_encode_elem(st_enc, "s[i]");
        let mut dot = format!("(w[{}] * x_cur)", k - 1);
        for tap in (0..(k - 1)).rev() {
            dot = format!("std::fma(w[{tap}], s[{}], {dot})", tap * dil);
        }
        let _ = writeln!(
            out,
            "    for (int c = 0; c < {ch_p}; ++c) {{\n\
                     float w[{k}];\n\
                     for (int i = 0; i < {k}; ++i) w[i] = {dec_w};\n\
                     float s[{st_len}];\n\
                     for (int i = 0; i < {st_len}; ++i) s[i] = {dec_st};\n\
                     for (int r = 0; r < {rows_p}; ++r) {{\n\
                         const size_t off = static_cast<size_t>(r) * static_cast<size_t>({ch_p}) + static_cast<size_t>(c);\n\
                         const float x_cur = {dec_x};\n\
                         const float acc = {dot};\n\
                         {out_buf}[off] = {enc_o};\n\
                         for (int i = 0; i < {}; ++i) s[i] = s[i + 1];\n\
                         s[{}] = x_cur;\n\
                     }}\n\
                     for (int i = 0; i < {st_len}; ++i) {{\n\
                         {st_buf}[static_cast<size_t>(i) * static_cast<size_t>({ch_p}) + static_cast<size_t>(c)] = {enc_st};\n\
                     }}\n\
                 }}\n\
             }}",
            st_len - 1,
            st_len - 1
        );
    } else {
        for p in &spec.params {
            let _ = writeln!(out, "    (void){};", p.name());
        }
        let _ = writeln!(out, "}}");
    }
    [1, 1, 1]
}

fn cpu_decode_elem(enc: QuantEncoding, raw: &str) -> String {
    match enc {
        QuantEncoding::Bf16 => format!("siphon_cpu::bf16_to_f32({raw})"),
        QuantEncoding::F16 => format!("siphon_cpu::f16_to_f32({raw})"),
        QuantEncoding::Fp8E4m3 => format!("siphon_cpu::e4m3_to_f32({raw})"),
        _ => format!("static_cast<float>({raw})"),
    }
}

fn cpu_encode_elem(enc: QuantEncoding, val: &str) -> String {
    match enc {
        QuantEncoding::Bf16 => format!("siphon_cpu::f32_to_bf16({val})"),
        QuantEncoding::F16 => format!("siphon_cpu::f32_to_f16({val})"),
        _ => format!("static_cast<{}>({val})", enc.cpp_storage_type()),
    }
}
