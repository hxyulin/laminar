//! **Laminar `.lam` Language** — Rust-inspired, unambiguous LL(1) / LALR(1) syntax,
//! lexer, recursive-descent parser, and canonical pretty-printer for [`KernelProgram`].
//!
//! Replaces JSON as Laminar's kernel authoring and self-hosted standard library format.
//! Supports all 7 structured [`crate::dsl::KernelBody`] operators, composable epilogues,
//! hardware tile/PDL/occupancy schedules, and extensible custom kernels with typed
//! pointer roles and per-backend raw-string inline PTX/MSL/GLSL/C++ intrinsics.

pub mod block_parser;
pub mod block_printer;
pub mod generics;
pub mod graph_ast;
pub mod lexer;
pub mod parser;
pub mod printer;
mod scalar_parser;
pub mod typecheck;
pub mod types;

use std::{fmt, path::Path};

use crate::dsl::KernelProgram;
pub use block_parser::parse_block_kernel_source;
pub use block_printer::print_block_kernel_source;
pub use generics::{
    ComptimeBinOp, ComptimeBinding, ComptimeExpr, ComptimeIterable, ComptimeUnaryOp, ComptimeValue,
    ExportItem, KernelExportSpec, KernelGenericParam, KernelGenericParamKind, KernelTemplateDef,
    SymbolProvenance, is_valid_lam_dtype,
};
pub use graph_ast::{
    GraphAttrValue, GraphBinSugar, GraphDef, GraphParam, GraphStmt, GraphTypeRef, LamModule,
    PatternExpr, PreludeDef, RewriteCmpOp, RewriteDef, RewriteGuard, RewriteParam,
    RewriteParamType, RewriteVerifyReport, TypeAliasDef,
};
#[cfg(feature = "graph")]
pub use typecheck::lower_checked_graph_to_ir;
#[cfg(feature = "reference-eval")]
pub use typecheck::verify_rewrite_soundness;
pub use typecheck::{
    CheckedGraph, typecheck_graph, typecheck_kernel, typecheck_module, typecheck_rewrite,
};
pub use types::{BlockQuantType, DimExpr, DimParam, TensorType, TileType};

/// 1-based source location used in `.lam` lexer and parser diagnostics.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Span {
    /// 1-based line number.
    pub line: usize,
    /// 1-based column number.
    pub col: usize,
}

impl fmt::Display for Span {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}:{}", self.line, self.col)
    }
}

/// Lexer or parser error with exact `line:col` source location.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ParseError {
    /// Source position where the error occurred.
    pub span: Span,
    /// Human-readable error diagnostic.
    pub message: String,
}

impl ParseError {
    /// Constructs a new [`ParseError`] at `span`.
    #[must_use]
    pub fn new(span: Span, message: impl Into<String>) -> Self {
        Self {
            span,
            message: message.into(),
        }
    }
}

impl fmt::Display for ParseError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}:{}: {}", self.span.line, self.span.col, self.message)
    }
}

impl std::error::Error for ParseError {}

/// Parses a `.lam` source file containing zero or more `kernel` and `graph` definitions.
pub fn parse_lam_module(src: &str) -> Result<LamModule, ParseError> {
    parser::parse_module(src)
}

/// Parses a `.lam` source file without resolving `uses <name>;` prelude references.
pub fn parse_lam_module_unresolved(src: &str, file: Option<&str>) -> Result<LamModule, ParseError> {
    parser::parse_module_unresolved(src, file)
}

/// Parses a `.lam` source file, recording `file` in inline target [`crate::dsl::SourceLoc`]
/// metadata for `#line` directives.
pub fn parse_lam_module_with_file(src: &str, file: &str) -> Result<LamModule, ParseError> {
    parser::parse_module_with_file(src, Some(file))
}

/// Parses a `.lam` source file and resolves `uses <name>;` against both local and external preludes.
pub fn parse_lam_module_with_preludes(
    src: &str,
    file: Option<&str>,
    extra_preludes: &[PreludeDef],
) -> Result<LamModule, ParseError> {
    parser::parse_module_with_preludes(src, file, extra_preludes)
}

/// Parses a multi-file `.lam` suite `(filename, source)`, resolving cross-file `prelude` blocks
/// across all files in the suite.
pub fn parse_lam_suite(files: &[(&str, &str)]) -> Result<LamModule, ParseError> {
    parser::parse_suite(files)
}

/// Parses a `.lam` file from disk, recursively resolving `mod <name>;` and `import "<rel>";`
/// directives with cycle detection, diamond deduplication, and cross-module prelude resolution.
pub fn parse_lam_module_with_imports(path: &Path) -> Result<LamModule, ParseError> {
    parser::parse_module_with_imports(path)
}

/// Parses a `.lam` file from disk, recursively resolving `mod <name>;` and `import "<rel>";`
/// directives without resolving external `uses <name>;` preludes.
pub fn parse_lam_module_with_imports_unresolved(path: &Path) -> Result<LamModule, ParseError> {
    parser::parse_module_with_imports_unresolved(path)
}

/// Parses a `.lam` module from an in-memory virtual filesystem lookup closure, recursively
/// resolving `mod <name>;` and `import "<rel>";` directives with cycle detection.
pub fn parse_lam_module_with_imports_vfs<'a, F>(
    entry_path: &str,
    lookup: F,
    extra_preludes: &[PreludeDef],
) -> Result<LamModule, ParseError>
where
    F: Fn(&str) -> Option<&'a str>,
{
    parser::parse_module_with_imports_vfs(entry_path, lookup, extra_preludes)
}

/// Parses a `.lam` module from an in-memory virtual filesystem lookup closure without resolving
/// external `uses <name>;` preludes.
pub fn parse_lam_module_with_imports_vfs_unresolved<'a, F>(
    entry_path: &str,
    lookup: F,
) -> Result<LamModule, ParseError>
where
    F: Fn(&str) -> Option<&'a str>,
{
    parser::parse_module_with_imports_vfs_unresolved(entry_path, lookup)
}

/// Resolves `uses <name>;` references on custom kernels in `module` against `module.preludes`
/// plus `extra_preludes`.
pub fn resolve_lam_preludes(
    module: &mut LamModule,
    extra_preludes: &[PreludeDef],
) -> Result<(), ParseError> {
    parser::resolve_preludes(module, extra_preludes)
}

/// Parses a `.lam` source file into `KernelProgram`s, recording `file` for `#line` directives.
pub fn parse_lam_with_file(src: &str, file: &str) -> Result<Vec<KernelProgram>, ParseError> {
    Ok(parser::parse_module_with_file(src, Some(file))?.kernels)
}

/// Parses a `.lam` source file containing zero or more `kernel` definitions.
pub fn parse_lam(src: &str) -> Result<Vec<KernelProgram>, ParseError> {
    parser::parse_programs(src)
}

/// Parses a `.lam` source string expected to contain exactly one `kernel` definition.
pub fn parse_lam_single(src: &str) -> Result<KernelProgram, ParseError> {
    let mut programs = parse_lam(src)?;
    match programs.len() {
        1 => Ok(programs.remove(0)),
        0 => Err(ParseError::new(
            Span { line: 1, col: 1 },
            "expected a `kernel` definition, found empty file",
        )),
        n => Err(ParseError::new(
            Span { line: 1, col: 1 },
            format!("expected a single `kernel` definition, found {n}"),
        )),
    }
}

/// Formats a single [`KernelProgram`] into canonical `.lam` source.
#[must_use]
pub fn format_lam(program: &KernelProgram) -> String {
    printer::format_program(program)
}

/// Formats a slice of [`KernelProgram`] items into a canonical multi-kernel `.lam` file.
#[must_use]
pub fn format_lam_file(programs: &[KernelProgram]) -> String {
    printer::format_programs(programs)
}

/// Formats a complete [`LamModule`] (`kernel` + `graph` items) into canonical `.lam` source.
#[must_use]
pub fn format_lam_module(module: &LamModule) -> String {
    printer::format_module(module)
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use crate::dsl::{
        ArgRole, CustomKernelOp, EpilogueOp, InlineTarget, KernelArgSpec, KernelBody,
        KernelProgram, KernelStdlib, LoadPolicy, MemLayout, MmaInst, OccupancyContract, PdlPolicy,
        PdlTrigger, QuantEncoding, ReduceScope, TileSchedule,
    };

    use super::*;

    #[test]
    fn round_trips_all_twelve_stdlib_kernels_and_multi_kernel_file() {
        let stdlib = KernelStdlib::with_builtins();
        assert_eq!(stdlib.len(), 12);

        let all_programs: Vec<KernelProgram> =
            stdlib.entries().map(|e| e.program.clone()).collect();
        for prog in &all_programs {
            let formatted = format_lam(prog);
            let reparsed = parse_lam_single(&formatted)
                .unwrap_or_else(|e| panic!("failed to reparse {}: {e}", prog.name));
            assert_eq!(
                prog, &reparsed,
                "single-kernel round-trip mismatch for {}",
                prog.name
            );
            // Formatting must be idempotent.
            assert_eq!(
                format_lam(&reparsed),
                formatted,
                "formatter not idempotent for {}",
                prog.name
            );
        }

        let multi = format_lam_file(&all_programs);
        let reparsed_all = parse_lam(&multi).expect("parse multi-kernel .lam file");
        assert_eq!(reparsed_all, all_programs);
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "Exercises every structured op, epilogue op, load policy, reduce scope, MMA, and PDL variant."
    )]
    fn round_trips_all_seven_ops_all_epilogues_and_all_schedule_variants() {
        let sched = |load, reduce, mma, pdl| TileSchedule {
            block_threads: 128,
            rows_per_warp: 2,
            tile_m: 16,
            tile_n: 32,
            tile_k: 64,
            split_k: 2,
            vec_bytes: 16,
            unroll: 4,
            load_policy: load,
            stages: 2,
            preload_stages: 1,
            pdl,
            reduce_scope: reduce,
            mma,
            staging: crate::dsl::StagingMode::Smem,
            k_reduce: crate::dsl::KReductionOrder::Default,
            l2_swizzle: crate::dsl::L2Swizzle::None,
            warp_spec: crate::dsl::WarpSpecialize::None,
            occupancy: OccupancyContract {
                min_blocks_per_sm: 4,
                max_registers: Some(64),
                max_spills: 0,
                max_dynamic_smem: 4096,
                smem_carveout: None,
            },
            transforms: Vec::new(),
        };

        let programs = vec![
            KernelProgram {
                name: "op_quant_gemv".to_owned(),
                entry_symbol: None,
                body: KernelBody::QuantGemv {
                    m: 1024,
                    k: 2048,
                    weight_enc: QuantEncoding::Nvfp4,
                    act_enc: QuantEncoding::Bf16,
                    out_enc: QuantEncoding::F16,
                    grouped_experts: Some(8),
                },
                schedule: sched(
                    LoadPolicy::EvictFirstL2,
                    ReduceScope::Cluster { size: 16 },
                    MmaInst::None,
                    PdlPolicy {
                        enabled: true,
                        wait_after_preload: true,
                        trigger: PdlTrigger::EarlyStage(1),
                    },
                ),
                epilogue: vec![
                    EpilogueOp::ScaleOuter,
                    EpilogueOp::AddResidual,
                    EpilogueOp::BiasAdd,
                    EpilogueOp::Silu,
                    EpilogueOp::Gelu,
                    EpilogueOp::Clamp {
                        min: -6.0,
                        max: 6.0,
                    },
                ],
                description: "QuantGemv test".to_owned(),
                tune_space: None,
            },
            KernelProgram {
                name: "op_tiled_gemm".to_owned(),
                entry_symbol: None,
                body: KernelBody::TiledGemm {
                    m: 64,
                    n: 2048,
                    k: 2048,
                    weight_enc: QuantEncoding::Fp8E4m3,
                    act_enc: QuantEncoding::Mxfp8,
                    out_enc: QuantEncoding::F32,
                    trans_a: false,
                    trans_b: true,
                    accumulate: false,
                },
                schedule: sched(
                    LoadPolicy::TmaBulk,
                    ReduceScope::Block,
                    MmaInst::CudaMxf8Sm120,
                    PdlPolicy::disabled(),
                ),
                epilogue: vec![EpilogueOp::SplitKAtomicAdd],
                description: "TiledGemm test".to_owned(),
                tune_space: None,
            },
            KernelProgram {
                name: "op_rms_norm".to_owned(),
                entry_symbol: None,
                body: KernelBody::RmsNorm {
                    hidden: 2048,
                    eps: 1e-6,
                    one_plus_weight: true,
                    residual_add: true,
                    act_enc: None,
                    grouped: false,
                    round_normed_bf16: false,
                },
                schedule: sched(
                    LoadPolicy::CachedCa,
                    ReduceScope::Block,
                    MmaInst::CudaM16n8k16F16,
                    PdlPolicy {
                        enabled: true,
                        wait_after_preload: false,
                        trigger: PdlTrigger::BeforeEpilogue,
                    },
                ),
                epilogue: vec![EpilogueOp::QuantizeOut(QuantEncoding::Mxfp8)],
                description: "RMSNorm test".to_owned(),
                tune_space: None,
            },
            KernelProgram {
                name: "op_swiglu".to_owned(),
                entry_symbol: None,
                body: KernelBody::SwiGluFused {
                    hidden: 2048,
                    intermediate: 512,
                    weight_enc: QuantEncoding::Int4G32,
                    act_enc: QuantEncoding::F16,
                    out_enc: QuantEncoding::Bf16,
                    grouped_experts: Some(8),
                },
                schedule: sched(
                    LoadPolicy::StreamingCs,
                    ReduceScope::Warp,
                    MmaInst::MetalSimdgroup8x8,
                    PdlPolicy {
                        enabled: true,
                        wait_after_preload: false,
                        trigger: PdlTrigger::AfterStore,
                    },
                ),
                epilogue: vec![EpilogueOp::SiluMulGate],
                description: "SwiGLU test".to_owned(),
                tune_space: None,
            },
            KernelProgram {
                name: "op_moe_combine".to_owned(),
                entry_symbol: None,
                body: KernelBody::MoeCombine {
                    hidden: 2048,
                    top_k: 8,
                    weight_enc: QuantEncoding::Nvfp4,
                    shared_gate: false,
                },
                schedule: sched(
                    LoadPolicy::CpAsync,
                    ReduceScope::Warp,
                    MmaInst::VulkanCoopMat16x16,
                    PdlPolicy::disabled(),
                ),
                epilogue: vec![EpilogueOp::WeightedScatterAdd],
                description: "MoE combine test".to_owned(),
                tune_space: None,
            },
            KernelProgram {
                name: "op_attention_decode".to_owned(),
                entry_symbol: None,
                body: KernelBody::AttentionDecode {
                    head_dim: 128,
                    num_q_heads: 16,
                    num_kv_heads: 4,
                    kv_enc: QuantEncoding::Fp8E4m3,
                    split_kv: 4,
                    sliding_window: Some(4096),
                    sink_tokens: 4,
                    logit_softcap: Some(50.0),
                    gqa_group_shared: true,
                    output_gate: true,
                    paged_block_size: Some(16),
                },
                schedule: sched(
                    LoadPolicy::CachedCa,
                    ReduceScope::Warp,
                    MmaInst::CudaM16n8k16Bf16,
                    PdlPolicy::disabled(),
                ),
                epilogue: Vec::new(),
                description: "Attention decode test".to_owned(),
                tune_space: None,
            },
            KernelProgram {
                name: "op_attention_split_reduce".to_owned(),
                entry_symbol: None,
                body: KernelBody::AttentionSplitReduce {
                    head_dim: 256,
                    num_q_heads: 24,
                    split_kv: 4,
                    out_enc: QuantEncoding::Bf16,
                    output_gate: true,
                },
                schedule: sched(
                    LoadPolicy::CachedCa,
                    ReduceScope::Warp,
                    MmaInst::None,
                    PdlPolicy::disabled(),
                ),
                epilogue: Vec::new(),
                description: "Attention split reduce test".to_owned(),
                tune_space: None,
            },
            KernelProgram {
                name: "op_hyper_connections_up".to_owned(),
                entry_symbol: None,
                body: KernelBody::HyperConnectionsMix {
                    hidden: 2048,
                    streams: 4,
                    is_down: false,
                    eps: 1e-6,
                    act_enc: QuantEncoding::Bf16,
                    inject_mode: crate::dsl::HcInjectMode::None,
                },
                schedule: sched(
                    LoadPolicy::CachedCa,
                    ReduceScope::Block,
                    MmaInst::None,
                    PdlPolicy::disabled(),
                ),
                epilogue: Vec::new(),
                description: "Hyper-Connections up-mix test".to_owned(),
                tune_space: None,
            },
            KernelProgram {
                name: "op_ple_gather_add".to_owned(),
                entry_symbol: None,
                body: KernelBody::PleGatherAdd {
                    hidden: 2048,
                    act_enc: QuantEncoding::Bf16,
                },
                schedule: sched(
                    LoadPolicy::CachedCa,
                    ReduceScope::Warp,
                    MmaInst::None,
                    PdlPolicy::disabled(),
                ),
                epilogue: Vec::new(),
                description: "PLE gather-add test".to_owned(),
                tune_space: None,
            },
            KernelProgram {
                name: "op_h256_quant_b256f".to_owned(),
                entry_symbol: None,
                body: KernelBody::H256QuantB256f {
                    cols: 2048,
                    act_enc: QuantEncoding::Bf16,
                },
                schedule: sched(
                    LoadPolicy::CachedCa,
                    ReduceScope::Warp,
                    MmaInst::None,
                    PdlPolicy::disabled(),
                ),
                epilogue: Vec::new(),
                description: "H256 FWHT quantizer test".to_owned(),
                tune_space: None,
            },
            KernelProgram {
                name: "op_hint4xl_gemm".to_owned(),
                entry_symbol: None,
                body: KernelBody::Hint4XlGemm {
                    m: 4096,
                    n: 4096,
                    k: 2048,
                    per_row: true,
                    out_enc: QuantEncoding::Bf16,
                },
                schedule: sched(
                    LoadPolicy::CachedCa,
                    ReduceScope::Warp,
                    MmaInst::None,
                    PdlPolicy::disabled(),
                ),
                epilogue: Vec::new(),
                description: "HINT4XL GEMM test".to_owned(),
                tune_space: None,
            },
            KernelProgram {
                name: "op_hint4xl_moe".to_owned(),
                entry_symbol: None,
                body: KernelBody::Hint4XlMoe {
                    hidden: 2048,
                    intermediate: 512,
                    top_k: 8,
                    is_down: true,
                    out_enc: QuantEncoding::Bf16,
                },
                schedule: sched(
                    LoadPolicy::CachedCa,
                    ReduceScope::Warp,
                    MmaInst::None,
                    PdlPolicy::disabled(),
                ),
                epilogue: Vec::new(),
                description: "HINT4XL MoE down+combine test".to_owned(),
                tune_space: None,
            },
            KernelProgram {
                name: "op_attention_prefill".to_owned(),
                entry_symbol: None,
                body: KernelBody::AttentionPrefill {
                    head_dim: 128,
                    num_q_heads: 24,
                    num_kv_heads: 4,
                    sliding_window: Some(4096),
                    logit_softcap: Some(30.0),
                    causal: true,
                    save_lse: false,
                    varlen: false,
                    out_enc: None,
                },
                schedule: sched(
                    LoadPolicy::CachedCa,
                    ReduceScope::Warp,
                    MmaInst::None,
                    PdlPolicy::disabled(),
                ),
                epilogue: Vec::new(),
                description: "Attention prefill test".to_owned(),
                tune_space: None,
            },
            KernelProgram {
                name: "op_mla_decode".to_owned(),
                entry_symbol: None,
                body: KernelBody::MlaDecode {
                    kv_lora_rank: 512,
                    qk_rope_head_dim: 64,
                    v_head_dim: 128,
                    num_q_heads: 128,
                    kv_enc: QuantEncoding::Fp8E4m3,
                    split_kv: 4,
                },
                schedule: sched(
                    LoadPolicy::CachedCa,
                    ReduceScope::Warp,
                    MmaInst::None,
                    PdlPolicy::disabled(),
                ),
                epilogue: Vec::new(),
                description: "MLA decode test".to_owned(),
                tune_space: None,
            },
            KernelProgram {
                name: "op_recurrent_gdn".to_owned(),
                entry_symbol: None,
                body: KernelBody::RecurrentGdnStep {
                    head_dim: 128,
                    num_heads: 48,
                    state_enc: QuantEncoding::F32,
                    num_k_heads: 16,
                    l2_norm_qk: true,
                    gated_rmsnorm: true,
                },
                schedule: sched(
                    LoadPolicy::CachedCa,
                    ReduceScope::Warp,
                    MmaInst::CudaMxf4Nvf4Sm120,
                    PdlPolicy::disabled(),
                ),
                epilogue: vec![EpilogueOp::Clamp {
                    min: -32.0,
                    max: 32.0,
                }],
                description: "GDN test".to_owned(),
                tune_space: None,
            },
            KernelProgram {
                name: "op_causal_conv1d".to_owned(),
                entry_symbol: None,
                body: KernelBody::CausalConv1dStep {
                    channels: 10240,
                    kernel_size: 4,
                    silu: true,
                    act_enc: QuantEncoding::Bf16,
                },
                schedule: sched(
                    LoadPolicy::CachedCa,
                    ReduceScope::Warp,
                    MmaInst::None,
                    PdlPolicy::disabled(),
                ),
                epilogue: Vec::new(),
                description: "Causal conv1d test".to_owned(),
                tune_space: None,
            },
            KernelProgram {
                name: "op_recurrent_ssm".to_owned(),
                entry_symbol: None,
                body: KernelBody::RecurrentSsmStep {
                    num_heads: 64,
                    head_dim: 64,
                    d_state: 128,
                    state_enc: QuantEncoding::F32,
                },
                schedule: sched(
                    LoadPolicy::CachedCa,
                    ReduceScope::Warp,
                    MmaInst::None,
                    PdlPolicy::disabled(),
                ),
                epilogue: Vec::new(),
                description: "SSM test".to_owned(),
                tune_space: None,
            },
            KernelProgram {
                name: "op_rope_qknorm_kv_write".to_owned(),
                entry_symbol: None,
                body: KernelBody::RopeQkNormKvWrite {
                    head_dim: 256,
                    num_q_heads: 24,
                    num_kv_heads: 4,
                    rot_dim: 64,
                    rope_theta: 10_000_000.0,
                    one_plus_weight: true,
                    qk_norm: true,
                    kv_enc: QuantEncoding::Fp8E4m3,
                },
                schedule: sched(
                    LoadPolicy::CachedCa,
                    ReduceScope::Warp,
                    MmaInst::None,
                    PdlPolicy::disabled(),
                ),
                epilogue: Vec::new(),
                description: "RoPE QK-norm KV write test".to_owned(),
                tune_space: None,
            },
        ];

        let src = format_lam_file(&programs);
        let parsed = parse_lam(&src).expect("parse all 7 op families");
        assert_eq!(parsed, programs);
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "Constructs custom kernel fixture with raw string hash escaping and arch overrides."
    )]
    fn custom_kernel_raw_strings_with_embedded_hashes_and_arch_keys_round_trip() {
        let mut targets = BTreeMap::new();
        targets.insert(
            "cuda-sm120a".to_owned(),
            InlineTarget::CudaPtx {
                min_sm: 120,
                includes: vec!["<cooperative_groups.h>".to_owned()],
                helper_code: "const char* tricky = \"# and \"## inside\";".to_owned(),
                body_code: "    out[0] = x[0]; // \"#\"##".to_owned(),
                uses_pdl: true,
                pdl_mode: None,
                source_loc: crate::dsl::SourceLoc::default(),
            },
        );
        targets.insert(
            "cpu-avx2".to_owned(),
            InlineTarget::CpuSimd {
                target_attr: Some("avx2,fma".to_owned()),
                includes: vec!["<immintrin.h>".to_owned()],
                helper_code: String::new(),
                body_code: "    out[0] = x[0];".to_owned(),
            },
        );

        let prog = KernelProgram {
            name: "custom_tricky_raw".to_owned(),
            entry_symbol: None,
            body: KernelBody::Custom(CustomKernelOp {
                op_name: "tricky_entry_sym".to_owned(),
                dim_params: Vec::new(),
                args: vec![
                    KernelArgSpec {
                        name: "x".to_owned(),
                        role: ArgRole::ActivationIn,
                        encoding: QuantEncoding::Bf16,
                        layout: MemLayout::ColMajor,
                        read_only: false,
                        shape: None,
                    },
                    KernelArgSpec {
                        name: "kv".to_owned(),
                        role: ArgRole::State,
                        encoding: QuantEncoding::F16,
                        layout: MemLayout::PagedKv,
                        read_only: true,
                        shape: None,
                    },
                    KernelArgSpec {
                        name: "w".to_owned(),
                        role: ArgRole::ReadOnlyWeight,
                        encoding: QuantEncoding::Int4G64,
                        layout: MemLayout::PairedMma,
                        read_only: true,
                        shape: None,
                    },
                    KernelArgSpec {
                        name: "out".to_owned(),
                        role: ArgRole::Output,
                        encoding: QuantEncoding::F32,
                        layout: MemLayout::RowMajor,
                        read_only: false,
                        shape: None,
                    },
                ],
                scalar_params: vec![
                    ("int".to_owned(), "M".to_owned()),
                    ("unsigned int".to_owned(), "flags".to_owned()),
                ],
                param_order: Vec::new(),
                grid_expr: [64, 2, 1],
                grid_sym: None,
                smem_bytes: 2048,
                targets,
                uses_preludes: Vec::new(),
                preludes: BTreeMap::new(),
                fallback_op: None,
                doc: "ABI contract doc".to_owned(),
            }),
            schedule: TileSchedule {
                block_threads: 128,
                rows_per_warp: 1,
                tile_m: 16,
                tile_n: 1,
                tile_k: 64,
                split_k: 1,
                vec_bytes: 16,
                unroll: 2,
                load_policy: LoadPolicy::EvictFirstL2,
                stages: 1,
                preload_stages: 0,
                pdl: PdlPolicy::disabled(),
                reduce_scope: ReduceScope::Warp,
                mma: MmaInst::None,
                staging: crate::dsl::StagingMode::Smem,
                k_reduce: crate::dsl::KReductionOrder::Default,
                l2_swizzle: crate::dsl::L2Swizzle::None,
                warp_spec: crate::dsl::WarpSpecialize::None,
                occupancy: OccupancyContract::default(),
                transforms: Vec::new(),
            },
            epilogue: Vec::new(),
            description: "Tests raw string delimiter auto-depth and custom modifiers".to_owned(),
            tune_space: None,
        };

        let formatted = format_lam(&prog);
        // Must have promoted raw string delimiter to at least r###"..."### because text contains "##
        assert!(formatted.contains("r###\""));
        assert!(formatted.contains("arch = \"cuda-sm120a\""));
        assert!(formatted.contains("arch = \"cpu-avx2\""));
        let reparsed = parse_lam_single(&formatted).expect("reparse tricky custom kernel");
        assert_eq!(reparsed, prog);
    }

    #[test]
    fn parses_comments_raw_strings_and_reports_exact_error_spans() {
        let src = r#"
// Leading line comment
/* Outer /* nested */ block comment */
#[doc("Commented kernel")]
#[pdl(wait_after_preload = true, trigger = early_stage(1))]
#[occupancy(min_blocks = 4, max_regs = 64, max_spills = 0, max_smem = 8_192)]
kernel sample_gemv {
    op quant_gemv(
        m = 2_048,
        k = 2048,
        weight = nvfp4,
        act = bf16,
        out = bf16,
    );
    schedule {
        threads: 128,
        rows_per_warp: 4,
        tile: (16, 1, 256),
        load: evict_first_l2,
        stages: 2,
        preload: 2,
    }
    epilogue {
        scale_outer();
        clamp(min = -6.0, max = 6.0);
    }
}
"#;
        let parsed = parse_lam_single(src).expect("parse commented sample");
        assert_eq!(parsed.name, "sample_gemv");
        assert_eq!(parsed.schedule.occupancy.max_dynamic_smem, 8192);
        assert_eq!(
            parsed.epilogue,
            vec![
                EpilogueOp::ScaleOuter,
                EpilogueOp::Clamp {
                    min: -6.0,
                    max: 6.0
                }
            ]
        );

        // Error span tests:
        let bad_syntax = "kernel bad {\n    op bogus();\n}\n";
        let err = parse_lam(bad_syntax).expect_err("bogus op must fail");
        assert_eq!(err.span.line, 2);
        assert_eq!(err.span.col, 8);
        assert!(err.to_string().contains("2:8:"));

        let unterminated_comment = "kernel k {\n/* never closed";
        let err = parse_lam(unterminated_comment).expect_err("unterminated comment");
        assert_eq!(err.span.line, 2);
        assert_eq!(err.span.col, 1);

        let unterminated_raw =
            "kernel k() {\n    intrinsic metal {\n        body r#\"oops;\n    }\n}";
        let err = parse_lam(unterminated_raw).expect_err("unterminated raw string");
        assert_eq!(err.span.line, 3);
        assert!(err.message.contains("unterminated raw string"));

        let missing_sched =
            "kernel no_sched {\n    op moe_combine(hidden = 16, top_k = 2, weight = nvfp4);\n}\n";
        let err = parse_lam(missing_sched).expect_err("missing schedule");
        assert_eq!(err.span.line, 1);
        assert!(err.message.contains("missing a `schedule"));
    }

    #[test]
    fn typechecks_lowers_and_codegen_stdlib_graphs_and_qwen4_hot_decode() {
        use crate::{
            codegen_rust::{HostCodegenTarget, emit_rust_bindings},
            dsl::TargetArch,
            graph::{BackendProfile, DEFAULT_BUFFER_ALIGN, optimize_graph, plan_memory},
        };

        // 1. Parse, format round-trip, typecheck, fuse, and arena-plan stdlib/graphs.lam
        let graphs_src = include_str!("../../../../stdlib/graphs.lam");
        let graphs_mod = parse_lam_module(graphs_src).expect("parse stdlib/graphs.lam");
        assert_eq!(graphs_mod.graphs.len(), 3);
        let formatted_graphs = format_lam_module(&graphs_mod);
        let reparsed_graphs =
            parse_lam_module(&formatted_graphs).expect("reparse formatted graphs");
        assert_eq!(graphs_mod, reparsed_graphs);

        let checked = typecheck_module(&graphs_mod).expect("typecheck stdlib/graphs.lam");
        assert_eq!(checked.len(), 3);
        for cg in &checked {
            let ir = lower_checked_graph_to_ir(cg).expect("lower .lam graph to ModelGraph");
            let report = optimize_graph(&ir, &BackendProfile::CudaSm120.caps());
            assert!(report.optimized_nodes <= report.original_nodes);
            let plan = plan_memory(&report.graph, 1, 1, DEFAULT_BUFFER_ALIGN)
                .expect("plan arena for .lam graph");
            plan.arena
                .verify_no_overlap()
                .expect("arena allocations must not overlap");
            assert!(plan.arena_bytes > 0);
        }

        // 2. Parse, format round-trip, typecheck, emit CUDA sm120a/sm89, and generate Rust bindings
        //    for all 11 hot Qwen 4 decode kernels in stdlib/qwen4_hot_decode.lam.
        let hot_src = include_str!("../../../../stdlib/qwen4_hot_decode.lam");
        let hot_mod = parse_lam_module(hot_src).expect("parse stdlib/qwen4_hot_decode.lam");
        assert_eq!(hot_mod.kernels.len(), 18);
        let formatted_hot = format_lam_module(&hot_mod);
        let reparsed_hot = parse_lam_module(&formatted_hot).expect("reparse formatted hot decode");
        assert_eq!(hot_mod, reparsed_hot);
        typecheck_module(&hot_mod).expect("typecheck stdlib/qwen4_hot_decode.lam");

        for k in &hot_mod.kernels {
            let e120 = k
                .emit(TargetArch::CudaSm120a)
                .unwrap_or_else(|err| panic!("emit sm120a {}: {err}", k.name));
            assert!(e120.source.contains(&k.name));
            let e89 = k
                .adapted_for(TargetArch::CudaSm89)
                .emit(TargetArch::CudaSm89)
                .unwrap_or_else(|err| panic!("emit sm89 {}: {err}", k.name));
            assert!(e89.source.contains(&k.name));
        }

        let rust_cuda = emit_rust_bindings(
            &hot_mod,
            HostCodegenTarget::CudaRust,
            TargetArch::CudaSm120a,
            "Qwen4LaminarKernels",
        )
        .expect("emit CUDA Rust bindings");
        assert!(rust_cuda.contains("pub struct Qwen4LaminarKernels"));
        assert!(rust_cuda.contains("pub fn launch_qwen4_hc_inject_rms_norm_1p"));
        assert!(rust_cuda.contains("pub fn launch_qwen4_linear_nvfp4_k2048_rows"));
        assert!(rust_cuda.contains("args.launch_pdl"));

        let rust_graphs = emit_rust_bindings(
            &graphs_mod,
            HostCodegenTarget::CudaRust,
            TargetArch::CudaSm120a,
            "GraphOnly",
        )
        .expect("emit graph arena plans");
        assert!(rust_graphs.contains("pub struct Qwen4MoeDecodePlan"));
        assert!(rust_graphs.contains("pub struct Llama3DecodeLayerPlan"));
        assert!(rust_graphs.contains("pub const ARENA_BYTES: usize"));
    }

    #[test]
    fn typechecker_rejects_shape_mismatch_undeclared_dim_and_bad_nvfp4_alignment() {
        let bad_shape_graph = r"
graph bad_mm<B: dim = 1, H: dim = 2048, Wrong: dim = 512>(
    x: Tensor<[B, H], bf16>,
    w: weight Tensor<[H, Wrong], bf16>,
) -> Tensor<[B, H], bf16> {
    let y: Tensor<[B, H], bf16> = linear(x, w);
    return y;
}
";
        let m = parse_lam_module(bad_shape_graph).expect("parse bad_shape_graph");
        let err = typecheck_module(&m).expect_err("must reject inner dim K mismatch");
        assert!(err.to_string().contains("inner dim K mismatch"), "{err}");

        let bad_annot_graph = r"
graph bad_annot<B: dim = 1, H: dim = 2048>(
    x: Tensor<[B, H], bf16>,
    w: weight Tensor<[H], bf16>,
) -> Tensor<[B, H], bf16> {
    let y: Tensor<[B, H], f32> = rms_norm(x, w, eps = 1e-6);
    return y;
}
";
        let m2 = parse_lam_module(bad_annot_graph).expect("parse bad_annot_graph");
        let err2 = typecheck_module(&m2).expect_err("must reject dtype annotation mismatch");
        assert!(err2.to_string().contains("dtype mismatch"), "{err2}");

        let bad_nvfp4_kernel = r##"
kernel bad_align<N: dim = 10>(
    weight w: Tensor<[N, 10], nvfp4>,
) {
    grid (1, 1, 1);
    smem 0;
    schedule { threads: 32, rows_per_warp: 1, tile: (1, 1, 10) }
    intrinsic cuda(min_sm = 89) { body r#"return;"#; }
}
"##;
        let m3 = parse_lam_module(bad_nvfp4_kernel).expect("parse bad_nvfp4_kernel");
        let err3 = typecheck_module(&m3).expect_err("must reject non-16-aligned nvfp4 dim");
        assert!(err3.to_string().contains("not divisible by 16"), "{err3}");
    }

    #[test]
    fn round_trips_tune_blocks_block_quant_and_tile_annotations() {
        use crate::TargetSpec;

        let src = r#"
#[doc("Tunable NVFP4 GEMV using BlockQuant and Tile syntax")]
#[pdl(wait_after_preload = true, trigger = early_stage(1))]
#[occupancy(min_blocks = 4, max_spills = 0)]
kernel tunable_nvfp4_gemv {
    op quant_gemv(
        m = 2048,
        k = 2048,
        weight = BlockQuant<nvfp4, 16>,
        act = bf16,
        out = bf16,
    );

    schedule {
        threads: 128,
        rows_per_warp: 4,
        tile: Tile<64, 64, 32>,
        split_k: 1,
        vec_bytes: 16,
        unroll: 4,
        load: evict_first_l2,
        stages: 2,
        preload: 2,
        reduce: warp,
        mma: none,
    }

    epilogue {
        scale_outer();
        add_residual();
    }

    tune {
        min_blocks in [0, 2, 4, 6, 8] default 4;
        split_k in [1, 2, 4];
        use_pdl in [false, true];
        where (!use_pdl || target.pdl_overlap) && (split_k * 16384 <= target.max_smem);
    }
}
"#;
        let prog = parse_lam_single(src).expect("parse tunable kernel");
        typecheck_kernel(&prog).expect("typecheck tunable kernel");
        assert_eq!(prog.schedule.tile_m, 64);
        assert_eq!(prog.schedule.tile_n, 64);
        assert_eq!(prog.schedule.tile_k, 32);

        let tune = prog.tune_space.as_ref().expect("tune_space present");
        assert_eq!(tune.total_cartesian_size(), 30);
        let rtx5090 = TargetSpec::from_preset("rtx5090").expect("rtx5090");
        let rtx4090 = TargetSpec::from_preset("rtx4090").expect("rtx4090");
        let metal = TargetSpec::from_preset("metal-m5-max").expect("metal-m5-max");
        assert_eq!(tune.enumerate_valid(Some(&rtx5090), 100).len(), 30);
        assert_eq!(tune.enumerate_valid(Some(&rtx4090), 100).len(), 15);
        assert_eq!(tune.enumerate_valid(Some(&metal), 100).len(), 10);

        // Canonical format round-trip & idempotency
        let formatted = format_lam(&prog);
        let reparsed = parse_lam_single(&formatted).expect("reparse formatted tunable kernel");
        assert_eq!(prog, reparsed);
        assert_eq!(format_lam(&reparsed), formatted);

        // Verify BlockQuant<...> also works inside Tensor<[...], BlockQuant<...>> on custom kernels
        let custom_src = r##"
kernel custom_bq<N: dim = 2048, K: dim = 2048>(
    weight w: Tensor<[N, K], BlockQuant<nvfp4, 16>>,
    act x: Tensor<[1, K], bf16>,
    out y: Tensor<[1, N], bf16>,
) {
    grid (128, 1, 1);
    smem 0;
    schedule {
        threads: 128,
        tile: Tile<16, 1, 64>,
    }
    tune {
        min_blocks in [2, 4, 6];
        where threads % target.subgroup_size == 0;
    }
    intrinsic cuda(min_sm = 89) {
        body r#"return;"#;
    }
}
"##;
        let custom_prog = parse_lam_single(custom_src).expect("parse custom BlockQuant kernel");
        typecheck_kernel(&custom_prog).expect("typecheck custom BlockQuant kernel");
        let custom_fmt = format_lam(&custom_prog);
        assert_eq!(parse_lam_single(&custom_fmt).expect("reparse"), custom_prog);

        // Reject invalid BlockQuant group_size
        let bad_bq = "kernel bad { op quant_gemv(m = 64, k = 64, weight = BlockQuant<nvfp4, 32>, act = bf16, out = bf16); schedule { threads: 128, tile: (16, 1, 64) } }";
        assert!(parse_lam_single(bad_bq).is_err());

        // Reject unknown identifier in tune where clause during typecheck
        let bad_tune = r"
kernel bad_tune {
    op quant_gemv(m = 64, k = 64, weight = nvfp4, act = bf16, out = bf16);
    schedule { threads: 128, tile: (16, 1, 64) }
    tune {
        split_k in [1, 2];
        where typo_param <= target.max_smem;
    }
}
";
        let bad_prog = parse_lam_single(bad_tune).expect("parses syntactically");
        let err = typecheck_kernel(&bad_prog).expect_err("typecheck must reject typo_param");
        assert!(err.to_string().contains("typo_param"), "{err}");
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "End-to-end test covering preludes, concise schedules, u8/f64, pdl=manual, and #line directives."
    )]
    fn preludes_concise_schedules_u8_f64_pdl_manual_and_line_directives() {
        let src = r##"prelude cuda demo_helpers {
    r#"
namespace demo_helpers {
__device__ __forceinline__ double sq(double v) { return v * v; }
}
"#;
}

kernel demo_k1(
    weight lut: u8,
    act x: f64,
    out y: f64,
) {
    uses demo_helpers;

    schedule {
        threads: 128,
    }

    intrinsic cuda(min_sm = 120, pdl = manual) {
        helper r#"
__device__ __forceinline__ double add_one(double v) { return v + 1.0; }
"#;
        body r#"
    uint8_t b = lut[threadIdx.x];
    siphon_dsl::pdl_wait();
    y[threadIdx.x] = demo_helpers::sq(add_one(x[threadIdx.x])) + double(b);
    siphon_dsl::pdl_trigger();
"#;
    }
}

kernel demo_k2(
    act x: f64,
    out y: f64,
) {
    uses demo_helpers;

    schedule {
        threads: 128,
    }

    intrinsic cuda(min_sm = 89, pdl = off) {
        body r#"
    y[threadIdx.x] = demo_helpers::sq(x[threadIdx.x]);
"#;
    }
}
"##;
        let module = parse_lam_module_with_file(src, "tests/demo.lam").expect("parse module");
        assert_eq!(module.preludes.len(), 1);
        assert_eq!(module.kernels.len(), 2);

        // Lossless module format <-> parse round-trip with concise schedules & preludes.
        let formatted = format_lam_module(&module);
        assert!(
            !formatted.contains("grid (1, 1, 1);"),
            "concise custom kernel should omit default grid:\n{formatted}"
        );
        assert!(
            !formatted.contains("smem 0;"),
            "concise custom kernel should omit default smem:\n{formatted}"
        );
        assert!(
            !formatted.contains("rows_per_warp: 1"),
            "concise custom kernel should omit default rows_per_warp:\n{formatted}"
        );
        assert!(
            formatted.contains("pdl = manual"),
            "manual PDL mode should print canonically:\n{formatted}"
        );
        let reparsed = parse_lam_module(&formatted).expect("reparse formatted module");
        assert_eq!(module, reparsed);

        // Emit CUDA bundle: prelude emitted ONCE, #line directives point to tests/demo.lam,
        // u8 -> uint8_t, f64 -> double, and pdl = manual avoids duplicate auto pdl_wait().
        let bundle =
            crate::dsl::emit_cuda_bundle(&module.kernels, crate::dsl::TargetArch::CudaSm120a)
                .expect("emit cuda bundle");
        assert_eq!(
            bundle.matches("namespace demo_helpers").count(),
            1,
            "prelude must be deduplicated once per TU"
        );
        assert!(
            bundle.contains("const uint8_t* __restrict__ lut"),
            "u8 weight must lower to const uint8_t* __restrict__"
        );
        assert!(
            bundle.contains("const double* x"),
            "f64 activation under pdl=manual must lower to const double* without __restrict__"
        );
        assert!(
            bundle.contains("#line 21 \"tests/demo.lam\""),
            "helper #line directive missing:\n{bundle}"
        );
        assert!(
            bundle.contains("#line 24 \"tests/demo.lam\""),
            "body #line directive missing:\n{bundle}"
        );
        assert_eq!(
            bundle.matches("siphon_dsl::pdl_wait()").count(),
            1,
            "pdl = manual must not auto-insert a second pdl_wait()"
        );

        // Unknown prelude must produce a clear parse error.
        let bad = r##"
kernel missing_prelude_test(act x: f32, out y: f32) {
    uses nonexistent;
    schedule { threads: 64 }
    intrinsic cuda(min_sm = 89) { body r#"return;"#; }
}
"##;
        let err = parse_lam_module(bad).expect_err("unknown prelude must fail");
        assert!(
            err.message.contains("unknown prelude `nonexistent`"),
            "{err}"
        );
    }

    #[test]
    fn metal_bundle_preludes_line_directives_and_helper_isolation() {
        let src = r##"
prelude cuda shared_math {
    r#"
namespace shared_math {
__device__ __forceinline__ float sq(float v) { return v * v; }
}
"#;
}

prelude metal shared_math {
    r#"
namespace shared_math {
static inline float sq(float v) { return v * v; }
}
"#;
}

kernel mtl_k1(
    act x: f32,
    out y: f32,
    param n: u32,
) {
    uses shared_math;
    schedule { threads: 64 }
    intrinsic metal {
        helper r#"
static inline float scale_it(float v) { return v * 2.0f; }
"#;
        body r#"
    if (tid < p.n) {
        y[tid] = shared_math::sq(scale_it(x[tid]));
    }
"#;
    }
}

kernel mtl_k2(
    act x: f32,
    out y: f32,
    param n: u32,
) {
    uses shared_math;
    schedule { threads: 64 }
    intrinsic metal {
        helper r#"
static inline float scale_it(float v) { return v + 3.0f; }
"#;
        body r#"
    if (tid < p.n) {
        y[tid] = shared_math::sq(scale_it(x[tid]));
    }
"#;
    }
}
"##;
        let module =
            parse_lam_module_with_file(src, "tests/metal_demo.lam").expect("parse metal module");
        assert_eq!(module.preludes.len(), 2);
        assert_eq!(module.kernels.len(), 2);

        let bundle = crate::dsl::emit_metal_bundle(&module.kernels).expect("emit metal bundle");
        assert_eq!(
            bundle.matches("namespace shared_math").count(),
            1,
            "metal prelude must be emitted once and cuda prelude must be skipped:\n{bundle}"
        );
        assert!(
            !bundle.contains("__device__"),
            "cuda prelude must never leak into metal bundle:\n{bundle}"
        );
        assert!(
            bundle.contains("namespace laminar_k_0") && bundle.contains("namespace laminar_k_1"),
            "per-kernel helper functions must be isolated into distinct namespaces:\n{bundle}"
        );
        assert!(
            bundle.contains("kernel void mtl_k1(") && bundle.contains("kernel void mtl_k2("),
            "entry points must remain unmangled at global scope:\n{bundle}"
        );
        assert!(
            bundle.contains("#line ") && bundle.contains("\"tests/metal_demo.lam\""),
            "metal #line directives must point to tests/metal_demo.lam:\n{bundle}"
        );
    }

    #[test]
    fn cross_file_suite_resolves_shared_preludes_and_rejects_duplicates() {
        let common_src = r##"
prelude cuda suite_common {
    r#"namespace suite_cu { __device__ __forceinline__ float sq(float v) { return v * v; } }"#;
}

prelude metal suite_common {
    r#"namespace suite_mtl { inline float sq(float v) { return v * v; } }"#;
}
"##;
        let ops_src = r##"
kernel suite_k1(
    act x: f32,
    out y: f32,
    param n: u32,
) {
    uses suite_common;

    schedule {
        threads: 64,
    }

    intrinsic cuda(min_sm = 80, pdl = off) {
        body r#"    if (threadIdx.x < n) y[threadIdx.x] = suite_cu::sq(x[threadIdx.x]);"#;
    }

    intrinsic metal {
        body r#"    if (tid < p.n) y[tid] = suite_mtl::sq(x[tid]);"#;
    }
}
"##;
        // Single-file parse_lam_module must still reject missing prelude.
        assert!(parse_lam_module(ops_src).is_err());

        // Unresolved parse succeeds and round-trips through format_lam_module.
        let unresolved =
            parse_lam_module_unresolved(ops_src, Some("ops.lam")).expect("parse unresolved");
        assert_eq!(unresolved.preludes.len(), 0);
        assert_eq!(unresolved.kernels.len(), 1);
        let formatted = format_lam_module(&unresolved);
        assert!(formatted.contains("uses suite_common;"));

        // Multi-file parse_lam_suite resolves cross-file preludes for both CUDA and Metal.
        let suite = parse_lam_suite(&[("common.lam", common_src), ("ops.lam", ops_src)])
            .expect("parse cross-file suite");
        assert_eq!(suite.preludes.len(), 2);
        assert_eq!(suite.kernels.len(), 1);

        let cuda_bundle =
            crate::dsl::emit_cuda_bundle(&suite.kernels, crate::dsl::TargetArch::CudaSm120a)
                .expect("emit cuda bundle");
        assert!(cuda_bundle.contains("namespace suite_cu"));
        assert!(!cuda_bundle.contains("namespace suite_mtl"));

        let metal_bundle =
            crate::dsl::emit_metal_bundle(&suite.kernels).expect("emit metal bundle");
        assert!(metal_bundle.contains("namespace suite_mtl"));
        assert!(!metal_bundle.contains("namespace suite_cu"));

        // Duplicate prelude across files must fail cleanly.
        let dup_err = parse_lam_suite(&[("a.lam", common_src), ("b.lam", common_src)])
            .expect_err("duplicate prelude across files must error");
        assert!(dup_err.message.contains("duplicate `prelude"));
    }

    #[test]
    fn parses_formats_and_resolves_mod_and_import_with_cycle_and_diamond_handling() {
        let root_src = "mod a;\nmod b;\nimport \"shared/extra.lam\";\n";
        let parsed = parse_lam_module(root_src).expect("parse mod/import module");
        assert_eq!(parsed.mods, vec!["a", "b"]);
        assert_eq!(parsed.imports, vec!["shared/extra.lam"]);
        assert_eq!(
            format_lam_module(&parsed),
            root_src,
            "mod/import round-trip formatting must be exact"
        );

        let k_a = "kernel k_a(act x: bf16, out y: bf16, param n: u32) {\n    map idx in 0..n {\n        y[idx] = x[idx];\n    }\n}\n";
        let k_b = "import \"shared/extra.lam\";\n\nkernel k_b(act x: bf16, out y: bf16, param n: u32) {\n    map idx in 0..n {\n        y[idx] = x[idx];\n    }\n}\n";
        let k_extra = "kernel k_extra(act x: bf16, out y: bf16, param n: u32) {\n    map idx in 0..n {\n        y[idx] = x[idx];\n    }\n}\n";

        let vfs: BTreeMap<&str, &str> = BTreeMap::from([
            ("pkg/mod.lam", root_src),
            ("pkg/a.lam", k_a),
            ("pkg/b.lam", k_b),
            ("pkg/shared/extra.lam", k_extra),
        ]);

        // Diamond import (`mod.lam -> b.lam -> shared/extra.lam` and `mod.lam -> shared/extra.lam`)
        // must deduplicate `k_extra` cleanly.
        let resolved =
            parse_lam_module_with_imports_vfs("pkg/mod.lam", |p| vfs.get(p).copied(), &[])
                .expect("resolve VFS diamond imports");
        let names: Vec<&str> = resolved.kernels.iter().map(|k| k.name.as_str()).collect();
        assert_eq!(names, vec!["k_a", "k_extra", "k_b"]);

        // Cycle detection (`x.lam -> y.lam -> x.lam`) must error with clear cycle trace.
        let cyc_vfs: BTreeMap<&str, &str> = BTreeMap::from([
            ("x.lam", "import \"y.lam\";\n"),
            ("y.lam", "import \"x.lam\";\n"),
        ]);
        let err = parse_lam_module_with_imports_vfs("x.lam", |p| cyc_vfs.get(p).copied(), &[])
            .expect_err("cyclic import must fail");
        assert!(
            err.message.contains("cyclic `.lam` module import"),
            "unexpected cycle error: {}",
            err.message
        );

        // Disk loader must resolve the real `stdlib/core/mod.lam` tree cleanly.
        let core_mod =
            std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../stdlib/core/mod.lam");
        let on_disk = parse_lam_module_with_imports(&core_mod).expect("load stdlib/core/mod.lam");
        assert_eq!(
            on_disk.mods.len(),
            crate::dsl::STDLIB_CORE_SUBMODULE_SOURCES.len()
        );
        assert!(on_disk.kernels.len() >= 63);
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "Compares ergonomic stdlib/graphs.lam against full explicit Tensor/add reference IR plus negative type-safety tests."
    )]
    fn graph_ergonomics_type_aliases_let_inference_and_binary_sugar_match_explicit_ir() {
        use crate::graph::{BackendProfile, DEFAULT_BUFFER_ALIGN, optimize_graph, plan_memory};

        // Original explicit-type + explicit-add() version of stdlib/graphs.lam
        let explicit_src = r#"
#[doc("Qwen 4 35B-A3B NVFP4 routed + shared MoE decode block in typed SSA .lam dataflow.")]
graph qwen4_moe_decode<B: dim = 1, H: dim = 2048, I: dim = 512, E: dim = 256, K: dim = 8>(
    x: Tensor<[B, H], bf16>,
    norm_w: weight Tensor<[H], bf16>,
    router_w: weight Tensor<[E, H], bf16>,
    gate_up_w: weight Tensor<[E, 2 * I, H], nvfp4>,
    down_w: weight Tensor<[E, H, I], nvfp4>,
    shared_gate_w: weight Tensor<[I, H], nvfp4>,
    shared_up_w: weight Tensor<[I, H], nvfp4>,
    shared_down_w: weight Tensor<[H, I], nvfp4>,
) -> Tensor<[B, H], bf16> {
    let h: Tensor<[B, H], bf16> = rms_norm(x, norm_w, eps = 1e-6, one_plus_weight = true);
    let (topk_ids, topk_w) = moe_route(h, router_w, norm_topk_prob = true, top_k = K);
    let routed: Tensor<[B, H], bf16> = moe_experts(h, topk_ids, topk_w, gate_up_w, down_w, top_k = K);
    let sh_gate: Tensor<[B, I], bf16> = linear(h, shared_gate_w);
    let sh_up: Tensor<[B, I], bf16> = linear(h, shared_up_w);
    let sh_mid: Tensor<[B, I], bf16> = silu_mul(sh_gate, sh_up);
    let sh_out: Tensor<[B, H], bf16> = linear(sh_mid, shared_down_w);
    let moe_sum: Tensor<[B, H], bf16> = add(routed, sh_out);
    let out: Tensor<[B, H], bf16> = add(x, moe_sum);
    return out;
}

#[doc("Qwen 4 Gated DeltaNet (GDN) recurrent linear-attention + MoE decode layer.")]
graph qwen4_gdn_layer<B: dim = 1, H: dim = 2048, QKV: dim = 8192, V: dim = 4096, I: dim = 512, E: dim = 256, K: dim = 8>(
    x: Tensor<[B, H], bf16>,
    attn_norm_w: weight Tensor<[H], bf16>,
    in_proj_w: weight Tensor<[QKV, H], nvfp4>,
    conv_w: weight Tensor<[QKV, 4], bf16>,
    conv_state: state Tensor<[B, QKV, 4], bf16>,
    gdn_state: state Tensor<[B, 32, 128, 128], fp8_e4m3>,
    out_proj_w: weight Tensor<[H, V], nvfp4>,
    mlp_norm_w: weight Tensor<[H], bf16>,
    router_w: weight Tensor<[E, H], bf16>,
    gate_up_w: weight Tensor<[E, 2 * I, H], nvfp4>,
    down_w: weight Tensor<[E, H, I], nvfp4>,
) -> Tensor<[B, H], bf16> {
    let h0: Tensor<[B, H], bf16> = rms_norm(x, attn_norm_w, eps = 1e-6, one_plus_weight = true);
    let qkv: Tensor<[B, QKV], bf16> = linear(h0, in_proj_w);
    let conv_out: Tensor<[B, QKV], bf16> = conv1d(qkv, conv_w, conv_state, dilation = 1, kernel_size = 4);
    let gdn_out: Tensor<[B, V], bf16> = gdn_recurrent(conv_out, gdn_state, head_dim = 128, num_key_heads = 16, num_value_heads = 32, out_dim = V);
    let attn_proj: Tensor<[B, H], bf16> = linear(gdn_out, out_proj_w);
    let mid_res: Tensor<[B, H], bf16> = add(x, attn_proj);
    let h1: Tensor<[B, H], bf16> = rms_norm(mid_res, mlp_norm_w, eps = 1e-6, one_plus_weight = true);
    let (topk_ids, topk_w) = moe_route(h1, router_w, norm_topk_prob = true, top_k = K);
    let routed: Tensor<[B, H], bf16> = moe_experts(h1, topk_ids, topk_w, gate_up_w, down_w, top_k = K);
    let out: Tensor<[B, H], bf16> = add(mid_res, routed);
    return out;
}

#[doc("Portable Llama 3 / Qwen 3 dense GQA + SwiGLU decode layer (CUDA, Metal, Vulkan, CPU).")]
graph llama3_decode_layer<B: dim = 1, H: dim = 4096, KV: dim = 1024, I: dim = 14336, L: dim = 4096>(
    x: Tensor<[B, H], bf16>,
    attn_norm_w: weight Tensor<[H], bf16>,
    q_w: weight Tensor<[H, H], int4_g64>,
    k_w: weight Tensor<[KV, H], int4_g64>,
    v_w: weight Tensor<[KV, H], int4_g64>,
    o_w: weight Tensor<[H, H], int4_g64>,
    kv_cache: state Tensor<[B, 2, L, KV], f16>,
    mlp_norm_w: weight Tensor<[H], bf16>,
    gate_w: weight Tensor<[I, H], int4_g64>,
    up_w: weight Tensor<[I, H], int4_g64>,
    down_w: weight Tensor<[H, I], int4_g64>,
) -> Tensor<[B, H], bf16> {
    let h0: Tensor<[B, H], bf16> = rms_norm(x, attn_norm_w, eps = 1e-5, one_plus_weight = false);
    let q: Tensor<[B, H], bf16> = linear(h0, q_w);
    let k: Tensor<[B, KV], bf16> = linear(h0, k_w);
    let v: Tensor<[B, KV], bf16> = linear(h0, v_w);
    let (q_rot, k_rot) = rope(q, k, head_dim = 128, rope_theta = 500000.0);
    let attn: Tensor<[B, H], bf16> = sdpa(q_rot, k_rot, v, kv_cache, causal = true, head_dim = 128, num_kv_heads = 8, num_q_heads = 32);
    let attn_out: Tensor<[B, H], bf16> = linear(attn, o_w);
    let res1: Tensor<[B, H], bf16> = add(x, attn_out);
    let h1: Tensor<[B, H], bf16> = rms_norm(res1, mlp_norm_w, eps = 1e-5, one_plus_weight = false);
    let gate: Tensor<[B, I], bf16> = linear(h1, gate_w);
    let up: Tensor<[B, I], bf16> = linear(h1, up_w);
    let act: Tensor<[B, I], bf16> = silu_mul(gate, up);
    let mlp_out: Tensor<[B, H], bf16> = linear(act, down_w);
    let out: Tensor<[B, H], bf16> = add(res1, mlp_out);
    return out;
}
"#;

        let sugar_src = include_str!("../../../../stdlib/graphs.lam");
        let explicit_mod = parse_lam_module(explicit_src).expect("parse explicit graphs");
        let sugar_mod = parse_lam_module(sugar_src).expect("parse stdlib/graphs.lam");

        // Canonical formatting of stdlib/graphs.lam must be strictly idempotent.
        assert_eq!(format_lam_module(&sugar_mod), sugar_src);

        let exp_checked = typecheck_module(&explicit_mod).expect("typecheck explicit graphs");
        let sug_checked = typecheck_module(&sugar_mod).expect("typecheck stdlib/graphs.lam");
        assert_eq!(exp_checked.len(), sug_checked.len());

        for (ec, sc) in exp_checked.iter().zip(sug_checked.iter()) {
            assert_eq!(ec.env, sc.env, "inferred env mismatch for {}", ec.def.name);
            let e_ir = lower_checked_graph_to_ir(ec).expect("lower explicit IR");
            let s_ir = lower_checked_graph_to_ir(sc).expect("lower ergonomic IR");
            assert_eq!(
                serde_json::to_value(&e_ir).unwrap(),
                serde_json::to_value(&s_ir).unwrap(),
                "lowered ModelGraph IR must be 100% identical for {}",
                ec.def.name
            );
            let e_opt = optimize_graph(&e_ir, &BackendProfile::CudaSm120.caps());
            let s_opt = optimize_graph(&s_ir, &BackendProfile::CudaSm120.caps());
            let e_plan = plan_memory(&e_opt.graph, 1, 1, DEFAULT_BUFFER_ALIGN).unwrap();
            let s_plan = plan_memory(&s_opt.graph, 1, 1, DEFAULT_BUFFER_ALIGN).unwrap();
            assert_eq!(e_plan.arena_bytes, s_plan.arena_bytes);
        }

        // Graph-local `type` aliases (non-generic + generic), inline checked assertions, and `*` sugar.
        let local_src = r"type W<M, K> = weight Tensor<[M, K], nvfp4>;

graph gated_proj<B: dim = 1, H: dim = 512, I: dim = 1024>(
    x: Tensor<[B, H], bf16>,
    g_w: W<I, H>,
    u_w: W<I, H>,
    d_w: W<H, I>,
) -> Tensor<[B, H], bf16> {
    type Act = Tensor<[B, H], bf16>;
    type Mid<D> = Tensor<[B, D], bf16>;
    let g: Mid<I> = linear(x, g_w);
    let u = linear(x, u_w);
    let prod = g * u;
    let down: Act = linear(prod, d_w);
    let out = x + down;
    return out;
}
";
        let local_mod = parse_lam_module(local_src).expect("parse local_src");
        assert_eq!(format_lam_module(&local_mod), local_src);
        let checked_local = typecheck_module(&local_mod).expect("typecheck local_src");
        let ir_local = lower_checked_graph_to_ir(&checked_local[0]).expect("lower local_src");
        assert!(
            ir_local
                .nodes
                .iter()
                .any(|n| matches!(n.op, crate::graph::OpKind::Mul))
        );

        // Negative safety checks:
        // 1. Undeclared dim inside a `type` alias is rejected (no implicit dims).
        let bad_undeclared = r"
type BadAct = Tensor<[B, MissingDim], bf16>;
graph g<B: dim = 1, H: dim = 64>(x: BadAct) -> BadAct {
    return x;
}
";
        let m_bad = parse_lam_module(bad_undeclared).expect("parse bad_undeclared");
        let err = typecheck_module(&m_bad).expect_err("must reject undeclared dim in alias");
        assert!(err.to_string().contains("MissingDim"), "{err}");

        // 2. Role-bearing alias cannot be used as return type or `let` annotation.
        let bad_role_ret = r"
type W<M, K> = weight Tensor<[M, K], nvfp4>;
graph g<B: dim = 1, H: dim = 64>(x: Tensor<[B, H], bf16>) -> W<B, H> {
    return x;
}
";
        let err = parse_lam_module(bad_role_ret).expect_err("role alias in return must error");
        assert!(err.message.contains("cannot carry parameter role"), "{err}");

        // 3. Conflicting explicit role + alias role is rejected.
        let bad_conflict = r"
type W<M, K> = weight Tensor<[M, K], nvfp4>;
graph g<B: dim = 1, H: dim = 64>(w: state W<H, H>) -> Tensor<[B, H], bf16> {
    return w;
}
";
        let err = parse_lam_module(bad_conflict).expect_err("conflicting role must error");
        assert!(err.message.contains("conflicting parameter role"), "{err}");

        // 4. Alias arity mismatch is rejected.
        let bad_arity = r"
type W<M, K> = weight Tensor<[M, K], nvfp4>;
graph g<B: dim = 1, H: dim = 64>(w: W<H>) -> Tensor<[B, H], bf16> {
    return w;
}
";
        let err = parse_lam_module(bad_arity).expect_err("arity mismatch must error");
        assert!(
            err.message.contains("expects 2 dimension argument"),
            "{err}"
        );

        // 5. Shape mismatch is STILL statically rejected even with omitted `let` annotations.
        let bad_inferred_add = r"
graph bad_add<B: dim = 1, H: dim = 64, I: dim = 128>(
    x: Tensor<[B, H], bf16>,
    w: weight Tensor<[I, H], nvfp4>,
) -> Tensor<[B, H], bf16> {
    let y = linear(x, w);
    let out = x + y;
    return out;
}
";
        let m_add = parse_lam_module(bad_inferred_add).expect("parse bad_inferred_add");
        let err = typecheck_module(&m_add).expect_err("must reject mismatched inferred add");
        assert!(err.to_string().contains("mismatch"), "{err}");

        // 6. Explicit checked inline assertion `: Alias` catches shape mismatch.
        let bad_inline_assert = r"
type Act<B, D> = Tensor<[B, D], bf16>;
graph bad_assert<B: dim = 1, H: dim = 64, I: dim = 128>(
    x: Act<B, H>,
    w: weight Tensor<[I, H], nvfp4>,
) -> Act<B, I> {
    let y: Act<B, H> = linear(x, w);
    return y;
}
";
        let m_as = parse_lam_module(bad_inline_assert).expect("parse bad_inline_assert");
        let err = typecheck_module(&m_as).expect_err("must reject wrong inline alias assertion");
        assert!(err.to_string().contains("mismatch"), "{err}");
    }
}
