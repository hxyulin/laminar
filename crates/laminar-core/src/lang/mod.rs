//! **Laminar `.lam` Language** — Rust-inspired, unambiguous LL(1) / LALR(1) syntax,
//! lexer, recursive-descent parser, and canonical pretty-printer for [`KernelProgram`].
//!
//! Replaces JSON as Laminar's kernel authoring and self-hosted standard library format.
//! Supports all 7 structured [`crate::dsl::KernelBody`] operators, composable epilogues,
//! hardware tile/PDL/occupancy schedules, and extensible custom kernels with typed
//! pointer roles and per-backend raw-string inline PTX/MSL/GLSL/C++ intrinsics.

pub mod lexer;
pub mod parser;
pub mod printer;

use std::fmt;

use crate::dsl::KernelProgram;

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
            occupancy: OccupancyContract {
                min_blocks_per_sm: 4,
                max_registers: Some(64),
                max_spills: 0,
                max_dynamic_smem: 4096,
            },
        };

        let programs = vec![
            KernelProgram {
                name: "op_quant_gemv".to_owned(),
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
            },
            KernelProgram {
                name: "op_tiled_gemm".to_owned(),
                body: KernelBody::TiledGemm {
                    m: 64,
                    n: 2048,
                    k: 2048,
                    weight_enc: QuantEncoding::Fp8E4m3,
                    act_enc: QuantEncoding::Mxfp8,
                    out_enc: QuantEncoding::F32,
                },
                schedule: sched(
                    LoadPolicy::TmaBulk,
                    ReduceScope::Block,
                    MmaInst::CudaMxf8Sm120,
                    PdlPolicy::disabled(),
                ),
                epilogue: vec![EpilogueOp::SplitKAtomicAdd],
                description: "TiledGemm test".to_owned(),
            },
            KernelProgram {
                name: "op_rms_norm".to_owned(),
                body: KernelBody::RmsNorm {
                    hidden: 2048,
                    eps: 1e-6,
                    one_plus_weight: true,
                    residual_add: true,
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
            },
            KernelProgram {
                name: "op_swiglu".to_owned(),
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
            },
            KernelProgram {
                name: "op_moe_combine".to_owned(),
                body: KernelBody::MoeCombine {
                    hidden: 2048,
                    top_k: 8,
                    weight_enc: QuantEncoding::Nvfp4,
                },
                schedule: sched(
                    LoadPolicy::CpAsync,
                    ReduceScope::Warp,
                    MmaInst::VulkanCoopMat16x16,
                    PdlPolicy::disabled(),
                ),
                epilogue: vec![EpilogueOp::WeightedScatterAdd],
                description: "MoE combine test".to_owned(),
            },
            KernelProgram {
                name: "op_attention_decode".to_owned(),
                body: KernelBody::AttentionDecode {
                    head_dim: 128,
                    num_q_heads: 16,
                    num_kv_heads: 4,
                    kv_enc: QuantEncoding::Fp8E4m3,
                    split_kv: 4,
                },
                schedule: sched(
                    LoadPolicy::CachedCa,
                    ReduceScope::Warp,
                    MmaInst::CudaM16n8k16Bf16,
                    PdlPolicy::disabled(),
                ),
                epilogue: Vec::new(),
                description: "Attention decode test".to_owned(),
            },
            KernelProgram {
                name: "op_recurrent_gdn".to_owned(),
                body: KernelBody::RecurrentGdnStep {
                    head_dim: 128,
                    num_heads: 16,
                    state_enc: QuantEncoding::F32,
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
            },
        ];

        let src = format_lam_file(&programs);
        let parsed = parse_lam(&src).expect("parse all 7 op families");
        assert_eq!(parsed, programs);
    }

    #[test]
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
            body: KernelBody::Custom(CustomKernelOp {
                op_name: "tricky_entry_sym".to_owned(),
                args: vec![
                    KernelArgSpec {
                        name: "x".to_owned(),
                        role: ArgRole::ActivationIn,
                        encoding: QuantEncoding::Bf16,
                        layout: MemLayout::ColMajor,
                        read_only: false,
                    },
                    KernelArgSpec {
                        name: "kv".to_owned(),
                        role: ArgRole::State,
                        encoding: QuantEncoding::F16,
                        layout: MemLayout::PagedKv,
                        read_only: true,
                    },
                    KernelArgSpec {
                        name: "w".to_owned(),
                        role: ArgRole::ReadOnlyWeight,
                        encoding: QuantEncoding::Int4G64,
                        layout: MemLayout::PairedMma,
                        read_only: true,
                    },
                    KernelArgSpec {
                        name: "out".to_owned(),
                        role: ArgRole::Output,
                        encoding: QuantEncoding::F32,
                        layout: MemLayout::RowMajor,
                        read_only: false,
                    },
                ],
                scalar_params: vec![
                    ("int".to_owned(), "M".to_owned()),
                    ("unsigned int".to_owned(), "flags".to_owned()),
                ],
                grid_expr: [64, 2, 1],
                smem_bytes: 2048,
                targets,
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
                occupancy: OccupancyContract::default(),
            },
            epilogue: Vec::new(),
            description: "Tests raw string delimiter auto-depth and custom modifiers".to_owned(),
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
}
