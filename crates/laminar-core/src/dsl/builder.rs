//! Ergonomic fluent Rust builder and declarative macro API for authoring and generating
//! canonical `.lam` [`KernelProgram`] definitions programmatically.
//!
//! Bridges hand-authored `.lam` files and Rust tensor graphs by allowing engines and
//! model compilers to build single kernels, parameterized kernel families (shape/dtype sweeps),
//! and inline multi-backend custom kernels directly in strongly-typed Rust, then export them
//! as canonically formatted `.lam` source that round-trips cleanly through `laminar check`,
//! `laminar auto-schedule`, `laminar autotune`, and `laminar emit`.

use std::{collections::BTreeMap, fs, path::Path};

use anyhow::Context as _;

use crate::{
    dsl::{
        ArgRole, ContractSpec, CustomKernelOp, EpilogueOp, InlineTarget, KernelArgSpec, KernelBody,
        KernelProgram, LoadPolicy, MemLayout, MmaInst, OccupancyContract, PdlPolicy, PdlTrigger,
        QuantEncoding, ReduceScope, TargetArch, TileSchedule, TuneConstraint, TuneExpr, TuneParam,
        TuneSpace, TuneValue,
    },
    lang::{format_lam, format_lam_file},
};

fn base_schedule(block_threads: u32) -> TileSchedule {
    TileSchedule {
        block_threads,
        rows_per_warp: 1,
        tile_m: 1,
        tile_n: 1,
        tile_k: 32,
        split_k: 1,
        vec_bytes: 16,
        unroll: 4,
        load_policy: LoadPolicy::CachedCa,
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
    }
}

/// Fluent Rust builder for a single [`KernelProgram`].
#[derive(Clone, Debug)]
pub struct KernelBuilder {
    program: KernelProgram,
}

impl KernelBuilder {
    /// Starts a builder from an existing [`KernelProgram`].
    #[must_use]
    pub const fn from_program(program: KernelProgram) -> Self {
        Self { program }
    }

    /// Starts a first-class inline [`super::scalar_ir::ScalarKernelSpec`] kernel with a smart default schedule.
    #[must_use]
    pub fn scalar_kernel(
        name: impl Into<String>,
        spec: super::scalar_ir::ScalarKernelSpec,
    ) -> Self {
        let schedule = spec.default_schedule(PdlPolicy::disabled(), OccupancyContract::default());
        Self {
            program: KernelProgram {
                name: name.into(),
                description: String::new(),
                entry_symbol: None,
                body: KernelBody::ScalarKernel(spec),
                schedule,
                epilogue: Vec::new(),
                tune_space: None,
            },
        }
    }

    /// Starts a composable [`ContractSpec`] contraction kernel with a smart default schedule.
    #[must_use]
    pub fn contract(name: impl Into<String>, spec: ContractSpec) -> Self {
        let schedule = spec.default_schedule(PdlPolicy::disabled(), OccupancyContract::default());
        Self {
            program: KernelProgram {
                name: name.into(),
                description: String::new(),
                entry_symbol: None,
                body: KernelBody::Contract(spec),
                schedule,
                epilogue: Vec::new(),
                tune_space: None,
            },
        }
    }

    /// Starts a composable [`crate::dsl::TiledGemmSpec`] tiled GEMM kernel with a smart default schedule.
    #[must_use]
    pub fn tiled_gemm_desc(name: impl Into<String>, spec: crate::dsl::TiledGemmSpec) -> Self {
        let schedule = spec.default_schedule();
        Self {
            program: KernelProgram {
                name: name.into(),
                description: String::new(),
                entry_symbol: None,
                body: KernelBody::TiledGemmDesc(spec),
                schedule,
                epilogue: Vec::new(),
                tune_space: None,
            },
        }
    }

    /// Starts a composable [`crate::dsl::ScanSpec`] scan / causal-conv1d kernel with a smart default schedule.
    #[must_use]
    pub fn scan(name: impl Into<String>, spec: crate::dsl::ScanSpec) -> Self {
        let schedule = spec.default_schedule();
        Self {
            program: KernelProgram {
                name: name.into(),
                description: String::new(),
                entry_symbol: None,
                body: KernelBody::Scan(spec),
                schedule,
                epilogue: Vec::new(),
                tune_space: None,
            },
        }
    }

    /// Starts a composable [`crate::dsl::AttentionSpec`] attention kernel with a smart default schedule.
    #[must_use]
    pub fn attention_desc(name: impl Into<String>, spec: crate::dsl::AttentionSpec) -> Self {
        let schedule = spec.default_schedule();
        Self {
            program: KernelProgram {
                name: name.into(),
                description: String::new(),
                entry_symbol: None,
                body: KernelBody::AttentionDesc(spec),
                schedule,
                epilogue: Vec::new(),
                tune_space: None,
            },
        }
    }

    /// Starts a composable [`crate::dsl::DflashSpec`] DFlash-2 kernel with a smart default schedule.
    #[must_use]
    pub fn dflash_desc(name: impl Into<String>, spec: crate::dsl::DflashSpec) -> Self {
        let schedule = spec.default_schedule();
        Self {
            program: KernelProgram {
                name: name.into(),
                description: String::new(),
                entry_symbol: None,
                body: KernelBody::DflashDesc(spec),
                schedule,
                epilogue: Vec::new(),
                tune_space: None,
            },
        }
    }

    /// Starts a composable [`crate::dsl::UtilitySpec`] utility/quantization kernel with a smart default schedule.
    #[must_use]
    pub fn utility_desc(name: impl Into<String>, spec: crate::dsl::UtilitySpec) -> Self {
        let schedule = spec.default_schedule();
        Self {
            program: KernelProgram {
                name: name.into(),
                description: String::new(),
                entry_symbol: None,
                body: KernelBody::UtilityDesc(spec),
                schedule,
                epilogue: Vec::new(),
                tune_space: None,
            },
        }
    }

    /// Starts a composable [`crate::dsl::MoeSpec`] Mixture-of-Experts kernel with a smart default schedule.
    #[must_use]
    pub fn moe_desc(name: impl Into<String>, spec: crate::dsl::MoeSpec) -> Self {
        let schedule = spec.default_schedule();
        Self {
            program: KernelProgram {
                name: name.into(),
                description: String::new(),
                entry_symbol: None,
                body: KernelBody::MoeDesc(spec),
                schedule,
                epilogue: Vec::new(),
                tune_space: None,
            },
        }
    }

    /// Starts a quantized decode GEMV kernel (`y = W @ x`, `[m, k]`) backed by [`ContractSpec`].
    #[must_use]
    pub fn quant_gemv(
        name: impl Into<String>,
        m: usize,
        k: usize,
        weight_enc: QuantEncoding,
    ) -> Self {
        let mut schedule = base_schedule(128);
        schedule.rows_per_warp = 4;
        schedule.stages = 2;
        schedule.preload_stages = 1;
        schedule.load_policy = LoadPolicy::EvictFirstL2;
        Self {
            program: KernelProgram {
                name: name.into(),
                description: String::new(),
                entry_symbol: None,
                body: KernelBody::Contract(crate::dsl::ContractSpec {
                    geometry: crate::dsl::ContractGeometry::DenseGemv { m, k },
                    weight_enc,
                    act_enc: QuantEncoding::Bf16,
                    out_enc: QuantEncoding::Bf16,
                    round_expert: None,
                    extra_params: Vec::new(),
                    epilogue: None,
                }),
                schedule,
                epilogue: Vec::new(),
                tune_space: None,
            },
        }
    }

    /// Starts a tiled prefill / verify / training GEMM kernel (`C = A @ B^T`, `[m, n, k]`)
    /// backed by [`TiledGemmSpec`].
    #[must_use]
    pub fn tiled_gemm(
        name: impl Into<String>,
        m: usize,
        n: usize,
        k: usize,
        weight_enc: QuantEncoding,
    ) -> Self {
        let mut schedule = base_schedule(256);
        schedule.tile_m = 64;
        schedule.tile_n = 128;
        schedule.tile_k = 32;
        schedule.stages = 2;
        schedule.preload_stages = 1;
        schedule.load_policy = LoadPolicy::CpAsync;
        schedule.mma = match weight_enc {
            QuantEncoding::Int8 => MmaInst::CudaM16n8k32Int8,
            QuantEncoding::Fp8E4m3 => MmaInst::CudaM16n8k32Fp8F16Accum,
            QuantEncoding::F16 => MmaInst::CudaM16n8k16F16Accum,
            _ => MmaInst::CudaM16n8k16Bf16,
        };
        let act_enc = match weight_enc {
            QuantEncoding::Int8 => QuantEncoding::Int8,
            QuantEncoding::Fp8E4m3 => QuantEncoding::Fp8E4m3,
            QuantEncoding::F16 => QuantEncoding::F16,
            _ => QuantEncoding::Bf16,
        };
        Self {
            program: KernelProgram {
                name: name.into(),
                description: String::new(),
                entry_symbol: None,
                body: KernelBody::TiledGemmDesc(crate::dsl::TiledGemmSpec {
                    m,
                    n,
                    k,
                    bm: 64,
                    bn: 128,
                    bk: 32,
                    weight_enc,
                    act_enc,
                    out_enc: QuantEncoding::Bf16,
                    stages: 2,
                    swizzle: crate::dsl::TiledGemmSwizzle::None,
                    output_fusion: crate::dsl::OutputFusion::Single,
                    trans_a: false,
                    trans_b: true,
                    accumulate: false,
                    interleaved_scales: false,
                    scalar_outer_scale: false,
                    u32_dims: false,
                    strided_io: false,
                    extra_params: Vec::new(),
                    epilogue: None,
                }),
                schedule,
                epilogue: Vec::new(),
                tune_space: None,
            },
        }
    }

    /// Starts a fused dual-projection SwiGLU decode kernel (`silu(x @ W_g^T) * (x @ W_u^T)`)
    /// backed by [`ContractSpec`].
    #[must_use]
    pub fn swiglu_fused(
        name: impl Into<String>,
        hidden: usize,
        intermediate: usize,
        weight_enc: QuantEncoding,
    ) -> Self {
        let mut schedule = base_schedule(128);
        schedule.rows_per_warp = 2;
        schedule.stages = 2;
        schedule.preload_stages = 1;
        schedule.load_policy = LoadPolicy::EvictFirstL2;
        Self {
            program: KernelProgram {
                name: name.into(),
                description: String::new(),
                entry_symbol: None,
                body: KernelBody::Contract(crate::dsl::ContractSpec {
                    geometry: crate::dsl::ContractGeometry::GroupedMoeGateUp {
                        hidden,
                        intermediate,
                        top_k: 1,
                    },
                    weight_enc,
                    act_enc: QuantEncoding::Bf16,
                    out_enc: QuantEncoding::Bf16,
                    round_expert: None,
                    extra_params: Vec::new(),
                    epilogue: None,
                }),
                schedule,
                epilogue: Vec::new(),
                tune_space: None,
            },
        }
    }

    /// Starts an RMSNorm kernel (`hidden`, `eps`) backed by a portable [`ScalarKernelSpec`].
    #[must_use]
    pub fn rms_norm(name: impl Into<String>, hidden: usize, _eps: f32) -> Self {
        let mut schedule = base_schedule(256);
        schedule.reduce_scope = ReduceScope::Block;
        schedule.tile_n = u32::try_from(hidden).unwrap_or(2048);
        schedule.tile_k = u32::try_from(hidden).unwrap_or(2048);
        Self {
            program: KernelProgram {
                name: name.into(),
                description: String::new(),
                entry_symbol: None,
                body: KernelBody::ScalarKernel(crate::dsl::ScalarKernelSpec::rms_norm(
                    false,
                    false,
                    QuantEncoding::Bf16,
                    QuantEncoding::Bf16,
                )),
                schedule,
                epilogue: Vec::new(),
                tune_space: None,
            },
        }
    }

    /// Starts a GQA/MQA split-KV decode attention kernel backed by [`AttentionSpec`].
    #[must_use]
    pub fn attention_decode(
        name: impl Into<String>,
        head_dim: usize,
        num_q_heads: usize,
        num_kv_heads: usize,
        kv_enc: QuantEncoding,
    ) -> Self {
        let mut schedule = base_schedule(128);
        schedule.reduce_scope = ReduceScope::Block;
        Self {
            program: KernelProgram {
                name: name.into(),
                description: String::new(),
                entry_symbol: None,
                body: KernelBody::AttentionDesc(crate::dsl::AttentionSpec {
                    op: crate::dsl::AttentionOp::GqaSplitk,
                    kv_enc,
                    pos_enc: crate::dsl::PosEncKind::None,
                    mask: crate::dsl::AttentionMaskKind::Causal,
                    qk_norm: crate::dsl::QkNormKind::None,
                    output_gate: crate::dsl::OutputGateKind::None,
                    batch_mode: crate::dsl::AttentionBatchMode::SingleSlot,
                    head_dim,
                    num_q_heads,
                    num_kv_heads,
                    num_splits: 16,
                    params: Vec::new(),
                }),
                schedule,
                epilogue: Vec::new(),
                tune_space: None,
            },
        }
    }

    /// Starts a custom inline-intrinsic kernel (multi-backend CUDA / Metal / Vulkan / CPU).
    #[must_use]
    pub fn custom(name: impl Into<String>, entry_symbol: impl Into<String>) -> Self {
        Self {
            program: KernelProgram {
                name: name.into(),
                description: String::new(),
                entry_symbol: None,
                body: KernelBody::Custom(CustomKernelOp {
                    op_name: entry_symbol.into(),
                    dim_params: Vec::new(),
                    args: Vec::new(),
                    scalar_params: Vec::new(),
                    param_order: Vec::new(),
                    grid_expr: [1, 1, 1],
                    grid_sym: None,
                    smem_bytes: 0,
                    targets: BTreeMap::new(),
                    uses_preludes: Vec::new(),
                    preludes: BTreeMap::new(),
                    fallback_op: None,
                    doc: String::new(),
                }),
                schedule: base_schedule(256),
                epilogue: Vec::new(),
                tune_space: None,
            },
        }
    }

    /// Attaches a human-readable `#[doc(...)]` description.
    #[must_use]
    pub fn doc(mut self, description: impl Into<String>) -> Self {
        self.program.description = description.into();
        self
    }

    /// Sets the input activation encoding (for `Contract` and `TiledGemmDesc`).
    #[must_use]
    pub fn act(mut self, enc: QuantEncoding) -> Self {
        match &mut self.program.body {
            KernelBody::Contract(c) => c.act_enc = enc,
            KernelBody::TiledGemmDesc(g) => g.act_enc = enc,
            _ => {}
        }
        self
    }

    /// Sets the output tensor encoding (for `Contract` and `TiledGemmDesc`).
    #[must_use]
    pub fn out(mut self, enc: QuantEncoding) -> Self {
        match &mut self.program.body {
            KernelBody::Contract(c) => c.out_enc = enc,
            KernelBody::TiledGemmDesc(g) => g.out_enc = enc,
            _ => {}
        }
        self
    }

    /// Enables grouped MoE top-k expert execution (for `Contract` MoE geometries).
    #[must_use]
    pub fn grouped_experts(mut self, top_k: usize) -> Self {
        if let KernelBody::Contract(c) = &mut self.program.body {
            match &mut c.geometry {
                crate::dsl::ContractGeometry::GroupedMoeGateUp { top_k: k, .. }
                | crate::dsl::ContractGeometry::GroupedMoeDownCombine { top_k: k, .. } => {
                    *k = top_k;
                }
                crate::dsl::ContractGeometry::DenseGemv { m, k } => {
                    c.geometry = crate::dsl::ContractGeometry::GroupedMoeDownCombine {
                        hidden: *m,
                        intermediate: *k,
                        top_k,
                    };
                }
                _ => {}
            }
        }
        self
    }

    /// Sets `(1 + weight)` offset and fused residual add options on an RMSNorm [`ScalarKernel`](KernelBody::ScalarKernel).
    #[must_use]
    pub fn rms_options(mut self, one_plus_weight: bool, residual_add: bool) -> Self {
        if matches!(self.program.body, KernelBody::ScalarKernel(_)) {
            self.program.body = KernelBody::ScalarKernel(crate::dsl::ScalarKernelSpec::rms_norm(
                one_plus_weight,
                residual_add,
                QuantEncoding::Bf16,
                QuantEncoding::Bf16,
            ));
        }
        self
    }

    /// Configures `AttentionDesc` split-KV, sliding window, and output gate.
    #[must_use]
    pub fn attention_options(
        mut self,
        split_kv: usize,
        sliding_window: Option<usize>,
        _gqa_group_shared: bool,
        output_gate: bool,
        _logit_softcap: Option<f32>,
    ) -> Self {
        if let KernelBody::AttentionDesc(a) = &mut self.program.body {
            a.num_splits = split_kv.max(1);
            if sliding_window.is_some() {
                a.mask = crate::dsl::AttentionMaskKind::SlidingWindow;
            }
            if output_gate {
                a.output_gate = crate::dsl::OutputGateKind::SigmoidGate;
            }
        }
        self
    }

    /// Appends a typed pointer argument to a `Custom` kernel.
    #[must_use]
    pub fn arg(
        mut self,
        name: impl Into<String>,
        role: ArgRole,
        encoding: QuantEncoding,
        read_only: bool,
    ) -> Self {
        if let KernelBody::Custom(custom) = &mut self.program.body {
            custom.args.push(KernelArgSpec {
                name: name.into(),
                role,
                encoding,
                layout: MemLayout::RowMajor,
                read_only,
                shape: None,
            });
            custom.param_order.push(true);
        }
        self
    }

    /// Appends a scalar parameter `(type_name, param_name)` to a `Custom` kernel (e.g. `("int", "rows")`).
    #[must_use]
    pub fn scalar_param(mut self, ty: impl Into<String>, name: impl Into<String>) -> Self {
        if let KernelBody::Custom(custom) = &mut self.program.body {
            custom.scalar_params.push((ty.into(), name.into()));
            custom.param_order.push(false);
        }
        self
    }

    /// Sets the static launch grid and shared memory bytes on a `Custom` kernel.
    #[must_use]
    pub fn custom_launch(mut self, grid: [u32; 3], smem_bytes: usize) -> Self {
        if let KernelBody::Custom(custom) = &mut self.program.body {
            custom.grid_expr = grid;
            custom.smem_bytes = smem_bytes;
        }
        self
    }

    /// Attaches a CUDA PTX inline implementation to a `Custom` kernel.
    #[must_use]
    pub fn cuda_inline(
        mut self,
        min_sm: u32,
        helper_code: impl Into<String>,
        body_code: impl Into<String>,
        uses_pdl: bool,
    ) -> Self {
        if let KernelBody::Custom(custom) = &mut self.program.body {
            custom.targets.insert(
                "cuda".to_owned(),
                InlineTarget::CudaPtx {
                    min_sm,
                    includes: Vec::new(),
                    helper_code: helper_code.into(),
                    body_code: body_code.into(),
                    uses_pdl,
                    pdl_mode: None,
                    source_loc: super::SourceLoc::default(),
                },
            );
        }
        self
    }

    /// Attaches an arbitrary [`InlineTarget`] keyed by backend family or exact arch name.
    #[must_use]
    pub fn inline_target(mut self, key: impl Into<String>, target: InlineTarget) -> Self {
        if let KernelBody::Custom(custom) = &mut self.program.body {
            custom.targets.insert(key.into(), target);
        }
        self
    }

    /// Sets threads per block / threadgroup.
    #[must_use]
    pub const fn threads(mut self, block_threads: u32) -> Self {
        self.program.schedule.block_threads = block_threads;
        self
    }

    /// Sets output rows processed per warp (for GEMV / SwiGLU).
    #[must_use]
    pub const fn rows_per_warp(mut self, rows: u32) -> Self {
        self.program.schedule.rows_per_warp = rows;
        self
    }

    /// Sets `(tile_m, tile_n, tile_k)` for tiled GEMM / attention schedules.
    #[must_use]
    pub const fn tiles(mut self, tile_m: u32, tile_n: u32, tile_k: u32) -> Self {
        self.program.schedule.tile_m = tile_m;
        self.program.schedule.tile_n = tile_n;
        self.program.schedule.tile_k = tile_k;
        self
    }

    /// Sets Split-K parallelism factor.
    #[must_use]
    pub const fn split_k(mut self, split_k: u32) -> Self {
        self.program.schedule.split_k = split_k;
        self
    }

    /// Sets vector load width in bytes (`4`, `8`, or `16`).
    #[must_use]
    pub const fn vec_bytes(mut self, vec_bytes: u32) -> Self {
        self.program.schedule.vec_bytes = vec_bytes;
        self
    }

    /// Sets inner loop unroll factor.
    #[must_use]
    pub const fn unroll(mut self, unroll: u32) -> Self {
        self.program.schedule.unroll = unroll;
        self
    }

    /// Sets software pipeline `stages` and `preload_stages`.
    #[must_use]
    pub const fn pipeline(mut self, stages: u32, preload_stages: u32) -> Self {
        self.program.schedule.stages = stages;
        self.program.schedule.preload_stages = preload_stages;
        self
    }

    /// Sets global load cache / async copy policy.
    #[must_use]
    pub const fn load_policy(mut self, policy: LoadPolicy) -> Self {
        self.program.schedule.load_policy = policy;
        self
    }

    /// Sets Tensor Core / simdgroup MMA instruction.
    #[must_use]
    pub const fn mma(mut self, mma: MmaInst) -> Self {
        self.program.schedule.mma = mma;
        self
    }

    /// Enables Programmatic Dependent Launch (PDL) with the specified trigger placement.
    #[must_use]
    pub const fn pdl(mut self, trigger: PdlTrigger) -> Self {
        self.program.schedule.pdl = PdlPolicy {
            enabled: true,
            wait_after_preload: true,
            trigger,
        };
        self
    }

    /// Disables Programmatic Dependent Launch (PDL).
    #[must_use]
    pub const fn no_pdl(mut self) -> Self {
        self.program.schedule.pdl = PdlPolicy::disabled();
        self
    }

    /// Sets occupancy and spill-free compilation contract (`max_registers = 0` means unconstrained).
    #[must_use]
    pub const fn occupancy(
        mut self,
        min_blocks_per_sm: u32,
        max_registers: u32,
        max_spills: u32,
    ) -> Self {
        self.program.schedule.occupancy = OccupancyContract {
            min_blocks_per_sm,
            max_registers: if max_registers == 0 {
                None
            } else {
                Some(max_registers)
            },
            max_spills,
            max_dynamic_smem: self.program.schedule.occupancy.max_dynamic_smem,
            smem_carveout: self.program.schedule.occupancy.smem_carveout,
        };
        self
    }

    /// Sets the preferred CUDA shared-memory carveout (`0..=100`, e.g. `100` for 100 KiB SMEM).
    #[must_use]
    pub const fn smem_carveout(mut self, pct: u32) -> Self {
        self.program.schedule.occupancy.smem_carveout = Some(pct);
        self
    }

    /// Sets weight staging mode (`Smem` vs zero-SMEM `RegisterDirect`).
    #[must_use]
    pub const fn staging(mut self, mode: crate::dsl::StagingMode) -> Self {
        self.program.schedule.staging = mode;
        self
    }

    /// Sets the cross-warp K-reduction tree order (`Default` vs 0-ULP `RowInvariantTree`).
    #[must_use]
    pub const fn k_reduce(mut self, order: crate::dsl::KReductionOrder) -> Self {
        self.program.schedule.k_reduce = order;
        self
    }

    /// Sets the 2D L2-cache CTA rasterization swizzle (`RowGroup` / `ColGroup`).
    #[must_use]
    pub const fn l2_swizzle(mut self, swizzle: crate::dsl::L2Swizzle) -> Self {
        self.program.schedule.l2_swizzle = swizzle;
        self
    }

    /// Sets producer/consumer warp specialization for TMA / async TC GEMMs.
    #[must_use]
    pub const fn warp_spec(mut self, spec: crate::dsl::WarpSpecialize) -> Self {
        self.program.schedule.warp_spec = spec;
        self
    }

    /// Appends a composable [`EpilogueOp`] to the kernel epilogue chain.
    #[must_use]
    pub fn epilogue(mut self, op: EpilogueOp) -> Self {
        self.program.epilogue.push(op);
        self
    }

    /// Adds a discrete integer parameter to the kernel's `tune { ... }` space.
    #[must_use]
    pub fn tune_int(
        mut self,
        name: impl Into<String>,
        values: impl IntoIterator<Item = i64>,
    ) -> Self {
        let space = self
            .program
            .tune_space
            .get_or_insert_with(TuneSpace::default);
        space.params.push(TuneParam {
            name: name.into(),
            values: values.into_iter().map(TuneValue::Int).collect(),
            default: None,
        });
        self
    }

    /// Adds a discrete boolean parameter to the kernel's `tune { ... }` space.
    #[must_use]
    pub fn tune_bool(
        mut self,
        name: impl Into<String>,
        values: impl IntoIterator<Item = bool>,
    ) -> Self {
        let space = self
            .program
            .tune_space
            .get_or_insert_with(TuneSpace::default);
        space.params.push(TuneParam {
            name: name.into(),
            values: values.into_iter().map(TuneValue::Bool).collect(),
            default: None,
        });
        self
    }

    /// Adds a discrete symbolic identifier parameter (e.g. `load_policy`) to `tune { ... }`.
    #[must_use]
    pub fn tune_ident<S: Into<String>>(
        mut self,
        name: impl Into<String>,
        values: impl IntoIterator<Item = S>,
    ) -> Self {
        let space = self
            .program
            .tune_space
            .get_or_insert_with(TuneSpace::default);
        space.params.push(TuneParam {
            name: name.into(),
            values: values
                .into_iter()
                .map(|s| TuneValue::Ident(s.into()))
                .collect(),
            default: None,
        });
        self
    }

    /// Appends a typed [`TuneExpr`] constraint (`where <expr>;`) to `tune { ... }`.
    #[must_use]
    pub fn tune_where_expr(mut self, expr: TuneExpr) -> Self {
        let space = self
            .program
            .tune_space
            .get_or_insert_with(TuneSpace::default);
        space.constraints.push(TuneConstraint { expr });
        self
    }

    /// Adapts the built schedule for `arch` (clamping SMEM, PDL, TMA, and MMA automatically).
    #[must_use]
    pub fn adapt_for(mut self, arch: TargetArch) -> Self {
        self.program = self.program.adapted_for(arch);
        self
    }

    /// Consumes the builder and returns the constructed [`KernelProgram`].
    #[must_use]
    pub fn build(self) -> KernelProgram {
        self.program
    }

    /// Consumes the builder and formats the kernel as canonical `.lam` source.
    #[must_use]
    pub fn to_lam(self) -> String {
        format_lam(&self.program)
    }
}

/// Programmatic multi-kernel `.lam` module generator supporting parameterized kernel families.
#[derive(Clone, Debug, Default)]
pub struct LamModuleBuilder {
    programs: Vec<KernelProgram>,
}

impl LamModuleBuilder {
    /// Creates an empty `.lam` module builder.
    #[must_use]
    pub fn new() -> Self {
        Self {
            programs: Vec::new(),
        }
    }

    /// Adds a [`KernelProgram`] to this module.
    #[must_use]
    pub fn kernel(mut self, program: KernelProgram) -> Self {
        self.programs.push(program);
        self
    }

    /// Adds a [`KernelBuilder`] to this module.
    #[must_use]
    pub fn with(mut self, builder: KernelBuilder) -> Self {
        self.programs.push(builder.build());
        self
    }

    /// Generates a parameterized family of kernels from any iterator of shapes, dtypes, or configs.
    #[must_use]
    pub fn family<T, I, F>(mut self, items: I, mut make: F) -> Self
    where
        I: IntoIterator<Item = T>,
        F: FnMut(T) -> KernelBuilder,
    {
        for item in items {
            self.programs.push(make(item).build());
        }
        self
    }

    /// Returns all accumulated [`KernelProgram`]s.
    #[must_use]
    pub fn build_programs(self) -> Vec<KernelProgram> {
        self.programs
    }

    /// Renders all kernels in this module as canonically formatted `.lam` source.
    #[must_use]
    pub fn to_lam(&self) -> String {
        format_lam_file(&self.programs)
    }

    /// Writes the canonically formatted `.lam` module to `path`.
    pub fn write_to(&self, path: impl AsRef<Path>) -> anyhow::Result<()> {
        let path = path.as_ref();
        if let Some(parent) = path.parent()
            && !parent.as_os_str().is_empty()
        {
            fs::create_dir_all(parent)
                .with_context(|| format!("creating parent directory for {}", path.display()))?;
        }
        fs::write(path, self.to_lam())
            .with_context(|| format!("writing generated .lam module to {}", path.display()))
    }
}

/// Declarative macro for constructing a [`KernelProgram`] in Rust with parameterized expressions.
///
/// # Examples
/// ```
/// use laminar_core::{dsl::QuantEncoding, lam_kernel};
///
/// let k = lam_kernel!(
///     quant_gemv "qwen4_o_proj", (m = 2048, k = 4096, weight = QuantEncoding::Nvfp4),
///     threads = 128,
///     rows_per_warp = 4,
///     tune {
///         rows_per_warp in [2, 4, 8],
///         min_blocks in [2, 4, 6],
///     }
/// );
/// assert_eq!(k.name, "qwen4_o_proj");
/// ```
#[macro_export]
macro_rules! lam_kernel {
    (
        quant_gemv $name:expr, (m = $m:expr, k = $k:expr, weight = $w:expr $(, grouped = $ge:expr)?)
        $(, $( $rest:tt )* )?
    ) => {{
        let mut _b = $crate::dsl::KernelBuilder::quant_gemv($name, $m, $k, $w);
        $( _b = _b.grouped_experts($ge); )?
        $crate::__lam_kernel_apply!(_b; $( $( $rest )* )?);
        _b.build()
    }};
    (
        tiled_gemm $name:expr, (m = $m:expr, n = $n:expr, k = $k:expr, weight = $w:expr)
        $(, $( $rest:tt )* )?
    ) => {{
        let mut _b = $crate::dsl::KernelBuilder::tiled_gemm($name, $m, $n, $k, $w);
        $crate::__lam_kernel_apply!(_b; $( $( $rest )* )?);
        _b.build()
    }};
    (
        swiglu $name:expr, (hidden = $h:expr, intermediate = $i:expr, weight = $w:expr $(, grouped = $ge:expr)?)
        $(, $( $rest:tt )* )?
    ) => {{
        let mut _b = $crate::dsl::KernelBuilder::swiglu_fused($name, $h, $i, $w);
        $( _b = _b.grouped_experts($ge); )?
        $crate::__lam_kernel_apply!(_b; $( $( $rest )* )?);
        _b.build()
    }};
    (
        rms_norm $name:expr, (hidden = $h:expr, eps = $eps:expr)
        $(, $( $rest:tt )* )?
    ) => {{
        let mut _b = $crate::dsl::KernelBuilder::rms_norm($name, $h, $eps);
        $crate::__lam_kernel_apply!(_b; $( $( $rest )* )?);
        _b.build()
    }};
}

#[doc(hidden)]
#[macro_export]
macro_rules! __lam_kernel_apply {
    ($b:ident;) => {};
    ($b:ident; doc = $doc:expr $(, $( $rest:tt )*)?) => {
        $b = $b.doc($doc);
        $crate::__lam_kernel_apply!($b; $( $( $rest )* )?);
    };
    ($b:ident; act = $enc:expr $(, $( $rest:tt )*)?) => {
        $b = $b.act($enc);
        $crate::__lam_kernel_apply!($b; $( $( $rest )* )?);
    };
    ($b:ident; out = $enc:expr $(, $( $rest:tt )*)?) => {
        $b = $b.out($enc);
        $crate::__lam_kernel_apply!($b; $( $( $rest )* )?);
    };
    ($b:ident; threads = $t:expr $(, $( $rest:tt )*)?) => {
        $b = $b.threads($t);
        $crate::__lam_kernel_apply!($b; $( $( $rest )* )?);
    };
    ($b:ident; rows_per_warp = $r:expr $(, $( $rest:tt )*)?) => {
        $b = $b.rows_per_warp($r);
        $crate::__lam_kernel_apply!($b; $( $( $rest )* )?);
    };
    ($b:ident; tiles = ($tm:expr, $tn:expr, $tk:expr) $(, $( $rest:tt )*)?) => {
        $b = $b.tiles($tm, $tn, $tk);
        $crate::__lam_kernel_apply!($b; $( $( $rest )* )?);
    };
    ($b:ident; split_k = $sk:expr $(, $( $rest:tt )*)?) => {
        $b = $b.split_k($sk);
        $crate::__lam_kernel_apply!($b; $( $( $rest )* )?);
    };
    ($b:ident; vec_bytes = $vb:expr $(, $( $rest:tt )*)?) => {
        $b = $b.vec_bytes($vb);
        $crate::__lam_kernel_apply!($b; $( $( $rest )* )?);
    };
    ($b:ident; unroll = $u:expr $(, $( $rest:tt )*)?) => {
        $b = $b.unroll($u);
        $crate::__lam_kernel_apply!($b; $( $( $rest )* )?);
    };
    ($b:ident; pipeline = ($st:expr, $pre:expr) $(, $( $rest:tt )*)?) => {
        $b = $b.pipeline($st, $pre);
        $crate::__lam_kernel_apply!($b; $( $( $rest )* )?);
    };
    ($b:ident; load_policy = $lp:expr $(, $( $rest:tt )*)?) => {
        $b = $b.load_policy($lp);
        $crate::__lam_kernel_apply!($b; $( $( $rest )* )?);
    };
    ($b:ident; mma = $mma:expr $(, $( $rest:tt )*)?) => {
        $b = $b.mma($mma);
        $crate::__lam_kernel_apply!($b; $( $( $rest )* )?);
    };
    ($b:ident; pdl = $trig:expr $(, $( $rest:tt )*)?) => {
        $b = $b.pdl($trig);
        $crate::__lam_kernel_apply!($b; $( $( $rest )* )?);
    };
    ($b:ident; no_pdl $(, $( $rest:tt )*)?) => {
        $b = $b.no_pdl();
        $crate::__lam_kernel_apply!($b; $( $( $rest )* )?);
    };
    ($b:ident; occupancy = ($mb:expr, $mr:expr, $ms:expr) $(, $( $rest:tt )*)?) => {
        $b = $b.occupancy($mb, $mr, $ms);
        $crate::__lam_kernel_apply!($b; $( $( $rest )* )?);
    };
    ($b:ident; epilogue = $ep:expr $(, $( $rest:tt )*)?) => {
        $b = $b.epilogue($ep);
        $crate::__lam_kernel_apply!($b; $( $( $rest )* )?);
    };
    ($b:ident; tune { $( $p:ident in [ $( $v:expr ),+ $(,)? ] ),* $(,)? } $(, $( $rest:tt )*)?) => {
        $(
            $b = $b.tune_int(stringify!($p), [ $( $v ),+ ]);
        )*
        $crate::__lam_kernel_apply!($b; $( $( $rest )* )?);
    };
}

/// Declarative macro building a canonical `.lam` [`LamModuleBuilder`] from one or more
/// [`KernelProgram`] expressions.
#[macro_export]
macro_rules! lam_module {
    ( $( $prog:expr ),+ $(,)? ) => {{
        let mut _m = $crate::dsl::LamModuleBuilder::new();
        $( _m = _m.kernel($prog); )+
        _m
    }};
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{TargetSpec, lang::parse_lam};

    #[test]
    fn builder_and_macros_round_trip_through_canonical_lam() {
        let gemv = lam_kernel!(
            quant_gemv "bench_q4_gemv", (m = 4096, k = 2048, weight = QuantEncoding::Nvfp4),
            doc = "Programmatic NVFP4 decode GEMV",
            threads = 128,
            rows_per_warp = 4,
            no_pdl,
            occupancy = (2, 64, 0),
            tune {
                rows_per_warp in [2, 4, 8],
                min_blocks in [2, 4, 6],
            }
        );

        let prefill_gemm = lam_kernel!(
            tiled_gemm "bench_int8_gemm", (m = 512, n = 4096, k = 2048, weight = QuantEncoding::Int8),
            tiles = (64, 128, 32),
            pipeline = (2, 1),
            no_pdl,
            occupancy = (2, 96, 0),
            tune {
                tile_m in [64, 128],
                tile_n in [64, 128],
                stages in [2, 3],
            }
        );

        let module =
            lam_module![gemv, prefill_gemm].family([(2048, 512), (2304, 1152)], |(h, i)| {
                KernelBuilder::swiglu_fused(
                    format!("moe_swiglu_h{h}_i{i}"),
                    h,
                    i,
                    QuantEncoding::Nvfp4,
                )
                .grouped_experts(8)
                .no_pdl()
                .occupancy(2, 64, 0)
            });

        let lam_src = module.to_lam();
        let parsed = parse_lam(&lam_src).expect("generated .lam must parse cleanly");
        assert_eq!(parsed.len(), 4);
        assert_eq!(parsed[0].name, "bench_q4_gemv");
        assert_eq!(parsed[1].name, "bench_int8_gemm");
        assert_eq!(parsed[2].name, "moe_swiglu_h2048_i512");
        assert_eq!(parsed[3].name, "moe_swiglu_h2304_i1152");

        // Every generated kernel must emit valid sm_89 CUDA source cleanly.
        #[cfg(feature = "backend-cuda")]
        for prog in &parsed {
            let adapted = prog.adapted_for(TargetArch::CudaSm89);
            let emitted = adapted.emit(TargetArch::CudaSm89).expect("emit sm_89 CUDA");
            assert!(emitted.source.contains(&emitted.entry_symbol));
        }

        // Verify Tensor Graph -> canonical `.lam` export works end to end.
        #[cfg(feature = "graph")]
        {
            let g = crate::tensor::Graph::new("tiny_decoder");
            let x = g.input(
                "x",
                [crate::graph::Dim::BatchSeq, crate::graph::Dim::Const(512)],
                crate::graph::DType::Bf16,
            );
            let norm =
                crate::nn::RmsNorm::new(&g, "norm", 512, 1e-6, true, crate::graph::DType::Bf16);
            let mlp = crate::nn::SwiGluMlp::new(&g, "mlp", 512, 1024, crate::graph::DType::Nvfp4);
            let y = x.clone() + mlp.forward(&norm.forward(&x));
            g.output("out", &y);

            let rtx4090 = TargetSpec::from_preset("rtx4090").expect("rtx4090");
            let graph_lam = g.to_lam(&rtx4090).expect("export Graph to canonical .lam");
            let graph_progs = parse_lam(&graph_lam).expect("parse Graph-generated .lam");
            assert!(
                !graph_progs.is_empty(),
                "Graph::to_lam must emit at least one canonical kernel"
            );
        }
    }
}
