//! Kernel program specification and quantized tensor algebra for Laminar's Tile-Schedule DSL.
//!
//! A [`KernelProgram`] pairs an abstract [`KernelBody`] (quantized GEMV, tiled GEMM, fused
//! RMSNorm, SwiGLU, MoE combine, split-KV decode attention, recurrent Gated DeltaNet step, or
//! [`CustomKernelOp`]) with a hardware [`TileSchedule`] and composable [`EpilogueOp`] chain.
//! Programs are authored in Laminar's `.lam` language ([`crate::lang`]) and lower cleanly across
//! CUDA, Metal, Vulkan, and CPU SIMD.

use std::fmt;

use serde::{Deserialize, Serialize};

use crate::{
    dsl::{
        EmittedKernelSource,
        attention_ir::AttentionSpec,
        contract_ir::ContractSpec,
        epilogue::EpilogueOp,
        ext::CustomKernelOp,
        moe_ir::MoeSpec,
        scan_ir::ScanSpec,
        schedule::{TargetArch, TileSchedule},
        tiled_gemm_ir::TiledGemmSpec,
        tune::TuneSpace,
        utility_ir::UtilitySpec,
    },
    lang::types::DimExpr,
};

/// Element / block-quantized tensor encoding supported by Siphon's kernels.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum QuantEncoding {
    /// IEEE-754 64-bit floating point (`double`).
    F64,
    /// IEEE-754 32-bit floating point.
    F32,
    /// Brain floating point 16-bit (`bfloat16`).
    Bf16,
    /// IEEE-754 16-bit floating point (`half`).
    F16,
    /// OCP FP8 E4M3 without block scales.
    Fp8E4m3,
    /// Signed 8-bit integer (`int8_t`) for native INT8 Tensor Core (`m16n8k32`) and `dp4a` kernels.
    Int8,
    /// OCP MXFP8: FP8 E4M3 elements with one UE8M0 power-of-two scale per 32 elements.
    Mxfp8,
    /// NVIDIA NVFP4: E2M1 nibbles with one FP8 E4M3 scale per 16 elements and an F32 outer scale.
    Nvfp4,
    /// 4-bit symmetric/affine integer quantization with one FP16 scale per 32 elements.
    Int4G32,
    /// 4-bit affine integer quantization (`w = q * scale + bias`) with one FP16 scale/bias per 64 elements.
    Int4G64,
    /// Unsigned 8-bit integer / raw byte (`uint8_t`).
    U8,
    /// Unsigned 16-bit integer (`uint16_t`).
    U16,
    /// Signed 32-bit integer metadata/index element (`int32_t`).
    I32,
    /// Unsigned 32-bit integer metadata/packed-word element (`uint32_t`).
    U32,
    /// Signed 64-bit integer metadata/history element (`int64_t`).
    I64,
    /// Unsigned 64-bit integer pointer-table / device-address element (`uint64_t`).
    U64,
}

impl QuantEncoding {
    /// Nominal storage bits per logical element (excluding separate scale buffers).
    #[must_use]
    pub const fn payload_bits(self) -> usize {
        match self {
            Self::F64 | Self::I64 | Self::U64 => 64,
            Self::F32 | Self::I32 | Self::U32 => 32,
            Self::Bf16 | Self::F16 | Self::U16 => 16,
            Self::Fp8E4m3 | Self::Mxfp8 | Self::Int8 | Self::U8 => 8,
            Self::Nvfp4 | Self::Int4G32 | Self::Int4G64 => 4,
        }
    }

    /// Block scale group size in elements, if this encoding uses per-group scales.
    #[must_use]
    pub const fn group_size(self) -> Option<usize> {
        match self {
            Self::Int4G64 => Some(64),
            Self::Mxfp8 | Self::Int4G32 => Some(32),
            Self::Nvfp4 => Some(16),
            Self::F64
            | Self::F32
            | Self::Bf16
            | Self::F16
            | Self::Fp8E4m3
            | Self::Int8
            | Self::U8
            | Self::U16
            | Self::I32
            | Self::U32
            | Self::I64
            | Self::U64 => None,
        }
    }

    /// Returns `true` for 4-bit encodings packed two elements per byte.
    #[must_use]
    pub const fn is_sub_byte(self) -> bool {
        matches!(self, Self::Nvfp4 | Self::Int4G32 | Self::Int4G64)
    }

    /// Returns `true` for block-scaled encodings requiring a companion scale buffer.
    #[must_use]
    pub const fn has_block_scales(self) -> bool {
        self.group_size().is_some()
    }

    /// Returns `true` if this encoding carries a per-row/tensor F32 outer scale (`Nvfp4`).
    #[must_use]
    pub const fn has_outer_scale(self) -> bool {
        matches!(self, Self::Nvfp4)
    }

    /// Byte size of one contiguous payload row of `cols` elements.
    #[must_use]
    pub const fn payload_row_bytes(self, cols: usize) -> usize {
        (cols * self.payload_bits()).div_ceil(8)
    }

    /// Canonical CUDA C++ scalar/storage element type name.
    #[must_use]
    pub const fn cuda_storage_type(self) -> &'static str {
        match self {
            Self::F64 => "double",
            Self::F32 => "float",
            Self::Bf16 => "__nv_bfloat16",
            Self::F16 => "__half",
            Self::Fp8E4m3 | Self::Mxfp8 | Self::Nvfp4 | Self::Int4G32 | Self::U8 => "uint8_t",
            Self::Int8 => "int8_t",
            Self::U16 => "uint16_t",
            Self::Int4G64 | Self::U32 => "uint32_t",
            Self::I64 => "int64_t",
            Self::U64 => "uint64_t",
            Self::I32 => "int32_t",
        }
    }

    /// Canonical Metal Shading Language storage element type name.
    #[must_use]
    pub const fn metal_storage_type(self) -> &'static str {
        match self {
            Self::F64 | Self::F32 => "float",
            Self::Bf16 => "bfloat",
            Self::F16 => "half",
            Self::Fp8E4m3 | Self::Mxfp8 | Self::Nvfp4 | Self::Int4G32 | Self::U8 => "uchar",
            Self::Int8 => "char",
            Self::U16 => "ushort",
            Self::Int4G64 | Self::U32 => "uint",
            Self::I64 => "long",
            Self::U64 => "ulong",
            Self::I32 => "int",
        }
    }

    /// Canonical GLSL 4.60 buffer element type name.
    #[must_use]
    pub const fn glsl_storage_type(self) -> &'static str {
        match self {
            Self::F64 => "double",
            Self::F32 => "float",
            Self::F16 => "float16_t",
            Self::I32 => "int",
            Self::Bf16
            | Self::Fp8E4m3
            | Self::Int8
            | Self::U8
            | Self::Mxfp8
            | Self::Nvfp4
            | Self::Int4G32
            | Self::Int4G64
            | Self::U16
            | Self::U32 => "uint",
            Self::I64 => "int64_t",
            Self::U64 => "uint64_t",
        }
    }

    /// Canonical C++20 host SIMD element storage type name.
    #[must_use]
    pub const fn cpp_storage_type(self) -> &'static str {
        match self {
            Self::F64 => "double",
            Self::F32 => "float",
            Self::Bf16 | Self::F16 | Self::U16 => "uint16_t",
            Self::Fp8E4m3 | Self::Mxfp8 | Self::Nvfp4 | Self::Int4G32 | Self::U8 => "uint8_t",
            Self::Int8 => "int8_t",
            Self::Int4G64 | Self::U32 => "uint32_t",
            Self::I64 => "int64_t",
            Self::U64 => "uint64_t",
            Self::I32 => "int32_t",
        }
    }

    /// Converts this encoding into its unified [`crate::format::TensorFormat`].
    #[must_use]
    pub const fn to_tensor_format(self) -> crate::format::TensorFormat {
        crate::format::TensorFormat::from_quant_encoding(self)
    }

    /// Converts this encoding into its scalar payload [`crate::format::NumberFormat`].
    #[must_use]
    pub const fn to_number_format(self) -> crate::format::NumberFormat {
        crate::format::NumberFormat::from_quant_encoding(self)
    }

    /// Short lowercase identifier for tables and diagnostics.
    #[must_use]
    pub const fn short_name(self) -> &'static str {
        match self {
            Self::F64 => "f64",
            Self::F32 => "f32",
            Self::Bf16 => "bf16",
            Self::F16 => "f16",
            Self::Fp8E4m3 => "fp8_e4m3",
            Self::Int8 => "int8",
            Self::Mxfp8 => "mxfp8",
            Self::Nvfp4 => "nvfp4",
            Self::Int4G32 => "int4_g32",
            Self::Int4G64 => "int4_g64",
            Self::U8 => "u8",
            Self::U16 => "u16",
            Self::I32 => "i32",
            Self::U32 => "u32",
            Self::I64 => "i64",
            Self::U64 => "u64",
        }
    }
}

impl fmt::Display for QuantEncoding {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.short_name())
    }
}

/// Semantic memory role of a kernel pointer argument.
///
/// Controls CUDA pointer qualification and PDL (Programmatic Dependent Launch) safety:
/// under PDL, only [`ArgRole::ReadOnlyWeight`] pointers may carry `__restrict__` or be
/// preloaded before `pdl_wait()`. Marking [`ArgRole::ActivationIn`], [`ArgRole::Scratch`],
/// [`ArgRole::State`], or [`ArgRole::Metadata`] as `__restrict__` permits `ptxas` to emit
/// `ld.global.nc` and hoist reads of an earlier kernel's output above `pdl_wait()`, reading
/// stale data.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ArgRole {
    /// Immutable model weight or scale tensor safe for `__restrict__` and pre-`pdl_wait()` loads.
    ReadOnlyWeight,
    /// Dynamic activation input produced by a preceding kernel (MUST NOT be `__restrict__` under PDL).
    ActivationIn,
    /// Kernel output tensor.
    Output,
    /// Temporary workspace / split-K partial scratch buffer.
    Scratch,
    /// Persistent mutable state (KV cache, GDN recurrent state, conv state).
    State,
    /// Dynamic runtime metadata (expert routing IDs, token counts, sequence lengths).
    Metadata,
}

impl ArgRole {
    /// Returns `true` if a CUDA pointer parameter with this role may carry `__restrict__`.
    ///
    /// When `pdl_enabled` is `true`, ONLY [`Self::ReadOnlyWeight`] is permitted to carry
    /// `__restrict__`, matching the invariant audited by `scripts/pdl_audit.py`.
    #[must_use]
    pub const fn allows_cuda_restrict(self, pdl_enabled: bool) -> bool {
        if pdl_enabled {
            matches!(self, Self::ReadOnlyWeight)
        } else {
            matches!(
                self,
                Self::ReadOnlyWeight | Self::ActivationIn | Self::Output | Self::Metadata
            )
        }
    }

    /// Returns `true` if this argument may be read ahead of `pdl_wait()`.
    #[must_use]
    pub const fn safe_before_pdl_wait(self) -> bool {
        matches!(self, Self::ReadOnlyWeight)
    }
}

/// Memory layout of a tensor operand.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MemLayout {
    /// Standard contiguous row-major `[rows, cols]`.
    RowMajor,
    /// Column-major `[cols, rows]`.
    ColMajor,
    /// MMA fragment-paired / swizzled layout for tensor core `ldmatrix` / `mma.sync`.
    PairedMma,
    /// Block-paged KV cache `[num_blocks, num_kv_heads, block_tokens, head_dim]`.
    PagedKv,
}

/// Typed pointer argument descriptor derived from a [`KernelBody`] + epilogue chain.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct KernelArgSpec {
    /// Parameter identifier in emitted code.
    pub name: String,
    /// Semantic role (drives PDL `__restrict__` and preload legality).
    pub role: ArgRole,
    /// Element/block encoding.
    pub encoding: QuantEncoding,
    /// Tensor memory layout.
    pub layout: MemLayout,
    /// Whether the buffer is read-only (`const` in C++/CUDA/MSL, `readonly` in GLSL).
    pub read_only: bool,
    /// Optional symbolic tensor shape (`Tensor<[B, H], bf16>`). `None` denotes an unshaped buffer.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub shape: Option<Vec<DimExpr>>,
}

/// Declarative algorithmic kernel body lowered across CUDA, Metal, Vulkan, and CPU SIMD.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum KernelBody {
    /// Unified typed `BlockIr` kernel — authored directly via `.lam` `block { ... }` or
    /// frontend-desugared from `.lam` `map` / `reduce_rows` syntax, verified by all 4
    /// deterministic `BlockIr` passes across every backend and `eval_block_ir`.
    BlockKernel(Box<super::block_ir::BlockKernel>),
    /// Composable Contraction IR (`DenseGemv`, `GroupedMoeGateUp`, `GroupedMoeDownCombine`, `TiledGemm`)
    /// with pluggable [`crate::dsl::codec::FormatCodec`] and shared [`crate::dsl::epilogue_expr::TileExpr`] epilogue DAG.
    Contract(ContractSpec),
    /// Composable Tensor Core / `simdgroup_matrix` Tiled GEMM IR with pluggable [`crate::dsl::codec::FormatCodec`]
    /// and shared [`crate::dsl::epilogue_expr::TileExpr`] epilogue DAG.
    TiledGemmDesc(TiledGemmSpec),
    /// Composable Causal / Dilated Conv1D & Linear-Recurrence Scan IR with exact C ABI preservation
    /// and shared [`crate::dsl::epilogue_expr::TileExpr`] epilogue DAG.
    Scan(ScanSpec),
    /// Composable Attention IR (`QkNormKvAppend`, `GqaAttn`, `GqaSplitk`, `SplitkReduce`,
    /// `DsaKvAppend`, `MqaAttn`) lowering to zero-spill CUDA Tensor Core FlashDecoding and
    /// Apple Metal 4.0 Neural Accelerator / MSL 3.1 kernels.
    AttentionDesc(AttentionSpec),
    /// Composable Decoder Utility & Dynamic Quantization IR (`EmbedQuant`, `Argmax`,
    /// `QuantActNvfp4`, `QuantActFp8E4m3`).
    UtilityDesc(UtilitySpec),
    /// Composable Mixture-of-Experts IR (`RouterTopK`, `ExpertW1Act`, `ExpertGateUp`,
    /// `ExpertDownCombine`) across MXFP4, NVFP4, BF16, and AbsVQ encodings.
    MoeDesc(MoeSpec),
    /// Open extension operator carrying typed per-backend inline intrinsics while inheriting
    /// all DSL safety contracts (PDL `__restrict__` hygiene, `__launch_bounds__`, validation).
    Custom(CustomKernelOp),
}

impl KernelBody {
    /// Desugars a `.lam` `map` / `reduce_rows` [`ScalarKernelSpec`](super::scalar_ir::ScalarKernelSpec)
    /// directly into a [`KernelBody::BlockKernel`] in the frontend.
    ///
    /// # Errors
    /// Returns an error if `spec` fails validation or lowering to `BlockIr`.
    pub fn from_scalar_spec(
        name: &str,
        spec: super::scalar_ir::ScalarKernelSpec,
        schedule: &TileSchedule,
    ) -> anyhow::Result<Self> {
        let abi = super::abi::KernelAbi::from_tile_params(&spec.params);
        let min_threads = if schedule.reduce_scope == super::schedule::ReduceScope::Warp {
            32
        } else {
            16
        };
        let block_threads = schedule.block_threads.max(min_threads);
        let default_grid = spec.default_grid_with_reduce(block_threads, schedule.reduce_scope);
        let cluster_size = match schedule.reduce_scope {
            super::schedule::ReduceScope::Cluster { size } => u32::from(size),
            _ => 0,
        };
        let launch = super::block_ir::LaunchGeometry {
            block_dim: [block_threads, 1, 1],
            default_grid,
            min_blocks_per_sm: schedule.occupancy.min_blocks_per_sm,
            cluster_size,
        };
        let mut bk = super::scalar_ir::lower_scalar_kernel_to_block_ir_with_schedule(
            name, abi, launch, &spec, schedule,
        )?;
        bk.scalar_source = Some(Box::new(spec));
        Ok(Self::BlockKernel(Box::new(bk)))
    }

    /// Desugars a statically valid [`ScalarKernelSpec`](super::scalar_ir::ScalarKernelSpec) into
    /// a [`KernelBody::BlockKernel`] using its default schedule.
    ///
    /// # Panics
    /// Panics if `spec` fails validation or `BlockIr` lowering; use [`Self::from_scalar_spec`]
    /// for user-supplied `.lam` sources.
    #[must_use]
    pub fn from_scalar_spec_default(name: &str, spec: super::scalar_ir::ScalarKernelSpec) -> Self {
        let sched = spec.default_schedule(
            super::schedule::PdlPolicy::disabled(),
            super::schedule::OccupancyContract::default(),
        );
        Self::from_scalar_spec(name, spec, &sched)
            .unwrap_or_else(|e| panic!("failed to desugar ScalarKernelSpec `{name}`: {e}"))
    }

    /// Short lowercase operator family name.
    #[must_use]
    pub const fn kind_name(&self) -> &'static str {
        match self {
            Self::BlockKernel(_) => "block_kernel",
            Self::Contract(_) => "contract",
            Self::TiledGemmDesc(_) => "tiled_gemm_desc",
            Self::Scan(_) => "scan",
            Self::AttentionDesc(_) => "attention_desc",
            Self::UtilityDesc(_) => "utility_desc",
            Self::MoeDesc(_) => "moe_desc",
            Self::Custom(_) => "custom",
        }
    }

    /// Primary weight/cache/state encoding for summary tables.
    #[must_use]
    pub fn primary_encoding(&self) -> QuantEncoding {
        match self {
            Self::BlockKernel(bk) => bk.scalar_source().map_or_else(
                || {
                    bk.abi
                        .buffers()
                        .next()
                        .map_or(QuantEncoding::F32, |b| b.encoding)
                },
                super::scalar_ir::ScalarKernelSpec::primary_encoding,
            ),
            Self::Contract(c) => c.weight_enc,
            Self::TiledGemmDesc(g) => g.weight_enc,
            Self::Scan(s) => s.primary_encoding(),
            Self::AttentionDesc(a) => a.primary_encoding(),
            Self::UtilityDesc(u) => u.primary_encoding(),
            Self::MoeDesc(m) => m.primary_encoding(),
            Self::Custom(custom) => custom.primary_encoding(),
        }
    }
}

/// Complete declarative kernel program combining algorithm, hardware tile schedule, and epilogue.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct KernelProgram {
    /// Unique kernel identifier / default emitted entry symbol.
    pub name: String,
    /// Optional explicit emitted C/Metal entry symbol override (`#[entry("...")]`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub entry_symbol: Option<String>,
    /// Core operator algorithm and tensor shapes/encodings.
    pub body: KernelBody,
    /// Hardware tiling, pipelining, MMA, occupancy, and PDL schedule.
    pub schedule: TileSchedule,
    /// Ordered post-accumulation epilogue transformations and store policy.
    #[serde(default)]
    pub epilogue: Vec<EpilogueOp>,
    /// Optional declarative autotuning search space (`tune { ... }` block in `.lam`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tune_space: Option<TuneSpace>,
    /// Human-readable description of the kernel's purpose and model provenance.
    #[serde(default)]
    pub description: String,
}

impl KernelProgram {
    /// Formats this kernel program as canonical `.lam` source.
    #[must_use]
    pub fn to_lam(&self) -> String {
        crate::lang::format_lam(self)
    }

    /// Parses a single [`KernelProgram`] from `.lam` source text.
    pub fn from_lam(src: &str) -> anyhow::Result<Self> {
        crate::lang::parse_lam_single(src).map_err(anyhow::Error::new)
    }

    /// Validates architecture-independent structural invariants of this program.
    pub fn validate_structural(&self) -> anyhow::Result<()> {
        anyhow::ensure!(
            !self.name.trim().is_empty(),
            "kernel program name must not be empty"
        );
        self.schedule.validate_structural(&self.body)?;
        if matches!(self.body, KernelBody::BlockKernel(_))
            && let Some(res) = super::lower_to_block_ir::try_lower_to_block_ir(self)
        {
            let _ = res?;
        }
        Ok(())
    }

    /// Validates that this program's schedule, body, and CTA shared-memory barrier-epoch model
    /// obey all hardware and race-freedom laws for `arch`.
    pub fn validate(&self, arch: TargetArch) -> anyhow::Result<()> {
        anyhow::ensure!(
            !self.name.trim().is_empty(),
            "kernel program name must not be empty"
        );
        self.schedule.validate(&self.body, arch)?;
        if let Err(races) = super::memory_model::verify_program_memory_model(self) {
            let summary = races
                .iter()
                .map(|r| r.message.as_str())
                .collect::<Vec<_>>()
                .join("; ");
            anyhow::bail!(
                "CTA shared-memory race(s) detected in `{}`: {summary}",
                self.name
            );
        }
        Ok(())
    }

    /// Returns a copy of this program with its [`TileSchedule`] cleanly adapted for `arch`.
    #[must_use]
    pub fn adapted_for(&self, arch: TargetArch) -> Self {
        let mut copy = self.clone();
        copy.schedule = self.schedule.adapt_for_arch(&self.body, arch);
        copy
    }

    /// Returns all pointer parameter names guaranteed read-only (`ArgRole::ReadOnlyWeight`)
    /// for PDL pre-`ACQBULK` and `.CONSTANT` safety auditing.
    #[must_use]
    pub fn read_only_param_names(&self) -> std::collections::BTreeSet<String> {
        let mut out = std::collections::BTreeSet::new();
        match &self.body {
            KernelBody::BlockKernel(bk) => {
                if let Some(s) = bk.scalar_source() {
                    out.extend(s.read_only_param_names());
                } else {
                    out.extend(bk.pdl_readonly_buffers.iter().cloned());
                }
            }
            KernelBody::Contract(c) => {
                out.extend(c.read_only_param_names());
            }
            KernelBody::TiledGemmDesc(g) => {
                out.extend(g.read_only_param_names());
            }
            KernelBody::Scan(s) => {
                out.extend(s.read_only_param_names());
            }
            KernelBody::AttentionDesc(a) => {
                out.extend(a.read_only_param_names());
            }
            KernelBody::UtilityDesc(u) => {
                out.extend(u.read_only_param_names());
            }
            KernelBody::MoeDesc(m) => {
                out.extend(m.read_only_param_names());
            }
            KernelBody::Custom(custom) => {
                for arg in &custom.args {
                    if arg.role.safe_before_pdl_wait() {
                        out.insert(arg.name.clone());
                    }
                }
            }
        }
        out
    }

    /// Validates and lowers this kernel program into target backend source code.
    pub fn emit(&self, arch: TargetArch) -> anyhow::Result<EmittedKernelSource> {
        self.validate(arch)?;
        match arch {
            TargetArch::CudaSm75
            | TargetArch::CudaSm80
            | TargetArch::CudaSm86
            | TargetArch::CudaSm89
            | TargetArch::CudaSm90a
            | TargetArch::CudaSm100a
            | TargetArch::CudaSm120a
            | TargetArch::CudaSm121a => super::emit_cuda(self, arch),
            TargetArch::RocmGfx1201 => super::emit_rocm(self, arch),
            TargetArch::Metal => super::emit_metal(self),
            TargetArch::VulkanCoopMat => super::emit_vulkan(self),
            TargetArch::LevelZero => super::emit_level_zero(
                self,
                &crate::target::TargetSpec::for_arch(TargetArch::LevelZero),
            ),
            TargetArch::WebGpu => super::emit_wgsl(
                self,
                &crate::target::TargetSpec::for_arch(TargetArch::WebGpu),
            ),
            TargetArch::WebGl2 => super::emit_webgl(
                self,
                &crate::target::TargetSpec::for_arch(TargetArch::WebGl2),
            ),
            TargetArch::CpuAvx512 | TargetArch::CpuAvx2 | TargetArch::CpuNeon => {
                super::emit_cpu(self, arch)
            }
        }
    }
}
