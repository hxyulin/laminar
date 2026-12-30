//! Extensible Kernel DSL primitives with typed per-backend inline intrinsics.
//!
//! [`CustomKernelOp`] lets external crates, autotuners, and Siphon's own self-hosted
//! [`crate::dsl::stdlib::KernelStdlib`] define arbitrary hardware-specialized kernels
//! using raw inline PTX / SASS intrinsics, Metal Shading Language 3.x, Vulkan GLSL 4.60,
//! or C++20 CPU SIMD — while still inheriting all DSL safety contracts:
//! - Strict PDL `__restrict__` hygiene via [`ArgRole::allows_cuda_restrict`]
//! - Automatic `__launch_bounds__`, `SIPHON_CLUSTER_DIMS`, and `pdl_wait()` / `pdl_trigger()` wrappers
//! - Full `siphon_dsl::` PTX helper prelude (`evict_first_policy`, `e2m1x2_to_f16x2_sm89`,
//!   `dot16_e2m1_bf16`, `mma_mxf4nvf4_m16n8k64`, `cp_async16_cg`, etc.)
//! - Schedule validation (`min_sm`, SMEM budgets, thread-block invariants, `max_spills == 0`)
//! - Optional inline `// @EPILOGUE` expansion hooks
//! - Clean, lossless `.lam` authoring and formatting via [`crate::lang`].

use std::{collections::BTreeMap, error::Error, fmt};

use serde::{Deserialize, Serialize};

use crate::{
    dsl::{
        schedule::TargetArch,
        spec::{ArgRole, KernelArgSpec, KernelBody, QuantEncoding},
    },
    lang::types::{DimExpr, DimParam},
};

/// Explicit PDL (Programmatic Dependent Launch) barrier emission mode for CUDA inline intrinsics.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PdlMode {
    /// Do not participate in PDL (`pdl = off` / legacy `pdl = false`).
    #[default]
    Off,
    /// Enable PDL and automatically insert `siphon_dsl::pdl_wait()` / `pdl_trigger()` at entry/exit
    /// unless the body/helper explicitly invokes them (`pdl = auto` / legacy `pdl = true`).
    Auto,
    /// Enable PDL (`__restrict__` hygiene + `effective_pdl = true`) while delegating exact
    /// `pdl_wait()` / `pdl_trigger()` placement to the kernel body or prelude (`pdl = manual`).
    Manual,
}

/// Non-semantic `.lam` source location metadata used to emit `#line` directives in generated CUDA.
///
/// Equality ignores source location so `parse_lam` <-> `format_lam` round-trips compare purely
/// on kernel semantics.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct SourceLoc {
    /// Logical `.lam` filename (e.g. `"stdlib/core/norm.lam"`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub file: Option<String>,
    /// 1-based line number of the `helper` raw string in `file`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub helper_line: Option<u32>,
    /// 1-based line number of the `body` raw string in `file`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub body_line: Option<u32>,
}

impl SourceLoc {
    /// Returns `true` when no source location metadata is populated.
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.file.is_none() && self.helper_line.is_none() && self.body_line.is_none()
    }
}

impl PartialEq for SourceLoc {
    fn eq(&self, _other: &Self) -> bool {
        true
    }
}

impl Eq for SourceLoc {}

/// Backend-specific inline kernel implementation / hardware intrinsic payload.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "backend", rename_all = "snake_case")]
pub enum InlineTarget {
    /// NVIDIA CUDA C++ with inline PTX / SASS intrinsics (`mma.sync`, `cvt.rn`, `tcgen05`,
    /// `prmt.b32`, `ld.global.L2::cache_hint`, etc.).
    CudaPtx {
        /// Minimum NVIDIA compute capability required (e.g. `89` for Ada, `120` for Blackwell).
        min_sm: u32,
        /// Optional extra `#include` headers (bare names like `"foo.cuh"` or `<cooperative_groups.h>`).
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        includes: Vec<String>,
        /// Optional device helper functions / auxiliary kernels emitted ahead of the entry kernel.
        #[serde(default, skip_serializing_if = "String::is_empty")]
        helper_code: String,
        /// Body statements placed inside the auto-generated PDL-safe `__global__` kernel function.
        body_code: String,
        /// Whether this CUDA implementation participates in Programmatic Dependent Launch (PDL).
        #[serde(default)]
        uses_pdl: bool,
        /// Optional explicit PDL emission mode (`Some(PdlMode::Manual)` skips auto `pdl_wait`/`pdl_trigger`
        /// insertion; `None` infers `Auto` when `uses_pdl` is `true` and `Off` otherwise).
        #[serde(default, skip_serializing_if = "Option::is_none")]
        pdl_mode: Option<PdlMode>,
        /// Optional `.lam` source file & line numbers for emitted `#line` directives.
        #[serde(default, skip_serializing_if = "SourceLoc::is_empty")]
        source_loc: SourceLoc,
    },
    /// Apple Silicon Metal Shading Language (MSL 3.x / Metal 4) inline implementation.
    MetalMsl {
        /// Optional helper functions / auxiliary kernels emitted ahead of the entry kernel.
        #[serde(default, skip_serializing_if = "String::is_empty")]
        helper_code: String,
        /// Body statements placed inside the auto-generated `kernel void` function.
        body_code: String,
        /// Optional `.lam` source file & line numbers for emitted `#line` directives.
        #[serde(default, skip_serializing_if = "SourceLoc::is_empty")]
        source_loc: SourceLoc,
    },
    /// Vulkan 1.3 GLSL 4.60 compute shader inline implementation.
    VulkanGlsl {
        /// Extra GLSL `#extension <name> : require` directives beyond standard subgroup arithmetic.
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        extensions: Vec<String>,
        /// Optional helper functions emitted ahead of `void main()`.
        #[serde(default, skip_serializing_if = "String::is_empty")]
        helper_code: String,
        /// Body statements placed inside `void main()`.
        body_code: String,
    },
    /// Host C++20 CPU SIMD inline implementation (AVX-512, AVX2+FMA, or ARM NEON).
    CpuSimd {
        /// Optional `__attribute__((target("...")))` override (defaults to target arch SIMD attribute).
        #[serde(default, skip_serializing_if = "Option::is_none")]
        target_attr: Option<String>,
        /// Optional extra `#include` headers.
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        includes: Vec<String>,
        /// Optional helper functions emitted ahead of the entry function.
        #[serde(default, skip_serializing_if = "String::is_empty")]
        helper_code: String,
        /// Body statements placed inside the `extern "C"` entry function.
        body_code: String,
    },
}

impl InlineTarget {
    /// Canonical backend family key for this inline target (`"cuda"`, `"metal"`, `"vulkan"`, `"cpu"`).
    #[must_use]
    pub const fn family_name(&self) -> &'static str {
        match self {
            Self::CudaPtx { .. } => "cuda",
            Self::MetalMsl { .. } => "metal",
            Self::VulkanGlsl { .. } => "vulkan",
            Self::CpuSimd { .. } => "cpu",
        }
    }

    /// Returns `true` if this inline target is compatible with `arch`'s backend family.
    #[must_use]
    pub const fn matches_arch_family(&self, arch: TargetArch) -> bool {
        match self {
            Self::CudaPtx { .. } => arch.is_cuda(),
            Self::MetalMsl { .. } => matches!(arch, TargetArch::Metal),
            Self::VulkanGlsl { .. } => matches!(arch, TargetArch::VulkanCoopMat),
            Self::CpuSimd { .. } => arch.is_cpu(),
        }
    }
}

/// The reason an intrinsic kernel is invalid on every target. Most variants
/// hold the name of the operator.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum IntrinsicIssue {
    /// The operator has no name.
    EmptyName,
    /// A grid dimension is zero.
    EmptyGrid(String, [u32; 3]),
    /// The operator has no implementation.
    NoTargets(String),
    /// A buffer has no name.
    EmptyArg(String),
    /// A scalar has no type or no name.
    EmptyScalar(String),
}

impl fmt::Display for IntrinsicIssue {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::EmptyName => f.write_str("CustomKernelOp op_name must not be empty"),
            Self::EmptyGrid(op, grid) => write!(
                f,
                "CustomKernelOp {op} grid_expr {grid:?} dimensions must all be > 0"
            ),
            Self::NoTargets(op) => write!(
                f,
                "CustomKernelOp {op} must define at least one InlineTarget"
            ),
            Self::EmptyArg(op) => {
                write!(f, "CustomKernelOp {op} has an argument with an empty name")
            }
            Self::EmptyScalar(op) => write!(
                f,
                "CustomKernelOp {op} has an empty scalar parameter type or name"
            ),
        }
    }
}

impl Error for IntrinsicIssue {}

/// The reason an intrinsic kernel cannot run on a target.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum InlineTargetIssue {
    /// The operator has no implementation for the target.
    Missing {
        /// The operator.
        op: String,
        /// The target.
        arch: TargetArch,
        /// The targets that have an implementation.
        available: Vec<String>,
    },
    /// The implementation is written for another backend.
    Family {
        /// The operator.
        op: String,
        /// The target.
        arch: TargetArch,
        /// The backend of the implementation.
        family: &'static str,
    },
    /// The implementation needs a newer CUDA target.
    MinSm {
        /// The operator.
        op: String,
        /// The lowest supported version.
        min_sm: u32,
        /// The target.
        arch: TargetArch,
        /// The version of the target.
        sm: u32,
    },
}

impl fmt::Display for InlineTargetIssue {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Missing {
                op,
                arch,
                available,
            } => write!(
                f,
                "CustomKernelOp {op} has no InlineTarget for {arch} (available keys: {available:?})"
            ),
            Self::Family { op, arch, family } => write!(
                f,
                "CustomKernelOp {op} target for {arch} has mismatched InlineTarget backend {family:?}"
            ),
            Self::MinSm {
                op,
                min_sm,
                arch,
                sm,
            } => write!(
                f,
                "CustomKernelOp {op} requires CUDA SM >= {min_sm}, which exceeds target {arch} (sm_{sm})"
            ),
        }
    }
}

impl Error for InlineTargetIssue {}

/// Open extension operator embedding typed per-backend inline intrinsics inside a [`crate::dsl::KernelProgram`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CustomKernelOp {
    /// Emitted entry-point symbol / operator name (e.g., `"qwen4_experts_down_combine_nvfp4_decode"`).
    pub op_name: String,
    /// Optional symbolic dimension generic parameters (`<B: dim = 1, H: dim = 2048>`).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub dim_params: Vec<DimParam>,
    /// Typed pointer arguments with semantic [`ArgRole`] metadata driving PDL `__restrict__` hygiene.
    #[serde(default)]
    pub args: Vec<KernelArgSpec>,
    /// Scalar parameters as `(type_name, param_name)` pairs (e.g., `("int", "hidden")`).
    #[serde(default)]
    pub scalar_params: Vec<(String, String)>,
    /// Optional exact ABI parameter interleaving order (`true` = next pointer arg, `false` = next
    /// scalar param). Empty means all pointer args followed by all scalar params.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub param_order: Vec<bool>,
    /// Suggested concrete launch grid dimensions `[x, y, z]`.
    pub grid_expr: [u32; 3],
    /// Optional symbolic launch grid dimensions (e.g. `(ceil_div(H, 4), B, 1)`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub grid_sym: Option<[DimExpr; 3]>,
    /// Required dynamic shared/threadgroup memory in bytes.
    #[serde(default)]
    pub smem_bytes: usize,
    /// Per-target (`"cuda-sm120a"`, `"cpu-avx512"`, ...) or per-family (`"cuda"`, `"metal"`,
    /// `"vulkan"`, `"cpu"`) inline target implementations.
    pub targets: BTreeMap<String, InlineTarget>,
    /// Ordered names of `.lam` `prelude` blocks referenced via `uses <name>;`.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub uses_preludes: Vec<String>,
    /// Resolved `.lam` prelude definitions `(name -> raw code)` attached at parse time so
    /// standalone `emit()` and `emit_cuda_bundle()` emit each prelude once per translation unit.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub preludes: BTreeMap<String, String>,
    /// Optional declarative [`KernelBody`] fallback used for targets without an explicit
    /// `intrinsic <target>` block.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fallback_op: Option<Box<KernelBody>>,
    /// Human-readable operator documentation and ABI contract notes.
    #[serde(default)]
    pub doc: String,
}

impl CustomKernelOp {
    /// Returns the backend family key (`"cuda"`, `"metal"`, `"vulkan"`, `"cpu"`) for `arch`.
    #[must_use]
    pub const fn family_key(arch: TargetArch) -> &'static str {
        match arch {
            TargetArch::CudaSm75
            | TargetArch::CudaSm80
            | TargetArch::CudaSm86
            | TargetArch::CudaSm89
            | TargetArch::CudaSm90a
            | TargetArch::CudaSm100a
            | TargetArch::CudaSm120a
            | TargetArch::CudaSm121a => "cuda",
            TargetArch::RocmGfx1201 => "rocm",
            TargetArch::Metal => "metal",
            TargetArch::VulkanCoopMat => "vulkan",
            TargetArch::LevelZero => "level_zero",
            TargetArch::WebGpu => "webgpu",
            TargetArch::WebGl2 => "webgl2",
            TargetArch::CpuAvx512 | TargetArch::CpuAvx2 | TargetArch::CpuNeon => "cpu",
        }
    }

    /// Resolves the most specific [`InlineTarget`] for `arch`, checking `arch.as_str()` first
    /// and falling back to the backend family key (`"cuda"`, `"metal"`, `"vulkan"`, `"cpu"`).
    #[must_use]
    pub fn resolve_target(&self, arch: TargetArch) -> Option<&InlineTarget> {
        self.targets
            .get(arch.as_str())
            .or_else(|| self.targets.get(Self::family_key(arch)))
    }

    /// Primary encoding inferred from the first read-only weight argument (or first argument overall).
    #[must_use]
    pub fn primary_encoding(&self) -> QuantEncoding {
        self.args
            .iter()
            .find(|a| a.role == ArgRole::ReadOnlyWeight)
            .or_else(|| self.args.first())
            .map_or(QuantEncoding::F32, |a| a.encoding)
    }

    /// Validates structural invariants independent of target architecture.
    ///
    /// # Errors
    /// Returns the first issue found by [`Self::check`].
    pub fn validate_structural(&self) -> anyhow::Result<()> {
        Ok(self.check()?)
    }

    /// Checks the names, launch grid and targets.
    ///
    /// # Errors
    /// Returns the first issue.
    pub fn check(&self) -> Result<(), IntrinsicIssue> {
        let blank = |text: &str| text.trim().is_empty();
        let op = || self.op_name.clone();
        if blank(&self.op_name) {
            return Err(IntrinsicIssue::EmptyName);
        }
        if self.grid_expr.contains(&0) {
            return Err(IntrinsicIssue::EmptyGrid(op(), self.grid_expr));
        }
        if self.targets.is_empty() {
            return Err(IntrinsicIssue::NoTargets(op()));
        }
        if self.args.iter().any(|arg| blank(&arg.name)) {
            return Err(IntrinsicIssue::EmptyArg(op()));
        }
        let mut scalars = self.scalar_params.iter();
        if scalars.any(|(ty, name)| blank(ty) || blank(name)) {
            return Err(IntrinsicIssue::EmptyScalar(op()));
        }
        Ok(())
    }

    /// Validates that this custom operator has a legal inline implementation for `arch`
    /// (including CUDA `min_sm` checks), or a declarative `fallback_op`.
    pub fn validate_for_arch(&self, arch: TargetArch) -> anyhow::Result<()> {
        self.validate_structural()?;
        Ok(self.check_target(arch)?)
    }

    /// Checks that `arch` has an implementation or a declarative fallback.
    ///
    /// # Errors
    /// Returns the first issue.
    pub fn check_target(&self, arch: TargetArch) -> Result<(), InlineTargetIssue> {
        let op = || self.op_name.clone();
        let Some(target) = self.resolve_target(arch) else {
            if self.fallback_op.is_some() {
                return Ok(());
            }
            return Err(InlineTargetIssue::Missing {
                op: op(),
                arch,
                available: self.targets.keys().cloned().collect(),
            });
        };
        if !target.matches_arch_family(arch) {
            return Err(InlineTargetIssue::Family {
                op: op(),
                arch,
                family: target.family_name(),
            });
        }
        match (target, arch.cuda_sm_num()) {
            (InlineTarget::CudaPtx { min_sm, .. }, Some(sm)) if *min_sm > sm => {
                Err(InlineTargetIssue::MinSm {
                    op: op(),
                    min_sm: *min_sm,
                    arch,
                    sm,
                })
            }
            _ => Ok(()),
        }
    }
}
