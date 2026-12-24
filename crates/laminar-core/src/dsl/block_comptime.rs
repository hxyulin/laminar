//! Pass 0 of `BlockIr`: compile-time specialization (`ComptimeIf` dead-branch elimination,
//! `ComptimeFor` static unrolling, and constant folding) prior to Passes 1–4 and multi-backend
//! lowering.
//!
//! Because Pass 0 lowers all `ComptimeIf` / `ComptimeFor` constructs into pure concrete
//! [`BlockKernel`] IR before uniformity, barrier, PDL, and SMEM verification, every backend
//! (`CUDA`, `Metal`, `Vulkan`, `Level Zero`, `CPU`, `Keel`, `WGSL`) and the `eval_block_ir`
//! `F32`/`F64` oracle automatically inherit zero-overhead `comptime` specialization.

use std::collections::BTreeMap;

use anyhow::{Result, bail, ensure};

use super::{
    block_ir::{
        AsyncCopyOp, BlockBinaryOp, BlockExpr, BlockKernel, BlockQuantAccess, BlockStmt,
        BlockUnaryOp, CopyTileOp, ForStep, FragStoreOp, LaneStmt, MmaAccumOp, MmaTailGuard,
        MmaTileOp, ScalarType, TileMmaCompute, TileMmaDirectDst, VecLoadStore,
    },
    schedule::TargetArch,
};

/// Canonical variable prefix encoding `arch == "<slug>"` target predicates in [`BlockExpr::Var`].
pub const ARCH_PREDICATE_VAR_PREFIX: &str = "__laminar_arch_eq_";

/// Canonical variable prefix encoding `backend == "<slug>"` target predicates in [`BlockExpr::Var`].
pub const BACKEND_PREDICATE_VAR_PREFIX: &str = "__laminar_backend_eq_";

/// Coarse backend family matched by `backend == "..."` predicates in `BlockIr` `comptime_if`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum TargetBackend {
    /// NVIDIA CUDA (`cuda_sm75`..`cuda_sm121a`).
    Cuda,
    /// AMD ROCm / HIP (`rocm_gfx1201`).
    Rocm,
    /// Apple Silicon Metal (`metal` / `metal_m5`).
    Metal,
    /// Vulkan 1.3 / GLSL 4.60 (`vulkan`).
    Vulkan,
    /// Intel Level Zero / OpenCL-C 2.0 (`level_zero`).
    LevelZero,
    /// WebGPU WGSL 1.0 (`webgpu`).
    WebGpu,
    /// WebGL2 (`webgl2`).
    WebGl2,
    /// Host CPU C++20 SIMD (`cpu_avx512`, `cpu_avx2`, `cpu_neon`).
    Cpu,
}

impl TargetBackend {
    /// All supported backend families in canonical order.
    pub const ALL: [Self; 8] = [
        Self::Cuda,
        Self::Rocm,
        Self::Metal,
        Self::Vulkan,
        Self::LevelZero,
        Self::WebGpu,
        Self::WebGl2,
        Self::Cpu,
    ];

    /// Maps a concrete [`TargetArch`] to its coarse [`TargetBackend`] family.
    #[must_use]
    pub const fn from_target_arch(arch: TargetArch) -> Self {
        if arch.is_cuda() {
            Self::Cuda
        } else if arch.is_rocm() {
            Self::Rocm
        } else if arch.is_cpu() {
            Self::Cpu
        } else {
            match arch {
                TargetArch::Metal => Self::Metal,
                TargetArch::VulkanCoopMat => Self::Vulkan,
                TargetArch::LevelZero => Self::LevelZero,
                TargetArch::WebGpu => Self::WebGpu,
                TargetArch::WebGl2 => Self::WebGl2,
                _ => Self::Cuda,
            }
        }
    }

    /// Canonical snake_case backend name used in `.lam` `backend == "..."` predicates.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Cuda => "cuda",
            Self::Rocm => "rocm",
            Self::Metal => "metal",
            Self::Vulkan => "vulkan",
            Self::LevelZero => "level_zero",
            Self::WebGpu => "webgpu",
            Self::WebGl2 => "webgl2",
            Self::Cpu => "cpu",
        }
    }

    /// Parses a `.lam` backend identifier string (case-insensitive, accepts common aliases).
    #[must_use]
    pub fn parse(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "cuda" | "nvidia" => Some(Self::Cuda),
            "rocm" | "hip" | "amd" => Some(Self::Rocm),
            "metal" | "msl" | "apple" => Some(Self::Metal),
            "vulkan" | "vk" | "glsl" => Some(Self::Vulkan),
            "level_zero" | "level-zero" | "l0" | "opencl" => Some(Self::LevelZero),
            "webgpu" | "wgsl" => Some(Self::WebGpu),
            "webgl2" | "webgl" => Some(Self::WebGl2),
            "cpu" | "cpp" | "host" => Some(Self::Cpu),
            _ => None,
        }
    }
}

/// Canonical snake_case architecture slug for `.lam` `arch == "..."` predicates.
#[must_use]
pub const fn canonical_arch_slug(arch: TargetArch) -> &'static str {
    match arch {
        TargetArch::CudaSm75 => "cuda_sm75",
        TargetArch::CudaSm80 => "cuda_sm80",
        TargetArch::CudaSm86 => "cuda_sm86",
        TargetArch::CudaSm89 => "cuda_sm89",
        TargetArch::CudaSm90a => "cuda_sm90a",
        TargetArch::CudaSm100a => "cuda_sm100a",
        TargetArch::CudaSm120a => "cuda_sm120a",
        TargetArch::CudaSm121a => "cuda_sm121a",
        TargetArch::RocmGfx1201 => "rocm_gfx1201",
        TargetArch::Metal => "metal",
        TargetArch::VulkanCoopMat => "vulkan",
        TargetArch::LevelZero => "level_zero",
        TargetArch::WebGpu => "webgpu",
        TargetArch::WebGl2 => "webgl2",
        TargetArch::CpuAvx512 => "cpu_avx512",
        TargetArch::CpuAvx2 => "cpu_avx2",
        TargetArch::CpuNeon => "cpu_neon",
    }
}

/// Parses a `.lam` `arch == "..."` target architecture string (accepts both `_` and `-` forms
/// plus common aliases like `"sm_120a"`, `"gfx1201"`, and `"metal_m5"`).
#[must_use]
pub fn parse_target_arch_name(s: &str) -> Option<TargetArch> {
    match s.trim().to_ascii_lowercase().as_str() {
        "cuda_sm75" | "cuda-sm75" | "sm_75" | "sm75" => Some(TargetArch::CudaSm75),
        "cuda_sm80" | "cuda-sm80" | "sm_80" | "sm80" => Some(TargetArch::CudaSm80),
        "cuda_sm86" | "cuda-sm86" | "sm_86" | "sm86" => Some(TargetArch::CudaSm86),
        "cuda_sm89" | "cuda-sm89" | "sm_89" | "sm89" => Some(TargetArch::CudaSm89),
        "cuda_sm90a" | "cuda-sm90a" | "sm_90a" | "sm90a" => Some(TargetArch::CudaSm90a),
        "cuda_sm100a" | "cuda-sm100a" | "sm_100a" | "sm100a" | "b200" | "gb200" | "b300" => {
            Some(TargetArch::CudaSm100a)
        }
        "cuda_sm120a" | "cuda-sm120a" | "sm_120a" | "sm120a" => Some(TargetArch::CudaSm120a),
        "cuda_sm121a" | "cuda-sm121a" | "sm_121a" | "sm121a" => Some(TargetArch::CudaSm121a),
        "rocm_gfx1201" | "rocm-gfx1201" | "gfx1201" => Some(TargetArch::RocmGfx1201),
        "metal" | "metal_m5" | "metal-m5" | "metal4" | "apple_metal" | "apple-metal" => {
            Some(TargetArch::Metal)
        }
        "vulkan" | "vulkan_coop_mat" | "vulkan-coop-mat" => Some(TargetArch::VulkanCoopMat),
        "level_zero" | "level-zero" | "l0" => Some(TargetArch::LevelZero),
        "webgpu" | "wgsl" => Some(TargetArch::WebGpu),
        "webgl2" => Some(TargetArch::WebGl2),
        "cpu_avx512" | "cpu-avx512" => Some(TargetArch::CpuAvx512),
        "cpu_avx2" | "cpu-avx2" => Some(TargetArch::CpuAvx2),
        "cpu_neon" | "cpu-neon" => Some(TargetArch::CpuNeon),
        _ => None,
    }
}

/// Target-architecture / backend compile-time predicate evaluated during Pass 0
/// (`specialize_block_kernel_for_target`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ComptimePredicate {
    /// Matches a specific [`TargetArch`] (e.g. `arch == "cuda_sm120a"`).
    Arch(TargetArch),
    /// Matches a coarse [`TargetBackend`] family (e.g. `backend == "rocm"`).
    Backend(TargetBackend),
    /// Target supports Hopper/Blackwell Programmatic Dependent Launch (`sm_90a+`).
    HasPdl,
    /// Target supports Blackwell block-scaled FP4 MMA (`sm_120a`/`sm_121a`).
    HasBlackwellFp4,
    /// Target supports native FP8 matrix instructions (`sm_89+` or `gfx1201`).
    HasFp8Mma,
    /// Target supports Ampere ISA (`cp.async`, BF16 MMA, `sm_80+`).
    HasAmpereIsa,
    /// Target supports Hopper ISA (TMA, clusters, PDL, `sm_90a+`).
    HasHopperIsa,
    /// Target supports Hopper WGMMA (`sm_90a`).
    HasWgmma,
    /// Target supports Datacenter Blackwell TMEM/`tcgen05` (`sm_100a`).
    HasTcgen05,
    /// Target supports 16-CTA clusters (`sm_120a`).
    SupportsCluster16,
}

impl ComptimePredicate {
    /// Evaluates this predicate against a concrete [`TargetArch`].
    #[must_use]
    pub const fn eval(self, arch: TargetArch) -> bool {
        match self {
            Self::Arch(expected) => {
                // Compare via discriminant equality (const-friendly).
                (arch as u8) == (expected as u8)
            }
            Self::Backend(expected) => {
                (TargetBackend::from_target_arch(arch) as u8) == (expected as u8)
            }
            Self::HasPdl | Self::HasHopperIsa => arch.has_hopper_isa(),
            Self::HasBlackwellFp4 => arch.has_blackwell_fp4(),
            Self::HasFp8Mma => arch.has_fp8_mma(),
            Self::HasAmpereIsa => arch.has_ampere_isa(),
            Self::HasWgmma => arch.has_wgmma(),
            Self::HasTcgen05 => arch.supports_tmem_tcgen05(),
            Self::SupportsCluster16 => arch.supports_cluster16(),
        }
    }

    /// Canonical [`BlockExpr`] representation for lossless `.lam` round-tripping and Pass-0
    /// evaluation.
    #[must_use]
    pub fn to_block_expr(self) -> BlockExpr {
        match self {
            Self::Arch(arch) => BlockExpr::Var(format!(
                "{ARCH_PREDICATE_VAR_PREFIX}{}",
                canonical_arch_slug(arch)
            )),
            Self::Backend(backend) => BlockExpr::Var(format!(
                "{BACKEND_PREDICATE_VAR_PREFIX}{}",
                backend.as_str()
            )),
            Self::HasPdl => BlockExpr::Var("has_pdl".to_owned()),
            Self::HasBlackwellFp4 => BlockExpr::Var("has_blackwell_fp4".to_owned()),
            Self::HasFp8Mma => BlockExpr::Var("has_fp8_mma".to_owned()),
            Self::HasAmpereIsa => BlockExpr::Var("has_ampere_isa".to_owned()),
            Self::HasHopperIsa => BlockExpr::Var("has_hopper_isa".to_owned()),
            Self::HasWgmma => BlockExpr::Var("has_wgmma".to_owned()),
            Self::HasTcgen05 => BlockExpr::Var("has_tcgen05".to_owned()),
            Self::SupportsCluster16 => BlockExpr::Var("supports_cluster16".to_owned()),
        }
    }

    /// Decodes a canonical [`BlockExpr::Var`] symbol back into a [`ComptimePredicate`].
    #[must_use]
    pub fn from_var_name(name: &str) -> Option<Self> {
        if let Some(slug) = name.strip_prefix(ARCH_PREDICATE_VAR_PREFIX) {
            return parse_target_arch_name(slug).map(Self::Arch);
        }
        if let Some(slug) = name.strip_prefix(BACKEND_PREDICATE_VAR_PREFIX) {
            return TargetBackend::parse(slug).map(Self::Backend);
        }
        match name {
            "has_pdl" => Some(Self::HasPdl),
            "has_blackwell_fp4" => Some(Self::HasBlackwellFp4),
            "has_fp8_mma" => Some(Self::HasFp8Mma),
            "has_ampere_isa" => Some(Self::HasAmpereIsa),
            "has_hopper_isa" => Some(Self::HasHopperIsa),
            "has_wgmma" => Some(Self::HasWgmma),
            "has_tcgen05" => Some(Self::HasTcgen05),
            "supports_cluster16" => Some(Self::SupportsCluster16),
            "is_cuda" => Some(Self::Backend(TargetBackend::Cuda)),
            "is_rocm" => Some(Self::Backend(TargetBackend::Rocm)),
            "is_metal" => Some(Self::Backend(TargetBackend::Metal)),
            "is_vulkan" => Some(Self::Backend(TargetBackend::Vulkan)),
            "is_cpu" => Some(Self::Backend(TargetBackend::Cpu)),
            _ => None,
        }
    }
}

/// Returns `true` when `ident` is a built-in target-architecture / backend compile-time
/// identifier evaluated in Pass 0 (`specialize_block_kernel_for_target`) rather than during
/// frontend generic monomorphization.
#[must_use]
pub fn is_target_comptime_ident(ident: &str) -> bool {
    matches!(
        ident,
        "arch"
            | "backend"
            | "has_pdl"
            | "has_blackwell_fp4"
            | "has_fp8_mma"
            | "has_ampere_isa"
            | "has_hopper_isa"
            | "has_wgmma"
            | "has_tcgen05"
            | "supports_cluster16"
            | "is_cuda"
            | "is_rocm"
            | "is_metal"
            | "is_vulkan"
            | "is_cpu"
            | "warp_size"
            | "cuda_sm"
            | "max_smem_bytes"
    ) || ident.starts_with(ARCH_PREDICATE_VAR_PREFIX)
        || ident.starts_with(BACKEND_PREDICATE_VAR_PREFIX)
}

/// Builds the canonical Pass-0 compile-time environment for `arch`, binding all `arch == "..."`,
/// `backend == "..."`, capability predicates, and numeric target properties (`warp_size`,
/// `cuda_sm`, `max_smem_bytes`).
#[must_use]
pub fn target_comptime_env(arch: TargetArch) -> BTreeMap<String, BlockComptimeValue> {
    let mut env = BTreeMap::new();
    for candidate in TargetArch::ALL {
        env.insert(
            format!(
                "{ARCH_PREDICATE_VAR_PREFIX}{}",
                canonical_arch_slug(candidate)
            ),
            BlockComptimeValue::Bool(ComptimePredicate::Arch(candidate).eval(arch)),
        );
    }
    for backend in TargetBackend::ALL {
        env.insert(
            format!("{BACKEND_PREDICATE_VAR_PREFIX}{}", backend.as_str()),
            BlockComptimeValue::Bool(ComptimePredicate::Backend(backend).eval(arch)),
        );
    }
    env.insert(
        "has_pdl".to_owned(),
        BlockComptimeValue::Bool(ComptimePredicate::HasPdl.eval(arch)),
    );
    env.insert(
        "has_blackwell_fp4".to_owned(),
        BlockComptimeValue::Bool(ComptimePredicate::HasBlackwellFp4.eval(arch)),
    );
    env.insert(
        "has_fp8_mma".to_owned(),
        BlockComptimeValue::Bool(ComptimePredicate::HasFp8Mma.eval(arch)),
    );
    env.insert(
        "has_ampere_isa".to_owned(),
        BlockComptimeValue::Bool(ComptimePredicate::HasAmpereIsa.eval(arch)),
    );
    env.insert(
        "has_hopper_isa".to_owned(),
        BlockComptimeValue::Bool(ComptimePredicate::HasHopperIsa.eval(arch)),
    );
    env.insert(
        "has_wgmma".to_owned(),
        BlockComptimeValue::Bool(ComptimePredicate::HasWgmma.eval(arch)),
    );
    env.insert(
        "has_tcgen05".to_owned(),
        BlockComptimeValue::Bool(ComptimePredicate::HasTcgen05.eval(arch)),
    );
    env.insert(
        "supports_cluster16".to_owned(),
        BlockComptimeValue::Bool(ComptimePredicate::SupportsCluster16.eval(arch)),
    );
    env.insert(
        "is_cuda".to_owned(),
        BlockComptimeValue::Bool(arch.is_cuda()),
    );
    env.insert(
        "is_rocm".to_owned(),
        BlockComptimeValue::Bool(arch.is_rocm()),
    );
    env.insert(
        "is_metal".to_owned(),
        BlockComptimeValue::Bool(arch == TargetArch::Metal),
    );
    env.insert(
        "is_vulkan".to_owned(),
        BlockComptimeValue::Bool(arch == TargetArch::VulkanCoopMat),
    );
    env.insert("is_cpu".to_owned(), BlockComptimeValue::Bool(arch.is_cpu()));
    let warp_size = match arch {
        TargetArch::LevelZero => 16,
        TargetArch::CpuAvx512 | TargetArch::CpuAvx2 | TargetArch::CpuNeon => 1,
        _ => 32,
    };
    env.insert("warp_size".to_owned(), BlockComptimeValue::U32(warp_size));
    env.insert(
        "cuda_sm".to_owned(),
        BlockComptimeValue::U32(arch.cuda_sm_num().unwrap_or(0)),
    );
    env.insert(
        "max_smem_bytes".to_owned(),
        BlockComptimeValue::U32(
            u32::try_from(arch.max_smem_bytes().unwrap_or(0)).unwrap_or(u32::MAX),
        ),
    );
    env
}

/// Pass 0 with target-architecture specialization: merges [`target_comptime_env`] for `arch`
/// with caller-supplied `extra_env` (explicit caller entries take precedence) and specializes
/// `kernel`.
pub fn specialize_block_kernel_for_target(
    kernel: &BlockKernel,
    arch: TargetArch,
    extra_env: &BTreeMap<String, BlockComptimeValue>,
) -> Result<BlockKernel> {
    let mut merged = target_comptime_env(arch);
    for (k, &v) in extra_env {
        merged.insert(k.clone(), v);
    }
    specialize_block_kernel(kernel, &merged)
}

/// Maximum static unroll count permitted for a single `ComptimeFor` loop.
const MAX_COMPTIME_UNROLL: u64 = 1024;

/// Concrete compile-time parameter value bound during [`specialize_block_kernel`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum BlockComptimeValue {
    /// Unsigned 32-bit integer (`N_TOK`, `K_BITS`, `ROWS_PER_SG`, ...).
    U32(u32),
    /// Signed 64-bit integer.
    I64(i64),
    /// Boolean flag (`OUT_F32`, `HAS_ROPE`, `HAS_BIAS`, `ADD_INPLACE`, ...).
    Bool(bool),
    /// 32-bit float constant.
    F32(f32),
}

impl BlockComptimeValue {
    fn to_expr(self) -> BlockExpr {
        match self {
            Self::U32(v) => BlockExpr::UIntLit(u64::from(v), ScalarType::U32),
            Self::I64(v) => BlockExpr::IntLit(v, ScalarType::I64),
            Self::Bool(b) => BlockExpr::BoolLit(b),
            Self::F32(f) => BlockExpr::FloatLit(f64::from(f), ScalarType::F32),
        }
    }
}

/// Returns `true` if `kernel` contains any unspecialized `ComptimeIf` or `ComptimeFor` nodes.
#[must_use]
pub fn has_unspecialized_comptime(kernel: &BlockKernel) -> bool {
    stmts_have_comptime(&kernel.body)
}

fn stmts_have_comptime(stmts: &[BlockStmt]) -> bool {
    stmts.iter().any(|s| match s {
        BlockStmt::ComptimeIf { .. } | BlockStmt::ComptimeFor { .. } => true,
        BlockStmt::UniformIf {
            then_body,
            else_body,
            ..
        } => stmts_have_comptime(then_body) || stmts_have_comptime(else_body),
        BlockStmt::UniformFor { body, .. } => stmts_have_comptime(body),
        BlockStmt::LanePredicated { body, .. } | BlockStmt::LaneFor { body, .. } => {
            lane_stmts_have_comptime(body)
        }
        BlockStmt::LaneIf {
            then_body,
            else_body,
            ..
        } => lane_stmts_have_comptime(then_body) || lane_stmts_have_comptime(else_body),
        BlockStmt::MmaTile(mma) => {
            stmts_have_comptime(&mma.fast_body)
                || matches!(
                    &mma.tail_guard,
                    MmaTailGuard::UniformGuarded { tail_fallback, .. }
                        if stmts_have_comptime(tail_fallback)
                )
        }
        BlockStmt::FragStore(fs) => matches!(
            &fs.guard,
            Some(MmaTailGuard::UniformGuarded { tail_fallback, .. })
                if stmts_have_comptime(tail_fallback)
        ),
        _ => false,
    })
}

fn lane_stmts_have_comptime(stmts: &[LaneStmt]) -> bool {
    stmts.iter().any(|s| match s {
        LaneStmt::ComptimeIf { .. } | LaneStmt::ComptimeFor { .. } => true,
        LaneStmt::If {
            then_body,
            else_body,
            ..
        } => lane_stmts_have_comptime(then_body) || lane_stmts_have_comptime(else_body),
        LaneStmt::For { body, .. } => lane_stmts_have_comptime(body),
        _ => false,
    })
}

/// Pass 0: specializes `kernel` against `env`, eliminating all `ComptimeIf` dead branches,
/// unrolling all `ComptimeFor` loops, substituting bound comptime variables, and folding
/// constant expressions.
pub fn specialize_block_kernel(
    kernel: &BlockKernel,
    env: &BTreeMap<String, BlockComptimeValue>,
) -> Result<BlockKernel> {
    let mut out = kernel.clone();
    out.body = spec_block_stmts(&kernel.body, env)?;
    Ok(out)
}

#[expect(
    clippy::too_many_lines,
    reason = "Specializes every BlockStmt variant in Pass 0."
)]
fn spec_block_stmts(
    stmts: &[BlockStmt],
    env: &BTreeMap<String, BlockComptimeValue>,
) -> Result<Vec<BlockStmt>> {
    let mut out = Vec::with_capacity(stmts.len());
    for stmt in stmts {
        match stmt {
            BlockStmt::ComptimeIf {
                cond,
                then_body,
                else_body,
            } => {
                let c = eval_comptime_bool(&spec_expr(cond, env), env)?;
                let branch = if c { then_body } else { else_body };
                out.extend(spec_block_stmts(branch, env)?);
            }
            BlockStmt::ComptimeFor {
                var,
                start,
                end,
                body,
            } => {
                let s = eval_comptime_u64(&spec_expr(start, env), env)?;
                let e = eval_comptime_u64(&spec_expr(end, env), env)?;
                let count = e.saturating_sub(s);
                ensure!(
                    count <= MAX_COMPTIME_UNROLL,
                    "BlockIr ComptimeFor `{var}` in {s}..{e} exceeds unroll limit {MAX_COMPTIME_UNROLL}"
                );
                for idx in s..e {
                    let mut child_env = env.clone();
                    let v = u32::try_from(idx).map_or(
                        BlockComptimeValue::I64(idx.cast_signed()),
                        BlockComptimeValue::U32,
                    );
                    child_env.insert(var.clone(), v);
                    let mut iter_stmts = spec_block_stmts(body, &child_env)?;
                    let suffix = format!("__{var}{idx}");
                    alpha_rename_block_stmts(&mut iter_stmts, &suffix, &mut BTreeMap::new());
                    out.extend(iter_stmts);
                }
            }
            BlockStmt::Let { name, ty, expr } => out.push(BlockStmt::Let {
                name: name.clone(),
                ty: *ty,
                expr: spec_expr(expr, env),
            }),
            BlockStmt::LocalArray { name, elem_ty, len } => out.push(BlockStmt::LocalArray {
                name: name.clone(),
                elem_ty: *elem_ty,
                len: *len,
            }),
            BlockStmt::Assign { name, expr } => out.push(BlockStmt::Assign {
                name: name.clone(),
                expr: spec_expr(expr, env),
            }),
            BlockStmt::Store {
                space,
                buf,
                elem_ty,
                index,
                value,
                scope,
                align,
            } => out.push(BlockStmt::Store {
                space: *space,
                buf: buf.clone(),
                elem_ty: *elem_ty,
                index: spec_expr(index, env),
                value: spec_expr(value, env),
                scope: *scope,
                align: align.clone(),
            }),
            BlockStmt::AtomicRmw {
                dst,
                space,
                buf,
                elem_ty,
                index,
                value,
                op,
            } => out.push(BlockStmt::AtomicRmw {
                dst: dst.clone(),
                space: *space,
                buf: buf.clone(),
                elem_ty: *elem_ty,
                index: spec_expr(index, env),
                value: spec_expr(value, env),
                op: *op,
            }),
            BlockStmt::VecStore(v) => out.push(BlockStmt::VecStore(spec_vec_ls(v, env))),
            BlockStmt::UniformIf {
                cond,
                then_body,
                else_body,
            } => {
                let sc = spec_expr(cond, env);
                if let BlockExpr::BoolLit(b) = sc {
                    let branch = if b { then_body } else { else_body };
                    out.extend(spec_block_stmts(branch, env)?);
                } else {
                    out.push(BlockStmt::UniformIf {
                        cond: sc,
                        then_body: spec_block_stmts(then_body, env)?,
                        else_body: spec_block_stmts(else_body, env)?,
                    });
                }
            }
            BlockStmt::UniformFor {
                var,
                ty,
                start,
                end,
                step,
                unroll,
                body,
            } => out.push(BlockStmt::UniformFor {
                var: var.clone(),
                ty: *ty,
                start: spec_expr(start, env),
                end: spec_expr(end, env),
                step: spec_for_step(step, env),
                unroll: *unroll,
                body: spec_block_stmts(body, env)?,
            }),
            BlockStmt::UniformEarlyReturn { cond } => {
                let sc = spec_expr(cond, env);
                if sc != BlockExpr::BoolLit(false) {
                    out.push(BlockStmt::UniformEarlyReturn { cond: sc });
                }
            }
            BlockStmt::LanePredicated { cond, body } => {
                let sc = spec_expr(cond, env);
                if sc != BlockExpr::BoolLit(false) {
                    out.push(BlockStmt::LanePredicated {
                        cond: sc,
                        body: spec_lane_stmts(body, env)?,
                    });
                }
            }
            BlockStmt::LaneIf {
                cond,
                then_body,
                else_body,
            } => out.push(BlockStmt::LaneIf {
                cond: spec_expr(cond, env),
                then_body: spec_lane_stmts(then_body, env)?,
                else_body: spec_lane_stmts(else_body, env)?,
            }),
            BlockStmt::LaneFor {
                var,
                ty,
                start,
                end,
                step,
                unroll,
                body,
            } => out.push(BlockStmt::LaneFor {
                var: var.clone(),
                ty: *ty,
                start: spec_expr(start, env),
                end: spec_expr(end, env),
                step: spec_for_step(step, env),
                unroll: *unroll,
                body: spec_lane_stmts(body, env)?,
            }),
            BlockStmt::Sync(s) => out.push(BlockStmt::Sync(*s)),
            BlockStmt::BlockReduce {
                dst,
                op,
                value,
                scratch,
                width,
                trailing_barrier,
            } => out.push(BlockStmt::BlockReduce {
                dst: dst.clone(),
                op: *op,
                value: spec_expr(value, env),
                scratch: scratch.clone(),
                width: *width,
                trailing_barrier: *trailing_barrier,
            }),
            BlockStmt::AsyncCopy(op) => out.push(BlockStmt::AsyncCopy(spec_async_copy(op, env))),
            BlockStmt::MmaTile(mma) => out.push(BlockStmt::MmaTile(spec_mma_tile(mma, env)?)),
            BlockStmt::CopyTile(ct) => out.push(BlockStmt::CopyTile(CopyTileOp {
                label: ct.label.clone(),
                src_space: ct.src_space,
                src_buf: ct.src_buf.clone(),
                src_offset: spec_expr(&ct.src_offset, env),
                src_stride: spec_expr(&ct.src_stride, env),
                dst_space: ct.dst_space,
                dst_buf: ct.dst_buf.clone(),
                dst_offset: spec_expr(&ct.dst_offset, env),
                dst_stride: spec_expr(&ct.dst_stride, env),
                elem_ty: ct.elem_ty,
                rows: ct.rows,
                cols: ct.cols,
                swizzle: ct.swizzle,
                align: ct.align.clone(),
                row_limit: ct.row_limit.as_ref().map(|e| spec_expr(e, env)),
                col_limit: ct.col_limit.as_ref().map(|e| spec_expr(e, env)),
            })),
            BlockStmt::FragZero {
                name,
                rows,
                cols,
                elem_ty,
            } => out.push(BlockStmt::FragZero {
                name: name.clone(),
                rows: *rows,
                cols: *cols,
                elem_ty: *elem_ty,
            }),
            BlockStmt::MmaAccum(ma) => out.push(BlockStmt::MmaAccum(MmaAccumOp {
                label: ma.label.clone(),
                acc: ma.acc.clone(),
                a_buf: ma.a_buf.clone(),
                a_offset: spec_expr(&ma.a_offset, env),
                a_stride: spec_expr(&ma.a_stride, env),
                a_swizzle: ma.a_swizzle,
                a_ty: ma.a_ty,
                b_buf: ma.b_buf.clone(),
                b_offset: spec_expr(&ma.b_offset, env),
                b_stride: spec_expr(&ma.b_stride, env),
                b_swizzle: ma.b_swizzle,
                b_ty: ma.b_ty,
                b_transposed: ma.b_transposed,
                m: ma.m,
                n: ma.n,
                k: ma.k,
            })),
            BlockStmt::FragStore(fs) => {
                let guard = match &fs.guard {
                    None => None,
                    Some(MmaTailGuard::StaticallyFull) => Some(MmaTailGuard::StaticallyFull),
                    Some(MmaTailGuard::UniformGuarded {
                        guard_cond,
                        tail_fallback,
                    }) => Some(MmaTailGuard::UniformGuarded {
                        guard_cond: spec_expr(guard_cond, env),
                        tail_fallback: spec_block_stmts(tail_fallback, env)?,
                    }),
                };
                out.push(BlockStmt::FragStore(FragStoreOp {
                    label: fs.label.clone(),
                    src: fs.src.clone(),
                    dst_space: fs.dst_space,
                    dst_buf: fs.dst_buf.clone(),
                    dst_offset: spec_expr(&fs.dst_offset, env),
                    dst_stride: spec_expr(&fs.dst_stride, env),
                    m: fs.m,
                    n: fs.n,
                    dst_ty: fs.dst_ty,
                    row_limit: fs.row_limit.as_ref().map(|e| spec_expr(e, env)),
                    col_limit: fs.col_limit.as_ref().map(|e| spec_expr(e, env)),
                    guard,
                }));
            }
            BlockStmt::Pdl(p) => out.push(BlockStmt::Pdl(*p)),
            BlockStmt::Comment(c) => out.push(BlockStmt::Comment(c.clone())),
        }
    }
    Ok(out)
}

#[expect(
    clippy::too_many_lines,
    reason = "Specializes every LaneStmt variant in Pass 0."
)]
fn spec_lane_stmts(
    stmts: &[LaneStmt],
    env: &BTreeMap<String, BlockComptimeValue>,
) -> Result<Vec<LaneStmt>> {
    let mut out = Vec::with_capacity(stmts.len());
    for stmt in stmts {
        match stmt {
            LaneStmt::ComptimeIf {
                cond,
                then_body,
                else_body,
            } => {
                let c = eval_comptime_bool(&spec_expr(cond, env), env)?;
                let branch = if c { then_body } else { else_body };
                out.extend(spec_lane_stmts(branch, env)?);
            }
            LaneStmt::ComptimeFor {
                var,
                start,
                end,
                body,
            } => {
                let s = eval_comptime_u64(&spec_expr(start, env), env)?;
                let e = eval_comptime_u64(&spec_expr(end, env), env)?;
                let count = e.saturating_sub(s);
                ensure!(
                    count <= MAX_COMPTIME_UNROLL,
                    "BlockIr LaneStmt::ComptimeFor `{var}` in {s}..{e} exceeds unroll limit {MAX_COMPTIME_UNROLL}"
                );
                for idx in s..e {
                    let mut child_env = env.clone();
                    let v = u32::try_from(idx).map_or(
                        BlockComptimeValue::I64(idx.cast_signed()),
                        BlockComptimeValue::U32,
                    );
                    child_env.insert(var.clone(), v);
                    let mut iter_stmts = spec_lane_stmts(body, &child_env)?;
                    let suffix = format!("__{var}{idx}");
                    alpha_rename_lane_stmts(&mut iter_stmts, &suffix, &mut BTreeMap::new());
                    out.extend(iter_stmts);
                }
            }
            LaneStmt::Let { name, ty, expr } => out.push(LaneStmt::Let {
                name: name.clone(),
                ty: *ty,
                expr: spec_expr(expr, env),
            }),
            LaneStmt::LocalArray { name, elem_ty, len } => out.push(LaneStmt::LocalArray {
                name: name.clone(),
                elem_ty: *elem_ty,
                len: *len,
            }),
            LaneStmt::Assign { name, expr } => out.push(LaneStmt::Assign {
                name: name.clone(),
                expr: spec_expr(expr, env),
            }),
            LaneStmt::Store {
                space,
                buf,
                elem_ty,
                index,
                value,
                scope,
                align,
            } => out.push(LaneStmt::Store {
                space: *space,
                buf: buf.clone(),
                elem_ty: *elem_ty,
                index: spec_expr(index, env),
                value: spec_expr(value, env),
                scope: *scope,
                align: align.clone(),
            }),
            LaneStmt::AtomicRmw {
                dst,
                space,
                buf,
                elem_ty,
                index,
                value,
                op,
            } => out.push(LaneStmt::AtomicRmw {
                dst: dst.clone(),
                space: *space,
                buf: buf.clone(),
                elem_ty: *elem_ty,
                index: spec_expr(index, env),
                value: spec_expr(value, env),
                op: *op,
            }),
            LaneStmt::VecStore(v) => out.push(LaneStmt::VecStore(spec_vec_ls(v, env))),
            LaneStmt::If {
                cond,
                then_body,
                else_body,
            } => {
                let sc = spec_expr(cond, env);
                if let BlockExpr::BoolLit(b) = sc {
                    let branch = if b { then_body } else { else_body };
                    out.extend(spec_lane_stmts(branch, env)?);
                } else {
                    out.push(LaneStmt::If {
                        cond: sc,
                        then_body: spec_lane_stmts(then_body, env)?,
                        else_body: spec_lane_stmts(else_body, env)?,
                    });
                }
            }
            LaneStmt::For {
                var,
                ty,
                start,
                end,
                step,
                unroll,
                body,
            } => out.push(LaneStmt::For {
                var: var.clone(),
                ty: *ty,
                start: spec_expr(start, env),
                end: spec_expr(end, env),
                step: spec_for_step(step, env),
                unroll: *unroll,
                body: spec_lane_stmts(body, env)?,
            }),
            LaneStmt::Comment(c) => out.push(LaneStmt::Comment(c.clone())),
        }
    }
    Ok(out)
}

fn spec_for_step(step: &ForStep, env: &BTreeMap<String, BlockComptimeValue>) -> ForStep {
    match step {
        ForStep::Add(e) => ForStep::Add(spec_expr(e, env)),
        ForStep::Shr(s) => ForStep::Shr(*s),
    }
}

fn spec_vec_ls(v: &VecLoadStore, env: &BTreeMap<String, BlockComptimeValue>) -> VecLoadStore {
    VecLoadStore {
        label: v.label.clone(),
        space: v.space,
        buf: v.buf.clone(),
        elem_ty: v.elem_ty,
        lanes: v.lanes,
        index: spec_expr(&v.index, env),
        value: v.value.as_ref().map(|e| spec_expr(e, env)),
        align: v.align.clone(),
    }
}

fn spec_async_copy(op: &AsyncCopyOp, env: &BTreeMap<String, BlockComptimeValue>) -> AsyncCopyOp {
    match op {
        AsyncCopyOp::Copy {
            label,
            dst_shared,
            dst_index,
            src_global,
            src_index,
            bytes,
            align,
        } => AsyncCopyOp::Copy {
            label: label.clone(),
            dst_shared: dst_shared.clone(),
            dst_index: spec_expr(dst_index, env),
            src_global: src_global.clone(),
            src_index: spec_expr(src_index, env),
            bytes: *bytes,
            align: align.clone(),
        },
        AsyncCopyOp::CommitGroup => AsyncCopyOp::CommitGroup,
        AsyncCopyOp::WaitGroup { pending } => AsyncCopyOp::WaitGroup { pending: *pending },
    }
}

fn spec_mma_tile(mma: &MmaTileOp, env: &BTreeMap<String, BlockComptimeValue>) -> Result<MmaTileOp> {
    let compute = mma.compute.as_ref().map(|c| {
        Box::new(TileMmaCompute {
            c_shared: c.c_shared.clone(),
            direct_dst: c.direct_dst.as_ref().map(|d| TileMmaDirectDst {
                dst_buf: d.dst_buf.clone(),
                dst_ty: d.dst_ty,
                ldc: spec_expr(&d.ldc, env),
                c_offset: spec_expr(&d.c_offset, env),
                add_inplace: d.add_inplace,
            }),
            a_ty: c.a_ty,
            b_ty: c.b_ty,
            transpose_b: c.transpose_b,
            lda: spec_expr(&c.lda, env),
            ldb: spec_expr(&c.ldb, env),
            a_offset: spec_expr(&c.a_offset, env),
            b_offset: spec_expr(&c.b_offset, env),
            m_valid: spec_expr(&c.m_valid, env),
            n_valid: spec_expr(&c.n_valid, env),
            zero_init_c: c.zero_init_c,
        })
    });
    let tail_guard = match &mma.tail_guard {
        MmaTailGuard::StaticallyFull => MmaTailGuard::StaticallyFull,
        MmaTailGuard::UniformGuarded {
            guard_cond,
            tail_fallback,
        } => MmaTailGuard::UniformGuarded {
            guard_cond: spec_expr(guard_cond, env),
            tail_fallback: spec_block_stmts(tail_fallback, env)?,
        },
    };
    Ok(MmaTileOp {
        label: mma.label.clone(),
        m: mma.m,
        n: mma.n,
        k: mma.k,
        a_src: mma.a_src,
        b_src: mma.b_src,
        a_buf: mma.a_buf.clone(),
        b_buf: mma.b_buf.clone(),
        in_dynamic_loop: mma.in_dynamic_loop,
        compute,
        fast_body: spec_block_stmts(&mma.fast_body, env)?,
        tail_guard,
    })
}

#[expect(
    clippy::too_many_lines,
    reason = "Specializes and folds every BlockExpr variant in Pass 0."
)]
fn spec_expr(expr: &BlockExpr, env: &BTreeMap<String, BlockComptimeValue>) -> BlockExpr {
    match expr {
        BlockExpr::Var(name) => env.get(name).map_or_else(|| expr.clone(), |v| v.to_expr()),
        BlockExpr::Cast { expr, to } => BlockExpr::Cast {
            expr: Box::new(spec_expr(expr, env)),
            to: *to,
        },
        BlockExpr::CodecConvert { op, expr } => BlockExpr::CodecConvert {
            op: *op,
            expr: Box::new(spec_expr(expr, env)),
        },
        BlockExpr::Unary { op, expr } => {
            let e = spec_expr(expr, env);
            match (op, &e) {
                (BlockUnaryOp::Not, BlockExpr::BoolLit(b)) => BlockExpr::BoolLit(!b),
                (BlockUnaryOp::Neg, BlockExpr::IntLit(n, ty)) => BlockExpr::IntLit(-n, *ty),
                _ => BlockExpr::Unary {
                    op: *op,
                    expr: Box::new(e),
                },
            }
        }
        BlockExpr::Binary { op, lhs, rhs } => {
            let l = spec_expr(lhs, env);
            let r = spec_expr(rhs, env);
            if let Some(folded) = fold_const_binary(*op, &l, &r) {
                return folded;
            }
            match (*op, &l, &r) {
                (BlockBinaryOp::And, BlockExpr::BoolLit(false), _)
                | (BlockBinaryOp::And, _, BlockExpr::BoolLit(false)) => {
                    return BlockExpr::BoolLit(false);
                }
                (BlockBinaryOp::Or, BlockExpr::BoolLit(true), _)
                | (BlockBinaryOp::Or, _, BlockExpr::BoolLit(true)) => {
                    return BlockExpr::BoolLit(true);
                }
                (BlockBinaryOp::And, BlockExpr::BoolLit(true), _)
                | (BlockBinaryOp::Or, BlockExpr::BoolLit(false), _) => return r,
                (BlockBinaryOp::And, _, BlockExpr::BoolLit(true))
                | (BlockBinaryOp::Or, _, BlockExpr::BoolLit(false)) => return l,
                _ => {}
            }
            BlockExpr::Binary {
                op: *op,
                lhs: Box::new(l),
                rhs: Box::new(r),
            }
        }
        BlockExpr::Fma { a, b, c } => BlockExpr::Fma {
            a: Box::new(spec_expr(a, env)),
            b: Box::new(spec_expr(b, env)),
            c: Box::new(spec_expr(c, env)),
        },
        BlockExpr::Dot4I8 { a, b, acc } => BlockExpr::Dot4I8 {
            a: Box::new(spec_expr(a, env)),
            b: Box::new(spec_expr(b, env)),
            acc: Box::new(spec_expr(acc, env)),
        },
        BlockExpr::Select {
            cond,
            then_val,
            else_val,
        } => {
            let sc = spec_expr(cond, env);
            let st = spec_expr(then_val, env);
            let se = spec_expr(else_val, env);
            match sc {
                BlockExpr::BoolLit(true) => st,
                BlockExpr::BoolLit(false) => se,
                other => BlockExpr::Select {
                    cond: Box::new(other),
                    then_val: Box::new(st),
                    else_val: Box::new(se),
                },
            }
        }
        BlockExpr::Load {
            space,
            buf,
            elem_ty,
            index,
            scope,
            align,
        } => BlockExpr::Load {
            space: *space,
            buf: buf.clone(),
            elem_ty: *elem_ty,
            index: Box::new(spec_expr(index, env)),
            scope: *scope,
            align: align.clone(),
        },
        BlockExpr::VecLoad(v) => BlockExpr::VecLoad(Box::new(spec_vec_ls(v, env))),
        BlockExpr::VecExtract { vec, elem_ty, lane } => BlockExpr::VecExtract {
            vec: Box::new(spec_expr(vec, env)),
            elem_ty: *elem_ty,
            lane: *lane,
        },
        BlockExpr::QuantRead(q) => BlockExpr::QuantRead(Box::new(BlockQuantAccess {
            label: q.label.clone(),
            format: q.format,
            data_buf: q.data_buf.clone(),
            scale_buf: q.scale_buf.clone(),
            outer_scale: q.outer_scale.as_ref().map(|e| Box::new(spec_expr(e, env))),
            data_base: Box::new(spec_expr(&q.data_base, env)),
            scale_base: Box::new(spec_expr(&q.scale_base, env)),
            block_index: Box::new(spec_expr(&q.block_index, env)),
            n_blocks: Box::new(spec_expr(&q.n_blocks, env)),
            elem_in_block: Box::new(spec_expr(&q.elem_in_block, env)),
            decode_mode: q.decode_mode,
            predicated: q.predicated,
        })),
        BlockExpr::WarpShuffleXor { value, mask } => BlockExpr::WarpShuffleXor {
            value: Box::new(spec_expr(value, env)),
            mask: Box::new(spec_expr(mask, env)),
        },
        BlockExpr::WarpReduce { op, value } => BlockExpr::WarpReduce {
            op: *op,
            value: Box::new(spec_expr(value, env)),
        },
        _ => expr.clone(),
    }
}

fn as_const_i64(expr: &BlockExpr) -> Option<(i64, ScalarType)> {
    match expr {
        BlockExpr::IntLit(n, ty) => Some((*n, *ty)),
        BlockExpr::UIntLit(n, ty) => i64::try_from(*n).ok().map(|v| (v, *ty)),
        _ => None,
    }
}

fn fold_const_binary(op: BlockBinaryOp, lhs: &BlockExpr, rhs: &BlockExpr) -> Option<BlockExpr> {
    if let (BlockExpr::BoolLit(a), BlockExpr::BoolLit(b)) = (lhs, rhs) {
        return match op {
            BlockBinaryOp::And => Some(BlockExpr::BoolLit(*a && *b)),
            BlockBinaryOp::Or => Some(BlockExpr::BoolLit(*a || *b)),
            BlockBinaryOp::Eq => Some(BlockExpr::BoolLit(*a == *b)),
            BlockBinaryOp::Ne => Some(BlockExpr::BoolLit(*a != *b)),
            _ => None,
        };
    }
    let ((a, ty_a), (b, _)) = (as_const_i64(lhs)?, as_const_i64(rhs)?);
    let make_int = |v: i64| -> BlockExpr {
        if ty_a.is_unsigned_int() && v >= 0 {
            BlockExpr::UIntLit(v.cast_unsigned(), ty_a)
        } else {
            BlockExpr::IntLit(v, ty_a)
        }
    };
    match op {
        BlockBinaryOp::Add => Some(make_int(a.wrapping_add(b))),
        BlockBinaryOp::Sub => Some(make_int(a.wrapping_sub(b))),
        BlockBinaryOp::Mul => Some(make_int(a.wrapping_mul(b))),
        BlockBinaryOp::Div if b != 0 => Some(make_int(a / b)),
        BlockBinaryOp::Rem if b != 0 => Some(make_int(a % b)),
        BlockBinaryOp::BitAnd => Some(make_int(a & b)),
        BlockBinaryOp::BitOr => Some(make_int(a | b)),
        BlockBinaryOp::BitXor => Some(make_int(a ^ b)),
        BlockBinaryOp::Shl if (0..64).contains(&b) => {
            u32::try_from(b).ok().map(|sh| make_int(a.wrapping_shl(sh)))
        }
        BlockBinaryOp::Shr if (0..64).contains(&b) => {
            u32::try_from(b).ok().map(|sh| make_int(a.wrapping_shr(sh)))
        }
        BlockBinaryOp::Eq => Some(BlockExpr::BoolLit(a == b)),
        BlockBinaryOp::Ne => Some(BlockExpr::BoolLit(a != b)),
        BlockBinaryOp::Lt => Some(BlockExpr::BoolLit(a < b)),
        BlockBinaryOp::Le => Some(BlockExpr::BoolLit(a <= b)),
        BlockBinaryOp::Gt => Some(BlockExpr::BoolLit(a > b)),
        BlockBinaryOp::Ge => Some(BlockExpr::BoolLit(a >= b)),
        _ => None,
    }
}

fn eval_comptime_bool(
    expr: &BlockExpr,
    env: &BTreeMap<String, BlockComptimeValue>,
) -> Result<bool> {
    let folded = spec_expr(expr, env);
    match folded {
        BlockExpr::BoolLit(b) => Ok(b),
        other => bail!("ComptimeIf condition did not evaluate to a compile-time bool: {other:?}"),
    }
}

fn eval_comptime_u64(expr: &BlockExpr, env: &BTreeMap<String, BlockComptimeValue>) -> Result<u64> {
    let folded = spec_expr(expr, env);
    match folded {
        BlockExpr::UIntLit(n, _) => Ok(n),
        BlockExpr::IntLit(n, _) if n >= 0 => Ok(n.cast_unsigned()),
        other => {
            bail!("ComptimeFor bound did not evaluate to a non-negative integer: {other:?}")
        }
    }
}

/// Hygienically alpha-renames all `Let`/`LocalArray`/`BlockReduce` declarations introduced
/// within a single unrolled `ComptimeFor` iteration so repeated iterations never collide in
/// C/CUDA/Metal/GLSL/WGSL lexical scopes.
#[expect(
    clippy::too_many_lines,
    reason = "Walks all BlockStmt variants to hygienically alpha-rename iteration-local bindings."
)]
fn alpha_rename_block_stmts(
    stmts: &mut [BlockStmt],
    suffix: &str,
    renames: &mut BTreeMap<String, String>,
) {
    for stmt in stmts {
        match stmt {
            BlockStmt::Let { name, expr, .. } => {
                alpha_rename_expr(expr, renames);
                let fresh = format!("{name}{suffix}");
                renames.insert(name.clone(), fresh.clone());
                *name = fresh;
            }
            BlockStmt::LocalArray { name, .. } | BlockStmt::FragZero { name, .. } => {
                let fresh = format!("{name}{suffix}");
                renames.insert(name.clone(), fresh.clone());
                *name = fresh;
            }
            BlockStmt::Assign { name, expr } => {
                alpha_rename_expr(expr, renames);
                if let Some(fresh) = renames.get(name) {
                    *name = fresh.clone();
                }
            }
            BlockStmt::Store {
                buf, index, value, ..
            } => {
                if let Some(fresh) = renames.get(buf) {
                    *buf = fresh.clone();
                }
                alpha_rename_expr(index, renames);
                alpha_rename_expr(value, renames);
            }
            BlockStmt::AtomicRmw {
                dst,
                buf,
                index,
                value,
                ..
            } => {
                if let Some(d) = dst
                    && let Some(fresh) = renames.get(d)
                {
                    *d = fresh.clone();
                }
                if let Some(fresh) = renames.get(buf) {
                    *buf = fresh.clone();
                }
                alpha_rename_expr(index, renames);
                alpha_rename_expr(value, renames);
            }
            BlockStmt::VecStore(v) => {
                alpha_rename_expr(&mut v.index, renames);
                if let Some(val) = &mut v.value {
                    alpha_rename_expr(val, renames);
                }
            }
            BlockStmt::UniformIf {
                cond,
                then_body,
                else_body,
            } => {
                alpha_rename_expr(cond, renames);
                alpha_rename_block_stmts(then_body, suffix, &mut renames.clone());
                alpha_rename_block_stmts(else_body, suffix, &mut renames.clone());
            }
            BlockStmt::UniformFor {
                var,
                start,
                end,
                step,
                body,
                ..
            } => {
                alpha_rename_expr(start, renames);
                alpha_rename_expr(end, renames);
                if let ForStep::Add(s) = step {
                    alpha_rename_expr(s, renames);
                }
                let mut child = renames.clone();
                let fresh = format!("{var}{suffix}");
                child.insert(var.clone(), fresh.clone());
                *var = fresh;
                alpha_rename_block_stmts(body, suffix, &mut child);
            }
            BlockStmt::UniformEarlyReturn { cond } => alpha_rename_expr(cond, renames),
            BlockStmt::LanePredicated { cond, body } => {
                alpha_rename_expr(cond, renames);
                alpha_rename_lane_stmts(body, suffix, &mut renames.clone());
            }
            BlockStmt::LaneIf {
                cond,
                then_body,
                else_body,
            } => {
                alpha_rename_expr(cond, renames);
                alpha_rename_lane_stmts(then_body, suffix, &mut renames.clone());
                alpha_rename_lane_stmts(else_body, suffix, &mut renames.clone());
            }
            BlockStmt::LaneFor {
                var,
                start,
                end,
                step,
                body,
                ..
            } => {
                alpha_rename_expr(start, renames);
                alpha_rename_expr(end, renames);
                if let ForStep::Add(s) = step {
                    alpha_rename_expr(s, renames);
                }
                let mut child = renames.clone();
                let fresh = format!("{var}{suffix}");
                child.insert(var.clone(), fresh.clone());
                *var = fresh;
                alpha_rename_lane_stmts(body, suffix, &mut child);
            }
            BlockStmt::BlockReduce { dst, value, .. } => {
                alpha_rename_expr(value, renames);
                let fresh = format!("{dst}{suffix}");
                renames.insert(dst.clone(), fresh.clone());
                *dst = fresh;
            }
            BlockStmt::AsyncCopy(AsyncCopyOp::Copy {
                dst_index,
                src_index,
                ..
            }) => {
                alpha_rename_expr(dst_index, renames);
                alpha_rename_expr(src_index, renames);
            }
            BlockStmt::MmaTile(mma) => {
                if let Some(comp) = &mut mma.compute {
                    alpha_rename_expr(&mut comp.lda, renames);
                    alpha_rename_expr(&mut comp.ldb, renames);
                    alpha_rename_expr(&mut comp.a_offset, renames);
                    alpha_rename_expr(&mut comp.b_offset, renames);
                    alpha_rename_expr(&mut comp.m_valid, renames);
                    alpha_rename_expr(&mut comp.n_valid, renames);
                    if let Some(d) = &mut comp.direct_dst {
                        alpha_rename_expr(&mut d.ldc, renames);
                        alpha_rename_expr(&mut d.c_offset, renames);
                    }
                }
                alpha_rename_block_stmts(&mut mma.fast_body, suffix, &mut renames.clone());
                if let MmaTailGuard::UniformGuarded {
                    guard_cond,
                    tail_fallback,
                } = &mut mma.tail_guard
                {
                    alpha_rename_expr(guard_cond, renames);
                    alpha_rename_block_stmts(tail_fallback, suffix, &mut renames.clone());
                }
            }
            BlockStmt::CopyTile(ct) => {
                alpha_rename_expr(&mut ct.src_offset, renames);
                alpha_rename_expr(&mut ct.src_stride, renames);
                alpha_rename_expr(&mut ct.dst_offset, renames);
                alpha_rename_expr(&mut ct.dst_stride, renames);
                if let Some(rl) = &mut ct.row_limit {
                    alpha_rename_expr(rl, renames);
                }
                if let Some(cl) = &mut ct.col_limit {
                    alpha_rename_expr(cl, renames);
                }
            }
            BlockStmt::MmaAccum(ma) => {
                if let Some(mapped) = renames.get(&ma.acc) {
                    ma.acc.clone_from(mapped);
                }
                alpha_rename_expr(&mut ma.a_offset, renames);
                alpha_rename_expr(&mut ma.a_stride, renames);
                alpha_rename_expr(&mut ma.b_offset, renames);
                alpha_rename_expr(&mut ma.b_stride, renames);
            }
            BlockStmt::FragStore(fs) => {
                if let Some(mapped) = renames.get(&fs.src) {
                    fs.src.clone_from(mapped);
                }
                alpha_rename_expr(&mut fs.dst_offset, renames);
                alpha_rename_expr(&mut fs.dst_stride, renames);
                if let Some(rl) = &mut fs.row_limit {
                    alpha_rename_expr(rl, renames);
                }
                if let Some(cl) = &mut fs.col_limit {
                    alpha_rename_expr(cl, renames);
                }
                if let Some(MmaTailGuard::UniformGuarded {
                    guard_cond,
                    tail_fallback,
                }) = &mut fs.guard
                {
                    alpha_rename_expr(guard_cond, renames);
                    alpha_rename_block_stmts(tail_fallback, suffix, &mut renames.clone());
                }
            }
            BlockStmt::Sync(_)
            | BlockStmt::AsyncCopy(AsyncCopyOp::CommitGroup | AsyncCopyOp::WaitGroup { .. })
            | BlockStmt::Pdl(_)
            | BlockStmt::Comment(_)
            | BlockStmt::ComptimeIf { .. }
            | BlockStmt::ComptimeFor { .. } => {}
        }
    }
}

fn alpha_rename_lane_stmts(
    stmts: &mut [LaneStmt],
    suffix: &str,
    renames: &mut BTreeMap<String, String>,
) {
    for stmt in stmts {
        match stmt {
            LaneStmt::Let { name, expr, .. } => {
                alpha_rename_expr(expr, renames);
                let fresh = format!("{name}{suffix}");
                renames.insert(name.clone(), fresh.clone());
                *name = fresh;
            }
            LaneStmt::LocalArray { name, .. } => {
                let fresh = format!("{name}{suffix}");
                renames.insert(name.clone(), fresh.clone());
                *name = fresh;
            }
            LaneStmt::Assign { name, expr } => {
                alpha_rename_expr(expr, renames);
                if let Some(fresh) = renames.get(name) {
                    *name = fresh.clone();
                }
            }
            LaneStmt::Store {
                buf, index, value, ..
            } => {
                if let Some(fresh) = renames.get(buf) {
                    *buf = fresh.clone();
                }
                alpha_rename_expr(index, renames);
                alpha_rename_expr(value, renames);
            }
            LaneStmt::AtomicRmw {
                dst,
                buf,
                index,
                value,
                ..
            } => {
                if let Some(d) = dst
                    && let Some(fresh) = renames.get(d)
                {
                    *d = fresh.clone();
                }
                if let Some(fresh) = renames.get(buf) {
                    *buf = fresh.clone();
                }
                alpha_rename_expr(index, renames);
                alpha_rename_expr(value, renames);
            }
            LaneStmt::VecStore(v) => {
                alpha_rename_expr(&mut v.index, renames);
                if let Some(val) = &mut v.value {
                    alpha_rename_expr(val, renames);
                }
            }
            LaneStmt::If {
                cond,
                then_body,
                else_body,
            } => {
                alpha_rename_expr(cond, renames);
                alpha_rename_lane_stmts(then_body, suffix, &mut renames.clone());
                alpha_rename_lane_stmts(else_body, suffix, &mut renames.clone());
            }
            LaneStmt::For {
                var,
                start,
                end,
                step,
                body,
                ..
            } => {
                alpha_rename_expr(start, renames);
                alpha_rename_expr(end, renames);
                if let ForStep::Add(s) = step {
                    alpha_rename_expr(s, renames);
                }
                let mut child = renames.clone();
                let fresh = format!("{var}{suffix}");
                child.insert(var.clone(), fresh.clone());
                *var = fresh;
                alpha_rename_lane_stmts(body, suffix, &mut child);
            }
            LaneStmt::Comment(_) | LaneStmt::ComptimeIf { .. } | LaneStmt::ComptimeFor { .. } => {}
        }
    }
}

fn alpha_rename_expr(expr: &mut BlockExpr, renames: &BTreeMap<String, String>) {
    match expr {
        BlockExpr::Var(name) => {
            if let Some(fresh) = renames.get(name) {
                *name = fresh.clone();
            }
        }
        BlockExpr::Load { buf, index, .. } => {
            if let Some(fresh) = renames.get(buf) {
                *buf = fresh.clone();
            }
            alpha_rename_expr(index, renames);
        }
        BlockExpr::VecLoad(v) => alpha_rename_expr(&mut v.index, renames),
        BlockExpr::VecExtract { vec, .. } => alpha_rename_expr(vec, renames),
        BlockExpr::Cast { expr, .. }
        | BlockExpr::CodecConvert { expr, .. }
        | BlockExpr::Unary { expr, .. }
        | BlockExpr::WarpReduce { value: expr, .. } => alpha_rename_expr(expr, renames),
        BlockExpr::Binary { lhs, rhs, .. } => {
            alpha_rename_expr(lhs, renames);
            alpha_rename_expr(rhs, renames);
        }
        BlockExpr::Fma { a, b, c } | BlockExpr::Dot4I8 { a, b, acc: c } => {
            alpha_rename_expr(a, renames);
            alpha_rename_expr(b, renames);
            alpha_rename_expr(c, renames);
        }
        BlockExpr::Select {
            cond,
            then_val,
            else_val,
        } => {
            alpha_rename_expr(cond, renames);
            alpha_rename_expr(then_val, renames);
            alpha_rename_expr(else_val, renames);
        }
        BlockExpr::WarpShuffleXor { value, mask } => {
            alpha_rename_expr(value, renames);
            alpha_rename_expr(mask, renames);
        }
        BlockExpr::QuantRead(q) => {
            alpha_rename_expr(&mut q.block_index, renames);
            alpha_rename_expr(&mut q.n_blocks, renames);
        }
        BlockExpr::BoolLit(_)
        | BlockExpr::IntLit(_, _)
        | BlockExpr::UIntLit(_, _)
        | BlockExpr::FloatLit(_, _)
        | BlockExpr::Builtin(_) => {}
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dsl::{
        abi::{KernelAbi, KernelAbiParam, ScalarParam},
        block_dsl::{
            comptime_for, comptime_if, l_assign, l_comptime_for, l_comptime_if, l_let_f32,
            l_let_u32, l_store_global, l_store_shared, lane_pred, let_u32, load_global,
            load_shared, mk_kernel, shared_lut_f16, sync_cta, tid_x, tile_mma_shared, u32_lit, var,
        },
        block_ir::{LaunchGeometry, SharedAlloc},
        block_passes::{BlockPassError, run_block_passes, verify_uniformity},
        emit_block_cpu::emit_block_kernel_cpu,
        emit_block_cuda::emit_block_kernel_cuda,
        emit_block_keel::emit_block_kernel_keel,
        emit_block_l0::emit_block_kernel_l0,
        emit_block_metal::emit_block_kernel_metal,
        emit_block_vulkan::emit_block_kernel_vulkan,
        emit_block_wgsl::emit_block_kernel_wgsl,
        eval_block_ir::{EvalPrecision, EvalScalar, eval_block_ir},
        memory_model::AccessScope,
        scalar_codec::f64_to_f16,
        spec::{ArgRole, KernelArgSpec, MemLayout, QuantEncoding},
    };

    const NVFP4_LUT: [f64; 16] = [
        0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
    ];

    #[expect(
        clippy::too_many_lines,
        reason = "Builds a realistic NVFP4 tile GEMM BlockKernel exercising all three Phase 3 pillars."
    )]
    fn make_phase3_tile_gemm_kernel() -> BlockKernel {
        let mk_buf = |name: &str, role: ArgRole, encoding: QuantEncoding, read_only: bool| {
            KernelAbiParam::Buffer(KernelArgSpec {
                name: name.to_owned(),
                role,
                encoding,
                layout: MemLayout::RowMajor,
                read_only,
                shape: None,
            })
        };
        let abi = KernelAbi {
            params: vec![
                mk_buf("a_in", ArgRole::ActivationIn, QuantEncoding::F16, true),
                mk_buf("w_packed", ArgRole::ReadOnlyWeight, QuantEncoding::U8, true),
                mk_buf("bias", ArgRole::ReadOnlyWeight, QuantEncoding::F32, true),
                mk_buf("c_out", ArgRole::Output, QuantEncoding::F32, false),
                KernelAbiParam::Scalar(ScalarParam::new("k_dim", QuantEncoding::U32)),
            ],
        };

        // Shared memory layout:
        //   tg_lut: 16 x f16 (32 B, offset 0) — statically initialized NVFP4 E2M1 table
        //   s_a:    16 * 32 x f16 (1024 B, offset 64)
        //   s_b:    16 * 32 x f16 (1024 B, offset 1088)
        //   s_c:    16 * 16 x f32 (1024 B, offset 2112)
        let shared = vec![
            shared_lut_f16("tg_lut", 0, NVFP4_LUT),
            SharedAlloc::new("s_a", ScalarType::F16, 16 * 32, 64),
            SharedAlloc::new("s_b", ScalarType::F16, 16 * 32, 1088),
            SharedAlloc::new("s_c", ScalarType::F32, 16 * 16, 2112),
        ];

        // 128 threads cooperatively stage 16x32=512 elements (4 elements per thread) per K tile.
        let body = vec![
            let_u32("t", tid_x()),
            comptime_for(
                "kt",
                u32_lit(0),
                var("K_TILES"),
                vec![
                    // Stage A tile (16x32 f16) and dequantize B tile (16x32 NVFP4 -> f16 via tg_lut)
                    lane_pred(
                        var("t").lt(u32_lit(128)),
                        vec![l_comptime_for(
                            "s",
                            u32_lit(0),
                            u32_lit(4),
                            vec![
                                l_let_u32("idx", var("t") + var("s") * u32_lit(128)),
                                l_let_u32("r", var("idx") / u32_lit(32)),
                                l_let_u32("c", var("idx") % u32_lit(32)),
                                l_let_u32("k_col", var("kt") * u32_lit(32) + var("c")),
                                l_store_shared(
                                    "s_a",
                                    ScalarType::F16,
                                    var("idx"),
                                    load_global(
                                        "a_in",
                                        ScalarType::F16,
                                        var("r") * var("k_dim") + var("k_col"),
                                    ),
                                    AccessScope::DisjointPerLane,
                                ),
                                // Unpack nibble from w_packed[r * (k_dim/2) + (k_col >> 1)]
                                l_let_u32(
                                    "b_byte",
                                    load_global(
                                        "w_packed",
                                        ScalarType::U8,
                                        var("r") * (var("k_dim") >> u32_lit(1))
                                            + (var("k_col") >> u32_lit(1)),
                                    )
                                    .to_u32(),
                                ),
                                l_let_u32(
                                    "nib",
                                    (var("b_byte") >> ((var("k_col") & u32_lit(1)) << u32_lit(2)))
                                        & u32_lit(15),
                                ),
                                l_store_shared(
                                    "s_b",
                                    ScalarType::F16,
                                    var("idx"),
                                    load_shared(
                                        "tg_lut",
                                        ScalarType::F16,
                                        var("nib"),
                                        AccessScope::CrossWarp,
                                    ),
                                    AccessScope::DisjointPerLane,
                                ),
                            ],
                        )],
                    ),
                    sync_cta(),
                    // Tile MMA: kt == 0 zero-inits s_c, kt > 0 accumulates into s_c
                    comptime_if(
                        var("kt").eq_val(u32_lit(0)),
                        vec![tile_mma_shared(
                            "nvfp4_tile_init",
                            16,
                            16,
                            32,
                            "s_a",
                            ScalarType::F16,
                            "s_b",
                            ScalarType::F16,
                            "s_c",
                            true,
                            true,
                        )],
                        vec![tile_mma_shared(
                            "nvfp4_tile_acc",
                            16,
                            16,
                            32,
                            "s_a",
                            ScalarType::F16,
                            "s_b",
                            ScalarType::F16,
                            "s_c",
                            true,
                            false,
                        )],
                    ),
                    sync_cta(),
                ],
            ),
            // Write out 16x16=256 f32 results (2 elements per thread), optionally adding bias via ComptimeIf
            lane_pred(
                var("t").lt(u32_lit(128)),
                vec![l_comptime_for(
                    "out_s",
                    u32_lit(0),
                    u32_lit(2),
                    vec![
                        l_let_u32("oi", var("t") + var("out_s") * u32_lit(128)),
                        l_let_f32(
                            "val",
                            load_shared("s_c", ScalarType::F32, var("oi"), AccessScope::CrossWarp),
                        ),
                        l_comptime_if(
                            var("ADD_BIAS"),
                            vec![l_assign(
                                "val",
                                var("val")
                                    + load_global("bias", ScalarType::F32, var("oi") % u32_lit(16)),
                            )],
                            vec![],
                        ),
                        l_store_global("c_out", ScalarType::F32, var("oi"), var("val")),
                    ],
                )],
            ),
        ];

        mk_kernel(
            "laminar_phase3_nvfp4_mma_demo",
            abi,
            LaunchGeometry {
                block_dim: [128, 1, 1],
                default_grid: [1, 1, 1],
                cluster_size: 1,
                min_blocks_per_sm: 1,
            },
            shared,
            body,
        )
    }

    #[test]
    fn pass0_rejects_unbound_comptime_and_pass1_rejects_unspecialized() {
        let kernel = make_phase3_tile_gemm_kernel();
        assert!(has_unspecialized_comptime(&kernel));

        // Direct Pass 1 call on unspecialized kernel must fail with UnspecializedComptime.
        let err =
            verify_uniformity(&kernel).expect_err("Pass 1 must reject unspecialized comptime");
        assert!(matches!(err, BlockPassError::UnspecializedComptime { .. }));

        // Pass 0 with missing K_TILES must return clear error.
        let err = specialize_block_kernel(&kernel, &BTreeMap::new())
            .expect_err("Pass 0 must reject unbound K_TILES");
        assert!(err.to_string().contains("ComptimeFor"));
    }

    #[test]
    fn pass4_rejects_oversized_shared_init_and_missing_mma_barrier() {
        let abi = KernelAbi { params: vec![] };
        let mut bad_init = mk_kernel(
            "bad_init",
            abi.clone(),
            LaunchGeometry {
                block_dim: [32, 1, 1],
                default_grid: [1, 1, 1],
                cluster_size: 1,
                min_blocks_per_sm: 1,
            },
            vec![SharedAlloc {
                name: "s_lut".to_owned(),
                elem_ty: ScalarType::F16,
                count: 4,
                offset_bytes: 0,
                align_bytes: 16,
                init_values: Some(vec![0.0; 8]),
            }],
            vec![],
        );
        let err = run_block_passes(&mut bad_init).expect_err("must reject init_values > count");
        assert!(matches!(err, BlockPassError::InvalidSharedInit { .. }));

        // Missing barrier between shared write to s_a and TileMma reading s_a must fail Pass 4!
        let mut racy_mma = mk_kernel(
            "racy_mma",
            abi,
            LaunchGeometry {
                block_dim: [128, 1, 1],
                default_grid: [1, 1, 1],
                cluster_size: 1,
                min_blocks_per_sm: 1,
            },
            vec![
                SharedAlloc::new("s_a", ScalarType::F16, 16 * 16, 0),
                SharedAlloc::new("s_b", ScalarType::F16, 16 * 16, 512),
                SharedAlloc::new("s_c", ScalarType::F32, 16 * 16, 1024),
            ],
            vec![
                lane_pred(
                    tid_x().lt(u32_lit(128)),
                    vec![l_store_shared(
                        "s_a",
                        ScalarType::F16,
                        tid_x(),
                        BlockExpr::f16_lit(1.0),
                        AccessScope::CrossWarp,
                    )],
                ),
                // Deliberately missing sync_cta() before MmaTile!
                tile_mma_shared(
                    "racy",
                    16,
                    16,
                    16,
                    "s_a",
                    ScalarType::F16,
                    "s_b",
                    ScalarType::F16,
                    "s_c",
                    true,
                    true,
                ),
            ],
        );
        let err = run_block_passes(&mut racy_mma)
            .expect_err("Pass 4 must catch missing barrier before TileMma");
        assert!(matches!(err, BlockPassError::MemoryModelViolation { .. }));
    }

    #[test]
    #[expect(
        clippy::many_single_char_names,
        reason = "Standard matrix dimensions (m, n, k, r, c) across 7-backend emission and oracle checks."
    )]
    fn phase3_full_pipeline_passes_oracle_and_emits_all_7_backends() {
        let raw = make_phase3_tile_gemm_kernel();
        let mut env = BTreeMap::new();
        env.insert("K_TILES".to_owned(), BlockComptimeValue::U32(2));
        env.insert("ADD_BIAS".to_owned(), BlockComptimeValue::Bool(true));

        let mut kernel = specialize_block_kernel(&raw, &env).expect("Pass 0 specialize");
        assert!(!has_unspecialized_comptime(&kernel));

        let report = run_block_passes(&mut kernel).expect("Passes 1-4 verify");
        assert_eq!(report.checked_mma_ops, 2);

        // Build deterministic inputs: A[16, 64] f16, W_packed[16, 32] NVFP4, bias[16] f32.
        let (m, n, k) = (16usize, 16usize, 64usize);
        let mut a_bytes = vec![0u8; m * k * 2];
        let mut a_f64 = vec![0.0f64; m * k];
        for r in 0..m {
            for c in 0..k {
                let v = (((r * 7 + c * 3) % 13) as f64 - 6.0) * 0.25;
                let h = f64_to_f16(v);
                a_bytes[(r * k + c) * 2..(r * k + c) * 2 + 2].copy_from_slice(&h.to_le_bytes());
                a_f64[r * k + c] = v;
            }
        }
        let mut w_bytes = vec![0u8; n * (k / 2)];
        let mut b_f64 = vec![0.0f64; n * k];
        for r in 0..n {
            for kb in 0..(k / 2) {
                let lo = ((r * 5 + kb * 3) % 16) as u8;
                let hi = ((r * 11 + kb * 7 + 1) % 16) as u8;
                w_bytes[r * (k / 2) + kb] = lo | (hi << 4);
                b_f64[r * k + kb * 2] = NVFP4_LUT[lo as usize];
                b_f64[r * k + kb * 2 + 1] = NVFP4_LUT[hi as usize];
            }
        }
        let bias_f32: Vec<f32> = (0..n).map(|i| (i as f32) * 0.125 - 0.5).collect();
        let mut bias_bytes = Vec::with_capacity(n * 4);
        for &b in &bias_f32 {
            bias_bytes.extend_from_slice(&b.to_le_bytes());
        }

        // Run eval_block_ir in both F64 and F32 precision and compare against direct FP64 math.
        for prec in [EvalPrecision::F64, EvalPrecision::F32] {
            let mut c_out = vec![0u8; m * n * 4];
            eval_block_ir(
                &kernel,
                &mut [
                    &mut a_bytes.clone(),
                    &mut w_bytes.clone(),
                    &mut bias_bytes.clone(),
                    &mut c_out,
                ],
                &[EvalScalar::U32(k as u32)],
                [1, 1, 1],
                [128, 1, 1],
                prec,
            )
            .expect("eval_block_ir");

            for r in 0..m {
                for c in 0..n {
                    let mut ref_v = f64::from(bias_f32[c]);
                    for kk in 0..k {
                        ref_v += a_f64[r * k + kk] * b_f64[c * k + kk];
                    }
                    let got = f64::from(f32::from_le_bytes(
                        c_out[(r * n + c) * 4..(r * n + c) * 4 + 4]
                            .try_into()
                            .unwrap(),
                    ));
                    assert!(
                        (got - ref_v).abs() < 1e-4,
                        "mismatch at ({r},{c}) prec={prec:?}: got={got} ref={ref_v}"
                    );
                }
            }
        }

        // Emit across all 7 BlockIr backends and check key Phase 3 lowered constructs.
        let mut msl = String::new();
        emit_block_kernel_metal(&mut msl, &kernel);
        assert!(msl.contains("constexpr half _lam_init_tg_lut[16]"));
        assert!(msl.contains("mpp::tensor_ops::matmul2d_descriptor"));
        assert!(msl.contains("execution_simdgroups<4>"));
        assert!(!msl.contains("K_TILES"));
        assert!(!msl.contains("ADD_BIAS"));

        let mut cuda = String::new();
        emit_block_kernel_cuda(&mut cuda, &kernel, false, false);
        assert!(cuda.contains("static constexpr float _lam_init_tg_lut[16]"));
        assert!(cuda.contains("__syncthreads();"));
        assert!(cuda.contains("fmaf("));

        let mut vk = String::new();
        emit_block_kernel_vulkan(&mut vk, &kernel);
        assert!(vk.contains("const uint16_t _lam_init_tg_lut[16]"));
        assert!(vk.contains("memoryBarrierShared();"));
        assert!(vk.contains("fma("));

        let mut l0 = String::new();
        emit_block_kernel_l0(&mut l0, &kernel);
        assert!(l0.contains("const half _lam_init_tg_lut[16]"));
        assert!(l0.contains("barrier(CLK_LOCAL_MEM_FENCE);"));

        let mut wgsl = String::new();
        emit_block_kernel_wgsl(&mut wgsl, &kernel);
        assert!(wgsl.contains("let _lam_init_tg_lut = array<u32, 16>"));
        assert!(wgsl.contains("workgroupBarrier();"));

        let mut cpp = String::new();
        emit_block_kernel_cpu(&mut cpp, &kernel, ["1u", "1u", "1u"]);
        assert!(cpp.contains("uint16_t tg_lut[16] = {"));
        assert!(cpp.contains("std::fma("));

        let keel = emit_block_kernel_keel(&kernel, &report);
        assert!(keel.contains("func @laminar_phase3_nvfp4_mma_demo"));
    }
}
