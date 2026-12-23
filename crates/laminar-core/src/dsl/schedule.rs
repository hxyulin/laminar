//! Hardware schedule specification, architecture adaptation, and invariant validator.
//!
//! Enforces real hardware constraints across NVIDIA Ada (`sm_89`), NVIDIA Blackwell (`sm_120a`),
//! Apple Silicon Metal, Vulkan cooperative-matrix GPUs, and CPU SIMD targets (AVX-512, AVX2,
//! ARM NEON).

use std::{fmt, str::FromStr};

use anyhow::{bail, ensure};
use serde::{Deserialize, Serialize};

use crate::dsl::{
    block_ir::MemSpace,
    spec::{KernelBody, QuantEncoding},
    tiled_gemm_ir::TiledGemmSwizzle,
};

/// Maximum dynamic shared memory per CTA on NVIDIA Turing (`sm_75`, 64 KiB).
pub const CUDA_SM75_MAX_SMEM_BYTES: usize = 64 * 1024;

/// Maximum dynamic shared memory per CTA on NVIDIA Ampere Datacenter (`sm_80`, A100, 163 KiB).
pub const CUDA_SM80_MAX_SMEM_BYTES: usize = 163 * 1024;

/// Maximum dynamic shared memory per CTA on NVIDIA Ampere/Ada/Blackwell consumer/desktop SKUs (`sm_86`/`sm_89`/`sm_120a`/`sm_121a`, 99 KiB).
pub const CUDA_MAX_SMEM_BYTES: usize = 99 * 1024;

/// Maximum dynamic shared memory per CTA on NVIDIA Hopper (`sm_90a`, H100/H200, 227 KiB).
pub const CUDA_SM90_MAX_SMEM_BYTES: usize = 227 * 1024;

/// Maximum threadgroup memory on Apple Silicon Metal GPUs (32 KiB).
pub const METAL_MAX_SMEM_BYTES: usize = 32 * 1024;

/// Conservative portable shared memory budget for Vulkan compute workgroups (48 KiB).
pub const VULKAN_MAX_SMEM_BYTES: usize = 48 * 1024;

/// Portable guaranteed workgroup storage size under WebGPU WGSL 1.0 (16 KiB).
pub const WEBGPU_MAX_SMEM_BYTES: usize = 16 * 1024;

/// Supported lowering targets for the Tile-Schedule Kernel DSL.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum TargetArch {
    /// NVIDIA Turing (`sm_75`, RTX 2080 Ti / Titan RTX / T4): F16 `m16n8k8` & INT8 `m8n8k16` TC, no BF16, no `cp.async`.
    CudaSm75,
    /// NVIDIA Ampere Datacenter (`sm_80`, A100 / A30): BF16/F16 `m16n8k16`, INT8 `m16n8k32`, `cp.async`, 163 KiB SMEM, no FP8 TC.
    CudaSm80,
    /// NVIDIA Ampere Consumer/Workstation (`sm_86`, RTX 3090 / 3080 / A6000): BF16/F16 `m16n8k16`, INT8 `m16n8k32`, `cp.async`, 99 KiB SMEM.
    CudaSm86,
    /// NVIDIA Ada Lovelace (`sm_89`, RTX 40-series): FP8 TC, no PDL, no TMA, no clusters, no FP4 MMA.
    CudaSm89,
    /// NVIDIA Hopper (`sm_90a`, H100 / H200): WGMMA, TMA, clusters, PDL, FP8 TC, 227 KiB SMEM, no FP4 MMA.
    CudaSm90a,
    /// NVIDIA Blackwell (`sm_120a`, RTX 50-series / RTX PRO Blackwell): PDL, TMA, clusters, FP4/FP8 MMA.
    CudaSm120a,
    /// NVIDIA Blackwell GB10 (`sm_121a`, DGX Spark, 48 SMs, unified LPDDR5X): PDL, TMA, portable clusters (<=8), FP4/FP8 MMA, no cluster16.
    CudaSm121a,
    /// AMD RDNA 4 (`gfx1201`, RX 9070 XT): native ROCm/HIP `wave32`, BF16/FP8 `16x16x16` WMMA, 64 KiB LDS.
    RocmGfx1201,
    /// Apple Silicon Metal 3.x (`simdgroup_matrix` + `simd_sum`).
    Metal,
    /// Vulkan 1.3 / GLSL 4.60 (`GL_KHR_shader_subgroup_arithmetic` + `GL_KHR_cooperative_matrix`).
    VulkanCoopMat,
    /// Intel Level Zero / OpenCL-C 2.0 (`cl_intel_subgroups` -> SPIR-V).
    LevelZero,
    /// WebGPU WGSL 1.0 compute shaders (portable browser + native `wgpu`).
    WebGpu,
    /// WebGL2 (`#version 300 es`) texture-packed fragment-compute shaders.
    WebGl2,
    /// x86-64 AVX-512F/VL C++20 SIMD target.
    CpuAvx512,
    /// x86-64 AVX2 + FMA C++20 SIMD target.
    CpuAvx2,
    /// AArch64 ARM NEON C++20 SIMD target.
    CpuNeon,
}

impl TargetArch {
    /// All supported target architectures in canonical order.
    pub const ALL: [Self; 16] = [
        Self::CudaSm75,
        Self::CudaSm80,
        Self::CudaSm86,
        Self::CudaSm89,
        Self::CudaSm90a,
        Self::CudaSm120a,
        Self::CudaSm121a,
        Self::RocmGfx1201,
        Self::Metal,
        Self::VulkanCoopMat,
        Self::LevelZero,
        Self::WebGpu,
        Self::WebGl2,
        Self::CpuAvx512,
        Self::CpuAvx2,
        Self::CpuNeon,
    ];

    /// Canonical CLI/JSON identifier.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::CudaSm75 => "cuda-sm75",
            Self::CudaSm80 => "cuda-sm80",
            Self::CudaSm86 => "cuda-sm86",
            Self::CudaSm89 => "cuda-sm89",
            Self::CudaSm90a => "cuda-sm90a",
            Self::CudaSm120a => "cuda-sm120a",
            Self::CudaSm121a => "cuda-sm121a",
            Self::RocmGfx1201 => "rocm-gfx1201",
            Self::Metal => "metal",
            Self::VulkanCoopMat => "vulkan",
            Self::LevelZero => "level-zero",
            Self::WebGpu => "webgpu",
            Self::WebGl2 => "webgl2",
            Self::CpuAvx512 => "cpu-avx512",
            Self::CpuAvx2 => "cpu-avx2",
            Self::CpuNeon => "cpu-neon",
        }
    }

    /// Returns `true` if this target lowers to CUDA C++.
    #[must_use]
    pub const fn is_cuda(self) -> bool {
        matches!(
            self,
            Self::CudaSm75
                | Self::CudaSm80
                | Self::CudaSm86
                | Self::CudaSm89
                | Self::CudaSm90a
                | Self::CudaSm120a
                | Self::CudaSm121a
        )
    }

    /// Returns `true` if this target lowers to AMD ROCm / HIP C++.
    #[must_use]
    pub const fn is_rocm(self) -> bool {
        matches!(self, Self::RocmGfx1201)
    }

    /// `hipcc --offload-arch=<flag>` target string for ROCm architectures.
    #[must_use]
    pub const fn rocm_arch_flag(self) -> Option<&'static str> {
        match self {
            Self::RocmGfx1201 => Some("gfx1201"),
            _ => None,
        }
    }

    /// Numeric CUDA compute capability (`75`, `80`, `86`, `89`, `90`, `120`, `121`), if CUDA.
    #[must_use]
    pub const fn cuda_sm_num(self) -> Option<u32> {
        match self {
            Self::CudaSm75 => Some(75),
            Self::CudaSm80 => Some(80),
            Self::CudaSm86 => Some(86),
            Self::CudaSm89 => Some(89),
            Self::CudaSm90a => Some(90),
            Self::CudaSm120a => Some(120),
            Self::CudaSm121a => Some(121),
            _ => None,
        }
    }

    /// `nvcc -arch=<flag>` target string for CUDA architectures.
    #[must_use]
    pub const fn cuda_arch_flag(self) -> Option<&'static str> {
        match self {
            Self::CudaSm75 => Some("sm_75"),
            Self::CudaSm80 => Some("sm_80"),
            Self::CudaSm86 => Some("sm_86"),
            Self::CudaSm89 => Some("sm_89"),
            Self::CudaSm90a => Some("sm_90a"),
            Self::CudaSm120a => Some("sm_120a"),
            Self::CudaSm121a => Some("sm_121a"),
            _ => None,
        }
    }

    /// Returns `true` if this CUDA architecture supports `cp.async`, BF16 MMA, `m16n8k16`, and L2 eviction policy (`sm_80+`).
    #[must_use]
    pub const fn has_ampere_isa(self) -> bool {
        matches!(
            self,
            Self::CudaSm80
                | Self::CudaSm86
                | Self::CudaSm89
                | Self::CudaSm90a
                | Self::CudaSm120a
                | Self::CudaSm121a
        )
    }

    /// Returns `true` if this architecture supports native FP8 matrix instructions (`sm_89+` or `gfx1201`).
    #[must_use]
    pub const fn has_fp8_mma(self) -> bool {
        matches!(
            self,
            Self::CudaSm89
                | Self::CudaSm90a
                | Self::CudaSm120a
                | Self::CudaSm121a
                | Self::RocmGfx1201
        )
    }

    /// Returns `true` if this CUDA architecture supports PDL, TMA, and thread-block clusters (`sm_90a+`).
    #[must_use]
    pub const fn has_hopper_isa(self) -> bool {
        matches!(self, Self::CudaSm90a | Self::CudaSm120a | Self::CudaSm121a)
    }

    /// Returns `true` if this CUDA architecture supports Hopper WGMMA (`sm_90a`).
    #[must_use]
    pub const fn has_wgmma(self) -> bool {
        matches!(self, Self::CudaSm90a)
    }

    /// Returns `true` if this CUDA architecture supports Blackwell block-scaled FP4/MXFP8 MMA (`sm_120a`/`sm_121a`).
    #[must_use]
    pub const fn has_blackwell_fp4(self) -> bool {
        matches!(self, Self::CudaSm120a | Self::CudaSm121a)
    }

    /// Returns `true` if this CUDA architecture supports non-portable 16-CTA clusters (`SIPHON_CLUSTER16`).
    ///
    /// True for GB202 (`sm_120a`, 16 SMs/GPC) and false for GB10 (`sm_121a`, 48 SMs) and all other architectures.
    #[must_use]
    pub const fn supports_cluster16(self) -> bool {
        matches!(self, Self::CudaSm120a)
    }

    /// Returns `true` if this target lowers to host CPU C++20 SIMD.
    #[must_use]
    pub const fn is_cpu(self) -> bool {
        matches!(self, Self::CpuAvx512 | Self::CpuAvx2 | Self::CpuNeon)
    }

    /// Maximum on-chip shared/threadgroup memory budget in bytes, if applicable.
    #[must_use]
    pub const fn max_smem_bytes(self) -> Option<usize> {
        match self {
            Self::CudaSm75 => Some(CUDA_SM75_MAX_SMEM_BYTES),
            Self::CudaSm80 => Some(CUDA_SM80_MAX_SMEM_BYTES),
            Self::CudaSm86 | Self::CudaSm89 | Self::CudaSm120a | Self::CudaSm121a => {
                Some(CUDA_MAX_SMEM_BYTES)
            }
            Self::CudaSm90a => Some(CUDA_SM90_MAX_SMEM_BYTES),
            Self::Metal => Some(METAL_MAX_SMEM_BYTES),
            Self::RocmGfx1201 | Self::VulkanCoopMat | Self::LevelZero => {
                Some(VULKAN_MAX_SMEM_BYTES)
            }
            Self::WebGpu => Some(WEBGPU_MAX_SMEM_BYTES),
            Self::WebGl2 | Self::CpuAvx512 | Self::CpuAvx2 | Self::CpuNeon => None,
        }
    }

    /// Default source file extension for emitted kernels.
    #[must_use]
    pub const fn file_ext(self) -> &'static str {
        if self.is_cuda() {
            "cu"
        } else {
            match self {
                Self::RocmGfx1201 => "hip",
                Self::Metal => "metal",
                Self::VulkanCoopMat => "comp",
                Self::LevelZero => "cl",
                Self::WebGpu => "wgsl",
                Self::WebGl2 => "glsl",
                Self::CpuAvx512 | Self::CpuAvx2 | Self::CpuNeon => "cpp",
                _ => "cu",
            }
        }
    }
}

impl fmt::Display for TargetArch {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for TargetArch {
    type Err = anyhow::Error;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.trim().to_ascii_lowercase().as_str() {
            "cuda-sm75" | "sm_75" | "sm75" | "turing" => Ok(Self::CudaSm75),
            "cuda-sm80" | "sm_80" | "sm80" | "ampere" | "a100" => Ok(Self::CudaSm80),
            "cuda-sm86" | "sm_86" | "sm86" | "ampere-geforce" | "3090" => Ok(Self::CudaSm86),
            "cuda-sm89" | "sm_89" | "sm89" | "ada" => Ok(Self::CudaSm89),
            "cuda-sm90a" | "cuda-sm90" | "sm_90a" | "sm_90" | "sm90a" | "sm90" | "hopper" => {
                Ok(Self::CudaSm90a)
            }
            "cuda-sm120a" | "cuda-sm120" | "sm_120a" | "sm120a" | "blackwell" => {
                Ok(Self::CudaSm120a)
            }
            "cuda-sm121a" | "cuda-sm121" | "sm_121a" | "sm121a" | "sm_121" | "sm121" | "gb10"
            | "dgx-spark" => Ok(Self::CudaSm121a),
            "rocm-gfx1201" | "rocm" | "hip" | "gfx1201" | "rdna4-rocm" => Ok(Self::RocmGfx1201),
            "metal" | "msl" => Ok(Self::Metal),
            "vulkan" | "vulkan-coopmat" | "glsl" => Ok(Self::VulkanCoopMat),
            "level-zero" | "level_zero" | "levelzero" | "l0" | "opencl" => Ok(Self::LevelZero),
            "webgpu" | "wgpu" | "wgsl" => Ok(Self::WebGpu),
            "webgl" | "webgl2" | "gles" | "gles3" => Ok(Self::WebGl2),
            "cpu-avx512" | "avx512" => Ok(Self::CpuAvx512),
            "cpu-avx2" | "avx2" => Ok(Self::CpuAvx2),
            "cpu-neon" | "neon" => Ok(Self::CpuNeon),
            other => bail!(
                "unknown target arch {other:?}; expected one of: cuda-sm75, cuda-sm80, cuda-sm86, cuda-sm89, cuda-sm90a, cuda-sm120a, cuda-sm121a, metal, vulkan, level-zero, webgpu, webgl2, cpu-avx512, cpu-avx2, cpu-neon"
            ),
        }
    }
}

/// Global memory load caching and asynchronous staging strategy.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LoadPolicy {
    /// Cache at all levels (`ld.global.ca` / normal cached load).
    CachedCa,
    /// Streaming load bypassing L1 (`ld.global.cs` / `L1::no_allocate`).
    StreamingCs,
    /// L1-bypass + L2 evict-first hint (`createpolicy.fractional.L2::evict_first` + `L2::cache_hint`).
    EvictFirstL2,
    /// Asynchronous global-to-shared copy pipeline (`cp.async.cg.shared.global`).
    CpAsync,
    /// Blackwell/Hopper 2D TMA bulk tensor copy (`cp.async.bulk.tensor.2d` + `mbarrier`).
    TmaBulk,
}

/// Placement of `pdl_trigger()` (`griddepcontrol.launch_dependents`) inside a CUDA kernel.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PdlTrigger {
    /// Do not emit `pdl_trigger()`.
    #[default]
    None,
    /// Trigger successor launch early, after the given preload/pipeline stage index.
    EarlyStage(u8),
    /// Trigger successor launch right before the epilogue store.
    BeforeEpilogue,
    /// Trigger successor launch after storing results.
    AfterStore,
}

/// Programmatic Dependent Launch (PDL) overlap contract (Blackwell `sm_120a` / Hopper+).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct PdlPolicy {
    /// Whether this kernel is launched with programmatic stream serialization.
    pub enabled: bool,
    /// Issue `preload_stages` read-only weight loads before calling branch-guarded `pdl_wait()`.
    pub wait_after_preload: bool,
    /// Where to emit `pdl_trigger()` to wake the dependent kernel.
    pub trigger: PdlTrigger,
}

impl PdlPolicy {
    /// Returns a completely disabled PDL policy (required on `sm_89`, Metal, Vulkan, CPU).
    #[must_use]
    pub const fn disabled() -> Self {
        Self {
            enabled: false,
            wait_after_preload: false,
            trigger: PdlTrigger::None,
        }
    }
}

/// Hardware scope of cross-lane / cross-warp reductions.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ReduceScope {
    /// Single-warp/simdgroup butterfly reduction (`__shfl_xor_sync` / `simd_sum` / `subgroupAdd`).
    #[default]
    Warp,
    /// CTA / threadgroup shared-memory reduction across warps.
    Block,
    /// Blackwell thread-block cluster reduction (`__cluster_dims__(size, 1, 1)`).
    Cluster {
        /// Number of CTAs in the 1D cluster (portable `<= 8`, GB202 `16`).
        size: u8,
    },
}

/// Matrix multiply-accumulate (MMA / tensor core) instruction family.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MmaInst {
    /// Scalar / vector FMA (no matrix core instruction).
    #[default]
    None,
    /// CUDA Turing `mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32` (`sm_75+`).
    CudaM16n8k8F16,
    /// CUDA Turing `mma.sync.aligned.m16n8k8.row.col.f16.f16.f16.f16` (`sm_75+`, 2x GeForce F16 peak).
    CudaM16n8k8F16Accum,
    /// CUDA Turing `mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32` (`sm_75+`, full-rate Turing INT8 TC).
    CudaM8n8k16Int8,
    /// CUDA `mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32` (`sm_80+`).
    CudaM16n8k16Bf16,
    /// CUDA `mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32` (`sm_80+`).
    CudaM16n8k16F16,
    /// CUDA `mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16` (`sm_80+`, 2x GeForce F16 peak).
    CudaM16n8k16F16Accum,
    /// CUDA `mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32` (`sm_80+`, full-rate INT8 TC).
    CudaM16n8k32Int8,
    /// CUDA `mma.sync.aligned.m16n8k32.row.col.f16.e4m3.e4m3.f16` (`sm_89+`, 2x GeForce FP8 peak).
    CudaM16n8k32Fp8F16Accum,
    /// Hopper `sm_90a` warpgroup asynchronous MMA (`wgmma.mma_async.sync.aligned.m64nNk{16,32}`).
    CudaWgmmaSm90,
    /// Blackwell block-scaled NVFP4/MXFP4 MMA (`sm_120a` only).
    CudaMxf4Nvf4Sm120,
    /// Blackwell block-scaled MXFP8 MMA (`sm_120a` only).
    CudaMxf8Sm120,
    /// Apple Silicon Metal `simdgroup_float8x8` / `simdgroup_multiply_accumulate`.
    MetalSimdgroup8x8,
    /// Vulkan `VK_KHR_cooperative_matrix` 16x16x16 (`coopMatMulAdd`).
    VulkanCoopMat16x16,
    /// x86-64 AVX2+FMA register-blocked `16x4` (`2x8` YMM lanes x `4` rows, 8 YMM accumulators) microkernel.
    CpuAvx2Fma16x4,
    /// x86-64 AVX-VNNI register-pinned `16x6` (`2x8` YMM lanes x `6` rows, 12 YMM accumulators, `vpdpbusd`) microkernel.
    CpuAvx2Vnni16x6,
    /// x86-64 AVX-VNNI register-pinned `8x12` (`8` YMM lanes x `12` rows, exact tail for `N % 16 == 8`, `vpdpbusd`) microkernel.
    CpuAvx2Vnni8x12,
    /// x86-64 AVX-512F+FMA register-blocked `32x6` (`2x16` ZMM lanes x `6` rows, 12 ZMM accumulators) microkernel.
    CpuAvx512Fma32x6,
    /// AArch64 / Apple Silicon NEON register-blocked `8x4` (`2x4` Q lanes x `4` rows, 8 NEON accumulators) microkernel.
    CpuNeonFma8x4,
}

impl MmaInst {
    /// Returns `true` for CPU SIMD microkernel atoms (`Cpu*`).
    #[must_use]
    pub const fn is_cpu(self) -> bool {
        matches!(
            self,
            Self::CpuAvx2Fma16x4
                | Self::CpuAvx2Vnni16x6
                | Self::CpuAvx2Vnni8x12
                | Self::CpuAvx512Fma32x6
                | Self::CpuNeonFma8x4
        )
    }

    /// Returns `true` for x86-64 AVX-VNNI INT8 microkernel atoms.
    #[must_use]
    pub const fn is_cpu_vnni(self) -> bool {
        matches!(self, Self::CpuAvx2Vnni16x6 | Self::CpuAvx2Vnni8x12)
    }
}

/// Register/SMEM weight staging strategy for GEMV/GEMM kernels.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum StagingMode {
    /// Classic shared-memory staging (`cp.async` / TMA -> SMEM -> `ldmatrix`/`LDS`).
    #[default]
    Smem,
    /// Zero-weight-SMEM register-direct preload (`uint4` global loads into registers before
    /// `pdl_wait()`, feeding `mma.sync.aligned.m16n8k16` directly from registers).
    RegisterDirect,
}

/// Cross-warp K-reduction ordering guarantee.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum KReductionOrder {
    /// Default target reduction order.
    #[default]
    Default,
    /// Explicit fixed balanced binary pairwise reduction tree across K-warps so every row `r`
    /// accumulates in identical floating-point order regardless of batch size (`B=1` vs `B=4`/
    /// `W=2..8`), guaranteeing 0-ULP bit-exact row invariance.
    RowInvariantTree,
}

/// 2D CTA rasterization swizzle for L2 cache locality on tiled GEMMs.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum L2Swizzle {
    /// No explicit 2D CTA swizzle (or backend default).
    #[default]
    None,
    /// Group `group_m` consecutive M-tiles together while sweeping N (improves B/weight L2 reuse).
    RowGroup {
        /// Number of M-tiles per swizzle group (`>= 1`, typically `4` or `8`).
        group_m: u32,
    },
    /// Group `group_n` consecutive N-tiles together while sweeping M (improves A/activation L2 reuse).
    ColGroup {
        /// Number of N-tiles per swizzle group (`>= 1`, typically `4` or `8`).
        group_n: u32,
    },
}

/// Warp specialization split between async memory producers (TMA / `cp.async`) and MMA consumers.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum WarpSpecialize {
    /// Homogeneous warps (every warp participates in both loads and MMA).
    #[default]
    None,
    /// Dedicated producer warps issuing bulk/async stage loads and consumer warps issuing MMA.
    ProducerConsumer {
        /// Number of warps dedicated to TMA / async tile loads (`>= 1`).
        producer_warps: u32,
        /// Number of warps dedicated to Tensor Core MMA consumption (`>= 1`).
        consumer_warps: u32,
    },
}

/// Register, spill, and SMEM occupancy contract verified at validation and emit time.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct OccupancyContract {
    /// Minimum resident blocks per SM (emitted in `__launch_bounds__(threads, min_blocks)`).
    pub min_blocks_per_sm: u32,
    /// Optional register ceiling per thread (passed to `--maxrregcount` when set).
    pub max_registers: Option<u32>,
    /// Maximum tolerated register spill bytes (Siphon requires `0` on hot kernels).
    pub max_spills: u32,
    /// Declared dynamic shared memory budget in bytes.
    pub max_dynamic_smem: usize,
    /// Optional preferred shared-memory carveout percentage (`0..=100`, emitted as
    /// `CU_FUNC_ATTRIBUTE_PREFERRED_SHARED_MEMORY_CARVEOUT` in generated Rust bindings).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub smem_carveout: Option<u32>,
}

impl Default for OccupancyContract {
    fn default() -> Self {
        Self {
            min_blocks_per_sm: 2,
            max_registers: None,
            max_spills: 0,
            max_dynamic_smem: 0,
            smem_carveout: None,
        }
    }
}

/// Copy mechanism used by [`ScheduleTransform::StageTo`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum StageCopyKind {
    /// Synchronous thread-cooperative copy.
    Sync,
    /// CUDA asynchronous global-to-shared copy (`cp.async`).
    CpAsync,
    /// Hopper/Blackwell 2D TMA bulk tensor copy (`cp.async.bulk`).
    TmaBulk,
}

impl StageCopyKind {
    /// Canonical `.lam` keyword representation.
    #[must_use]
    pub const fn keyword(self) -> &'static str {
        match self {
            Self::Sync => "sync",
            Self::CpAsync => "cp_async",
            Self::TmaBulk => "tma_bulk",
        }
    }
}

/// Alignment proof hint carried by [`ScheduleTransform::Vectorize`].
#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(tag = "kind", content = "value", rename_all = "snake_case")]
pub enum VectorizeProofHint {
    /// Static byte-multiple alignment proof (`static_multiple(N)`).
    StaticMultiple(usize),
    /// Runtime dominating-guard alignment proof (`runtime_guarded(alignment, guard_expr)`).
    RuntimeGuarded {
        /// Required byte alignment (power of two, e.g. 4, 8, 16).
        alignment: usize,
        /// Guard variable/expression identifier checked in dominating control flow.
        guard_expr: String,
    },
    /// Unaligned access (rejected by Pass 3 for wide vector accesses).
    Unaligned,
}

/// Hardware execution axis targeted by [`ScheduleTransform::Bind`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BindAxis {
    /// `blockIdx.x` / `tgid.x` / `gl_WorkGroupID.x`.
    BlockX,
    /// `blockIdx.y` / `tgid.y` / `gl_WorkGroupID.y`.
    BlockY,
    /// `blockIdx.z` / `tgid.z` / `gl_WorkGroupID.z`.
    BlockZ,
    /// `threadIdx.x` / `tid.x` / `gl_LocalInvocationID.x`.
    ThreadX,
    /// `threadIdx.y` / `tid.y` / `gl_LocalInvocationID.y`.
    ThreadY,
    /// `threadIdx.z` / `tid.z` / `gl_LocalInvocationID.z`.
    ThreadZ,
    /// Warp / simdgroup / subgroup ID within CTA.
    Warp,
    /// Lane ID within warp / simdgroup / subgroup.
    Lane,
}

impl BindAxis {
    /// Canonical `.lam` keyword representation.
    #[must_use]
    pub const fn keyword(self) -> &'static str {
        match self {
            Self::BlockX => "block_x",
            Self::BlockY => "block_y",
            Self::BlockZ => "block_z",
            Self::ThreadX => "thread_x",
            Self::ThreadY => "thread_y",
            Self::ThreadZ => "thread_z",
            Self::Warp => "warp",
            Self::Lane => "lane",
        }
    }
}

/// Composable Exo-style schedule transformation directive applied to [`crate::dsl::BlockKernel`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum ScheduleTransform {
    /// Tile loop/MMA dimensions `(m, n, k)`.
    Tile {
        /// M tile extent.
        m: u32,
        /// N tile extent.
        n: u32,
        /// K tile extent.
        k: u32,
    },
    /// Stage buffer `buf` into `space` with a multi-stage copy pipeline and swizzle layout.
    StageTo {
        /// Target memory space (typically [`MemSpace::Shared`]).
        space: MemSpace,
        /// Source buffer identifier.
        buf: String,
        /// Copy mechanism (`sync`, `cp_async`, `tma_bulk`).
        copy: StageCopyKind,
        /// Pipeline stage count (`>= 1`).
        stages: u32,
        /// Shared-memory swizzle layout.
        swizzle: TiledGemmSwizzle,
    },
    /// Vectorize accesses to `buf` at `width` lanes with an explicit alignment proof hint.
    Vectorize {
        /// Target buffer identifier.
        buf: String,
        /// Vector lane width (`2`, `4`, `8`).
        width: u8,
        /// Alignment proof hint checked by Pass 3.
        proof: VectorizeProofHint,
    },
    /// Guard an `MmaTileOp` with a CTA-uniform condition variable.
    GuardTail {
        /// Target [`crate::dsl::MmaTileOp::label`].
        mma_label: String,
        /// Condition variable name (must be `CtaUniform` in Pass 1).
        cond_var: String,
    },
    /// Set unroll factor on a loop induction variable.
    Unroll {
        /// Target loop induction variable name.
        loop_var: String,
        /// Unroll factor (`>= 1`).
        factor: u32,
    },
    /// Bind a logical axis symbol to a hardware thread/block execution dimension.
    Bind {
        /// Logical axis identifier.
        axis: String,
        /// Hardware execution axis.
        dim: BindAxis,
    },
}

/// Complete tile, pipeline, memory-policy, MMA, and occupancy schedule for a kernel.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct TileSchedule {
    /// Threads per thread-block / threadgroup / workgroup.
    pub block_threads: u32,
    /// Output rows computed per warp / simdgroup / subgroup.
    pub rows_per_warp: u32,
    /// M tile dimension (rows per CTA).
    pub tile_m: u32,
    /// N tile dimension (columns per CTA).
    pub tile_n: u32,
    /// K tile dimension (reduction chunk per stage).
    pub tile_k: u32,
    /// Split-K factor across grid Z (`1` = no split-K).
    pub split_k: u32,
    /// Vectorized load width in bytes (power of two: 4, 8, 16, 32, or 64).
    pub vec_bytes: u32,
    /// Inner loop unroll factor.
    pub unroll: u32,
    /// Global memory load caching / async copy strategy.
    pub load_policy: LoadPolicy,
    /// Number of pipeline stages (`>= 1`).
    pub stages: u32,
    /// Number of read-only weight stages preloaded before `pdl_wait()` (`<= stages`).
    pub preload_stages: u32,
    /// Programmatic Dependent Launch overlap configuration.
    pub pdl: PdlPolicy,
    /// Reduction scope across warp, block, or cluster.
    pub reduce_scope: ReduceScope,
    /// Tensor core / cooperative matrix instruction selection.
    pub mma: MmaInst,
    /// Weight staging mode (`Smem` vs zero-weight-SMEM `RegisterDirect`).
    #[serde(default)]
    pub staging: StagingMode,
    /// Cross-warp K-reduction tree ordering (`Default` vs 0-ULP `RowInvariantTree`).
    #[serde(default)]
    pub k_reduce: KReductionOrder,
    /// 2D L2-cache CTA rasterization swizzle for tiled GEMMs.
    #[serde(default)]
    pub l2_swizzle: L2Swizzle,
    /// Producer/consumer warp specialization policy for TMA / async TC GEMMs.
    #[serde(default)]
    pub warp_spec: WarpSpecialize,
    /// Occupancy, register, spill, and SMEM budget contract.
    pub occupancy: OccupancyContract,
    /// Composable Exo-style schedule transforms applied to `BlockIr`.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub transforms: Vec<ScheduleTransform>,
}

impl TileSchedule {
    /// Estimates the shared/threadgroup memory footprint in bytes required by `body` under this schedule.
    #[expect(
        clippy::too_many_lines,
        reason = "Exhaustive per-KernelBody shared-memory footprint estimator."
    )]
    #[must_use]
    pub fn estimate_smem_bytes(&self, body: &KernelBody) -> usize {
        let warps = (self.block_threads as usize).div_ceil(32);
        let estimated = match body {
            KernelBody::QuantGemv { k, act_enc, .. } => {
                if self.staging == StagingMode::RegisterDirect {
                    // Zero weight SMEM; only tiny cross-warp MMA reduction scratch (`warps * kNT * 4 * 32 * 4`).
                    let k_nt = (self.tile_n as usize).div_ceil(8).max(1);
                    warps * k_nt * 4 * 32 * 4
                } else {
                    let chunk_k = (*k).div_ceil((self.split_k as usize).max(1));
                    let x_bytes = act_enc.payload_row_bytes(chunk_k);
                    let reduce_bytes = if matches!(
                        self.reduce_scope,
                        ReduceScope::Block | ReduceScope::Cluster { .. }
                    ) {
                        warps * (self.rows_per_warp as usize) * 4
                    } else {
                        0
                    };
                    x_bytes + reduce_bytes
                }
            }
            KernelBody::TiledGemm {
                act_enc,
                weight_enc,
                ..
            } => {
                let stages = (self.stages as usize).max(1);
                let tm = self.tile_m as usize;
                let tn = self.tile_n as usize;
                let tk = self.tile_k as usize;
                let a_tile = tm * act_enc.payload_row_bytes(tk);
                let b_tile = tn * weight_enc.payload_row_bytes(tk);
                let scale_tile = if *act_enc == QuantEncoding::Nvfp4
                    || *weight_enc == QuantEncoding::Nvfp4
                    || self.mma == MmaInst::CudaMxf4Nvf4Sm120
                {
                    (tm + tn) * tk.div_ceil(16)
                } else {
                    0
                };
                stages * (a_tile + b_tile + scale_tile)
            }
            KernelBody::RmsNorm { .. } => warps * 4 + 64,
            KernelBody::SwiGluFused {
                hidden,
                act_enc,
                grouped_experts,
                ..
            } => {
                if grouped_experts.is_some() {
                    0
                } else {
                    act_enc.payload_row_bytes(*hidden) + warps * 8
                }
            }
            KernelBody::MoeCombine { .. } => warps * (self.rows_per_warp as usize) * 4 + 256,
            KernelBody::AttentionDecode {
                head_dim,
                num_q_heads,
                num_kv_heads,
                gqa_group_shared,
                ..
            } => {
                if *gqa_group_shared {
                    let g = (*num_q_heads / (*num_kv_heads).max(1)).max(1);
                    // q_smem[G*D] + o_smem[G*D] + k_smem[D] + v_smem[D] + m_smem[G] + l_smem[G]
                    (2 * g + 2) * (*head_dim) * 4 + g * 8 + warps * 8
                } else {
                    // q_smem[D] + o_smem[D]
                    2 * (*head_dim) * 4 + warps * 8
                }
            }
            KernelBody::AttentionSplitReduce { .. }
            | KernelBody::CrossEntropyLoss { .. }
            | KernelBody::RmsNormBwd { .. }
            | KernelBody::GradClipNorm { .. }
            | KernelBody::LayerNorm { .. }
            | KernelBody::LayerNormBwd { .. }
            | KernelBody::Softmax { .. } => warps * 8 + 64,
            KernelBody::AttentionPrefill { head_dim, .. } => 2 * (*head_dim) * 4 + warps * 8,
            KernelBody::MlaDecode {
                kv_lora_rank,
                qk_rope_head_dim,
                ..
            } => (2 * (*kv_lora_rank) + *qk_rope_head_dim) * 4 + warps * 8,
            KernelBody::RecurrentGdnStep {
                head_dim,
                gated_rmsnorm,
                ..
            } => {
                let bufs = if *gated_rmsnorm { 3 } else { 2 };
                (*head_dim) * 4 * bufs + warps * 8 + 64
            }
            KernelBody::CausalConv1dStep { .. }
            | KernelBody::SiluMulBwd { .. }
            | KernelBody::RopeBwd { .. }
            | KernelBody::AdamWStep { .. }
            | KernelBody::FusedElementwise { .. }
            | KernelBody::EmbedLookup { .. }
            | KernelBody::EmbedBwd { .. }
            | KernelBody::QuantizeMxfp8 { .. }
            | KernelBody::HyperConnectionsMix { .. }
            | KernelBody::PleGatherAdd { .. }
            | KernelBody::H256QuantB256f { .. }
            | KernelBody::MoeRouter { .. }
            | KernelBody::ArgmaxPartials { .. }
            | KernelBody::Contract(_) => 0,
            KernelBody::Scan(s) => s.estimated_smem_bytes(),
            KernelBody::TiledGemmDesc(g) => g.estimated_smem_bytes(),
            KernelBody::AttentionDesc(a) => a.estimated_smem_bytes(),
            KernelBody::DflashDesc(d) => d.estimated_smem_bytes(),
            KernelBody::UtilityDesc(u) => u.estimated_smem_bytes(),
            KernelBody::MoeDesc(m) => m.estimated_smem_bytes(),
            KernelBody::Hint4XlGemm { .. } => 8192 + 512,
            KernelBody::Hint4XlMoe { is_down, .. } => {
                if *is_down {
                    0
                } else {
                    4096
                }
            }
            KernelBody::RecurrentSsmStep { d_state, .. } => (*d_state) * 4 * 2 + warps * 4,
            KernelBody::RopeQkNormKvWrite { head_dim, .. } => 2 * (*head_dim) * 4 + warps * 8 + 64,
            KernelBody::AttentionBwd { head_dim, .. } => 4 * (*head_dim) * 4 + warps * 8,
            KernelBody::ScalarKernel(s) => {
                if s.has_reduction() {
                    (self.block_threads as usize) * 4
                } else {
                    0
                }
            }
            KernelBody::BlockKernel(bk) => bk.total_shared_bytes(),
            KernelBody::Custom(custom) => custom.smem_bytes,
        };
        estimated.max(self.occupancy.max_dynamic_smem)
    }

    /// Validates architecture-independent structural schedule and body invariants.
    pub fn validate_structural(&self, body: &KernelBody) -> anyhow::Result<()> {
        validate_body_structural(body)?;

        ensure!(
            self.block_threads > 0 && self.block_threads <= 1024,
            "block_threads ({}) must be in 1..=1024",
            self.block_threads
        );
        ensure!(
            self.block_threads.is_multiple_of(32),
            "block_threads ({}) must be a multiple of 32",
            self.block_threads
        );
        ensure!(self.rows_per_warp > 0, "rows_per_warp must be >= 1");
        ensure!(
            self.tile_m > 0 && self.tile_n > 0 && self.tile_k > 0,
            "tile dimensions ({}, {}, {}) must all be >= 1",
            self.tile_m,
            self.tile_n,
            self.tile_k
        );
        ensure!(self.split_k > 0, "split_k must be >= 1");
        ensure!(self.unroll > 0, "unroll must be >= 1");
        ensure!(
            self.vec_bytes > 0 && self.vec_bytes.is_power_of_two() && self.vec_bytes <= 64,
            "vec_bytes ({}) must be a power of two in 1..=64",
            self.vec_bytes
        );
        ensure!(self.stages >= 1, "stages must be >= 1");
        ensure!(
            self.preload_stages <= self.stages,
            "preload_stages ({}) cannot exceed stages ({})",
            self.preload_stages,
            self.stages
        );
        ensure!(
            self.occupancy.min_blocks_per_sm <= 32,
            "occupancy.min_blocks_per_sm ({}) must be <= 32 (0 = auto/omit __launch_bounds__)",
            self.occupancy.min_blocks_per_sm
        );
        ensure!(
            self.occupancy.max_spills == 0,
            "occupancy.max_spills ({}) must be 0 (register spills are forbidden on Siphon hot kernels)",
            self.occupancy.max_spills
        );
        if let Some(pct) = self.occupancy.smem_carveout {
            ensure!(
                pct <= 100,
                "occupancy.smem_carveout ({pct}) must be in 0..=100"
            );
        }
        match self.l2_swizzle {
            L2Swizzle::None => {}
            L2Swizzle::RowGroup { group_m } => {
                ensure!(group_m >= 1, "l2_swizzle row_group({group_m}) must be >= 1");
            }
            L2Swizzle::ColGroup { group_n } => {
                ensure!(group_n >= 1, "l2_swizzle col_group({group_n}) must be >= 1");
            }
        }
        if let WarpSpecialize::ProducerConsumer {
            producer_warps,
            consumer_warps,
        } = self.warp_spec
        {
            ensure!(
                producer_warps >= 1 && consumer_warps >= 1,
                "warp_spec producer_consumer({producer_warps}, {consumer_warps}) requires >= 1 producer and >= 1 consumer warp"
            );
            let total_warps = self.block_threads / 32;
            ensure!(
                producer_warps + consumer_warps <= total_warps,
                "warp_spec producer_consumer({producer_warps}, {consumer_warps}) exceeds block warps ({total_warps})"
            );
        }
        Ok(())
    }

    /// Returns the preferred CUDA shared-memory carveout (`0..=100`) to configure via
    /// `CU_FUNC_ATTRIBUTE_PREFERRED_SHARED_MEMORY_CARVEOUT` in generated Rust bindings.
    ///
    /// Returns an explicit `occupancy.smem_carveout` when set, or automatically returns
    /// `Some(100)` for 2D L2-swizzled TMA / warp-specialized TC GEMMs whose SMEM exceeds 32 KiB.
    #[must_use]
    pub fn preferred_smem_carveout(&self, body: &KernelBody, arch: TargetArch) -> Option<u32> {
        if !arch.is_cuda() {
            return None;
        }
        if let Some(pct) = self.occupancy.smem_carveout {
            return Some(pct);
        }
        if matches!(body, KernelBody::TiledGemm { .. })
            && (self.load_policy == LoadPolicy::TmaBulk
                || self.warp_spec != WarpSpecialize::None
                || self.l2_swizzle != L2Swizzle::None)
            && self.estimate_smem_bytes(body) > 32 * 1024
        {
            return Some(100);
        }
        None
    }

    /// Validates all schedule and kernel invariants against real hardware laws for `arch`.
    #[expect(
        clippy::too_many_lines,
        reason = "Checks all per-architecture hardware invariants in one cohesive match."
    )]
    pub fn validate(&self, body: &KernelBody, arch: TargetArch) -> anyhow::Result<()> {
        self.validate_structural(body)?;
        if let KernelBody::Custom(custom) = body {
            custom.validate_for_arch(arch)?;
        }

        if !arch.is_cpu() {
            ensure!(
                self.vec_bytes <= 16,
                "vec_bytes ({}) exceeds 16-byte vector load width on {arch}",
                self.vec_bytes
            );
        }

        match arch {
            TargetArch::CudaSm75 => {
                ensure!(
                    !matches!(self.load_policy, LoadPolicy::TmaBulk | LoadPolicy::CpAsync),
                    "LoadPolicy::{:?} is unsupported on Turing (cuda-sm75); use CachedCa/StreamingCs or adapt_for_arch()",
                    self.load_policy
                );
                ensure!(
                    matches!(
                        self.mma,
                        MmaInst::None
                            | MmaInst::CudaM16n8k8F16
                            | MmaInst::CudaM16n8k8F16Accum
                            | MmaInst::CudaM8n8k16Int8
                    ),
                    "MmaInst::{:?} is unsupported on Turing (cuda-sm75); use CudaM16n8k8F16/F16Accum, CudaM8n8k16Int8, or None",
                    self.mma
                );
                ensure!(
                    !self.pdl.enabled,
                    "PDL is unsupported on Turing (cuda-sm75); disable pdl or call adapt_for_arch()"
                );
                ensure!(
                    !matches!(self.reduce_scope, ReduceScope::Cluster { .. }),
                    "thread-block clusters ({:?}) are unsupported on Turing (cuda-sm75)",
                    self.reduce_scope
                );
            }
            TargetArch::CudaSm80 | TargetArch::CudaSm86 => {
                ensure!(
                    self.load_policy != LoadPolicy::TmaBulk,
                    "LoadPolicy::TmaBulk is unsupported on Ampere ({arch}); use CpAsync or adapt_for_arch()"
                );
                ensure!(
                    !matches!(
                        self.mma,
                        MmaInst::CudaM16n8k32Fp8F16Accum
                            | MmaInst::CudaWgmmaSm90
                            | MmaInst::CudaMxf4Nvf4Sm120
                            | MmaInst::CudaMxf8Sm120
                            | MmaInst::MetalSimdgroup8x8
                            | MmaInst::VulkanCoopMat16x16
                            | MmaInst::CpuAvx2Fma16x4
                            | MmaInst::CpuAvx2Vnni16x6
                            | MmaInst::CpuAvx2Vnni8x12
                            | MmaInst::CpuAvx512Fma32x6
                            | MmaInst::CpuNeonFma8x4
                    ),
                    "MmaInst::{:?} is unsupported on Ampere ({arch}); use CudaM16n8k16Bf16/F16/F16Accum, CudaM16n8k32Int8, or None",
                    self.mma
                );
                ensure!(
                    !self.pdl.enabled,
                    "PDL is unsupported on Ampere ({arch}); disable pdl or call adapt_for_arch()"
                );
                ensure!(
                    !matches!(self.reduce_scope, ReduceScope::Cluster { .. }),
                    "thread-block clusters ({:?}) are unsupported on Ampere ({arch})",
                    self.reduce_scope
                );
            }
            TargetArch::CudaSm89 => {
                ensure!(
                    self.load_policy != LoadPolicy::TmaBulk,
                    "LoadPolicy::TmaBulk is unsupported on Ada (cuda-sm89); use CpAsync or adapt_for_arch()"
                );
                ensure!(
                    !matches!(
                        self.mma,
                        MmaInst::CudaWgmmaSm90
                            | MmaInst::CudaMxf4Nvf4Sm120
                            | MmaInst::CudaMxf8Sm120
                            | MmaInst::MetalSimdgroup8x8
                            | MmaInst::VulkanCoopMat16x16
                            | MmaInst::CpuAvx2Fma16x4
                            | MmaInst::CpuAvx2Vnni16x6
                            | MmaInst::CpuAvx2Vnni8x12
                            | MmaInst::CpuAvx512Fma32x6
                            | MmaInst::CpuNeonFma8x4
                    ),
                    "MmaInst::{:?} is unsupported on Ada (cuda-sm89); use CudaM16n8k16Bf16/F16/F16Accum, CudaM16n8k32Int8/Fp8F16Accum, or None",
                    self.mma
                );
                ensure!(
                    !self.pdl.enabled,
                    "PDL (Programmatic Dependent Launch) is unsupported on Ada (cuda-sm89); disable pdl or call adapt_for_arch()"
                );
                ensure!(
                    !matches!(self.reduce_scope, ReduceScope::Cluster { .. }),
                    "thread-block clusters ({:?}) are unsupported on Ada (cuda-sm89)",
                    self.reduce_scope
                );
            }
            TargetArch::CudaSm90a => {
                ensure!(
                    !matches!(
                        self.mma,
                        MmaInst::CudaMxf4Nvf4Sm120
                            | MmaInst::CudaMxf8Sm120
                            | MmaInst::MetalSimdgroup8x8
                            | MmaInst::VulkanCoopMat16x16
                            | MmaInst::CpuAvx2Fma16x4
                            | MmaInst::CpuAvx2Vnni16x6
                            | MmaInst::CpuAvx2Vnni8x12
                            | MmaInst::CpuAvx512Fma32x6
                            | MmaInst::CpuNeonFma8x4
                    ),
                    "MmaInst::{:?} is unsupported on Hopper (cuda-sm90a)",
                    self.mma
                );
                if let ReduceScope::Cluster { size } = self.reduce_scope {
                    ensure!(
                        (2..=16).contains(&size) && size.is_power_of_two(),
                        "cluster size ({size}) on cuda-sm90a must be a power of two in 2..=16"
                    );
                }
            }
            TargetArch::CudaSm120a | TargetArch::CudaSm121a => {
                ensure!(
                    !matches!(
                        self.mma,
                        MmaInst::CudaWgmmaSm90
                            | MmaInst::MetalSimdgroup8x8
                            | MmaInst::VulkanCoopMat16x16
                            | MmaInst::CpuAvx2Fma16x4
                            | MmaInst::CpuAvx2Vnni16x6
                            | MmaInst::CpuAvx2Vnni8x12
                            | MmaInst::CpuAvx512Fma32x6
                            | MmaInst::CpuNeonFma8x4
                    ),
                    "MmaInst::{:?} is not a CUDA MMA instruction for {arch}",
                    self.mma
                );
                if let ReduceScope::Cluster { size } = self.reduce_scope {
                    let max_cluster = if arch.supports_cluster16() { 16 } else { 8 };
                    ensure!(
                        (2..=max_cluster).contains(&size) && size.is_power_of_two(),
                        "cluster size ({size}) on {arch} must be a power of two in 2..={max_cluster}"
                    );
                }
            }
            TargetArch::Metal => {
                ensure!(
                    !matches!(self.load_policy, LoadPolicy::TmaBulk | LoadPolicy::CpAsync),
                    "LoadPolicy::{:?} is a CUDA-only async copy mechanism and is unsupported on Metal",
                    self.load_policy
                );
                ensure!(
                    !self.pdl.enabled,
                    "PDL is CUDA Blackwell-only and unsupported on Metal"
                );
                ensure!(
                    !matches!(self.reduce_scope, ReduceScope::Cluster { .. }),
                    "thread-block clusters are unsupported on Metal"
                );
                ensure!(
                    matches!(self.mma, MmaInst::None | MmaInst::MetalSimdgroup8x8),
                    "MmaInst::{:?} is unsupported on Metal (expected None or MetalSimdgroup8x8)",
                    self.mma
                );
            }
            TargetArch::RocmGfx1201 => {
                ensure!(
                    !matches!(self.load_policy, LoadPolicy::TmaBulk | LoadPolicy::CpAsync),
                    "LoadPolicy::{:?} is unsupported on {arch}",
                    self.load_policy
                );
                ensure!(!self.pdl.enabled, "PDL is unsupported on {arch}");
                ensure!(
                    !matches!(self.reduce_scope, ReduceScope::Cluster { .. }),
                    "thread-block clusters are unsupported on {arch}"
                );
            }
            TargetArch::VulkanCoopMat => {
                ensure!(
                    !matches!(self.load_policy, LoadPolicy::TmaBulk | LoadPolicy::CpAsync),
                    "LoadPolicy::{:?} is unsupported on {arch}",
                    self.load_policy
                );
                ensure!(!self.pdl.enabled, "PDL is unsupported on {arch}");
                ensure!(
                    !matches!(self.reduce_scope, ReduceScope::Cluster { .. }),
                    "thread-block clusters are unsupported on {arch}"
                );
                ensure!(
                    matches!(self.mma, MmaInst::None | MmaInst::VulkanCoopMat16x16),
                    "MmaInst::{:?} is unsupported on {arch} (expected None or VulkanCoopMat16x16)",
                    self.mma
                );
            }
            TargetArch::LevelZero | TargetArch::WebGpu | TargetArch::WebGl2 => {
                // Level Zero / WebGPU / WebGL2 lower portable `.lam` schedules cleanly
                // (ignoring CUDA-specific async copy / PDL / MMA hints).
            }
            TargetArch::CpuAvx512 | TargetArch::CpuAvx2 | TargetArch::CpuNeon => {
                ensure!(
                    !matches!(self.load_policy, LoadPolicy::TmaBulk | LoadPolicy::CpAsync),
                    "LoadPolicy::{:?} is unsupported on CPU target {arch}",
                    self.load_policy
                );
                ensure!(!self.pdl.enabled, "PDL is unsupported on CPU target {arch}");
                ensure!(
                    !matches!(self.reduce_scope, ReduceScope::Cluster { .. }),
                    "thread-block clusters are unsupported on CPU target {arch}"
                );
                let mma_ok = match arch {
                    TargetArch::CpuAvx512 => matches!(
                        self.mma,
                        MmaInst::None
                            | MmaInst::CpuAvx512Fma32x6
                            | MmaInst::CpuAvx2Fma16x4
                            | MmaInst::CpuAvx2Vnni16x6
                            | MmaInst::CpuAvx2Vnni8x12
                    ),
                    TargetArch::CpuAvx2 => matches!(
                        self.mma,
                        MmaInst::None
                            | MmaInst::CpuAvx2Fma16x4
                            | MmaInst::CpuAvx2Vnni16x6
                            | MmaInst::CpuAvx2Vnni8x12
                    ),
                    TargetArch::CpuNeon => {
                        matches!(self.mma, MmaInst::None | MmaInst::CpuNeonFma8x4)
                    }
                    _ => unreachable!(),
                };
                ensure!(
                    mma_ok,
                    "MmaInst::{:?} is unsupported on CPU target {arch}",
                    self.mma
                );
            }
        }

        if let Some(limit) = arch.max_smem_bytes() {
            let needed = self.estimate_smem_bytes_for_arch(body, arch);
            ensure!(
                needed <= limit,
                "shared memory budget overflow on {arch}: schedule requires {needed} bytes (declared dynamic {}), exceeding limit of {limit} bytes",
                self.occupancy.max_dynamic_smem
            );
        }

        Ok(())
    }

    /// Cleanly lowers Blackwell-only or foreign-architecture schedule knobs to the closest legal
    /// schedule for `arch`, guaranteeing `self.adapt_for_arch(body, arch).validate(body, arch)`
    /// succeeds for any valid [`KernelBody`].
    #[expect(
        clippy::too_many_lines,
        reason = "Handles per-architecture schedule lowering across all 7 TargetArch variants."
    )]
    #[must_use]
    pub fn adapt_for_arch(&self, body: &KernelBody, arch: TargetArch) -> Self {
        let mut s = self.clone();
        s.block_threads = s.block_threads.clamp(32, 1024);
        s.block_threads = (s.block_threads / 32).max(1) * 32;
        s.rows_per_warp = s.rows_per_warp.max(1);
        s.tile_m = s.tile_m.max(1);
        s.tile_n = s.tile_n.max(1);
        s.tile_k = s.tile_k.max(1);
        s.split_k = s.split_k.max(1);
        s.unroll = s.unroll.max(1);
        s.stages = s.stages.max(1);
        s.preload_stages = s.preload_stages.min(s.stages);
        s.occupancy.max_spills = 0;

        match arch {
            TargetArch::CudaSm75 => {
                s.pdl = PdlPolicy::disabled();
                s.warp_spec = WarpSpecialize::None;
                if s.staging == StagingMode::RegisterDirect {
                    s.staging = StagingMode::Smem;
                }
                if matches!(
                    s.load_policy,
                    LoadPolicy::TmaBulk | LoadPolicy::CpAsync | LoadPolicy::EvictFirstL2
                ) {
                    s.load_policy = LoadPolicy::StreamingCs;
                }
                if matches!(s.reduce_scope, ReduceScope::Cluster { .. }) {
                    s.reduce_scope = ReduceScope::Block;
                }
                s.mma = match s.mma {
                    MmaInst::None => match body {
                        KernelBody::TiledGemm {
                            weight_enc: QuantEncoding::Int8,
                            act_enc: QuantEncoding::Int8,
                            ..
                        } => MmaInst::CudaM8n8k16Int8,
                        KernelBody::TiledGemm {
                            weight_enc: QuantEncoding::F16,
                            act_enc: QuantEncoding::F16,
                            ..
                        } => MmaInst::CudaM16n8k8F16,
                        _ => MmaInst::None,
                    },
                    MmaInst::CudaM16n8k8F16
                    | MmaInst::CudaM16n8k8F16Accum
                    | MmaInst::CudaM8n8k16Int8 => s.mma,
                    MmaInst::CudaM16n8k32Int8 => MmaInst::CudaM8n8k16Int8,
                    MmaInst::CudaM16n8k16F16Accum => MmaInst::CudaM16n8k8F16Accum,
                    _ => MmaInst::CudaM16n8k8F16,
                };
                s.vec_bytes = s.vec_bytes.clamp(4, 16).next_power_of_two().min(16);
                s.clamp_smem_for_limit(body, arch, CUDA_SM75_MAX_SMEM_BYTES);
            }
            TargetArch::CudaSm80 | TargetArch::CudaSm86 => {
                s.pdl = PdlPolicy::disabled();
                if s.load_policy == LoadPolicy::TmaBulk {
                    s.load_policy = LoadPolicy::CpAsync;
                }
                if matches!(s.reduce_scope, ReduceScope::Cluster { .. }) {
                    s.reduce_scope = ReduceScope::Block;
                }
                s.mma = match s.mma {
                    MmaInst::None => {
                        if let KernelBody::TiledGemm {
                            weight_enc,
                            act_enc,
                            ..
                        } = body
                        {
                            if matches!(
                                (act_enc, weight_enc),
                                (QuantEncoding::Int8, QuantEncoding::Int8)
                            ) {
                                MmaInst::CudaM16n8k32Int8
                            } else if matches!(
                                (act_enc, weight_enc),
                                (
                                    QuantEncoding::Bf16 | QuantEncoding::F16,
                                    QuantEncoding::Bf16 | QuantEncoding::F16
                                )
                            ) {
                                if matches!(weight_enc, QuantEncoding::F16) {
                                    MmaInst::CudaM16n8k16F16
                                } else {
                                    MmaInst::CudaM16n8k16Bf16
                                }
                            } else {
                                MmaInst::None
                            }
                        } else {
                            MmaInst::None
                        }
                    }
                    MmaInst::CudaM16n8k16Bf16
                    | MmaInst::CudaM16n8k16F16
                    | MmaInst::CudaM16n8k16F16Accum
                    | MmaInst::CudaM16n8k32Int8
                    | MmaInst::CudaM16n8k8F16
                    | MmaInst::CudaM16n8k8F16Accum
                    | MmaInst::CudaM8n8k16Int8 => s.mma,
                    MmaInst::CudaM16n8k32Fp8F16Accum
                    | MmaInst::CudaWgmmaSm90
                    | MmaInst::CudaMxf4Nvf4Sm120
                    | MmaInst::CudaMxf8Sm120
                    | MmaInst::MetalSimdgroup8x8
                    | MmaInst::VulkanCoopMat16x16
                    | MmaInst::CpuAvx2Fma16x4
                    | MmaInst::CpuAvx2Vnni16x6
                    | MmaInst::CpuAvx2Vnni8x12
                    | MmaInst::CpuAvx512Fma32x6
                    | MmaInst::CpuNeonFma8x4 => {
                        if matches!(body.primary_encoding(), QuantEncoding::F16) {
                            MmaInst::CudaM16n8k16F16
                        } else {
                            MmaInst::CudaM16n8k16Bf16
                        }
                    }
                };
                s.vec_bytes = s.vec_bytes.clamp(4, 16).next_power_of_two().min(16);
                let smem_limit = if arch == TargetArch::CudaSm80 {
                    CUDA_SM80_MAX_SMEM_BYTES
                } else {
                    CUDA_MAX_SMEM_BYTES
                };
                s.clamp_smem_for_limit(body, arch, smem_limit);
            }
            TargetArch::CudaSm89 => {
                s.pdl = PdlPolicy::disabled();
                if s.load_policy == LoadPolicy::TmaBulk {
                    s.load_policy = LoadPolicy::CpAsync;
                }
                if matches!(s.reduce_scope, ReduceScope::Cluster { .. }) {
                    s.reduce_scope = ReduceScope::Block;
                }
                s.mma = match s.mma {
                    MmaInst::None => {
                        if let KernelBody::TiledGemm {
                            weight_enc,
                            act_enc,
                            ..
                        } = body
                        {
                            if matches!(
                                (act_enc, weight_enc),
                                (QuantEncoding::Int8, QuantEncoding::Int8)
                            ) {
                                MmaInst::CudaM16n8k32Int8
                            } else if matches!(
                                (act_enc, weight_enc),
                                (
                                    QuantEncoding::Bf16 | QuantEncoding::F16,
                                    QuantEncoding::Bf16 | QuantEncoding::F16
                                ) | (QuantEncoding::Fp8E4m3, QuantEncoding::Fp8E4m3)
                            ) {
                                if matches!(weight_enc, QuantEncoding::F16) {
                                    MmaInst::CudaM16n8k16F16
                                } else {
                                    MmaInst::CudaM16n8k16Bf16
                                }
                            } else {
                                MmaInst::None
                            }
                        } else {
                            MmaInst::None
                        }
                    }
                    MmaInst::CudaM16n8k16Bf16
                    | MmaInst::CudaM16n8k16F16
                    | MmaInst::CudaM16n8k16F16Accum
                    | MmaInst::CudaM16n8k32Int8
                    | MmaInst::CudaM16n8k32Fp8F16Accum
                    | MmaInst::CudaM16n8k8F16
                    | MmaInst::CudaM16n8k8F16Accum
                    | MmaInst::CudaM8n8k16Int8 => s.mma,
                    MmaInst::CudaWgmmaSm90
                    | MmaInst::CudaMxf4Nvf4Sm120
                    | MmaInst::CudaMxf8Sm120
                    | MmaInst::MetalSimdgroup8x8
                    | MmaInst::VulkanCoopMat16x16
                    | MmaInst::CpuAvx2Fma16x4
                    | MmaInst::CpuAvx2Vnni16x6
                    | MmaInst::CpuAvx2Vnni8x12
                    | MmaInst::CpuAvx512Fma32x6
                    | MmaInst::CpuNeonFma8x4 => {
                        if matches!(body.primary_encoding(), QuantEncoding::F16) {
                            MmaInst::CudaM16n8k16F16
                        } else {
                            MmaInst::CudaM16n8k16Bf16
                        }
                    }
                };
                s.vec_bytes = s.vec_bytes.clamp(4, 16).next_power_of_two().min(16);
                if matches!(
                    body,
                    KernelBody::SwiGluFused {
                        grouped_experts: Some(_),
                        ..
                    }
                ) {
                    s.occupancy.min_blocks_per_sm = s.occupancy.min_blocks_per_sm.min(6);
                }
                s.clamp_smem_for_limit(body, arch, CUDA_MAX_SMEM_BYTES);
            }
            TargetArch::CudaSm90a => {
                if let ReduceScope::Cluster { size } = s.reduce_scope {
                    let clamped = size.clamp(2, 16).next_power_of_two().min(16);
                    s.reduce_scope = ReduceScope::Cluster { size: clamped };
                }
                s.mma = match s.mma {
                    MmaInst::None => match body {
                        KernelBody::TiledGemm {
                            act_enc:
                                QuantEncoding::Bf16
                                | QuantEncoding::F16
                                | QuantEncoding::Fp8E4m3
                                | QuantEncoding::Int8,
                            weight_enc:
                                QuantEncoding::Bf16
                                | QuantEncoding::F16
                                | QuantEncoding::Fp8E4m3
                                | QuantEncoding::Int8,
                            ..
                        } => MmaInst::CudaWgmmaSm90,
                        _ => MmaInst::None,
                    },
                    MmaInst::CudaMxf4Nvf4Sm120
                    | MmaInst::CudaMxf8Sm120
                    | MmaInst::MetalSimdgroup8x8
                    | MmaInst::VulkanCoopMat16x16
                    | MmaInst::CpuAvx2Fma16x4
                    | MmaInst::CpuAvx2Vnni16x6
                    | MmaInst::CpuAvx2Vnni8x12
                    | MmaInst::CpuAvx512Fma32x6
                    | MmaInst::CpuNeonFma8x4 => MmaInst::CudaWgmmaSm90,
                    other => other,
                };
                s.vec_bytes = s.vec_bytes.clamp(4, 16).next_power_of_two().min(16);
                s.clamp_smem_for_limit(body, arch, CUDA_SM90_MAX_SMEM_BYTES);
            }
            TargetArch::CudaSm120a | TargetArch::CudaSm121a => {
                if let ReduceScope::Cluster { size } = s.reduce_scope {
                    let max_cluster = if arch.supports_cluster16() { 16 } else { 8 };
                    let clamped = size
                        .clamp(2, max_cluster)
                        .next_power_of_two()
                        .min(max_cluster);
                    s.reduce_scope = ReduceScope::Cluster { size: clamped };
                }
                if matches!(
                    s.mma,
                    MmaInst::CudaWgmmaSm90
                        | MmaInst::MetalSimdgroup8x8
                        | MmaInst::VulkanCoopMat16x16
                        | MmaInst::CpuAvx2Fma16x4
                        | MmaInst::CpuAvx2Vnni16x6
                        | MmaInst::CpuAvx2Vnni8x12
                        | MmaInst::CpuAvx512Fma32x6
                        | MmaInst::CpuNeonFma8x4
                ) || (s.mma == MmaInst::None
                    && matches!(
                        body,
                        KernelBody::TiledGemm {
                            act_enc: QuantEncoding::Bf16
                                | QuantEncoding::F16
                                | QuantEncoding::Fp8E4m3
                                | QuantEncoding::Int8
                                | QuantEncoding::Nvfp4,
                            weight_enc: QuantEncoding::Bf16
                                | QuantEncoding::F16
                                | QuantEncoding::Fp8E4m3
                                | QuantEncoding::Int8
                                | QuantEncoding::Nvfp4,
                            ..
                        }
                    ))
                {
                    s.mma = match body {
                        KernelBody::TiledGemm {
                            weight_enc: QuantEncoding::Nvfp4,
                            act_enc: QuantEncoding::Nvfp4,
                            ..
                        } => MmaInst::CudaMxf4Nvf4Sm120,
                        KernelBody::TiledGemm {
                            weight_enc: QuantEncoding::Int8,
                            act_enc: QuantEncoding::Int8,
                            ..
                        } => MmaInst::CudaM16n8k32Int8,
                        _ if matches!(body.primary_encoding(), QuantEncoding::F16) => {
                            MmaInst::CudaM16n8k16F16
                        }
                        _ => MmaInst::CudaM16n8k16Bf16,
                    };
                }
                s.vec_bytes = s.vec_bytes.clamp(4, 16).next_power_of_two().min(16);
                s.clamp_smem_for_limit(body, arch, CUDA_MAX_SMEM_BYTES);
            }
            TargetArch::Metal => {
                s.pdl = PdlPolicy::disabled();
                s.warp_spec = WarpSpecialize::None;
                s.l2_swizzle = L2Swizzle::None;
                if s.staging == StagingMode::RegisterDirect {
                    s.staging = StagingMode::Smem;
                }
                if matches!(s.load_policy, LoadPolicy::TmaBulk | LoadPolicy::CpAsync) {
                    s.load_policy = LoadPolicy::CachedCa;
                }
                if matches!(s.reduce_scope, ReduceScope::Cluster { .. }) {
                    s.reduce_scope = ReduceScope::Block;
                }
                s.mma = if s.mma != MmaInst::None
                    || matches!(
                        body,
                        KernelBody::TiledGemm { .. } | KernelBody::TiledGemmDesc(_)
                    ) {
                    MmaInst::MetalSimdgroup8x8
                } else {
                    MmaInst::None
                };
                if matches!(
                    body,
                    KernelBody::Contract(c)
                        if !matches!(
                            c.geometry,
                            crate::dsl::ContractGeometry::TiledGemm { .. }
                                | crate::dsl::ContractGeometry::GroupedMoeAbsVqW1 { .. }
                                | crate::dsl::ContractGeometry::GroupedMoeAbsVqW2Combine { .. }
                        )
                ) {
                    // Apple Silicon AGX peak-BW sweet spot: 2 simdgroups/TG, 2 rows/simdgroup
                    // (zero stack spills + 16-lane half-warp combine enabled).
                    s.block_threads = 64;
                    s.rows_per_warp = 2;
                }
                s.vec_bytes = s.vec_bytes.clamp(4, 16).next_power_of_two().min(16);
                s.clamp_smem_for_limit(body, arch, METAL_MAX_SMEM_BYTES);
            }
            TargetArch::RocmGfx1201
            | TargetArch::VulkanCoopMat
            | TargetArch::LevelZero
            | TargetArch::WebGpu
            | TargetArch::WebGl2 => {
                s.pdl = PdlPolicy::disabled();
                s.warp_spec = WarpSpecialize::None;
                s.l2_swizzle = L2Swizzle::None;
                if s.staging == StagingMode::RegisterDirect {
                    s.staging = StagingMode::Smem;
                }
                if matches!(s.load_policy, LoadPolicy::TmaBulk | LoadPolicy::CpAsync) {
                    s.load_policy = LoadPolicy::CachedCa;
                }
                if matches!(s.reduce_scope, ReduceScope::Cluster { .. }) {
                    s.reduce_scope = ReduceScope::Block;
                }
                s.mma = if arch == TargetArch::VulkanCoopMat
                    && (s.mma != MmaInst::None
                        || matches!(
                            body,
                            KernelBody::TiledGemm { .. } | KernelBody::TiledGemmDesc(_)
                        )) {
                    MmaInst::VulkanCoopMat16x16
                } else {
                    MmaInst::None
                };
                s.vec_bytes = s.vec_bytes.clamp(4, 16).next_power_of_two().min(16);
                s.clamp_smem_for_limit(body, arch, VULKAN_MAX_SMEM_BYTES);
            }
            TargetArch::CpuAvx512 | TargetArch::CpuAvx2 | TargetArch::CpuNeon => {
                s.pdl = PdlPolicy::disabled();
                s.warp_spec = WarpSpecialize::None;
                s.l2_swizzle = L2Swizzle::None;
                if s.staging == StagingMode::RegisterDirect {
                    s.staging = StagingMode::Smem;
                }
                s.load_policy = LoadPolicy::CachedCa;
                if matches!(s.reduce_scope, ReduceScope::Cluster { .. }) {
                    s.reduce_scope = ReduceScope::Block;
                }
                let wants_gemm = matches!(
                    body,
                    KernelBody::TiledGemm { .. } | KernelBody::TiledGemmDesc(_)
                ) || matches!(
                    body,
                    KernelBody::Contract(c)
                        if matches!(
                            c.geometry,
                            crate::dsl::ContractGeometry::TiledGemm { .. }
                                | crate::dsl::ContractGeometry::Conv2d { .. }
                        )
                );
                let wants_int8 = matches!(
                    body,
                    KernelBody::TiledGemm {
                        act_enc: QuantEncoding::U8 | QuantEncoding::Int8,
                        weight_enc: QuantEncoding::Int8,
                        ..
                    }
                ) || matches!(
                    body,
                    KernelBody::TiledGemmDesc(spec)
                        if matches!(spec.act_enc, QuantEncoding::U8 | QuantEncoding::Int8)
                            && spec.weight_enc == QuantEncoding::Int8
                ) || matches!(
                    body,
                    KernelBody::Contract(c)
                        if matches!(
                            c.geometry,
                            crate::dsl::ContractGeometry::TiledGemm { .. }
                                | crate::dsl::ContractGeometry::Conv2d { .. }
                        ) && matches!(c.act_enc, QuantEncoding::U8 | QuantEncoding::Int8)
                            && c.weight_enc == QuantEncoding::Int8
                );
                s.mma = match arch {
                    TargetArch::CpuAvx512 => match s.mma {
                        MmaInst::CpuAvx512Fma32x6
                        | MmaInst::CpuAvx2Fma16x4
                        | MmaInst::CpuAvx2Vnni16x6
                        | MmaInst::CpuAvx2Vnni8x12 => s.mma,
                        _ if wants_int8 => MmaInst::CpuAvx2Vnni16x6,
                        _ if wants_gemm || s.mma != MmaInst::None => MmaInst::CpuAvx512Fma32x6,
                        _ => MmaInst::None,
                    },
                    TargetArch::CpuAvx2 => match s.mma {
                        MmaInst::CpuAvx2Fma16x4
                        | MmaInst::CpuAvx2Vnni16x6
                        | MmaInst::CpuAvx2Vnni8x12 => s.mma,
                        _ if wants_int8 => MmaInst::CpuAvx2Vnni16x6,
                        _ if wants_gemm || s.mma != MmaInst::None => MmaInst::CpuAvx2Fma16x4,
                        _ => MmaInst::None,
                    },
                    TargetArch::CpuNeon => match s.mma {
                        MmaInst::CpuNeonFma8x4 => s.mma,
                        _ if wants_gemm || s.mma != MmaInst::None => MmaInst::CpuNeonFma8x4,
                        _ => MmaInst::None,
                    },
                    _ => unreachable!(),
                };
                s.vec_bytes = match arch {
                    TargetArch::CpuAvx512 => 64,
                    TargetArch::CpuAvx2 => 32,
                    TargetArch::CpuNeon => 16,
                    _ => unreachable!(),
                };
                s.occupancy.max_dynamic_smem = 0;
            }
        }
        s
    }

    /// Estimates shared memory bytes required by `body` under this schedule on `arch`.
    #[must_use]
    pub fn estimate_smem_bytes_for_arch(&self, body: &KernelBody, arch: TargetArch) -> usize {
        if let KernelBody::TiledGemmDesc(g) = body {
            return g
                .estimated_smem_bytes_for_arch(arch)
                .max(self.occupancy.max_dynamic_smem);
        }
        if let KernelBody::AttentionDesc(a) = body {
            return a
                .estimated_smem_bytes_for_arch(arch)
                .max(self.occupancy.max_dynamic_smem);
        }
        if let KernelBody::DflashDesc(d) = body {
            return d
                .estimated_smem_bytes_for_arch(arch)
                .max(self.occupancy.max_dynamic_smem);
        }
        if let KernelBody::UtilityDesc(u) = body {
            return u
                .estimated_smem_bytes_for_arch(arch)
                .max(self.occupancy.max_dynamic_smem);
        }
        if let KernelBody::MoeDesc(m) = body {
            return m
                .estimated_smem_bytes_for_arch(arch)
                .max(self.occupancy.max_dynamic_smem);
        }
        self.estimate_smem_bytes(body)
    }

    fn clamp_smem_for_limit(&mut self, body: &KernelBody, arch: TargetArch, limit: usize) {
        self.occupancy.max_dynamic_smem = self.occupancy.max_dynamic_smem.min(limit);
        while self.estimate_smem_bytes_for_arch(body, arch) > limit {
            if self.stages > 1 {
                self.stages -= 1;
                self.preload_stages = self.preload_stages.min(self.stages);
            } else if self.tile_k > 16 {
                self.tile_k /= 2;
            } else if self.tile_n > 16 {
                self.tile_n /= 2;
            } else if self.tile_m > 16 {
                self.tile_m /= 2;
            } else if matches!(body, KernelBody::QuantGemv { .. }) && self.split_k < 16 {
                self.split_k *= 2;
            } else {
                break;
            }
        }
    }
}

#[expect(
    clippy::too_many_lines,
    reason = "Validates structural invariants for all KernelBody variants in one cohesive match."
)]
fn validate_body_structural(body: &KernelBody) -> anyhow::Result<()> {
    match body {
        KernelBody::QuantGemv {
            m,
            k,
            grouped_experts,
            ..
        } => {
            ensure!(
                *m > 0 && *k > 0,
                "QuantGemv m ({m}) and k ({k}) must be > 0"
            );
            if let Some(e) = *grouped_experts {
                ensure!(e > 0, "QuantGemv grouped_experts must be > 0");
            }
        }
        KernelBody::TiledGemm { m, n, k, .. } => {
            ensure!(
                *m > 0 && *n > 0 && *k > 0,
                "TiledGemm dimensions ({m}, {n}, {k}) must be > 0"
            );
        }
        KernelBody::RmsNorm { hidden, eps, .. } => {
            ensure!(*hidden > 0, "RmsNorm hidden ({hidden}) must be > 0");
            ensure!(
                eps.is_finite() && *eps > 0.0,
                "RmsNorm eps ({eps}) must be finite and > 0"
            );
        }
        KernelBody::SwiGluFused {
            hidden,
            intermediate,
            grouped_experts,
            ..
        } => {
            ensure!(
                *hidden > 0 && *intermediate > 0,
                "SwiGluFused hidden ({hidden}) and intermediate ({intermediate}) must be > 0"
            );
            if let Some(e) = *grouped_experts {
                ensure!(e > 0, "SwiGluFused grouped_experts must be > 0");
            }
        }
        KernelBody::MoeCombine { hidden, top_k, .. } => {
            ensure!(
                *hidden > 0 && *top_k > 0,
                "MoeCombine hidden ({hidden}) and top_k ({top_k}) must be > 0"
            );
        }
        KernelBody::AttentionDecode {
            head_dim,
            num_q_heads,
            num_kv_heads,
            split_kv,
            sliding_window,
            logit_softcap,
            paged_block_size,
            ..
        } => {
            ensure!(*head_dim > 0, "AttentionDecode head_dim must be > 0");
            ensure!(
                *num_q_heads > 0 && *num_kv_heads > 0 && num_q_heads % num_kv_heads == 0,
                "AttentionDecode num_q_heads ({num_q_heads}) must be a positive multiple of num_kv_heads ({num_kv_heads})"
            );
            ensure!(*split_kv > 0, "AttentionDecode split_kv must be > 0");
            if let Some(w) = *sliding_window {
                ensure!(w > 0, "AttentionDecode sliding_window ({w}) must be > 0");
            }
            if let Some(cap) = *logit_softcap {
                ensure!(
                    cap.is_finite() && cap > 0.0,
                    "AttentionDecode logit_softcap ({cap}) must be finite and > 0"
                );
            }
            if let Some(bs) = *paged_block_size {
                ensure!(
                    bs > 0,
                    "AttentionDecode paged_block_size ({bs}) must be > 0"
                );
            }
        }
        KernelBody::AttentionSplitReduce {
            head_dim,
            num_q_heads,
            split_kv,
            ..
        } => {
            ensure!(
                *head_dim > 0 && *num_q_heads > 0 && *split_kv > 0,
                "AttentionSplitReduce head_dim ({head_dim}), num_q_heads ({num_q_heads}), and split_kv ({split_kv}) must be > 0"
            );
        }
        KernelBody::AttentionPrefill {
            head_dim,
            num_q_heads,
            num_kv_heads,
            sliding_window,
            logit_softcap,
            ..
        } => {
            ensure!(*head_dim > 0, "AttentionPrefill head_dim must be > 0");
            ensure!(
                *num_q_heads > 0 && *num_kv_heads > 0 && num_q_heads % num_kv_heads == 0,
                "AttentionPrefill num_q_heads ({num_q_heads}) must be a positive multiple of num_kv_heads ({num_kv_heads})"
            );
            if let Some(w) = *sliding_window {
                ensure!(w > 0, "AttentionPrefill sliding_window ({w}) must be > 0");
            }
            if let Some(cap) = *logit_softcap {
                ensure!(
                    cap.is_finite() && cap > 0.0,
                    "AttentionPrefill logit_softcap ({cap}) must be finite and > 0"
                );
            }
        }
        KernelBody::MlaDecode {
            kv_lora_rank,
            qk_rope_head_dim,
            v_head_dim,
            num_q_heads,
            split_kv,
            ..
        } => {
            ensure!(
                *kv_lora_rank > 0
                    && *qk_rope_head_dim > 0
                    && *v_head_dim > 0
                    && *num_q_heads > 0
                    && *split_kv > 0,
                "MlaDecode dimensions (kv_lora_rank={kv_lora_rank}, qk_rope_head_dim={qk_rope_head_dim}, v_head_dim={v_head_dim}, num_q_heads={num_q_heads}, split_kv={split_kv}) must all be > 0"
            );
        }
        KernelBody::RecurrentGdnStep {
            head_dim,
            num_heads,
            num_k_heads,
            ..
        } => {
            ensure!(
                *head_dim > 0 && *num_heads > 0,
                "RecurrentGdnStep head_dim ({head_dim}) and num_heads ({num_heads}) must be > 0"
            );
            if *num_k_heads > 0 {
                ensure!(
                    num_heads % num_k_heads == 0,
                    "RecurrentGdnStep num_heads ({num_heads}) must be a multiple of num_k_heads ({num_k_heads})"
                );
            }
        }
        KernelBody::CausalConv1dStep {
            channels,
            kernel_size,
            ..
        } => {
            ensure!(
                *channels > 0 && *kernel_size > 0,
                "CausalConv1dStep channels ({channels}) and kernel_size ({kernel_size}) must be > 0"
            );
        }
        KernelBody::RecurrentSsmStep {
            num_heads,
            head_dim,
            d_state,
            ..
        } => {
            ensure!(
                *num_heads > 0 && *head_dim > 0 && *d_state > 0,
                "RecurrentSsmStep num_heads ({num_heads}), head_dim ({head_dim}), and d_state ({d_state}) must be > 0"
            );
        }
        KernelBody::RopeQkNormKvWrite {
            head_dim,
            num_q_heads,
            num_kv_heads,
            rot_dim,
            rope_theta,
            ..
        } => {
            ensure!(
                *head_dim > 0 && *num_q_heads > 0 && *num_kv_heads > 0,
                "RopeQkNormKvWrite head_dim ({head_dim}), num_q_heads ({num_q_heads}), and num_kv_heads ({num_kv_heads}) must be > 0"
            );
            ensure!(
                *rot_dim <= *head_dim && rot_dim % 2 == 0,
                "RopeQkNormKvWrite rot_dim ({rot_dim}) must be even and <= head_dim ({head_dim})"
            );
            ensure!(
                rope_theta.is_finite() && *rope_theta > 0.0,
                "RopeQkNormKvWrite rope_theta ({rope_theta}) must be finite and > 0"
            );
        }
        KernelBody::CrossEntropyLoss { vocab_size, .. } => {
            ensure!(
                *vocab_size > 0,
                "CrossEntropyLoss vocab_size ({vocab_size}) must be > 0"
            );
        }
        KernelBody::RmsNormBwd { hidden, eps, .. } => {
            ensure!(*hidden > 0, "RmsNormBwd hidden ({hidden}) must be > 0");
            ensure!(
                eps.is_finite() && *eps > 0.0,
                "RmsNormBwd eps ({eps}) must be finite and > 0"
            );
        }
        KernelBody::SiluMulBwd { hidden, .. } => {
            ensure!(*hidden > 0, "SiluMulBwd hidden ({hidden}) must be > 0");
        }
        KernelBody::RopeBwd {
            head_dim,
            num_q_heads,
            num_kv_heads,
            rot_dim,
            rope_theta,
            ..
        } => {
            ensure!(
                *head_dim > 0 && *num_q_heads > 0 && *num_kv_heads > 0,
                "RopeBwd head_dim ({head_dim}), num_q_heads ({num_q_heads}), and num_kv_heads ({num_kv_heads}) must be > 0"
            );
            ensure!(
                *rot_dim <= *head_dim && rot_dim % 2 == 0,
                "RopeBwd rot_dim ({rot_dim}) must be even and <= head_dim ({head_dim})"
            );
            ensure!(
                rope_theta.is_finite() && *rope_theta > 0.0,
                "RopeBwd rope_theta ({rope_theta}) must be finite and > 0"
            );
        }
        KernelBody::AttentionBwd {
            head_dim,
            num_q_heads,
            num_kv_heads,
            ..
        } => {
            ensure!(
                *head_dim > 0 && *num_q_heads > 0 && *num_kv_heads > 0,
                "AttentionBwd head_dim ({head_dim}), num_q_heads ({num_q_heads}), and num_kv_heads ({num_kv_heads}) must be > 0"
            );
            ensure!(
                num_q_heads.is_multiple_of(*num_kv_heads),
                "AttentionBwd num_q_heads ({num_q_heads}) must be divisible by num_kv_heads ({num_kv_heads})"
            );
        }
        KernelBody::AdamWStep {
            num_elems,
            lr,
            beta1,
            beta2,
            eps,
            ..
        } => {
            ensure!(
                *num_elems > 0,
                "AdamWStep num_elems ({num_elems}) must be > 0"
            );
            ensure!(
                lr.is_finite() && *lr >= 0.0 && eps.is_finite() && *eps > 0.0,
                "AdamWStep lr ({lr}) and eps ({eps}) must be valid"
            );
            ensure!(
                (0.0..1.0).contains(beta1) && (0.0..1.0).contains(beta2),
                "AdamWStep beta1 ({beta1}) and beta2 ({beta2}) must be in [0, 1)"
            );
        }
        KernelBody::FusedElementwise {
            num_inputs,
            steps,
            output_steps,
            ..
        } => {
            ensure!(
                !steps.is_empty() && !output_steps.is_empty(),
                "FusedElementwise requires >= 1 step and >= 1 output"
            );
            for (i, step) in steps.iter().enumerate() {
                let max_idx = num_inputs + i;
                for &arg in &step.args {
                    ensure!(
                        arg < max_idx,
                        "FusedElementwise step {i} references out-of-range arg {arg} (limit {max_idx})"
                    );
                }
            }
            for &o in output_steps {
                ensure!(
                    o < steps.len(),
                    "FusedElementwise output_step {o} out of range ({})",
                    steps.len()
                );
            }
        }
        KernelBody::EmbedLookup {
            vocab_size, hidden, ..
        }
        | KernelBody::EmbedBwd {
            vocab_size, hidden, ..
        } => {
            ensure!(
                *vocab_size > 0 && *hidden > 0,
                "Embed vocab_size ({vocab_size}) and hidden ({hidden}) must be > 0"
            );
        }
        KernelBody::GradClipNorm {
            num_elems,
            max_norm,
            ..
        } => {
            ensure!(
                *num_elems > 0 && max_norm.is_finite() && *max_norm > 0.0,
                "GradClipNorm num_elems ({num_elems}) and max_norm ({max_norm}) must be > 0"
            );
        }
        KernelBody::LayerNorm { hidden, eps, .. }
        | KernelBody::LayerNormBwd { hidden, eps, .. } => {
            ensure!(
                *hidden > 0 && eps.is_finite() && *eps > 0.0,
                "LayerNorm hidden ({hidden}) and eps ({eps}) must be > 0"
            );
        }
        KernelBody::Softmax { cols, .. } => {
            ensure!(*cols > 0, "Softmax cols ({cols}) must be > 0");
        }
        KernelBody::QuantizeMxfp8 { cols, .. } => {
            ensure!(
                *cols > 0 && cols.is_multiple_of(32),
                "QuantizeMxfp8 cols ({cols}) must be a positive multiple of 32"
            );
        }
        KernelBody::HyperConnectionsMix {
            hidden,
            streams,
            eps,
            ..
        } => {
            ensure!(
                *hidden > 0 && hidden.is_multiple_of(4) && *streams > 0 && *eps > 0.0,
                "HyperConnectionsMix requires hidden % 4 == 0 ({hidden}), streams > 0 ({streams}), eps > 0 ({eps})"
            );
        }
        KernelBody::PleGatherAdd { hidden, .. } => {
            ensure!(*hidden > 0, "PleGatherAdd hidden ({hidden}) must be > 0");
        }
        KernelBody::MoeRouter {
            num_experts, top_k, ..
        } => {
            ensure!(
                *num_experts > 0 && *top_k > 0 && *top_k <= *num_experts,
                "MoeRouter requires 0 < top_k ({top_k}) <= num_experts ({num_experts})"
            );
        }
        KernelBody::ArgmaxPartials { block_threads } => {
            ensure!(
                *block_threads >= 32 && block_threads.is_multiple_of(32),
                "ArgmaxPartials block_threads ({block_threads}) must be a positive multiple of 32"
            );
        }
        KernelBody::H256QuantB256f { cols, .. } => {
            ensure!(
                *cols > 0 && cols.is_multiple_of(256),
                "H256QuantB256f cols ({cols}) must be a positive multiple of 256"
            );
        }
        KernelBody::Hint4XlGemm { m, n, k, .. } => {
            ensure!(
                *m > 0 && *n > 0 && *k > 0 && k.is_multiple_of(256),
                "Hint4XlGemm requires m>0 ({m}), n>0 ({n}), k % 256 == 0 ({k})"
            );
        }
        KernelBody::Hint4XlMoe {
            hidden,
            intermediate,
            top_k,
            ..
        } => {
            ensure!(
                *hidden > 0
                    && hidden.is_multiple_of(256)
                    && *intermediate > 0
                    && intermediate.is_multiple_of(256)
                    && *top_k > 0,
                "Hint4XlMoe requires hidden ({hidden}) and intermediate ({intermediate}) multiples of 256, top_k > 0 ({top_k})"
            );
        }
        KernelBody::ScalarKernel(s) => {
            s.validate()?;
        }
        KernelBody::BlockKernel(bk) => {
            ensure!(
                !bk.name.trim().is_empty(),
                "BlockKernel name must not be empty"
            );
            ensure!(
                !bk.abi.has_duplicate_names(),
                "BlockKernel `{}` has duplicate ABI parameter names",
                bk.name
            );
        }
        KernelBody::Contract(contract) => {
            contract.validate()?;
        }
        KernelBody::TiledGemmDesc(gemm) => {
            gemm.validate()?;
        }
        KernelBody::Scan(scan) => {
            scan.validate()?;
        }
        KernelBody::AttentionDesc(attn) => {
            attn.validate()?;
        }
        KernelBody::DflashDesc(dflash) => {
            dflash.validate()?;
        }
        KernelBody::UtilityDesc(util) => {
            util.validate()?;
        }
        KernelBody::MoeDesc(moe) => {
            moe.validate()?;
        }
        KernelBody::Custom(custom) => {
            custom.validate_structural()?;
        }
    }
    Ok(())
}
