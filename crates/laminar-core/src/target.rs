//! Unified hardware target model ([`TargetSpec`]) bridging Laminar's Kernel DSL
//! ([`TargetArch`]), Graph IR lowering ([`BackendProfile`] / [`BackendCaps`]), and
//! VRAM-budget / hybrid-offload solver.
//!
//! Every preset encodes measured or architectural compute, cache, memory-capacity,
//! interconnect, and host-CPU SIMD parameters so kernel schedules, graph fusion passes,
//! and offload planners all reason over a single source of truth.

use std::{fmt, str::FromStr};

use anyhow::{bail, ensure};
use serde::{Deserialize, Serialize};

use crate::dsl::TargetArch;
#[cfg(feature = "graph")]
use crate::graph::{BackendCaps, BackendProfile};

/// Host CPU SIMD instruction set capability used for CPU-SIMD MoE offload and host execution.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum CpuSimdKind {
    /// x86-64 AVX-512 with native BF16 dot-product (`avx512bf16`, e.g. Zen 4/5, Sapphire Rapids+).
    Avx512Bf16,
    /// x86-64 AVX-512F/VL/BW/DQ without BF16 instructions.
    Avx512,
    /// x86-64 AVX2 + FMA3 (e.g. Zen 3, Raptor Lake).
    Avx2,
    /// AArch64 ARM NEON / dotprod (e.g. Apple Silicon, Graviton).
    Neon,
    /// Portable scalar fallback without wide SIMD acceleration.
    #[default]
    Scalar,
}

impl CpuSimdKind {
    /// Short lowercase identifier for CLI tables and JSON serialization.
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Avx512Bf16 => "avx512bf16",
            Self::Avx512 => "avx512",
            Self::Avx2 => "avx2",
            Self::Neon => "neon",
            Self::Scalar => "scalar",
        }
    }

    /// Returns `true` if wide hardware SIMD acceleration is available for CPU expert kernels.
    #[must_use]
    pub const fn has_simd(self) -> bool {
        !matches!(self, Self::Scalar)
    }

    /// Relative memory-bandwidth realization factor for dequantizing & accumulating
    /// 4-bit / 8-bit MoE expert GEMVs on host CPU threads.
    #[must_use]
    pub const fn gemv_bw_efficiency(self) -> f64 {
        match self {
            Self::Avx512Bf16 => 0.92,
            Self::Avx512 => 0.86,
            Self::Neon => 0.82,
            Self::Avx2 => 0.76,
            Self::Scalar => 0.25,
        }
    }
}

impl fmt::Display for CpuSimdKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.label())
    }
}

impl FromStr for CpuSimdKind {
    type Err = anyhow::Error;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.trim().to_ascii_lowercase().as_str() {
            "avx512bf16" | "avx512-bf16" | "avx512_bf16" => Ok(Self::Avx512Bf16),
            "avx512" | "avx-512" => Ok(Self::Avx512),
            "avx2" | "avx2-fma" => Ok(Self::Avx2),
            "neon" | "arm-neon" | "aarch64" => Ok(Self::Neon),
            "scalar" | "none" => Ok(Self::Scalar),
            _ => bail!(
                "unknown CPU SIMD kind {s:?}; expected avx512bf16, avx512, avx2, neon, or scalar"
            ),
        }
    }
}

/// Complete hardware specification for a target accelerator and its host system.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[expect(
    clippy::struct_excessive_bools,
    reason = "explicit hardware feature capability flags for schedule validation and solver modeling"
)]
pub struct TargetSpec {
    /// Short canonical preset identifier (e.g. `"rtx5090"`, `"rtx4090"`, `"metal-m5-max"`).
    pub id: String,
    /// Human-readable hardware description.
    pub name: String,
    /// Kernel DSL lowering architecture.
    pub arch: TargetArch,

    // -- Compute / cache hierarchy --
    /// Streaming multiprocessor / GPU core / compute unit count (or physical CPU cores for CPU targets).
    pub sm_count: u32,
    /// Last-level device cache size in bytes (GPU L2 cache or CPU L2/SLC).
    pub l2_bytes: usize,
    /// Maximum shared / threadgroup memory per block/workgroup in bytes.
    pub max_smem_per_block: usize,
    /// Register file capacity per SM/CU in 32-bit registers.
    pub reg_file_per_sm: u32,
    /// Hardware warp / wavefront / SIMD-group / subgroup width (`32` NVIDIA/Apple, `32`/`64` AMD, `16` Intel Xe).
    pub subgroup_size: u32,

    // -- Architectural features --
    /// Supports CUDA Programmatic Dependent Launch (`sm_120a` PDL) kernel overlap.
    pub pdl_overlap: bool,
    /// Supports native hardware FP4 (`E2M1`) MMA instructions (`sm_120a`).
    pub native_fp4_mma: bool,
    /// Supports native hardware FP8 (`E4M3`/`E5M2`) MMA instructions (`sm_89+`).
    pub native_fp8_mma: bool,
    /// Supports asynchronous global-to-shared memory copies (`cp.async`).
    pub cp_async: bool,
    /// Supports Tensor Memory Accelerator bulk async copies (`sm_90+` / `sm_120a` TMA).
    pub tma: bool,
    /// Shares a unified physical memory pool between CPU and GPU (Apple Silicon, Intel Iris Xe, CPU-only).
    pub unified_memory: bool,
    /// Supports Vulkan `VK_KHR_cooperative_matrix` (AMD RDNA3/4 WMMA, Intel Arc XMX; `false` on Gen12 Xe-LP Iris Xe).
    #[serde(default)]
    pub cooperative_matrix: bool,

    // -- Memory & interconnect bandwidth --
    /// Total device VRAM (or unified RAM) capacity in GiB.
    pub vram_gib: f64,
    /// Usable VRAM (or Metal recommended working set) budget in GiB after driver/OS overhead.
    pub usable_vram_gib: f64,
    /// Effective peak device HBM/GDDR/unified memory bandwidth in GB/s.
    pub hbm_bw_gbs: f64,
    /// Effective host-to-device PCIe / UVA transfer bandwidth in GB/s.
    pub pcie_bw_gbs: f64,
    /// Total host system RAM capacity in GiB.
    pub host_ram_gib: f64,
    /// Effective host CPU DDR/LPDDR memory bandwidth in GB/s.
    pub cpu_ddr_bw_gbs: f64,
    /// Host CPU L3 cache size in bytes (e.g. 96 MiB 3D V-Cache).
    pub cpu_l3_bytes: usize,
    /// Host CPU SIMD instruction set capability.
    pub cpu_simd: CpuSimdKind,
}

impl TargetSpec {
    /// Canonical list of all built-in hardware target preset identifiers.
    pub const PRESET_IDS: &'static [&'static str] = &[
        "rtx5090",
        "rtxpro6000",
        "dgx-spark",
        "b200-sxm",
        "gb200",
        "b300",
        "h200-sxm",
        "h100-sxm",
        "rtx4090",
        "rtx5080",
        "rtx5070ti",
        "rtx4080",
        "rtx4070",
        "a100-80gb",
        "a100-40gb",
        "rtx3090",
        "titan-rtx",
        "rtx2080ti",
        "metal-m5-max",
        "metal-m4-max",
        "metal-m3-max",
        "metal-m2-ultra",
        "metal-m1-max",
        "rx7900xtx",
        "rx9070xt",
        "rocm-rx9070xt",
        "vulkan-radv",
        "vulkan-intel",
        "intel-iris-xe",
        "nuc-iris-xe",
        "nuc-iris-xe-1ch",
        "webgpu",
        "webgl2",
        "cpu-avx512",
        "cpu-neon",
    ];

    /// Returns all built-in [`TargetSpec`] presets in canonical order.
    #[must_use]
    pub fn presets() -> Vec<Self> {
        Self::PRESET_IDS
            .iter()
            .filter_map(|id| Self::from_preset(id))
            .collect()
    }

    /// Returns the canonical representative hardware preset for a [`TargetArch`].
    #[must_use]
    pub fn for_arch(arch: TargetArch) -> Self {
        let preset = match arch {
            TargetArch::CudaSm75 => "rtx2080ti",
            TargetArch::CudaSm80 => "a100-80gb",
            TargetArch::CudaSm86 => "rtx3090",
            TargetArch::CudaSm89 => "rtx4090",
            TargetArch::CudaSm90a => "h100-sxm",
            TargetArch::CudaSm100a => "b200-sxm",
            TargetArch::CudaSm120a => "rtx5090",
            TargetArch::CudaSm121a => "dgx-spark",
            TargetArch::RocmGfx1201 => "rocm-rx9070xt",
            TargetArch::Metal => "metal-m5-max",
            TargetArch::VulkanCoopMat => "rx7900xtx",
            TargetArch::LevelZero => "nuc-iris-xe",
            TargetArch::WebGpu => "webgpu",
            TargetArch::WebGl2 => "webgl2",
            TargetArch::CpuAvx512 => "cpu-avx512",
            TargetArch::CpuAvx2 => "cpu-avx2",
            TargetArch::CpuNeon => "cpu-neon",
        };
        Self::from_preset(preset).expect("every TargetArch has a canonical preset")
    }

    /// Looks up a built-in hardware preset by canonical name or common alias.
    #[must_use]
    #[expect(
        clippy::too_many_lines,
        reason = "built-in hardware table covering 12 NVIDIA, Apple Metal, Vulkan, and CPU targets"
    )]
    pub fn from_preset(name: &str) -> Option<Self> {
        const KIB: usize = 1024;
        const MIB: usize = 1024 * 1024;

        match name.trim().to_ascii_lowercase().as_str() {
            "rtx5090" | "rtx-5090" | "5090" | "sm120" | "sm_120a" | "cuda-sm120a" => Some(Self {
                id: "rtx5090".to_owned(),
                name: "NVIDIA GeForce RTX 5090 (Blackwell sm_120a)".to_owned(),
                arch: TargetArch::CudaSm120a,
                sm_count: 170,
                l2_bytes: 96 * MIB,
                max_smem_per_block: 99 * KIB,
                reg_file_per_sm: 65_536,
                subgroup_size: 32,
                pdl_overlap: true,
                native_fp4_mma: true,
                native_fp8_mma: true,
                cp_async: true,
                tma: true,
                unified_memory: false,
                cooperative_matrix: false,
                vram_gib: 32.0,
                usable_vram_gib: 30.8,
                hbm_bw_gbs: 1697.5,
                pcie_bw_gbs: 53.6,
                host_ram_gib: 128.0,
                cpu_ddr_bw_gbs: 70.0,
                cpu_l3_bytes: 96 * MIB,
                cpu_simd: CpuSimdKind::Avx512Bf16,
            }),
            "rtxpro6000" | "rtx-pro-6000" | "pro6000" => Some(Self {
                id: "rtxpro6000".to_owned(),
                name: "NVIDIA RTX PRO 6000 Blackwell (sm_120a)".to_owned(),
                arch: TargetArch::CudaSm120a,
                sm_count: 188,
                l2_bytes: 96 * MIB,
                max_smem_per_block: 99 * KIB,
                reg_file_per_sm: 65_536,
                subgroup_size: 32,
                pdl_overlap: true,
                native_fp4_mma: true,
                native_fp8_mma: true,
                cp_async: true,
                tma: true,
                unified_memory: false,
                cooperative_matrix: false,
                vram_gib: 96.0,
                usable_vram_gib: 93.0,
                hbm_bw_gbs: 1792.0,
                pcie_bw_gbs: 55.0,
                host_ram_gib: 256.0,
                cpu_ddr_bw_gbs: 120.0,
                cpu_l3_bytes: 128 * MIB,
                cpu_simd: CpuSimdKind::Avx512Bf16,
            }),
            "dgx-spark" | "dgx_spark" | "spark" | "gb10" | "sm121" | "sm121a" | "sm_121a"
            | "cuda-sm121a" => Some(Self {
                id: "dgx-spark".to_owned(),
                name: "NVIDIA DGX Spark GB10 (Blackwell sm_121a)".to_owned(),
                arch: TargetArch::CudaSm121a,
                sm_count: 48,
                l2_bytes: 24 * MIB,
                max_smem_per_block: 99 * KIB,
                reg_file_per_sm: 65_536,
                subgroup_size: 32,
                pdl_overlap: true,
                native_fp4_mma: true,
                native_fp8_mma: true,
                cp_async: true,
                tma: true,
                unified_memory: true,
                cooperative_matrix: false,
                vram_gib: 128.0,
                usable_vram_gib: 115.0,
                hbm_bw_gbs: 273.0,
                pcie_bw_gbs: 273.0,
                host_ram_gib: 128.0,
                cpu_ddr_bw_gbs: 273.0,
                cpu_l3_bytes: 16 * MIB,
                cpu_simd: CpuSimdKind::Neon,
            }),
            "b200-sxm" | "b200" | "sm100" | "sm100a" | "sm_100a" | "cuda-sm100a"
            | "blackwell-dc" => Some(Self {
                id: "b200-sxm".to_owned(),
                name: "NVIDIA B200 SXM 180GB (Datacenter Blackwell sm_100a)".to_owned(),
                arch: TargetArch::CudaSm100a,
                sm_count: 148,
                l2_bytes: 96 * MIB,
                max_smem_per_block: 228 * KIB,
                reg_file_per_sm: 65_536,
                subgroup_size: 32,
                pdl_overlap: true,
                native_fp4_mma: true,
                native_fp8_mma: true,
                cp_async: true,
                tma: true,
                unified_memory: false,
                cooperative_matrix: false,
                vram_gib: 180.0,
                usable_vram_gib: 176.0,
                hbm_bw_gbs: 8000.0,
                pcie_bw_gbs: 64.0,
                host_ram_gib: 512.0,
                cpu_ddr_bw_gbs: 300.0,
                cpu_l3_bytes: 128 * MIB,
                cpu_simd: CpuSimdKind::Avx512Bf16,
            }),
            "gb200" | "gb200-nvl72" => Some(Self {
                id: "gb200".to_owned(),
                name: "NVIDIA GB200 Grace Blackwell Superchip (sm_100a)".to_owned(),
                arch: TargetArch::CudaSm100a,
                sm_count: 148,
                l2_bytes: 96 * MIB,
                max_smem_per_block: 228 * KIB,
                reg_file_per_sm: 65_536,
                subgroup_size: 32,
                pdl_overlap: true,
                native_fp4_mma: true,
                native_fp8_mma: true,
                cp_async: true,
                tma: true,
                unified_memory: false,
                cooperative_matrix: false,
                vram_gib: 180.0,
                usable_vram_gib: 176.0,
                hbm_bw_gbs: 8000.0,
                pcie_bw_gbs: 450.0,
                host_ram_gib: 480.0,
                cpu_ddr_bw_gbs: 512.0,
                cpu_l3_bytes: 114 * MIB,
                cpu_simd: CpuSimdKind::Neon,
            }),
            "b300" | "b300-sxm" | "gb300" => Some(Self {
                id: "b300".to_owned(),
                name: "NVIDIA B300 Blackwell Ultra 288GB (sm_100a)".to_owned(),
                arch: TargetArch::CudaSm100a,
                sm_count: 160,
                l2_bytes: 96 * MIB,
                max_smem_per_block: 228 * KIB,
                reg_file_per_sm: 65_536,
                subgroup_size: 32,
                pdl_overlap: true,
                native_fp4_mma: true,
                native_fp8_mma: true,
                cp_async: true,
                tma: true,
                unified_memory: false,
                cooperative_matrix: false,
                vram_gib: 288.0,
                usable_vram_gib: 282.0,
                hbm_bw_gbs: 8000.0,
                pcie_bw_gbs: 128.0,
                host_ram_gib: 512.0,
                cpu_ddr_bw_gbs: 350.0,
                cpu_l3_bytes: 128 * MIB,
                cpu_simd: CpuSimdKind::Avx512Bf16,
            }),
            "h200-sxm" | "h200" => Some(Self {
                id: "h200-sxm".to_owned(),
                name: "NVIDIA H200 SXM (Hopper sm_90a)".to_owned(),
                arch: TargetArch::CudaSm90a,
                sm_count: 132,
                l2_bytes: 50 * MIB,
                max_smem_per_block: 227 * KIB,
                reg_file_per_sm: 65_536,
                subgroup_size: 32,
                pdl_overlap: true,
                native_fp4_mma: false,
                native_fp8_mma: true,
                cp_async: true,
                tma: true,
                unified_memory: false,
                cooperative_matrix: false,
                vram_gib: 141.0,
                usable_vram_gib: 138.0,
                hbm_bw_gbs: 4800.0,
                pcie_bw_gbs: 64.0,
                host_ram_gib: 512.0,
                cpu_ddr_bw_gbs: 250.0,
                cpu_l3_bytes: 128 * MIB,
                cpu_simd: CpuSimdKind::Avx512Bf16,
            }),
            "h100-sxm" | "h100" | "sm90" | "sm90a" | "sm_90a" | "cuda-sm90a" | "hopper" => {
                Some(Self {
                    id: "h100-sxm".to_owned(),
                    name: "NVIDIA H100 SXM5 80GB (Hopper sm_90a)".to_owned(),
                    arch: TargetArch::CudaSm90a,
                    sm_count: 132,
                    l2_bytes: 50 * MIB,
                    max_smem_per_block: 227 * KIB,
                    reg_file_per_sm: 65_536,
                    subgroup_size: 32,
                    pdl_overlap: true,
                    native_fp4_mma: false,
                    native_fp8_mma: true,
                    cp_async: true,
                    tma: true,
                    unified_memory: false,
                cooperative_matrix: false,
                    vram_gib: 80.0,
                    usable_vram_gib: 77.5,
                    hbm_bw_gbs: 3350.0,
                    pcie_bw_gbs: 64.0,
                    host_ram_gib: 256.0,
                    cpu_ddr_bw_gbs: 200.0,
                    cpu_l3_bytes: 128 * MIB,
                    cpu_simd: CpuSimdKind::Avx512Bf16,
                })
            }
            "rtx4090" | "rtx-4090" | "4090" | "sm89" | "sm_89" | "cuda-sm89" => Some(Self {
                id: "rtx4090".to_owned(),
                name: "NVIDIA GeForce RTX 4090 (Ada sm_89)".to_owned(),
                arch: TargetArch::CudaSm89,
                sm_count: 128,
                l2_bytes: 72 * MIB,
                max_smem_per_block: 99 * KIB,
                reg_file_per_sm: 65_536,
                subgroup_size: 32,
                pdl_overlap: false,
                native_fp4_mma: false,
                native_fp8_mma: true,
                cp_async: true,
                tma: false,
                unified_memory: false,
                cooperative_matrix: false,
                vram_gib: 24.0,
                usable_vram_gib: 23.0,
                hbm_bw_gbs: 953.8,
                pcie_bw_gbs: 24.0,
                host_ram_gib: 31.0,
                cpu_ddr_bw_gbs: 43.9,
                cpu_l3_bytes: 32 * MIB,
                cpu_simd: CpuSimdKind::Avx2,
            }),
            "rtx5080" | "rtx-5080" | "5080" => Some(Self {
                id: "rtx5080".to_owned(),
                name: "NVIDIA GeForce RTX 5080 (Blackwell sm_120a)".to_owned(),
                arch: TargetArch::CudaSm120a,
                sm_count: 84,
                l2_bytes: 64 * MIB,
                max_smem_per_block: 99 * KIB,
                reg_file_per_sm: 65_536,
                subgroup_size: 32,
                pdl_overlap: true,
                native_fp4_mma: true,
                native_fp8_mma: true,
                cp_async: true,
                tma: true,
                unified_memory: false,
                cooperative_matrix: false,
                vram_gib: 16.0,
                usable_vram_gib: 15.2,
                hbm_bw_gbs: 960.0,
                pcie_bw_gbs: 52.0,
                host_ram_gib: 64.0,
                cpu_ddr_bw_gbs: 65.0,
                cpu_l3_bytes: 64 * MIB,
                cpu_simd: CpuSimdKind::Avx512Bf16,
            }),
            "rtx5070ti" | "rtx-5070ti" | "rtx-5070-ti" | "5070ti" => Some(Self {
                id: "rtx5070ti".to_owned(),
                name: "NVIDIA GeForce RTX 5070 Ti (Blackwell sm_120a)".to_owned(),
                arch: TargetArch::CudaSm120a,
                sm_count: 70,
                l2_bytes: 48 * MIB,
                max_smem_per_block: 99 * KIB,
                reg_file_per_sm: 65_536,
                subgroup_size: 32,
                pdl_overlap: true,
                native_fp4_mma: true,
                native_fp8_mma: true,
                cp_async: true,
                tma: true,
                unified_memory: false,
                cooperative_matrix: false,
                vram_gib: 16.0,
                usable_vram_gib: 15.2,
                hbm_bw_gbs: 896.0,
                pcie_bw_gbs: 52.0,
                host_ram_gib: 64.0,
                cpu_ddr_bw_gbs: 65.0,
                cpu_l3_bytes: 32 * MIB,
                cpu_simd: CpuSimdKind::Avx2,
            }),
            "rtx4080" | "rtx-4080" | "4080" => Some(Self {
                id: "rtx4080".to_owned(),
                name: "NVIDIA GeForce RTX 4080 (Ada sm_89)".to_owned(),
                arch: TargetArch::CudaSm89,
                sm_count: 76,
                l2_bytes: 64 * MIB,
                max_smem_per_block: 99 * KIB,
                reg_file_per_sm: 65_536,
                subgroup_size: 32,
                pdl_overlap: false,
                native_fp4_mma: false,
                native_fp8_mma: true,
                cp_async: true,
                tma: false,
                unified_memory: false,
                cooperative_matrix: false,
                vram_gib: 16.0,
                usable_vram_gib: 15.2,
                hbm_bw_gbs: 716.8,
                pcie_bw_gbs: 24.0,
                host_ram_gib: 32.0,
                cpu_ddr_bw_gbs: 45.0,
                cpu_l3_bytes: 32 * MIB,
                cpu_simd: CpuSimdKind::Avx2,
            }),
            "rtx4070" | "rtx-4070" | "4070" => Some(Self {
                id: "rtx4070".to_owned(),
                name: "NVIDIA GeForce RTX 4070 (Ada sm_89)".to_owned(),
                arch: TargetArch::CudaSm89,
                sm_count: 46,
                l2_bytes: 36 * MIB,
                max_smem_per_block: 99 * KIB,
                reg_file_per_sm: 65_536,
                subgroup_size: 32,
                pdl_overlap: false,
                native_fp4_mma: false,
                native_fp8_mma: true,
                cp_async: true,
                tma: false,
                unified_memory: false,
                cooperative_matrix: false,
                vram_gib: 12.0,
                usable_vram_gib: 11.2,
                hbm_bw_gbs: 504.0,
                pcie_bw_gbs: 24.0,
                host_ram_gib: 32.0,
                cpu_ddr_bw_gbs: 45.0,
                cpu_l3_bytes: 32 * MIB,
                cpu_simd: CpuSimdKind::Avx2,
            }),
            "a100-80gb" | "a100-sxm" | "a100" | "sm80" | "sm_80" | "cuda-sm80" => Some(Self {
                id: "a100-80gb".to_owned(),
                name: "NVIDIA A100 SXM4 80GB (Ampere sm_80)".to_owned(),
                arch: TargetArch::CudaSm80,
                sm_count: 108,
                l2_bytes: 40 * MIB,
                max_smem_per_block: 163 * KIB,
                reg_file_per_sm: 65_536,
                subgroup_size: 32,
                pdl_overlap: false,
                native_fp4_mma: false,
                native_fp8_mma: false,
                cp_async: true,
                tma: false,
                unified_memory: false,
                cooperative_matrix: false,
                vram_gib: 80.0,
                usable_vram_gib: 77.5,
                hbm_bw_gbs: 2039.0,
                pcie_bw_gbs: 32.0,
                host_ram_gib: 256.0,
                cpu_ddr_bw_gbs: 180.0,
                cpu_l3_bytes: 128 * MIB,
                cpu_simd: CpuSimdKind::Avx512,
            }),
            "a100-40gb" | "a100-pcie" => Some(Self {
                id: "a100-40gb".to_owned(),
                name: "NVIDIA A100 40GB (Ampere sm_80)".to_owned(),
                arch: TargetArch::CudaSm80,
                sm_count: 108,
                l2_bytes: 40 * MIB,
                max_smem_per_block: 163 * KIB,
                reg_file_per_sm: 65_536,
                subgroup_size: 32,
                pdl_overlap: false,
                native_fp4_mma: false,
                native_fp8_mma: false,
                cp_async: true,
                tma: false,
                unified_memory: false,
                cooperative_matrix: false,
                vram_gib: 40.0,
                usable_vram_gib: 38.5,
                hbm_bw_gbs: 1555.0,
                pcie_bw_gbs: 32.0,
                host_ram_gib: 128.0,
                cpu_ddr_bw_gbs: 100.0,
                cpu_l3_bytes: 64 * MIB,
                cpu_simd: CpuSimdKind::Avx512,
            }),
            "rtx3090" | "rtx-3090" | "3090" | "sm86" | "sm_86" | "cuda-sm86" => Some(Self {
                id: "rtx3090".to_owned(),
                name: "NVIDIA GeForce RTX 3090 (Ampere sm_86)".to_owned(),
                arch: TargetArch::CudaSm86,
                sm_count: 82,
                l2_bytes: 6 * MIB,
                max_smem_per_block: 99 * KIB,
                reg_file_per_sm: 65_536,
                subgroup_size: 32,
                pdl_overlap: false,
                native_fp4_mma: false,
                native_fp8_mma: false,
                cp_async: true,
                tma: false,
                unified_memory: false,
                cooperative_matrix: false,
                vram_gib: 24.0,
                usable_vram_gib: 22.8,
                hbm_bw_gbs: 936.2,
                pcie_bw_gbs: 24.0,
                host_ram_gib: 64.0,
                cpu_ddr_bw_gbs: 50.0,
                cpu_l3_bytes: 32 * MIB,
                cpu_simd: CpuSimdKind::Avx2,
            }),
            "titan-rtx" | "titanrtx" | "titan" => Some(Self {
                id: "titan-rtx".to_owned(),
                name: "NVIDIA TITAN RTX (Turing sm_75)".to_owned(),
                arch: TargetArch::CudaSm75,
                sm_count: 72,
                l2_bytes: 6 * MIB,
                max_smem_per_block: 64 * KIB,
                reg_file_per_sm: 65_536,
                subgroup_size: 32,
                pdl_overlap: false,
                native_fp4_mma: false,
                native_fp8_mma: false,
                cp_async: false,
                tma: false,
                unified_memory: false,
                cooperative_matrix: false,
                vram_gib: 24.0,
                usable_vram_gib: 22.8,
                hbm_bw_gbs: 672.0,
                pcie_bw_gbs: 15.0,
                host_ram_gib: 64.0,
                cpu_ddr_bw_gbs: 45.0,
                cpu_l3_bytes: 32 * MIB,
                cpu_simd: CpuSimdKind::Avx2,
            }),
            "rtx2080ti" | "rtx-2080-ti" | "2080ti" | "sm75" | "sm_75" | "cuda-sm75" => Some(Self {
                id: "rtx2080ti".to_owned(),
                name: "NVIDIA GeForce RTX 2080 Ti (Turing sm_75)".to_owned(),
                arch: TargetArch::CudaSm75,
                sm_count: 68,
                l2_bytes: 5500 * KIB,
                max_smem_per_block: 64 * KIB,
                reg_file_per_sm: 65_536,
                subgroup_size: 32,
                pdl_overlap: false,
                native_fp4_mma: false,
                native_fp8_mma: false,
                cp_async: false,
                tma: false,
                unified_memory: false,
                cooperative_matrix: false,
                vram_gib: 11.0,
                usable_vram_gib: 10.2,
                hbm_bw_gbs: 616.0,
                pcie_bw_gbs: 15.0,
                host_ram_gib: 32.0,
                cpu_ddr_bw_gbs: 40.0,
                cpu_l3_bytes: 16 * MIB,
                cpu_simd: CpuSimdKind::Avx2,
            }),
            "metal-m5-max" | "m5-max" | "m5max" | "metal" => Some(Self {
                id: "metal-m5-max".to_owned(),
                name: "Apple M5 Max (Metal 3.x Unified Memory)".to_owned(),
                arch: TargetArch::Metal,
                sm_count: 40,
                l2_bytes: 48 * MIB,
                max_smem_per_block: 32 * KIB,
                reg_file_per_sm: 65_536,
                subgroup_size: 32,
                pdl_overlap: false,
                native_fp4_mma: false,
                native_fp8_mma: false,
                cp_async: false,
                tma: false,
                unified_memory: true,
                cooperative_matrix: false,
                vram_gib: 128.0,
                usable_vram_gib: 107.5,
                hbm_bw_gbs: 532.0,
                pcie_bw_gbs: 532.0,
                host_ram_gib: 128.0,
                cpu_ddr_bw_gbs: 532.0,
                cpu_l3_bytes: 48 * MIB,
                cpu_simd: CpuSimdKind::Neon,
            }),
            "metal-m4-max" | "m4-max" | "m4max" => Some(Self {
                id: "metal-m4-max".to_owned(),
                name: "Apple M4 Max (Metal 3.x Unified Memory)".to_owned(),
                arch: TargetArch::Metal,
                sm_count: 40,
                l2_bytes: 48 * MIB,
                max_smem_per_block: 32 * KIB,
                reg_file_per_sm: 65_536,
                subgroup_size: 32,
                pdl_overlap: false,
                native_fp4_mma: false,
                native_fp8_mma: false,
                cp_async: false,
                tma: false,
                unified_memory: true,
                cooperative_matrix: false,
                vram_gib: 128.0,
                usable_vram_gib: 107.5,
                hbm_bw_gbs: 546.0,
                pcie_bw_gbs: 546.0,
                host_ram_gib: 128.0,
                cpu_ddr_bw_gbs: 546.0,
                cpu_l3_bytes: 48 * MIB,
                cpu_simd: CpuSimdKind::Neon,
            }),
            "metal-m3-max" | "m3-max" | "m3max" => Some(Self {
                id: "metal-m3-max".to_owned(),
                name: "Apple M3 Max (Metal 3.x Unified Memory)".to_owned(),
                arch: TargetArch::Metal,
                sm_count: 40,
                l2_bytes: 48 * MIB,
                max_smem_per_block: 32 * KIB,
                reg_file_per_sm: 65_536,
                subgroup_size: 32,
                pdl_overlap: false,
                native_fp4_mma: false,
                native_fp8_mma: false,
                cp_async: false,
                tma: false,
                unified_memory: true,
                cooperative_matrix: false,
                vram_gib: 128.0,
                usable_vram_gib: 107.5,
                hbm_bw_gbs: 400.0,
                pcie_bw_gbs: 400.0,
                host_ram_gib: 128.0,
                cpu_ddr_bw_gbs: 400.0,
                cpu_l3_bytes: 48 * MIB,
                cpu_simd: CpuSimdKind::Neon,
            }),
            "metal-m2-ultra" | "m2-ultra" | "m2ultra" => Some(Self {
                id: "metal-m2-ultra".to_owned(),
                name: "Apple M2 Ultra (Metal 3.x Unified Memory)".to_owned(),
                arch: TargetArch::Metal,
                sm_count: 76,
                l2_bytes: 96 * MIB,
                max_smem_per_block: 32 * KIB,
                reg_file_per_sm: 65_536,
                subgroup_size: 32,
                pdl_overlap: false,
                native_fp4_mma: false,
                native_fp8_mma: false,
                cp_async: false,
                tma: false,
                unified_memory: true,
                cooperative_matrix: false,
                vram_gib: 192.0,
                usable_vram_gib: 161.0,
                hbm_bw_gbs: 800.0,
                pcie_bw_gbs: 800.0,
                host_ram_gib: 192.0,
                cpu_ddr_bw_gbs: 800.0,
                cpu_l3_bytes: 96 * MIB,
                cpu_simd: CpuSimdKind::Neon,
            }),
            "metal-m1-max" | "m1-max" | "m1max" => Some(Self {
                id: "metal-m1-max".to_owned(),
                name: "Apple M1 Max (Metal 3.x Unified Memory)".to_owned(),
                arch: TargetArch::Metal,
                sm_count: 32,
                l2_bytes: 48 * MIB,
                max_smem_per_block: 32 * KIB,
                reg_file_per_sm: 65_536,
                subgroup_size: 32,
                pdl_overlap: false,
                native_fp4_mma: false,
                native_fp8_mma: false,
                cp_async: false,
                tma: false,
                unified_memory: true,
                cooperative_matrix: false,
                vram_gib: 64.0,
                usable_vram_gib: 53.7,
                hbm_bw_gbs: 400.0,
                pcie_bw_gbs: 400.0,
                host_ram_gib: 64.0,
                cpu_ddr_bw_gbs: 400.0,
                cpu_l3_bytes: 48 * MIB,
                cpu_simd: CpuSimdKind::Neon,
            }),
            "rx7900xtx" | "7900xtx" | "rdna3" => Some(Self {
                id: "rx7900xtx".to_owned(),
                name: "AMD Radeon RX 7900 XTX (RDNA3 Vulkan RADV)".to_owned(),
                arch: TargetArch::VulkanCoopMat,
                sm_count: 96,
                l2_bytes: 96 * MIB,
                max_smem_per_block: 64 * KIB,
                reg_file_per_sm: 65_536,
                subgroup_size: 32,
                pdl_overlap: false,
                native_fp4_mma: false,
                native_fp8_mma: false,
                cp_async: false,
                tma: false,
                unified_memory: false,
                cooperative_matrix: true,
                vram_gib: 24.0,
                usable_vram_gib: 22.8,
                hbm_bw_gbs: 960.0,
                pcie_bw_gbs: 24.0,
                host_ram_gib: 64.0,
                cpu_ddr_bw_gbs: 60.0,
                cpu_l3_bytes: 64 * MIB,
                cpu_simd: CpuSimdKind::Avx512,
            }),
            "rx9070xt" | "9070xt" | "rdna4" => Some(Self {
                id: "rx9070xt".to_owned(),
                name: "AMD Radeon RX 9070 XT (RDNA4 Vulkan RADV)".to_owned(),
                arch: TargetArch::VulkanCoopMat,
                sm_count: 64,
                l2_bytes: 64 * MIB,
                max_smem_per_block: 64 * KIB,
                reg_file_per_sm: 65_536,
                subgroup_size: 32,
                pdl_overlap: false,
                native_fp4_mma: false,
                native_fp8_mma: true,
                cp_async: false,
                tma: false,
                unified_memory: false,
                cooperative_matrix: true,
                vram_gib: 16.0,
                usable_vram_gib: 15.2,
                hbm_bw_gbs: 640.0,
                pcie_bw_gbs: 52.0,
                host_ram_gib: 64.0,
                cpu_ddr_bw_gbs: 65.0,
                cpu_l3_bytes: 64 * MIB,
                cpu_simd: CpuSimdKind::Avx512,
            }),
            "rocm-rx9070xt" | "rocm-9070xt" | "rx9070xt-rocm" | "gfx1201" | "rocm" => Some(Self {
                id: "rocm-rx9070xt".to_owned(),
                name: "AMD Radeon RX 9070 XT (RDNA4 ROCm/HIP gfx1201)".to_owned(),
                arch: TargetArch::RocmGfx1201,
                sm_count: 64,
                l2_bytes: 64 * MIB,
                max_smem_per_block: 64 * KIB,
                reg_file_per_sm: 65_536,
                subgroup_size: 32,
                pdl_overlap: false,
                native_fp4_mma: false,
                native_fp8_mma: true,
                cp_async: false,
                tma: false,
                unified_memory: false,
                cooperative_matrix: true,
                vram_gib: 16.0,
                usable_vram_gib: 15.2,
                hbm_bw_gbs: 640.0,
                pcie_bw_gbs: 52.0,
                host_ram_gib: 48.0,
                cpu_ddr_bw_gbs: 65.0,
                cpu_l3_bytes: 128 * MIB,
                cpu_simd: CpuSimdKind::Avx512Bf16,
            }),
            "vulkan-radv" | "radv" | "amd-vulkan" | "vulkan" => Some(Self {
                id: "vulkan-radv".to_owned(),
                name: "AMD RDNA3/4 Vulkan RADV (subgroup 64/32)".to_owned(),
                arch: TargetArch::VulkanCoopMat,
                sm_count: 96,
                l2_bytes: 96 * MIB,
                max_smem_per_block: 64 * KIB,
                reg_file_per_sm: 65_536,
                subgroup_size: 64,
                pdl_overlap: false,
                native_fp4_mma: false,
                native_fp8_mma: false,
                cp_async: false,
                tma: false,
                unified_memory: false,
                cooperative_matrix: true,
                vram_gib: 24.0,
                usable_vram_gib: 22.8,
                hbm_bw_gbs: 960.0,
                pcie_bw_gbs: 24.0,
                host_ram_gib: 64.0,
                cpu_ddr_bw_gbs: 60.0,
                cpu_l3_bytes: 64 * MIB,
                cpu_simd: CpuSimdKind::Avx512,
            }),
            "vulkan-intel" | "intel-vulkan" | "intel-xe" => Some(Self {
                id: "vulkan-intel".to_owned(),
                name: "Intel Arc Xe Vulkan (subgroup 16)".to_owned(),
                arch: TargetArch::VulkanCoopMat,
                sm_count: 32,
                l2_bytes: 16 * MIB,
                max_smem_per_block: 48 * KIB,
                reg_file_per_sm: 32_768,
                subgroup_size: 16,
                pdl_overlap: false,
                native_fp4_mma: false,
                native_fp8_mma: false,
                cp_async: false,
                tma: false,
                unified_memory: false,
                cooperative_matrix: true,
                vram_gib: 16.0,
                usable_vram_gib: 14.8,
                hbm_bw_gbs: 512.0,
                pcie_bw_gbs: 24.0,
                host_ram_gib: 32.0,
                cpu_ddr_bw_gbs: 50.0,
                cpu_l3_bytes: 24 * MIB,
                cpu_simd: CpuSimdKind::Avx2,
            }),
            "intel-iris-xe" | "iris-xe" | "vulkan-iris-xe" | "rpl-p" => Some(Self {
                id: "intel-iris-xe".to_owned(),
                name: "Intel Iris Xe Graphics (RPL-P, Vulkan 1.4 ANV, 96 EU)".to_owned(),
                arch: TargetArch::VulkanCoopMat,
                sm_count: 12,
                l2_bytes: 4 * MIB,
                max_smem_per_block: 32 * KIB,
                reg_file_per_sm: 32_768,
                subgroup_size: 32,
                pdl_overlap: false,
                native_fp4_mma: false,
                native_fp8_mma: false,
                cp_async: false,
                tma: false,
                unified_memory: true,
                cooperative_matrix: false,
                vram_gib: 30.0,
                usable_vram_gib: 24.0,
                hbm_bw_gbs: 68.0,
                pcie_bw_gbs: 68.0,
                host_ram_gib: 30.0,
                cpu_ddr_bw_gbs: 68.0,
                cpu_l3_bytes: 18 * MIB,
                cpu_simd: CpuSimdKind::Avx2,
            }),
            "nuc-iris-xe" | "nuc13-iris-xe" | "i7-1360p" => Some(Self {
                id: "nuc-iris-xe".to_owned(),
                name: "Intel NUC 13 Pro i7-1360P Iris Xe (Gen12 Xe-LP, 96 EU / 6 subslices, 2ch DDR4-3200)".to_owned(),
                arch: TargetArch::VulkanCoopMat,
                sm_count: 6,
                l2_bytes: 3_932_160,
                max_smem_per_block: 65_536,
                reg_file_per_sm: 65_536,
                subgroup_size: 16,
                pdl_overlap: false,
                native_fp4_mma: false,
                native_fp8_mma: false,
                cp_async: false,
                tma: false,
                unified_memory: true,
                cooperative_matrix: false,
                vram_gib: 30.0,
                usable_vram_gib: 24.0,
                hbm_bw_gbs: 42.0,
                pcie_bw_gbs: 42.0,
                host_ram_gib: 30.0,
                cpu_ddr_bw_gbs: 42.0,
                cpu_l3_bytes: 18 * MIB,
                cpu_simd: CpuSimdKind::Avx2,
            }),
            "nuc-iris-xe-1ch" | "nuc13-iris-xe-1ch" => Some(Self {
                id: "nuc-iris-xe-1ch".to_owned(),
                name: "Intel NUC 13 Pro i7-1360P Iris Xe (Gen12 Xe-LP, 96 EU / 6 subslices, 1ch DDR4-3200)".to_owned(),
                arch: TargetArch::VulkanCoopMat,
                sm_count: 6,
                l2_bytes: 3_932_160,
                max_smem_per_block: 65_536,
                reg_file_per_sm: 65_536,
                subgroup_size: 16,
                pdl_overlap: false,
                native_fp4_mma: false,
                native_fp8_mma: false,
                cp_async: false,
                tma: false,
                unified_memory: true,
                cooperative_matrix: false,
                vram_gib: 16.0,
                usable_vram_gib: 13.44,
                hbm_bw_gbs: 20.0,
                pcie_bw_gbs: 20.0,
                host_ram_gib: 16.0,
                cpu_ddr_bw_gbs: 20.0,
                cpu_l3_bytes: 18 * MIB,
                cpu_simd: CpuSimdKind::Avx2,
            }),
            "webgpu" | "wgpu" | "wgsl" => Some(Self {
                id: "webgpu".to_owned(),
                name: "Portable WebGPU WGSL 1.0 Compute GPU (Browser / wgpu)".to_owned(),
                arch: TargetArch::WebGpu,
                sm_count: 16,
                l2_bytes: 8 * MIB,
                max_smem_per_block: 16 * KIB,
                reg_file_per_sm: 32_768,
                subgroup_size: 32,
                pdl_overlap: false,
                native_fp4_mma: false,
                native_fp8_mma: false,
                cp_async: false,
                tma: false,
                unified_memory: true,
                cooperative_matrix: false,
                vram_gib: 8.0,
                usable_vram_gib: 4.0,
                hbm_bw_gbs: 200.0,
                pcie_bw_gbs: 32.0,
                host_ram_gib: 16.0,
                cpu_ddr_bw_gbs: 100.0,
                cpu_l3_bytes: 16 * MIB,
                cpu_simd: CpuSimdKind::Scalar,
            }),
            "webgl2" | "webgl" | "gles3" => Some(Self {
                id: "webgl2".to_owned(),
                name: "Portable WebGL2 (GLSL ES 3.00) Texture-Compute GPU".to_owned(),
                arch: TargetArch::WebGl2,
                sm_count: 8,
                l2_bytes: 4 * MIB,
                max_smem_per_block: 0,
                reg_file_per_sm: 16_384,
                subgroup_size: 32,
                pdl_overlap: false,
                native_fp4_mma: false,
                native_fp8_mma: false,
                cp_async: false,
                tma: false,
                unified_memory: true,
                cooperative_matrix: false,
                vram_gib: 4.0,
                usable_vram_gib: 2.0,
                hbm_bw_gbs: 100.0,
                pcie_bw_gbs: 16.0,
                host_ram_gib: 16.0,
                cpu_ddr_bw_gbs: 50.0,
                cpu_l3_bytes: 8 * MIB,
                cpu_simd: CpuSimdKind::Scalar,
            }),
            "cpu-avx512" | "avx512" | "cpu" => Some(Self {
                id: "cpu-avx512".to_owned(),
                name: "Host x86-64 CPU (AVX-512 BF16)".to_owned(),
                arch: TargetArch::CpuAvx512,
                sm_count: 16,
                l2_bytes: 16 * MIB,
                max_smem_per_block: 0,
                reg_file_per_sm: 32,
                subgroup_size: 16,
                pdl_overlap: false,
                native_fp4_mma: false,
                native_fp8_mma: false,
                cp_async: false,
                tma: false,
                unified_memory: true,
                cooperative_matrix: false,
                vram_gib: 128.0,
                usable_vram_gib: 100.0,
                hbm_bw_gbs: 70.0,
                pcie_bw_gbs: 70.0,
                host_ram_gib: 128.0,
                cpu_ddr_bw_gbs: 70.0,
                cpu_l3_bytes: 96 * MIB,
                cpu_simd: CpuSimdKind::Avx512Bf16,
            }),
            "cpu-neon" | "neon" => Some(Self {
                id: "cpu-neon".to_owned(),
                name: "Host AArch64 CPU (ARM NEON)".to_owned(),
                arch: TargetArch::CpuNeon,
                sm_count: 16,
                l2_bytes: 16 * MIB,
                max_smem_per_block: 0,
                reg_file_per_sm: 32,
                subgroup_size: 4,
                pdl_overlap: false,
                native_fp4_mma: false,
                native_fp8_mma: false,
                cp_async: false,
                tma: false,
                unified_memory: true,
                cooperative_matrix: false,
                vram_gib: 64.0,
                usable_vram_gib: 52.0,
                hbm_bw_gbs: 200.0,
                pcie_bw_gbs: 200.0,
                host_ram_gib: 64.0,
                cpu_ddr_bw_gbs: 200.0,
                cpu_l3_bytes: 32 * MIB,
                cpu_simd: CpuSimdKind::Neon,
            }),
            _ => None,
        }
    }

    /// Maps this target's architecture to the corresponding Graph IR [`BackendProfile`].
    #[cfg(feature = "graph")]
    #[must_use]
    pub const fn backend_profile(&self) -> BackendProfile {
        match self.arch {
            TargetArch::CudaSm120a | TargetArch::CudaSm121a => BackendProfile::CudaSm120,
            TargetArch::CudaSm100a => BackendProfile::CudaSm100,
            TargetArch::CudaSm90a => BackendProfile::CudaSm90,
            TargetArch::CudaSm89 => BackendProfile::CudaSm89,
            TargetArch::CudaSm80 | TargetArch::CudaSm86 => BackendProfile::CudaSm80,
            TargetArch::CudaSm75 => BackendProfile::CudaSm75,
            TargetArch::Metal => BackendProfile::Metal,
            TargetArch::RocmGfx1201
            | TargetArch::VulkanCoopMat
            | TargetArch::LevelZero
            | TargetArch::WebGpu
            | TargetArch::WebGl2 => BackendProfile::Vulkan,
            TargetArch::CpuAvx512 | TargetArch::CpuAvx2 | TargetArch::CpuNeon => {
                BackendProfile::CpuSimd
            }
        }
    }

    /// Derives [`BackendCaps`] for Graph IR fusion passes directly from this hardware target.
    #[cfg(feature = "graph")]
    #[must_use]
    pub const fn backend_caps(&self) -> BackendCaps {
        let mut caps = self.backend_profile().caps();
        caps.pdl_overlap = self.pdl_overlap;
        caps
    }

    /// Computes conservative usable VRAM from a raw capacity in GiB.
    #[must_use]
    pub fn usable_vram_from_total(total_vram_gib: f64, unified_memory: bool) -> f64 {
        if total_vram_gib <= 0.0 {
            return 0.0;
        }
        if unified_memory {
            (total_vram_gib * 0.84).max(0.0)
        } else {
            // Reserve ~5% (clamped to [0.5, 1.2] GiB) for CUDA/Vulkan driver & desktop compositor.
            // Yields 15.2 GiB for 16 GB, 22.8..23.0 GiB for 24 GB, 30.8 GiB for 32 GB, 11.2 GiB for 12 GB.
            let reserve = (total_vram_gib * 0.05).clamp(0.5, 1.2);
            (total_vram_gib - reserve).max(0.0)
        }
    }

    /// Overrides the total VRAM capacity (in GiB) and updates `usable_vram_gib` accordingly.
    #[must_use]
    pub fn with_vram_gib(mut self, vram_gib: f64) -> Self {
        self.vram_gib = vram_gib.max(0.0);
        self.usable_vram_gib = Self::usable_vram_from_total(self.vram_gib, self.unified_memory);
        if self.unified_memory {
            self.host_ram_gib = self.vram_gib;
        }
        self
    }

    /// Overrides the usable VRAM budget directly (in GiB).
    #[must_use]
    pub fn with_usable_vram_gib(mut self, usable_vram_gib: f64) -> Self {
        self.usable_vram_gib = usable_vram_gib.max(0.0);
        self
    }

    /// Overrides host system RAM capacity (in GiB).
    #[must_use]
    pub fn with_host_ram_gib(mut self, host_ram_gib: f64) -> Self {
        self.host_ram_gib = host_ram_gib.max(0.0);
        self
    }

    /// Overrides effective PCIe / UVA bandwidth (in GB/s).
    #[must_use]
    pub fn with_pcie_bw_gbs(mut self, pcie_bw_gbs: f64) -> Self {
        self.pcie_bw_gbs = pcie_bw_gbs.max(0.1);
        self
    }

    /// Overrides effective host CPU DDR bandwidth (in GB/s).
    #[must_use]
    pub fn with_cpu_ddr_bw_gbs(mut self, cpu_ddr_bw_gbs: f64) -> Self {
        self.cpu_ddr_bw_gbs = cpu_ddr_bw_gbs.max(0.1);
        self
    }

    /// Overrides effective GPU HBM/GDDR/unified memory bandwidth (in GB/s).
    #[must_use]
    pub fn with_hbm_bw_gbs(mut self, hbm_bw_gbs: f64) -> Self {
        self.hbm_bw_gbs = hbm_bw_gbs.max(0.1);
        self
    }

    /// Validates that numerical hardware parameters are finite and positive where required.
    pub fn validate(&self) -> anyhow::Result<()> {
        ensure!(
            self.vram_gib.is_finite() && self.vram_gib > 0.0,
            "target {}: vram_gib must be finite and > 0 (got {})",
            self.id,
            self.vram_gib
        );
        ensure!(
            self.usable_vram_gib.is_finite()
                && self.usable_vram_gib > 0.0
                && self.usable_vram_gib <= self.vram_gib,
            "target {}: usable_vram_gib ({}) must be in (0, vram_gib={}]",
            self.id,
            self.usable_vram_gib,
            self.vram_gib
        );
        ensure!(
            self.hbm_bw_gbs.is_finite() && self.hbm_bw_gbs > 0.0,
            "target {}: hbm_bw_gbs must be > 0",
            self.id
        );
        ensure!(
            self.host_ram_gib.is_finite() && self.host_ram_gib > 0.0,
            "target {}: host_ram_gib must be > 0",
            self.id
        );
        Ok(())
    }

    /// Short feature summary string (e.g. `"PDL+FP4+FP8+TMA"` or `"Unified"`).
    #[must_use]
    pub fn feature_summary(&self) -> String {
        let mut feats = Vec::new();
        if self.pdl_overlap {
            feats.push("PDL");
        }
        if self.native_fp4_mma {
            feats.push("FP4");
        }
        if self.native_fp8_mma {
            feats.push("FP8");
        }
        if self.tma {
            feats.push("TMA");
        } else if self.cp_async {
            feats.push("cp.async");
        }
        if self.unified_memory {
            feats.push("Unified");
        }
        if feats.is_empty() {
            "base".to_owned()
        } else {
            feats.join("+")
        }
    }

    /// Probes the local machine (Apple Metal, NVIDIA CUDA, Intel/AMD Vulkan, or host CPU SIMD)
    /// and returns a best-fit [`TargetSpec`] tuned to the detected device and memory capacity.
    #[must_use]
    pub fn detect_local() -> Self {
        Self::detect_local_report().target
    }

    /// Probes the local machine and returns both the selected [`TargetSpec`] and diagnostic
    /// hardware probe details suitable for `laminar doctor`.
    #[must_use]
    pub fn detect_local_report() -> DetectedHostReport {
        detect_local_host()
    }

    /// Looks up a named preset or auto-detects the local machine when `name` is `"auto"`.
    #[must_use]
    pub fn from_preset_or_auto(name: &str) -> Option<Self> {
        if name.trim().eq_ignore_ascii_case("auto") {
            Some(Self::detect_local())
        } else {
            Self::from_preset(name)
        }
    }
}

/// Diagnostic hardware probe output returned by [`TargetSpec::detect_local_report`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DetectedHostReport {
    /// Selected [`TargetSpec`] for the local host.
    pub target: TargetSpec,
    /// Short description of how the target was detected (e.g. `"macos-sysctl-metal"`, `"linux-drm-intel"`).
    pub detection_source: String,
    /// Raw detected accelerator / CPU brand string, if available.
    pub device_name: String,
    /// Detected operating system (`"macos"`, `"linux"`, etc.).
    pub os: String,
    /// Detected CPU architecture (`"aarch64"`, `"x86_64"`, etc.).
    pub cpu_arch: String,
    /// Detected host RAM in GiB (if readable).
    pub host_ram_gib: Option<f64>,
    /// Available toolchain binaries discovered on `PATH` (e.g. `clang++`, `nvcc`, `glslc`).
    pub toolchains: Vec<String>,
}

fn probe_cmd_stdout(program: &str, args: &[&str]) -> Option<String> {
    let output = std::process::Command::new(program)
        .args(args)
        .output()
        .ok()?;
    if !output.status.success() {
        return None;
    }
    let text = String::from_utf8(output.stdout).ok()?;
    let trimmed = text.trim();
    if trimmed.is_empty() {
        None
    } else {
        Some(trimmed.to_owned())
    }
}

fn probe_toolchains() -> Vec<String> {
    let candidates = [
        ("clang++", "--version"),
        ("g++", "--version"),
        ("nvcc", "--version"),
        ("glslc", "--version"),
        ("spirv-val", "--version"),
        ("vulkaninfo", "--summary"),
        ("python3", "--version"),
    ];
    let mut found = Vec::new();
    for (bin, flag) in candidates {
        if std::process::Command::new(bin)
            .arg(flag)
            .stdout(std::process::Stdio::null())
            .stderr(std::process::Stdio::null())
            .status()
            .is_ok_and(|s| s.success())
        {
            found.push(bin.to_owned());
        }
    }
    found
}

fn probe_host_ram_gib() -> Option<f64> {
    #[cfg(target_os = "macos")]
    {
        let raw = probe_cmd_stdout("sysctl", &["-n", "hw.memsize"])?;
        let bytes: u64 = raw.parse().ok()?;
        Some(bytes as f64 / (1024.0 * 1024.0 * 1024.0))
    }
    #[cfg(target_os = "linux")]
    {
        let content = std::fs::read_to_string("/proc/meminfo").ok()?;
        for line in content.lines() {
            if let Some(rest) = line.strip_prefix("MemTotal:") {
                let kb: u64 = rest.split_whitespace().next()?.parse().ok()?;
                return Some(kb as f64 / (1024.0 * 1024.0));
            }
        }
        None
    }
    #[cfg(not(any(target_os = "macos", target_os = "linux")))]
    {
        None
    }
}

#[expect(
    clippy::too_many_lines,
    reason = "multi-OS hardware detection across macOS Metal, NVIDIA CUDA, Linux DRM Intel/AMD Vulkan, and CPU SIMD"
)]
fn detect_local_host() -> DetectedHostReport {
    let os = std::env::consts::OS.to_owned();
    let cpu_arch = std::env::consts::ARCH.to_owned();
    let host_ram_gib = probe_host_ram_gib();
    let toolchains = probe_toolchains();

    // 1. Apple Silicon macOS -> Metal preset tuned to actual unified memory.
    #[cfg(target_os = "macos")]
    if cpu_arch == "aarch64" {
        let brand = probe_cmd_stdout("sysctl", &["-n", "machdep.cpu.brand_string"])
            .unwrap_or_else(|| "Apple Silicon".to_owned());
        let lower = brand.to_ascii_lowercase();
        let preset_id = if lower.contains("m5") {
            "metal-m5-max"
        } else if lower.contains("m4") {
            "metal-m4-max"
        } else if lower.contains("m3") || lower.contains("m2") || lower.contains("m1") {
            "metal-m3-max"
        } else {
            "metal-m5-max"
        };
        let mut target = TargetSpec::from_preset(preset_id)
            .or_else(|| TargetSpec::from_preset("metal-m5-max"))
            .expect("metal preset exists");
        if let Some(ram) = host_ram_gib
            && ram > 1.0
        {
            target = target.with_vram_gib(ram);
        }
        return DetectedHostReport {
            target,
            detection_source: "macos-sysctl-metal".to_owned(),
            device_name: brand,
            os,
            cpu_arch,
            host_ram_gib,
            toolchains,
        };
    }

    // 2. NVIDIA GPU via nvidia-smi (Linux / Windows).
    if let Some(out) = probe_cmd_stdout(
        "nvidia-smi",
        &[
            "--query-gpu=name,memory.total",
            "--format=csv,noheader,nounits",
        ],
    ) && let Some(first_line) = out.lines().next()
    {
        let mut parts = first_line.split(',');
        let name = parts.next().unwrap_or("NVIDIA GPU").trim().to_owned();
        let vram_mib: Option<f64> = parts.next().and_then(|s| s.trim().parse().ok());
        let lower = name.to_ascii_lowercase();
        let preset_id = if lower.contains("gb10") || lower.contains("dgx spark") {
            "dgx-spark"
        } else if lower.contains("5090") {
            "rtx5090"
        } else if lower.contains("5080") {
            "rtx5080"
        } else if lower.contains("5070") {
            "rtx5070ti"
        } else if lower.contains("h200") {
            "h200-sxm"
        } else if lower.contains("h100") {
            "h100-sxm"
        } else if lower.contains("4090") {
            "rtx4090"
        } else if lower.contains("4080") {
            "rtx4080"
        } else if lower.contains("4070") {
            "rtx4070"
        } else if lower.contains("a100") {
            if vram_mib.is_some_and(|m| m > 60_000.0) {
                "a100-80gb"
            } else {
                "a100-40gb"
            }
        } else if lower.contains("3090") || lower.contains("3080") || lower.contains("a6000") {
            "rtx3090"
        } else if lower.contains("titan rtx") {
            "titan-rtx"
        } else if lower.contains("2080") || lower.contains("2070") || lower.contains("tesla t4") {
            "rtx2080ti"
        } else if lower.contains("b300") || lower.contains("gb300") {
            "b300"
        } else if lower.contains("gb200") {
            "gb200"
        } else if lower.contains("b200") || lower.contains("b100") {
            "b200-sxm"
        } else if lower.contains("pro 6000") {
            "rtxpro6000"
        } else {
            "rtx4090"
        };
        let mut target = TargetSpec::from_preset(preset_id).expect("cuda preset exists");
        if let Some(mib) = vram_mib
            && mib > 512.0
        {
            target = target.with_vram_gib(mib / 1024.0);
        } else if target.unified_memory
            && let Some(ram) = host_ram_gib
            && ram > 1.0
        {
            target = target.with_vram_gib(ram);
        }
        if let Some(ram) = host_ram_gib
            && ram > 1.0
        {
            target = target.with_host_ram_gib(ram);
        }
        return DetectedHostReport {
            target,
            detection_source: "nvidia-smi".to_owned(),
            device_name: name,
            os,
            cpu_arch,
            host_ram_gib,
            toolchains,
        };
    }

    // 3. Linux DRM PCI vendor probe (Intel Xe / Iris Xe / AMD RADV).
    #[cfg(target_os = "linux")]
    if let Ok(entries) = std::fs::read_dir("/sys/class/drm") {
        let mut vendors = Vec::new();
        for entry in entries.flatten() {
            let vendor_path = entry.path().join("device/vendor");
            if let Ok(v) = std::fs::read_to_string(vendor_path) {
                vendors.push(v.trim().to_ascii_lowercase());
            }
        }
        if vendors.iter().any(|v| v == "0x8086") {
            let vk_summary = probe_cmd_stdout("vulkaninfo", &["--summary"]).unwrap_or_default();
            let is_discrete_arc = vk_summary.to_ascii_lowercase().contains("arc(tm) a")
                || vk_summary.to_ascii_lowercase().contains("arc(tm) b");
            let preset_id = if is_discrete_arc {
                "vulkan-intel"
            } else {
                "intel-iris-xe"
            };
            let mut target = TargetSpec::from_preset(preset_id).expect("intel preset exists");
            if let Some(ram) = host_ram_gib
                && ram > 1.0
            {
                if target.unified_memory {
                    target = target.with_vram_gib(ram);
                } else {
                    target = target.with_host_ram_gib(ram);
                }
            }
            return DetectedHostReport {
                target,
                detection_source: "linux-drm-intel".to_owned(),
                device_name: if is_discrete_arc {
                    "Intel Arc Discrete GPU".to_owned()
                } else {
                    "Intel Iris Xe Integrated GPU".to_owned()
                },
                os,
                cpu_arch,
                host_ram_gib,
                toolchains,
            };
        }
        if vendors.iter().any(|v| v == "0x1002") {
            let mut target = TargetSpec::from_preset("vulkan-radv").expect("radv preset exists");
            if let Some(ram) = host_ram_gib
                && ram > 1.0
            {
                target = target.with_host_ram_gib(ram);
            }
            return DetectedHostReport {
                target,
                detection_source: "linux-drm-amd".to_owned(),
                device_name: "AMD Radeon (RADV Vulkan)".to_owned(),
                os,
                cpu_arch,
                host_ram_gib,
                toolchains,
            };
        }
    }

    // 4. Host CPU SIMD fallback.
    let mut target = if cpu_arch == "aarch64" {
        TargetSpec::from_preset("cpu-neon").expect("cpu-neon preset exists")
    } else {
        #[cfg(target_os = "linux")]
        {
            let mut cpu = TargetSpec::from_preset("cpu-avx512").expect("cpu-avx512 preset exists");
            if let Ok(info) = std::fs::read_to_string("/proc/cpuinfo")
                && !info.contains("avx512f")
            {
                cpu.arch = TargetArch::CpuAvx2;
                cpu.cpu_simd = CpuSimdKind::Avx2;
                "cpu-avx2".clone_into(&mut cpu.id);
                "Host x86-64 CPU (AVX2 + FMA)".clone_into(&mut cpu.name);
            }
            cpu
        }
        #[cfg(not(target_os = "linux"))]
        {
            TargetSpec::from_preset("cpu-avx512").expect("cpu-avx512 preset exists")
        }
    };
    if let Some(ram) = host_ram_gib
        && ram > 1.0
    {
        target = target.with_vram_gib(ram);
    }
    DetectedHostReport {
        target,
        detection_source: "cpu-fallback".to_owned(),
        device_name: format!("Host CPU ({cpu_arch})"),
        os,
        cpu_arch,
        host_ram_gib,
        toolchains,
    }
}

impl FromStr for TargetSpec {
    type Err = anyhow::Error;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        Self::from_preset_or_auto(s).ok_or_else(|| {
            anyhow::anyhow!(
                "unknown target preset {s:?}; available presets: auto, {}",
                Self::PRESET_IDS.join(", ")
            )
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn all_presets_load_validate_and_roundtrip_json() {
        let presets = TargetSpec::presets();
        assert_eq!(presets.len(), TargetSpec::PRESET_IDS.len());
        assert_eq!(presets.len(), 35);

        for spec in &presets {
            spec.validate().expect("preset must validate");
            let json = serde_json::to_string(spec).expect("serialize TargetSpec");
            let parsed: TargetSpec = serde_json::from_str(&json).expect("deserialize TargetSpec");
            assert_eq!(spec, &parsed);
        }
    }

    #[test]
    fn key_presets_match_measured_hardware_specs() {
        let t5090 = TargetSpec::from_preset("rtx5090").expect("rtx5090");
        assert_eq!(t5090.sm_count, 170);
        assert_eq!(t5090.l2_bytes, 96 * 1024 * 1024);
        assert!((t5090.hbm_bw_gbs - 1697.5).abs() < 1e-6);
        assert!((t5090.pcie_bw_gbs - 53.6).abs() < 1e-6);
        assert_eq!(t5090.cpu_simd, CpuSimdKind::Avx512Bf16);
        assert!(t5090.pdl_overlap && t5090.native_fp4_mma && t5090.tma);
        #[cfg(feature = "graph")]
        assert_eq!(t5090.backend_profile(), BackendProfile::CudaSm120);

        let t4090 = TargetSpec::from_preset("rtx4090").expect("rtx4090");
        assert_eq!(t4090.sm_count, 128);
        assert!(!t4090.pdl_overlap);
        assert!(!t4090.native_fp4_mma);
        assert!(t4090.native_fp8_mma);
        assert!((t4090.host_ram_gib - 31.0).abs() < 1e-6);
        assert_eq!(t4090.cpu_simd, CpuSimdKind::Avx2);
        #[cfg(feature = "graph")]
        assert_eq!(t4090.backend_profile(), BackendProfile::CudaSm89);

        let m5 = TargetSpec::from_preset("metal-m5-max").expect("metal-m5-max");
        assert!(m5.unified_memory);
        assert!((m5.usable_vram_gib - 107.5).abs() < 1e-6);
        assert!((m5.hbm_bw_gbs - 532.0).abs() < 1e-6);
        assert_eq!(m5.cpu_simd, CpuSimdKind::Neon);

        let radv = TargetSpec::from_preset("vulkan-radv").expect("vulkan-radv");
        assert_eq!(radv.subgroup_size, 64);
        let intel = TargetSpec::from_preset("vulkan-intel").expect("vulkan-intel");
        assert_eq!(intel.subgroup_size, 16);
        assert!(intel.cooperative_matrix);

        let nuc = TargetSpec::from_preset("nuc-iris-xe").expect("nuc-iris-xe");
        assert_eq!(nuc.sm_count, 6);
        assert_eq!(nuc.subgroup_size, 16);
        assert_eq!(nuc.l2_bytes, 3_932_160);
        assert_eq!(nuc.max_smem_per_block, 65_536);
        assert!(nuc.unified_memory);
        assert!(!nuc.cooperative_matrix);
        assert_eq!(nuc.cpu_simd, CpuSimdKind::Avx2);
        assert!((nuc.hbm_bw_gbs - 42.0).abs() < 1e-6);
        assert!((nuc.cpu_ddr_bw_gbs - 42.0).abs() < 1e-6);

        let nuc1 = TargetSpec::from_preset("nuc-iris-xe-1ch").expect("nuc-iris-xe-1ch");
        assert!(nuc1.unified_memory);
        assert!(!nuc1.cooperative_matrix);
        assert!((nuc1.hbm_bw_gbs - 20.0).abs() < 1e-6);
        assert!((nuc1.cpu_ddr_bw_gbs - 20.0).abs() < 1e-6);

        let sim16 = t5090.with_vram_gib(16.0);
        assert!((sim16.vram_gib - 16.0).abs() < 1e-6);
        assert!((sim16.usable_vram_gib - 15.2).abs() < 1e-6);
    }

    #[test]
    fn dgx_spark_gb10_preset_aliases_and_capabilities() {
        let spark = TargetSpec::from_preset("dgx-spark").expect("dgx-spark preset");
        assert_eq!(spark.id, "dgx-spark");
        assert_eq!(spark.arch, TargetArch::CudaSm121a);
        assert_eq!(spark.arch.as_str(), "cuda-sm121a");
        assert_eq!(spark.arch.cuda_sm_num(), Some(121));
        assert_eq!(spark.arch.cuda_arch_flag(), Some("sm_121a"));
        assert!(spark.arch.is_cuda());
        assert!(spark.arch.has_ampere_isa());
        assert!(spark.arch.has_fp8_mma());
        assert!(spark.arch.has_hopper_isa());
        assert!(spark.arch.has_blackwell_fp4());
        assert!(!spark.arch.supports_cluster16());
        assert!(TargetArch::CudaSm120a.supports_cluster16());
        assert_eq!(spark.sm_count, 48);
        assert_eq!(spark.max_smem_per_block, 99 * 1024);
        assert!(spark.pdl_overlap && spark.native_fp4_mma && spark.native_fp8_mma);
        assert!(spark.cp_async && spark.tma && spark.unified_memory);
        assert!((spark.vram_gib - 128.0).abs() < 1e-6);
        assert!((spark.usable_vram_gib - 115.0).abs() < 1e-6);
        assert!((spark.hbm_bw_gbs - 273.0).abs() < 1e-6);
        assert!((spark.pcie_bw_gbs - 273.0).abs() < 1e-6);
        assert!((spark.host_ram_gib - 128.0).abs() < 1e-6);
        assert!((spark.cpu_ddr_bw_gbs - 273.0).abs() < 1e-6);
        assert_eq!(spark.cpu_simd, CpuSimdKind::Neon);
        #[cfg(feature = "graph")]
        assert_eq!(spark.backend_profile(), BackendProfile::CudaSm120);
        spark.validate().expect("dgx-spark must validate");

        for alias in [
            "dgx_spark",
            "spark",
            "gb10",
            "sm121",
            "sm121a",
            "sm_121a",
            "cuda-sm121a",
        ] {
            let from_alias = TargetSpec::from_preset(alias)
                .unwrap_or_else(|| panic!("alias {alias:?} must resolve to dgx-spark"));
            assert_eq!(from_alias, spark, "alias {alias:?} mismatch");
        }

        assert_eq!(TargetSpec::for_arch(TargetArch::CudaSm121a), spark);

        let json = serde_json::to_string(&spark).expect("serialize dgx-spark");
        let roundtrip: TargetSpec = serde_json::from_str(&json).expect("deserialize dgx-spark");
        assert_eq!(roundtrip, spark);
    }
}
