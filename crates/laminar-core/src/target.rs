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

use crate::{
    dsl::TargetArch,
    graph::{BackendCaps, BackendProfile},
};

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
    /// Shares a unified physical memory pool between CPU and GPU (Apple Silicon, CPU-only).
    pub unified_memory: bool,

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
        "rtx4090",
        "rtx5080",
        "rtx5070ti",
        "rtx4080",
        "rtx4070",
        "metal-m5-max",
        "vulkan-radv",
        "vulkan-intel",
        "intel-iris-xe",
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
                vram_gib: 96.0,
                usable_vram_gib: 93.0,
                hbm_bw_gbs: 1792.0,
                pcie_bw_gbs: 55.0,
                host_ram_gib: 256.0,
                cpu_ddr_bw_gbs: 120.0,
                cpu_l3_bytes: 128 * MIB,
                cpu_simd: CpuSimdKind::Avx512Bf16,
            }),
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
                vram_gib: 12.0,
                usable_vram_gib: 11.2,
                hbm_bw_gbs: 504.0,
                pcie_bw_gbs: 24.0,
                host_ram_gib: 32.0,
                cpu_ddr_bw_gbs: 45.0,
                cpu_l3_bytes: 32 * MIB,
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
                vram_gib: 128.0,
                usable_vram_gib: 107.5,
                hbm_bw_gbs: 532.0,
                pcie_bw_gbs: 532.0,
                host_ram_gib: 128.0,
                cpu_ddr_bw_gbs: 532.0,
                cpu_l3_bytes: 48 * MIB,
                cpu_simd: CpuSimdKind::Neon,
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
                vram_gib: 30.0,
                usable_vram_gib: 24.0,
                hbm_bw_gbs: 68.0,
                pcie_bw_gbs: 68.0,
                host_ram_gib: 30.0,
                cpu_ddr_bw_gbs: 68.0,
                cpu_l3_bytes: 18 * MIB,
                cpu_simd: CpuSimdKind::Avx2,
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
    #[must_use]
    pub const fn backend_profile(&self) -> BackendProfile {
        match self.arch {
            TargetArch::CudaSm120a => BackendProfile::CudaSm120,
            TargetArch::CudaSm89 => BackendProfile::CudaSm89,
            TargetArch::Metal => BackendProfile::Metal,
            TargetArch::VulkanCoopMat => BackendProfile::Vulkan,
            TargetArch::CpuAvx512 | TargetArch::CpuAvx2 | TargetArch::CpuNeon => {
                BackendProfile::CpuSimd
            }
        }
    }

    /// Derives [`BackendCaps`] for Graph IR fusion passes directly from this hardware target.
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
}

impl FromStr for TargetSpec {
    type Err = anyhow::Error;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        Self::from_preset(s).ok_or_else(|| {
            anyhow::anyhow!(
                "unknown target preset {s:?}; available presets: {}",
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
        assert_eq!(presets.len(), 13);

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
        assert_eq!(t5090.backend_profile(), BackendProfile::CudaSm120);

        let t4090 = TargetSpec::from_preset("rtx4090").expect("rtx4090");
        assert_eq!(t4090.sm_count, 128);
        assert!(!t4090.pdl_overlap);
        assert!(!t4090.native_fp4_mma);
        assert!(t4090.native_fp8_mma);
        assert!((t4090.host_ram_gib - 31.0).abs() < 1e-6);
        assert_eq!(t4090.cpu_simd, CpuSimdKind::Avx2);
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

        let sim16 = t5090.with_vram_gib(16.0);
        assert!((sim16.vram_gib - 16.0).abs() < 1e-6);
        assert!((sim16.usable_vram_gib - 15.2).abs() < 1e-6);
    }
}
