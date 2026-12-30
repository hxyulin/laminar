//! Checks a schedule on its own and against the limits of a target.

use std::{error::Error, fmt};

use super::{
    L2Swizzle, LoadPolicy, MmaInst, ReduceScope, TargetArch, TileSchedule, WarpSpecialize,
};
use crate::dsl::{ext::InlineTargetIssue, spec::KernelBody};

/// The reason a schedule is invalid.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ScheduleIssue {
    /// The number of threads is out of range.
    BlockSize(u32),
    /// The number of threads is not a multiple of 32.
    BlockMultiple(u32),
    /// A warp computes no rows.
    RowsPerWarp,
    /// A tile dimension is zero.
    EmptyTile([u32; 3]),
    /// The split factor is zero.
    SplitK,
    /// The unroll factor is zero.
    Unroll,
    /// The vector width is not a power of two up to 64.
    VectorWidth(u32),
    /// The pipeline has no stages.
    Stages,
    /// The schedule preloads more stages than the pipeline has.
    PreloadStages {
        /// The number of preloaded stages.
        preload: u32,
        /// The number of stages.
        stages: u32,
    },
    /// The schedule requires too many blocks per multiprocessor.
    MinBlocks(u32),
    /// The schedule permits register spills.
    Spills(u32),
    /// The shared memory carveout is not a percentage.
    Carveout(u32),
    /// The swizzle groups no rows.
    RowGroup(u32),
    /// The swizzle groups no columns.
    ColumnGroup(u32),
    /// The producer or the consumer has no warps.
    WarpRoles(u32, u32),
    /// The producer and the consumer need more warps than the block has.
    WarpCount {
        /// The number of producer warps.
        producers: u32,
        /// The number of consumer warps.
        consumers: u32,
        /// The number of warps in the block.
        warps: u32,
    },
    /// An intrinsic kernel has no implementation for the target.
    Inline(InlineTargetIssue),
    /// The target has no vector loads of this width.
    VectorLoad(TargetArch, u32),
    /// The target does not support the load policy.
    Load(TargetArch, LoadPolicy),
    /// The target does not support the matrix instruction.
    Mma(TargetArch, MmaInst),
    /// The target does not support programmatic dependent launch.
    Pdl(TargetArch),
    /// The target does not support thread-block clusters.
    Cluster(TargetArch, ReduceScope),
    /// The target does not support clusters of this size.
    ClusterSize(TargetArch, u8),
    /// The kernel needs more shared memory than the target has.
    SharedMemory {
        /// The target.
        arch: TargetArch,
        /// The number of bytes that the kernel needs.
        needed: usize,
        /// The number of dynamic bytes that the schedule declares.
        declared: usize,
        /// The number of bytes that the target has.
        limit: usize,
    },
}

impl fmt::Display for ScheduleIssue {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::BlockSize(threads) => write!(f, "block_threads ({threads}) must be in 1..=1024"),
            Self::BlockMultiple(threads) => {
                write!(f, "block_threads ({threads}) must be a multiple of 32")
            }
            Self::RowsPerWarp => f.write_str("rows_per_warp must be >= 1"),
            Self::EmptyTile([m, n, k]) => {
                write!(f, "tile dimensions ({m}, {n}, {k}) must all be >= 1")
            }
            Self::SplitK => f.write_str("split_k must be >= 1"),
            Self::Unroll => f.write_str("unroll must be >= 1"),
            Self::VectorWidth(bytes) => {
                write!(f, "vec_bytes ({bytes}) must be a power of two in 1..=64")
            }
            Self::Stages => f.write_str("stages must be >= 1"),
            Self::PreloadStages { preload, stages } => write!(
                f,
                "preload_stages ({preload}) cannot exceed stages ({stages})"
            ),
            Self::MinBlocks(blocks) => write!(
                f,
                "occupancy.min_blocks_per_sm ({blocks}) must be <= 32 (0 = auto/omit __launch_bounds__)"
            ),
            Self::Spills(spills) => write!(
                f,
                "occupancy.max_spills ({spills}) must be 0 (register spills are forbidden on Siphon hot kernels)"
            ),
            Self::Carveout(percent) => {
                write!(f, "occupancy.smem_carveout ({percent}) must be in 0..=100")
            }
            Self::RowGroup(rows) => write!(f, "l2_swizzle row_group({rows}) must be >= 1"),
            Self::ColumnGroup(columns) => {
                write!(f, "l2_swizzle col_group({columns}) must be >= 1")
            }
            Self::WarpRoles(producers, consumers) => write!(
                f,
                "warp_spec producer_consumer({producers}, {consumers}) requires >= 1 producer and >= 1 consumer warp"
            ),
            Self::WarpCount {
                producers,
                consumers,
                warps,
            } => write!(
                f,
                "warp_spec producer_consumer({producers}, {consumers}) exceeds block warps ({warps})"
            ),
            Self::Inline(issue) => issue.fmt(f),
            Self::VectorLoad(arch, bytes) => write!(
                f,
                "vec_bytes ({bytes}) exceeds 16-byte vector load width on {arch}"
            ),
            Self::Load(arch, policy) => fmt_load(f, *arch, *policy),
            Self::Mma(arch, mma) => fmt_mma(f, *arch, *mma),
            Self::Pdl(arch) => fmt_pdl(f, *arch),
            Self::Cluster(arch, scope) => fmt_cluster(f, *arch, *scope),
            Self::ClusterSize(arch, size) => write!(
                f,
                "cluster size ({size}) on {arch} must be a power of two in 2..={}",
                max_cluster(*arch)
            ),
            Self::SharedMemory {
                arch,
                needed,
                declared,
                limit,
            } => write!(
                f,
                "shared memory budget overflow on {arch}: schedule requires {needed} bytes (declared dynamic {declared}), exceeding limit of {limit} bytes"
            ),
        }
    }
}

impl Error for ScheduleIssue {
    fn source(&self) -> Option<&(dyn Error + 'static)> {
        match self {
            Self::Inline(issue) => issue.source(),
            _ => None,
        }
    }
}

fn fmt_load(f: &mut fmt::Formatter<'_>, arch: TargetArch, policy: LoadPolicy) -> fmt::Result {
    use TargetArch as A;
    match arch {
        A::CudaSm75 => write!(
            f,
            "LoadPolicy::{policy:?} is unsupported on Turing (cuda-sm75); use CachedCa/StreamingCs or adapt_for_arch()"
        ),
        A::CudaSm80 | A::CudaSm86 => write!(
            f,
            "LoadPolicy::{policy:?} is unsupported on Ampere ({arch}); use CpAsync or adapt_for_arch()"
        ),
        A::CudaSm89 => write!(
            f,
            "LoadPolicy::{policy:?} is unsupported on Ada (cuda-sm89); use CpAsync or adapt_for_arch()"
        ),
        A::Metal => write!(
            f,
            "LoadPolicy::{policy:?} is a CUDA-only async copy mechanism and is unsupported on Metal"
        ),
        A::CpuAvx512 | A::CpuAvx2 | A::CpuNeon => write!(
            f,
            "LoadPolicy::{policy:?} is unsupported on CPU target {arch}"
        ),
        _ => write!(f, "LoadPolicy::{policy:?} is unsupported on {arch}"),
    }
}

fn fmt_mma(f: &mut fmt::Formatter<'_>, arch: TargetArch, mma: MmaInst) -> fmt::Result {
    use TargetArch as A;
    match arch {
        A::CudaSm75 => write!(
            f,
            "MmaInst::{mma:?} is unsupported on Turing (cuda-sm75); use CudaM16n8k8F16/F16Accum, CudaM8n8k16Int8, or None"
        ),
        A::CudaSm80 | A::CudaSm86 => write!(
            f,
            "MmaInst::{mma:?} is unsupported on Ampere ({arch}); use CudaM16n8k16Bf16/F16/F16Accum, CudaM16n8k32Int8, or None"
        ),
        A::CudaSm89 => write!(
            f,
            "MmaInst::{mma:?} is unsupported on Ada (cuda-sm89); use CudaM16n8k16Bf16/F16/F16Accum, CudaM16n8k32Int8/Fp8F16Accum, or None"
        ),
        A::CudaSm90a => write!(f, "MmaInst::{mma:?} is unsupported on Hopper (cuda-sm90a)"),
        A::CudaSm100a => write!(
            f,
            "MmaInst::{mma:?} is unsupported on Datacenter Blackwell (cuda-sm100a); wgmma is sm_90a-only and block-scaled mma.sync is sm_120a/sm_121a-only"
        ),
        A::CudaSm120a | A::CudaSm121a => write!(
            f,
            "MmaInst::{mma:?} is not a CUDA MMA instruction for {arch}"
        ),
        A::Metal => write!(
            f,
            "MmaInst::{mma:?} is unsupported on Metal (expected None or MetalSimdgroup8x8)"
        ),
        A::VulkanCoopMat => write!(
            f,
            "MmaInst::{mma:?} is unsupported on {arch} (expected None or VulkanCoopMat16x16)"
        ),
        A::CpuAvx512 | A::CpuAvx2 | A::CpuNeon => {
            write!(f, "MmaInst::{mma:?} is unsupported on CPU target {arch}")
        }
        A::RocmGfx1201 | A::LevelZero | A::WebGpu | A::WebGl2 => {
            write!(f, "MmaInst::{mma:?} is unsupported on {arch}")
        }
    }
}

fn fmt_pdl(f: &mut fmt::Formatter<'_>, arch: TargetArch) -> fmt::Result {
    use TargetArch as A;
    match arch {
        A::CudaSm75 => f.write_str(
            "PDL is unsupported on Turing (cuda-sm75); disable pdl or call adapt_for_arch()",
        ),
        A::CudaSm80 | A::CudaSm86 => write!(
            f,
            "PDL is unsupported on Ampere ({arch}); disable pdl or call adapt_for_arch()"
        ),
        A::CudaSm89 => f.write_str(
            "PDL (Programmatic Dependent Launch) is unsupported on Ada (cuda-sm89); disable pdl or call adapt_for_arch()",
        ),
        A::Metal => f.write_str("PDL is CUDA Blackwell-only and unsupported on Metal"),
        A::CpuAvx512 | A::CpuAvx2 | A::CpuNeon => {
            write!(f, "PDL is unsupported on CPU target {arch}")
        }
        _ => write!(f, "PDL is unsupported on {arch}"),
    }
}

fn fmt_cluster(f: &mut fmt::Formatter<'_>, arch: TargetArch, scope: ReduceScope) -> fmt::Result {
    use TargetArch as A;
    match arch {
        A::CudaSm75 => write!(
            f,
            "thread-block clusters ({scope:?}) are unsupported on Turing (cuda-sm75)"
        ),
        A::CudaSm80 | A::CudaSm86 => write!(
            f,
            "thread-block clusters ({scope:?}) are unsupported on Ampere ({arch})"
        ),
        A::CudaSm89 => write!(
            f,
            "thread-block clusters ({scope:?}) are unsupported on Ada (cuda-sm89)"
        ),
        A::Metal => f.write_str("thread-block clusters are unsupported on Metal"),
        A::CpuAvx512 | A::CpuAvx2 | A::CpuNeon => write!(
            f,
            "thread-block clusters are unsupported on CPU target {arch}"
        ),
        _ => write!(f, "thread-block clusters are unsupported on {arch}"),
    }
}

fn ensure(valid: bool, issue: impl FnOnce() -> ScheduleIssue) -> Result<(), ScheduleIssue> {
    if valid { Ok(()) } else { Err(issue()) }
}

const fn max_cluster(arch: TargetArch) -> u8 {
    match arch {
        TargetArch::CudaSm121a => 8,
        _ => 16,
    }
}

/// Whether the target supports the matrix instruction.
fn supports_mma(arch: TargetArch, mma: MmaInst) -> bool {
    use MmaInst as M;
    let turing = matches!(
        mma,
        M::None | M::CudaM16n8k8F16 | M::CudaM16n8k8F16Accum | M::CudaM8n8k16Int8
    );
    let ampere = turing
        || matches!(
            mma,
            M::CudaM16n8k16Bf16
                | M::CudaM16n8k16F16
                | M::CudaM16n8k16F16Accum
                | M::CudaM16n8k32Int8
        );
    let ada = ampere || mma == M::CudaM16n8k32Fp8F16Accum;
    let avx2 = matches!(
        mma,
        M::None | M::CpuAvx2Fma16x4 | M::CpuAvx2Vnni16x6 | M::CpuAvx2Vnni8x12
    );
    match arch {
        TargetArch::CudaSm75 => turing,
        TargetArch::CudaSm80 | TargetArch::CudaSm86 => ampere,
        TargetArch::CudaSm89 | TargetArch::CudaSm100a => ada,
        TargetArch::CudaSm90a => ada || mma == M::CudaWgmmaSm90,
        TargetArch::CudaSm120a | TargetArch::CudaSm121a => {
            ada || matches!(mma, M::CudaMxf4Nvf4Sm120 | M::CudaMxf8Sm120)
        }
        TargetArch::Metal => matches!(mma, M::None | M::MetalSimdgroup8x8),
        TargetArch::VulkanCoopMat => matches!(mma, M::None | M::VulkanCoopMat16x16),
        TargetArch::CpuAvx512 => avx2 || mma == M::CpuAvx512Fma32x6,
        TargetArch::CpuAvx2 => avx2,
        TargetArch::CpuNeon => matches!(mma, M::None | M::CpuNeonFma8x4),
        TargetArch::RocmGfx1201
        | TargetArch::LevelZero
        | TargetArch::WebGpu
        | TargetArch::WebGl2 => true,
    }
}

impl TileSchedule {
    /// Checks the schedule for `body` and, if given, against the limits of `arch`.
    ///
    /// This does not check the body itself.
    ///
    /// # Errors
    /// Returns the first issue.
    pub fn check(&self, body: &KernelBody, arch: Option<TargetArch>) -> Result<(), ScheduleIssue> {
        self.check_pipeline()?;
        self.check_occupancy()?;
        self.check_warps()?;
        let Some(arch) = arch else {
            return Ok(());
        };
        if let KernelBody::Custom(kernel) = body {
            kernel.check_target(arch).map_err(ScheduleIssue::Inline)?;
        }
        ensure(arch.is_cpu() || self.vec_bytes <= 16, || {
            ScheduleIssue::VectorLoad(arch, self.vec_bytes)
        })?;
        self.check_features(arch)?;
        let Some(limit) = arch.max_smem_bytes() else {
            return Ok(());
        };
        let needed = self.estimate_smem_bytes_for_arch(body, arch);
        ensure(needed <= limit, || ScheduleIssue::SharedMemory {
            arch,
            needed,
            declared: self.occupancy.max_dynamic_smem,
            limit,
        })
    }

    fn check_pipeline(&self) -> Result<(), ScheduleIssue> {
        ensure((1..=1024).contains(&self.block_threads), || {
            ScheduleIssue::BlockSize(self.block_threads)
        })?;
        ensure(self.block_threads.is_multiple_of(32), || {
            ScheduleIssue::BlockMultiple(self.block_threads)
        })?;
        ensure(self.rows_per_warp > 0, || ScheduleIssue::RowsPerWarp)?;
        let tile = [self.tile_m, self.tile_n, self.tile_k];
        ensure(!tile.contains(&0), || ScheduleIssue::EmptyTile(tile))?;
        ensure(self.split_k > 0, || ScheduleIssue::SplitK)?;
        ensure(self.unroll > 0, || ScheduleIssue::Unroll)?;
        ensure(
            self.vec_bytes.is_power_of_two() && self.vec_bytes <= 64,
            || ScheduleIssue::VectorWidth(self.vec_bytes),
        )?;
        ensure(self.stages > 0, || ScheduleIssue::Stages)?;
        ensure(self.preload_stages <= self.stages, || {
            ScheduleIssue::PreloadStages {
                preload: self.preload_stages,
                stages: self.stages,
            }
        })
    }

    fn check_occupancy(&self) -> Result<(), ScheduleIssue> {
        let occupancy = &self.occupancy;
        ensure(occupancy.min_blocks_per_sm <= 32, || {
            ScheduleIssue::MinBlocks(occupancy.min_blocks_per_sm)
        })?;
        ensure(occupancy.max_spills == 0, || {
            ScheduleIssue::Spills(occupancy.max_spills)
        })?;
        let carveout = occupancy.smem_carveout.unwrap_or(0);
        ensure(carveout <= 100, || ScheduleIssue::Carveout(carveout))
    }

    fn check_warps(&self) -> Result<(), ScheduleIssue> {
        match self.l2_swizzle {
            L2Swizzle::RowGroup { group_m: 0 } => return Err(ScheduleIssue::RowGroup(0)),
            L2Swizzle::ColGroup { group_n: 0 } => return Err(ScheduleIssue::ColumnGroup(0)),
            _ => {}
        }
        let WarpSpecialize::ProducerConsumer {
            producer_warps: producers,
            consumer_warps: consumers,
        } = self.warp_spec
        else {
            return Ok(());
        };
        ensure(producers > 0 && consumers > 0, || {
            ScheduleIssue::WarpRoles(producers, consumers)
        })?;
        let warps = self.block_threads / 32;
        // The sum of two large counts does not fit in 32 bits.
        let fits = producers
            .checked_add(consumers)
            .is_some_and(|total| total <= warps);
        ensure(fits, || ScheduleIssue::WarpCount {
            producers,
            consumers,
            warps,
        })
    }

    /// Checks loads, matrix instructions, dependent launch and clusters.
    fn check_features(&self, arch: TargetArch) -> Result<(), ScheduleIssue> {
        // These targets ignore hints that they do not support.
        if matches!(
            arch,
            TargetArch::LevelZero | TargetArch::WebGpu | TargetArch::WebGl2
        ) {
            return Ok(());
        }
        let mma = || {
            ensure(supports_mma(arch, self.mma), || {
                ScheduleIssue::Mma(arch, self.mma)
            })
        };
        if arch.has_hopper_isa() {
            mma()?;
            if let ReduceScope::Cluster { size } = self.reduce_scope {
                let valid = (2..=max_cluster(arch)).contains(&size) && size.is_power_of_two();
                ensure(valid, || ScheduleIssue::ClusterSize(arch, size))?;
            }
            return Ok(());
        }
        let load = match self.load_policy {
            LoadPolicy::TmaBulk => false,
            LoadPolicy::CpAsync => arch.has_ampere_isa(),
            LoadPolicy::CachedCa | LoadPolicy::StreamingCs | LoadPolicy::EvictFirstL2 => true,
        };
        ensure(load, || ScheduleIssue::Load(arch, self.load_policy))?;
        if arch.is_cuda() {
            mma()?;
        }
        ensure(!self.pdl.enabled, || ScheduleIssue::Pdl(arch))?;
        ensure(
            !matches!(self.reduce_scope, ReduceScope::Cluster { .. }),
            || ScheduleIssue::Cluster(arch, self.reduce_scope),
        )?;
        mma()
    }
}
