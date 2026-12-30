//! Version 36 checks schedules. A request holds the fields of the schedule, the
//! inline target of an intrinsic kernel and the shared memory that the body needs.

use laminar_core::dsl::{
    CustomKernelOp, InlineTarget, InlineTargetIssue, KernelBody, L2Swizzle, ReduceScope,
    ScheduleIssue, TargetArch, TileSchedule, WarpSpecialize,
};

use super::{specs::bytes, typecheck::halves};

pub(super) fn encode(
    schedule: &TileSchedule,
    body: &KernelBody,
    arch: Option<TargetArch>,
) -> Vec<u8> {
    let occupancy = &schedule.occupancy;
    let (swizzle, group) = match schedule.l2_swizzle {
        L2Swizzle::None => (0, 0),
        L2Swizzle::RowGroup { group_m } => (1, group_m),
        L2Swizzle::ColGroup { group_n } => (2, group_n),
    };
    let (roles, producers, consumers) = match schedule.warp_spec {
        WarpSpecialize::None => (0, 0, 0),
        WarpSpecialize::ProducerConsumer {
            producer_warps,
            consumer_warps,
        } => (1, producer_warps, consumer_warps),
    };
    let (reduce, cluster) = match schedule.reduce_scope {
        ReduceScope::Warp => (0, 0),
        ReduceScope::Block => (1, 0),
        ReduceScope::Cluster { size } => (2, size.into()),
    };
    let (inline, min_sm) = match (body, arch) {
        (KernelBody::Custom(kernel), Some(arch)) => inline_target(kernel, arch),
        _ => (0, 0),
    };
    let memory = arch.map_or(0, |arch| schedule.estimate_smem_bytes_for_arch(body, arch));
    let [low, high] = halves(memory as u64);
    let words = [
        arch.map_or(0, |arch| arch as u32 + 1),
        schedule.block_threads,
        schedule.rows_per_warp,
        schedule.tile_m,
        schedule.tile_n,
        schedule.tile_k,
        schedule.split_k,
        schedule.unroll,
        schedule.vec_bytes,
        schedule.stages,
        schedule.preload_stages,
        occupancy.min_blocks_per_sm,
        occupancy.max_spills,
        occupancy.smem_carveout.unwrap_or(0),
        swizzle,
        group,
        roles,
        producers,
        consumers,
        schedule.load_policy as u32,
        schedule.pdl.enabled.into(),
        reduce,
        cluster,
        schedule.mma as u32,
        inline,
        min_sm,
        low,
        high,
    ];
    bytes(8, words)
}

/// The backend of the implementation for `arch` and its lowest CUDA version.
fn inline_target(kernel: &CustomKernelOp, arch: TargetArch) -> (u32, u32) {
    match kernel.resolve_target(arch) {
        None => (kernel.fallback_op.is_none().into(), 0),
        Some(InlineTarget::CudaPtx { min_sm, .. }) => (2, *min_sm),
        Some(InlineTarget::MetalMsl { .. }) => (3, 0),
        Some(InlineTarget::VulkanGlsl { .. }) => (4, 0),
        Some(InlineTarget::CpuSimd { .. }) => (5, 0),
    }
}

/// Describe an issue in a schedule, or return `None` when it cannot occur there.
pub(super) fn issue(
    code: u32,
    schedule: &TileSchedule,
    body: &KernelBody,
    arch: Option<TargetArch>,
) -> Option<ScheduleIssue> {
    let occupancy = &schedule.occupancy;
    let issue = match code {
        49 => ScheduleIssue::BlockSize(schedule.block_threads),
        50 => ScheduleIssue::BlockMultiple(schedule.block_threads),
        51 => ScheduleIssue::RowsPerWarp,
        52 => ScheduleIssue::EmptyTile([schedule.tile_m, schedule.tile_n, schedule.tile_k]),
        53 => ScheduleIssue::SplitK,
        54 => ScheduleIssue::Unroll,
        55 => ScheduleIssue::VectorWidth(schedule.vec_bytes),
        56 => ScheduleIssue::Stages,
        57 => ScheduleIssue::PreloadStages {
            preload: schedule.preload_stages,
            stages: schedule.stages,
        },
        58 => ScheduleIssue::MinBlocks(occupancy.min_blocks_per_sm),
        59 => ScheduleIssue::Spills(occupancy.max_spills),
        60 => ScheduleIssue::Carveout(occupancy.smem_carveout?),
        61 | 62 => match (code, schedule.l2_swizzle) {
            (61, L2Swizzle::RowGroup { group_m }) => ScheduleIssue::RowGroup(group_m),
            (62, L2Swizzle::ColGroup { group_n }) => ScheduleIssue::ColumnGroup(group_n),
            _ => return None,
        },
        63 | 64 => {
            let WarpSpecialize::ProducerConsumer {
                producer_warps: producers,
                consumer_warps: consumers,
            } = schedule.warp_spec
            else {
                return None;
            };
            if code == 63 {
                ScheduleIssue::WarpRoles(producers, consumers)
            } else {
                ScheduleIssue::WarpCount {
                    producers,
                    consumers,
                    warps: schedule.block_threads / 32,
                }
            }
        }
        _ => return target_issue(code, schedule, body, arch?),
    };
    Some(issue)
}

fn target_issue(
    code: u32,
    schedule: &TileSchedule,
    body: &KernelBody,
    arch: TargetArch,
) -> Option<ScheduleIssue> {
    let issue = match code {
        65..=67 => {
            let KernelBody::Custom(kernel) = body else {
                return None;
            };
            ScheduleIssue::Inline(inline_issue(code, kernel, arch)?)
        }
        68 => ScheduleIssue::VectorLoad(arch, schedule.vec_bytes),
        69 => ScheduleIssue::Load(arch, schedule.load_policy),
        70 => ScheduleIssue::Mma(arch, schedule.mma),
        71 if schedule.pdl.enabled => ScheduleIssue::Pdl(arch),
        72 => ScheduleIssue::Cluster(arch, schedule.reduce_scope),
        73 => match schedule.reduce_scope {
            ReduceScope::Cluster { size } => ScheduleIssue::ClusterSize(arch, size),
            ReduceScope::Warp | ReduceScope::Block => return None,
        },
        74 => ScheduleIssue::SharedMemory {
            arch,
            needed: schedule.estimate_smem_bytes_for_arch(body, arch),
            declared: schedule.occupancy.max_dynamic_smem,
            limit: arch.max_smem_bytes()?,
        },
        _ => return None,
    };
    Some(issue)
}

fn inline_issue(code: u32, kernel: &CustomKernelOp, arch: TargetArch) -> Option<InlineTargetIssue> {
    let op = kernel.op_name.clone();
    let issue = match (code, kernel.resolve_target(arch)) {
        (65, None) => InlineTargetIssue::Missing {
            op,
            arch,
            available: kernel.targets.keys().cloned().collect(),
        },
        (66, Some(target)) => InlineTargetIssue::Family {
            op,
            arch,
            family: target.family_name(),
        },
        (67, Some(InlineTarget::CudaPtx { min_sm, .. })) => InlineTargetIssue::MinSm {
            op,
            min_sm: *min_sm,
            arch,
            sm: arch.cuda_sm_num()?,
        },
        _ => return None,
    };
    Some(issue)
}
