//! Version 36 checks attention, mixtures of experts and schedules.
use std::collections::{BTreeMap, BTreeSet};

use laminar_core::{
    dsl::{
        AttentionOp as A, AttentionSpec, InlineTarget, KernelBody, L2Swizzle, LoadPolicy,
        MmaInst as M, MoeOp, MoeRouterMode, MoeSpec, QuantEncoding as Q, ReduceScope, TargetArch,
        TileSchedule, WarpSpecialize,
    },
    lang::parser::{SpecIssue, SpecRequest, parse_module_unresolved},
};

mod parser_support;
#[path = "parser_support/random.rs"]
mod random;
use parser_support::{PARSER, compile};
use random::Random;

const MATRICES: [M; 19] = [
    M::None,
    M::CudaM16n8k8F16,
    M::CudaM16n8k8F16Accum,
    M::CudaM8n8k16Int8,
    M::CudaM16n8k16Bf16,
    M::CudaM16n8k16F16,
    M::CudaM16n8k16F16Accum,
    M::CudaM16n8k32Int8,
    M::CudaM16n8k32Fp8F16Accum,
    M::CudaWgmmaSm90,
    M::CudaMxf4Nvf4Sm120,
    M::CudaMxf8Sm120,
    M::MetalSimdgroup8x8,
    M::VulkanCoopMat16x16,
    M::CpuAvx2Fma16x4,
    M::CpuAvx2Vnni16x6,
    M::CpuAvx2Vnni8x12,
    M::CpuAvx512Fma32x6,
    M::CpuNeonFma8x4,
];
const LOADS: [LoadPolicy; 5] = [
    LoadPolicy::CachedCa,
    LoadPolicy::StreamingCs,
    LoadPolicy::EvictFirstL2,
    LoadPolicy::CpAsync,
    LoadPolicy::TmaBulk,
];
const ENCODINGS: [Q; 16] = [
    Q::F64,
    Q::F32,
    Q::Bf16,
    Q::F16,
    Q::Fp8E4m3,
    Q::Int8,
    Q::Mxfp8,
    Q::Nvfp4,
    Q::Int4G32,
    Q::Int4G64,
    Q::U8,
    Q::U16,
    Q::I32,
    Q::U32,
    Q::I64,
    Q::U64,
];
const ATTENTION: [A; 15] = [
    A::QkNormKvAppend,
    A::GqaAttn,
    A::GqaSplitk,
    A::SplitkReduce,
    A::DsaKvAppend,
    A::MqaAttn,
    A::DflashQkNormKvAppend,
    A::DflashBlockAttn,
    A::DsaIndexerScores,
    A::DsaIdxKNormAppend,
    A::DsaIndexerTopk,
    A::GqaAttnSink,
    A::RopeInterleavedPartial,
    A::SparseKvAttnSink,
    A::IndexerScore,
];
const EXPERTS: [MoeOp; 6] = [
    MoeOp::RouterTopK,
    MoeOp::ExpertW1Act,
    MoeOp::ExpertGateUp,
    MoeOp::ExpertDownCombine,
    MoeOp::ExpertGroup,
    MoeOp::ExpertCsrGroup,
];
const ROUTERS: [MoeRouterMode; 4] = [
    MoeRouterMode::SigmoidBias,
    MoeRouterMode::Softmax,
    MoeRouterMode::Softmax256,
    MoeRouterMode::GroupTopk,
];

/// The kernel body and schedule of a source with one kernel.
fn kernel(source: &str) -> anyhow::Result<(KernelBody, TileSchedule)> {
    let mut module = parse_module_unresolved(source, None)?;
    let kernel = module.kernels.remove(0);
    Ok((kernel.body, kernel.schedule))
}

/// The issue variants of a check, without their fields.
#[derive(Default)]
struct Seen(BTreeSet<String>);

impl Seen {
    fn record(&mut self, result: &Result<(), SpecIssue>) {
        let text = format!("{result:?}");
        let words = text.split(|c: char| !c.is_alphanumeric() && c != '_');
        self.0.extend(words.map(str::to_owned));
    }

    fn contains(&self, issues: &str) {
        for issue in issues.split_whitespace() {
            assert!(self.0.contains(issue), "{issue} never occurs");
        }
    }
}

/// Sizes around the limits of 32 bits.
fn size(random: &mut Random) -> usize {
    let high = 1 << 32;
    match random.below(12) {
        0 => 0,
        1 => high,
        2 => high + 16,
        3 => 3 * high,
        4 => usize::MAX,
        5 => usize::MAX - 15,
        _ => random.pick(&[1, 2, 3, 8, 16, 17, 32, 48, 128, 512, 513]),
    }
}

#[test]
fn attention_matches_rust() -> anyhow::Result<()> {
    let parser = compile(PARSER)?;
    let (body, _) = kernel("kernel k { attention_desc(op = gqa_splitk, kv_enc = f16); }")?;
    let KernelBody::AttentionDesc(good) = body else {
        anyhow::bail!("expected attention");
    };
    let mut random = Random(36);
    let mut seen = Seen::default();
    let mut valid = 0;
    let mut check = |spec: &AttentionSpec| -> anyhow::Result<()> {
        let expected = spec.check().map_err(SpecIssue::Attention);
        let actual = parser.check_spec(SpecRequest::Attention(spec))?;
        assert_eq!(actual, expected, "{spec:?}");
        seen.record(&expected);
        valid += usize::from(expected.is_ok());
        Ok(())
    };
    for op in ATTENTION {
        for kv_enc in ENCODINGS {
            for head_dim in [0, 8, 128] {
                check(&AttentionSpec {
                    op,
                    kv_enc,
                    head_dim,
                    ..good.clone()
                })?;
            }
        }
    }
    for _ in 0..4000 {
        check(&AttentionSpec {
            op: random.pick(&ATTENTION),
            kv_enc: random.pick(&[Q::Bf16, Q::F16, Q::Nvfp4, Q::Int4G32]),
            head_dim: size(&mut random),
            num_q_heads: size(&mut random),
            num_kv_heads: size(&mut random),
            num_splits: size(&mut random),
            ..good.clone()
        })?;
    }
    seen.contains("CacheEncoding EmptyHead HeadSize Heads HeadRatio Splits UnsplitCache");
    assert!(valid > 600, "{valid}");
    Ok(())
}

#[test]
fn mixtures_of_experts_match_rust() -> anyhow::Result<()> {
    let parser = compile(PARSER)?;
    let (body, _) = kernel("kernel k { moe_desc(op = expert_w1_act, weight = nvfp4); }")?;
    let KernelBody::MoeDesc(good) = body else {
        anyhow::bail!("expected a mixture of experts");
    };
    let mut random = Random(37);
    let mut seen = Seen::default();
    let mut valid = 0;
    for case in 0..4000 {
        let spec = MoeSpec {
            op: EXPERTS[case % 6],
            router_mode: random.pick(&ROUTERS),
            num_experts: size(&mut random),
            top_k: size(&mut random),
            hidden_dim: size(&mut random),
            intermediate_dim: size(&mut random),
            ..good.clone()
        };
        let expected = spec.check().map_err(SpecIssue::Moe);
        let actual = parser.check_spec(SpecRequest::Moe(&spec))?;
        assert_eq!(actual, expected, "{spec:?}");
        seen.record(&expected);
        valid += usize::from(expected.is_ok());
    }
    seen.contains("num_experts top_k hidden_dim intermediate_dim TopK Experts");
    assert!(valid > 1500, "{valid}");
    Ok(())
}

/// Checks that Laminar and Rust agree, and returns the result.
fn check_schedule(
    parser: &laminar_runtime::host::WordExecutable,
    schedule: &TileSchedule,
    body: &KernelBody,
    arch: Option<TargetArch>,
) -> anyhow::Result<Result<(), SpecIssue>> {
    let expected = schedule.check(body, arch).map_err(SpecIssue::Schedule);
    let actual = parser.check_spec(SpecRequest::Schedule {
        schedule,
        body,
        arch,
    })?;
    assert_eq!(actual, expected, "{arch:?} {schedule:?}");
    Ok(expected)
}

const MAP: &str = "kernel k(act x: f32, out y: f32, param n: u32) {
    map i in 0..n { y[i] = x[i]; }
}";

#[test]
fn target_features_match_rust() -> anyhow::Result<()> {
    let parser = compile(PARSER)?;
    let (body, good) = kernel(MAP)?;
    let clusters = [0, 1, 2, 3, 8, 16, 17, 32, 255].map(|size| ReduceScope::Cluster { size });
    let mut seen = Seen::default();
    for arch in TargetArch::ALL {
        for mma in MATRICES {
            for load_policy in LOADS {
                for (reduce_scope, pdl) in [
                    (ReduceScope::Warp, false),
                    (ReduceScope::Block, true),
                    (clusters[2], false),
                ] {
                    let mut schedule = TileSchedule {
                        mma,
                        load_policy,
                        reduce_scope,
                        ..good.clone()
                    };
                    schedule.pdl.enabled = pdl;
                    seen.record(&check_schedule(&parser, &schedule, &body, Some(arch))?);
                }
            }
        }
        for reduce_scope in clusters {
            for vec_bytes in [16, 32] {
                let schedule = TileSchedule {
                    reduce_scope,
                    vec_bytes,
                    ..good.clone()
                };
                seen.record(&check_schedule(&parser, &schedule, &body, Some(arch))?);
            }
        }
        // The limit itself is valid. The sizes above 32 bits have small low words.
        let limit = arch.max_smem_bytes().unwrap_or(1 << 20);
        for max_dynamic_smem in [limit - 1, limit, limit + 1, 1 << 32, usize::MAX] {
            let mut schedule = good.clone();
            schedule.occupancy.max_dynamic_smem = max_dynamic_smem;
            let result = check_schedule(&parser, &schedule, &body, Some(arch))?;
            let fits = max_dynamic_smem <= limit || arch.max_smem_bytes().is_none();
            assert_eq!(result.is_ok(), fits, "{arch} {max_dynamic_smem}");
            seen.record(&result);
        }
    }
    seen.contains("VectorLoad Load Mma Pdl Cluster ClusterSize SharedMemory");
    Ok(())
}

#[test]
fn inline_targets_match_rust() -> anyhow::Result<()> {
    let parser = compile(PARSER)?;
    let source = "kernel k(act x: f32) {
        schedule { threads: 32 }
        intrinsic cuda { body r#\";\"#; }
        intrinsic metal { body r#\";\"#; }
        intrinsic vulkan { body r#\";\"#; }
        intrinsic cpu { body r#\";\"#; }
    }";
    let (body, schedule) = kernel(source)?;
    let KernelBody::Custom(good) = &body else {
        anyhow::bail!("expected an intrinsic kernel");
    };
    let mut inline: Vec<InlineTarget> = good.targets.values().cloned().collect();
    let mut cuda = Vec::new();
    for target in &inline {
        if let InlineTarget::CudaPtx { .. } = target {
            for version in [0, 75, 80, 86, 89, 90, 100, 120, 121, 122, u32::MAX] {
                let mut target = target.clone();
                if let InlineTarget::CudaPtx { min_sm, .. } = &mut target {
                    *min_sm = version;
                }
                cuda.push(target);
            }
        }
    }
    inline.extend(cuda);
    let mut seen = Seen::default();
    for arch in TargetArch::ALL {
        let mut kernel = good.clone();
        kernel.targets.remove(arch.as_str());
        for target in &inline {
            // The key of the architecture comes before the key of its backend.
            kernel.targets = BTreeMap::from([(arch.as_str().to_owned(), target.clone())]);
            let body = KernelBody::Custom(kernel.clone());
            seen.record(&check_schedule(&parser, &schedule, &body, Some(arch))?);
        }
        for fallback in [None, Some(Box::new(self::kernel(MAP)?.0))] {
            kernel.targets.clear();
            kernel.fallback_op = fallback;
            let body = KernelBody::Custom(kernel.clone());
            seen.record(&check_schedule(&parser, &schedule, &body, Some(arch))?);
        }
        check_schedule(&parser, &schedule, &body, Some(arch))?.ok();
    }
    assert_eq!(check_schedule(&parser, &schedule, &body, None)?, Ok(()));
    seen.contains("Missing Family MinSm Ok");
    Ok(())
}

/// Every field is usually valid, so that late checks also run.
fn schedule(random: &mut Random, good: &TileSchedule) -> TileSchedule {
    let mut schedule = good.clone();
    let mut set = |field: &mut u32, usual: &[u32], unusual: &[u32]| {
        let values = if random.one_in(40) { unusual } else { usual };
        *field = random.pick(values);
    };
    let edges = &[0, u32::MAX][..];
    let threads = &mut schedule.block_threads;
    set(
        threads,
        &[32, 256, 1024],
        &[0, 16, 33, 1025, 1056, u32::MAX],
    );
    set(&mut schedule.rows_per_warp, &[1, 4], edges);
    set(&mut schedule.tile_m, &[1, 64], edges);
    set(&mut schedule.tile_n, &[1, 64], edges);
    set(&mut schedule.tile_k, &[1, 64], edges);
    set(&mut schedule.split_k, &[1, 4], edges);
    set(&mut schedule.unroll, &[1, 4], edges);
    let bytes = &mut schedule.vec_bytes;
    set(
        bytes,
        &[1, 2, 4, 8, 16, 32, 64],
        &[0, 3, 48, 65, 128, 1 << 31],
    );
    set(&mut schedule.stages, &[2, 4], edges);
    set(&mut schedule.preload_stages, &[0, 1, 2], &[3, u32::MAX]);
    let occupancy = &mut schedule.occupancy;
    set(&mut occupancy.min_blocks_per_sm, &[0, 32], &[33, u32::MAX]);
    set(&mut occupancy.max_spills, &[0], &[1, u32::MAX]);
    let mut carveout = 0;
    set(&mut carveout, &[0, 100], &[101, u32::MAX]);
    let [mut group, mut producer_warps, mut consumer_warps] = [1; 3];
    set(&mut group, &[1, 8], edges);
    set(&mut producer_warps, &[1, 2], edges);
    set(&mut consumer_warps, &[1, 6], edges);
    schedule.occupancy.smem_carveout = random.pick(&[None, Some(carveout)]);
    schedule.l2_swizzle = random.pick(&[
        L2Swizzle::None,
        L2Swizzle::RowGroup { group_m: group },
        L2Swizzle::ColGroup { group_n: group },
    ]);
    if random.one_in(3) {
        schedule.warp_spec = WarpSpecialize::ProducerConsumer {
            producer_warps,
            consumer_warps,
        };
    }
    schedule
}

#[test]
fn seeded_schedules_match_rust() -> anyhow::Result<()> {
    let parser = compile(PARSER)?;
    let (map, good) = kernel(MAP)?;
    let (gemm, _) = kernel(
        "kernel k {
            tiled_gemm(m = 4096, n = 4096, k = 4096, tile = (256, 256, 256),
                weight = f32, act = f32, out = f32);
        }",
    )?;
    let mut random = Random(38);
    let mut seen = Seen::default();
    let mut valid = 0;
    for _ in 0..8000 {
        let schedule = schedule(&mut random, &good);
        let body = if random.one_in(4) { &gemm } else { &map };
        let arch = random.pick(&TargetArch::ALL);
        let arch = random.pick(&[None, None, Some(arch)]);
        let result = check_schedule(&parser, &schedule, body, arch)?;
        seen.record(&result);
        valid += usize::from(result.is_ok());
    }
    seen.contains(
        "BlockSize BlockMultiple RowsPerWarp EmptyTile SplitK Unroll VectorWidth Stages \
         PreloadStages MinBlocks Spills Carveout RowGroup ColumnGroup WarpRoles WarpCount \
         VectorLoad SharedMemory",
    );
    assert!(valid > 3000, "{valid}");
    Ok(())
}
