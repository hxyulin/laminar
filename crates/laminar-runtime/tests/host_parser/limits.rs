//! Validate the wire format of attention, mixtures of experts and schedules.

use super::{PARSER, compile, stub};
use laminar_core::{
    dsl::{
        AttentionIssue, InlineTargetIssue, KernelBody, KernelProgram, L2Swizzle, MoeIssue,
        ReduceScope, ScheduleIssue as S, TargetArch, WarpSpecialize,
    },
    lang::parser::{SpecIssue, SpecRequest, parse_module_unresolved},
};

/// `gqa_splitk` with an F16 cache, heads of 128, 32 queries, 4 caches and 1 split.
const ATTENTION_WORDS: &[u32] = &[2, 3, 128, 0, 32, 0, 4, 0, 1, 0];
/// A sigmoid router for 256 experts that selects 8.
const MOE_WORDS: &[u32] = &[0, 0, 256, 0, 8, 0, 2048, 0, 512, 0];
/// A valid schedule for Metal.
const SCHEDULE_WORDS: &[u32] = &[
    10, 256, 1, 1, 1, 64, 1, 1, 16, 1, 0, // target, sizes and stages
    2, 0, 0, 0, 0, 0, 0, 0, // occupancy, swizzle and roles
    0, 0, 0, 0, 0, 0, 0, 1024, 0, // features and memory
];

fn request(op: u8, words: &[u32]) -> Vec<u8> {
    let bytes = words.iter().flat_map(|word| word.to_le_bytes());
    [255, 86, op].into_iter().chain(bytes).collect()
}

#[test]
fn malformed_limit_requests_fail_in_the_parser() -> anyhow::Result<()> {
    let parser = compile(PARSER)?;
    let run = |input: &[u8]| parser.run(input).map_err(anyhow::Error::msg);
    for (op, words) in [(6, ATTENTION_WORDS), (7, MOE_WORDS), (8, SCHEDULE_WORDS)] {
        let good = request(op, words);
        assert_eq!(run(&good)?, [36, op.into(), 0, 0]);
        for len in 0..good.len() {
            assert!(run(&good[..len]).is_err(), "{op} {len}");
        }
        let longer = [words, &[0]].concat();
        assert!(run(&request(op, &longer)).is_err(), "{op}");
    }
    for (op, words, at, word) in [
        // Unknown operations, encodings and router modes.
        (6, ATTENTION_WORDS, 0, 15),
        (6, ATTENTION_WORDS, 1, 16),
        (7, MOE_WORDS, 0, 6),
        (7, MOE_WORDS, 1, 4),
        // Targets, swizzles, roles, loads, launch flags, scopes, matrices and backends.
        (8, SCHEDULE_WORDS, 0, 18),
        (8, SCHEDULE_WORDS, 14, 3),
        (8, SCHEDULE_WORDS, 16, 2),
        (8, SCHEDULE_WORDS, 19, 5),
        (8, SCHEDULE_WORDS, 20, 2),
        (8, SCHEDULE_WORDS, 21, 3),
        (8, SCHEDULE_WORDS, 23, 19),
        (8, SCHEDULE_WORDS, 24, 6),
    ] {
        let mut words = words.to_vec();
        words[at] = word;
        assert!(run(&request(op, &words)).is_err(), "{op} {at} {word}");
    }
    Ok(())
}

const SOURCE: &str = "
kernel a { attention_desc(op = gqa_splitk, kv_enc = f16); }
kernel m { moe_desc(op = expert_w1_act, weight = nvfp4); }
kernel i(act x: f32) {
    schedule { threads: 32 }
    intrinsic metal { body r#\";\"#; }
}";

/// The kernels of [`SOURCE`].
fn kernels() -> anyhow::Result<Vec<KernelProgram>> {
    Ok(parse_module_unresolved(SOURCE, None)?.kernels)
}

#[test]
fn replies_must_fit_attention_and_experts() -> anyhow::Result<()> {
    let kernels = kernels()?;
    let (KernelBody::AttentionDesc(attention), KernelBody::MoeDesc(moe)) =
        (&kernels[0].body, &kernels[1].body)
    else {
        anyhow::bail!("expected descriptors");
    };
    let check = |reply: &[u32]| {
        let request = if reply[1] == 6 {
            SpecRequest::Attention(attention)
        } else {
            SpecRequest::Moe(moe)
        };
        anyhow::Ok(stub(reply)?.check_spec(request))
    };
    let (queries, caches) = (attention.num_q_heads, attention.num_kv_heads);
    for (reply, issue) in [
        (
            [36, 6, 40, 0],
            SpecIssue::Attention(AttentionIssue::CacheEncoding(attention.kv_enc)),
        ),
        (
            [36, 6, 43, 0],
            SpecIssue::Attention(AttentionIssue::HeadRatio { queries, caches }),
        ),
        (
            [36, 7, 46, 3],
            SpecIssue::Moe(MoeIssue::EmptySize("intermediate_dim")),
        ),
        ([36, 7, 47, 0], SpecIssue::Moe(MoeIssue::TopK(moe.top_k))),
    ] {
        assert_eq!(check(&reply)??, Err(issue), "{reply:?}");
    }
    for reply in [
        [35, 6, 0, 0],
        [35, 7, 0, 0],
        [36, 6, 0, 1],
        // The head is not empty.
        [36, 6, 41, 0],
        [36, 6, 42, 1],
        [36, 6, 46, 0],
        [36, 7, 45, 0],
        [36, 7, 46, 4],
        [36, 7, 48, 1],
    ] {
        assert!(check(&reply)?.is_err(), "{reply:?}");
    }
    Ok(())
}

#[test]
fn replies_must_fit_the_schedule() -> anyhow::Result<()> {
    let mut kernels = kernels()?;
    let mut intrinsic = kernels.remove(2);
    let check = |code, site, kernel: &KernelProgram, arch| {
        let request = SpecRequest::Schedule {
            schedule: &kernel.schedule,
            body: &kernel.body,
            arch,
        };
        anyhow::Ok(stub(&[36, 8, code, site])?.check_spec(request))
    };
    let plain = &kernels[0];
    let metal = Some(TargetArch::Metal);
    assert_eq!(check(0, 0, plain, None)??, Ok(()));
    assert_eq!(
        check(49, 0, plain, None)??,
        Err(SpecIssue::Schedule(S::BlockSize(
            plain.schedule.block_threads
        )))
    );
    // Issues of a target need one, and the others need the field that they describe.
    for code in 68..=74 {
        assert!(check(code, 0, plain, None)?.is_err(), "{code}");
    }
    for code in [39, 48, 60, 61, 62, 63, 64, 65, 66, 67, 71, 73, 75] {
        assert!(check(code, 0, plain, metal)?.is_err(), "{code}");
    }
    assert!(check(49, 1, plain, metal)?.is_err());
    let absent = check(74, 0, plain, Some(TargetArch::CpuNeon))?;
    assert!(absent.is_err(), "the target has no limit");

    let schedule = &mut intrinsic.schedule;
    schedule.l2_swizzle = L2Swizzle::ColGroup { group_n: 7 };
    schedule.reduce_scope = ReduceScope::Cluster { size: 5 };
    schedule.warp_spec = WarpSpecialize::ProducerConsumer {
        producer_warps: 1,
        consumer_warps: 2,
    };
    let op = || "i".to_owned();
    let count = S::WarpCount {
        producers: 1,
        consumers: 2,
        warps: 1,
    };
    let missing = InlineTargetIssue::Missing {
        op: op(),
        arch: TargetArch::CudaSm90a,
        available: vec!["metal".to_owned()],
    };
    let family = InlineTargetIssue::Family {
        op: op(),
        arch: TargetArch::Metal,
        family: "metal",
    };
    let hopper = Some(TargetArch::CudaSm90a);
    for (code, arch, issue) in [
        (62, None, S::ColumnGroup(7)),
        (64, None, count),
        (65, hopper, S::Inline(missing)),
        (66, metal, S::Inline(family)),
        (73, hopper, S::ClusterSize(TargetArch::CudaSm90a, 5)),
    ] {
        let issue = Err(SpecIssue::Schedule(issue));
        assert_eq!(check(code, 0, &intrinsic, arch)??, issue, "{code}");
    }
    for (code, arch) in [(61, metal), (65, metal), (66, hopper), (67, metal)] {
        assert!(check(code, 0, &intrinsic, arch)?.is_err(), "{code}");
    }
    Ok(())
}
