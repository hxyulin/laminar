//! Validate the wire format of barrier plans.

use super::{PARSER, compile, stub};
use laminar_core::{
    dsl::{
        BarrierIssue as Issue, BlockKernel, BlockStmt, KernelBody, MemoryRead, MetalMemFlags,
        VulkanMemoryBarrier,
    },
    lang::parser::parse_module_unresolved,
};

/// Header, then steps of two words.
///
/// ```text
/// wait; for { copy; commit; drain 0; sync; reduce s; }
/// if { write global; } else {} once { read; } shared; return;
/// ```
const WORDS: &[u32] = &[
    1, 1, 1, 1, // waits, has shared memory, writes, scratches
    6, 0, 11, 0, 3, 0, 4, 0, // wait, for, copy, commit
    5, 0, 8, 37, 9, 0, 14, 0, // drain, sync, reduce, end
    10, 0, 2, 0, 13, 0, 14, 0, // if, write, else, end
    12, 0, 0, 1, 14, 0, // once, read, end
    1, 0, 7, 0, // shared, return
];

fn request(words: &[u32]) -> Vec<u8> {
    let bytes = words.iter().flat_map(|word| word.to_le_bytes());
    [255, 86, 10].into_iter().chain(bytes).collect()
}

#[test]
fn malformed_barrier_requests_fail_in_the_parser() -> anyhow::Result<()> {
    let parser = compile(PARSER)?;
    let run = |input: &[u8]| parser.run(input).map_err(anyhow::Error::msg);
    let good = request(WORDS);
    assert_eq!(run(&good)?, [38, 10, 0, 0, 1, 1]);
    // A shorter request is valid where a step outside every scope ends.
    let ends = [4, 6, 20, 28, 34, 36, 38].map(|words| 3 + 4 * words);
    for len in 0..good.len() {
        assert_eq!(run(&good[..len]).is_ok(), ends.contains(&len), "{len}");
    }
    let bad: &[(&str, &[u32])] = &[
        ("no header", &[0, 0]),
        ("unknown wait flag", &[2, 0, 0, 0]),
        ("unknown memory flag", &[0, 2, 0, 0]),
        ("unknown access", &[0, 0, 3, 0]),
        ("too many scratches", &[0, 0, 0, u32::MAX]),
        ("unknown step", &[0, 0, 0, 0, 15, 0]),
        ("unknown read flag", &[0, 0, 0, 0, 0, 2]),
        ("word after a shared read", &[0, 0, 0, 0, 1, 1]),
        ("unknown memory", &[0, 0, 0, 0, 2, 4]),
        ("unknown barrier", &[0, 0, 0, 0, 8, 48]),
        ("unknown scratch", &[0, 0, 0, 1, 9, 2]),
        ("else outside a branch", &[0, 0, 0, 0, 13, 0]),
        ("else in a loop", &[0, 0, 0, 0, 11, 0, 13, 0, 14, 0]),
        ("two else steps", &[0, 0, 0, 0, 10, 0, 13, 0, 13, 0, 14, 0]),
        ("branch without else", &[0, 0, 0, 0, 10, 0, 14, 0]),
        ("end outside a scope", &[0, 0, 0, 0, 14, 0]),
        ("open scope", &[0, 0, 0, 0, 12, 0]),
    ];
    for (name, words) in bad {
        assert!(run(&request(words)).is_err(), "{name}");
    }
    Ok(())
}

#[test]
fn barrier_plans_cover_every_path() -> anyhow::Result<()> {
    let parser = compile(PARSER)?;
    let run = |words: &[u32]| parser.run(&request(words)).map_err(anyhow::Error::msg);
    let cases: &[(&[u32], &[u32])] = &[
        // A full barrier without earlier writes orders shared memory if it exists.
        (&[0, 1, 0, 0, 8, 5], &[0, 0, 1]),
        (&[0, 0, 0, 0, 8, 5], &[0, 0, 0]),
        // The barrier orders a write to global memory.
        (&[0, 0, 0, 0, 2, 0, 8, 5, 8, 5], &[0, 0, 2, 0]),
        // The back edge of a loop carries a write to the barrier before it.
        (&[0, 0, 0, 0, 11, 0, 8, 5, 2, 0, 14, 0], &[0, 0, 2]),
        // A barrier waits for a copy that is still pending.
        (&[0, 0, 0, 0, 3, 0, 8, 5], &[0, 0, 5]),
        // Wait for the first of two copies. The barrier waits for the second one.
        (
            &[0, 0, 0, 0, 3, 0, 4, 0, 3, 0, 4, 0, 5, 1, 8, 5, 1, 0],
            &[0, 0, 5],
        ),
        (&[0, 0, 0, 0, 3, 0, 4, 0, 3, 0, 4, 0, 5, 1, 1, 0], &[2, 5]),
        (&[0, 0, 0, 0, 3, 0, 4, 0, 3, 0, 4, 0, 5, 1], &[4, 5]),
        // Two reductions share a scratch buffer.
        (&[0, 0, 0, 2, 9, 0, 9, 2, 9, 0], &[0, 0, 1, 0, 1]),
        (&[1, 0, 0, 0, 0, 0, 0, 1], &[1, 1]),
        (&[0, 0, 0, 0, 3, 0, 1, 0], &[2, 1]),
        (&[1, 0, 0, 0, 7, 0], &[0, 0]),
        (&[1, 0, 1, 0, 7, 0], &[3, 0]),
        // The kernel writes no global memory, so it may return early.
        (&[1, 0, 2, 0, 7, 0], &[0, 0]),
        (&[1, 0, 2, 0, 7, 0, 2, 0], &[3, 0]),
        (&[0, 0, 0, 0, 3, 0, 4, 0], &[4, 2]),
    ];
    for (words, reply) in cases {
        assert_eq!(run(words)?, [&[38, 10], *reply].concat(), "{words:?}");
    }
    Ok(())
}

const SOURCE: &str = "kernel k(act x: f32, out y: f32, param n: u32) {
    schedule { threads: 32 }
    block {
        if_uniform (n > 4u) { return; }
        y[0u] = x[0u];
        sync(cta, shared);
    }
}";

fn kernel() -> anyhow::Result<BlockKernel> {
    let module = parse_module_unresolved(SOURCE, None)?;
    let KernelBody::BlockKernel(kernel) = &module.kernels[0].body else {
        anyhow::bail!("the module has a block kernel");
    };
    let mut kernel = (**kernel).clone();
    kernel.pdl.enabled = true;
    Ok(kernel)
}

#[test]
fn replies_must_fit_the_block_kernel() -> anyhow::Result<()> {
    let original = kernel()?;
    let plan = |reply: &[u32]| {
        let mut kernel = original.clone();
        let result = stub(reply)?.synthesize_barriers(&mut kernel);
        let changed = kernel != original;
        anyhow::Ok((result, kernel, changed))
    };
    // The return, the read, the write and the barrier.
    let name = "k".to_owned();
    let (label, buf) = ("x".to_owned(), "x".to_owned());
    let read = MemoryRead::Load;
    for (reply, issue) in [
        (
            [38, 10, 3, 0],
            Issue::EarlyReturn {
                kernel: name.clone(),
            },
        ),
        ([38, 10, 1, 1], Issue::MutableRead { read, label, buf }),
        ([38, 10, 4, 4], Issue::UnfinishedCopy { kernel: name }),
    ] {
        let (result, _, changed) = plan(&reply)?;
        assert_eq!(result?, Err(issue), "{reply:?}");
        assert!(!changed);
    }
    for (effect, vulkan, metal, drain) in [
        (0, VulkanMemoryBarrier::None, MetalMemFlags::None, None),
        (
            1,
            VulkanMemoryBarrier::Shared,
            MetalMemFlags::Threadgroup,
            None,
        ),
        (2, VulkanMemoryBarrier::Buffer, MetalMemFlags::Device, None),
        (
            7,
            VulkanMemoryBarrier::Group,
            MetalMemFlags::DeviceAndThreadgroup,
            Some(0),
        ),
    ] {
        let (result, kernel, _) = plan(&[38, 10, 0, 0, effect])?;
        assert_eq!(result?, Ok(()));
        let Some(BlockStmt::Sync(op)) = kernel.body.last() else {
            anyhow::bail!("the kernel ends with a barrier");
        };
        let flags = op.synthesized;
        assert_eq!((flags.vulkan_mem, flags.metal_flags), (vulkan, metal));
        assert_eq!(flags.cuda_drain_async_groups, drain);
    }
    for reply in [
        &[37, 10, 0, 0, 0][..],
        &[38, 9, 0, 0, 0],
        &[38, 10, 0],
        &[38, 10, 0, 0],
        &[38, 10, 0, 1, 0],
        &[38, 10, 0, 0, 8],
        &[38, 10, 0, 0, 0, 0],
        // Issues that do not occur at the step.
        &[38, 10, 1, 0],
        &[38, 10, 2, 1],
        &[38, 10, 3, 1],
        &[38, 10, 4, 0],
        &[38, 10, 4, 5],
        &[38, 10, 5, 0],
        &[38, 10, 3, 0, 0],
    ] {
        let (result, _, changed) = plan(reply)?;
        assert!(result.is_err() && !changed, "{reply:?}");
    }
    Ok(())
}
