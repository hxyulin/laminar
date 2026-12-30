//! Version 38 adds the memory flags that the barriers of a block kernel need.
use std::collections::BTreeSet;

use laminar_core::dsl::{
    BlockKernel, BlockPassError, BlockStmt as S, MmaTailGuard, PdlOp, SynthesizedBarrier,
    canonical_core_programs, synthesize_memory_barriers, try_lower_to_block_ir,
};
use laminar_runtime::host::WordExecutable;

#[path = "parser_support/kernels.rs"]
mod kernels;
mod parser_support;
#[path = "parser_support/random.rs"]
mod random;
use kernels::Kernels;
use parser_support::{PARSER, compile};
use random::Random;

/// Run the pass in both languages and return the shared result.
fn compare(
    parser: &WordExecutable,
    kernel: &BlockKernel,
) -> anyhow::Result<Result<BlockKernel, BlockPassError>> {
    let mut expected = kernel.clone();
    let mut actual = kernel.clone();
    let error = synthesize_memory_barriers(&mut expected).err();
    let issue = parser.synthesize_barriers(&mut actual)?.err();
    assert_eq!(issue.map(BlockPassError::from), error, "{kernel:#?}");
    if let Some(error) = error {
        assert_eq!(&actual, kernel, "an invalid kernel stays unchanged");
        return Ok(Err(error));
    }
    assert_eq!(actual, expected, "{:#?}", kernel.body);
    Ok(Ok(actual))
}

#[test]
fn generated_kernels_match_rust() -> anyhow::Result<()> {
    let parser = compile(PARSER)?;
    let mut kernels = Kernels(Random(38));
    let mut seen = BTreeSet::new();
    let (mut valid, mut changed) = (0, 0);
    for _ in 0..12_000 {
        let kernel = kernels.kernel();
        match compare(&parser, &kernel)? {
            Ok(result) => {
                valid += 1;
                changed += usize::from(result != kernel);
            }
            Err(
                BlockPassError::PdlPreWaitMutableRead { detail, .. }
                | BlockPassError::PdlEarlyReturnBeforeWait { detail, .. }
                | BlockPassError::UnwaitedAsyncCopy { detail, .. },
            ) => {
                // Leave out the names in backticks.
                let words = detail.split('`').step_by(2).collect::<Vec<_>>();
                seen.insert(words.concat());
            }
            Err(other) => anyhow::bail!("unexpected error {other}"),
        }
    }
    assert!((2_000..10_000).contains(&valid), "{valid} valid kernels");
    assert!(changed > 1_000, "{changed} changed kernels");
    // Nine global reads, seven shared reads, the early return and the exit.
    assert_eq!(seen.len(), 18, "{seen:#?}");
    Ok(())
}

/// Remove the flags that lowering has already added.
fn reset(stmts: &mut [S]) -> usize {
    let guard = |guard: Option<&mut MmaTailGuard>| match guard {
        Some(MmaTailGuard::UniformGuarded { tail_fallback, .. }) => reset(tail_fallback),
        _ => 0,
    };
    let counts = stmts.iter_mut().map(|stmt| match stmt {
        S::Sync(op) => {
            op.synthesized = SynthesizedBarrier::default();
            1
        }
        S::UniformIf {
            then_body,
            else_body,
            ..
        } => reset(then_body) + reset(else_body),
        S::UniformFor { body, .. } => reset(body),
        S::MmaTile(op) => reset(&mut op.fast_body) + guard(Some(&mut op.tail_guard)),
        S::FragStore(op) => guard(op.guard.as_mut()),
        _ => 0,
    });
    counts.sum()
}

#[test]
fn standard_kernels_match_rust() -> anyhow::Result<()> {
    let parser = compile(PARSER)?;
    let (mut count, mut barriers) = (0, 0);
    for program in canonical_core_programs() {
        let Some(lowered) = try_lower_to_block_ir(&program) else {
            continue;
        };
        let (lowered, _) = lowered?;
        let mut kernel = lowered.clone();
        barriers += reset(&mut kernel.body);
        assert_eq!(compare(&parser, &kernel)?, Ok(lowered), "{}", program.name);
        // Without a wait, a kernel that depends on others may read stale memory.
        kernel.pdl.enabled = true;
        kernel.pdl_readonly_buffers.clear();
        kernel.body.retain(|stmt| *stmt != S::Pdl(PdlOp::Wait));
        let _ = compare(&parser, &kernel)?;
        count += 1;
    }
    assert!(count > 20 && barriers > 5, "{count} {barriers}");
    Ok(())
}
