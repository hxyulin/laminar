//! Version 37 checks which values in a block kernel are the same for every thread.
use std::collections::BTreeSet;

use laminar_core::{
    dsl::{
        BlockBuiltin as B, BlockExpr as E, BlockKernel, BlockPassError, BlockStmt as S,
        canonical_core_programs, try_lower_to_block_ir, verify_uniformity,
    },
    lang::parser::{SpecIssue, SpecRequest},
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

/// Check a kernel with both checkers and return the shared result.
fn compare(
    parser: &WordExecutable,
    kernel: &BlockKernel,
) -> anyhow::Result<Option<BlockPassError>> {
    let expected = verify_uniformity(kernel).err();
    let actual = parser.check_spec(SpecRequest::Block(kernel))?;
    let issue = expected.clone().map(SpecIssue::Block);
    assert_eq!(actual.err(), issue, "{:#?}", kernel.body);
    Ok(expected)
}

#[test]
fn generated_kernels_match_rust() -> anyhow::Result<()> {
    let parser = compile(PARSER)?;
    let mut kernels = Kernels(Random(37));
    let mut seen = BTreeSet::new();
    let mut valid = 0;
    for _ in 0..12_000 {
        match compare(&parser, &kernels.kernel())? {
            None => valid += 1,
            Some(BlockPassError::DivergentEarlyReturn { .. }) => {
                seen.insert("return".to_owned());
            }
            Some(BlockPassError::NonUniformControlFlow { construct, .. }) => {
                seen.insert(construct);
            }
            Some(other) => anyhow::bail!("unexpected error {other}"),
        }
    }
    assert!((2_000..10_000).contains(&valid), "{valid} valid kernels");
    let expected = [
        "CopyTile::col_limit",
        "CopyTile::dst_offset",
        "CopyTile::dst_stride",
        "CopyTile::row_limit",
        "CopyTile::src_offset",
        "CopyTile::src_stride",
        "FragStore::UniformGuarded",
        "FragStore::col_limit",
        "FragStore::dst_offset",
        "FragStore::dst_stride",
        "FragStore::row_limit",
        "MmaAccum::a_offset",
        "MmaAccum::a_stride",
        "MmaAccum::b_offset",
        "MmaAccum::b_stride",
        "MmaTile::UniformGuarded",
        "MmaTile::compute::a_offset",
        "MmaTile::compute::b_offset",
        "MmaTile::compute::direct_dst::c_offset",
        "MmaTile::compute::direct_dst::ldc",
        "MmaTile::compute::lda",
        "MmaTile::compute::ldb",
        "MmaTile::compute::m_valid",
        "MmaTile::compute::n_valid",
        "UniformFor",
        "UniformIf",
        "return",
    ];
    assert_eq!(
        seen.iter().map(String::as_str).collect::<Vec<_>>(),
        expected
    );
    Ok(())
}

#[test]
fn standard_kernels_match_rust() -> anyhow::Result<()> {
    let parser = compile(PARSER)?;
    let mut count = 0;
    for program in canonical_core_programs() {
        let Some(lowered) = try_lower_to_block_ir(&program) else {
            continue;
        };
        let (mut kernel, _) = lowered?;
        assert_eq!(compare(&parser, &kernel)?, None, "{}", program.name);
        // The same kernel must fail with an early return that differs between lanes.
        kernel.body.push(S::UniformEarlyReturn {
            cond: E::Builtin(B::LaneId),
        });
        assert!(compare(&parser, &kernel)?.is_some(), "{}", program.name);
        count += 1;
    }
    assert!(count > 20, "{count} kernels");
    Ok(())
}
