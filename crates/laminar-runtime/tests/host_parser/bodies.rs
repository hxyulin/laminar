//! Validate the wire format independently of end-to-end body checking.

use super::{PARSER, compile, stub};
use laminar_core::{
    dsl::{KernelBody, ScalarBoundRole, ScalarIssue as I, ScalarKernelSpec, ScalarWrite},
    lang::parser::parse_module_unresolved,
};

const SOURCE: &str =
    "kernel k(act x: f32, out y: f32, param n: u32) { map i in 0..n { y[i] = x[i]; } }";

/// The steps of [`SOURCE`]. Names 0 and 1 are the launch grid, then x, y, n and i.
const STEPS: [[u32; 4]; 10] = [
    [0, 2, 0, 1],
    [0, 3, 1, 1],
    [1, 4, 0, 0],
    [2, 0, 0, 0],
    [4, 4, 0, 0],
    [7, 5, 0, 0],
    [15, 3, 0, 0],
    [8, 5, 0, 0],
    [9, 2, 0, 0],
    [8, 5, 0, 0],
];

fn spec(source: &str) -> anyhow::Result<ScalarKernelSpec> {
    let module = parse_module_unresolved(source, None)?;
    let KernelBody::BlockKernel(block) = &module.kernels[0].body else {
        anyhow::bail!("expected a scalar kernel");
    };
    Ok(block.scalar_source().expect("a scalar body").clone())
}

fn request(names: u32, steps: &[[u32; 4]]) -> Vec<u8> {
    let words = [names].into_iter().chain(steps.concat());
    let bytes = words.flat_map(u32::to_le_bytes);
    [255, 86, 0].into_iter().chain(bytes).collect()
}

#[test]
fn malformed_requests_fail_in_the_parser() -> anyhow::Result<()> {
    let parser = compile(PARSER)?;
    let run = |input: &[u8]| parser.run(input).map_err(anyhow::Error::msg);
    let good = request(6, &STEPS);
    assert_eq!(run(&good)?, [33, 0, 0, 0]);
    for len in 0..good.len() {
        // The domain is step 3, and a kernel may end after any later step.
        let complete = len >= 7 + 4 * 16 && (len - 7) % 16 == 0;
        assert_eq!(run(&good[..len]).is_ok(), complete, "{len}");
    }
    let with = |extra: &[[u32; 4]]| request(6, &[&STEPS[..], extra].concat());
    for input in [
        request(u32::MAX, &STEPS),
        request(5, &STEPS),
        // Unknown steps, encodings and access modes.
        with(&[[21, 0, 0, 0]]),
        request(6, &[&[[0, 2, 0, 16]], &STEPS[1..]].concat()),
        request(6, &[&[[0, 2, 2, 1]], &STEPS[1..]].concat()),
        // Parameters and domains after the domain.
        with(&[[0, 5, 0, 1]]),
        with(&[[1, 5, 0, 0]]),
        with(&[[2, 0, 0, 0]]),
        with(&[[3, 4, 5, 0]]),
        // Scopes and bounds that do not match.
        with(&[[20, 0, 0, 0]]),
        with(&[[18, 0, 0, 0]]),
        with(&[[6, 0, 0, 0]]),
        with(&[[5, 0, 0, 0]]),
        with(&[[5, 0, 0, 0], [5, 0, 0, 0], [6, 0, 0, 0]]),
        with(&[[5, 0, 0, 0], [12, 5, 0, 0], [6, 0, 0, 0]]),
        with(&[[18, 0, 0, 0], [5, 0, 0, 0], [20, 0, 0, 0], [6, 0, 0, 0]]),
    ] {
        assert!(run(&input).is_err(), "{input:?}");
    }
    let mut other = good;
    other[2] = 6;
    assert!(run(&other).is_err());
    Ok(())
}

#[test]
fn malformed_replies_are_rejected() -> anyhow::Result<()> {
    let spec = spec(SOURCE)?;
    let check = |reply: &[u32]| anyhow::Ok(stub(reply)?.check_scalar(&spec));
    for (reply, decision) in [
        ([33, 0, 0, 0], Ok(())),
        ([33, 0, 1, 2], Err(I::DuplicateParam("n".into()))),
        (
            [33, 0, 4, 4],
            Err(I::UnknownBound(ScalarBoundRole::Map, "n".into())),
        ),
        ([33, 0, 5, 7], Err(I::UndefinedVariable("i".into()))),
        ([33, 0, 6, 8], Err(I::UnknownSource("x".into()))),
        (
            [33, 0, 12, 6],
            Err(I::ReadOnly(ScalarWrite::Store, "y".into())),
        ),
    ] {
        assert_eq!(check(&reply)??, decision, "{reply:?}");
    }
    for reply in [
        &[33, 0, 0][..],
        &[33, 0, 0, 0, 0],
        &[32, 0, 0, 0],
        &[33, 1, 0, 0],
        // Success with a position, and issues that cannot occur at a step.
        &[33, 0, 0, 1],
        &[33, 0, 5, 8],
        &[33, 0, 5, 10],
        &[33, 0, 2, 3],
        &[33, 0, 13, 6],
        &[33, 0, 16, 0],
    ] {
        let decision = check(reply)?;
        assert!(decision.is_err(), "{reply:?} {decision:?}");
    }
    Ok(())
}

#[test]
fn a_group_issue_requires_a_group() -> anyhow::Result<()> {
    let spec = spec(
        "kernel k(act x: f32, out y: f32, param n: u32) {
            reduce_rows r in 0..n, c in 0..n { once { y[r] = 1.0; } }
        }",
    )?;
    assert_eq!(compile(PARSER)?.check_scalar(&spec)?, Ok(()));
    assert!(stub(&[33, 0, 3, 3])?.check_scalar(&spec).is_err());
    Ok(())
}
