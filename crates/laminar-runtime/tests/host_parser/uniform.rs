//! Validate the wire format of uniformity checks.

use super::{PARSER, compile, stub};
use laminar_core::{
    dsl::{BlockKernel, KernelBody, Uniformity, UniformityIssue as Issue},
    lang::parser::{SpecIssue, SpecRequest, parse_module_unresolved},
};

/// Two names, then steps of two words.
///
/// ```text
/// let a = lane_id; if (0) { a = warp_reduce(a); } for b in 0..0 step 0 {}
/// lane_if (b) { atomic b; }
/// ```
const WORDS: &[u32] = &[
    2, // names
    2, 10, 7, 0, // builtin, let
    0, 0, 13, 0, 1, 0, 6, 0, 8, 0, 17, 0, 18, 0, // if, read, vote, assign, else, end
    0, 0, 0, 0, 0, 0, 14, 1, 18, 0, // for, end
    1, 1, 15, 0, 9, 1, 17, 0, 18, 0, // read, lane if, vary, else, end
];

fn request(words: &[u32]) -> Vec<u8> {
    let bytes = words.iter().flat_map(|word| word.to_le_bytes());
    [255, 86, 9].into_iter().chain(bytes).collect()
}

#[test]
fn malformed_uniformity_requests_fail_in_the_parser() -> anyhow::Result<()> {
    let parser = compile(PARSER)?;
    let run = |input: &[u8]| parser.run(input).map_err(anyhow::Error::msg);
    let good = request(WORDS);
    assert_eq!(run(&good)?, [37, 9, 0, 0, 0, 0, 0]);
    assert_eq!(run(&request(&[0]))?, [37, 9, 0, 0, 0, 0, 0]);
    // A shorter request is valid where a statement outside every scope ends.
    let ends = [5, 19, 29, 39].map(|words| 3 + 4 * words).into_iter();
    let ends = ends.chain([7]).collect::<Vec<_>>();
    for len in 0..good.len() {
        assert_eq!(run(&good[..len]).is_ok(), ends.contains(&len), "{len}");
    }
    let bad: &[(&str, &[u32])] = &[
        ("unknown step", &[1, 19, 0]),
        ("too many names", &[u32::MAX]),
        ("read of an unknown name", &[1, 1, 1, 11, 0]),
        ("declaration of an unknown name", &[1, 9, 1]),
        ("unknown coordinate", &[0, 2, 11, 11, 0]),
        ("unknown memory", &[0, 0, 0, 4, 4, 11, 0]),
        ("load without an index", &[0, 4, 0]),
        ("empty join", &[0, 3, 0, 11, 0]),
        ("wide join", &[0, 0, 0, 0, 0, 0, 0, 0, 0, 3, 4, 11, 0]),
        ("join without operands", &[0, 0, 0, 3, 2, 11, 0]),
        (
            "quantized read without a count",
            &[0, 0, 0, 0, 0, 0, 0, 0, 0, 5, 0, 11, 0],
        ),
        (
            "unknown scale flag",
            &[0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 5, 2, 11, 0],
        ),
        ("let without a value", &[1, 7, 0]),
        ("unused value", &[1, 0, 0, 0, 0, 7, 0]),
        ("value before a declaration", &[1, 0, 0, 9, 0]),
        ("value at the end", &[0, 0, 0]),
        ("loop without a step", &[1, 0, 0, 0, 0, 14, 0, 18, 0]),
        ("else outside a branch", &[0, 17, 0]),
        (
            "else in a loop",
            &[1, 0, 0, 0, 0, 0, 0, 14, 0, 17, 0, 18, 0],
        ),
        ("two else steps", &[0, 0, 0, 13, 0, 17, 0, 17, 0, 18, 0]),
        ("branch without else", &[0, 0, 0, 13, 0, 18, 0]),
        ("end outside a scope", &[0, 18, 0]),
        ("open scope", &[0, 0, 0, 13, 0, 17, 0]),
        (
            "return in a lane branch",
            &[0, 0, 0, 15, 0, 0, 0, 11, 0, 17, 0, 18, 0],
        ),
        (
            "block reduction in a lane branch",
            &[1, 0, 0, 15, 0, 10, 0, 17, 0, 18, 0],
        ),
        (
            "uniform branch in a lane loop",
            &[1, 0, 0, 0, 0, 0, 0, 16, 0, 0, 0, 13, 0, 17, 0, 18, 0, 18, 0],
        ),
    ];
    for (name, words) in bad {
        assert!(run(&request(words)).is_err(), "{name}");
    }
    Ok(())
}

#[test]
fn replies_name_the_first_divergent_step() -> anyhow::Result<()> {
    let parser = compile(PARSER)?;
    let run = |words: &[u32]| parser.run(&request(words)).map_err(anyhow::Error::msg);
    let cases: &[(&[u32], [u32; 5])] = &[
        // An early return and an operand.
        (&[0, 2, 9, 11, 0], [1, 1, 1, 0, 0]),
        (&[0, 0, 0, 12, 0, 2, 3, 12, 0], [2, 3, 2, 0, 0]),
        (&[0, 2, 10, 13, 0, 17, 0, 18, 0], [3, 1, 2, 0, 0]),
        // Each bound of a loop.
        (&[1, 2, 9, 0, 0, 2, 4, 14, 0, 18, 0], [4, 3, 1, 0, 2]),
        // A block count does not decide whether a quantized read varies.
        (
            &[0, 0, 0, 0, 0, 0, 0, 2, 10, 0, 0, 5, 0, 12, 0, 2, 10, 11, 0],
            [1, 8, 2, 0, 0],
        ),
        // The second pass over a loop sees the assignment at its end.
        (
            &[2, 0, 0, 0, 0, 0, 0, 14, 0, 1, 1, 11, 0, 2, 10, 8, 1, 18, 0],
            [1, 5, 2, 0, 0],
        ),
        // A branch keeps the widest value of both arms.
        (
            &[
                1, 0, 0, 13, 0, 2, 9, 7, 0, 17, 0, 0, 0, 7, 0, 18, 0, 1, 0, 11, 0,
            ],
            [1, 9, 1, 0, 0],
        ),
    ];
    for (words, reply) in cases {
        assert_eq!(run(words)?, [&[37, 9], &reply[..]].concat(), "{words:?}");
    }
    Ok(())
}

const SOURCE: &str = "
kernel k(act x: f32, out y: f32, param n: u32) {
    schedule { threads: 32 }
    block {
        if_uniform (bid_x() >= n) { return; }
        for_uniform i in 0u..n {
            y[i] = x[i];
        }
        if_uniform (n > 1u) { y[0u] = 1.0; }
    }
}";

fn kernel() -> anyhow::Result<BlockKernel> {
    let mut module = parse_module_unresolved(SOURCE, None)?;
    let KernelBody::BlockKernel(kernel) = module.kernels.remove(0).body else {
        anyhow::bail!("expected a block kernel");
    };
    Ok(*kernel)
}

#[test]
fn replies_must_fit_the_block_kernel() -> anyhow::Result<()> {
    let kernel = kernel()?;
    let check = |reply: &[u32]| anyhow::Ok(stub(reply)?.check_spec(SpecRequest::Block(&kernel)));
    // The condition of the return has three steps. The loop follows its bounds.
    let (first, last) = (3, 7);
    let (warp, lane) = (Uniformity::WarpUniform, Uniformity::LaneVarying);
    for (reply, issue) in [
        ([37, 9, 1, first, 1, 0, 0], Issue::EarlyReturn(warp)),
        (
            [37, 9, 4, last, 0, 2, 0],
            Issue::For {
                var: "i".to_owned(),
                bounds: [Uniformity::CtaUniform, lane, Uniformity::CtaUniform],
            },
        ),
    ] {
        let issue = SpecIssue::Block(issue.into());
        assert_eq!(check(&reply)??, Err(issue), "{reply:?}");
    }
    assert_eq!(check(&[37, 9, 0, 0, 0, 0, 0])??, Ok(()));
    for reply in [
        &[36, 9, 0, 0, 0, 0, 0][..],
        &[37, 8, 0, 0, 0, 0, 0],
        &[37, 9, 0, 0],
        &[37, 9, 0, 1, 0, 0, 0],
        &[37, 9, 0, 0, 1, 0, 0],
        // An issue without a divergent value, or with an unknown one.
        &[37, 9, 1, first, 0, 0, 0],
        &[37, 9, 1, first, 3, 0, 0],
        &[37, 9, 1, first, 1, 1, 0],
        // Issues that do not occur at the step.
        &[37, 9, 2, first, 1, 0, 0],
        &[37, 9, 3, first, 1, 0, 0],
        &[37, 9, 4, first, 1, 0, 0],
        &[37, 9, 1, last, 1, 0, 0],
        &[37, 9, 5, first, 1, 0, 0],
        &[37, 9, 1, 1000, 1, 0, 0],
    ] {
        assert!(check(reply)?.is_err(), "{reply:?}");
    }
    Ok(())
}
