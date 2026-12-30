//! Validate the wire format independently of end-to-end rule checking.

use super::{PARSER, compile, stub};
use laminar_core::{
    dsl::{QuantEncoding, TuneIssue, TuneSpace},
    lang::{
        DimExpr, RewriteDef, TensorType,
        parser::{
            OperatorRule, RewriteIssue as I, RewriteTypes, RuleDecision as D, RuleRequest as R,
            TypeMismatch, parse_module_unresolved,
        },
        typecheck_rewrite,
    },
};

const PARAMS: &str = "x: Tensor<[B, H], f32>, y: Tensor<[B, H], f32>, w: Tensor<[H], f32>,
    v: Tensor<[H], bf16>, g: Tensor<[4 * H, H], f32>, u: Tensor<[H, H], f32>";

fn rewrite(lhs: &str, rhs: &str) -> anyhow::Result<RewriteDef> {
    let source = format!("rewrite r({PARAMS}) {{ {lhs} => {rhs}; }}");
    Ok(parse_module_unresolved(&source, None)?.rewrites.remove(0))
}

fn tune() -> anyhow::Result<TuneSpace> {
    let source = "kernel k(act x: f32, out y: f32, param n: u32) {
        map i in 0..n { y[i] = x[i]; }
        tune { threads in [32, 64] default 64; where threads >= target.subgroup_size; }
    }";
    let mut module = parse_module_unresolved(source, None)?;
    Ok(module.kernels.remove(0).tune_space.expect("a tuning space"))
}

#[test]
fn operand_positions_select_the_diagnostic() -> anyhow::Result<()> {
    let parser = compile(PARSER)?;
    for (lhs, step, [actual, expected], message) in [
        (
            "post_norm_add_rmsnorm(x, g, w)",
            3,
            [0, 1],
            "rewrite `r` (lhs) op `post_norm_add_rmsnorm`: res vs x mismatch: dimension 0 mismatch: expected `4 * H` in `Tensor<[4 * H, H], f32>`, found `B` in `Tensor<[B, H], f32>`",
        ),
        (
            "post_norm_add_rmsnorm(x, y, w, v)",
            4,
            [3, 2],
            "rewrite `r` (lhs) op `post_norm_add_rmsnorm`: w_next mismatch: dtype mismatch: expected `f32`, found `bf16`",
        ),
        (
            "swiglu_linear(x, g, u)",
            3,
            [1, 2],
            "rewrite `r` (lhs) op `swiglu_linear`: w_gate vs w_up mismatch: dimension 0 mismatch: expected `H` in `Tensor<[H, H], f32>`, found `4 * H` in `Tensor<[4 * H, H], f32>`",
        ),
    ] {
        let rewrite = rewrite(lhs, "x")?;
        let D::Rewrite(types) = parser.check_rules(R::Rewrite(&rewrite))? else {
            panic!("expected rewrite types for {lhs}");
        };
        assert_eq!(types.values, []);
        let Some(I::Operands {
            step: found,
            actual: a,
            expected: b,
            ..
        }) = types.issue
        else {
            panic!("expected an operand mismatch, found {:?}", types.issue);
        };
        assert_eq!((found, [a, b]), (step, [actual, expected]), "{lhs}");
        let error = typecheck_rewrite(&rewrite).unwrap_err();
        assert_eq!(error.to_string(), message);
    }
    // Both patterns pass, including the larger operators.
    let fused = rewrite(
        "add(post_norm_add_rmsnorm(x, y, w, w), rms_norm(x, w))",
        "linear(swiglu_linear(x, g, g), linear(u, g), w)",
    )?;
    let D::Rewrite(types) = parser.check_rules(R::Rewrite(&fused))? else {
        panic!("expected rewrite types");
    };
    let sizes = types.values.iter().map(ToString::to_string);
    assert_eq!(
        sizes.collect::<Vec<_>>(),
        [
            "Tensor<[B, H], f32>",
            "Tensor<[B, H], f32>",
            "Tensor<[B, H], f32>",
            "Tensor<[B, 4 * H], f32>",
            "Tensor<[H, 4 * H], f32>",
            "Tensor<[B, H], f32>",
        ]
    );
    assert_eq!(types.issue, None);
    Ok(())
}

#[test]
fn malformed_requests_fail_in_the_parser() -> anyhow::Result<()> {
    let parser = compile(PARSER)?;
    let run = |input: &[u8]| parser.run(input).map_err(anyhow::Error::msg);
    let words = |words: &[u32]| {
        let bytes = words.iter().flat_map(|word| word.to_le_bytes());
        [255, 85, 0].into_iter().chain(bytes).collect::<Vec<_>>()
    };
    // One tensor `x: [x]`, the pattern `x => x` and the guard `rank(x) == 1`.
    let rewrite = [
        1, 0, 1, 1, 1, 0, 0, 0, 0, 1, 0, 1, 1, 1, 0, 1, 2, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 2, 0,
        0, 1,
    ];
    assert_eq!(run(&words(&rewrite))?, [32, 0, 0, 0, 0, 0, 0]);
    for len in 0..rewrite.len() {
        assert!(run(&words(&rewrite[..len])).is_err(), "{len}");
    }
    assert!(run(&words(&[&rewrite[..], &[0]].concat())).is_err());
    for (at, word) in [
        (0, u32::MAX),
        (1, 1),
        (4, 9),
        (15, 0),
        (15, 3),
        (16, 1),
        (17, 3),
        (17, 1),
        (28, 3),
        (30, 6),
    ] {
        let mut changed = rewrite;
        changed[at] = word;
        assert!(run(&words(&changed)).is_err(), "{at} {word}");
    }

    let tune = |body: &[u8]| run(&[&[255, 85, 1], body].concat());
    let space = b"\x01a\0\x02i1\0\x03\0\x04\x05na\0\x06tma\0\0";
    let good = [32, 1, 0, 0, 0, 0, 0];
    assert_eq!(tune(space)?, good);
    for len in 0..space.len() {
        // An early issue is a valid reply to a damaged request. Success is not,
        // except after a complete parameter, constraint or reference.
        let accepted = |body: &[u8]| tune(body).is_ok_and(|reply| reply == good);
        assert!(!accepted(&space[..len]), "{len}");
        let closed = [&space[..len], &[0]].concat();
        assert_eq!(
            accepted(&closed),
            [0, 9, 10, 14, 19].contains(&len),
            "{len}"
        );
    }
    for body in [
        &b"\x07\0"[..],
        b"\x01a\0\x02i1\0\0",
        b"\x01a\0\x02i1\0\x04\0",
        b"\x02i1\0\0",
        b"\x03\0\0",
        b"\x05na\0\0",
        b"\x06tma\0\0",
        b"\x04\x01a\0\0",
        b"\x04\x05threads\0\0",
        b"\0\0",
    ] {
        assert!(tune(body).is_err(), "{body:?}");
    }
    assert!(run(&[255, 85, 2, 0]).is_err());
    assert!(run(&[255, 85]).is_err());
    Ok(())
}

#[test]
fn malformed_replies_are_rejected() -> anyhow::Result<()> {
    let rewrite = rewrite("neg(x)", "neg(x)")?;
    let space = tune()?;
    // Dimension 1 of the table is `H`.
    let row = TensorType::new(vec![DimExpr::sym("H")], QuantEncoding::F32);
    let types = |values: Vec<TensorType>, issue| D::Rewrite(RewriteTypes { values, issue });
    let accepted = [
        (
            R::Rewrite(&rewrite),
            vec![32, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1],
            types(vec![row.clone(), row.clone()], None),
        ),
        (
            R::Rewrite(&rewrite),
            vec![32, 0, 8, 0, 0, 0, 0],
            types(Vec::new(), Some(I::UnboundResult("B".to_owned()))),
        ),
        (
            R::Rewrite(&rewrite),
            vec![32, 0, 6, 6, 2, 0, 0, 1, 1, 1],
            types(vec![row], Some(I::Rule(2, OperatorRule::Unknown))),
        ),
        (
            R::Rewrite(&rewrite),
            vec![32, 0, 12, 0, 0, 0, 4],
            types(Vec::new(), Some(I::Result(TypeMismatch::Dim(1)))),
        ),
        (R::Tune(&space), vec![32, 1, 0, 0, 0, 0, 0], D::Tune(Ok(()))),
        (
            R::Tune(&space),
            vec![32, 1, 6, 0, 1, 2, 0],
            D::Tune(Err(TuneIssue::UnknownTarget {
                constraint: 1,
                property: 2,
            })),
        ),
    ];
    for (request, reply, decision) in accepted {
        assert_eq!(stub(&reply)?.check_rules(request)?, decision, "{reply:?}");
    }
    let rejected: [(R<'_>, &[&[u32]]); 2] = [
        (
            R::Rewrite(&rewrite),
            &[
                &[32, 0, 0, 0, 0, 0],
                &[31, 0, 0, 0, 0, 0, 0],
                &[32, 1, 0, 0, 0, 0, 0],
                &[32, 0, 0, 0, 0, 0, 1],
                &[32, 0, 1, 0, 1, 0, 0],
                &[32, 0, 5, 0, 0, 0, 99],
                &[32, 0, 6, 3, 0, 0, 0],
                &[32, 0, 6, 0, 0, 1, 0],
                &[32, 0, 7, 0, 1, 1, 0],
                &[32, 0, 8, 0, 0, 0, 99],
                &[32, 0, 12, 0, 0, 0, 0],
                &[32, 0, 13, 0, 0, 0, 0],
                &[32, 0, 0, 0, 0, 0, 0, 1],
                &[32, 0, 0, 0, 0, 0, 0, 1, 2, 0],
                &[32, 0, 0, 0, 0, 0, 0, 16, 0],
                &[32, 0, 0, 0, 0, 0, 0, 1, 1, 99],
            ],
        ),
        (
            R::Tune(&space),
            &[
                &[32, 0, 0, 0, 0, 0, 0],
                &[32, 1, 0, 0, 0, 0, 0, 0],
                &[32, 1, 1, 0, 0, 1, 0],
                &[32, 1, 5, 0, 0, 0, 1],
                &[32, 1, 7, 0, 0, 0, 0],
            ],
        ),
    ];
    for (request, replies) in rejected {
        for reply in replies {
            let decision = stub(reply)?.check_rules(request);
            assert!(decision.is_err(), "{reply:?} {decision:?}");
        }
    }
    Ok(())
}
