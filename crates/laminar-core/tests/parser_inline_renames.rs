//! Check the boundary between the saved renamer and typed helper expansion.

use std::cell::Cell;

use laminar_core::lang::{
    LamModule, ParseError,
    lexer::{TokenKind as K, tokenize},
    parser::{
        Frontend, InlineRename, InlineRenamer, InlineSource,
        InlineSource::{Local, Parameter},
        parse_module_unresolved, parse_module_unresolved_with_frontend,
    },
};

const SOURCE: &str = "
fn add(z: f32, a: f32) -> f32 { let tmp = z + a; tmp }
kernel mapped(act data: f32, out y: f32, param n: u32) {
    map i in 0..n { y[i] = add(data[i], 1.0); }
}
kernel blocked(act data: f32, out y: f32) {
    block {
        let i = tid_x();
        lane_if (i < 32u) { y[i] = add(data[i], 1.0); }
    }
    schedule { threads: 32; }
}";

fn parse(src: &str, rename: &InlineRenamer<'_>) -> Result<LamModule, ParseError> {
    parse_module_unresolved_with_frontend(
        src,
        None,
        Frontend {
            inline_renamer: Some(rename),
            ..Frontend::new(&tokenize)
        },
    )
}

fn edit(at: usize, source: InlineSource) -> InlineRename {
    InlineRename { at, source }
}

#[test]
fn scalar_and_block_expansions_use_sorted_formals_and_original_tokens() {
    let calls = Cell::new(0);
    let actual = parse(SOURCE, &|tokens, params| {
        calls.set(calls.get() + 1);
        assert_eq!(params, ["a", "z"]);
        assert_eq!(tokens[0].kind, K::LBrace);
        assert_eq!(tokens[0].span.line, 2);
        assert_eq!(tokens[9].kind, K::RBrace);
        assert_eq!(tokens[10].kind, K::Eof);
        Ok(vec![
            edit(2, Local(2)),
            edit(4, Parameter(1)),
            edit(6, Parameter(0)),
            edit(8, Local(2)),
        ])
    })
    .unwrap();
    assert_eq!(calls.get(), 2);
    assert_eq!(actual, parse_module_unresolved(SOURCE, None).unwrap());
}

#[test]
fn reference_parameters_bind_to_the_callers_buffer() {
    let src = "
        fn write(dst: &mut global<f32>) { dst[0u] = 1.0; }
        kernel k(out y: f32) { block { write(y); } }";
    let actual = parse(src, &|_, params| {
        assert_eq!(params, ["dst"]);
        Ok(vec![edit(1, Parameter(0))])
    })
    .unwrap();
    assert_eq!(actual, parse_module_unresolved(src, None).unwrap());
}

#[test]
fn malformed_substitutions_do_not_revert_to_rust() {
    for edits in [
        vec![edit(2, Local(2)), edit(2, Local(2))],
        vec![edit(4, Parameter(1)), edit(2, Local(2))],
        vec![edit(usize::MAX, Local(2))],
        vec![edit(10, Local(10))],
        vec![edit(3, Local(3))],
        vec![edit(4, Parameter(0))],
        vec![edit(4, Parameter(usize::MAX))],
        vec![edit(4, Local(4))],
        vec![edit(8, Local(6))],
        vec![edit(8, Local(usize::MAX))],
    ] {
        let err = parse(SOURCE, &|_, _| Ok(edits.clone())).unwrap_err();
        assert!(err.message.contains("inline rename"), "{edits:?}: {err}");
    }
}

#[test]
fn saved_renamer_failure_keeps_the_original_location() {
    let err = parse(SOURCE, &|tokens, _| {
        Err(ParseError::new(tokens[2].span, "rename failed"))
    })
    .unwrap_err();
    assert!(err.message.contains("rename failed"), "{err}");
    assert_eq!(err.span.line, 2);
}

#[test]
fn range_upper_bound_is_a_variable_even_after_two_dots() {
    use laminar_core::dsl::{
        KernelBody,
        block_ir::{BlockExpr, BlockStmt},
    };

    let src = "
        uniform fn sweep(scope: u32) { lane_for j in tid_x()..scope {} }
        kernel k() { block { sweep(32u); } schedule { threads: 32; } }";
    let module = parse_module_unresolved(src, None).unwrap();
    let KernelBody::BlockKernel(block) = &module.kernels[0].body else {
        panic!("missing block kernel")
    };
    let [
        BlockStmt::Let { name, .. },
        BlockStmt::LaneFor {
            end: BlockExpr::Var(bound),
            ..
        },
    ] = block.body.as_slice()
    else {
        panic!("missing parameter binding or loop")
    };
    assert_eq!(name, bound);
    let actual = parse(src, &|_, _| {
        Ok(vec![edit(2, Local(2)), edit(9, Parameter(0))])
    })
    .unwrap();
    assert_eq!(actual, module);
}
