//! Compare helper expansion and diagnostics across the saved and Rust frontends.
use std::cell::RefCell;

use laminar_core::lang::{
    LamModule, ParseError, format_lam_module,
    lexer::tokenize,
    parser::{
        Frontend,
        InlineBinding::{self, Alias, Temporary},
        InlineDecision::{self, Arity, Depth, Expand, Head, Reference, Uniform, Void},
        InlineRegion::{self, Block, Lane, Scalar},
        InlineUse::{self, Statement, StatementHead, Value},
        parse_module_unresolved, parse_module_unresolved_with_frontend,
    },
};
use laminar_runtime::host::WordExecutable;

mod parser_support;
use parser_support::{PARSER, compile};

type Call = (InlineRegion, InlineUse, usize, InlineDecision);

fn expand(region: InlineRegion, bindings: &[InlineBinding]) -> InlineDecision {
    Expand {
        region,
        bindings: bindings.to_vec(),
    }
}

fn compare(parser: &WordExecutable, source: &str) -> (Result<LamModule, ParseError>, Vec<Call>) {
    let file = Some("inline_plan.lam");
    let expected = parse_module_unresolved(source, file);
    let calls = RefCell::new(Vec::new());
    let actual = parse_module_unresolved_with_frontend(
        source,
        file,
        Frontend {
            inline_planner: Some(&|request| {
                let decision = parser.plan_inline(request)?;
                calls.borrow_mut().push((
                    request.caller,
                    request.usage,
                    request.depth,
                    decision.clone(),
                ));
                Ok(decision)
            }),
            inline_renamer: Some(&|tokens, params| parser.inline_renames(tokens, params)),
            scalars: Some(&|tokens, request, registry| {
                parser.parse_scalar(tokens, request, registry)
            }),
            block_helpers: Some(&|tokens, request| parser.parse_block_helpers(tokens, request)),
            block_exprs: Some(&|tokens| parser.parse_block_expr(tokens)),
            block_flow: Some(&|tokens, request| parser.parse_block_flow(tokens, request)),
            ..Frontend::new(&tokenize)
        },
    );
    assert_eq!(actual, expected, "{source}");
    (actual, calls.into_inner())
}

#[test]
fn scalar_operands_expand_between_statement_lookup_and_binding() -> anyhow::Result<()> {
    let parser = compile(PARSER)?;
    let source = r"
        fn add(dst: &mut f32, value: f32) { dst = dst + value; }
        fn twice(x: f32) -> f32 { x * 2.0 }
        kernel scalar(act x: f32, out y: f32, param n: u32) {
            map i in 0..n {
                let mut v = x[i];
                add(v, twice(v));
                y[i] = v;
            }
        }
    ";
    let (module, calls) = compare(&parser, source);
    module?;
    assert_eq!(
        calls,
        [
            (Scalar, StatementHead, 0, Head),
            (Scalar, Value, 0, expand(Scalar, &[Temporary])),
            (Scalar, Statement, 0, expand(Scalar, &[Alias, Temporary])),
        ]
    );
    Ok(())
}

const PROJECT: &str = r"
    uniform fn base(v: u32) -> u32 { v * 32u }
    fn update(dst: &mut f32, delta: f32) {
        dst = dst * 2.0;
        dst = dst + delta;
    }
    codec Ops {
        storage: u32, group_size: 4, elems_per_word: 2,
        fn save(dst: &mut global<f32>, i: u32, v: f32) {
            let mut t = v;
            update(t, t + 1.0);
            dst[i] = t;
        }
    }
    fn forward(i: u32, out_buf: &mut global<f32>, value: f32) {
        Ops::save(out_buf, i, value);
    }
    kernel project(act x: f32, out y: f32) {
        block {
            let j = base(bid_x()) + tid_x();
            lane_if j < 32u { forward(j, y, x[j]); }
        }
        schedule { threads: 32; }
    }
";

#[test]
fn block_and_lane_expansions_forward_buffer_and_scalar_aliases() -> anyhow::Result<()> {
    let parser = compile(PARSER)?;
    let (module, calls) = compare(&parser, PROJECT);
    module?;
    assert_eq!(
        calls,
        [
            (Block, Value, 0, expand(Block, &[Temporary])),
            (Lane, StatementHead, 0, Head),
            (
                Lane,
                Statement,
                0,
                expand(Lane, &[Temporary, Alias, Temporary])
            ),
            (Lane, StatementHead, 1, Head),
            (
                Lane,
                Statement,
                1,
                expand(Lane, &[Alias, Temporary, Temporary])
            ),
            (Lane, StatementHead, 2, Head),
            (Lane, Statement, 2, expand(Lane, &[Alias, Temporary])),
        ]
    );
    Ok(())
}

#[test]
fn constant_calls_fold_before_runtime_planning() -> anyhow::Result<()> {
    let parser = compile(PARSER)?;
    let source = r"
        comptime fn next(v: u32) -> u32 { v + 1u }
        kernel demo(out y: u32) {
            block {
                let constant = next(3u);
                let j = tid_x();
                let v = next(j);
                lane_if j < 32u { y[j] = v + constant; }
            }
            schedule { threads: 32; }
        }
    ";
    let (module, calls) = compare(&parser, source);
    assert!(format_lam_module(&module?).contains("let constant: u32 = 4u;"));
    assert_eq!(calls, [(Block, Value, 0, expand(Lane, &[Temporary]))]);
    Ok(())
}

#[test]
fn first_failed_obligation_preserves_the_call_location() -> anyhow::Result<()> {
    let parser = compile(PARSER)?;
    let defs = r"
        uniform fn barrier() {}
        fn edit(x: f32, a: &mut f32, b: &mut f32) {}
        fn recurse(x: f32) -> f32 { recurse(x) }
    ";
    for (caller, body) in [
        (Scalar, "map i in 0..32 { CALL }"),
        (
            Lane,
            "block { lane_if true { CALL } } schedule { threads: 32; }",
        ),
    ] {
        for (stmt, usage, issue) in [
            ("barrier(?);", StatementHead, Uniform),
            ("let z = barrier();", Value, Uniform),
            ("let z = edit();", Value, Void),
            ("edit(1.0, 2.0);", Statement, Arity),
            ("edit(1.0, 2.0, 3.0);", Statement, Reference(1)),
            ("edit(1.0, t, t + 2.0);", Statement, Reference(2)),
            ("let z = recurse(1.0);", Value, Depth),
        ] {
            let body = body.replace("CALL", &format!("let mut t = 0.0;\n{stmt}"));
            let source = format!("{defs} kernel k() {{ {body} }}");
            let (module, calls) = compare(&parser, &source);
            assert!(module.is_err(), "{source}");
            let depth = if issue == Depth { 16 } else { 0 };
            assert_eq!(calls.last(), Some(&(caller, usage, depth, issue)), "{stmt}");
        }
    }
    Ok(())
}

#[cfg(feature = "keel")]
#[test]
fn value_argument_is_captured_before_the_alias_is_mutated() -> anyhow::Result<()> {
    use laminar_keel::KeelJitRuntime;
    let parser = compile(PARSER)?;
    let (module, _) = compare(&parser, PROJECT);
    let module = module?;
    let input: Vec<_> = (-16i16..16)
        .flat_map(|i| f32::from(i).to_ne_bytes())
        .collect();
    let mut expected = vec![0x55; 16];
    // update(t, t + 1) doubles t, then adds the original t + 1.
    expected.extend((-16i16..16).flat_map(|i| (3.0 * f32::from(i) + 1.0).to_ne_bytes()));
    expected.extend([0x55; 16]);
    for optimize in [false, true] {
        let mut runtime = KeelJitRuntime::with_optimize(optimize)?;
        runtime.compile_and_load(&module.kernels[0])?;
        let mut x = input.clone();
        let mut output = vec![0x55; expected.len()];
        runtime.launch("project", &mut [&mut x, &mut output[16..]], &[], [1; 3])?;
        assert_eq!(output, expected, "optimize={optimize}");
        assert_eq!(x, input);
    }
    Ok(())
}
