//! Version 29 plans template substitutions and compile-time branch selection.
use std::cell::RefCell;

use laminar_core::lang::{
    ComptimeValue as V, LamModule, ParseError,
    lexer::{TokenKind as K, tokenize},
    parser::{
        BranchAction as A, ExpansionDecision as D, ExpansionRequest as R, ExpansionStep as S,
        Frontend, parse_module_unresolved, parse_module_unresolved_with_frontend,
    },
};
use laminar_runtime::host::WordExecutable;

#[cfg(feature = "keel")]
#[path = "parser_support/native.rs"]
mod native;
mod parser_support;
use parser_support::{PARSER, compile};

fn compare(parser: &WordExecutable, source: &str) -> (Result<LamModule, ParseError>, Vec<D>) {
    let file = Some("expansion.lam");
    let reference = parse_module_unresolved(source, file);
    let trace = RefCell::new(Vec::new());
    let actual = parse_module_unresolved_with_frontend(
        source,
        file,
        Frontend {
            expansion_planner: Some(&|request| {
                let decision = parser.plan_expansion(request)?;
                trace.borrow_mut().push(decision.clone());
                Ok(decision)
            }),
            ..Frontend::new(&tokenize)
        },
    );
    assert_eq!(actual, reference, "{source}");
    let trace = trace.into_inner();
    assert!(!trace.is_empty(), "no saved decisions for {source}");
    (actual, trace)
}

#[test]
fn expansion_keywords_can_also_be_bound_names() -> anyhow::Result<()> {
    let parser = compile(PARSER)?;
    let source = r#"kernel shadow<comptime ident: u32, comptime comptime: u32>(act x: f32, out y: f32, param n: u32) {
    map i in 0..n {
        let ident("v_{ident}") = x[i] + f32(comptime(ident + comptime));
        y[i] = ident("v_{ident}") + f32(ident) + f32(comptime);
    }
}
export shadow<1,2> as result;"#;
    let (result, trace) = compare(&parser, source);
    let module = result?;
    assert!(
        module.kernels[0]
            .to_lam()
            .contains("let v_1 = x[i] + f32(3)")
    );
    for kind in [K::Int(1), K::Int(2), K::Int(3), K::Ident("v_1".into())] {
        assert!(trace.contains(&D::Tokens(vec![kind])));
    }
    Ok(())
}

#[test]
fn emitted_tokens_keep_value_kind_and_unsigned_magnitude() -> anyhow::Result<()> {
    let parser = compile(PARSER)?;
    for n in [i64::MIN, i64::MIN + 1, -256, -1, 0, 1, 256, i64::MAX] {
        let mut expected = Vec::new();
        if n < 0 {
            expected.push(K::Minus);
        }
        expected.push(K::Int(n.unsigned_abs()));
        assert_eq!(
            parser.plan_expansion(R::Emit(&V::Int(n)))?,
            D::Tokens(expected),
            "{n}"
        );
    }
    for (value, token) in [
        (V::Bool(true), K::Ident("true".into())),
        (V::Bool(false), K::Ident("false".into())),
        (V::Str("π\0λ".into()), K::String("π\0λ".into())),
        (V::Dtype("bf16".into()), K::Ident("bf16".into())),
        (V::Codec("Packed".into()), K::Ident("Packed".into())),
        (V::FnRef("ep".into()), K::Ident("ep".into())),
        (V::Ident("_a9".into()), K::Ident("_a9".into())),
    ] {
        assert_eq!(
            parser.plan_expansion(R::Emit(&value))?,
            D::Tokens(vec![token])
        );
    }
    Ok(())
}

#[test]
fn optional_parameters_and_dead_branches_preserve_specializations() -> anyhow::Result<()> {
    let parser = compile(PARSER)?;
    let source = r#"#[doc("optional {Extra}")]
kernel optional<T: dtype, comptime Extra: bool, comptime Offset: i64, comptime Label: str>(
    act x: T, comptime if Extra { act bias: T, } out y: T
) {
    block {
        comment(Label);
        let i = tid_x();
        lane_if i < 32u {
            let mut v = x[i] + f32(Offset);
            comptime if Extra { v = v + bias[i]; }
            else comptime if true { v = v + 1.0; }
            else if 1 / 0 == 0 { v = f32(comptime(1 / 0)); }
            y[i] = v;
        }
    }
    schedule { threads: 32; }
}
export optional<f32, true, -3, "π"> as biased;
export optional<f32, false, 7, "λ"> as plain;"#;
    let (result, decisions) = compare(&parser, source);
    let module = result?;
    let biased = module.kernels[0].to_lam();
    let plain = module.kernels[1].to_lam();
    assert!(biased.contains("act bias: f32") && !plain.contains("act bias: f32"));
    assert_eq!(module.kernels[0].description, "optional true");
    assert_eq!(module.kernels[1].description, "optional false");
    assert!(decisions.contains(&D::Tokens(vec![K::Minus, K::Int(3)])));
    assert!(decisions.contains(&D::Tokens(vec![K::String("π".into())])));
    assert!(decisions.contains(&D::Branch(A::Skip)));
    assert!(decisions.contains(&D::Branch(A::Inline)));
    Ok(())
}

#[test]
fn target_predicates_defer_only_the_remaining_live_alternatives() -> anyhow::Result<()> {
    let parser = compile(PARSER)?;
    let source = r#"kernel choose<comptime K: u32>(act x: f32, out y: f32) {
    block {
        comptime if arch == "cuda_sm120a" { comment("cuda {K}"); }
        else if K == 0 { comment("zero"); }
        else comptime_if backend == "metal" { comment("metal"); }
        else { comment("other"); }
        let i = tid_x();
        lane_if i < 32u { y[i] = x[i]; }
    }
    schedule { threads: 32; }
}
export choose<0>;
export choose<3>;"#;
    let (result, decisions) = compare(&parser, source);
    let module = result?;
    let zero = module.kernels[0].to_lam();
    let three = module.kernels[1].to_lam();
    assert!(zero.contains("cuda 0") && zero.contains("zero"));
    assert!(!zero.contains("metal") && !zero.contains("other"));
    assert!(three.contains("cuda 3") && !three.contains("zero"));
    assert!(three.contains("metal") && three.contains("other"));
    for action in [A::Defer, A::ElseDefer, A::Else] {
        assert!(decisions.contains(&D::Branch(action)));
    }
    Ok(())
}

#[test]
fn codec_arguments_may_end_with_a_substitution() -> anyhow::Result<()> {
    let parser = compile(PARSER)?;
    // Each final argument is a slice without an EOF token. Its last closing
    // parenthesis belongs to the substitution and must be consumed exactly once.
    let source = r#"codec Packed {
    storage: f32,
    group_size: 4,
    companions: (weight scale: f32,),
    fn read(w: &global<f32>, scale: &global<f32>, i: u32) -> f32 {
        w[i] * scale[i]
    }
}
kernel unpack<W: Codec, comptime N: u32>(weight w: W, out y: f32) {
    block {
        let i = tid_x();
        lane_if i < N { y[i] = W::read(w, i + comptime(N - 32)) + f32(W::group_size); }
        lane_if i < N { y[i] = W::read(w, ident("i")); }
    }
    schedule { threads: N; }
}
export unpack<Packed, 32> as unpack32;"#;
    let (result, decisions) = compare(&parser, source);
    let module = result?;
    let kernel = module.kernels[0].to_lam();
    assert!(kernel.contains("weight w_scale: f32"));
    assert!(kernel.contains("f32(4u)"));
    assert!(
        decisions
            .iter()
            .any(|d| matches!(d, D::Steps(steps) if steps.contains(&S::Codec(Some(1)))))
    );
    let (error, _) = compare(&parser, &source.replace("W::read", "W::missing"));
    assert!(
        error
            .unwrap_err()
            .message
            .contains("has no method `missing`")
    );
    Ok(())
}

#[test]
fn diagnostics_keep_the_first_failure_and_its_span() -> anyhow::Result<()> {
    let parser = compile(PARSER)?;
    let template = r"kernel fail<comptime N: u32>() {
    block { REPLACE }
}
export fail<3>;";
    for (body, diagnostic) in [
        (r#"comptime(1 / 0); ident("bad name");"#, "division by zero"),
        (
            r#"ident("bad name"); comptime(1 / 0);"#,
            "invalid identifier",
        ),
        ("comptime if N {}", "expected comptime `bool`"),
        (
            "comptime if true {} else if ? {}",
            "expected comptime expression",
        ),
        ("comptime for j in true..N {}", "expected comptime integer"),
        (
            r#"comptime for j in 0..N { ident("wrong-{j}"); }"#,
            "wrong-0",
        ),
        ("comptime(1 2);", "expected `)`"),
        ("comptime if true 0;", "expected `{`"),
        ("comptime if true {} else ?", "expected `{`"),
    ] {
        let (result, _) = compare(&parser, &template.replace("REPLACE", body));
        let error = result.unwrap_err();
        assert_eq!(error.span.line, 2);
        assert!(error.message.contains(diagnostic), "{body} {error}");
    }
    Ok(())
}

const NESTED: &str = r#"kernel nested<comptime N: u32>(act x: f32, out y: f32) {
    block {
        let i = tid_x();
        lane_if i < 32u {
            let mut v = x[i];
            comptime for N in [1, 2] {
                comptime for j in 0..N { v = v + f32(comptime(N + j)); }
            }
            let ident("tmp_{N}") = v + f32(N);
            y[i] = ident("tmp_{N}");
        }
    }
    schedule { threads: 32; }
}
export nested<3> as plus9;
export nested<6> as plus12;"#;

#[test]
fn nested_loops_restore_the_shadowed_parameter_before_ident_expansion() -> anyhow::Result<()> {
    let parser = compile(PARSER)?;
    let (result, decisions) = compare(&parser, NESTED);
    let module = result?;
    for (i, name) in ["tmp_3", "tmp_6"].into_iter().enumerate() {
        assert!(module.kernels[i].to_lam().contains(name));
        assert!(decisions.contains(&D::Tokens(vec![K::Ident(name.into())])));
    }
    Ok(())
}

#[cfg(feature = "keel")]
#[test]
fn nested_loops_add_one_two_and_three_then_the_outer_parameter_on_keel() -> anyhow::Result<()> {
    native::check_exports(NESTED, &[("plus9", |x| x + 9.0), ("plus12", |x| x + 12.0)])
}
