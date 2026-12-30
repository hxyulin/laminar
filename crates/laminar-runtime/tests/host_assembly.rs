//! Version 30 finds template parts and resolves codec parameters and paths.
use std::cell::RefCell;

use laminar_core::lang::{
    LamModule, ParseError,
    lexer::{Token, TokenKind as K, tokenize},
    parser::{
        AssemblyDecision as D, AttributeAction, CodecMember, CodecPathForm as Form, Frontend,
        TemplateParams, parse_module_unresolved, parse_module_unresolved_with_frontend,
    },
};
use laminar_runtime::host::WordExecutable;

#[cfg(feature = "keel")]
#[path = "parser_support/native.rs"]
mod native;
mod parser_support;
use parser_support::{PARSER, compile};

fn compare(parser: &WordExecutable, source: &str) -> (Result<LamModule, ParseError>, Vec<D>) {
    let file = Some("assembly.lam");
    let reference = parse_module_unresolved(source, file);
    let trace = RefCell::new(Vec::new());
    let actual = parse_module_unresolved_with_frontend(
        source,
        file,
        Frontend {
            assembly_planner: Some(&|request| {
                let decision = parser.plan_assembly(request)?;
                trace.borrow_mut().push(decision.clone());
                Ok(decision)
            }),
            ..Frontend::new(&tokenize)
        },
    );
    assert_eq!(actual, reference, "{source}");
    (actual, trace.into_inner())
}

fn forms(trace: &[D]) -> Vec<&Form> {
    trace
        .iter()
        .filter_map(|decision| match decision {
            D::Paths(paths) => Some(paths.iter().map(|p| &p.form)),
            _ => None,
        })
        .flatten()
        .collect()
}

const CODECS: &str = r"codec Plain {
    storage: f32,
    fn read(w: &global<f32>, i: u32) -> f32 { w[i] }
}
codec Scaled {
    storage: f32,
    group_size: 4,
    elems_per_word: 2,
    companions: (weight scale: f32, meta bias: f32,),
    fn read(w: &global<f32>, scale: &global<f32>, bias: &global<f32>, i: u32) -> f32 {
        w[i] * scale[i] + bias[i]
    }
}
";

fn unpack(body: &str) -> String {
    format!(
        r"{CODECS}kernel unpack<W: Codec, comptime N: u32>(weight w: W, act x: f32, out y: f32) {{
    block {{
        let i = tid_x();
        lane_if i < N {{ y[i] = {body}; }}
    }}
    schedule {{ threads: N; }}
}}
export unpack<Plain, 32> as plain;
export unpack<Scaled, 32> as scaled;"
    )
}

#[test]
fn codec_parameters_add_companions_that_calls_pass_along() -> anyhow::Result<()> {
    let parser = compile(PARSER)?;
    let source = unpack("W::read(w, i) + x[i]");
    let (result, trace) = compare(&parser, &source);
    let module = result?;
    let [plain, scaled] = [0, 1].map(|i| module.kernels[i].to_lam());
    assert!(!plain.contains("w_scale"));
    assert!(scaled.contains("weight w_scale: f32") && scaled.contains("w_bias: f32"));
    let injected: Vec<_> = forms(&trace)
        .into_iter()
        .map(|form| matches!(form, Form::Call { companions, .. } if *companions))
        .collect();
    assert!(injected.contains(&true) && injected.contains(&false));

    // Explicit companions are never repeated.
    let explicit = unpack("Scaled::read(x, x, x, i)");
    let (result, trace) = compare(&parser, &explicit);
    result?;
    assert!(forms(&trace).iter().all(|form| matches!(
        form,
        Form::Call { companions: false, args, .. } if args.len() == 4
    )));
    Ok(())
}

#[test]
fn associated_constants_resolve_in_every_expression_language() -> anyhow::Result<()> {
    let parser = compile(PARSER)?;
    let body = "f32(W::group_size + W::elems_per_word + W::num_companions) \
                + f32(comptime(W::group_size * 2)) + W::storage(x[i])";
    let source = unpack(body).replace("W::storage(x[i])", "x[i]");
    let (result, trace) = compare(&parser, &source);
    result?;
    for member in [
        CodecMember::GroupSize,
        CodecMember::ElemsPerWord,
        CodecMember::NumCompanions,
    ] {
        assert!(trace.contains(&D::Member(Some(member))), "{member:?}");
    }
    for (body, diagnostic) in [
        ("f32(W::size)", "has no associated constant `size`"),
        (
            "f32(comptime(W::size))",
            "has no associated constant `size`",
        ),
        ("W::write(w, i)", "has no method `write`"),
        ("W::storage(w, i)", "has no method `storage`"),
        ("W::read(w, i", "unterminated"),
    ] {
        let (result, _) = compare(&parser, &unpack(body));
        let error = result.unwrap_err();
        assert!(error.message.contains(diagnostic), "{body} {error}");
    }
    Ok(())
}

#[test]
fn export_documentation_replaces_only_template_documentation() -> anyhow::Result<()> {
    let parser = compile(PARSER)?;
    let source = r#"#[doc("template {N}")]
#[op_doc("scale")]
kernel scale<comptime N: u32 = 1, K: dim = 8>(act x: f32, out y: f32) {
    block { let i = tid_x(); lane_if i < 32u { y[i] = x[i] * f32(N); } }
    schedule { threads: 32; }
}
export scale<2> as kept;
#[doc("export {N}")]
export scale<3> as replaced;"#;
    let (result, trace) = compare(&parser, source);
    let module = result?;
    assert_eq!(module.kernels[0].description, "template 2");
    assert_eq!(module.kernels[1].description, "export 3");
    let actions: Vec<Vec<_>> = trace
        .iter()
        .filter_map(|decision| match decision {
            D::Template(plan) => Some(plan.attributes.iter().map(|a| a.action).collect()),
            _ => None,
        })
        .collect();
    assert_eq!(
        actions,
        [
            [AttributeAction::Keep; 2],
            [AttributeAction::Drop, AttributeAction::Keep]
        ]
    );
    Ok(())
}

#[test]
fn comparisons_in_defaults_do_not_end_the_generic_header() -> anyhow::Result<()> {
    let parser = compile(PARSER)?;
    let source = r"kernel pick<comptime N: u32 = 4, comptime Big: bool = (N > 2)>(act x: f32, out y: f32) {
    block {
        let i = tid_x();
        lane_if i < 32u { comptime if Big { y[i] = x[i]; } else { y[i] = -x[i]; } }
    }
    schedule { threads: 32; }
}
export pick<1> as small;
export pick as big;";
    let (_, trace) = compare(&parser, source);
    assert!(trace.iter().any(|decision| matches!(
        decision,
        D::Template(plan) if matches!(plan.params, TemplateParams::List { .. })
    )));
    Ok(())
}

/// A small deterministic generator. Failures print the source.
struct Rng(u64);

impl Rng {
    fn below(&mut self, limit: usize) -> usize {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        usize::try_from(self.0 >> 33).unwrap() % limit
    }
}

fn text(kind: &K) -> &str {
    match kind {
        K::Ident(name) => name,
        K::LParen => "(",
        K::RParen => ")",
        K::LBracket => "[",
        K::RBracket => "]",
        K::LBrace => "{",
        K::RBrace => "}",
        K::Lt => "<",
        K::Gt => ">",
        K::Comma => ",",
        K::Colon => ":",
        K::Plus => "+",
        K::Int(_) => "2",
        other => panic!("unexpected {other:?}"),
    }
}

fn mutate(tokens: &[Token], rng: &mut Rng) -> String {
    const INSERT: [&str; 16] = [
        "(", ")", "[", "]", "{", "}", "<", ">", ",", ",", ":", ": :", "W", "w", "Scaled", "read",
    ];
    let mut words: Vec<&str> = tokens.iter().map(|t| text(&t.kind)).collect();
    for _ in 0..=rng.below(3) {
        let at = rng.below(words.len());
        match rng.below(3) {
            0 => drop(words.remove(at)),
            1 => words.insert(at, INSERT[rng.below(INSERT.len())]),
            _ => words[at] = INSERT[rng.below(INSERT.len())],
        }
        if words.is_empty() {
            break;
        }
    }
    words.join(" ")
}

#[test]
fn damaged_parameter_lists_and_calls_match_rust() -> anyhow::Result<()> {
    let parser = compile(PARSER)?;
    let list = "weight w: W, act x: f32, out y: f32, weight v: Scaled[2, 2], ";
    let calls =
        "W::read(w, 2) + Scaled::read(v, W::read(w, i)) + W::group_size + v[Scaled::read(v, 2)]";
    let [mut list, mut calls] = [tokenize(list)?, tokenize(calls)?];
    list.pop();
    calls.pop();
    let mut rng = Rng(0x9E37_79B9_7F4A_7C15);
    let (mut accepted, mut rejected) = (0, 0);
    for case in 0..3_000 {
        let intact = |tokens: &[Token]| {
            let words: Vec<_> = tokens.iter().map(|t| text(&t.kind)).collect();
            words.join(" ")
        };
        let (params, body) = if case % 2 == 0 {
            (mutate(&list, &mut rng), intact(&calls))
        } else {
            (intact(&list), mutate(&calls, &mut rng))
        };
        let source = format!(
            "{CODECS}kernel k<W: Codec, comptime N: u32>({params}) {{ block {{ let i = 2u; let z = {body}; }} schedule {{ threads: N; }} }}
export k<Scaled, 32>;
export k<Plain, 32>;"
        );
        match compare(&parser, &source).0 {
            Ok(_) => accepted += 1,
            Err(_) => rejected += 1,
        }
    }
    assert!(accepted > 20 && rejected > 20, "{accepted} {rejected}");
    Ok(())
}

#[cfg(feature = "keel")]
#[test]
fn codec_methods_and_constants_run_on_keel() -> anyhow::Result<()> {
    let source = r"codec Halved {
    storage: f32,
    group_size: 3,
    fn read(w: &global<f32>, i: u32) -> f32 { w[i] * 0.5 }
}
codec Same {
    storage: f32,
    fn read(w: &global<f32>, i: u32) -> f32 { w[i] }
}
kernel load<W: Codec>(act x: W, out y: f32) {
    block {
        let i = tid_x();
        lane_if i < 32u { y[i] = W::read(x, i) + f32(W::group_size); }
    }
    schedule { threads: 32; }
}
export load<Halved> as halved;
export load<Same> as same;";
    native::check_exports(
        source,
        &[("halved", |x| x * 0.5 + 3.0), ("same", |x| x + 1.0)],
    )
}
