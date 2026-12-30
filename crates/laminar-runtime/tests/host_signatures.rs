//! Exercise saved signature matching directly and during template expansion.
use std::cell::Cell;

use laminar_core::lang::{
    FnTypeSig,
    lexer::tokenize,
    parser::{
        Frontend, SignatureDecision as D, parse_module_unresolved,
        parse_module_unresolved_with_frontend,
    },
};

mod parser_support;
use parser_support::{PARSER, compile};

#[test]
fn builtins_require_exact_names_and_f32_operands_and_result() -> anyhow::Result<()> {
    let parser = compile(PARSER)?;
    for (arity, names) in [
        (
            1,
            "silu sigmoid gelu relu relu2 erf sign exp fast_exp2 log sqrt rsqrt abs tanh floor ceil round_even sin cos",
        ),
        (2, "min max pow"),
        (3, "clamp fma"),
    ] {
        for name in names.split_whitespace() {
            let mut sig = FnTypeSig {
                is_uniform: false,
                params: vec!["f32".into(); arity],
                ret: Some("f32".into()),
            };
            let check = |sig: &FnTypeSig| parser.check_signature(name, sig, None);
            assert_eq!(check(&sig)?, D::Match, "{name}");
            sig.params.push("f32".into());
            assert_eq!(check(&sig)?, D::Unknown, "{name}");
            sig.params.truncate(arity);
            sig.params[arity - 1] = "f16".into();
            assert_eq!(check(&sig)?, D::Unknown, "{name}");
            sig.params[arity - 1] = "f32".into();
            sig.ret = None;
            assert_eq!(check(&sig)?, D::Unknown, "{name}");
        }
    }
    Ok(())
}

#[test]
fn references_use_the_full_canonical_label() -> anyhow::Result<()> {
    let parser = compile(PARSER)?;
    let module = parse_module_unresolved(
        "uniform fn update(x: &mut f32, a: &mut shared<bf16>, t: &mut frag<f32, 16, 16>) {}",
        None,
    )?;
    let check = |sig: &FnTypeSig| parser.check_signature("update", sig, Some(&module.functions[0]));
    let mut sig = FnTypeSig {
        is_uniform: true,
        params: vec![
            "&mut f32".into(),
            "&mut shared<bf16>".into(),
            "&mut frag<f32, 16, 16>".into(),
        ],
        ret: None,
    };
    assert_eq!(check(&sig)?, D::Match);
    sig.params[2] = "&mut frag<f32, 16, 8>".into();
    assert_eq!(check(&sig)?, D::Parameter(2));
    sig.params[1] = "&shared<bf16>".into();
    assert_eq!(check(&sig)?, D::Parameter(1));
    sig.params[0] = "f32".into();
    assert_eq!(check(&sig)?, D::Parameter(0));
    Ok(())
}

#[test]
fn exports_preserve_definition_precedence_and_error_spans() -> anyhow::Result<()> {
    let parser = compile(PARSER)?;
    for (definition, name, decision) in [
        ("fn helper(x: f32) -> f32 { x }", "helper", D::Match),
        ("", "relu", D::Match),
        ("", "relu22", D::Unknown),
        ("uniform fn helper() {}", "helper", D::Uniform),
        ("fn helper(x: u32, y: f32) {}", "helper", D::Arity),
        ("fn relu(x: u32) {}", "relu", D::Parameter(0)),
        ("fn helper(x: f32) {}", "helper", D::Return),
    ] {
        let src = format!(
            "{definition}
             kernel apply<comptime Ep: fn(f32) -> f32>(act x: f32, out y: f32, param n: u32) {{
                 map i in 0..n {{ y[i] = Ep(x[i]); }}
             }}
             export apply<{name}> as exported;"
        );
        let file = Some("signature.lam");
        let seen = Cell::new(None);
        let actual = parse_module_unresolved_with_frontend(
            &src,
            file,
            Frontend {
                signature_checker: Some(&|candidate, sig, def| {
                    assert_eq!(candidate, name);
                    let result = parser.check_signature(candidate, sig, def)?;
                    seen.set(Some(result));
                    Ok(result)
                }),
                ..Frontend::new(&tokenize)
            },
        );
        assert_eq!(actual, parse_module_unresolved(&src, file), "{src}");
        assert_eq!(seen.get(), Some(decision), "{src}\n{actual:?}");
        assert_eq!(actual.is_ok(), decision == D::Match, "{src}\n{actual:?}");
    }
    Ok(())
}

#[test]
fn malformed_signatures_are_rejected_before_matching() -> anyhow::Result<()> {
    let parser = compile(PARSER)?;
    let valid = b"\xff\x4d\x02\0f\0f32\0f32\0\0\0\0";
    assert_eq!(parser.run(valid).unwrap(), [25, 1, 0]);
    for len in 2..valid.len() {
        assert!(parser.run(&valid[..len]).is_err(), "length {len}");
    }
    for (index, value) in [(2, 4), (3, 2), (4, 0)] {
        let mut bad = *valid;
        bad[index] = value;
        assert!(parser.run(&bad).is_err(), "{bad:?}");
    }
    let mut trailing = valid.to_vec();
    trailing.push(0);
    assert!(parser.run(&trailing).is_err());
    let mut sig = FnTypeSig {
        is_uniform: false,
        params: vec!["f32\0f32".into()],
        ret: Some("f32".into()),
    };
    assert!(parser.check_signature("max", &sig, None).is_err());
    sig.params[0] = "f32".into();
    let forged = compile(
        "fn main(src: u8[N]) -> Result<u32[_]> {
            let mut out = Vec::new();
            out.push(25)?;
            out.push(3)?;
            out.push(1)?;
            Ok(out)
        }",
    )?;
    let module = parse_module_unresolved("fn f(x: f32) -> f32 { x }", None)?;
    assert!(
        forged
            .check_signature("f", &sig, Some(&module.functions[0]))
            .is_err()
    );
    Ok(())
}
