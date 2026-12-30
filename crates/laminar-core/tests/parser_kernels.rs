//! Concrete header and member callbacks own the ABI and the clause values.
use std::fs;

use laminar_core::{
    dsl::{ArgRole, InlineTarget, KernelArgSpec, KernelBody, MemLayout, QuantEncoding, SourceLoc},
    lang::{
        DimExpr, DimParam, LamModule, ParseError,
        lexer::{Token, TokenKind as K, tokenize},
        parser::{
            Frontend, KernelMember as Member, KernelParameter, KernelParser,
            KernelRequest as Request, ParsedKernel as Parsed, default_read_only,
            lam_scalar_to_c_type, parse_module_unresolved, parse_module_unresolved_with_frontend,
            parse_module_with_imports_unresolved_with_frontend,
        },
    },
};

fn frontend<'a>(parse: &'a KernelParser<'a>) -> Frontend<'a> {
    Frontend {
        kernels: Some(parse),
        declarations: Some(&|_, _| panic!("kernel header requested a declaration fragment")),
        types: Some(&|_, _| panic!("grid requested a dimension fragment")),
        ..Frontend::new(&tokenize)
    }
}

fn parse(src: &str, callback: &KernelParser<'_>) -> Result<LamModule, ParseError> {
    parse_module_unresolved_with_frontend(src, Some("kernel.lam"), frontend(callback))
}

fn buffer(name: &str, role: ArgRole) -> KernelParameter {
    KernelParameter::Buffer(KernelArgSpec {
        name: name.into(),
        role,
        encoding: QuantEncoding::F32,
        layout: MemLayout::RowMajor,
        read_only: default_read_only(role),
        shape: None,
    })
}

fn injected(tokens: &[Token], request: Request) -> Result<(Parsed, usize), ParseError> {
    assert_eq!(tokens.last().unwrap().kind, K::Eof);
    if request == Request::Header {
        let K::Ident(name) = &tokens[1].kind else {
            panic!()
        };
        let end = tokens.iter().position(|t| t.kind == K::LBrace).unwrap();
        return Ok((
            Parsed::Header {
                name: name.clone(),
                dimensions: vec![DimParam {
                    name: "N".into(),
                    default: Some(32),
                }],
                parameters: Some(vec![
                    buffer("x", ArgRole::ActivationIn),
                    KernelParameter::Scalar {
                        name: "n".into(),
                        ty: lam_scalar_to_c_type("u32").into(),
                    },
                    buffer("y", ArgRole::Output),
                ]),
            },
            end + 1,
        ));
    }

    if tokens[0].kind == K::RBrace {
        return Ok((Parsed::Member(Member::Close), 1));
    }
    let K::Ident(keyword) = &tokens[0].kind else {
        return Err(ParseError::new(tokens[0].span, "unexpected member"));
    };
    let (member, width) = match keyword.as_str() {
        "grid" => (
            Member::Grid([
                DimExpr::Sym("N".into()),
                DimExpr::Const(1),
                DimExpr::Const(1),
            ]),
            3,
        ),
        "smem" => (Member::Smem(256), 3),
        "uses" => (Member::Uses(vec!["a".into(), "b".into(), "a".into()]), 3),
        "intrinsic" => (
            Member::Intrinsic {
                key: "gpu".into(),
                target: InlineTarget::MetalMsl {
                    helper_code: "helper".into(),
                    body_code: "return;".into(),
                    source_loc: SourceLoc {
                        file: None,
                        helper_line: Some(5),
                        body_line: Some(6),
                    },
                },
            },
            5,
        ),
        other => (Member::structured(other).unwrap(), 1),
    };
    Ok((Parsed::Member(member), width))
}

#[test]
fn injected_kernel_drives_order_launch_and_target_locations() {
    let src = "kernel k<>(mixed) {
        uses ?; grid ?; smem ?;
        schedule { threads: 64, tile: (1, 1, 64), }
        intrinsic metal { ? }
    }";
    let module = parse(src, &injected).unwrap();
    let expected = r#"kernel k<N: dim = 32>(act x: f32, param n: u32, out y: f32) {
        uses a, b, a; grid (N, 1, 1); smem 256;
        schedule { threads: 64, tile: (1, 1, 64), }
        intrinsic metal(arch = "gpu") {
            helper "helper";
            body "return;";
        }
    }"#;
    let reference = parse_module_unresolved(expected, Some("kernel.lam")).unwrap();
    assert_eq!(module.kernels, reference.kernels);
    let KernelBody::Custom(op) = &module.kernels[0].body else {
        panic!()
    };
    assert_eq!(op.grid_expr, [32, 1, 1]);
    assert_eq!(op.param_order, [true, false, true]);
    assert_eq!(op.uses_preludes, ["a", "b"]);
    let InlineTarget::MetalMsl { source_loc, .. } = &op.targets["gpu"] else {
        panic!()
    };
    assert_eq!(source_loc.file.as_deref(), Some("kernel.lam"));
    assert_eq!(source_loc.helper_line, Some(5));
    assert_eq!(source_loc.body_line, Some(6));
}

#[test]
fn imported_template_uses_callback_for_expanded_kernel() {
    let src = "kernel k<T: dtype>(mixed) { map i in 0..n { y[i] = x[i]; } }
        export k<f32> as identity;";
    let dir = std::env::temp_dir().join(format!("laminar_kernel_parser_{}", std::process::id()));
    fs::create_dir(&dir).unwrap();
    let root = dir.join("root.lam");
    fs::write(&root, "mod child;").unwrap();
    fs::write(dir.join("child.lam"), src).unwrap();
    let result = parse_module_with_imports_unresolved_with_frontend(&root, frontend(&injected));
    fs::remove_dir_all(dir).unwrap();

    let expected = src.replace("mixed", "act x: T, param n: u32, out y: T");
    let reference = parse_module_unresolved(&expected, None).unwrap();
    assert_eq!(result.unwrap().kernels, reference.kernels);
    let err = parse(src, &|tokens, request| {
        if request == Request::Member {
            return Err(ParseError::new(tokens[0].span, "member rejected"));
        }
        injected(tokens, request)
    })
    .unwrap_err();
    assert_eq!(
        err.message,
        "in exported kernel `identity`: member rejected"
    );
}

#[test]
fn member_boundaries_and_request_kinds_are_checked() {
    let src = "kernel k { smem 4; smem 8; } kernel next { }";
    let header = Parsed::Header {
        name: "k".into(),
        dimensions: Vec::new(),
        parameters: None,
    };
    for (request, value, width) in [
        (Request::Header, header.clone(), 0),
        (Request::Header, header.clone(), 2),
        (Request::Header, header.clone(), 13),
        (Request::Header, Parsed::Member(Member::Close), 3),
        (Request::Member, header, 1),
        (Request::Member, Parsed::Member(Member::Smem(0)), 2),
        (Request::Member, Parsed::Member(Member::Smem(0)), 6),
        (Request::Member, Parsed::Member(Member::Smem(0)), usize::MAX),
        (Request::Member, Parsed::Member(Member::Close), 1),
        (Request::Member, Parsed::Member(Member::Map), 1),
        (Request::Member, Parsed::Member(Member::Uses(vec![])), 3),
    ] {
        let err = parse(src, &|tokens, mode| {
            if mode == request {
                return Ok((value.clone(), width));
            }
            injected(tokens, mode)
        })
        .unwrap_err();
        assert!(
            err.message.starts_with("invalid kernel ")
                || err.message.starts_with("unexpected kernel "),
            "{err}"
        );
    }
}

#[test]
fn earlier_semantic_errors_win_over_later_syntax_errors() {
    for (injected_text, original) in [
        ("smem ?; smem ?;", "smem 1; smem 2;"),
        ("grid ?;\ngrid ?;", "grid (1,1,1);\ngrid (1,1,1);"),
        (
            "intrinsic metal { ? }\nintrinsic metal { ? }",
            "intrinsic metal(arch = \"gpu\") { body \"a\"; }\nintrinsic metal(arch = \"gpu\") { body \"b\"; }",
        ),
    ] {
        let input = format!("kernel k {{\n{injected_text}\n? }}");
        let source = format!("kernel k {{\n{original}\n? }}");
        let err = parse(&input, &injected).unwrap_err();
        assert_eq!(err, parse_module_unresolved(&source, None).unwrap_err());
    }
}
