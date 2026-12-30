//! Declaration callbacks must drive kernel and graph parsing through nested inputs.
use std::fs;

use laminar_core::{
    dsl::{ArgRole, KernelArgSpec, KernelBody, MemLayout, QuantEncoding},
    lang::{
        DimParam, LamModule, ParseError,
        lexer::{Token, TokenKind, tokenize},
        parser::{
            DeclarationParser, DeclarationRequest, Frontend, KernelAttrs, KernelParameter,
            ParsedDeclaration, default_read_only, lam_scalar_to_c_type, parse_module_unresolved,
            parse_module_unresolved_with_frontend,
            parse_module_with_imports_unresolved_with_frontend,
        },
    },
};

fn frontend<'a>(parse: &'a DeclarationParser<'a>) -> Frontend<'a> {
    Frontend {
        declarations: Some(parse),
        ..Frontend::new(&tokenize)
    }
}

fn parse(src: &str, declarations: &DeclarationParser<'_>) -> Result<LamModule, ParseError> {
    parse_module_unresolved_with_frontend(src, None, frontend(declarations))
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

fn inject(tokens: &[Token], request: DeclarationRequest) -> (ParsedDeclaration, usize) {
    assert_eq!(tokens.last().unwrap().kind, TokenKind::Eof);
    match request {
        DeclarationRequest::Attributes => {
            assert_eq!(tokens[0].kind, TokenKind::Hash);
            (
                ParsedDeclaration::Attributes(KernelAttrs {
                    doc: Some("injected".into()),
                    ..KernelAttrs::default()
                }),
                4,
            )
        }
        DeclarationRequest::Dimensions => {
            assert_eq!(tokens[0].kind, TokenKind::Lt);
            (
                ParsedDeclaration::Dimensions(vec![DimParam {
                    name: "N".into(),
                    default: Some(32),
                }]),
                2,
            )
        }
        DeclarationRequest::Parameters => {
            assert_eq!(tokens[0].kind, TokenKind::LParen);
            let mut params = vec![
                buffer("x", ArgRole::ActivationIn),
                buffer("y", ArgRole::Output),
                KernelParameter::Scalar {
                    name: "count".into(),
                    ty: lam_scalar_to_c_type("u32").into(),
                },
            ];
            if tokens[1].kind == TokenKind::Ident("mixed".into()) {
                params.swap(1, 2);
            }
            (ParsedDeclaration::Parameters(params), 3)
        }
    }
}

#[test]
fn ordered_kernel_parameters_and_dimensions_drive_intrinsic_abi_and_grid() {
    let src = r#"#[x] kernel k<>(mixed) {
        grid (N, 1, 1);
        schedule { threads: 64, tile: (1, 1, 64), }
        intrinsic cpu { body "return;"; }
    }"#;
    for (order, parameters, expected_order) in [
        (
            "mixed",
            "act x: f32, param count: u32, out y: f32",
            vec![true, false, true],
        ),
        (
            "trailing",
            "act x: f32, out y: f32, param count: u32",
            vec![],
        ),
    ] {
        let module = parse(&src.replace("mixed", order), &|t, r| Ok(inject(t, r))).unwrap();
        let reference = src
            .replace("#[x]", r#"#[doc("injected")]"#)
            .replace("<>", "<N: dim = 32>")
            .replace("mixed", parameters);
        assert_eq!(
            module.kernels,
            parse_module_unresolved(&reference, None).unwrap().kernels
        );
        let KernelBody::Custom(op) = &module.kernels[0].body else {
            panic!()
        };
        assert_eq!(op.param_order, expected_order);
        assert_eq!(op.grid_expr, [32, 1, 1]);
    }
}

#[test]
fn imported_graph_uses_attributes_and_dimensions_only() {
    let src = "#[x] graph g<>(x: Tensor<[N], f32>) -> Tensor<[N], f32> { return x; }";
    let expected = src
        .replace("#[x]", r#"#[doc("injected")]"#)
        .replace("<>", "<N: dim = 32>");
    let root = std::env::temp_dir().join(format!("laminar_declarations_{}", std::process::id()));
    fs::create_dir(&root).unwrap();
    let path = root.join("root.lam");
    fs::write(&path, "mod child;").unwrap();
    fs::write(root.join("child.lam"), src).unwrap();
    let result = parse_module_with_imports_unresolved_with_frontend(
        &path,
        frontend(&|t, r| Ok(inject(t, r))),
    );
    fs::remove_dir_all(root).unwrap();
    assert_eq!(
        result.unwrap().graphs,
        parse_module_unresolved(&expected, None).unwrap().graphs
    );
}

#[test]
fn expanded_block_kernel_uses_injected_abi_and_propagates_errors() {
    let src = r#"
kernel generic<comptime N: u32>(mixed) {
    block { y[0u] = x[0u]; }
    schedule { threads: 32; }
}
export generic<4> as "demo_{N}";
"#;
    let expected = src.replace("mixed", "act x: f32, param count: u32, out y: f32");
    let module = parse(src, &|t, r| Ok(inject(t, r))).unwrap();
    assert_eq!(
        module.kernels,
        parse_module_unresolved(&expected, None).unwrap().kernels
    );
    let err = parse(src, &|tokens, request| {
        assert_eq!(request, DeclarationRequest::Parameters);
        Err(ParseError::new(tokens[0].span, "injected failure"))
    })
    .unwrap_err();
    assert!(
        err.message.contains("in exported kernel") && err.message.contains("injected failure"),
        "{err}"
    );
}

#[test]
fn invalid_result_variants_and_counts_stop_at_the_opening_token() {
    for (src, request) in [
        ("#[x] kernel k {}", DeclarationRequest::Attributes),
        ("kernel k<> {}", DeclarationRequest::Dimensions),
        ("kernel k(mixed) {}", DeclarationRequest::Parameters),
    ] {
        let tokens = tokenize(src).unwrap();
        let start = if request == DeclarationRequest::Attributes {
            0
        } else {
            2
        };
        for n in [0, tokens.len() - start, usize::MAX] {
            let err = parse(src, &|remaining, actual| {
                assert_eq!(request, actual);
                Ok((inject(remaining, actual).0, n))
            })
            .unwrap_err();
            assert_eq!(err.span, tokens[start].span);
            assert_eq!(err.message, "invalid declaration parser token count");
        }
        let err = parse(src, &|_, actual| {
            assert_eq!(request, actual);
            let wrong = if request == DeclarationRequest::Dimensions {
                ParsedDeclaration::Parameters(vec![])
            } else {
                ParsedDeclaration::Dimensions(vec![])
            };
            Ok((wrong, 1))
        })
        .unwrap_err();
        assert_eq!(err.span, tokens[start].span);
        assert_eq!(err.message, "unexpected declaration parser result");
    }
}
