//! Type fragment results must drive the general parser and preserve semantic checks.
use std::{cell::RefCell, fs};

use laminar_core::{
    dsl::QuantEncoding,
    lang::{
        DimExpr, GraphTypeRef, LamModule, ParseError, Span, TensorType, TypeAliasDef,
        lexer::{Token, TokenKind, tokenize},
        parser::{
            Frontend, ParsedType, TypeParser, TypeRequest, parse_module_unresolved,
            parse_module_unresolved_with_frontend,
            parse_module_with_imports_unresolved_with_frontend,
        },
    },
};

fn frontend<'a>(parse: &'a TypeParser<'a>) -> Frontend<'a> {
    Frontend {
        types: Some(parse),
        ..Frontend::new(&tokenize)
    }
}

fn parse(src: &str, types: &TypeParser<'_>) -> Result<LamModule, ParseError> {
    parse_module_unresolved_with_frontend(src, None, frontend(types))
}

fn tensor() -> GraphTypeRef {
    GraphTypeRef::Tensor(TensorType::new(vec![DimExpr::Const(5)], QuantEncoding::F32))
}

fn alias(name: &str, target: GraphTypeRef, span: Span) -> ParsedType {
    ParsedType::Alias(
        TypeAliasDef {
            name: name.into(),
            params: vec![],
            role: None,
            target,
        },
        span,
    )
}

#[test]
fn graph_types_and_dimensions_come_from_callbacks() {
    let src = "type A; graph g(x: input) -> output {
        type B; let y: value = scale(x, n = count); return y;
    }";
    let reference = "type A = Tensor<[5], f32>; graph g(x: A) -> A {
        type B = Tensor<[5], f32>; let y: B = scale(x, n = 9); return y;
    }";
    let actual = parse(src, &|tokens, request| {
        assert_eq!(tokens.last().unwrap().kind, TokenKind::Eof);
        let (item, consumed) = match request {
            TypeRequest::Alias => {
                let TokenKind::Ident(name) = &tokens[1].kind else {
                    panic!()
                };
                (alias(name, tensor(), tokens[1].span), 3)
            }
            TypeRequest::Reference => {
                let name = if tokens[0].kind == TokenKind::Ident("value".into()) {
                    "B"
                } else {
                    "A"
                };
                (
                    ParsedType::Reference(GraphTypeRef::Alias {
                        name: name.into(),
                        args: vec![],
                    }),
                    1,
                )
            }
            TypeRequest::Dimension => (ParsedType::Dimension(DimExpr::Const(9)), 1),
            TypeRequest::Buffer => panic!("no kernel parameters"),
        };
        Ok((item, consumed))
    })
    .unwrap();
    assert_eq!(actual, parse_module_unresolved(reference, None).unwrap());
}

#[test]
fn alias_resolution_keeps_target_span_and_scope() {
    let src = "type A = Tensor<[1], f32>;";
    let target = Span { line: 1, col: 10 };
    for name in ["A", "Absent"] {
        let error = parse(src, &|tokens, request| {
            assert_eq!(request, TypeRequest::Alias);
            let value = GraphTypeRef::Alias {
                name: name.into(),
                args: vec![],
            };
            Ok((alias("A", value, target), tokens.len() - 1))
        })
        .unwrap_err();
        let expected = parse_module_unresolved(&format!("type A = {name};"), None).unwrap_err();
        assert_eq!(error, expected);
    }
}

#[test]
fn block_grids_and_specializations_share_type_parser() {
    use TypeRequest::{Buffer, Dimension};
    let source = r#"
kernel generic<comptime N: u32>(act x: kind, out y: kind) {
    block { y[0u] = x[0u]; }
    schedule { threads: 32; }
}
export generic<4> as "demo_{N}";
kernel direct(act x: kind, out y: kind) {
    grid (nx, ny, nz);
    block { y[0u] = x[0u]; }
    schedule { threads: 32; }
}
"#;
    let seen = RefCell::new(Vec::new());
    let module = parse(source, &|tokens, request| {
        assert_eq!(tokens.last().unwrap().kind, TokenKind::Eof);
        seen.borrow_mut().push(request);
        let ty = match request {
            TypeRequest::Buffer => ParsedType::Buffer(QuantEncoding::F32, None),
            TypeRequest::Dimension => ParsedType::Dimension(DimExpr::Const(1)),
            _ => panic!("unexpected request {request:?}"),
        };
        Ok((ty, 1))
    })
    .unwrap();
    assert_eq!(module.kernels.len(), 2);
    assert_eq!(
        seen.into_inner(),
        [
            Buffer, Buffer, Dimension, Dimension, Dimension, Buffer, Buffer
        ]
    );
    let err = parse(
        source.split("kernel direct").next().unwrap(),
        &|tokens, request| match request {
            TypeRequest::Buffer => Err(ParseError::new(tokens[0].span, "injected failure")),
            _ => panic!(),
        },
    )
    .unwrap_err();
    assert!(
        err.message.contains("in exported kernel") && err.message.contains("injected failure"),
        "{err}"
    );
}

#[test]
fn rewrite_and_imported_references_use_type_callback() {
    let src = "rewrite r(x: Tensor, w: weight Tensor) { f(x, w) => g(x, w); }";
    let expected =
        parse_module_unresolved(&src.replace("Tensor", "Tensor<[5], f32>"), None).unwrap();
    let parse_tensor = |_: &[Token], request: TypeRequest| {
        assert_eq!(request, TypeRequest::Reference);
        Ok((ParsedType::Reference(tensor()), 1))
    };
    assert_eq!(parse(src, &parse_tensor).unwrap(), expected);
    let root = std::env::temp_dir().join(format!("laminar_parser_types_{}", std::process::id()));
    fs::create_dir(&root).unwrap();
    let path = root.join("root.lam");
    fs::write(&path, "mod child;").unwrap();
    fs::write(root.join("child.lam"), src).unwrap();
    let result = parse_module_with_imports_unresolved_with_frontend(&path, frontend(&parse_tensor));
    fs::remove_dir_all(root).unwrap();
    assert_eq!(result.unwrap().rewrites, expected.rewrites);
}

#[test]
fn invalid_type_callback_results_stop_parsing() {
    let src = "type A = Tensor<[1], f32>;";
    for n in [0, tokenize(src).unwrap().len(), usize::MAX] {
        let err = parse(src, &|tokens, _| {
            Ok((alias("A", tensor(), tokens[0].span), n))
        })
        .unwrap_err();
        assert!(
            err.message.contains("invalid type parser token count"),
            "{err}"
        );
    }
    let err = parse(src, &|_, _| Ok((ParsedType::Reference(tensor()), 1))).unwrap_err();
    assert!(
        err.message.contains("unexpected type parser result"),
        "{err}"
    );
}
