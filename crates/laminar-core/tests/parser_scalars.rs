//! Force the scalar frontend to supply syntax the Rust parser cannot accept.
use std::{cell::RefCell, fs};

use laminar_core::lang::{
    LamModule, ParseError,
    lexer::{TokenKind as K, tokenize},
    parser::{
        Frontend, ScalarEvent as E, ScalarGrammar, ScalarRequest as R, ScalarSyntax,
        parse_module_unresolved, parse_module_unresolved_with_frontend,
        parse_module_with_imports_unresolved_with_frontend,
    },
};

fn frontend<'a>(parse: &'a ScalarGrammar<'a>) -> Frontend<'a> {
    Frontend {
        scalars: Some(parse),
        ..Frontend::new(&tokenize)
    }
}

fn parse(source: &str, grammar: &ScalarGrammar<'_>) -> Result<LamModule, ParseError> {
    parse_module_unresolved_with_frontend(source, None, frontend(grammar))
}

fn syntax(consumed: usize, events: &[(E, usize)]) -> ScalarSyntax {
    ScalarSyntax {
        consumed,
        events: events.to_vec(),
        error: None,
    }
}

#[test]
fn helpers_reenter_grammar_after_renaming_and_keep_preambles_in_scope() {
    let src = "fn pred(v: u32) -> u32 { v 1 + }
        fn emit(v: u32) { y[v] = v; return; }
        kernel k(out y: u32) {
            map i 4 { if pred(i) > 0 { emit(pred(i)); } else { y[i] = pred(i); } }
        }";
    let requests = RefCell::new(Vec::new());
    let actual = parse(src, &|tokens, request, registry| {
        requests.borrow_mut().push(request);
        assert_eq!(tokens.last().unwrap().kind, K::Eof);
        assert!(registry.lookup_fn("emit").is_some());
        Ok(match request {
            R::Map => syntax(
                34,
                &[
                    (E::Axis, 0),
                    (E::Int, 1),
                    (E::Bound, 1),
                    (E::Open, 2),
                    (E::If, 3),
                    (E::Call, 4),
                    (E::Variable, 6),
                    (E::EndCall, 7),
                    (E::Int, 9),
                    (E::Binary, 8),
                    (E::Open, 10),
                    (E::StatementCall, 11),
                    (E::Call, 13),
                    (E::Variable, 15),
                    (E::EndCall, 16),
                    (E::EndStatementCall, 17),
                    (E::Semi, 18),
                    (E::Close, 19),
                    (E::Else, 20),
                    (E::Open, 21),
                    (E::Store, 22),
                    (E::Variable, 24),
                    (E::Index1, 25),
                    (E::Call, 27),
                    (E::Variable, 29),
                    (E::EndCall, 30),
                    (E::Semi, 31),
                    (E::Close, 32),
                    (E::EndIf, 3),
                    (E::Close, 33),
                ],
            ),
            R::ValueBody => {
                assert!(matches!(&tokens[1].kind, K::Ident(name) if name.starts_with("__inl")));
                syntax(
                    5,
                    &[
                        (E::Open, 0),
                        (E::Tail, 1),
                        (E::Variable, 1),
                        (E::Int, 2),
                        (E::Binary, 3),
                        (E::Close, 4),
                    ],
                )
            }
            R::VoidBody => syntax(
                11,
                &[
                    (E::Open, 0),
                    (E::Store, 1),
                    (E::Variable, 3),
                    (E::Index1, 4),
                    (E::Variable, 6),
                    (E::Semi, 7),
                    (E::Return, 8),
                    (E::Semi, 9),
                    (E::Close, 10),
                ],
            ),
            R::ReduceRows => panic!(),
        })
    })
    .unwrap();
    let expected = src.replace("v 1 +", "v + 1").replace("i 4", "i in 0..4");
    assert_eq!(
        actual.kernels,
        parse_module_unresolved(&expected, None).unwrap().kernels
    );
    assert_eq!(
        requests.into_inner(),
        [
            R::Map,
            R::ValueBody,
            R::ValueBody,
            R::VoidBody,
            R::ValueBody
        ]
    );
}

#[test]
fn imported_export_uses_the_scalar_parser_for_grouped_reductions() {
    let src = "kernel k<T: dtype>(act x: T, out y: T) {
        reduce_rows g 4 r 8 c 16 { y[g,r] = sum(x[r,c]); }
    }
    export k<f32> as grouped;";
    let dir = std::env::temp_dir().join(format!("laminar_scalar_parser_{}", std::process::id()));
    fs::create_dir(&dir).unwrap();
    let root = dir.join("root.lam");
    fs::write(&root, "import \"child.lam\";").unwrap();
    fs::write(dir.join("child.lam"), src).unwrap();
    let result = parse_module_with_imports_unresolved_with_frontend(
        &root,
        frontend(&|_, request, _| {
            assert_eq!(request, R::ReduceRows);
            Ok(syntax(
                25,
                &[
                    (E::Axis, 0),
                    (E::Int, 1),
                    (E::Bound, 1),
                    (E::Axis, 2),
                    (E::Int, 3),
                    (E::Bound, 3),
                    (E::Axis, 4),
                    (E::Int, 5),
                    (E::Bound, 5),
                    (E::Open, 6),
                    (E::Store, 7),
                    (E::Variable, 9),
                    (E::Variable, 11),
                    (E::Index2, 12),
                    (E::Call, 14),
                    (E::Load, 16),
                    (E::Variable, 18),
                    (E::Variable, 20),
                    (E::Index2, 21),
                    (E::EndCall, 22),
                    (E::Semi, 23),
                    (E::Close, 24),
                ],
            ))
        }),
    );
    fs::remove_dir_all(dir).unwrap();
    let expected = src.replace("g 4 r 8 c 16", "g in 0..4, r in 0..8, c in 0..16");
    assert_eq!(
        result.unwrap().kernels,
        parse_module_unresolved(&expected, None).unwrap().kernels
    );
}

#[test]
fn terminal_errors_follow_completed_semantics() {
    for (src, tail, consumed) in [
        ("kernel k { map i in 0..4294967296 ? }", vec![], 6),
        (
            "kernel k { map i in 0..4 { let x = bad() ? } }",
            vec![(E::Open, 6), (E::Let, 8), (E::Call, 10), (E::EndCall, 12)],
            13,
        ),
        (
            "uniform fn f() {} kernel k { map i in 0..4 { f(? } }",
            vec![(E::Open, 6), (E::StatementCall, 7)],
            9,
        ),
    ] {
        let actual = parse(src, &|tokens, _, _| {
            let mut syntax = syntax(consumed, &[(E::Axis, 0), (E::Int, 5), (E::Bound, 5)]);
            syntax.events.extend_from_slice(&tail);
            syntax.error = Some(ParseError::new(tokens[consumed].span, "later syntax error"));
            Ok(syntax)
        });
        assert_eq!(
            actual.unwrap_err(),
            parse_module_unresolved(src, None).unwrap_err()
        );
    }
}

#[test]
fn unfinished_statement_call_does_not_expand_helper() {
    let src = "fn broken(v: u32) { ? } kernel k { map i 4 { broken() } }";
    let error = parse(src, &|tokens, request, _| {
        assert_eq!(request, R::Map);
        let mut syntax = syntax(
            6,
            &[
                (E::Axis, 0),
                (E::Int, 1),
                (E::Bound, 1),
                (E::Open, 2),
                (E::StatementCall, 3),
                (E::EndStatementCall, 5),
            ],
        );
        syntax.error = Some(ParseError::new(tokens[6].span, "missing semicolon"));
        Ok(syntax)
    })
    .unwrap_err();
    assert_eq!(error.message, "missing semicolon");
}

#[test]
fn invalid_callbacks_fail_without_fallback() {
    let src = "kernel k { map i in 0..4 {} }";
    let valid = [
        (E::Axis, 0),
        (E::Int, 5),
        (E::Bound, 5),
        (E::Open, 6),
        (E::Close, 7),
    ];
    for broken in [
        syntax(0, &valid),
        syntax(usize::MAX, &valid),
        syntax(9, &valid),
        syntax(8, &[]),
        syntax(8, &valid[1..]),
        syntax(8, &[(E::Axis, usize::MAX), (E::Close, 7)]),
        syntax(8, &[(E::Axis, 0), (E::Unary, 5), (E::Close, 7)]),
        syntax(8, &[(E::Axis, 0), (E::EndCall, 7), (E::Close, 7)]),
    ] {
        let error = parse(src, &|_, _, _| Ok(broken.clone())).unwrap_err();
        assert_eq!(error.message, "invalid scalar parser events");
    }
    let error = parse(src, &|tokens, _, _| {
        Err(ParseError::new(tokens[0].span, "pass failed"))
    })
    .unwrap_err();
    assert_eq!(error.message, "pass failed");
}

#[test]
fn inline_recursion_keeps_the_expansion_limit() {
    let src = "fn recur() -> u32 { recur() } kernel k { map i in 0..4 { let x = recur(); } }";
    let error = parse(src, &|_, request, _| {
        Ok(match request {
            R::Map => syntax(
                15,
                &[
                    (E::Axis, 0),
                    (E::Int, 5),
                    (E::Bound, 5),
                    (E::Open, 6),
                    (E::Let, 8),
                    (E::Call, 10),
                    (E::EndCall, 12),
                    (E::Semi, 13),
                    (E::Close, 14),
                ],
            ),
            R::ValueBody => syntax(
                5,
                &[
                    (E::Open, 0),
                    (E::Tail, 1),
                    (E::Call, 1),
                    (E::EndCall, 3),
                    (E::Close, 4),
                ],
            ),
            _ => panic!(),
        })
    })
    .unwrap_err();
    assert!(
        error.message.contains("inline expansion depth limit"),
        "{error}"
    );
    assert_eq!(error, parse_module_unresolved(src, None).unwrap_err());
}
