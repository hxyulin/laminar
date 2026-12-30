//! Resolve saved view statements without invoking a second expression parser.
use std::cell::RefCell;

use laminar_core::lang::{
    LamModule, ParseError,
    lexer::{TokenKind as K, tokenize},
    parser::{
        BlockExprEvent as X, BlockExprSyntax, BlockViewEvent as E, BlockViewParser,
        BlockViewRequest as R, BlockViewSyntax, Frontend, parse_module_unresolved,
        parse_module_unresolved_with_frontend,
    },
};

fn kernel(body: &str) -> String {
    format!("kernel k(act x: f32, out y: f32) {{ block {{ {body} }} schedule {{ threads: 32; }} }}")
}

fn parse(src: &str, views: &BlockViewParser<'_>) -> Result<LamModule, ParseError> {
    parse_module_unresolved_with_frontend(
        src,
        None,
        Frontend {
            block_views: Some(views),
            block_exprs: Some(&|_| panic!("view operands already supplied")),
            ..Frontend::new(&tokenize)
        },
    )
}

fn reply(consumed: usize, events: &[(E, usize)]) -> BlockViewSyntax {
    BlockViewSyntax {
        consumed,
        events: events.to_vec(),
        error: None,
    }
}

fn number() -> E {
    E::Expr(BlockExprSyntax {
        consumed: 1,
        events: vec![(X::Begin, 0), (X::Number, 0), (X::End, 1)],
        error: None,
    })
}

const SHARED: &str = "shared a: SharedTile<f32, 2 * 4, 8, swizzle=none> align 16 offset 32;";

fn shared() -> BlockViewSyntax {
    reply(
        19,
        &[
            (E::Head, 0),
            (E::Ident, 2),
            (E::Constant, 4),
            (E::Constant, 8),
            (E::Option, 10),
            (E::Align, 14),
            (E::Constant, 15),
            (E::Offset, 16),
            (E::Constant, 17),
            (E::Semi, 18),
        ],
    )
}

fn view() -> BlockViewSyntax {
    reply(
        14,
        &[
            (E::Head, 0),
            (E::Ident, 3),
            (E::Ident, 5),
            (number(), 7),
            (E::Option, 9),
            (number(), 11),
            (E::Semi, 13),
        ],
    )
}

fn reverse_copy() -> BlockViewSyntax {
    reply(
        18,
        &[
            (E::Head, 0),
            (E::Subtile, 2),
            (number(), 6),
            (number(), 8),
            (E::Constant, 10),
            (E::Constant, 12),
            (E::Ident, 15),
            (E::Semi, 17),
        ],
    )
}

#[test]
fn scoped_views_do_not_escape_a_nested_body() {
    let src = kernel(&format!(
        "{SHARED}
         mma_tile<8, 8, 8>(x, x) fast {{
             let gy = TileView::from_global(y, 8, cols=8);
         }}
         copy_tile(gy.subtile(0, 0, 8, 8), a);"
    ));
    let actual = parse(&src, &|_, request| {
        Ok(match request {
            R::SharedTile => shared(),
            R::TileView => view(),
            R::CopyTile => reverse_copy(),
            _ => panic!("unexpected {request:?}"),
        })
    })
    .unwrap_err();
    assert!(actual.message.contains("undeclared `TileView` `gy`"));
    assert_eq!(actual, parse_module_unresolved(&src, None).unwrap_err());
}

#[test]
fn shorthand_uses_saved_postfix_grouping_and_bound_views() {
    let src = kernel(&format!(
        "{SHARED}
         let gx = TileView::from_global(x, 8, cols=8);
         let gy = TileView::from_global(y, 8, cols=8);
         copy_tile(a, gx.subtile(1+2*3, 0), stages=2);
         copy_tile(gy.subtile(0, 0, 8, 8), a);
         let mut acc: Frag<f32, 8, 8> = frag_zero();
         mma_accum(acc, a, a, b_transposed=false);
         frag_store(acc, gy.subtile(0, 0));"
    ));
    let calls = RefCell::new(Vec::new());
    let actual = parse(&src, &|tokens, request| {
        assert_eq!(tokens.last().unwrap().kind, K::Eof);
        calls.borrow_mut().push(request);
        Ok(match request {
            R::SharedTile => shared(),
            R::TileView => view(),
            R::FragZero => reply(4, &[(E::Head, 0), (E::Semi, 3)]),
            R::CopyTile if tokens[2].kind == K::Ident("a".into()) => {
                let offset = E::Expr(BlockExprSyntax {
                    consumed: 5,
                    events: vec![
                        (X::Begin, 0),
                        (X::Number, 0),
                        (X::Number, 2),
                        (X::Binary, 1),
                        (X::Number, 4),
                        (X::Binary, 3),
                        (X::End, 5),
                    ],
                    error: None,
                });
                reply(
                    22,
                    &[
                        (E::Head, 0),
                        (E::Ident, 2),
                        (E::Subtile, 4),
                        (offset, 8),
                        (number(), 14),
                        (E::Option, 17),
                        (E::Constant, 19),
                        (E::Semi, 21),
                    ],
                )
            }
            R::CopyTile => reverse_copy(),
            R::MmaAccum => reply(
                13,
                &[
                    (E::Head, 0),
                    (E::Ident, 2),
                    (E::Ident, 4),
                    (E::Ident, 6),
                    (E::Option, 8),
                    (E::Semi, 12),
                ],
            ),
            R::FragStore => reply(
                14,
                &[
                    (E::Head, 0),
                    (E::Ident, 2),
                    (E::Subtile, 4),
                    (number(), 8),
                    (number(), 10),
                    (E::Semi, 13),
                ],
            ),
        })
    })
    .unwrap();
    assert_eq!(
        calls.into_inner(),
        [
            R::SharedTile,
            R::TileView,
            R::TileView,
            R::CopyTile,
            R::CopyTile,
            R::FragZero,
            R::MmaAccum,
            R::FragStore
        ]
    );
    assert_eq!(
        actual,
        parse_module_unresolved(&src.replace("1+2*3", "(1+2)*3"), None).unwrap()
    );
    assert_ne!(actual, parse_module_unresolved(&src, None).unwrap());
}

#[test]
fn malformed_replies_cannot_skip_operands_or_cross_statement_boundaries() {
    for (body, valid) in [
        (SHARED, shared()),
        ("let gx = TileView::from_global(x, 8, cols=8);", view()),
    ] {
        let src = kernel(body);
        for i in 0..valid.events.len() {
            let mut missing = valid.clone();
            missing.events.remove(i);
            let mut extra = valid.clone();
            extra.events.insert(i, valid.events[i].clone());
            let mut shifted = valid.clone();
            shifted.events[i].1 += 1;
            let mut overflow = valid.clone();
            overflow.events[i].1 = usize::MAX;
            for bad in [missing, extra, shifted, overflow] {
                assert!(parse(&src, &|_, _| Ok(bad.clone())).is_err(), "{bad:?}");
            }
        }
        for consumed in [0, valid.consumed - 1, valid.consumed + 1, usize::MAX] {
            assert!(parse(&src, &|_, _| Ok(reply(consumed, &valid.events))).is_err());
        }
    }
}

#[test]
fn earlier_binding_errors_take_precedence_over_later_syntax_errors() {
    for (body, mut syntax) in [
        (
            "shared a: SharedTile<f32, 1/0, ?",
            reply(8, &[(E::Head, 0), (E::Ident, 2), (E::Constant, 4)]),
        ),
        (
            "let a = TileView::from_shared(x, ?",
            reply(7, &[(E::Head, 0), (E::Ident, 3), (E::Ident, 5)]),
        ),
        (
            "copy_tile(missing.subtile(?,",
            reply(6, &[(E::Head, 0), (E::Subtile, 2)]),
        ),
        (
            "mma_accum(missing, ?",
            reply(4, &[(E::Head, 0), (E::Ident, 2)]),
        ),
    ] {
        let src = kernel(body);
        syntax.error = Some(ParseError::new(
            tokenize(&src).unwrap()[0].span,
            "later syntax error",
        ));
        let actual = parse(&src, &|_, _| Ok(syntax.clone())).unwrap_err();
        assert_eq!(
            actual,
            parse_module_unresolved(&src, None).unwrap_err(),
            "{body}"
        );
    }
}

#[test]
fn constant_scans_do_not_hide_stray_tokens() {
    for body in [
        "shared a: SharedTile<f32, 2 * 4, 8, swizzle=none> align 16 junk;",
        "shared a: SharedTile<f32, 2 * 4, 8, swizzle=none> align 16 .;",
        "shared a: SharedTile<f32, 2 * 4, 8, swizzle=none> align 16 +;",
    ] {
        let mut bad = shared();
        bad.events.truncate(7);
        bad.events.push((E::Semi, 17));
        bad.consumed = 18;
        let src = kernel(body);
        let actual = parse(&src, &|_, _| Ok(bad.clone())).unwrap_err();
        assert_eq!(
            actual,
            parse_module_unresolved(&src, None).unwrap_err(),
            "{body}"
        );
    }
    let src = kernel("shared a: SharedTile<f32, 2 * 4, 8 swizzle=none>;");
    let mut bad = shared();
    bad.events.truncate(4);
    bad.consumed = 10;
    bad.error = Some(ParseError::new(
        tokenize(&src).unwrap()[0].span,
        "later error",
    ));
    let actual = parse(&src, &|_, _| Ok(bad.clone())).unwrap_err();
    assert_eq!(actual, parse_module_unresolved(&src, None).unwrap_err());
}
