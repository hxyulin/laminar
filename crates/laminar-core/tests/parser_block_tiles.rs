//! Exercise tile resolution independently of the saved grammar and runtime.
use std::cell::RefCell;

use laminar_core::lang::{
    LamModule, ParseError,
    lexer::{TokenKind as K, tokenize},
    parser::{
        BlockExprEvent as X, BlockExprSyntax, BlockTileEvent as E, BlockTileParser,
        BlockTileRequest as R, BlockTileSyntax, Frontend, parse_module_unresolved,
        parse_module_unresolved_with_frontend,
    },
};

fn kernel(body: &str) -> String {
    format!("kernel k(act x: f32, out y: f32) {{ block {{ {body} }} schedule {{ threads: 32; }} }}")
}

fn parse(src: &str, tiles: &BlockTileParser<'_>) -> Result<LamModule, ParseError> {
    parse_module_unresolved_with_frontend(
        src,
        None,
        Frontend {
            block_tiles: Some(tiles),
            block_exprs: Some(&|_| panic!("tile operands already supplied")),
            ..Frontend::new(&tokenize)
        },
    )
}

fn reply(consumed: usize, events: &[(E, usize)]) -> BlockTileSyntax {
    BlockTileSyntax {
        consumed,
        events: events.to_vec(),
        error: None,
    }
}

fn literal(kind: X) -> E {
    E::Expr(BlockExprSyntax {
        consumed: 1,
        events: vec![(X::Begin, 0), (kind, 0), (X::End, 1)],
        error: None,
    })
}

fn zero() -> BlockTileSyntax {
    reply(
        12,
        &[
            (E::Head, 0),
            (E::Ident, 1),
            (E::Ident, 5),
            (E::Constant, 7),
            (E::Constant, 9),
            (E::Semi, 11),
        ],
    )
}

#[test]
fn scoped_clauses_resume_only_after_the_body() {
    let src = kernel(
        r#"
        mma_tile<8, 8, 8>(x, x) fast {
            frag_zero acc: frag<f32, 8, 8>;
        } guard true else {
            frag_zero acc: frag<f32, 8, 8>;
        } dynamic label "result";
    "#,
    );
    let expected = parse_module_unresolved(&src, None).unwrap();
    let calls = RefCell::new(Vec::new());
    let actual = parse(&src, &|tokens, request| {
        calls.borrow_mut().push(request);
        assert_eq!(tokens.last().unwrap().kind, K::Eof);
        Ok(match request {
            R::MmaTile => reply(
                15,
                &[
                    (E::Head, 0),
                    (E::Constant, 2),
                    (E::Constant, 4),
                    (E::Constant, 6),
                    (E::Ident, 9),
                    (E::Ident, 11),
                    (E::Fast, 13),
                    (E::Open, 14),
                ],
            ),
            R::FragZero => zero(),
            R::MmaClause if tokens[0].kind == K::Ident("guard".into()) => {
                reply(4, &[(E::Guard, 0), (literal(X::Bool), 1), (E::Open, 3)])
            }
            R::MmaClause => reply(4, &[(E::Dynamic, 0), (E::Label, 1), (E::Semi, 3)]),
            _ => panic!("unexpected {request:?}"),
        })
    })
    .unwrap();
    assert_eq!(actual, expected);
    assert_eq!(
        calls.into_inner(),
        [
            R::MmaTile,
            R::FragZero,
            R::MmaClause,
            R::FragZero,
            R::MmaClause
        ]
    );
}

#[test]
fn fragment_limit_uses_embedded_postfix_order() {
    let src = kernel("frag_store<f32, 8, 8>(acc, global, y, 0, 8, row_limit=1+2*3);");
    let actual = parse(&src, &|_, request| {
        assert_eq!(request, R::FragStore);
        let limit = E::Expr(BlockExprSyntax {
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
        Ok(reply(
            28,
            &[
                (E::Head, 0),
                (E::Ident, 2),
                (E::Constant, 4),
                (E::Constant, 6),
                (E::Ident, 9),
                (E::Ident, 11),
                (E::Ident, 13),
                (literal(X::Number), 15),
                (literal(X::Number), 17),
                (E::Option, 19),
                (limit, 21),
                (E::Semi, 27),
            ],
        ))
    })
    .unwrap();
    assert_eq!(
        actual,
        parse_module_unresolved(&src.replace("1+2*3", "(1+2)*3"), None).unwrap()
    );
    assert_ne!(actual, parse_module_unresolved(&src, None).unwrap());
}

#[test]
fn malformed_tile_replies_cannot_skip_or_repeat_operands() {
    let src = kernel("frag_zero acc: frag<f32, 8, 8>;");
    let valid = zero();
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
    for consumed in [0, 11, 13, usize::MAX] {
        assert!(parse(&src, &|_, _| Ok(reply(consumed, &valid.events))).is_err());
    }
}

#[test]
fn earlier_operand_errors_precede_later_syntax_errors() {
    for (body, mut syntax) in [
        (
            "frag_zero acc: frag<unknown,",
            reply(7, &[(E::Head, 0), (E::Ident, 1), (E::Ident, 5)]),
        ),
        (
            "mma_accum<256,",
            reply(4, &[(E::Head, 0), (E::Constant, 2)]),
        ),
        (
            "mma_tile<8, 8, 8>(missing,",
            reply(
                11,
                &[
                    (E::Head, 0),
                    (E::Constant, 2),
                    (E::Constant, 4),
                    (E::Constant, 6),
                    (E::Ident, 9),
                ],
            ),
        ),
        (
            "copy_tile<f32, 8, 8>(unknown,",
            reply(
                11,
                &[
                    (E::Head, 0),
                    (E::Ident, 2),
                    (E::Constant, 4),
                    (E::Constant, 6),
                    (E::Ident, 9),
                ],
            ),
        ),
    ] {
        let src = kernel(body);
        syntax.error = Some(ParseError::new(
            tokenize(&src).unwrap()[0].span,
            "later error",
        ));
        let expected = parse_module_unresolved(&src, None).unwrap_err();
        let actual = parse(&src, &|_, _| Ok(syntax.clone())).unwrap_err();
        assert_eq!(actual, expected, "{body}");
    }
}
