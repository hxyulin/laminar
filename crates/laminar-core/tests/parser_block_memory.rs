//! Exercise the typed reader independently of the saved grammar and runtime.
use std::cell::RefCell;

use laminar_core::lang::{
    LamModule, ParseError,
    lexer::{TokenKind as K, tokenize},
    parser::{
        BlockExprEvent as X, BlockExprSyntax, BlockMemoryEvent as E, BlockMemoryParser,
        BlockMemoryRequest as R, BlockMemorySyntax, Frontend, parse_module_unresolved,
        parse_module_unresolved_with_frontend,
    },
};

fn kernel(body: &str) -> String {
    format!("kernel k(act x: u32, out y: u32) {{ block {{ {body} }} schedule {{ threads: 32; }} }}")
}

fn parse(src: &str, memory: &BlockMemoryParser<'_>) -> Result<LamModule, ParseError> {
    parse_module_unresolved_with_frontend(
        src,
        None,
        Frontend {
            block_memory: Some(memory),
            ..Frontend::new(&tokenize)
        },
    )
}

fn reply(consumed: usize, events: &[(E, usize)]) -> BlockMemorySyntax {
    BlockMemorySyntax {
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

#[test]
fn typed_reader_handles_both_statement_regions_and_options() {
    let src = kernel(
        r#"
        shared tile: [u32; 32];
        let mut i = 0;
        i = 1;
        async_copy(tile[0], x[1], 4, align=static(4), label="copy");
        lane_if true {
            y[0] = 1;
            atomic_add(global, y[0], 2,) -> old;
            store<u32>(shared, tile, 1, 2, scope=single, align=unaligned);
            vec_store<u32x2>(y, 0, 2, label="write",);
        }
    "#,
    );
    let expected = parse_module_unresolved(&src, None).unwrap();
    let calls = RefCell::new(Vec::new());
    let actual = parse(&src, &|tokens, request| {
        calls.borrow_mut().push(request);
        assert_eq!(tokens.last().unwrap().kind, K::Eof);
        let mut events = vec![(E::Head, 0)];
        events.extend(match request {
            R::Assign => vec![(number(), 2)],
            R::IndexedStore => vec![(number(), 2), (number(), 5)],
            R::AtomicAdd => vec![
                (E::Space, 2),
                (E::Buffer, 4),
                (number(), 6),
                (number(), 9),
                (E::Dest, 13),
            ],
            R::Store => vec![
                (E::Type, 2),
                (E::Space, 5),
                (E::Buffer, 7),
                (number(), 9),
                (number(), 11),
                (E::Option, 13),
                (E::Option, 17),
            ],
            R::VecStore => vec![
                (E::Type, 2),
                (E::Buffer, 5),
                (number(), 7),
                (number(), 9),
                (E::Option, 11),
            ],
            R::AsyncCopy => vec![
                (E::Buffer, 2),
                (number(), 4),
                (E::Buffer, 7),
                (number(), 9),
                (E::Bytes, 12),
                (E::Option, 14),
                (E::Option, 21),
            ],
        });
        let semi = tokens.iter().position(|t| t.kind == K::Semi).unwrap();
        events.push((E::Semi, semi));
        Ok(reply(semi + 1, &events))
    })
    .unwrap();
    assert_eq!(actual, expected);
    assert_eq!(
        calls.into_inner(),
        [
            R::Assign,
            R::AsyncCopy,
            R::IndexedStore,
            R::AtomicAdd,
            R::Store,
            R::VecStore
        ]
    );
}

#[test]
fn embedded_postfix_order_controls_the_stored_value() {
    let src = kernel("y[0] = 1 + 2 * 3;");
    let memory = |_: &[_], request| {
        assert_eq!(request, R::IndexedStore);
        let value = E::Expr(BlockExprSyntax {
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
            11,
            &[(E::Head, 0), (number(), 2), (value, 5), (E::Semi, 10)],
        ))
    };
    let actual = parse_module_unresolved_with_frontend(
        &src,
        None,
        Frontend {
            block_memory: Some(&memory),
            block_exprs: Some(&|_| panic!("statement already supplied the operands")),
            ..Frontend::new(&tokenize)
        },
    )
    .unwrap();
    assert_eq!(
        actual,
        parse_module_unresolved(&kernel("y[0] = (1 + 2) * 3;"), None).unwrap()
    );
    assert_ne!(actual, parse_module_unresolved(&src, None).unwrap());
}

#[test]
fn earlier_semantic_errors_precede_later_grammar_diagnostics() {
    for (body, mut syntax) in [
        ("missing[0] =", reply(5, &[(E::Head, 0)])),
        (
            "atomic_add(local, y[",
            reply(6, &[(E::Head, 0), (E::Space, 2)]),
        ),
        ("store<unknown>(, ", reply(5, &[(E::Head, 0), (E::Type, 2)])),
        (
            "vec_store<u32x2>(missing, ",
            reply(7, &[(E::Head, 0), (E::Type, 2), (E::Buffer, 5)]),
        ),
        (
            "async_copy(tile[0], x[1], 4/0, ",
            reply(
                16,
                &[
                    (E::Head, 0),
                    (E::Buffer, 2),
                    (number(), 4),
                    (E::Buffer, 7),
                    (number(), 9),
                    (E::Bytes, 12),
                ],
            ),
        ),
        (
            "store<u32>(shared, y, 0, 1, scope=unknown, ",
            reply(
                17,
                &[
                    (E::Head, 0),
                    (E::Type, 2),
                    (E::Space, 5),
                    (E::Buffer, 7),
                    (number(), 9),
                    (number(), 11),
                    (E::Option, 13),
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
    let err = parse(&kernel("y[0] = 1;"), &|tokens, _| {
        let mut syntax = reply(6, &[(E::Head, 0), (number(), 2), (number(), 5)]);
        syntax.error = Some(ParseError::new(tokens[6].span, "deferred failure"));
        Ok(syntax)
    })
    .unwrap_err();
    assert_eq!(err.message, "deferred failure");
}

#[test]
fn malformed_replies_cannot_skip_or_repeat_operands() {
    let src = kernel("y[0] = 1;");
    let valid = reply(
        7,
        &[(E::Head, 0), (number(), 2), (number(), 5), (E::Semi, 6)],
    );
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
    for consumed in [0, 5, 6, 8, usize::MAX] {
        assert!(parse(&src, &|_, _| Ok(reply(consumed, &valid.events))).is_err());
    }
}
