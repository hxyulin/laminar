//! Verify typed postfix resolution independently of the saved parser adapter.
use laminar_core::lang::{
    LamModule, ParseError,
    lexer::tokenize,
    parser::{
        Frontend, TileEvent as E, TileSyntax, parse_module_unresolved,
        parse_module_unresolved_with_frontend,
    },
};

fn parse(src: &str, reply: &TileSyntax) -> Result<LamModule, ParseError> {
    parse_module_unresolved_with_frontend(
        src,
        None,
        Frontend {
            tiles: Some(&|_, container| {
                assert_eq!(container, "contract");
                Ok(reply.clone())
            }),
            ..Frontend::new(&tokenize)
        },
    )
}

#[test]
fn nested_calls_preserve_argument_order_types_and_scope() {
    let src = r"
        kernel proj(param scale: f32) {
            contract dense_gemv(m=8, k=4, weight=f32) {
                epilogue {
                    fma(acc, load_scalar_or(buf,
                        select_idx(non_null(buf) && row < 8, row + 1, -group), scale),
                        round_to(BlockQuant<NVFP4>, -1.0));
                }
            }
            tune {}
        }
    ";
    let reply = TileSyntax {
        consumed: 47,
        events: vec![
            (E::Open, 0),
            (E::Epilogue, 1),
            (E::Body, 2),
            (E::Name, 5),
            (E::Buffer, 9),
            (E::Buffer, 15),
            (E::NonNull, 13),
            (E::IndexName, 18),
            (E::IndexInt, 20),
            (E::Compare, 19),
            (E::Logic, 17),
            (E::IndexName, 22),
            (E::IndexInt, 24),
            (E::IndexBinary, 23),
            (E::IndexName, 27),
            (E::IndexNeg, 26),
            (E::IndexCall, 11),
            (E::Name, 30),
            (E::Call, 7),
            (E::Encoding, 35),
            (E::Float, 41),
            (E::Unary, 40),
            (E::Call, 33),
            (E::Call, 3),
            (E::EndBody, 45),
            (E::Close, 46),
        ],
        error: None,
    };
    let expected = parse_module_unresolved(src, None).unwrap();
    assert_eq!(parse(src, &reply).unwrap(), expected);

    for (i, wrong) in [
        (0, (E::Open, usize::MAX)),
        (4, (E::Name, 9)),
        (6, (E::Call, 13)),
        (17, (E::IndexName, 30)),
        (23, (E::IndexCall, 3)),
    ] {
        let mut invalid = reply.clone();
        invalid.events[i] = wrong;
        assert!(parse(src, &invalid).is_err(), "{i}");
    }
    for i in 0..reply.events.len() {
        let mut invalid = reply.clone();
        invalid.events.remove(i);
        assert!(parse(src, &invalid).is_err(), "{i}");
    }
}

#[test]
fn earlier_literal_and_encoding_errors_win_over_later_syntax_errors() {
    for (expr, event, pos, consumed) in [
        ("2147483648 + ?", E::Int, 3, 5),
        ("float_idx(9223372036854775808 + ?)", E::IndexInt, 5, 7),
        ("round_to(BlockQuant<unknown, ?)", E::Encoding, 5, 9),
        ("round_to(, ?)", E::Encoding, 5, 5),
    ] {
        let src = format!(
            "kernel k() {{ contract dense_gemv(m=8,k=4,weight=f32) {{ epilogue {{ {expr} }} }} }}"
        );
        let expected = parse_module_unresolved(&src, None).unwrap_err();
        let reply = TileSyntax {
            consumed,
            events: vec![(E::Open, 0), (E::Epilogue, 1), (E::Body, 2), (event, pos)],
            error: Some(ParseError::new(expected.span, "later syntax error")),
        };
        assert_eq!(parse(&src, &reply).unwrap_err(), expected);
    }
}
