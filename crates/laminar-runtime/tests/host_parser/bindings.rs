//! Check the block declaration protocol independently of statement dispatch.

use laminar_core::lang::parser::{
    BlockBindingEvent as E,
    BlockBindingRequest::{self, Let, Local, Shared},
    Frontend, parse_module_unresolved, parse_module_unresolved_with_frontend,
};

use super::{PARSER, compile, stub, tokenize};

#[test]
fn declarations_consume_only_the_requested_fragment() -> anyhow::Result<()> {
    let parser = compile(PARSER)?;
    let sum = "sum(1, 2) + ".repeat(70);
    for (request, src, terminal) in [
        (Let, "let mut x =", E::Eq),
        (Let, "let frag: f32x4 =", E::Eq),
        (Let, "let x: [f32; (16 + 1) * 8u] =", E::Eq),
        (
            Let,
            "let x: Frag<f16, f(1, 2), if 3 > 2 { 8 } else { 16 }> =",
            E::Eq,
        ),
        (Local, &format!("local a: [i32; {sum}1];"), E::Semi),
        (Shared, "shared tile: SharedTile", E::SharedTile),
        (
            Shared,
            "shared s: [f32; 8] offset (1 + 3) * 4 = [-1, 2.5,] align 8;",
            E::Semi,
        ),
    ] {
        let tokens = tokenize(src)?;
        let reply = parser.parse_block_binding(&tokens, request)?;
        assert_eq!(reply.error, None, "{src}");
        assert_eq!(reply.consumed, tokens.len() - 1, "{src}");
        assert_eq!(reply.events.last(), Some(&(terminal, reply.consumed - 1)));
        let longer = tokenize(&format!("{src} next(); sync(cta, shared); }}"))?;
        assert_eq!(
            parser.parse_block_binding(&longer, request)?,
            reply,
            "{src}"
        );
    }
    Ok(())
}

#[test]
fn binding_errors_respect_the_original_evaluation_order() -> anyhow::Result<()> {
    let parser = compile(PARSER)?;
    for stmt in [
        "let x: Frag<, 8, 8> = 0;",
        "let x: Frag<f32, 256, > = 0;",
        "let x: frag<f32, 2, 1 / 0, = 0;",
        "let a: [wrong; 1 / 0 = 0;",
        "local arr: [f32; 4u bad];",
        "shared q: [f32; 4] align 2 8 = [-,];",
        "shared q: [f32; 4] align 3 / 0 = [-,];",
        "shared q: [f32; 4] = [-1.0, -];",
        "shared q: [f32; 4] = [-1 3 5];",
        "shared q: [f32; 4] = [+,];",
        "shared q: [f32; 4] = [1, 2,",
        "shared q: [f32; 4]; shared q: [oops; 1] = [-];",
    ] {
        let src = format!("kernel test() {{ block {{ {stmt} }} }}");
        let expected = parse_module_unresolved(&src, None).unwrap_err();
        let actual = parse_module_unresolved_with_frontend(
            &src,
            None,
            Frontend {
                block_bindings: Some(&|tokens, request| {
                    parser.parse_block_binding(tokens, request)
                }),
                ..Frontend::new(&tokenize)
            },
        )
        .unwrap_err();
        assert_eq!(actual, expected, "{stmt}");
    }
    Ok(())
}

#[test]
fn malformed_binding_replies_are_terminal() -> anyhow::Result<()> {
    let cases: &[(BlockBindingRequest, &str, &[u32])] = &[
        (Let, "let x =", &[15, 3, 0, 0, 1, 0, 5, 1, 21, 2]),
        (Let, "let x =", &[16, 3, 0, 0, 1, 0, 5, 1, 21]),
        (Let, "let x =", &[16, 3, 0, 0, 1, 0, 5, 1, 21, 3]),
        (Let, "let x =", &[16, 3, 0, 0, 1, 0, 5, 1, 5, 1, 21, 2]),
        (Let, "let x =", &[16, 3, 0, 0, 1, 0, 21, 2]),
        (Let, "let x =", &[16, 3, 6, 0, 1, 0, 5, 1, 21, 2]),
        (
            Local,
            "local a: [f32; 8];",
            &[16, 9, 0, 0, 2, 0, 5, 1, 23, 3, 22, 8],
        ),
        (
            Shared,
            "shared a: SharedTile",
            &[16, 4, 0, 0, 3, 0, 5, 1, 23, u32::MAX],
        ),
        (
            Shared,
            "shared a: SharedTile",
            &[16, 4, 0, 0, 3, 0, 5, 1, 23, 3, 5, 1],
        ),
    ];
    for &(request, src, words) in cases {
        let error = stub(words)?
            .parse_block_binding(&tokenize(src)?, request)
            .unwrap_err();
        assert!(
            error.message.contains("invalid Laminar parser reply"),
            "{error:?}"
        );
    }
    Ok(())
}
