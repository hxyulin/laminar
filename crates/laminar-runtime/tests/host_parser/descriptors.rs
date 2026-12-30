//! Check fragment extents and reject malformed saved descriptor replies.

use laminar_core::lang::parser::DescriptorRequest::{
    self, Attention, Contract, Scan, TiledGemm, Utility,
};

use super::{PARSER, compile, stub, tokenize};

#[test]
fn descriptor_and_tile_requests_stop_before_following_members() -> anyhow::Result<()> {
    let parser = compile(PARSER)?;
    for (request, src) in [
        (Contract, "dense_gemv(m=1,k=2,weight=BlockQuant<NVFP4,16>)"),
        (TiledGemm, "(tile=(1,2,3,),m=4)"),
        (Scan, "delta_rule(mode=batch_indirect(x))"),
        (Utility, "(op=argmax);"),
    ] {
        let tokens = tokenize(src)?;
        let reply = parser.parse_descriptor(&tokens, request)?;
        assert_eq!(reply.error, None);
        assert_eq!(reply.consumed, tokens.len() - 1);
        let extended = tokenize(&format!("{src} {{ epilogue {{ acc }} }} tune {{}}"))?;
        assert_eq!(parser.parse_descriptor(&extended, request)?, reply);
    }
    for src in [";", "{}", "{epilogue{ min(-acc, (a+b)*c); }}"] {
        let tokens = tokenize(src)?;
        let reply = parser.parse_tile(&tokens, "contract")?;
        assert_eq!(reply.error, None);
        assert_eq!(reply.consumed, tokens.len() - 1);
        let extended = tokenize(&format!("{src} tune {{}} }}"))?;
        assert_eq!(parser.parse_tile(&extended, "contract")?, reply);
    }
    Ok(())
}

#[test]
fn broken_descriptor_replies_are_terminal() -> anyhow::Result<()> {
    let cases: &[(DescriptorRequest, &str, &[u32])] = &[
        (Contract, "g()", &[14, 3, 0, 0, 1, 0, 2, 1, 8, 2]),
        (Contract, "g()", &[15, 3, 0, 0, 1, 0, 2, 1, 8]),
        (Contract, "g()", &[15, 3, 0, 0, 1, 0, 2, 1, 8, 3]),
        (Contract, "g()", &[15, 3, 0, 0, 2, 1, 8, 2]),
        (Attention, "();", &[15, 2, 0, 0, 2, 0, 8, 1]),
        (Utility, "();", &[15, 3, 0, 0, 2, 0, 8, 1, 9, u32::MAX]),
        (TiledGemm, "()", &[15, 2, 0, 0, 2, 0, 8, 1, 8, 1]),
        (Scan, "s()", &[15, 2, 3, 2, 1, 0, 2, 1]),
    ];
    for &(request, src, words) in cases {
        let err = stub(words)?
            .parse_descriptor(&tokenize(src)?, request)
            .unwrap_err();
        assert!(
            err.message.contains("invalid Laminar parser reply"),
            "{err:?}"
        );
    }
    Ok(())
}

#[test]
fn tile_postfix_operands_must_cover_their_source() -> anyhow::Result<()> {
    let cases: &[(&str, &[u32])] = &[
        (";", &[15, 1, 0, 0, 1, 1]),
        ("{}", &[15, 2, 0, 0, 2, 0, 22, u32::MAX]),
        (
            "{epilogue{a+b}}",
            &[
                15, 8, 0, 0, 2, 0, 3, 1, 4, 2, 7, 5, 7, 3, 9, 4, 21, 6, 22, 7,
            ],
        ),
        (
            "{epilogue{a+b}}",
            &[15, 8, 0, 0, 2, 0, 3, 1, 4, 2, 7, 3, 21, 6, 22, 7],
        ),
        (
            "{epilogue{a+b}}",
            &[15, 8, 0, 0, 2, 0, 3, 1, 4, 2, 7, 3, 9, 4, 21, 6, 22, 7],
        ),
        (
            "{epilogue{(a)}}",
            &[15, 8, 0, 0, 2, 0, 3, 1, 4, 2, 7, 4, 21, 6, 22, 7],
        ),
        (
            "{epilogue{min(a b)}}",
            &[
                15, 10, 0, 0, 2, 0, 3, 1, 4, 2, 7, 5, 7, 6, 20, 3, 21, 8, 22, 9,
            ],
        ),
        (
            "{epilogue{-a}}",
            &[15, 7, 0, 0, 2, 0, 3, 1, 4, 2, 7, 4, 21, 5, 22, 6],
        ),
    ];
    for &(src, words) in cases {
        let err = stub(words)?
            .parse_tile(&tokenize(src)?, "scan")
            .unwrap_err();
        assert!(
            err.message.contains("invalid Laminar parser reply"),
            "{src}: {err:?}"
        );
    }
    Ok(())
}
