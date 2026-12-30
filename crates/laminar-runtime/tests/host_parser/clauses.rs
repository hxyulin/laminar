//! Version 13 protocol boundaries independent of the reference parser.
use laminar_core::lang::parser::ClauseRequest::{self, Epilogue, Tune};

use super::{PARSER, compile, stub, tokenize};

#[test]
fn clause_consumption_stops_before_the_next_member() -> anyhow::Result<()> {
    let parser = compile(PARSER)?;
    for (request, source) in [
        (
            Epilogue,
            "{ clamp(max = 2, min = -0.5); quantize_out(BlockQuant<NVFP4>); }",
        ),
        (
            Tune,
            "{ n in [-2, 0, 2] default 0; where (n + 2) * 32 <= target.max_smem; }",
        ),
    ] {
        let tokens = tokenize(source)?;
        let extended = tokenize(&format!("{source} schedule {{}} }}"))?;
        let parsed = parser.parse_clause(&tokens, request)?;
        assert_eq!(parsed.1, tokens.len() - 1);
        assert_eq!(parser.parse_clause(&extended, request)?, parsed);
    }
    Ok(())
}

#[test]
fn malformed_clauses_are_terminal() -> anyhow::Result<()> {
    let cases: &[(ClauseRequest, &str, &[u32])] = &[
        (Tune, "{}", &[12, 2, 0, 0, 1, 0, 2, 1]),
        (Tune, "{}", &[13, 2, 0, 0, 1, 0, 2]),
        (Tune, "{}", &[13, 2, 0, 1, 1, 0, 2, 1]),
        (Tune, "{}", &[13, 3, 0, 0, 1, 0, 2, 1]),
        (Tune, "{}", &[13, 1, 9, 1, 1, 0]),
        (Tune, "{}", &[13, 2, 0, 0, 1, 0, 2, 1, 2, 1]),
        (Tune, "{n in [1];}", &[13, 8, 0, 0, 1, 0, 3, 1, 13, 6, 2, 7]),
        (
            Tune,
            "{n in [1];}",
            &[13, 8, 0, 0, 1, 0, 3, 1, 5, 4, 13, 6, 2, 7],
        ),
        (
            Tune,
            "{where x;}",
            &[13, 5, 0, 0, 1, 0, 7, 1, 9, u32::MAX, 13, 3, 2, 4],
        ),
        (
            Tune,
            "{where x;}",
            &[13, 5, 0, 0, 1, 0, 7, 1, 10, 2, 13, 3, 2, 4],
        ),
        (
            Tune,
            "{where target.tma;}",
            &[13, 7, 0, 0, 1, 0, 7, 1, 9, 2, 13, 5, 2, 6],
        ),
        (
            Tune,
            "{where 1 + 2;}",
            &[13, 7, 0, 0, 1, 0, 7, 1, 8, 2, 12, 3, 13, 5, 2, 6],
        ),
        (
            Tune,
            "{where (x + y) * z;}",
            &[
                13, 11, 0, 0, 1, 0, 7, 1, 9, 3, 9, 5, 9, 8, 12, 7, 12, 4, 13, 9, 2, 10,
            ],
        ),
        (Epilogue, "{}", &[13, 2, 0, 0, 1, 0]),
        (Epilogue, "{}", &[13, 1, 16, 1, 1, 0]),
        (Epilogue, "{}", &[13, 1, 8, 1, 1, 0]),
        (Epilogue, "{silu();}", &[13, 6, 0, 0, 1, 0, 2, 5]),
        (
            Epilogue,
            "{silu();}",
            &[13, 6, 0, 0, 1, 0, 3, 1, 7, 3, 2, 5],
        ),
        (
            Epilogue,
            "{clamp();}",
            &[13, 6, 0, 0, 1, 0, 3, 1, 7, 4, 2, 5],
        ),
        (
            Epilogue,
            "{quantize_out(f32);}",
            &[13, 7, 0, 0, 1, 0, 3, 1, 6, 3, 13, 3, 7, 5, 2, 6],
        ),
        (
            Epilogue,
            "{quantize_out(f32);}",
            &[13, 7, 0, 0, 1, 0, 3, 1, 6, 3, 13, 3, 138, 6, 7, 5, 2, 6],
        ),
    ];
    for &(request, source, reply) in cases {
        let error = stub(reply)?
            .parse_clause(&tokenize(source)?, request)
            .unwrap_err();
        assert!(
            error.message.starts_with("invalid Laminar parser reply"),
            "{source} {reply:?}: {error}"
        );
    }
    Ok(())
}
