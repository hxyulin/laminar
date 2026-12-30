//! Validate the wire format independently of end-to-end descriptor checking.

use super::{PARSER, compile, stub};
use laminar_core::{
    dsl::{
        ContractIssue as C, ContractLoad, ContractSpec, KernelBody, ScanField, ScanIssue as S,
        ScanKind, ScanSpec, TileMacroOp,
    },
    lang::parser::{SpecIssue, SpecRequest, parse_module_unresolved},
};

const SCAN: &str = "kernel s(act x: f32, act decay: f32, state h: f32, out y: f32,
    param n: i32, param c: i32) {
    scan linear_recurrence(channels = c, rows = n, input = x, decay = decay, state = h, output = y)
    { epilogue { fma(acc, c, load_scalar(x, elem)) } }
}";

/// The request for [`SCAN`]. Names 0 to 5 are reserved.
const SCAN_WORDS: &[u32] = &[
    12, 1, 0, 0, 4, 0, 1, 0, 1, 1, // header
    7, 8, 0, 9, 10, 11, 0, 0, 0, 0, 12, 0, 0, // fields
    6, 0, 6, 0, 0, 0, 8, 0, 0, 0, 9, 0, 0, 0, 10, 0, 0, 1, 11, 0, 0, 1, 7, 0, 0, // parameters
    6, 1, 0, 0, 5, 7, 0, 0, 4, 6, 0, 0, // epilogue
];

const CONTRACT: &str = "kernel c(act bias: f32, param s: i32) {
    contract tiled_gemm(m = 4, n = 8, k = 16, weight = f32, act = f32, out = f32)
    { epilogue { gated_add(load_scalar(bias, s), acc, 1.0) } }
}";

/// The request for [`CONTRACT`]. Its parameters are a, b, c, bias, s, M, N, K and `pdl_active`.
const CONTRACT_WORDS: &[u32] = &[
    15, 5, 1, 1, 1, // header
    4, 0, 8, 0, 16, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, // sizes
    9, 0, 6, 0, 0, 0, 7, 0, 0, 0, 8, 0, 0, 0, 9, 0, 0, 1, 10, 0, 0, // buffers and s
    1, 11, 0, 0, 1, 12, 0, 0, 1, 13, 0, 0, 1, 14, 0, 0, // sizes
    8, 6, 3, 0, 4, 9, 0, 0, 9, 10, 0, 0, 6, 1, 0, 0, // epilogue
];

fn scan() -> anyhow::Result<ScanSpec> {
    let module = parse_module_unresolved(SCAN, None)?;
    match &module.kernels[0].body {
        KernelBody::Scan(spec) => Ok(spec.clone()),
        body => anyhow::bail!("expected a scan, found {body:?}"),
    }
}

fn contract() -> anyhow::Result<ContractSpec> {
    let module = parse_module_unresolved(CONTRACT, None)?;
    match &module.kernels[0].body {
        KernelBody::Contract(spec) => Ok(spec.clone()),
        body => anyhow::bail!("expected a contraction, found {body:?}"),
    }
}

fn request(op: u8, words: &[u32]) -> Vec<u8> {
    let bytes = words.iter().flat_map(|word| word.to_le_bytes());
    [255, 86, op].into_iter().chain(bytes).collect()
}

/// Replace one word of a request.
fn with(op: u8, words: &[u32], at: usize, word: u32) -> Vec<u8> {
    let mut words = words.to_vec();
    words[at] = word;
    request(op, &words)
}

#[test]
fn malformed_requests_fail_in_the_parser() -> anyhow::Result<()> {
    let parser = compile(PARSER)?;
    let run = |input: &[u8]| parser.run(input).map_err(anyhow::Error::msg);
    for (op, words, epilogue) in [(1, SCAN_WORDS, 48), (2, CONTRACT_WORDS, 58)] {
        let good = request(op, words);
        assert_eq!(run(&good)?, [34, op.into(), 0, 0]);
        for len in 0..good.len() {
            // An epilogue may end after any step.
            let start = 3 + 4 * epilogue;
            let complete = len >= start && (len - start) % 16 == 0;
            assert_eq!(run(&good[..len]).is_ok(), complete, "{op} {len}");
        }
        for (at, word) in [
            // Too few names, and too many to allocate.
            (0, 5),
            (0, words[0] - 1),
            (0, u32::MAX),
            // Steps that are parameters or unknown.
            (epilogue, 0),
            (epilogue, 1),
            (epilogue, 12),
        ] {
            assert!(run(&with(op, words, at, word)).is_err(), "{op} {at} {word}");
        }
    }
    for (at, word) in [
        // Unknown kinds, modes and encodings.
        (1, 3),
        (2, 11),
        (8, 16),
        // Required and undeclared fields, then the parameter count and a step in its place.
        (10, 0),
        (11, 0),
        (12, 14),
        (23, u32::MAX),
        (23, 8),
        (24, 2),
    ] {
        let input = with(1, SCAN_WORDS, at, word);
        assert!(run(&input).is_err(), "{at} {word}");
    }
    for (at, word) in [
        (1, 7),
        (2, 16),
        (3, 16),
        (4, 16),
        (21, u32::MAX),
        (21, 10),
        (22, 2),
        // An unknown macro.
        (59, 13),
    ] {
        let input = with(2, CONTRACT_WORDS, at, word);
        assert!(run(&input).is_err(), "{at} {word}");
    }
    Ok(())
}

#[test]
fn malformed_replies_are_rejected() -> anyhow::Result<()> {
    let scan = scan()?;
    let contract = contract()?;
    let check = |reply: &[u32], op| {
        let request = if op == 1 {
            SpecRequest::Scan(&scan)
        } else {
            SpecRequest::Contract(&contract)
        };
        anyhow::Ok(stub(reply)?.check_spec(request))
    };
    let decay = S::KindRequires(ScanKind::LinearRecurrence, scan.mode, ScanField::Weight);
    for (code, site, issue) in [
        (2, 0, S::DuplicateBuffer("x".into())),
        (2, 5, S::DuplicateScalar("c".into())),
        (3, 1, S::Undeclared(ScanField::Channels, "c".into())),
        (6, 0, S::KernelSize(scan.kernel_size)),
        (8, 2, decay),
        (10, 0, S::EmptyBlock),
        (17, 2, S::UnknownBuffer("x".into())),
        (18, 1, S::UnknownScalar("c".into())),
        (19, 0, S::UnknownVariable("acc".into())),
    ] {
        let issue = Err(SpecIssue::Scan(issue));
        assert_eq!(check(&[34, 1, code, site], 1)??, issue, "{code} {site}");
    }
    for (code, site, issue) in [
        (1, 3, C::EmptyName),
        (2, 5, C::DuplicateParam("M".into())),
        (14, 0, C::Size(contract.geometry.clone())),
        (17, 1, C::UnknownBuffer(ContractLoad::Scalar, "bias".into())),
        (21, 0, C::MacroArity(TileMacroOp::GatedAdd, 3)),
        (23, 2, C::UnknownIndex("s".into())),
        (
            19,
            3,
            C::UnknownSymbol {
                name: "acc".into(),
                available: ["acc".into()].into(),
            },
        ),
    ] {
        let issue = Err(SpecIssue::Contract(issue));
        assert_eq!(check(&[34, 2, code, site], 2)??, issue, "{code} {site}");
    }
    assert_eq!(check(&[34, 1, 0, 0], 1)??, Ok(()));
    assert_eq!(check(&[34, 2, 0, 0], 2)??, Ok(()));
    for (op, replies) in [
        (
            1,
            &[
                &[34, 1, 0][..],
                &[34, 1, 0, 0, 0],
                &[33, 1, 0, 0],
                &[34, 2, 0, 0],
                // Success with a position, and issues that cannot occur at a site.
                &[34, 1, 0, 1],
                &[34, 1, 1, 0],
                &[34, 1, 2, 6],
                &[34, 1, 3, 2],
                &[34, 1, 3, 13],
                &[34, 1, 4, 1],
                &[34, 1, 8, 3],
                &[34, 1, 9, 13],
                &[34, 1, 11, 0],
                &[34, 1, 16, 0],
                &[34, 1, 17, 0],
                &[34, 1, 20, 1],
                &[34, 1, 25, 0],
                &[34, 1, 19, 3],
            ][..],
        ),
        (
            2,
            &[
                &[34, 1, 0, 0],
                &[34, 2, 1, 9],
                &[34, 2, 3, 0],
                &[34, 2, 14, 1],
                // The geometry has no padding.
                &[34, 2, 15, 0],
                &[34, 2, 16, 1],
                &[34, 2, 18, 3],
                &[34, 2, 22, 1],
                &[34, 2, 24, 2],
                &[34, 2, 25, 0],
            ],
        ),
    ] {
        for reply in replies {
            let decision = check(reply, op)?;
            assert!(decision.is_err(), "{reply:?} {decision:?}");
        }
    }
    Ok(())
}
