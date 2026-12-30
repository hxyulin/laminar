//! Validate the wire format independently of end-to-end descriptor checking.

use super::{PARSER, compile, stub};
use laminar_core::{
    dsl::{
        ContractIssue as C, ContractLoad, ContractSpec, CustomKernelOp, IntrinsicIssue, KernelBody,
        QuantEncoding, ScanField, ScanIssue as S, ScanKind, ScanSpec, TileMacroOp,
        TiledGemmIssue as T, TiledGemmSpec, UtilityIssue, UtilityOp, UtilitySpec,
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
    7, 8, 0, 9, 10, 11, 0, 0, 0, 0, 12, 0, 0, 0, 0, // fields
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

const GEMM: &str = "kernel g(act bias: f32) {
    tiled_gemm(m = 16, n = 32, k = 48, tile = (16, 32, 48), weight = f32, act = f32, out = f32)
    { epilogue { acc + load_scalar(bias, elem) } }
}";

/// The request for [`GEMM`]. Its parameters are a, b, c, bias, M, N, K and `pdl_active`.
const GEMM_WORDS: &[u32] = &[
    14, 16, 32, 48, 2, 1, 1, 1, 0, 0, 0, 0, 1, // header
    16, 0, 32, 0, 48, 0, // sizes
    8, 0, 6, 0, 0, 0, 7, 0, 0, 0, 8, 0, 0, 0, 9, 0, 0, // buffers
    1, 10, 0, 0, 1, 11, 0, 0, 1, 12, 0, 0, 1, 13, 0, 0, // sizes
    6, 1, 0, 0, 4, 9, 0, 0, // epilogue
];

/// A tiled matrix product, a utility and an intrinsic kernel.
fn kernels() -> anyhow::Result<(TiledGemmSpec, UtilitySpec, CustomKernelOp)> {
    let utility = body("kernel u { utility_desc(op = argmax, in_enc = f32, out_enc = u32); }")?;
    let intrinsic = body(
        "kernel i(act x: f32, param n: u32) {
            schedule { threads: 32 }
            grid (4, 1, 1);
            intrinsic cpu { body r#\";\"#; }
        }",
    )?;
    match (body(GEMM)?, utility, intrinsic) {
        (
            KernelBody::TiledGemmDesc(gemm),
            KernelBody::UtilityDesc(utility),
            KernelBody::Custom(intrinsic),
        ) => Ok((gemm, utility, intrinsic)),
        bodies => anyhow::bail!("unexpected bodies {bodies:?}"),
    }
}

/// The kernel body of a source with one kernel.
fn body(source: &str) -> anyhow::Result<KernelBody> {
    Ok(parse_module_unresolved(source, None)?.kernels[0]
        .body
        .clone())
}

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
    for (op, words, epilogue) in [
        (1, SCAN_WORDS, 50),
        (2, CONTRACT_WORDS, 58),
        (3, GEMM_WORDS, 52),
    ] {
        let good = request(op, words);
        assert_eq!(run(&good)?, [35, op.into(), 0, 0]);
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
        (25, u32::MAX),
        (25, 8),
        (26, 2),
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
    // Unknown encodings, flags that are not 0 or 1, and a wrong parameter count.
    for (at, word) in [(5, 16), (7, 16), (8, 2), (11, 2), (19, u32::MAX), (19, 7)] {
        let input = with(3, GEMM_WORDS, at, word);
        assert!(run(&input).is_err(), "{at} {word}");
    }
    // `argmax` from F32 to U32, and an intrinsic with one buffer and one scalar.
    assert_eq!(run(&request(4, &[1, 1, 13]))?, [35, 4, 0, 0]);
    let intrinsic = [1, 1, 1, 1, 4, 2, 1, 1, 3, 1];
    assert_eq!(run(&request(5, &intrinsic))?, [35, 5, 0, 0]);
    // An operation or a name length may exceed the request length.
    assert_eq!(run(&request(4, &[51, 2, 2]))?[..2], [35, 4]);
    assert_eq!(run(&with(5, &intrinsic, 0, 1000))?, [35, 5, 0, 0]);
    for (op, words) in [
        (4, &[][..]),
        (4, &[1, 1]),
        (4, &[1, 1, 13, 0]),
        (4, &[52, 1, 1]),
        (4, &[1, 16, 1]),
        (4, &[1, 1, 16]),
        (5, &[]),
        (5, &intrinsic[..6]),
        (5, &intrinsic[..9]),
        (5, &[1, 1, u32::MAX, 1, 4, 2, 1, 1, 3, 1]),
        (5, &[1, 1, 1, u32::MAX, 4, 2, 1, 1, 3, 1]),
        (9, &[1, 1, 13]),
    ] {
        assert!(run(&request(op, words)).is_err(), "{op} {words:?}");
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
        assert_eq!(check(&[35, 1, code, site], 1)??, issue, "{code} {site}");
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
        assert_eq!(check(&[35, 2, code, site], 2)??, issue, "{code} {site}");
    }
    assert_eq!(check(&[35, 1, 0, 0], 1)??, Ok(()));
    assert_eq!(check(&[35, 2, 0, 0], 2)??, Ok(()));
    for (op, replies) in [
        (
            1,
            &[
                &[35, 1, 0][..],
                &[35, 1, 0, 0, 0],
                &[33, 1, 0, 0],
                &[35, 2, 0, 0],
                // Success with a position, and issues that cannot occur at a site.
                &[35, 1, 0, 1],
                &[35, 1, 1, 0],
                &[35, 1, 2, 6],
                &[35, 1, 3, 2],
                &[35, 1, 3, 15],
                &[35, 1, 4, 1],
                &[35, 1, 8, 3],
                &[35, 1, 9, 15],
                &[35, 1, 11, 0],
                &[35, 1, 16, 0],
                &[35, 1, 17, 0],
                &[35, 1, 20, 1],
                &[35, 1, 25, 0],
                &[35, 1, 23, 1],
                &[35, 1, 19, 3],
            ][..],
        ),
        (
            2,
            &[
                &[35, 1, 0, 0],
                &[35, 2, 1, 9],
                &[35, 2, 3, 0],
                &[35, 2, 14, 1],
                // The geometry has no padding.
                &[35, 2, 15, 0],
                &[35, 2, 16, 1],
                &[35, 2, 18, 3],
                &[35, 2, 22, 1],
                &[35, 2, 24, 2],
                &[35, 2, 25, 0],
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

#[test]
fn replies_must_fit_gemm_utility_and_intrinsic_kernels() -> anyhow::Result<()> {
    let (gemm, utility, intrinsic) = kernels()?;
    let check = |reply: &[u32]| {
        let request = match reply[1] {
            3 => SpecRequest::TiledGemm(&gemm),
            4 => SpecRequest::Utility(&utility),
            _ => SpecRequest::Intrinsic(&intrinsic),
        };
        anyhow::Ok(stub(reply)?.check_spec(request))
    };
    for op in 3..=5 {
        assert_eq!(check(&[35, op, 0, 0])??, Ok(()));
        for reply in [
            [34, op, 0, 0],
            [35, op, 0, 1],
            [35, op, 1, 0],
            [35, op, 40, 0],
        ] {
            assert!(check(&reply)?.is_err(), "{reply:?}");
        }
    }
    let name = || intrinsic.op_name.clone();
    for (op, code, site, issue) in [
        (
            3,
            2,
            3,
            SpecIssue::TiledGemm(T::DuplicateBuffer("bias".into())),
        ),
        (
            3,
            2,
            4,
            SpecIssue::TiledGemm(T::DuplicateScalar("M".into())),
        ),
        (
            3,
            13,
            0,
            SpecIssue::TiledGemm(T::OutputEncoding(QuantEncoding::F32)),
        ),
        (
            3,
            19,
            0,
            SpecIssue::TiledGemm(T::UnknownVariable("acc".into())),
        ),
        (
            3,
            17,
            1,
            SpecIssue::TiledGemm(T::UnknownBuffer("bias".into())),
        ),
        (3, 25, 2, SpecIssue::TiledGemm(T::EmptySize("k"))),
        (3, 30, 1, SpecIssue::TiledGemm(T::TileSize("bn", 32))),
        (
            4,
            34,
            0,
            SpecIssue::Utility(UtilityIssue(UtilityOp::Argmax)),
        ),
        (
            5,
            36,
            0,
            SpecIssue::Intrinsic(IntrinsicIssue::EmptyGrid(name(), [4, 1, 1])),
        ),
        (
            5,
            39,
            0,
            SpecIssue::Intrinsic(IntrinsicIssue::EmptyScalar(name())),
        ),
    ] {
        assert_eq!(check(&[35, op, code, site])??, Err(issue), "{op} {code}");
    }
    for reply in [
        [35, 3, 2, 8],
        [35, 3, 17, 0],
        [35, 3, 18, 0],
        [35, 3, 19, 2],
        [35, 3, 25, 3],
        [35, 3, 26, 1],
        [35, 3, 30, 3],
        [35, 3, 34, 0],
        [35, 4, 34, 1],
        [35, 4, 11, 0],
        [35, 5, 34, 0],
        [35, 5, 36, 1],
    ] {
        assert!(check(&reply)?.is_err(), "{reply:?}");
    }
    Ok(())
}
