//! Version 11 wire format tests for headers and body members.
use super::{PARSER, compile, stub, tokenize};

#[test]
fn kernel_fragment_extents_and_rebased_indices() -> anyhow::Result<()> {
    use laminar_core::lang::{
        DimExpr,
        parser::{
            KernelMember,
            KernelRequest::{Header, Member},
            ParsedKernel,
        },
    };
    let parser = compile(PARSER)?;
    let header = "kernel k<N: dim = 4, M: dim = 1>(act x: f32[N], param n: u32, out y: f32[M]) {";
    let grid = "grid (ceil_div((N + 1) * 2, 4), M, 1,);";
    let tokens = tokenize(&format!("{header} {grid} uses p, q; smem 64; map i }} }}"))?;
    let (head, start) = parser.parse_kernel(&tokens, Header)?;
    assert_eq!(start, tokenize(header)?.len() - 1);
    let ParsedKernel::Header {
        name,
        dimensions,
        parameters,
    } = head
    else {
        panic!("missing header")
    };
    assert_eq!(name, "k");
    assert_eq!(dimensions.len(), 2);
    assert_eq!(parameters.unwrap().len(), 3);
    let (launch, size) = parser.parse_kernel(&tokens[start..], Member)?;
    assert_eq!(size, tokenize(grid)?.len() - 1);
    let ParsedKernel::Member(KernelMember::Grid([x, y, z])) = launch else {
        panic!("missing grid")
    };
    assert!(matches!(x, DimExpr::CeilDiv(..)));
    assert_eq!(y, DimExpr::Sym("M".into()));
    assert_eq!(z, DimExpr::Const(1));
    let mut i = start + size;
    for (value, count) in [
        (KernelMember::Uses(vec!["p".into(), "q".into()]), 5),
        (KernelMember::Smem(64), 3),
        (KernelMember::Map, 1),
    ] {
        assert_eq!(
            parser.parse_kernel(&tokens[i..], Member)?,
            (ParsedKernel::Member(value), count)
        );
        i += count;
    }
    assert_eq!(
        parser.parse_kernel(&tokens[i + 1..], Member)?,
        (ParsedKernel::Member(KernelMember::Close), 1)
    );
    Ok(())
}

#[test]
fn malformed_kernel_fragments_are_terminal() -> anyhow::Result<()> {
    use laminar_core::lang::parser::KernelRequest::{self, Header, Member};
    let cases: &[(KernelRequest, &str, &[u32])] = &[
        (Header, "kernel k {", &[10, 3, 0, 0, 72, 1, 84, 2]),
        (Header, "kernel k {", &[11, 3, 0, 0, 72, 1]),
        (Header, "kernel k {", &[11, 3, 0, 0, 72, 0, 84, 2]),
        (Header, "kernel k {", &[11, 3, 0, 0, 72, 1, 84, 3]),
        (Header, "kernel k {", &[11, 3, 0, 0, 72, 1, 84, 2, 85]),
        (Header, "kernel k {", &[11, 1, 91, 0]),
        (Header, "kernel k {", &[11, 2, 69, 2, 72, 1]),
        (Header, "kernel k() {", &[11, 5, 0, 0, 72, 1, 139, 2, 84, 4]),
        (
            Header,
            "kernel k() {",
            &[11, 5, 0, 0, 72, 1, 139, 2, 138, u32::MAX, 84, 4],
        ),
        (
            Header,
            "kernel k<> {",
            &[11, 5, 0, 0, 72, 1, 130, 2, 38, 0, 138, 4, 84, 4],
        ),
        (Member, "map i", &[11, 2, 0, 0, 141, 0]),
        (Member, "map i", &[11, 1, 0, 0, 142, 0]),
        (Member, "map i", &[11, 1, 0, 0, 141, 1]),
        (Member, "map i", &[11, 1, 0, 0, 85, 0]),
        (Member, "}", &[11, 1, 0, 0, 85, 0, 85, 0]),
        (Member, "?", &[11, 0, 93, 0]),
        (Member, "map", &[11, 0, 93, 0]),
        (Member, "uses", &[11, 1, 18, 1, 152, 0]),
        (Member, "uses p, q;", &[11, 5, 0, 0, 152, 0, 72, 1]),
        (Member, "uses p;", &[11, 3, 0, 0, 152, 0, 72, 2]),
        (Member, "smem x;", &[11, 3, 0, 0, 154, 0, 1, 1]),
        (Member, "smem 2;", &[11, 2, 0, 0, 154, 0, 1, 1]),
        (
            Member,
            "grid (1,2,3);",
            &[11, 9, 0, 0, 153, 0, 156, 2, 1, 4, 138, 3],
        ),
        (
            Member,
            "grid (1,2,3);",
            &[11, 9, 0, 0, 153, 0, 156, 2, 1, 2, 138, 3],
        ),
    ];
    for &(request, source, reply) in cases {
        let err = stub(reply)?
            .parse_kernel(&tokenize(source)?, request)
            .unwrap_err();
        assert!(
            err.message.starts_with("invalid Laminar parser reply"),
            "{source} {reply:?}: {err}"
        );
    }
    Ok(())
}

#[test]
fn mixed_kernels_preserve_abi_launches_and_export_locations() -> anyhow::Result<()> {
    use super::{Frontend, parse_module_unresolved, parse_module_unresolved_with_frontend};
    use laminar_core::lang::parser::{DeclarationRequest, KernelRequest};
    use std::cell::Cell;

    let parser = compile(PARSER)?;
    let src = r#"prelude cpu common { "/* λ */"; }
        #[doc("grid")]
        kernel k<N: dim = 25, M: dim = 3,>(
            act(const, col_major) x: Tensor<[N, M], f32>, param n: "uint32_t",
            out(mut) y: f32[N], param factor: f32,
        ) {
            uses common, common;
            uses common;
            smem 128;
            grid (ceil_div(N + 1, 4), M * 2, 1,);
            schedule { threads: 64, tile: (1, 1, 64), }
            intrinsic cpu { body "return;"; }
        }
        kernel ident<T: dtype>(act x: T, out y: T, param n: u32) {
            map i in 0..n { y[i] = x[i]; }
        }
        export ident<f32> as copy;
    "#;
    let file = Some("mixed.lam");
    let headers = Cell::new(0);
    let members = Cell::new(0);
    let expected = parse_module_unresolved(src, file)?;
    let actual = parse_module_unresolved_with_frontend(
        src,
        file,
        Frontend {
            route: Some(&|tokens| parser.route_item(tokens)),
            kernels: Some(&|tokens, request| {
                match request {
                    KernelRequest::Header => headers.set(headers.get() + 1),
                    KernelRequest::Member => members.set(members.get() + 1),
                }
                parser.parse_kernel(tokens, request)
            }),
            declarations: Some(&|tokens, request| {
                assert_eq!(request, DeclarationRequest::Attributes);
                parser.parse_declaration(tokens, request)
            }),
            types: Some(&|_, _| panic!("unexpected standalone type or dimension request")),
            generics: Some(&|input, request| parser.parse_generic(input, request)),
            ..Frontend::new(&tokenize)
        },
    )?;
    assert_eq!(headers.get(), 2);
    assert_eq!(members.get(), 9);
    assert_eq!(actual, expected);
    assert_eq!(
        serde_json::to_value((&actual.kernels, &actual.symbol_provenance))?,
        serde_json::to_value((&expected.kernels, &expected.symbol_provenance))?
    );
    Ok(())
}

#[test]
fn header_and_launch_errors_match_the_first_rust_diagnostic() -> anyhow::Result<()> {
    use super::{Frontend, parse_module_unresolved, parse_module_unresolved_with_frontend};
    let parser = compile(PARSER)?;
    let frontend = Frontend {
        kernels: Some(&|tokens, request| parser.parse_kernel(tokens, request)),
        ..Frontend::new(&tokenize)
    };
    for tail in [
        "",
        "?",
        "k",
        "k<N:",
        "k<N: dim = bad>",
        "k<N: dim = 1, 2",
        "k<N: dim> (act x: Unknown, ?",
        "k<N: dim> (act x: Tensor<[N], BlockQuant<NVFP4, 4294967296>>, ?",
        "k(act x: f32[ceil_div(N + 2, 3), ?",
        "k(out(bad) x: f32, ?",
        "k(param n: ?",
        "k() {",
        "k() { ?",
        "k() { unsupported",
        "k() { uses ;",
        "k() { uses a, ;",
        "k() { uses a b",
        "k() { smem 1",
        "k() { smem ?",
        "k() { smem 0; smem 3; ?",
        "k() { grid",
        "k() { grid ()",
        "k() { grid (a, ,",
        "k() { grid (a b, c)",
        "k() { grid (a, b, c, d)",
        "k() { grid (a, b, ceil_div(4, 2, 1))",
        "k() { grid (a, b, ceil_div(4, ))",
        "k() { grid (a, b, c)",
        "k() { grid (1, 2, 3); grid (4, 5, 6); ?",
        "k() { schedule {threads: 64, tile: (1,1,64),} schedule ?",
        "k<T: dtype>(act x: T) { smem ? } export k<f32> as bad;",
    ] {
        let src = format!("/* λ */\nkernel {tail}");
        let expected = parse_module_unresolved(&src, None).unwrap_err();
        let actual = parse_module_unresolved_with_frontend(&src, None, frontend).unwrap_err();
        assert_eq!(actual, expected, "{src}");
    }
    Ok(())
}
