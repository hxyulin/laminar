//! Compare the saved module parser with Rust and check the parser wire format.
#[path = "host_parser/assemble.rs"]
mod assemble;
#[path = "host_parser/barriers.rs"]
mod barriers;
#[path = "host_parser/bindings.rs"]
mod bindings;
#[path = "host_parser/block_exprs.rs"]
mod block_exprs;
#[path = "host_parser/block_flow.rs"]
mod block_flow;
#[path = "host_parser/block_helpers.rs"]
mod block_helpers;
#[path = "host_parser/block_memory.rs"]
mod block_memory;
#[path = "host_parser/block_tiles.rs"]
mod block_tiles;
#[path = "host_parser/block_views.rs"]
mod block_views;
#[path = "host_parser/blocks.rs"]
mod blocks;
#[path = "host_parser/bodies.rs"]
mod bodies;
#[path = "host_parser/clauses.rs"]
mod clauses;
#[path = "host_parser/descriptors.rs"]
mod descriptors;
#[path = "host_parser/expand.rs"]
mod expand;
#[path = "host_parser/inline.rs"]
mod inline;
#[path = "host_parser/inline_plan.rs"]
mod inline_plan;
#[path = "host_parser/kernels.rs"]
mod kernels;
#[path = "host_parser/limits.rs"]
mod limits;
#[path = "host_parser/rules.rs"]
mod rules;
#[path = "host_parser/scalars.rs"]
mod scalars;
#[path = "host_parser/schedules.rs"]
mod schedules;
#[path = "host_parser/specialize.rs"]
mod specialize;
#[path = "host_parser/specs.rs"]
mod specs;
#[path = "host_parser/text.rs"]
mod text;
#[path = "host_parser/typecheck.rs"]
mod typecheck;
#[path = "host_parser/uniform.rs"]
mod uniform;
#[path = "host_parser/values.rs"]
mod values;

use std::{fmt::Write as _, path::Path};

use laminar_core::lang::{
    lexer::{TokenKind, tokenize},
    parser::{
        Frontend, ModuleItem, parse_module_unresolved, parse_module_unresolved_with_frontend,
        parse_module_with_imports_unresolved, parse_module_with_imports_unresolved_with_frontend,
    },
};
use laminar_runtime::host::WordExecutable;

mod parser_support;
use parser_support::{PARSER, compile};

#[test]
fn saved_lexer_and_parser_match_standard_library_tree() -> anyhow::Result<()> {
    let lexer = compile(include_str!("../../../host/compiler/lexer.lam"))?;
    let parser = compile(PARSER)?;
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../stdlib/core/mod.lam");
    let expected = parse_module_with_imports_unresolved(&path)?;
    assert!(!expected.mods.is_empty() && !expected.kernels.is_empty());
    let actual = parse_module_with_imports_unresolved_with_frontend(
        &path,
        Frontend {
            lex: &|src| lexer.tokenize(src),
            route: Some(&|tokens| parser.route_item(tokens)),
            kernels: Some(&|tokens, request| parser.parse_kernel(tokens, request)),
            clauses: Some(&|tokens, request| parser.parse_clause(tokens, request)),
            schedules: Some(&|tokens, request| parser.parse_schedule(tokens, request)),
            descriptors: Some(&|tokens, request| parser.parse_descriptor(tokens, request)),
            tiles: Some(&|tokens, container| parser.parse_tile(tokens, container)),
            blocks: Some(&|tokens, context| parser.parse_block(tokens, context)),
            block_exprs: Some(&|tokens| parser.parse_block_expr(tokens)),
            block_flow: Some(&|tokens, request| parser.parse_block_flow(tokens, request)),
            block_memory: Some(&|tokens, request| parser.parse_block_memory(tokens, request)),
            block_tiles: Some(&|tokens, request| parser.parse_block_tiles(tokens, request)),
            block_views: Some(&|tokens, request| parser.parse_block_views(tokens, request)),
            block_helpers: Some(&|tokens, request| parser.parse_block_helpers(tokens, request)),
            inline_renamer: Some(&|tokens, params| parser.inline_renames(tokens, params)),
            inline_planner: Some(&|request| parser.plan_inline(request)),
            signature_checker: Some(&|name, sig, def| parser.check_signature(name, sig, def)),
            constant_evaluator: Some(&|op, lhs, rhs| parser.evaluate_constant(op, lhs, rhs)),
            value_evaluator: Some(&|request| parser.evaluate_value(request)),
            generic_planner: Some(&|request| parser.plan_generic(request)),
            text_planner: Some(&|request| parser.plan_text(request)),
            expansion_planner: Some(&|request| parser.plan_expansion(request)),
            assembly_planner: Some(&|request| parser.plan_assembly(request)),
            type_checker: Some(&|request| parser.check_types(request)),
            rule_checker: Some(&|request| parser.check_rules(request)),
            spec_checker: Some(&|request| parser.check_spec(request)),
            barrier_synthesizer: Some(&|kernel| parser.synthesize_barriers(kernel)),
            scalar_checker: Some(&|spec| parser.check_scalar(spec)),
            block_bindings: Some(&|tokens, request| parser.parse_block_binding(tokens, request)),
            scalars: Some(&|tokens, request, registry| {
                parser.parse_scalar(tokens, request, registry)
            }),
            items: Some(&|tokens| parser.parse_module_items(tokens)),
            types: Some(&|tokens, request| parser.parse_type(tokens, request)),
            declarations: Some(&|tokens, request| parser.parse_declaration(tokens, request)),
            graph: Some(&|tokens, request, aliases| parser.parse_graph(tokens, request, aliases)),
            expressions: Some(&|tokens, request| parser.parse_expression(tokens, request)),
            rewrites: Some(&|tokens| parser.parse_rewrite(tokens)),
            definitions: Some(&|input, request| parser.parse_definition(input, request)),
            generics: Some(&|input, request| parser.parse_generic(input, request)),
            graph_definitions: Some(&|tokens, aliases| {
                parser.parse_graph_definition(tokens, aliases)
            }),
        },
    )?;
    assert_eq!(actual, expected);
    Ok(())
}

#[test]
fn values_and_deferred_errors_match_rust() -> anyhow::Result<()> {
    let parser = compile(PARSER)?;
    let frontend = Frontend {
        lex: &tokenize,
        route: Some(&|tokens| parser.route_item(tokens)),
        kernels: Some(&|tokens, request| parser.parse_kernel(tokens, request)),
        clauses: Some(&|tokens, request| parser.parse_clause(tokens, request)),
        schedules: Some(&|tokens, request| parser.parse_schedule(tokens, request)),
        descriptors: Some(&|tokens, request| parser.parse_descriptor(tokens, request)),
        tiles: Some(&|tokens, container| parser.parse_tile(tokens, container)),
        blocks: Some(&|tokens, context| parser.parse_block(tokens, context)),
        block_exprs: Some(&|tokens| parser.parse_block_expr(tokens)),
        block_flow: Some(&|tokens, request| parser.parse_block_flow(tokens, request)),
        block_memory: Some(&|tokens, request| parser.parse_block_memory(tokens, request)),
        block_tiles: Some(&|tokens, request| parser.parse_block_tiles(tokens, request)),
        block_views: Some(&|tokens, request| parser.parse_block_views(tokens, request)),
        block_helpers: Some(&|tokens, request| parser.parse_block_helpers(tokens, request)),
        inline_renamer: Some(&|tokens, params| parser.inline_renames(tokens, params)),
        inline_planner: Some(&|request| parser.plan_inline(request)),
        signature_checker: Some(&|name, sig, def| parser.check_signature(name, sig, def)),
        constant_evaluator: Some(&|op, lhs, rhs| parser.evaluate_constant(op, lhs, rhs)),
        value_evaluator: Some(&|request| parser.evaluate_value(request)),
        generic_planner: Some(&|request| parser.plan_generic(request)),
        text_planner: Some(&|request| parser.plan_text(request)),
        expansion_planner: Some(&|request| parser.plan_expansion(request)),
        assembly_planner: Some(&|request| parser.plan_assembly(request)),
        type_checker: Some(&|request| parser.check_types(request)),
        rule_checker: Some(&|request| parser.check_rules(request)),
        spec_checker: Some(&|request| parser.check_spec(request)),
        barrier_synthesizer: Some(&|kernel| parser.synthesize_barriers(kernel)),
        scalar_checker: Some(&|spec| parser.check_scalar(spec)),
        block_bindings: Some(&|tokens, request| parser.parse_block_binding(tokens, request)),
        scalars: Some(&|tokens, request, registry| parser.parse_scalar(tokens, request, registry)),
        items: Some(&|tokens| parser.parse_module_items(tokens)),
        types: Some(&|tokens, request| parser.parse_type(tokens, request)),
        declarations: Some(&|tokens, request| parser.parse_declaration(tokens, request)),
        graph: Some(&|tokens, request, aliases| parser.parse_graph(tokens, request, aliases)),
        expressions: Some(&|tokens, request| parser.parse_expression(tokens, request)),
        rewrites: Some(&|tokens| parser.parse_rewrite(tokens)),
        definitions: Some(&|input, request| parser.parse_definition(input, request)),
        generics: Some(&|input, request| parser.parse_generic(input, request)),
        graph_definitions: Some(&|tokens, aliases| parser.parse_graph_definition(tokens, aliases)),
    };
    for source in [
        "",
        "mod mod; mod import; mod prelude; mod cpu;",
        r###"import "a\nb"; mod _a1; import r##"π"#.lam"##;
            prelude metal import { r#"/* } */ mod hidden; "#; }
            prelude cuda helper { "\""; } prelude vulkan helper { ""; }
            prelude cpu mod { "\0"; } fn prelude() -> f32 { 1.0 }"###,
    ] {
        let expected = parse_module_unresolved(source, None)?;
        assert_eq!(
            parse_module_unresolved_with_frontend(source, None, frontend)?,
            expected
        );
    }

    for source in [
        "mod",
        "mod name",
        "mod 0",
        "mod 1.25",
        "mod a mod b;",
        "import",
        "import \"p\"",
        "import filename;",
        "import \"a\" +",
        "prelude",
        "prelude \"metal\"",
        "prelude cuda;",
        "prelude gpu p {}",
        "prelude cpu",
        "prelude cpu name",
        "prelude vulkan name {",
        "prelude metal name { 42; }",
        "prelude cpu name { \"\" }",
        "prelude cpu name { \"\";",
        "prelude cpu name { \"\"; ]",
        "prelude cpu a { \"\"; } prelude cpu a { \"\"; }",
        "#[doc(\"bad\")] import x;",
        "#[doc(\"bad\")] mod x;",
        "#[doc(\"bad\")] prelude",
        "unknown item; mod ;",
        "/* α\n😀 */ import \n 4",
        "mod ok; mod mod import x;",
    ] {
        let expected = parse_module_unresolved(source, None).unwrap_err();
        let actual = parse_module_unresolved_with_frontend(source, None, frontend).unwrap_err();
        assert_eq!(actual, expected, "{source}");
    }
    Ok(())
}

#[test]
fn discovery_ignores_nested_keywords_and_continues_after_errors() -> anyhow::Result<()> {
    let parser = compile(PARSER)?;
    let tokens = tokenize(
        r#"(mod hidden;) [import "hidden";] {prelude cpu hidden { ""; }}
            import mod visible; import "child";"#,
    )?;
    let items = parser.parse_module_items(&tokens)?;
    let values = items.values().collect::<Vec<_>>();
    assert_eq!(values.len(), 3);
    assert!(values[0].is_err());
    assert_eq!(values[1], &Ok(ModuleItem::Mod("visible".into())));
    assert_eq!(values[2], &Ok(ModuleItem::Import("child".into())));
    Ok(())
}

fn stub(reply: &[u32]) -> anyhow::Result<WordExecutable> {
    let mut source = String::from("fn main(src:u8[N])->Result<u32[_]>{let mut out=Vec::new();");
    for word in reply {
        write!(source, "out.push({word})?;")?;
    }
    source.push_str("Ok(out)}");
    compile(&source)
}

#[test]
fn malformed_constant_replies_are_terminal() -> anyhow::Result<()> {
    use laminar_core::lang::{
        ComptimeValue::{Int, Str},
        parser::ConstantOp as Op,
    };

    for reply in [
        &[24, 0, 1, 1, 0, 0, 0, 0, 0, 0, 0][..],
        &[25, 0, 1, 1, 0, 0, 0, 0, 0, 0],
        &[25, 0, 1, 256, 0, 0, 0, 0, 0, 0, 0],
        &[25, 0, 2, 1],
        &[25, 0, 3, 97],
        &[25, 1, 0],
        &[25, 4, 0, 0],
    ] {
        assert!(
            stub(reply)?
                .evaluate_constant(Op::Add, &Int(1), &Int(2))
                .is_err(),
            "{reply:?}"
        );
    }
    let text = Str(String::new());
    assert!(
        stub(&[25, 0, 3, 255])?
            .evaluate_constant(Op::Add, &text, &text)
            .is_err()
    );
    assert!(
        stub(&[25, 0, 2, 2])?
            .evaluate_constant(Op::Eq, &text, &text)
            .is_err()
    );
    Ok(())
}

#[test]
fn parser_input_uses_lexer_tags_and_only_identifier_payloads() -> anyhow::Result<()> {
    let tokens = tokenize(
        "abc 42 0.5 \"π\" # [ ] ( ) { } , : ; = + - * / % . ! == != < <= > >= && || & | ^ -> => ?",
    )?;
    let mut expected = vec![1, b'a', b'b', b'c', 0];
    expected.extend(2..=36);
    expected.push(0);
    let mut source = format!(
        "fn main(src:u8[N])->Result<u32[_]>{{let mut out=Vec::new();ensure(src.len()=={},1)?;",
        expected.len()
    );
    for (i, byte) in expected.iter().enumerate() {
        write!(source, "ensure(src[{i}]=={byte},2,{i})?;")?;
    }
    source.push_str("out.push(1)?;Ok(out)}");
    assert!(compile(&source)?.parse_module_items(&tokens)?.is_empty());

    let parser = compile(PARSER)?;
    for (bytes, check) in [
        (&[37, 0][..], 401),
        (&[1, 0, 0][..], 402),
        (&[1, b'a'][..], 402),
        (&[0, 0][..], 403),
        (&[4][..], 404),
    ] {
        let message = parser.run(bytes).unwrap_err();
        assert!(
            message.contains(&format!("check {check} failed")),
            "{message}"
        );
    }
    Ok(())
}

#[test]
fn malformed_replies_are_terminal() -> anyhow::Result<()> {
    let cases: &[(&str, &[u32])] = &[
        ("", &[]),
        ("", &[0]),
        ("", &[u32::MAX]),
        ("", &[1, 1, 0, 3]),
        ("mod x;", &[1, 4, 0, 3, 0]),
        ("mod x;", &[1, 2, 0, 3, 0]),
        ("mod x;", &[1, 1, 0, 2, 0]),
        ("mod x;", &[1, 1, 0, u32::MAX, 0]),
        ("mod x;", &[1, 1, u32::MAX, 1, 0]),
        ("mod x;", &[1, 1, 0, 3, 0, 1, 0, 3, 0]),
        ("mod x; mod y;", &[1, 1, 3, 6, 0, 1, 0, 3, 0]),
        ("mod x;", &[1, 1, 0, 1, 1]),
        ("mod ;", &[1, 1, 0, 1, 2]),
        ("mod ;", &[1, 1, 0, 1, 42]),
        ("mod ;", &[1, 1, 0, 2, 1]),
        ("mod", &[1, 1, 0, 2, 3]),
        ("mod 1;", &[1, 1, 0, 3, 0]),
        ("mod x ?", &[1, 1, 0, 3, 0]),
        ("import x;", &[1, 2, 0, 3, 0]),
        ("prelude cpu", &[1, 3, 0, 1, 5]),
        ("prelude xyz p { \"\"; }", &[1, 3, 0, 7, 0]),
        ("prelude cpu p { 4; }", &[1, 3, 0, 7, 0]),
        ("prelude cpu p { \"\"; ]", &[1, 3, 0, 7, 0]),
    ];
    for &(source, reply) in cases {
        let err = stub(reply)?
            .parse_module_items(&tokenize(source)?)
            .unwrap_err();
        assert!(
            err.message.starts_with("invalid Laminar parser reply"),
            "{reply:?}: {err}"
        );
    }
    Ok(())
}

#[test]
fn malformed_inputs_and_execution_failures_are_terminal() -> anyhow::Result<()> {
    let runtime = stub(&[1])?;
    let mut tokens = tokenize("mod x;")?;
    assert!(runtime.parse_module_items(&[]).is_err());
    assert!(runtime.parse_module_items(&tokens[..3]).is_err());
    tokens[1].kind = TokenKind::Eof;
    assert!(runtime.parse_module_items(&tokens).is_err());
    for name in ["", "1x", "a\0b", "α"] {
        tokens[1].kind = TokenKind::Ident(name.to_owned());
        assert!(runtime.parse_module_items(&tokens).is_err());
    }

    let parser = compile(
        "fn main(src:u8[N])->Result<u32[_]>{let mut out=Vec::new(); ensure(src.len()==0,7)?; Ok(out)}",
    )?;
    let err = parser.parse_module_items(&tokenize("mod x;")?).unwrap_err();
    assert!(
        err.message
            .contains("running Laminar parser: check 7 failed")
    );
    Ok(())
}

#[test]
fn parser_version_probe_and_legacy_modules() -> anyhow::Result<()> {
    for version in 1..=38 {
        let parser = stub(&[version])?;
        assert_eq!(parser.parser_version()?, version);
        assert_eq!(parser.supports_type_parsing()?, version >= 2);
        assert!(parser.parse_module_items(&tokenize("")?)?.is_empty());
    }
    assert_eq!(compile(PARSER)?.parser_version()?, 38);
    for invalid in [&[0][..], &[39], &[2, 0], &[]] {
        assert!(stub(invalid)?.supports_type_parsing().is_err());
    }
    Ok(())
}

#[test]
fn top_level_routes_cover_qualified_keywords_and_kernel_headers() -> anyhow::Result<()> {
    use laminar_core::lang::parser::ItemKind as I;
    let parser = compile(PARSER)?;
    for (source, kind) in [
        ("", I::Unknown),
        ("#", I::Unknown),
        ("for fn", I::Unknown),
        ("uniform", I::Unknown),
        ("comptime kernel", I::Unknown),
        ("mod", I::Mod),
        ("import", I::Import),
        ("prelude", I::Prelude),
        ("type", I::Alias),
        ("fn", I::Function),
        ("uniform fn", I::Function),
        ("comptime fn", I::Function),
        ("codec", I::Codec),
        ("export", I::Export),
        ("for comptime", I::Export),
        ("comptime if", I::Export),
        ("kernel", I::Kernel),
        ("kernel ?", I::Kernel),
        ("kernel k", I::Kernel),
        ("kernel k<", I::Kernel),
        ("kernel k<N: dim = 1> {} kernel f<T: dtype>", I::Kernel),
        ("kernel k<fn(dtype), {Codec}, x<comptime>>", I::Kernel),
        ("kernel k<T: dtype>", I::Template),
        ("kernel k<T: Codec>", I::Template),
        ("kernel k<(a > b), comptime", I::Template),
        ("graph", I::Graph),
        ("rewrite", I::Rewrite),
    ] {
        assert_eq!(
            parser.route_item(&tokenize(source)?)?,
            (kind, 0),
            "{source}"
        );
    }
    Ok(())
}

#[test]
fn routing_retries_when_only_lookahead_reaches_the_window_edge() -> anyhow::Result<()> {
    use laminar_core::lang::parser::ItemKind as I;
    let parser = compile(PARSER)?;
    for width in [16, 32, 64] {
        // Leave the qualifier just inside the window and the next word outside.
        let attrs = format!("#[{}]", "a ".repeat(width - 4));
        for (suffix, kind, extra) in [
            ("uniform fn", I::Function, 0),
            ("comptime if", I::Export, 0),
            ("for comptime", I::Export, 0),
            ("#[[a]] graph", I::Graph, 6),
            ("#[[a]", I::Unknown, 5),
        ] {
            let src = format!("{attrs} {suffix}");
            let offset = width - 1 + extra;
            assert_eq!(
                parser.route_item(&tokenize(&src)?)?,
                (kind, offset),
                "{src}"
            );
        }
        let src = format!("kernel k<{} T: dtype>", "N: dim, ".repeat(width / 4));
        assert_eq!(parser.route_item(&tokenize(&src)?)?, (I::Template, 0));
    }
    Ok(())
}

#[test]
fn malformed_route_replies_are_terminal() -> anyhow::Result<()> {
    let cases: &[(&str, &[u32])] = &[
        ("fn", &[]),
        ("fn", &[9, 5, 0, 0]),
        ("fn", &[10, 5, 0]),
        ("fn", &[10, 5, 0, 0, 0]),
        ("fn", &[10, 12, 0, 0]),
        ("fn", &[10, 6, 0, 0]),
        ("fn", &[10, 5, 0, 1]),
        ("fn", &[10, 5, 1, 1]),
        ("fn", &[10, 5, 0, u32::MAX]),
        ("#[doc] fn", &[10, 5, 4, 3]),
        ("#[doc] fn", &[10, 5, u32::MAX, 4]),
        ("mod x; fn", &[10, 5, 3, 3]),
        ("#[fn]", &[10, 5, 2, 2]),
        ("comptime if", &[10, 8, 0, 0]),
        ("comptime if", &[10, 5, 0, 1]),
        ("kernel k<T: dtype>", &[10, 7, 0, 2]),
        ("kernel k<N: dim>", &[10, 7, 0, 5]),
        ("kernel k<N: dim>", &[10, 9, 0, 5]),
    ];
    for &(source, reply) in cases {
        let err = stub(reply)?.route_item(&tokenize(source)?).unwrap_err();
        assert!(
            err.message.starts_with("invalid Laminar parser reply"),
            "{source} {reply:?}: {err}"
        );
    }
    Ok(())
}

#[test]
fn type_declarations_and_error_locations_match_rust() -> anyhow::Result<()> {
    let parser = compile(PARSER)?;
    let frontend = Frontend {
        items: Some(&|tokens| parser.parse_module_items(tokens)),
        types: Some(&|tokens, request| parser.parse_type(tokens, request)),
        declarations: Some(&|tokens, request| parser.parse_declaration(tokens, request)),
        graph: Some(&|tokens, request, aliases| parser.parse_graph(tokens, request, aliases)),
        expressions: Some(&|tokens, request| parser.parse_expression(tokens, request)),
        rewrites: Some(&|tokens| parser.parse_rewrite(tokens)),
        ..Frontend::new(&tokenize)
    };
    for source in [
        include_str!("../../../stdlib/graphs.lam"),
        "type Block<M,N,> = weight Tensor<[M, ceil_div((N + 3) * 2, 4,),], BlockQuant<NVFP4,16,>>; type Next<A> = Block<A + 2, A / 3>;",
        "type A = Tensor<[], f32>; type B<> = A<>;",
        "type A<mod,import,cuda,ceil_div> = Tensor<[mod, import, cuda, ceil_div], i8>;",
        "type A = Tensor<[18446744073709551615, ((8 - 4) / 2)], u64>;",
        "graph local(x: Tensor<[2], f32>) -> Tensor<[2], f32> { type Row = Tensor<[2], f32>; let y: Row = silu(x); return y; }",
    ] {
        let expected = parse_module_unresolved(source, None)?;
        assert_eq!(
            parse_module_unresolved_with_frontend(source, None, frontend)?,
            expected
        );
    }
    for source in [
        "type",
        "type Tensor",
        "type weight",
        "type A<4>",
        "type A<foo,fo,foo>",
        "type A<foo bar>",
        "type A:",
        "type A = state ;",
        "type A = Tensor",
        "type A = Tensor<3",
        "type A = Tensor<[X Y",
        "type A = Tensor<[X * (Y + 2]",
        "type A = Tensor<[ceil_div(3)]",
        "type A = Tensor<[ceil_div(1,)]",
        "type A = Tensor<[ceil_div(1,2,3)]",
        "type A = Tensor<[]",
        "type A = Tensor<[],1",
        "type A = Tensor<[],unknown",
        "type A = Tensor<[],BlockQuant<",
        "type A = Tensor<[],BlockQuant<unknown,",
        "type A = Tensor<[],BlockQuant<nvfp4,",
        "type A = Tensor<[],BlockQuant<nvfp4,4294967296",
        "type A = Tensor<[],BlockQuant<nvfp4,32",
        "type A = Tensor<[],BlockQuant<nvfp4,16,",
        "type A = Tensor<[],f32>",
        "/* π */ type A =\n unknown<1>;",
        "type A = A;",
        "type A<N> = Tensor<[N],f32>; type B = A<2,3>;",
        "type A = Tensor<[],u16>; type A = Tensor<[],u16>;",
        "kernel k(act x: unknown[3 + )",
        "kernel k(act x: f32[ceil_div(x + 1, 2),,)",
    ] {
        let expected = parse_module_unresolved(source, None).unwrap_err();
        assert_eq!(
            parse_module_unresolved_with_frontend(source, None, frontend).unwrap_err(),
            expected,
            "{source}"
        );
    }
    Ok(())
}

#[test]
fn type_requests_use_full_prefix_and_leave_delimiters() -> anyhow::Result<()> {
    use laminar_core::{
        dsl::QuantEncoding,
        lang::{
            DimExpr,
            parser::{ParsedType, TypeRequest},
        },
    };
    let parser = compile(PARSER)?;
    // The module dispatcher calls Alias only after it sees the keyword.
    // A direct request must also diagnose a missing keyword at the first token.
    for (source, found) in [("", "end of file"), ("\n  X = Y;", "identifier `X`")] {
        let stream = tokenize(source)?;
        let err = parser.parse_type(&stream, TypeRequest::Alias).unwrap_err();
        assert_eq!(err.span, stream[0].span);
        assert_eq!(err.message, format!("expected `type`, found {found}"));
    }
    for (source, shape) in [
        ("f32", None),
        ("f32[]", Some(vec![])),
        ("Tensor<[], f32>", Some(vec![])),
        (
            "BlockQuant<fp32>[B,2,]",
            Some(vec![DimExpr::sym("B"), DimExpr::Const(2)]),
        ),
    ] {
        let stream = tokenize(&format!("{source},B"))?;
        let (value, count) = parser.parse_type(&stream, TypeRequest::Buffer)?;
        assert_eq!(value, ParsedType::Buffer(QuantEncoding::F32, shape));
        assert_eq!(count, stream.len() - 3);
    }
    // The first 16 tokens end at the name of ceil_div. Its opening paren
    // changes the tree, so a successful parse at the window end must retry.
    let source = "ceil_div(1,2)+1+1+1+1+ceil_div(6,2) - 2 * (3 + 4) / 5 + ceil_div(1,2)";
    let stream = tokenize(&format!("{source},trailing"))?;
    assert_eq!(stream[15].kind, TokenKind::Ident("ceil_div".into()));
    let (value, count) = parser.parse_type(&stream, TypeRequest::Dimension)?;
    assert_eq!(count, stream.len() - 3);
    let reference = parse_module_unresolved(&format!("type A = Tensor<[{source}],f32>;"), None)?;
    let laminar_core::lang::GraphTypeRef::Tensor(tensor) = &reference.type_aliases[0].target else {
        unreachable!()
    };
    assert_eq!(value, ParsedType::Dimension(tensor.shape[0].clone()));
    Ok(())
}

#[test]
fn malformed_type_replies_are_terminal() -> anyhow::Result<()> {
    use laminar_core::lang::parser::TypeRequest::{Alias, Buffer, Dimension, Reference};
    for (source, request, reply) in [
        ("X", Dimension, &[1][..]),
        ("X", Dimension, &[2, 1, 0, 2]),
        ("X", Dimension, &[2, 0, 0]),
        ("X", Dimension, &[2, 0, 19]),
        ("X", Dimension, &[2, 2, 0, 2, 0]),
        ("X", Dimension, &[2, 1, 0, 2, 1]),
        ("X", Dimension, &[2, 1, 0, 1, 0]),
        ("X", Dimension, &[2, 1, 0, 3, 0]),
        ("X", Dimension, &[2, 1, 0, 2, 0, 2, 0]),
        ("X,", Dimension, &[2, 2, 0, 2, 0]),
        ("N)", Dimension, &[2, 2, 0, 2, 0]),
        ("(N", Dimension, &[2, 2, 0, 2, 1]),
        ("A,B", Reference, &[2, 3, 0, 11, 0, 2, 2]),
        ("A(<N)>", Reference, &[2, 6, 0, 11, 0, 2, 3]),
        ("f32([N)]", Buffer, &[2, 6, 0, 13, 0, 17, 2, 2, 3]),
        ("X+Y", Dimension, &[2, 3, 0, 2, 2]),
        ("X+Y", Dimension, &[2, 3, 0, 2, 0, 2, 2, 5, 1]),
        ("X+Y", Dimension, &[2, 3, 0, 2, 0, 2, 2]),
        ("X+Y", Dimension, &[2, 3, 0, 2, 0, 2, 2, 3, 2]),
        ("Tensor", Reference, &[2, 1, 0, 12, 0]),
        ("f32", Buffer, &[2, 1, 0, 11, 0]),
        ("type A = X;", Alias, &[2, 5, 0, 8, 1, 11, 0]),
        ("type A = X;", Alias, &[2, 5, 0, 8, 1, 11, 3, 10, 4]),
    ] {
        let err = stub(reply)?
            .parse_type(&tokenize(source)?, request)
            .unwrap_err();
        assert!(
            err.message.starts_with("invalid Laminar parser reply"),
            "{reply:?}: {err}"
        );
    }
    Ok(())
}

#[test]
fn declaration_values_and_diagnostics_match_rust() -> anyhow::Result<()> {
    let parser = compile(PARSER)?;
    let frontend = Frontend {
        declarations: Some(&|tokens, request| parser.parse_declaration(tokens, request)),
        ..Frontend::new(&tokenize)
    };
    let source = r#"
        #[doc("mixed λ")] #[entry("my_kernel")] #[op_doc("raw")]
        #[pdl(trigger=early_stage(7), enabled=true, wait_after_preload=false,)]
        #[occupancy(max_regs=none, min_blocks=2, max_spills=0, max_smem=8192, smem_carveout=50,)]
        kernel example<N: dim = 64, M: dim,>(
            param n: u32, weight(paired_mma, const,) w: BlockQuant<NVFP4,16>[N,M],
            param scale: "float", act(mut,col_major) x: Tensor<[M,ceil_div(N+1,2)],f32>,
            meta() info: i32, state(paged_kv) s: f32[], scratch tmp: u8,
            out(row_major) y: f32[N],
        ) {
            schedule { threads: 64, tile: (1, 1, 64), }
            intrinsic cuda(min_sm = 80, pdl = off) { body "/* raw */"; }
        }
    "#;
    let expected = parse_module_unresolved(source, None)?;
    assert_eq!(
        parse_module_unresolved_with_frontend(source, None, frontend)?,
        expected
    );
    for source in [
        "#",
        "#[",
        "#[doc]",
        "#[doc(1",
        "#[entry(false",
        "#[op_doc(3",
        "#[unknown]",
        "#[doc(\"a\")] #[doc(\"b\")",
        "#[pdl]\n#[pdl(",
        "#[pdl(3",
        "#[pdl(unknown=",
        "#[pdl(enabled",
        "#[pdl(enabled=4",
        "#[pdl(enabled=maybe",
        "#[pdl(wait_after_preload=0",
        "#[pdl(wait_after_preload=maybe",
        "#[pdl(trigger=4",
        "#[pdl(trigger=early",
        "#[pdl(trigger=early_stage",
        "#[pdl(trigger=early_stage(",
        "#[pdl(trigger=early_stage(256",
        "#[pdl(trigger=none,trigger=after_store",
        "#[pdl(trigger=none,trigger=early_stage(999))]",
        "#[occupancy]",
        "#[occupancy((",
        "#[occupancy(extra=0",
        "#[occupancy(min_blocks=none",
        "#[occupancy(max_regs=some",
        "#[occupancy(max_spills=none",
        "#[occupancy(max_smem=none",
        "#[occupancy(smem_carveout=bad",
        "#[occupancy(min_blocks=1,min_blocks=2",
        "#[occupancy(max_regs=4294967296, next=bad",
        "#[occupancy(max_spills=2,max_spills=4294967296",
        "kernel k(",
        "kernel k(unknown",
        "kernel k(act(3",
        "kernel k(weight(bad",
        "kernel k(out(mut,)",
        "kernel k(act x",
        "kernel k(param 2",
        "kernel k(param name:)",
        "kernel k(param n:u32, weight w: BlockQuant<NVFP4,4294967296,",
        "kernel k(weight w: BlockQuant<NVFP4,32>, param x:",
        "kernel k(weight w: Tensor<[N+1], BlockQuant<unknown,",
        "kernel k(weight w: f32[N, M +",
        "kernel k(weight w: bad[2, ceil_div(",
        "kernel k<",
        "kernel k<N",
        "kernel k<N: wrong",
        "kernel k<N: dim = body",
        "kernel k<N: dim = 1, M: dim",
    ] {
        let expected = parse_module_unresolved(source, None).unwrap_err();
        assert_eq!(
            parse_module_unresolved_with_frontend(source, None, frontend).unwrap_err(),
            expected,
            "{source}"
        );
    }
    Ok(())
}

#[test]
fn declaration_requests_retry_at_window_end() -> anyhow::Result<()> {
    use laminar_core::lang::parser::DeclarationRequest::{Attributes, Dimensions, Parameters};
    let parser = compile(PARSER)?;
    for (source, request) in [
        (
            "#[pdl(enabled=true)] #[doc(\"a\")] #[entry(\"test\")]",
            Attributes,
        ),
        ("<a:dim=18446744073709551615,b:dim=2,c:dim=3,>", Dimensions),
        ("(param x:i32, out y:f32[ceil_div(N, 3), M])", Parameters),
        ("()", Parameters),
        ("<>", Dimensions),
    ] {
        let tokens = tokenize(&format!("{source} trailing"))?;
        let (_, consumed) = parser.parse_declaration(&tokens, request)?;
        assert_eq!(consumed, tokens.len() - 2);
    }
    for (request, delimiter) in [(Attributes, "#"), (Parameters, "("), (Dimensions, "<")] {
        let err = parser
            .parse_declaration(&tokenize("")?, request)
            .unwrap_err();
        assert_eq!(
            err.message,
            format!("expected `{delimiter}`, found end of file")
        );
    }
    Ok(())
}

#[test]
fn malformed_declaration_replies_are_terminal() -> anyhow::Result<()> {
    use laminar_core::lang::parser::DeclarationRequest::{Attributes, Dimensions, Parameters};
    for (source, request, reply) in [
        ("()", Parameters, &[2, 2, 0][..]),
        ("()", Parameters, &[3, 2, 0]),
        ("()", Parameters, &[3, 2, 0, 2]),
        ("()", Parameters, &[3, 1, 45, 2]),
        ("()", Parameters, &[3, 2, 55, 2]),
        ("()", Parameters, &[3, 2, 54, 2]),
        ("<N", Dimensions, &[3, 2, 20, 2, 38, 2]),
        ("<N", Dimensions, &[3, 2, 20, 2, 34, 1]),
        ("()", Parameters, &[3, 2, 0, 0, 34]),
        ("()", Dimensions, &[3, 2, 0, 0]),
        ("<N:dim>", Dimensions, &[3, 5, 0, 0]),
        ("<N:dim>", Dimensions, &[3, 5, 0, 0, 38, 1, 39, 3]),
        ("<N:dim>", Dimensions, &[3, 5, 0, 0, 38, u32::MAX]),
        ("#[pdl]", Attributes, &[3, 4, 0, 0, 26, 2]),
        ("#[doc(\"a\")]", Attributes, &[3, 7, 0, 0, 19, 4]),
        (
            "#[pdl(enabled=true)]",
            Attributes,
            &[3, 9, 0, 0, 21, 2, 23, 6],
        ),
        ("#[pdl(enabled=true)]", Attributes, &[3, 9, 0, 0, 21, 2]),
        ("(param x:u32)", Parameters, &[3, 6, 0, 0, 32, 2, 33, 3]),
        (
            "(param x:u32)",
            Parameters,
            &[3, 6, 0, 0, 32, 2, 33, 4, 32, 2, 33, 4],
        ),
        (
            "(act x:f32)",
            Parameters,
            &[3, 6, 0, 0, 34, 1, 36, 2, 13, 4],
        ),
        (
            "(act x:f32)",
            Parameters,
            &[3, 6, 0, 0, 34, 1, 36, 2, 13, 2, 37, 5],
        ),
        (
            "(act x:f32)",
            Parameters,
            &[3, 6, 0, 0, 34, 1, 36, 2, 13, 4, 37, 6],
        ),
        (
            "(act x:f32)",
            Parameters,
            &[3, 6, 0, 0, 34, 1, 36, 2, 13, 4, 37, u32::MAX],
        ),
    ] {
        let err = stub(reply)?
            .parse_declaration(&tokenize(source)?, request)
            .unwrap_err();
        assert!(
            err.message.starts_with("invalid Laminar parser reply"),
            "{reply:?}: {err}"
        );
    }
    Ok(())
}

#[test]
fn graph_signatures_bindings_and_returns_match_rust() -> anyhow::Result<()> {
    let parser = compile(PARSER)?;
    let frontend = Frontend {
        graph: Some(&|tokens, request, aliases| parser.parse_graph(tokens, request, aliases)),
        ..Frontend::new(&tokenize)
    };
    for source in [
        "graph empty() -> () { return (); }",
        "graph g(x: act Tensor<[2], f32>) -> Tensor<[2], f32> { let y = x + x; return y; }",
        r"type Row<N> = Tensor<[N], f32>;
          type Matrix<M, N> = weight Tensor<[M, N], BlockQuant<NVFP4,16>>;
          graph g<N: dim = 4>(
              act: Row<N>, w: Matrix<ceil_div(N+3,2), N>, state: state Tensor<[], u64>,
          ) -> (Row<N>, Tensor<[N],f32>,) {
              type Local = Row<N>;
              let (a: Local, b, c: Tensor<[N],f32>,) = split(act);
              let y: Row<N> = a * b;
              return (y, c,);
          }",
    ] {
        let expected = parse_module_unresolved(source, None)?;
        assert_eq!(
            parse_module_unresolved_with_frontend(source, None, frontend)?,
            expected,
            "{source}"
        );
    }

    // An invalid alias, role or encoding can precede a later syntax error
    // inside the same fragment. Preserve both the message and the first span.
    for tail in [
        "",
        "(",
        "(x",
        "(x:",
        "(x: weight",
        "(x: Tensor<[ceil_div(N+1,",
        "(x: Tensor<[], unknown,",
        "(x: Tensor<[], BlockQuant<unknown,",
        "(x: Tensor<[], BlockQuant<NVFP4, 4294967296",
        "(x: Missing, y:",
        "(x: act W, \n 1)",
        "(x: T<1>,",
        "(x: T =",
        "(x: T,)",
        "() =>",
        "() ->",
        "() -> (",
        "() -> (T T",
        "() -> (W, 2",
        "() -> (Missing",
        "() -> Tensor<[N], f32",
        "() -> T { let",
        "() -> T { let a",
        "() -> T { let (a: T b",
        "() -> T { let (a: T, b:",
        "() -> T { let (a: W, 123",
        "() -> T { let a: Missing",
        "() -> T { let a: Tensor<[], bad >,",
        "() -> T { let a: Tensor<[], BlockQuant<NVFP4,32",
        "() -> T { let (a, b) ;",
        "() -> T { return",
        "() -> T { return (",
        "() -> T { return (a b",
        "() -> T { return (a, 123);",
        "() -> T { return (x,y)",
        "() -> T { return a }",
    ] {
        let source = format!("type T = Tensor<[2],f32>; type W = weight T;\n/* λ */ graph g{tail}");
        let expected = parse_module_unresolved(&source, None).unwrap_err();
        assert_eq!(
            parse_module_unresolved_with_frontend(&source, None, frontend).unwrap_err(),
            expected,
            "{tail}"
        );
    }
    Ok(())
}

#[test]
fn graph_requests_retry_at_window_end() -> anyhow::Result<()> {
    use laminar_core::lang::parser::GraphRequest::{Bindings, Return, Signature};
    let parser = compile(PARSER)?;
    let aliases = std::collections::BTreeMap::new();
    for (request, source) in [
        (Signature, "() -> ()"),
        (
            Signature,
            "(a: Tensor<[2], f32>, b: state Tensor<[2,3], f32>) -> (Tensor<[2],f32>, Tensor<[3],f32>)",
        ),
        (
            Bindings,
            "(x: Tensor<[N+1, ceil_div(K,2)],f32>, y, z: Tensor<[K], u8>) =",
        ),
        (
            Return,
            "(a, b, c, d, e, f, g, h, i, j, k, l, m, n, o, p, q);",
        ),
    ] {
        let tokens = tokenize(&format!("{source} trailing"))?;
        let (_, count) = parser.parse_graph(&tokens, request, &aliases)?;
        assert_eq!(count, tokens.len() - 2, "{source}");
    }
    Ok(())
}

#[test]
fn malformed_graph_replies_are_terminal() -> anyhow::Result<()> {
    use laminar_core::lang::parser::GraphRequest::{Bindings, Return, Signature};
    let aliases = std::collections::BTreeMap::new();
    for (source, request, reply) in [
        ("x;", Return, &[3, 2, 0, 0, 44, 0][..]),
        ("x;", Return, &[4, 2, 0, 44]),
        ("x;", Return, &[4, 2, 0, 44, 1]),
        ("x;", Return, &[4, 2, 0, 43, 0]),
        ("x;", Return, &[4, 2, 0, 44, 0, 44, 0]),
        ("x;", Return, &[4, 1, 0, 44, 0]),
        ("x;", Return, &[4, 1, 57, 44, 0]),
        ("x;", Return, &[4, 1, 18, 44, u32::MAX]),
        ("(a,b);", Return, &[4, 6, 0, 44, 1]),
        ("x =", Bindings, &[4, 2, 0, 43, 1]),
        ("x: T =", Bindings, &[4, 4, 0, 43, 0]),
        ("x: T =", Bindings, &[4, 4, 0, 43, 0, 11, 2]),
        ("x: T =", Bindings, &[4, 4, 0, 43, 0, 11, 2, 41, u32::MAX]),
        ("() -> ()", Signature, &[4, 5, 0]),
        ("() -> ()", Signature, &[4, 5, 0, 42, 1]),
        ("() -> T", Signature, &[4, 4, 0, 42, 2, 11, 1, 41, 4]),
        ("() -> T", Signature, &[4, 4, 0, 42, 2, 11, 3, 41, 2]),
        (
            "(x: bad T) -> ()",
            Signature,
            &[4, 9, 0, 40, 1, 10, 3, 11, 4, 41, 5, 42, 6],
        ),
    ] {
        let err = stub(reply)?
            .parse_graph(&tokenize(source)?, request, &aliases)
            .unwrap_err();
        assert!(
            err.message.starts_with("invalid Laminar parser reply"),
            "{reply:?}: {err}"
        );
    }
    Ok(())
}

#[test]
fn graph_expressions_and_rewrite_attributes_match_rust() -> anyhow::Result<()> {
    let parser = compile(PARSER)?;
    let frontend = Frontend {
        expressions: Some(&|tokens, request| parser.parse_expression(tokens, request)),
        ..Frontend::new(&tokenize)
    };
    for source in [
        r#"graph g() -> () {
            let a = f();
            let b = one(x,);
            let c = add(x, y);
            let d = x + y;
            let e = x * y;
            let z = f(true, a = "λ", x, b = -16777217, c = -1.123456789, d = 1.234567891,
                      e = true, f = false, g = 18446744073709551615, h = ceil_div(N+1, 2,)*3,
                      i = BlockQuant<NVFP4,16,>, j = BlockQuant, k = (f32+1), f32,);
            return ();
        }"#,
        "graph g() -> () {
             let a = f(a=f64,b=f32,c=bf16,d=f16,e=fp8_e4m3,f=int8,g=i8,h=mxfp8,
                       i=nvfp4,j=int4_g32,k=int4_g64,l=u8,m=u16,n=i32,o=u32,p=i64,q=u64);
             return ();
         }",
        r#"rewrite fold(x: Tensor<[N], f32>) {
            f(g(x, name = "β", dtype = bf16), size = ceil_div(N+1,2)) =>
            h(x, a = -1.23, b = true, c = BlockQuant<NVFP4>); }"#,
    ] {
        let expected = parse_module_unresolved(source, None)?;
        assert_eq!(
            parse_module_unresolved_with_frontend(source, None, frontend)?,
            expected,
            "{source}"
        );
    }
    for tail in [
        "",
        "3",
        "x",
        "x +",
        "x * 0",
        "x + y + z",
        "f(",
        "f(,",
        "f(x y",
        "f(x,",
        "f(x)",
        "f(z =",
        "f(z = -",
        "f(z = -bad",
        "f(z = +1",
        "f(z = true + 1)",
        "f(z = bf16 + 2)",
        "f(z = (N*2",
        "f(z = ceil_div(N 2",
        "f(z = ceil_div(N,",
        "f(z = ceil_div(N,2",
        "f(z = BlockQuant<",
        "f(z = BlockQuant<NVFP4,",
        "f(z = BlockQuant<bad,",
        "f(z = BlockQuant<NVFP4,4294967296",
        "f(z = BlockQuant<NVFP4,32>",
        "f(z = 1, y = 2,\n z = 2, ?",
        "f(z = 1, z = -bad",
        "f(z = 1, z = N+",
        "f(z = 1, z = BlockQuant<bad,",
        "f(z = 1, z = BlockQuant<NVFP4,4294967296>)",
        "f(z = 1, z = BlockQuant<NVFP4,32>)",
        "f(z = BlockQuant<bad>, x = 1, x = 2)",
    ] {
        let source = format!("graph g() -> () {{ /* λ */ let result = {tail}");
        let expected = parse_module_unresolved(&source, None).unwrap_err();
        assert_eq!(
            parse_module_unresolved_with_frontend(&source, None, frontend).unwrap_err(),
            expected,
            "{tail}"
        );
    }
    Ok(())
}

#[test]
fn expression_requests_preserve_boundaries_and_retry_at_window_end() -> anyhow::Result<()> {
    use laminar_core::lang::parser::ExpressionRequest::{Attribute, Statement};
    let parser = compile(PARSER)?;
    for (request, source) in [
        (Attribute, "-0.5"),
        (Attribute, "BlockQuant<NVFP4,16,>"),
        (Attribute, "ceil_div(1, 2) + 1 + 2 + 3 + 4 + (N - 7) * 2"),
        (
            Statement,
            "f(x, y, a = 2, b = 1, c = -1.5, d = true, e = 4);",
        ),
        (Statement, "x * y;"),
    ] {
        let tokens = tokenize(&format!("{source}, trailing"))?;
        let (_, count) = parser.parse_expression(&tokens, request)?;
        assert_eq!(count, tokens.len() - 3, "{source}");
    }
    Ok(())
}

#[test]
fn malformed_expression_replies_are_terminal() -> anyhow::Result<()> {
    use laminar_core::lang::parser::ExpressionRequest::{Attribute, Statement};
    for (source, request, reply) in [
        ("1", Attribute, &[4, 1, 0, 1, 0, 54, 1][..]),
        ("1", Attribute, &[5, 1, 0, 0, 1, 0, 54]),
        ("1", Attribute, &[5, 1, 0, 1, 1, 0, 54, 1]),
        ("1", Attribute, &[5, 1, 59, 1]),
        ("1", Attribute, &[5, 1, 63, 0]),
        ("1", Attribute, &[5, 1, 0, 0, 1, 0, 54, 0]),
        ("1", Attribute, &[5, 1, 0, 0, 1, 0, 54, u32::MAX]),
        ("N)", Attribute, &[5, 2, 0, 0, 2, 0, 54, 2]),
        ("(N", Attribute, &[5, 2, 0, 0, 2, 1, 54, 2]),
        (",N", Attribute, &[5, 2, 0, 0, 2, 1, 54, 2]),
        ("<(N>)", Attribute, &[5, 5, 0, 0, 2, 2, 54, 5]),
        ("true", Attribute, &[5, 1, 0, 0, 2, 0, 54, 1]),
        ("true", Attribute, &[5, 1, 0, 0, 53, 0]),
        ("-1", Attribute, &[5, 2, 0, 0, 52, 0, 54, 2]),
        ("-1", Attribute, &[5, 2, 0, 0, 52, 1, 54, 1]),
        ("-1", Attribute, &[5, 2, 0, 0, 51, 1, 54, 2]),
        ("f();", Statement, &[5, 4, 0, 0, 45, 1]),
        ("f(x);", Statement, &[5, 5, 0, 0, 45, 0]),
        ("f(x);", Statement, &[5, 5, 0, 0, 45, 0, 46, 2, 46, 2]),
        ("f(x);", Statement, &[5, 5, 63, 2, 45, 0, 46, 2]),
        ("x + y;", Statement, &[5, 4, 0, 0, 46, 0, 48, 1, 46, 2]),
        ("x * y;", Statement, &[5, 4, 0, 0, 46, 0, 48, 1, 46, 3]),
        (
            "f(a=1);",
            Statement,
            &[5, 7, 0, 0, 45, 0, 49, 2, 1, 4, 54, 6],
        ),
        (
            "f(a=1);",
            Statement,
            &[5, 7, 0, 0, 45, 0, 49, 2, 1, 2, 54, 5],
        ),
        (
            "f(a=1,a=2);",
            Statement,
            &[5, 11, 0, 0, 45, 0, 49, 2, 1, 4, 54, 5, 49, 6, 1, 8, 54, 9],
        ),
        (
            "f(a=1,a=2);",
            Statement,
            &[5, 9, 63, 2, 45, 0, 49, 2, 1, 4, 54, 5, 49, 6, 1, 8, 54, 9],
        ),
    ] {
        let err = stub(reply)?
            .parse_expression(&tokenize(source)?, request)
            .unwrap_err();
        assert!(
            err.message.starts_with("invalid Laminar parser reply"),
            "{reply:?}: {err}"
        );
    }
    Ok(())
}

#[test]
fn rewrite_rules_match_rust_and_stop_at_the_closing_brace() -> anyhow::Result<()> {
    let parser = compile(PARSER)?;
    let frontend = Frontend {
        rewrites: Some(&|tokens| parser.parse_rewrite(tokens)),
        ..Frontend::new(&tokenize)
    };
    for source in [
        "rewrite r() { x => x; }",
        "rewrite where(bool: bool, dtype: f64,) { where() => dtype(rank(),); }",
        r#"rewrite nested(x: Tensor<[N, ceil_div(M+1, 2)], bf16>,
                w: weight Tensor<[N], BlockQuant<NVFP4,16>>, eps: f32, ok: bool) {
            f(a = 1, g(x, w, a = eps), h(a = true), b = "λ", c = -1.25, d = f16,
                q = BlockQuant<NVFP4>, size = ceil_div(N + 1, 2),)
                => f(a = 2, g(x, a = false))
                where dtype(x) == bf16 || rank(w) > 1 && max_abs_err <= 1e-4
                    || (dtype(w) != f32 || max_abs_err <= 3) && max_abs_err <= 1e-5;
        }"#,
        "rewrite compare() { x => x where
            (rank(x) == 0 || rank(x) != 1 || rank(x) <= 2)
            && ((rank(x) >= 3)) && (rank(x) < 4 || rank(x) > 5); }",
        "rewrite roles(x: act Tensor<[], u8>, y: out Tensor<[N], i8>, z: scratch Tensor<[2], int8>,
            a: state Tensor<[N], i32>, b: meta Tensor<[N], u32>) { y => z; }",
        "rewrite enc(a:f64,b:f32,c:bf16,d:f16,e:fp8_e4m3,f:int8,g:i8,h:mxfp8,
            i:nvfp4,j:int4_g32,k:int4_g64,l:u8,m:u16,n:i32,o:u32,p:i64,q:u64) { x => y; }",
    ] {
        let expected = parse_module_unresolved(source, None)?;
        let tokens = tokenize(&format!("{source} mod next;"))?;
        let (rule, count) = parser.parse_rewrite(&tokens)?;
        assert_eq!(count, tokens.len() - 4, "{source}");
        assert_eq!(rule, expected.rewrites[0], "{source}");
        let decorated = format!("#[doc(\"π\")] {source} rewrite next() {{ x => x; }}");
        assert_eq!(
            parse_module_unresolved_with_frontend(&decorated, None, frontend)?,
            parse_module_unresolved(&decorated, None)?,
            "{source}"
        );
    }
    Ok(())
}

#[test]
fn rewrite_errors_preserve_diagnostic_order_and_spans() -> anyhow::Result<()> {
    let parser = compile(PARSER)?;
    for tail in [
        "",
        "r",
        "r(",
        "r(x",
        "r(x:",
        "r(x: nonsense",
        "r(x: weight",
        "r(x: act f32",
        "r(x: bool ?",
        "r(x: weight Tensor<[2], invalid",
        "r(x: Tensor<[N], BlockQuant<BAD,",
        "r(x: Tensor<[N], BlockQuant<NVFP4,4294967296",
        "r(x: Tensor<[ceil_div(N 2",
        "r()",
        "r(){",
        "r(){ f(",
        "r(){ f(x,",
        "r(){ f(a b",
        "r(){ x",
        "r(){ x =>",
        "r(){ x => y",
        "r(){ x => y;",
        "r(){ x => f(a = -bad",
        "r(){ f(a = 1, g(a = 3), a = 2, ?",
        "r(){ x => f(g(z = 1,\n z = -1",
        "r(){ f(a = 1, a = BlockQuant<NVFP4,4294967296>)",
        "r(){ f(a = 1, a = -?",
        "r(){ f(a = BlockQuant<bad>, b = 1, b = 2)",
        "r(){ f(a = 1, a = ceil_div(",
        "r(){ f(g(), y, x = 1, x = 2, y, z",
        "r(){ x => y where",
        "r(){ x => y where 1",
        "r(){ x => y where mystery()",
        "r(){ x => y where (",
        "r(){ x => y where max_abs_err",
        "r(){ x => y where max_abs_err <= -1",
        "r(){ x => y where dtype",
        "r(){ x => y where dtype(",
        "r(){ x => y where dtype(x",
        "r(){ x => y where dtype(x) ==",
        "r(){ x => y where dtype(x) >",
        "r(){ x => y where dtype(x) == bad && ?",
        "r(){ x => y where rank(x) =",
        "r(){ x => y where rank(x) == 1.2",
        "r(){ x => y where rank(x) == 1 &&",
        "r(){ x => y where (rank(x) == 1;",
        "r(){ x => y where (rank(x) == 1 || rank(x) > 2) && (dtype(x) == bad ||",
    ] {
        let source = format!("rewrite /* λ */\n {tail}");
        let expected = parse_module_unresolved(&source, None).unwrap_err();
        assert_eq!(
            parser.parse_rewrite(&tokenize(&source)?).unwrap_err(),
            expected,
            "{tail}"
        );
    }
    Ok(())
}

#[test]
fn malformed_rewrite_replies_are_terminal() -> anyhow::Result<()> {
    let plain = "rewrite r(){ x => y; }";
    let call = "rewrite r(){ f() => y; }";
    let guard = "rewrite r(){ x => y where rank(x) > 1 && max_abs_err <= 0; }";
    let cases: &[(&str, &[u32])] = &[
        (plain, &[5, 10, 0, 0, 55, 1, 57, 5, 59, 6, 57, 7]),
        (plain, &[6, 10, 0, 1, 55, 1, 57, 5, 59, 6, 57, 7]),
        (plain, &[6, 10, 63, 10]),
        (plain, &[6, 10, 90, 10]),
        (plain, &[6, 10, 0, 0, 55, 1, 57, 5, 59, 6, 57]),
        (plain, &[6, 10, 0, 0, 55, 1, 57, 5, 59, 6, 57, u32::MAX]),
        (plain, &[6, 10, 0, 0, 55, 1, 57, 5, 59, 6, 57, 7, 57, 7]),
        (call, &[6, 12, 0, 0, 55, 1, 45, 5, 59, 8, 57, 9]),
        (call, &[6, 12, 0, 0, 55, 1, 45, 5, 58, 6, 59, 8, 57, 9]),
        (
            guard,
            &[
                6, 21, 0, 0, 55, 1, 57, 5, 59, 6, 57, 7, 60, 8, 63, 9, 61, 16, 65, 15,
            ],
        ),
        (
            guard,
            &[
                6, 21, 0, 0, 55, 1, 57, 5, 59, 6, 57, 7, 60, 8, 63, 9, 61, 16, 64, 14,
            ],
        ),
        (
            guard,
            &[
                6, 21, 0, 0, 55, 1, 57, 5, 59, 6, 57, 7, 60, 8, 63, 9, 61, 16,
            ],
        ),
        (
            guard,
            &[
                6, 21, 0, 0, 55, 1, 57, 5, 59, 6, 57, 7, 60, 8, 63, 9, 64, 15,
            ],
        ),
        (
            guard,
            &[
                6, 21, 0, 0, 55, 1, 57, 5, 59, 6, 57, 7, 60, 8, 63, 9, 63, 9, 64, 15,
            ],
        ),
        (
            guard,
            &[6, 21, 0, 0, 55, 1, 57, 5, 59, 6, 57, 7, 60, 8, 63, u32::MAX],
        ),
        (
            guard,
            &[6, 21, 0, 0, 55, 1, 57, 5, 59, 6, 57, 7, 60, 8, 63, 19],
        ),
    ];
    for &(source, reply) in cases {
        let err = stub(reply)?.parse_rewrite(&tokenize(source)?).unwrap_err();
        assert!(
            err.message.starts_with("invalid Laminar parser reply"),
            "{reply:?}: {err}"
        );
    }
    Ok(())
}

#[test]
fn malformed_definition_replies_are_terminal() -> anyhow::Result<()> {
    let function = "fn f() {}";
    let codec = "codec C { storage: f32 }";
    let cases: &[(&str, &[u32])] = &[
        (function, &[6, 6, 0, 0]),
        (function, &[7, 6, 0, 1]),
        (function, &[7, 6, 28, 6]),
        (function, &[7, 6, 23, 0]),
        (function, &[7, 6, 0, 0, 66, 0, 69, 0, 72, 1, 84, 4, 85]),
        (function, &[7, 6, 0, 0, 66, 0, 70, 0, 72, 1, 84, 4, 85, 5]),
        (
            function,
            &[7, 6, 0, 0, 66, 0, 69, 0, 72, 1, 84, 4, 85, u32::MAX],
        ),
        (
            function,
            &[7, 6, 0, 0, 66, 0, 69, 0, 72, 1, 84, 4, 85, 5, 66, 6],
        ),
        (
            "fn f() { { } }",
            &[7, 7, 0, 0, 66, 0, 69, 0, 72, 1, 84, 4, 85, 6],
        ),
        (
            "fn f() {} fn g() {}",
            &[7, 12, 0, 0, 66, 0, 69, 0, 72, 1, 84, 4, 85, 11],
        ),
        (
            "fn f(x: f32) {}",
            &[
                7, 9, 0, 0, 66, 0, 69, 0, 72, 1, 73, 3, 76, 5, 82, 7, 84, 7, 85, 8,
            ],
        ),
        (
            codec,
            &[7, 7, 0, 0, 66, 0, 86, 0, 72, 1, 84, 2, 88, 3, 93, 5, 85, 6],
        ),
        (
            codec,
            &[7, 7, 0, 0, 66, 0, 86, 0, 72, 1, 84, 2, 87, 3, 92, 6, 85, 6],
        ),
        (codec, &[7, 7, 0, 0, 66, 0, 86, 0, 72, 1, 84, 2, 85, 6]),
    ];
    for &(source, reply) in cases {
        let parser = stub(reply)?;
        let frontend = Frontend {
            definitions: Some(&|input, request| parser.parse_definition(input, request)),
            ..Frontend::new(&tokenize)
        };
        let err = parse_module_unresolved_with_frontend(source, None, frontend).unwrap_err();
        assert!(
            err.message.starts_with("invalid Laminar parser reply"),
            "{source} {reply:?}: {err}"
        );
    }
    Ok(())
}

fn reject_generic_reply(source: &str, reply: &[u32]) -> anyhow::Result<()> {
    let parser = stub(reply)?;
    let frontend = Frontend {
        generics: Some(&|input, request| parser.parse_generic(input, request)),
        ..Frontend::new(&tokenize)
    };
    let err = parse_module_unresolved_with_frontend(source, None, frontend).unwrap_err();
    assert!(
        err.message.starts_with("invalid Laminar parser reply"),
        "{source} {reply:?}: {err}"
    );
    Ok(())
}

#[test]
fn malformed_generic_replies_are_terminal() -> anyhow::Result<()> {
    let template = "kernel K<T: dtype> {}";
    let cases: &[(&str, &[u32])] = &[
        (template, &[7, 9, 0, 0]),
        (template, &[8, 9, 0, 1]),
        (template, &[8, 9, 48, 9]),
        (template, &[8, 9, 2, 4]),
        (
            template,
            &[8, 9, 0, 0, 97, 0, 72, 1, 73, 3, 98, 5, 84, 7, 85],
        ),
        (
            template,
            &[8, 9, 0, 0, 97, 0, 72, 1, 73, 3, 98, 5, 84, 7, 85, u32::MAX],
        ),
        (
            template,
            &[8, 9, 0, 0, 97, 0, 72, 1, 73, 3, 98, 5, 84, 7, 85, 8, 97, 9],
        ),
        (
            template,
            &[8, 9, 0, 0, 97, 0, 72, 1, 73, 3, 99, 5, 84, 7, 85, 8],
        ),
        (
            "kernel K<T: dtype> {} kernel B<U: dtype> {}",
            &[8, 18, 0, 0, 97, 0, 72, 1, 73, 3, 98, 5, 84, 7, 85, 17],
        ),
        (
            "export K<f(1)>;",
            &[
                8, 9, 0, 0, 66, 0, 115, 0, 72, 1, 102, 3, 109, 3, 104, 5, 103, 7, 117, 8,
            ],
        ),
        (
            "export K<f(1)>;",
            &[
                8, 9, 0, 0, 66, 0, 115, 0, 72, 1, 102, 3, 104, 5, 110, 6, 103, 7, 117, 8,
            ],
        ),
        (
            "comptime if true {}",
            &[
                8, 5, 0, 0, 66, 0, 71, 0, 119, 1, 102, 2, 106, 2, 103, 3, 84, 3, 85, 3,
            ],
        ),
        (
            "for comptime x in [] {}",
            &[
                8, 8, 0, 0, 66, 0, 118, 0, 121, 2, 124, 3, 127, 4, 126, 5, 84, 6, 85, 7,
            ],
        ),
    ];
    for &(source, reply) in cases {
        reject_generic_reply(source, reply)?;
    }

    // Vary the postfix operands and expression boundary inside a valid export.
    for tail in [
        &[104, 3, 104, 5, 112, 4, 103, u32::MAX, 117, 7][..],
        &[104, 3, 104, 5, 112, 4, 103, 6, 117, 6],
        &[104, 5, 104, 3, 112, 4, 103, 6, 117, 7],
        &[104, 3, 112, 4, 103, 6, 117, 7],
        &[104, 3, 104, 5, 103, 6, 117, 7],
        &[104, 3, 104, u32::MAX, 112, 4, 103, 6, 117, 7],
    ] {
        let mut reply = vec![8, 8, 0, 0, 66, 0, 115, 0, 72, 1, 102, 3];
        reply.extend_from_slice(tail);
        reject_generic_reply("export K<1 + 2>;", &reply)?;
    }
    Ok(())
}

#[test]
fn malformed_graph_definition_replies_are_terminal() -> anyhow::Result<()> {
    let source = "graph g() -> () { return x; }";
    let reply = [
        9, 12, 0, 0, 72, 1, 131, 2, 42, 4, 138, 7, 84, 7, 136, 8, 137, 9, 44, 9, 138, 11, 85, 11,
    ];
    let aliases = std::collections::BTreeMap::new();
    let (graph, consumed) = stub(&reply)?.parse_graph_definition(&tokenize(source)?, &aliases)?;
    assert_eq!(consumed, 12);
    assert_eq!(graph.name, "g");
    assert_eq!(graph.return_values, ["x"]);

    let reject = |source: &str, words: &[u32]| -> anyhow::Result<()> {
        let err = stub(words)?
            .parse_graph_definition(&tokenize(source)?, &aliases)
            .unwrap_err();
        assert!(
            err.message.starts_with("invalid Laminar parser reply"),
            "{source} {words:?}: {err}"
        );
        Ok(())
    };
    // Corrupt the header, segment boundaries, and nested event offsets.
    for (index, value) in [
        (0, 8),
        (1, 13),
        (2, 90),
        (3, 3),
        (5, 0),
        (7, 1),
        (9, 1),
        (9, 8),
        (10, 139),
        (11, u32::MAX),
        (11, 8),
        (13, 8),
        (15, 7),
        (17, 8),
        (19, 8),
        (19, 10),
        (21, 12),
        (23, 9),
    ] {
        let mut words = reply;
        words[index] = value;
        reject(source, &words)?;
    }
    for end in [9, 10, 20, 22, 23] {
        reject(source, &reply[..end])?;
    }
    let mut trailing = reply.to_vec();
    trailing.extend_from_slice(&[85, 11]);
    reject(source, &trailing)?;
    reject("graph g() -> () { return x, }", &reply)?;
    reject("graph g() -> () { let x; }", &reply)?;
    reject("graph g() -> () ( return x; )", &reply)?;
    // A duplicate return must follow a complete return. A missing return
    // cannot follow one, and unreachable statements must match the keyword.
    for (end, site, issue) in [(14, 8, 88), (22, 11, 89), (22, 11, 87)] {
        let mut words = reply;
        words[1..4].copy_from_slice(&[site, issue, site]);
        reject(source, &words[..end])?;
    }
    Ok(())
}
