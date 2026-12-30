//! Compare memory statements and first diagnostics before specialization.

use std::cell::RefCell;

use laminar_core::lang::{
    lexer::tokenize,
    parser::{
        BlockMemoryRequest,
        BlockMemoryRequest::{Assign, AsyncCopy, AtomicAdd, IndexedStore, Store, VecStore},
        Frontend, parse_module_unresolved, parse_module_unresolved_with_frontend,
    },
};
use laminar_runtime::host::WordExecutable;

mod parser_support;
use parser_support::{PARSER, compile};

fn compare(parser: &WordExecutable, body: &str, valid: bool) -> Vec<BlockMemoryRequest> {
    let src = format!(
        "kernel k(act x: u32, out y: u32, param n: u32) {{
            block {{
                shared s: [u32; 128];
                let mut i: u32 = tid_x();
                {body}
            }}
        }}"
    );
    let file = Some("block_memory.lam");
    let expected = parse_module_unresolved(&src, file);
    assert_eq!(expected.is_ok(), valid, "{body}: {expected:?}");
    let requests = RefCell::new(Vec::new());
    let actual = parse_module_unresolved_with_frontend(
        &src,
        file,
        Frontend {
            blocks: Some(&|tokens, context| parser.parse_block(tokens, context)),
            block_bindings: Some(&|tokens, request| parser.parse_block_binding(tokens, request)),
            block_exprs: Some(&|tokens| parser.parse_block_expr(tokens)),
            block_flow: Some(&|tokens, request| parser.parse_block_flow(tokens, request)),
            block_memory: Some(&|tokens, request| {
                requests.borrow_mut().push(request);
                parser.parse_block_memory(tokens, request)
            }),
            ..Frontend::new(&tokenize)
        },
    );
    assert_eq!(actual, expected, "{body}");
    let requests = requests.into_inner();
    assert!(!requests.is_empty(), "{body}");
    requests
}

#[test]
fn uniform_and_lane_writes_keep_access_scope_and_statement_order() -> anyhow::Result<()> {
    let parser = compile(PARSER)?;
    let body = r"
        async_copy(s[i], x[i << 1u], 4);
        async_commit();
        async_wait(0);
        i = tid_x();
        s[i] = x[i] + 1u;
        atomic_add(shared, s[i >> 2u], 1u) -> i;
        store<u32>(global, y, i, s[i]);
        vec_store<u32x4>(y, i, vec_load<u32x4>(x, i));
        lane_if (tid_x() == 0u) {
            local tmp: [u32; 2];
            i = x[n] & 0xFFu32;
            tmp[0] = s[i];
            store<u32>(shared, s, 0, tmp[0]);
            atomic_add(global, y[i], tmp[0],);
            vec_store<u32x2>(y, i, vec_load<u32x2>(x, i),);
        }
    ";
    assert_eq!(
        compare(&parser, body, true),
        [
            AsyncCopy,
            Assign,
            IndexedStore,
            AtomicAdd,
            Store,
            VecStore,
            Assign,
            IndexedStore,
            Store,
            AtomicAdd,
            VecStore,
        ]
    );
    Ok(())
}

#[test]
fn options_preserve_aliases_overrides_and_trailing_commas() -> anyhow::Result<()> {
    let parser = compile(PARSER)?;
    for body in [
        "store<u32>(Global, y, i, n, scope=disjoint_per_lane, align=static(2 * 2usize),);",
        "store<u32>(Shared, s, i, n, scope=single, scope=cross_warp, align=unaligned);",
        "store<u32>(shared, s, i, n, scope=cross, scope=single_thread);",
        r#"store<u32>(global, y, i, n, align=runtime(8, "ok"), scope=disjoint);"#,
        r#"vec_store<u32x4>(y, i, vec_load<u32x4>(x, n), label="a", label="b", align=unaligned);"#,
        r#"async_copy(s[i], x[i + 1], (2u32 + 2u64) * 4usize, align=runtime(16, "ready"), label="a",);"#,
        "async_copy(s[i], x[n], 16, align=static(4), align=unaligned,);",
        "atomic_add(global, y[i], if i < n { x[i] } else { 0u },) -> i;",
        "let mut store = i; store = (n << 3) >> 1; y[store] = n;",
    ] {
        compare(&parser, body, true);
    }
    Ok(())
}

#[test]
fn invalid_statements_keep_the_first_error_and_span() -> anyhow::Result<()> {
    let parser = compile(PARSER)?;
    for body in [
        "i = ;",
        "lane_if true { i = x[n] }",
        "y[n + ] = x[i];",
        "y[n = x[i];",
        "y[n] x[i];",
        "y[n] = x[i] + ?;",
        "atomic_add global, y[i], n);",
        "atomic_add(0, y[i], n);",
        "atomic_add(global, 0[i], n);",
        "atomic_add(global, y, n);",
        "atomic_add(global, y[i] n);",
        "atomic_add(global, y[i], n,,);",
        "atomic_add(global, y[i], n) -> ;",
        "store<>(global, y, i, n);",
        "store<<>(global, y, i, n);",
        "store<u32>>(global, y, i, n);",
        "vec_store<<>(y, i, n);",
        "vec_store<u32x4>>(y, i, n);",
        "store<u32(global, y, i, n);",
        "store<u32>(0, y, i, n);",
        "store<u32>(global, 0, i, n);",
        "store<u32>(global, y, i);",
        "store<u32>(global, y, i, n, scope=);",
        "store<u32>(global, y, i, n, scope=bad);",
        "store<u32>(global, y, i, n, label=1);",
        "store<u32>(global, y, i, n, align=static(2 / 0), scope=bad);",
        "store<u32>(global, y, i, n, align=runtime(16, 0));",
        "store<u32>(global, y, i, n, align=static(4u8));",
        "vec_store(u32, y, i, n);",
        "vec_store<u32x4>(0, i, n);",
        "vec_store<u32x4>(y, i, n, scope=single);",
        "vec_store<u32x4>(y, i, n, align=unknown);",
        "vec_store<u32x4>(y, i, n, label 1);",
        "vec_store<u32x4>(y, i, n, label=1);",
        "async_copy(0[i], x[n], 16);",
        "async_copy(s[i], 0[n], 16);",
        "async_copy(s[i], x[n], );",
        "async_copy(s[i], x[n], 4, 1);",
        "async_copy(s[i], x[n], 2\nu32);",
        "async_copy(s[i], x[n], 16, label=);",
        "async_copy(s[i], x[n], 16, align=runtime(8));",
        "async_copy(s[i], x[n], 16,); lane_if true { async_copy(s[i], x[n], 16); }",
        // Indexed and vector stores look up their buffer immediately.
        "missing[?] = x[i];",
        "vec_store<u32x4>(missing, ?, ?);",
        // Atomics defer lookup until the whole statement is complete.
        "atomic_add(shared, missing[i], 1) -> i;",
        "atomic_add(shared, missing[i], 1) -> ?;",
        "atomic_add(shared, missing[i], 1)",
        "atomic_add(invalid, missing[?], ?);",
        "store<bad>(invalid, y, ?, ?);",
        "vec_store<u32x3>(missing, ?, ?);",
        "async_copy(s[i], x[n], 2 - 3, ?);",
        "lane_if true { y[n] = x[0] as bad + ?; }",
    ] {
        compare(&parser, body, false);
    }
    Ok(())
}

#[test]
fn expressions_and_constants_cross_token_windows() -> anyhow::Result<()> {
    let parser = compile(PARSER)?;
    for width in [16, 32, 64, 128] {
        // Split the shift operator, then the integer and its suffix.
        let sum = "1 + ".repeat(width / 2 - 2);
        let body = format!("y[{sum}n << 1u] = n; i = n;");
        assert_eq!(compare(&parser, &body, true), [IndexedStore, Assign]);
        let sum = "1 + ".repeat(width / 2 - 7);
        let copy = format!("async_copy(s[i], x[n], ({sum}4");
        compare(&parser, &format!("{copy}usize), align=static(4));"), true);
        compare(&parser, &format!("{copy} / 0), label=1);"), false);
    }
    Ok(())
}
