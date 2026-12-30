//! Exercise saved frontend passes through the file-based kernel commands.
use std::{fs, path::Path, process::Command};

use laminar_runtime::host::{CPU_USES_KEEL, LEXER_SOURCE as SOURCE, PARSER_SOURCE};

const LEXER: [&str; 2] = ["--lexer-bytecode", "lexer.json"];
const PARSER: [&str; 2] = ["--parser-bytecode", "parser.json"];
// These stubs implement fragment requests only. Version 10 selects a grammar first.
const PRE_ROUTING_VERSIONS: std::ops::RangeInclusive<u32> = 1..=9;
const KERNEL: &str = r##"#[doc("Example λ")]
#[entry("demo_entry")]
#[occupancy(min_blocks = 1, max_regs = none, max_spills = 0, max_smem = 0, smem_carveout = none)]
#[pdl(enabled = false, wait_after_preload = false, trigger = early_stage(0))]
kernel demo<N: dim = 64>(
    act(const, col_major) x: Tensor<[N], f32>,
    param scale: f32,
    out(mut, row_major) y: f32[N],
    param n: "uint32_t",
) {
    uses common;
    schedule { threads: 64, tile: (1, 1, 64), }
    intrinsic cuda(min_sm = 80, pdl = off) {
        body r#"    if (threadIdx.x < n) y[threadIdx.x] = scale * x[threadIdx.x];"#;
    }
}
"##;
const PRELUDE: &str = "prelude cuda common { \"// common\"; }\n";
const DEFINITIONS: &str = r#"#[doc("π scale")]
comptime fn width(n: u32) -> u32 { n * 2 }
fn bias(x: f32) -> f32 { x + 1.0 }
uniform fn stage(x: &mut shared<f32>, tile: &mut Frag<f32, 4 + 4, 8>) { sync(); }
#[doc("Nested λ")]
codec Packed {
    storage: u32,
    group_size: width(16),
    elems_per_word: 4,
    companions: (meta scales: f32,),
    #[doc("inner")]
    fn decode(x: f32) -> f32 { if true { bias(x) } else { x } }
}
"#;
const GENERICS: &str = r#"#[doc("Add {K} offsets on {T}")]
kernel offset<T: dtype, comptime K: u32 = 1>(
    act x: T,
    out y: T,
    param n_elems: u32,
) {
    map idx in 0..n_elems {
        let mut v = x[idx];
        comptime for step in 0..K {
            v = v + f32(step);
        }
        y[idx] = v;
    }
}

for comptime (T, K) in [(f32, 1), (bf16, 2)] {
    comptime if K > 0 {
        export offset<T, K> as "offset_{T}_{K}";
    }
}
"#;
const GRAPH: &str = "type Rows<N> = Tensor<[ceil_div(N + 1, 2), 8], bf16>;
#[doc(\"Graph λ\")]
graph sum<N: dim = 15>(x: act Rows<N>, y: Rows<N>, w: weight Tensor<[8], bf16>) -> (Rows<N>, Tensor<[ceil_div(N + 1, 2), 8], bf16>) {
    type Output = Rows<N>;
    let h = rms_norm(x, w, eps = 1e-6, one_plus_weight = true);
    let result: Output = h + y;
    return (result, y);
}
#[doc(\"Fusion λ\")]
rewrite fuse(x: Tensor<[B, H], bf16>, y: Tensor<[B, H], bf16>, w: weight Tensor<[H], bf16>, eps: f32) {
    add(y, rms_norm(x, w, eps = eps, one_plus_weight = true))
        => post_norm_add_rmsnorm(y, x, w, eps = eps)
        where max_abs_err <= 1e-2 && (dtype(x) == bf16 || rank(y) >= 2);
}
";

fn cli(dir: &Path, args: &[&str], success: bool) -> String {
    let result = Command::new(env!("CARGO_BIN_EXE_laminar"))
        .current_dir(dir)
        .env_remove("LAMINAR_STDLIB_PATH")
        .args(args)
        .output()
        .unwrap();
    let stderr = String::from_utf8(result.stderr).unwrap();
    assert_eq!(result.status.success(), success, "{args:?} {stderr}");
    if success {
        String::from_utf8(result.stdout).unwrap()
    } else {
        assert!(result.stdout.is_empty(), "{args:?}");
        stderr
    }
}

fn save(dir: &Path, name: &str, source: &str, args: &[&str]) -> anyhow::Result<()> {
    fs::write(dir.join("pass.lam"), source)?;
    let mut cmd = vec!["host", "pass.lam", "--emit-bytecode"];
    cmd.extend(args);
    fs::write(dir.join(name), cli(dir, &cmd, true))?;
    Ok(())
}

fn save_parser(path: &Path, source: &str, version: u32) -> anyhow::Result<()> {
    let parser = source.replace("VERSION", &version.to_string());
    save(path, "parser.json", &parser, &[])
}

#[test]
fn saved_lexer_matches_kernel_commands() -> anyhow::Result<()> {
    let dir = tempfile::tempdir()?;
    let path = dir.path();
    save(
        path,
        "compiler.json",
        include_str!("../../../examples/host/bootstrap.lam"),
        &[],
    )?;
    save(
        path,
        "lexer.json",
        SOURCE,
        &["--compiler-bytecode", "compiler.json"],
    )?;
    save(
        path,
        "parser.json",
        PARSER_SOURCE,
        &["--compiler-bytecode", "compiler.json"],
    )?;
    save(
        path,
        "verify.json",
        include_str!("../../../host/compiler/verify.lam"),
        &[],
    )?;
    let mut check = vec!["check", "demo.lam", "--arch", "sm80"];
    fs::write(path.join("demo.lam"), KERNEL)?;
    fs::write(path.join("demo_common.lam"), PRELUDE)?;
    let expected = cli(path, &check, true);
    assert!(expected.contains("ok: kernel demo"));
    check.extend(LEXER);
    check.extend(["--verifier-bytecode", "verify.json"]);
    if CPU_USES_KEEL {
        save(
            path,
            "keel.json",
            include_str!("../../../host/compiler/keel.lam"),
            &[],
        )?;
        check.extend(["--lowerer-bytecode", "keel.json"]);
    }
    assert_eq!(cli(path, &check, true), expected);
    check.extend(PARSER);
    assert_eq!(cli(path, &check, true), expected);
    let fmt = ["fmt", "demo.lam"];
    let formatted = cli(path, &fmt, true);
    assert_ne!(formatted, KERNEL);
    assert_eq!(cli(path, &[fmt, LEXER].concat(), true), formatted);
    assert_eq!(cli(path, &[fmt, LEXER, PARSER].concat(), true), formatted);
    let check_fmt = ["fmt", "--check", "demo.lam"];
    let saved = [&check_fmt[..], &LEXER, &PARSER].concat();
    assert_eq!(cli(path, &saved, false), cli(path, &check_fmt, false));
    fs::write(path.join("demo.lam"), formatted)?;
    cli(path, &saved, true);
    // Exercise the graph grammar in the snapshot built by the saved compiler.
    fs::write(path.join("demo.lam"), GRAPH)?;
    let graph = cli(path, &["check", "demo.lam", "--arch", "sm80"], true);
    assert!(graph.contains("ok: graph sum"));
    assert_eq!(cli(path, &check, true), graph);
    assert_eq!(
        cli(path, &[fmt, LEXER, PARSER].concat(), true),
        cli(path, &fmt, true)
    );
    // The guard from the saved parser must also reach the type checker.
    fs::write(
        path.join("demo.lam"),
        GRAPH.replace("rank(y) >= 2", "rank(y) >= 3"),
    )?;
    let error = cli(path, &["check", "demo.lam", "--arch", "sm80"], false);
    assert!(error.contains("contradicts declared rank 2"), "{error}");
    assert_eq!(cli(path, &check, false), error);
    // The codec evaluates its group size through the preceding comptime function.
    fs::write(path.join("demo.lam"), DEFINITIONS)?;
    let definitions = cli(path, &["check", "demo.lam", "--arch", "sm80"], true);
    assert!(definitions.contains("ok: codec Packed (storage=u32, group_size=32"));
    assert!(definitions.contains("companions=1, methods=1"));
    assert_eq!(cli(path, &check, true), definitions);
    assert_eq!(
        cli(path, &[fmt, LEXER, PARSER].concat(), true),
        cli(path, &fmt, true)
    );
    fs::write(path.join("demo.lam"), GENERICS)?;
    let expanded = cli(path, &["check", "demo.lam", "--arch", "sm80"], true);
    assert!(expanded.contains("ok: kernel offset_f32_1"), "{expanded}");
    assert!(expanded.contains("ok: kernel offset_bf16_2"), "{expanded}");
    assert_eq!(cli(path, &check, true), expanded);
    assert_eq!(cli(path, &[fmt, LEXER, PARSER].concat(), true), GENERICS);
    fs::write(path.join("demo.lam"), "// λ\n@\n")?;
    let bad = ["check", "demo.lam"];
    assert_eq!(
        cli(path, &[bad, LEXER].concat(), false),
        cli(path, &bad, false)
    );
    Ok(())
}

#[test]
fn saved_parser_follows_modules_and_preserves_diagnostics() -> anyhow::Result<()> {
    let dir = tempfile::tempdir()?;
    let path = dir.path();
    save(path, "lexer.json", SOURCE, &[])?;
    save(path, "parser.json", PARSER_SOURCE, &[])?;
    fs::create_dir(path.join("sub"))?;
    fs::write(path.join("demo.lam"), format!("mod child;\n{KERNEL}"))?;
    fs::write(path.join("child.lam"), "import \"sub/common.lam\";")?;
    let leaf = path.join("sub/common.lam");
    fs::write(&leaf, format!("{PRELUDE}{DEFINITIONS}{GRAPH}{GENERICS}"))?;
    let check = ["check", "demo.lam"];
    let saved = [check, LEXER, PARSER].concat();
    let expected = cli(path, &check, true);
    assert!(expected.contains("ok: graph sum"));
    assert!(expected.contains("ok: kernel offset_bf16_2"));
    assert_eq!(cli(path, &saved, true), expected);
    let fmt = ["fmt", "demo.lam", "child.lam", "sub/common.lam"];
    let saved_fmt = [&fmt[..], &LEXER, &PARSER].concat();
    assert_eq!(cli(path, &saved_fmt, true), cli(path, &fmt, true));
    for source in [
        "mod 7;",
        "import bad;",
        "prelude cuda common { \"a\" }",
        "prelude bad common { \"a\"; }",
        "#[doc(\"orphan\")]",
        "#[doc(\"invalid\")] uniform codec Bad {}",
        "#[doc(\"bad\")] #[nested([1, 2])] kernel k<T: dtype, T: dtype>() {}",
        "comptime for x in [1] {}",
        "for",
        "type Rows<N, N> = Tensor<[N], bf16>;",
        "type Rows<N> = Tensor<[ceil_div(N + , 2)], bf16>;",
        "type Rows<N> = Missing<N>;",
        "#[pdl(trigger = early_stage(256))] kernel k",
        "#[occupancy(min_blocks = 1, min_blocks = 2)] kernel k",
        "kernel k(act(unknown) x: f32)",
        "kernel k(param n: 42)",
        "graph g<N: dim = bad>",
        "graph g(x: Missing, y: Tensor<[4], >",
        "type W = weight Tensor<[8], f32>; graph g() -> (W, 1",
        "graph g() -> () { let (x: Missing, 1",
        "graph g() -> () { return (x, 1",
        "graph g() -> () { let y = x * ;",
        "graph g() -> () { let y = f(x, eps = 1, eps = 2, bad = );",
        "graph g() -> () { let y = f(x, dtype = BlockQuant<NVFP4, 4294967296,",
        "graph g() -> () { type R = Tensor<[8], f32>; type R = Missing; }",
        "graph g() -> () { return (); let x = ; }",
        "graph g() -> () { return (); return (1); }",
        "graph g() -> () { type R = Tensor<[8], f32>; }",
        "rewrite r() { f(x, eps = -) => g(x); }",
        "rewrite r() { f(x) => g(x, k = ceil_div(N, )); }",
        "rewrite r(x: weight Tensor<[4], bf16>) { f(g(x, k = 1, k = 2)) => x; }",
        "rewrite r() { x => y where dtype(x) == bf16 && rank(y) = 1; }",
        "#[doc(\"first\")]\n#[doc(\"second\")]\nfn item() {}",
        "fn f(x: f32, x: u32) { sync(); }",
        "uniform fn f(x: &mut Frag<f32, 256, 8>) {}",
        "comptime fn f(x: u32) { x }",
        "codec A { storage: u32, group_size: 4 / 0, broken: }",
        "codec A { storage: u32, fn decode() { sync(); } }",
        "codec A { storage: u32, fn decode() { if true { } }",
        "kernel demo<T: dtype, T: dtype> {}",
        "kernel demo<T: dtype, comptime F: fn(&mut Frag<f16, 256, 8>)> {}",
        "for comptime () in [1] {}",
        "comptime if true { export missing<if 1 { 2 }>; }",
        "export missing<9223372036854775808, ?>;",
        "export missing<T> as ident();",
    ] {
        fs::write(&leaf, source)?;
        let expected = cli(path, &check, false);
        assert!(expected.contains("sub/common.lam"), "{source}: {expected}");
        assert_eq!(cli(path, &saved, false), expected);
        let fmt = ["fmt", "sub/common.lam"];
        assert_eq!(
            cli(path, &[fmt, LEXER, PARSER].concat(), false),
            cli(path, &fmt, false)
        );
    }
    Ok(())
}

#[test]
fn item_routing_starts_at_version_ten_and_fails_closed() -> anyhow::Result<()> {
    let dir = tempfile::tempdir()?;
    let path = dir.path();
    save(path, "lexer.json", SOURCE, &[])?;
    fs::write(
        path.join("root.lam"),
        format!("import \"child.lam\";\n{KERNEL}"),
    )?;
    fs::write(path.join("child.lam"), PRELUDE)?;
    // Module discovery succeeds for both files. Only the new routing request
    // fails, before Rust could process the valid prelude in the imported file.
    let parser = r"fn main(src: u8[N]) -> Result<u32[_]> {
        let mut out = Vec::new();
        if src[0] == 255 { ensure(src[1] != 21, 944)?; }
        out.push(VERSION)?;
        if src.len() > 1 {
            if src[1] == 105 {
                out.push(2)?;
                out.push(0)?;
                out.push(3)?;
            } else {
                out.push(3)?;
                out.push(0)?;
                out.push(7)?;
            }
            out.push(0)?;
        }
        Ok(out)
    }";
    // Older versions can format the prelude without any fragment requests.
    let fmt = ["fmt", "child.lam"];
    let expected = cli(path, &fmt, true);
    for version in PRE_ROUTING_VERSIONS {
        save_parser(path, parser, version)?;
        assert_eq!(cli(path, &[fmt, LEXER, PARSER].concat(), true), expected);
    }
    save_parser(path, parser, 10)?;
    let check = ["check", "root.lam"];
    cli(path, &check, true);
    for args in [check, fmt] {
        let error = cli(path, &[args, LEXER, PARSER].concat(), false);
        assert!(
            error.contains("child.lam") && error.contains("check 944 failed"),
            "{error}"
        );
    }
    Ok(())
}

#[test]
fn concrete_and_expanded_kernels_use_version_eleven() -> anyhow::Result<()> {
    let dir = tempfile::tempdir()?;
    let path = dir.path();
    save(path, "lexer.json", SOURCE, &[])?;
    fs::write(path.join("root.lam"), "mod child;")?;
    let child = path.join("child.lam");
    let custom = format!("{PRELUDE}{KERNEL}");
    // Keep the version 10 router active while rejecting both new requests.
    let legacy = PARSER_SOURCE
        .replacen("out.push(38)?;", "out.push(10)?;", 1)
        .replacen(
            "request = src[1];",
            "request = src[1]; ensure(request < 22, 945)?;",
            1,
        );
    save(path, "parser.json", &legacy, &[])?;
    let check = ["check", "root.lam"];
    for source in [&custom[..], GENERICS] {
        fs::write(&child, source)?;
        let expected = cli(path, &check, true);
        assert_eq!(cli(path, &[check, LEXER, PARSER].concat(), true), expected);
    }
    // With version 11, the error must surface even when only an expanded
    // template, rather than the source module, contains a concrete kernel.
    for request in [22, 23] {
        let parser = PARSER_SOURCE.replacen(
            "request = src[1];",
            &format!("request = src[1]; ensure(request != {request}, 946)?;"),
            1,
        );
        save(path, "parser.json", &parser, &[])?;
        for source in [&custom[..], GENERICS] {
            fs::write(&child, source)?;
            let error = cli(path, &[check, LEXER, PARSER].concat(), false);
            assert!(
                error.contains("child.lam") && error.contains("check 946 failed"),
                "{error}"
            );
            assert_eq!(
                error.contains("in exported kernel"),
                source == GENERICS,
                "{error}"
            );
        }
    }
    Ok(())
}

#[test]
fn scalar_domains_and_inlined_bodies_use_version_twelve() -> anyhow::Result<()> {
    let dir = tempfile::tempdir()?;
    let path = dir.path();
    save(path, "lexer.json", SOURCE, &[])?;
    let source = r"
fn bump(v: &mut f32) { v = v + 1.0; }
fn twice(v: f32) -> f32 { v * 2.0 }
kernel affine(act x: f32, out y: f32, param n: u32) {
    map i in 0..n {
        let mut v = twice(x[i]);
        bump(v);
        y[i] = v;
    }
}
kernel centered(act x: f32, out y: f32, param rows: u32, param cols: u32) {
    reduce_rows r in 0..rows, c in 0..cols {
        let v = x[r, c];
        y[r, c] = v - mean(v);
    }
}
";
    fs::write(path.join("root.lam"), source)?;
    let check = ["check", "root.lam"];
    let saved = [check, LEXER, PARSER].concat();
    let legacy = PARSER_SOURCE
        .replacen("out.push(38)?;", "out.push(11)?;", 1)
        .replacen(
            "request = src[1];",
            "request = src[1]; ensure(request < 24, 947)?;",
            1,
        );
    save(path, "parser.json", &legacy, &[])?;
    assert_eq!(cli(path, &saved, true), cli(path, &check, true));
    for request in 24..=27 {
        let parser = PARSER_SOURCE.replacen(
            "request = src[1];",
            &format!("request = src[1]; ensure(request != {request}, 948)?;"),
            1,
        );
        save(path, "parser.json", &parser, &[])?;
        let error = cli(path, &saved, false);
        assert!(error.contains("check 948 failed"), "{request} {error}");
    }
    Ok(())
}

#[test]
fn expanded_clauses_require_version_thirteen() -> anyhow::Result<()> {
    let dir = tempfile::tempdir()?;
    let path = dir.path();
    save(path, "lexer.json", SOURCE, &[])?;
    fs::write(path.join("root.lam"), "mod child;")?;
    fs::write(
        path.join("child.lam"),
        r"
        kernel copy<T: dtype>(act x: T, out y: T) {
            map i in 0..8 { y[i] = x[i]; }
            epilogue { quantize_out(T); }
            tune { threads in [32, 64] default 32; where threads >= target.subgroup_size; }
        }
        export copy<f32> as copy_f32;
        ",
    )?;
    let check = ["check", "root.lam"];
    let saved = [check, LEXER, PARSER].concat();
    let expected = cli(path, &check, true);
    assert!(expected.contains("ok: kernel copy_f32"));
    let legacy = PARSER_SOURCE
        .replacen("out.push(38)?;", "out.push(12)?;", 1)
        .replacen(
            "request = src[1];",
            "request = src[1]; ensure(request < 28, 949)?;",
            1,
        );
    save(path, "parser.json", &legacy, &[])?;
    assert_eq!(cli(path, &saved, true), expected);
    save(path, "parser.json", PARSER_SOURCE, &[])?;
    assert_eq!(cli(path, &saved, true), expected);
    for request in [28, 29] {
        let parser = PARSER_SOURCE.replacen(
            "request = src[1];",
            &format!("request = src[1]; ensure(request != {request}, 950)?;"),
            1,
        );
        save(path, "parser.json", &parser, &[])?;
        let error = cli(path, &saved, false);
        assert!(
            error.contains("check 950 failed")
                && error.contains("child.lam")
                && error.contains("in exported kernel"),
            "{request} {error}"
        );
    }
    Ok(())
}

#[test]
fn expanded_schedules_require_version_fourteen() -> anyhow::Result<()> {
    let dir = tempfile::tempdir()?;
    let path = dir.path();
    save(path, "lexer.json", SOURCE, &[])?;
    fs::write(path.join("root.lam"), "mod child;")?;
    fs::write(
        path.join("child.lam"),
        r"
        kernel copy<comptime N: u32>(act x: f32, out y: f32) {
            map i in 0..8 { y[i] = x[i]; }
            schedule { threads: N, tile: Tile<1, 1, N> }
        }
        kernel launch<comptime N: u32>() {
            block {}
            schedule { threads: N * 2; grid: [1, 1, 1] }
        }
        export copy<32> as copy32;
        export launch<32> as launch32;
        ",
    )?;
    let args = [
        "emit", "root.lam", "--arch", "cpu-neon", "--kernel", "copy32",
    ];
    let expected = cli(path, &args, true);
    let saved = [&args[..], &LEXER, &PARSER].concat();
    let legacy = PARSER_SOURCE
        .replacen("out.push(38)?;", "out.push(13)?;", 1)
        .replacen(
            "request = src[1];",
            "request = src[1]; ensure(request < 30, 951)?;",
            1,
        );
    save(path, "parser.json", &legacy, &[])?;
    assert_eq!(cli(path, &saved, true), expected);
    save(path, "parser.json", PARSER_SOURCE, &[])?;
    assert_eq!(cli(path, &saved, true), expected);
    for request in [30, 31] {
        let parser = PARSER_SOURCE.replacen(
            "request = src[1];",
            &format!("request = src[1]; ensure(request != {request}, 952)?;"),
            1,
        );
        save(path, "parser.json", &parser, &[])?;
        let error = cli(path, &saved, false);
        assert!(
            error.contains("check 952 failed")
                && error.contains("child.lam")
                && error.contains("in exported kernel"),
            "{request} {error}"
        );
    }
    Ok(())
}

#[test]
fn imported_descriptors_and_tile_expressions_require_version_fifteen() -> anyhow::Result<()> {
    let dir = tempfile::tempdir()?;
    let path = dir.path();
    save(path, "lexer.json", SOURCE, &[])?;
    fs::write(path.join("root.lam"), "mod child;")?;
    fs::write(
        path.join("child.lam"),
        r"
        kernel project<T: dtype, comptime N: u32>() {
            schedule { threads: 128, tile: (16,16,16), load: cached_ca, }
            tiled_gemm(m=16, n=N, k=32, weight=T, tile=(16,16,16)) {
                epilogue { relu(acc + N) }
            }
        }
        export project<f16,32> as project_f16;
        ",
    )?;
    let args = [
        "emit",
        "root.lam",
        "--arch",
        "cpu-neon",
        "--kernel",
        "project_f16",
    ];
    let saved = [&args[..], &LEXER, &PARSER].concat();
    let expected = cli(path, &args, true);
    let legacy = PARSER_SOURCE
        .replacen("out.push(38)?;", "out.push(14)?;", 1)
        .replacen(
            "request = src[1];",
            "request = src[1]; ensure(request < 32, 953)?;",
            1,
        );
    for source in [legacy.as_str(), PARSER_SOURCE] {
        save(path, "parser.json", source, &[])?;
        assert_eq!(cli(path, &saved, true), expected);
    }
    for request in [33, 38] {
        let parser = PARSER_SOURCE.replacen(
            "request = src[1];",
            &format!("request = src[1]; ensure(request != {request}, 954)?;"),
            1,
        );
        save(path, "parser.json", &parser, &[])?;
        let error = cli(path, &saved, false);
        assert!(
            error.contains("check 954 failed")
                && error.contains("child.lam")
                && error.contains("in exported kernel"),
            "{request} {error}"
        );
    }
    Ok(())
}

#[test]
fn imported_blocks_gate_saved_grammars_by_version() -> anyhow::Result<()> {
    let dir = tempfile::tempdir()?;
    let path = dir.path();
    save(path, "lexer.json", SOURCE, &[])?;
    fs::write(path.join("root.lam"), "mod child;")?;
    fs::write(
        path.join("child.lam"),
        r"
        uniform fn exchange_sync() { sync(cta, shared); return; }
        fn exchange_inc(x: f32) -> f32 { let value = x + 1.0; value }
        comptime fn capacity(n: u32) -> u32 { max(n, u32(!false)) + 0u }
        kernel exchange<comptime N: u32, comptime Step: fn(f32) -> f32 = exchange_inc>(act x: f32, out y: f32) {
            block {
                shared data: [f32; capacity(N)];
                shared tile: SharedTile<f32, 8, 8>;
                let view = TileView::from_global(x, rows = 8u, cols = 8u);
                copy_tile(tile, view.subtile(0u, 0u));
                exchange_sync();
                let mut sum: Frag<f32, 8, 8> = frag_zero();
                mma_accum(sum, tile, tile);
                let dest = TileView::from_global(y, 8u, 8u);
                frag_store(sum, dest.subtile(0u, 0u));
                frag_zero acc: frag<f32, 8, 8>;
                local scratch: [f32; 1];
                let i: u32 = tid_x();
                if_uniform (N > 0u) {
                    sync(cta, shared);
                }
                lane_if (i < N) {
                    let mut value = x[i];
                    value = Step(value);
                    scratch[0u] = value;
                    store<f32>(shared, data, i, scratch[0u], scope=disjoint);
                }
                sync(cta, shared);
                lane_if (i < N) { y[i] = data[i]; }
            }
            schedule { threads: N; }
        }
        for comptime lanes in 32..=32 { export exchange<lanes> as exchange_f32; }
        ",
    )?;
    let args = [
        "emit",
        "root.lam",
        "--arch",
        "cpu-neon",
        "--kernel",
        "exchange_f32",
    ];
    let saved = [&args[..], &LEXER, &PARSER].concat();
    let expected = cli(path, &args, true);
    // Older snapshots must never receive requests introduced after their version.
    for (version, limit) in [
        (15, 39),
        (16, 45),
        (17, 46),
        (18, 54),
        (19, 60),
        (20, 66),
        (21, 72),
        (22, 75),
        (23, 76),
        (24, 77),
    ]
    .into_iter()
    .chain((25..=33).map(|version| (version, version + 54)))
    // Versions 34 to 38 add operations to the last request.
    .chain([(34, 87), (35, 87), (36, 87), (37, 87), (38, 87)])
    {
        let source = PARSER_SOURCE
            .replacen("out.push(38)?;", &format!("out.push({version})?;"), 1)
            .replacen(
                "request = src[1];",
                &format!("request = src[1]; ensure(request < {limit}, 955)?;"),
                1,
            );
        save(path, "parser.json", &source, &[])?;
        assert_eq!(cli(path, &saved, true), expected, "version {version}");
    }
    for request in (39..=45).chain([
        48, 49, 54, 55, 57, 61, 66, 67, 68, 69, 70, 71, 72, 73, 74, 75, 76, 77, 78, 79, 80, 81, 82,
        83,
    ]) {
        let parser = PARSER_SOURCE.replacen(
            "request = src[1];",
            &format!("request = src[1]; ensure(request != {request}, 956)?;"),
            1,
        );
        save(path, "parser.json", &parser, &[])?;
        let error = cli(path, &saved, false);
        assert!(
            error.contains("check 956 failed")
                && error.contains("child.lam")
                // Specialization runs before the concrete kernel is parsed.
                && error.contains("in exported kernel") != matches!(request, 77 | 80..=83),
            "{request} {error}"
        );
    }
    Ok(())
}

#[test]
fn saved_type_checker_applies_from_version_31() -> anyhow::Result<()> {
    let dir = tempfile::tempdir()?;
    let path = dir.path();
    let graph =
        "graph g<B: dim = 1, H: dim = 8>(x: Tensor<[B, H], f32>, w: Tensor<[4 * H, H], f32>)
        -> Tensor<[B, H * 4], f32> { let y = linear(x, w); return y; }";
    fs::write(path.join("good.lam"), graph)?;
    fs::write(path.join("bad.lam"), graph.replace("[B, H * 4]", "[B, H]"))?;
    save(
        path,
        "lexer.json",
        include_str!("../../../host/compiler/lexer.lam"),
        &[],
    )?;
    let good = ["check", "good.lam"];
    let bad = ["check", "bad.lam"];
    let saved = |args: &[&'static str]| [args, &LEXER, &PARSER].concat();
    let checked = cli(path, &good, true);
    let mismatch = cli(path, &bad, false);
    assert!(mismatch.contains("expected `H`"), "{mismatch}");

    save(path, "parser.json", PARSER_SOURCE, &[])?;
    assert_eq!(cli(path, &saved(&good), true), checked);
    assert_eq!(cli(path, &saved(&bad), false), mismatch);

    let blocked = PARSER_SOURCE.replacen(
        "request = src[1];",
        "request = src[1]; ensure(request != 84, 957)?;",
        1,
    );
    save(path, "parser.json", &blocked, &[])?;
    let error = cli(path, &saved(&good), false);
    assert!(error.contains("check 957 failed"), "{error}");
    let older = blocked.replacen("out.push(38)?;", "out.push(30)?;", 1);
    save(path, "parser.json", &older, &[])?;
    assert_eq!(cli(path, &saved(&good), true), checked);
    Ok(())
}

#[test]
fn saved_rule_checker_applies_from_version_32() -> anyhow::Result<()> {
    let dir = tempfile::tempdir()?;
    let path = dir.path();
    let rewrite = "rewrite r(x: Tensor<[N], f32>, y: Tensor<[N], f32>) { add(x, y) => add(y, x); }";
    let kernel = "kernel k(act x: f32, out y: f32, param n: u32) {
        map i in 0..n { y[i] = x[i]; }
        tune { threads in [32, 64] default 64; where threads >= target.subgroup_size; }
    }";
    let bad = rewrite.replace("=> add(y, x)", "=> cast_quant(x, dtype = bf16)");
    for (name, good, bad, message) in [
        ("rewrite", rewrite, bad, "dtype mismatch"),
        (
            "tune",
            kernel,
            kernel.replace("subgroup_size", "subgroup"),
            "target.subgroup",
        ),
    ] {
        fs::write(path.join("good.lam"), good)?;
        fs::write(path.join("bad.lam"), bad)?;
        let checked = cli(path, &["check", "good.lam"], true);
        let error = cli(path, &["check", "bad.lam"], false);
        assert!(error.contains(message), "{error}");
        let saved = |file| [&["check", file][..], &LEXER, &PARSER].concat();
        save(
            path,
            "lexer.json",
            include_str!("../../../host/compiler/lexer.lam"),
            &[],
        )?;
        save(path, "parser.json", PARSER_SOURCE, &[])?;
        assert_eq!(cli(path, &saved("good.lam"), true), checked);
        assert_eq!(cli(path, &saved("bad.lam"), false), error);

        let blocked = PARSER_SOURCE.replacen(
            "request = src[1];",
            "request = src[1]; ensure(request != 85, 958)?;",
            1,
        );
        save(path, "parser.json", &blocked, &[])?;
        let stopped = cli(path, &saved("good.lam"), false);
        assert!(stopped.contains("check 958 failed"), "{name} {stopped}");
        let older = blocked.replacen("out.push(38)?;", "out.push(31)?;", 1);
        save(path, "parser.json", &older, &[])?;
        assert_eq!(cli(path, &saved("good.lam"), true), checked, "{name}");
    }
    Ok(())
}

#[test]
fn saved_scalar_checker_applies_from_version_33() -> anyhow::Result<()> {
    let dir = tempfile::tempdir()?;
    let path = dir.path();
    let good = "kernel scale<comptime S: u32>(act x: f32, out y: f32, param n: u32) {
        map i in 0..n { let mut v = x[i]; for j in 0..2 { v = v * S; } y[i] = v; }
    }
    export scale<2>;";
    fs::write(path.join("good.lam"), good)?;
    fs::write(path.join("bad.lam"), good.replace("y[i] = v;", "y[i] = j;"))?;
    let commands = ["check", "expand"];
    let expected = commands.map(|command| cli(path, &[command, "good.lam"], true));
    let errors = commands.map(|command| cli(path, &[command, "bad.lam"], false));
    for error in &errors {
        assert!(error.contains("undefined variable `j`"), "{error}");
    }
    let saved = |command, file| [&[command, file][..], &LEXER, &PARSER].concat();
    save(
        path,
        "lexer.json",
        include_str!("../../../host/compiler/lexer.lam"),
        &[],
    )?;
    save(path, "parser.json", PARSER_SOURCE, &[])?;
    assert_eq!(
        commands.map(|command| cli(path, &saved(command, "good.lam"), true)),
        expected
    );
    assert_eq!(
        commands.map(|command| cli(path, &saved(command, "bad.lam"), false)),
        errors
    );

    let blocked = PARSER_SOURCE.replacen(
        "request = src[1];",
        "request = src[1]; ensure(request != 86, 959)?;",
        1,
    );
    save(path, "parser.json", &blocked, &[])?;
    for command in commands {
        let stopped = cli(path, &saved(command, "good.lam"), false);
        assert!(stopped.contains("check 959 failed"), "{stopped}");
    }
    let older = blocked.replacen("out.push(38)?;", "out.push(32)?;", 1);
    save(path, "parser.json", &older, &[])?;
    assert_eq!(
        commands.map(|command| cli(path, &saved(command, "good.lam"), true)),
        expected
    );
    Ok(())
}

#[test]
fn saved_spec_checker_applies_from_version_35() -> anyhow::Result<()> {
    let dir = tempfile::tempdir()?;
    let path = dir.path();
    let good = "kernel s(act x: f32, act d: f32, state h: f32, out y: f32,
        param n: i32, param c: i32) {
        scan linear_recurrence(
            channels = c, rows = n, input = x, decay = d, state = h, output = y
        );
    }
    kernel c(act bias: f32) {
        contract dense_gemv(m = 4, k = 8, weight = f32, act = f32, out = f32)
        { epilogue { acc + load_scalar(bias, row) } }
    }
    kernel g(act bias: f32) {
        tiled_gemm(m = 16, n = 16, k = 16, tile = (16, 16, 16),
            weight = f32, act = f32, out = f32)
        { epilogue { acc + load_scalar(bias, elem) } }
    }
    kernel u { utility_desc(op = argmax, in_enc = f32, out_enc = u32); }";
    fs::write(path.join("good.lam"), good)?;
    fs::write(
        path.join("intrinsic.lam"),
        "kernel i(act x: f32, param n: u32) {
            schedule { threads: 32 }
            grid (4, 1, 1);
            intrinsic cpu { body r#\";\"#; }
        }",
    )?;
    fs::write(
        path.join("scan.lam"),
        good.replace("input = x", "input = z"),
    )?;
    fs::write(path.join("contract.lam"), good.replace("m = 4", "m = 0"))?;
    fs::write(path.join("gemm.lam"), good.replace("m = 16", "m = 0"))?;
    fs::write(
        path.join("utility.lam"),
        good.replace("in_enc = f32", "in_enc = bf16"),
    )?;
    let run = |file, options: &[&'static str], success| {
        cli(path, &[&["check", file], options].concat(), success)
    };
    let saved = [LEXER, PARSER].concat();
    let passing = ["good.lam", "intrinsic.lam"];
    let checked = passing.map(|file| run(file, &[], true));
    let files = ["scan.lam", "contract.lam", "gemm.lam", "utility.lam"];
    let errors = files.map(|file| run(file, &[], false));
    assert!(errors[0].contains("undeclared buffer `z`"), "{errors:?}");
    assert!(errors[1].contains("DenseGemv requires"), "{errors:?}");
    assert!(errors[2].contains("tiled_gemm `m` must be"), "{errors:?}");
    assert!(errors[3].contains("`argmax` requires"), "{errors:?}");
    save(
        path,
        "lexer.json",
        include_str!("../../../host/compiler/lexer.lam"),
        &[],
    )?;
    save(path, "parser.json", PARSER_SOURCE, &[])?;
    assert_eq!(passing.map(|file| run(file, &saved, true)), checked);
    assert_eq!(files.map(|file| run(file, &saved, false)), errors);

    // Operation 5 checks intrinsic kernels. The parser rejects invalid ones itself.
    for op in 1..=5 {
        let file = passing[usize::from(op == 5)];
        let blocked = PARSER_SOURCE.replacen(
            "request = src[1];",
            &format!("request = src[1]; if request == 86 {{ ensure(src[2] != {op}, 960)?; }}"),
            1,
        );
        save(path, "parser.json", &blocked, &[])?;
        let stopped = run(file, &saved, false);
        assert!(stopped.contains("check 960 failed"), "{op} {stopped}");
        // Version 34 has another layout for scans, so Rust checks its descriptors.
        let older = blocked.replacen("out.push(38)?;", "out.push(34)?;", 1);
        save(path, "parser.json", &older, &[])?;
        assert_eq!(passing.map(|file| run(file, &saved, true)), checked);
    }
    Ok(())
}

#[test]
fn saved_schedule_checker_applies_from_version_36() -> anyhow::Result<()> {
    let dir = tempfile::tempdir()?;
    let path = dir.path();
    let good = "kernel a { attention_desc(op = gqa_splitk, kv_enc = f16, num_kv_heads = 4); }
    kernel m { moe_desc(op = router_topk, top_k = 8, num_experts = 256); }
    kernel p(act x: f32, out y: f32, param n: u32) {
        schedule { threads: 64, tile: (1, 1, 1) }
        map i in 0..n { y[i] = x[i]; }
    }
    kernel u { utility_desc(op = argmax, in_enc = f32, out_enc = u32); }";
    fs::write(path.join("good.lam"), good)?;
    let files = ["heads.lam", "experts.lam", "threads.lam", "matrix.lam"];
    for (file, (from, to)) in files.into_iter().zip([
        ("num_kv_heads = 4", "num_kv_heads = 5"),
        ("top_k = 8", "top_k = 17"),
        ("threads: 64", "threads: 65"),
        ("threads: 64", "threads: 64, mma: cuda_wgmma_sm90"),
    ]) {
        assert!(good.contains(from), "{from}");
        fs::write(path.join(file), good.replace(from, to))?;
    }
    let run = |file, arch, options: &[&'static str], success| {
        let args: &[&str] = &["check", file, "--arch", arch];
        cli(path, &[args, options].concat(), success)
    };
    let saved = [LEXER, PARSER].concat();
    let checked = run("good.lam", "metal", &[], true);
    // The matrix instruction is valid on one target only. Its error comes after
    // the output for other kernels, so it needs the first kernel to be `p`.
    let matrix = fs::read_to_string(path.join("matrix.lam"))?;
    let start = matrix.find("kernel p").unwrap();
    let end = matrix.find("kernel u").unwrap();
    fs::write(path.join("matrix.lam"), &matrix[start..end])?;
    let hopper = run("matrix.lam", "cuda-sm90a", &[], true);
    let errors = files.map(|file| run(file, "metal", &[], false));
    for (error, message) in errors.iter().zip([
        "must be divisible by `num_kv_heads` (5)",
        "supports `top_k <= 16` (got 17)",
        "block_threads (65) must be a multiple of 32",
        "MmaInst::CudaWgmmaSm90 is unsupported on Metal",
    ]) {
        assert!(error.contains(message), "{error}");
    }
    save(
        path,
        "lexer.json",
        include_str!("../../../host/compiler/lexer.lam"),
        &[],
    )?;
    save(path, "parser.json", PARSER_SOURCE, &[])?;
    assert_eq!(run("good.lam", "metal", &saved, true), checked);
    assert_eq!(run("matrix.lam", "cuda-sm90a", &saved, true), hopper);
    assert_eq!(files.map(|file| run(file, "metal", &saved, false)), errors);

    for op in [4, 6, 7, 8] {
        let blocked = PARSER_SOURCE.replacen(
            "request = src[1];",
            &format!("request = src[1]; if request == 86 {{ ensure(src[2] != {op}, 960)?; }}"),
            1,
        );
        save(path, "parser.json", &blocked, &[])?;
        let stopped = run("good.lam", "metal", &saved, false);
        assert!(stopped.contains("check 960 failed"), "{op} {stopped}");
        // Version 35 already checks utilities. Rust checks the rest.
        let older = blocked.replacen("out.push(38)?;", "out.push(35)?;", 1);
        save(path, "parser.json", &older, &[])?;
        let result = run("good.lam", "metal", &saved, op != 4);
        if op == 4 {
            assert!(result.contains("check 960 failed"), "{result}");
        } else {
            assert_eq!(result, checked);
        }
    }
    Ok(())
}

#[test]
fn saved_uniformity_checker_applies_from_version_37() -> anyhow::Result<()> {
    let dir = tempfile::tempdir()?;
    let path = dir.path();
    let good = "kernel k(act x: f32, out y: f32, param n: u32) {
        schedule { threads: 32 }
        block {
            if_uniform (bid_x() >= n) { return; }
            for_uniform i in 0u..n { y[i] = x[i]; }
        }
    }";
    fs::write(path.join("good.lam"), good)?;
    let files = ["return.lam", "loop.lam"];
    for (file, (from, to)) in files
        .into_iter()
        .zip([("bid_x()", "tid_x()"), ("0u..n", "0u..tid_x()")])
    {
        assert!(good.contains(from), "{from}");
        fs::write(path.join(file), good.replace(from, to))?;
    }
    let run = |file, options: &[&'static str], success| {
        cli(path, &[&["check", file], options].concat(), success)
    };
    let saved = [LEXER, PARSER].concat();
    let checked = run("good.lam", &[], true);
    let errors = files.map(|file| run(file, &[], false));
    assert!(errors[0].contains("divergent early return"), "{errors:?}");
    assert!(errors[1].contains("UniformFor `i` bounds"), "{errors:?}");
    save(
        path,
        "lexer.json",
        include_str!("../../../host/compiler/lexer.lam"),
        &[],
    )?;
    save(path, "parser.json", PARSER_SOURCE, &[])?;
    assert_eq!(run("good.lam", &saved, true), checked);
    assert_eq!(files.map(|file| run(file, &saved, false)), errors);

    let blocked = PARSER_SOURCE.replacen(
        "request = src[1];",
        "request = src[1]; if request == 86 { ensure(src[2] != 9, 960)?; }",
        1,
    );
    save(path, "parser.json", &blocked, &[])?;
    let stopped = run("good.lam", &saved, false);
    assert!(stopped.contains("check 960 failed"), "{stopped}");
    // Rust checks the kernel when the parser is older.
    let older = blocked.replacen("out.push(38)?;", "out.push(36)?;", 1);
    save(path, "parser.json", &older, &[])?;
    assert_eq!(run("good.lam", &saved, true), checked);
    assert_eq!(files.map(|file| run(file, &saved, false)), errors);
    Ok(())
}

#[test]
fn saved_barrier_pass_applies_from_version_38() -> anyhow::Result<()> {
    let dir = tempfile::tempdir()?;
    let path = dir.path();
    let good = "kernel k(act x: f32, out y: f32) {
        schedule { threads: 32 }
        block {
            shared tile: [f32; 32];
            async_copy(tile[tid_x()], x[tid_x()], 4);
            async_commit();
            async_wait(0);
            sync(cta, shared);
            y[tid_x()] = tile[31u - tid_x()];
        }
    }";
    fs::write(path.join("good.lam"), good)?;
    let files = ["read.lam", "exit.lam"];
    for (file, from) in files
        .into_iter()
        .zip(["sync(cta, shared);", "y[tid_x()] = tile[31u - tid_x()];"])
    {
        assert!(good.contains(from), "{from}");
        fs::write(path.join(file), good.replace(from, ""))?;
    }
    // Without the read, the kernel must still wait for its copies.
    let exit = fs::read_to_string(path.join("exit.lam"))?;
    fs::write(
        path.join("exit.lam"),
        exit.replace("async_wait(0);", "")
            .replace("sync(cta, shared);", ""),
    )?;
    let run = |file, options: &[&'static str], success| {
        cli(path, &[&["check", file], options].concat(), success)
    };
    let saved = [LEXER, PARSER].concat();
    let checked = run("good.lam", &[], true);
    let errors = files.map(|file| run(file, &[], false));
    assert!(errors[0].contains("generic shared load"), "{errors:?}");
    assert!(errors[1].contains("kernel exits with"), "{errors:?}");
    save(
        path,
        "lexer.json",
        include_str!("../../../host/compiler/lexer.lam"),
        &[],
    )?;
    save(path, "parser.json", PARSER_SOURCE, &[])?;
    assert_eq!(run("good.lam", &saved, true), checked);
    assert_eq!(files.map(|file| run(file, &saved, false)), errors);

    let blocked = PARSER_SOURCE.replacen(
        "request = src[1];",
        "request = src[1]; if request == 86 { ensure(src[2] != 10, 960)?; }",
        1,
    );
    save(path, "parser.json", &blocked, &[])?;
    let stopped = run("good.lam", &saved, false);
    assert!(stopped.contains("check 960 failed"), "{stopped}");
    // Rust runs the pass when the parser is older.
    let older = blocked.replacen("out.push(38)?;", "out.push(37)?;", 1);
    save(path, "parser.json", &older, &[])?;
    assert_eq!(run("good.lam", &saved, true), checked);
    assert_eq!(files.map(|file| run(file, &saved, false)), errors);
    Ok(())
}

#[test]
fn saved_template_steps_apply_to_imported_codec_arguments() -> anyhow::Result<()> {
    let dir = tempfile::tempdir()?;
    let path = dir.path();
    fs::write(path.join("root.lam"), "mod child;")?;
    let source = r"codec Packed {
    storage: f32,
    group_size: 4,
    companions: (weight scale: f32,),
    fn read(w: &global<f32>, scale: &global<f32>, i: u32) -> f32 {
        w[i] * scale[i]
    }
}
kernel unpack<W: Codec, comptime N: u32>(weight w: W, out y: f32) {
    block {
        let i = tid_x();
        lane_if i < N {
            comptime if N == 32 {
                y[i] = W::read(w, i + comptime(N - 32));
            } else {
                y[i] = f32(comptime(1 / 0));
            }
        }
    }
    schedule { threads: N; }
}
export unpack<Packed, 32> as unpack32;";
    fs::write(path.join("child.lam"), source)?;
    let args = ["expand", "root.lam"];
    let saved = [args, LEXER, PARSER].concat();
    let expected = cli(path, &args, true);
    assert!(
        expected.contains("unpack32") && expected.contains("w_scale"),
        "{expected}"
    );
    save(path, "lexer.json", SOURCE, &[])?;
    save(path, "parser.json", PARSER_SOURCE, &[])?;
    assert_eq!(cli(path, &saved, true), expected);
    // Every operation of both planners must run in Laminar.
    for (request, op) in [(82, 0), (82, 1), (82, 2), (83, 0), (83, 1), (83, 2)] {
        let reject = PARSER_SOURCE.replacen(
            "request = src[1];",
            &format!(
                "request = src[1]; if request == {request} {{ ensure(src[2] != {op}, 976)?; }}"
            ),
            1,
        );
        save(path, "parser.json", &reject, &[])?;
        let error = cli(path, &saved, false);
        assert!(
            error.contains("child.lam") && error.contains("check 976 failed"),
            "{request} {op} {error}"
        );
    }
    Ok(())
}

#[test]
fn saved_parser_emits_cpu_and_keel_from_imports() -> anyhow::Result<()> {
    let dir = tempfile::tempdir()?;
    let path = dir.path();
    fs::write(
        path.join("root.lam"),
        r"
mod child;
kernel copy(act x: f32, out y: f32, param n: u32) {
    map i in 0..n { y[i] = x[i]; }
}
",
    )?;
    fs::write(
        path.join("child.lam"),
        r##"
kernel clipped(act x: f32, out y: f32) {
    schedule { threads: 64, tile: (1, 1, 64), }
    epilogue { clamp(max = 3.25, min = -1.5); }
    tune { threads in [32, 64] default 64; where threads >= target.subgroup_size; }
    intrinsic cpu {
        body r#"    float val = x[0];
    unsigned out_idx = 0;
    // @EPILOGUE"#;
    }
}
"##,
    )?;
    save(path, "lexer.json", SOURCE, &[])?;
    save(path, "parser.json", PARSER_SOURCE, &[])?;
    save(
        path,
        "verify.json",
        include_str!("../../../host/compiler/verify.lam"),
        &[],
    )?;
    let mut passes = [LEXER, PARSER, ["--verifier-bytecode", "verify.json"]].concat();
    if CPU_USES_KEEL {
        save(
            path,
            "keel.json",
            include_str!("../../../host/compiler/keel.lam"),
            &[],
        )?;
        passes.extend(["--lowerer-bytecode", "keel.json"]);
    }
    let emit = [
        "emit", "root.lam", "--arch", "cpu-neon", "--kernel", "clipped",
    ];
    let source = cli(path, &emit, true);
    assert!(source.contains("std::min(std::max(val, -1.50000000f), 3.25000000f)"));
    assert!(!source.contains("// @EPILOGUE"));
    let saved = [&emit[..], &passes].concat();
    assert_eq!(cli(path, &saved, true), source);
    let json = cli(path, &[&emit[..], &["--json"]].concat(), true);
    assert_eq!(
        serde_json::from_str::<serde_json::Value>(&json)?["source"],
        source
    );
    assert_eq!(cli(path, &[&saved[..], &["--json"]].concat(), true), json);
    let output = ["--out", "out/clipped.cpp"];
    let write = [&saved[..], &output].concat();
    assert_eq!(cli(path, &write, true), "");
    assert_eq!(fs::read_to_string(path.join(output[1]))?, source);

    let keel = ["emit", "root.lam", "--kernel", "copy", "--keel"];
    let ir = cli(path, &keel, true);
    assert!(ir.contains("func @copy("));
    let saved_keel = [&keel[..], &passes].concat();
    assert_eq!(cli(path, &saved_keel, true), ir);

    // Reject the tune request in the imported kernel before writing either output.
    let rejected = PARSER_SOURCE.replacen(
        "request = src[1];",
        "request = src[1]; ensure(request != 29, 951)?;",
        1,
    );
    save(path, "parser.json", &rejected, &[])?;
    fs::write(path.join(output[1]), "keep")?;
    let error = cli(path, &write, false);
    assert!(
        error.contains("check 951 failed") && error.contains("child.lam"),
        "{error}"
    );
    assert_eq!(fs::read_to_string(path.join(output[1]))?, "keep");
    let error = cli(
        path,
        &[&saved_keel[..], &["--out", "copy.keel"]].concat(),
        false,
    );
    assert!(error.contains("check 951 failed"), "{error}");
    assert!(!path.join("copy.keel").exists());
    Ok(())
}

#[test]
fn saved_frontend_expands_imports_and_indexes_symbols() -> anyhow::Result<()> {
    let dir = tempfile::tempdir()?;
    let path = dir.path();
    fs::create_dir(path.join("lib"))?;
    fs::write(path.join("lib/root.lam"), "mod child;")?;
    fs::write(path.join("lib/child.lam"), GENERICS)?;
    save(path, "lexer.json", SOURCE, &[])?;
    save(path, "parser.json", PARSER_SOURCE, &[])?;
    let expand = ["expand", "lib/root.lam", "--kernel", "*bf16*"];
    let symbols = [
        "symbols",
        "offset",
        "--path",
        "lib",
        "--templates",
        "--json",
    ];
    let expanded = cli(path, &expand, true);
    assert!(expanded.contains("offset_bf16_2") && !expanded.contains("offset_f32_1"));
    let index = cli(path, &symbols, true);
    let entries: Vec<serde_json::Value> = serde_json::from_str(&index)?;
    assert_eq!(entries.len(), 3);
    assert!(entries.iter().any(|e| e["kind"] == "template"));
    assert!(
        entries
            .iter()
            .any(|e| e["template"] == "offset" && e["name"] == "offset_bf16_2")
    );
    for passes in [&LEXER[..], &[LEXER, PARSER].concat()] {
        assert_eq!(cli(path, &[&expand[..], passes].concat(), true), expanded);
        assert_eq!(cli(path, &[&symbols[..], passes].concat(), true), index);
    }

    // Reject specialization in the child. Neither tool may retry in Rust.
    let rejected = PARSER_SOURCE.replacen(
        "request = src[1];",
        "request = src[1]; ensure(request != 80, 974)?;",
        1,
    );
    save(path, "parser.json", &rejected, &[])?;
    fs::write(path.join("out.lam"), "keep")?;
    let write = [&expand[..], &["--out", "out.lam"]].concat();
    for args in [&write[..], &symbols[..]] {
        let error = cli(path, &[args, &LEXER, &PARSER].concat(), false);
        assert!(
            error.contains("check 974 failed") && error.contains("child.lam"),
            "{error}"
        );
    }
    assert_eq!(fs::read_to_string(path.join("out.lam"))?, "keep");

    // Without a local stdlib, even the first embedded module must use the snapshot.
    let reject = r"fn main(src: u8[N]) -> Result<u32[_]> {
        let mut out = Vec::new();
        ensure(src.len() <= 1, 975)?;
        out.push(1)?;
        Ok(out)
    }";
    save(path, "parser.json", reject, &[])?;
    let error = cli(path, &[&["symbols"][..], &LEXER, &PARSER].concat(), false);
    assert!(
        error.contains("check 975 failed") && error.contains("embedded stdlib"),
        "{error}"
    );
    Ok(())
}

#[test]
fn only_version_one_leaves_types_to_rust() -> anyhow::Result<()> {
    let dir = tempfile::tempdir()?;
    let path = dir.path();
    save(path, "lexer.json", SOURCE, &[])?;
    fs::write(path.join("root.lam"), "mod child;")?;
    fs::write(path.join("child.lam"), GRAPH)?;
    // The 'm' at byte 1 distinguishes "mod child;" from the graph and the
    // EOF probe. Verify that the type alias request arrives before any
    // declaration request for the graph.
    let parser = r"fn main(src: u8[N]) -> Result<u32[_]> {
        let mut out = Vec::new();
        if src[0] == 255 { ensure(src[1] == 3, 916)?; }
        ensure(src[0] != 255, 915)?;
        out.push(VERSION)?;
        if src.len() > 1 {
            if src[1] == 109 {
                out.push(1)?;
                out.push(0)?;
                out.push(3)?;
                out.push(0)?;
            }
        }
        Ok(out)
    }";
    for version in PRE_ROUTING_VERSIONS {
        save_parser(path, parser, version)?;
        for args in [["check", "root.lam"], ["fmt", "child.lam"]] {
            let saved = [args, LEXER, PARSER].concat();
            if version == 1 {
                assert_eq!(cli(path, &saved, true), cli(path, &args, true));
            } else {
                let error = cli(path, &saved, false);
                assert!(
                    error.contains("child.lam") && error.contains("915"),
                    "{error}"
                );
            }
        }
    }
    // A failed version probe must not select the legacy parser path.
    let fault = parser
        .replace("VERSION", "1")
        .replace("src[0] != 255", "src.len() != 1");
    save(path, "parser.json", &fault, &[])?;
    let error = cli(path, &[["fmt", "child.lam"], LEXER, PARSER].concat(), false);
    assert!(error.contains("915"), "{error}");
    Ok(())
}

#[test]
fn declarations_start_at_version_three() -> anyhow::Result<()> {
    let dir = tempfile::tempdir()?;
    let path = dir.path();
    save(path, "lexer.json", SOURCE, &[])?;
    // Reject each declaration request with a distinct code. The scalar-only
    // kernel avoids independent buffer type requests on older versions.
    let parser = r"fn main(src: u8[N]) -> Result<u32[_]> {
        let mut out = Vec::new();
        if src[0] == 255 {
            ensure(src[1] != 5, 925)?;
            ensure(src[1] != 6, 926)?;
            ensure(src[1] != 7, 927)?;
        }
        out.push(VERSION)?;
        Ok(out)
    }";
    for version in PRE_ROUTING_VERSIONS {
        save_parser(path, parser, version)?;
        for (head, marker) in [
            ("#[doc(\"test\")] kernel demo", "925"),
            ("kernel demo", "926"),
            ("kernel demo<N: dim = 64>", "927"),
        ] {
            let source = format!(
                r#"{head}(param n: u32) {{
    schedule {{ threads: 64, tile: (1, 1, 64), }}
    intrinsic cuda(min_sm = 80, pdl = off) {{ body "    (void)n;"; }}
}}"#
            );
            fs::write(path.join("demo.lam"), source)?;
            for args in [["check", "demo.lam"], ["fmt", "demo.lam"]] {
                let saved = [args, LEXER, PARSER].concat();
                if version >= 3 {
                    let error = cli(path, &saved, false);
                    assert!(error.contains(marker), "{error}");
                } else {
                    assert_eq!(cli(path, &saved, true), cli(path, &args, true));
                }
            }
        }
    }
    Ok(())
}

#[test]
fn graph_fragments_start_at_version_four_and_whole_graphs_at_nine() -> anyhow::Result<()> {
    let dir = tempfile::tempdir()?;
    let path = dir.path();
    save(path, "lexer.json", SOURCE, &[])?;
    // Empty signatures avoid any type or declaration requests on older
    // versions. Accept only () -> () and report the arrow at token 2.
    // Version 9 must request a whole graph before any of these fragments.
    let parser = r"fn main(src: u8[N]) -> Result<u32[_]> {
        let mut out = Vec::new();
        if src[0] == 255 {
            ensure(src[1] != 20, 942)?;
            ensure(src[1] != 9, 929)?;
            ensure(src[1] != 10, 930)?;
            ensure(src[1] == 8, 931)?;
            ensure(src[3] == 9, 928)?;
            out.push(4)?;
            out.push(5)?;
            out.push(0)?;
            out.push(42)?;
            out.push(2)?;
        } else {
            out.push(VERSION)?;
        }
        Ok(out)
    }";
    let file = path.join("graph.lam");
    fs::write(&file, "graph demo() -> () { return (); }")?;
    let commands = [["check", "graph.lam"], ["fmt", "graph.lam"]];
    let expected = commands.map(|args| cli(path, &args, true));
    for version in PRE_ROUTING_VERSIONS {
        save_parser(path, parser, version)?;
        if version < 4 {
            for (args, output) in commands.iter().zip(&expected) {
                assert_eq!(&cli(path, &[*args, LEXER, PARSER].concat(), true), output);
            }
            continue;
        }
        for (source, marker) in [
            (
                "graph demo(x: Tensor<[4], f32>) -> () { return (); }",
                "928",
            ),
            ("graph demo() -> () { let y = x + x; return (); }", "929"),
            ("graph demo() -> () { return (); }", "930"),
        ] {
            fs::write(&file, source)?;
            let marker = if version >= 9 { "942" } else { marker };
            for args in commands {
                let error = cli(path, &[args, LEXER, PARSER].concat(), false);
                assert!(error.contains(&format!("check {marker} failed")), "{error}");
            }
        }
    }
    Ok(())
}

#[test]
fn imported_graphs_use_one_grammar_and_keep_aliases_local() -> anyhow::Result<()> {
    let dir = tempfile::tempdir()?;
    let path = dir.path();
    save(path, "lexer.json", SOURCE, &[])?;
    // Reject all fragment requests. The graph must parse its dimensions,
    // signature, alias, binding, expression and return within request 20.
    // Request 84 checks the parsed graph.
    let parser = PARSER_SOURCE.replacen(
        "request = src[1];",
        "request = src[1]; ensure((request == 20) + (request == 21) + (request == 84), 943)?;",
        1,
    );
    save(path, "parser.json", &parser, &[])?;
    fs::write(path.join("root.lam"), "mod child;")?;
    let child = path.join("child.lam");
    let source =
        "graph sum<N: dim = 8>(x: Tensor<[N], f32>, y: Tensor<[N], f32>) -> Tensor<[N], f32> {
        type Local = Tensor<[N], f32>;
        let result: Local = x + y;
        return result;
    }";
    fs::write(&child, source)?;
    let commands = [["check", "root.lam"], ["fmt", "child.lam"]];
    for args in commands {
        assert_eq!(
            cli(path, &[args, LEXER, PARSER].concat(), true),
            cli(path, &args, true)
        );
    }
    fs::write(
        &child,
        format!("{source}\ngraph next(x: Local) -> () {{ return (); }}"),
    )?;
    for args in commands {
        let error = cli(path, &args, false);
        assert!(error.contains("Local"), "{error}");
        assert_eq!(cli(path, &[args, LEXER, PARSER].concat(), false), error);
    }
    Ok(())
}

#[test]
fn expression_and_rewrite_requests_follow_parser_version_and_fail_closed() -> anyhow::Result<()> {
    let dir = tempfile::tempdir()?;
    let path = dir.path();
    save(path, "lexer.json", SOURCE, &[])?;
    // Parse just the empty signature and the binding "y =". The malformed
    // expressions let both commands report a distinct Rust diagnostic on v4.
    // Only v5 delegates a single attribute. Version 6 parses the whole rule.
    let parser = r"fn main(src: u8[N]) -> Result<u32[_]> {
        let mut out = Vec::new();
        if src[0] == 255 {
            ensure(src[1] != 20, 942)?;
            ensure(src[1] != 11, 932)?;
            ensure(src[1] != 12, 933)?;
            ensure(src[1] != 13, 935)?;
            out.push(4)?;
            if src[1] == 8 {
                out.push(5)?;
                out.push(0)?;
                out.push(42)?;
                out.push(2)?;
            } else {
                ensure(src[1] == 9, 934)?;
                out.push(2)?;
                out.push(0)?;
                out.push(43)?;
                out.push(0)?;
            }
        } else {
            out.push(VERSION)?;
        }
        Ok(out)
    }";
    for version in PRE_ROUTING_VERSIONS.filter(|v| *v >= 4) {
        save_parser(path, parser, version)?;
        for (source, marker) in [
            (
                "graph g() -> () { let y = f(x, 1); return (); }",
                if version >= 9 { "942" } else { "932" },
            ),
            (
                "rewrite r() { f(x, eps = -) => g(x); }",
                if version == 5 { "933" } else { "935" },
            ),
        ] {
            fs::write(path.join("demo.lam"), source)?;
            for args in [["check", "demo.lam"], ["fmt", "demo.lam"]] {
                let error = cli(path, &[args, LEXER, PARSER].concat(), false);
                if version >= 5 {
                    assert!(error.contains(marker), "{error}");
                } else {
                    assert_eq!(error, cli(path, &args, false));
                }
            }
        }
        if version >= 6 {
            // The failed request must stop even a valid rule that Rust would accept.
            fs::write(
                path.join("demo.lam"),
                "rewrite r(x: Tensor<[4], f32>) { x => x; }",
            )?;
            for args in [["check", "demo.lam"], ["fmt", "demo.lam"]] {
                cli(path, &args, true);
                let error = cli(path, &[args, LEXER, PARSER].concat(), false);
                assert!(error.contains("935"), "{error}");
            }
        }
    }
    Ok(())
}

#[test]
fn definition_requests_start_at_version_seven_and_fail_closed() -> anyhow::Result<()> {
    let dir = tempfile::tempdir()?;
    let path = dir.path();
    save(path, "lexer.json", SOURCE, &[])?;
    let parser = r"fn main(src: u8[N]) -> Result<u32[_]> {
        let mut out = Vec::new();
        if src[0] == 255 {
            ensure(src[1] != 14, 936)?;
            ensure(src[1] != 15, 937)?;
        }
        out.push(VERSION)?;
        Ok(out)
    }";
    // Each definition is valid, so falling back to Rust after a failed
    // request would make both commands succeed.
    for version in PRE_ROUTING_VERSIONS {
        save_parser(path, parser, version)?;
        for (source, marker) in [
            ("fn f() {}", "936"),
            ("uniform fn f() { sync(); }", "936"),
            ("comptime fn f() -> u32 { 1 }", "936"),
            ("codec C { storage: u32, fn decode() {} }", "937"),
        ] {
            fs::write(path.join("demo.lam"), source)?;
            for args in [["check", "demo.lam"], ["fmt", "demo.lam"]] {
                let saved = [args, LEXER, PARSER].concat();
                if version >= 7 {
                    let error = cli(path, &saved, false);
                    assert!(error.contains(marker), "{error}");
                } else {
                    assert_eq!(cli(path, &saved, true), cli(path, &args, true));
                }
            }
        }
    }
    Ok(())
}

#[test]
fn generic_requests_start_at_version_eight_and_fail_closed() -> anyhow::Result<()> {
    let dir = tempfile::tempdir()?;
    let path = dir.path();
    save(path, "lexer.json", SOURCE, &[])?;
    let parser = r"fn main(src: u8[N]) -> Result<u32[_]> {
        let mut out = Vec::new();
        if src[0] == 255 {
            ensure(src[1] != 16, 938)?;
            ensure(src[1] != 17, 939)?;
        }
        out.push(VERSION)?;
        Ok(out)
    }";
    // These errors precede any concrete kernel parsing on older versions.
    for version in PRE_ROUTING_VERSIONS {
        save_parser(path, parser, version)?;
        for (source, marker) in [
            ("kernel demo<T: dtype, T: dtype> {}", "938"),
            ("export missing<f32>;", "939"),
            ("for comptime () in [1] {}", "939"),
            ("comptime if true { export missing; }", "939"),
        ] {
            fs::write(path.join("demo.lam"), source)?;
            for args in [["check", "demo.lam"], ["fmt", "demo.lam"]] {
                let error = cli(path, &[args, LEXER, PARSER].concat(), false);
                if version >= 8 {
                    assert!(error.contains(&format!("check {marker} failed")), "{error}");
                } else {
                    assert_eq!(error, cli(path, &args, false));
                }
            }
        }
    }
    // Let the actual saved parser finish the template and exports, then
    // reject just the interpolation or loop request made during expansion.
    fs::write(path.join("demo.lam"), GENERICS)?;
    for (mode, marker) in [(18, 940), (19, 941)] {
        let parser = PARSER_SOURCE.replacen(
            "request = src[1];",
            &format!("request = src[1]; ensure(request != {mode}, {marker})?;"),
            1,
        );
        save(path, "parser.json", &parser, &[])?;
        for args in [["check", "demo.lam"], ["fmt", "demo.lam"]] {
            let error = cli(path, &[args, LEXER, PARSER].concat(), false);
            assert!(error.contains(&format!("check {marker} failed")), "{error}");
        }
    }
    Ok(())
}

#[test]
fn saved_parser_failure_propagates_from_sibling_preludes() -> anyhow::Result<()> {
    let dir = tempfile::tempdir()?;
    let path = dir.path();
    save(path, "lexer.json", SOURCE, &[])?;
    // Return an empty item list for the kernel. Reject an initial 'p' in the
    // first identifier of the sibling source, which starts with 'prelude'.
    let parser = r"fn main(src: u8[N]) -> Result<u32[_]> {
        let mut out = Vec::new();
        if src.len() > 1 { ensure(src[1] != 112, 914)?; }
        out.push(1)?;
        Ok(out)
    }";
    save(path, "parser.json", parser, &[])?;
    fs::write(path.join("demo.lam"), KERNEL)?;
    fs::write(path.join("demo_common.lam"), PRELUDE)?;
    for args in [["check", "demo.lam"], ["fmt", "demo_common.lam"]] {
        cli(path, &args, true);
        let error = cli(path, &[args, LEXER, PARSER].concat(), false);
        assert!(
            error.contains("demo_common.lam") && error.contains("914"),
            "{error}"
        );
    }
    Ok(())
}

#[test]
fn saved_lexer_reaches_imports_and_sibling_preludes() -> anyhow::Result<()> {
    let dir = tempfile::tempdir()?;
    let path = dir.path();
    // Reject a leading slash. The reference lexer accepts this comment.
    let source = SOURCE.replacen(
        "out.push(0)?;",
        "out.push(0)?;\n    if src.len() { ensure(src[0] != 47, 913)?; }",
        1,
    );
    save(path, "lexer.json", &source, &[])?;
    fs::write(path.join("demo.lam"), KERNEL)?;
    fs::write(
        path.join("demo_common.lam"),
        format!("// marker\n{PRELUDE}"),
    )?;
    let check = ["check", "demo.lam"];
    for root in [
        KERNEL.to_string(),
        format!("import \"demo_common.lam\";\n{KERNEL}"),
    ] {
        fs::write(path.join("demo.lam"), root)?;
        cli(path, &check, true);
        let error = cli(path, &[check, LEXER].concat(), false);
        assert!(
            error.contains("demo_common.lam") && error.contains("913"),
            "{error}"
        );
    }
    let error = cli(path, &[["fmt", "demo_common.lam"], LEXER].concat(), false);
    assert!(error.contains("913"), "{error}");
    Ok(())
}

#[test]
fn saved_lexer_rejects_invalid_snapshots_and_unsafe_combinations() -> anyhow::Result<()> {
    let dir = tempfile::tempdir()?;
    let path = dir.path();
    fs::write(path.join("demo.lam"), KERNEL)?;
    fs::write(path.join("lexer.json"), "[1]")?;
    let check = ["check", "demo.lam"];
    let invalid = cli(path, &[check, LEXER].concat(), false);
    assert!(invalid.contains("verifying lexer bytecode"), "{invalid}");
    let named = cli(
        path,
        &[["check", "demo.lam", "rmsnorm"].as_slice(), &LEXER].concat(),
        false,
    );
    assert!(named.contains("requires existing files"), "{named}");
    let named = cli(
        path,
        &[&["emit", "rmsnorm", "--arch", "cpu-neon"][..], &LEXER].concat(),
        false,
    );
    assert!(named.contains("requires existing files"), "{named}");
    let missing = cli(path, &[["emit", "demo.lam"], PARSER].concat(), false);
    assert!(missing.contains("--lexer-bytecode"), "{missing}");
    for args in [
        &["check", "demo.lam", "--stdlib", "."][..],
        &["emit", "demo.lam", "--stdlib", ".", "--arch", "cpu-neon"],
        &["check", "demo.lam", "--host-entry", "main"],
        &["fmt", "demo.lam", "--host-entry", "main"],
        &["fmt", "demo.lam", "--write"],
    ] {
        let error = cli(path, &[args, &LEXER].concat(), false);
        assert!(error.contains("cannot be used with"), "{error}");
    }
    for option in [
        "--verifier-bytecode",
        "--lowerer-bytecode",
        "--parser-bytecode",
    ] {
        let error = cli(path, &[check, [option, "pass.json"]].concat(), false);
        assert!(error.contains("--lexer-bytecode"), "{error}");
    }
    save(path, "lexer.json", SOURCE, &[])?;
    fs::write(path.join("parser.json"), "[1]")?;
    let invalid = cli(path, &[check, LEXER, PARSER].concat(), false);
    assert!(invalid.contains("verifying parser bytecode"), "{invalid}");
    assert_eq!(fs::read_to_string(path.join("demo.lam"))?, KERNEL);
    Ok(())
}
