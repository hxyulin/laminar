use laminar_core::lang::host::HostProgram;
use std::{path::Path, process::Command};

fn host(file: &str, args: &[&str]) -> String {
    let output = Command::new(env!("CARGO_BIN_EXE_laminar"))
        .arg("host")
        .arg(
            Path::new(env!("CARGO_MANIFEST_DIR"))
                .join("../../examples/host")
                .join(file),
        )
        .args(args)
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    String::from_utf8(output.stdout).unwrap()
}

fn reject(file: &Path, args: &[&str], message: &str) -> anyhow::Result<()> {
    let output = Command::new(env!("CARGO_BIN_EXE_laminar"))
        .arg("host")
        .arg(file)
        .args(args)
        .output()?;
    let err = String::from_utf8(output.stderr)?;
    assert!(
        !output.status.success() && output.stdout.is_empty() && err.contains(message),
        "{err}"
    );
    Ok(())
}

#[test]
fn bootstrap_and_map_cli() {
    let result = host("bootstrap.lam", &["--bootstrap"]);
    assert!(result.contains("3 identical stages"));
    let source = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../examples/host/map_compiler.lam"
    );
    assert_eq!(
        host("bootstrap.lam", &["--input-file", source]),
        host("map_compiler.lam", &["--emit-bytecode"])
    );
    assert_eq!(
        host(
            "map_compiler.lam",
            &[
                "--map-source",
                "map i in 0..N { x[i] * 3 + i }",
                "--input",
                "[2,4,6]"
            ]
        )
        .trim(),
        "[6,13,20]"
    );
    let src =
        include_str!("../../../examples/host/postfix.lam").replace("Cpu::new()", "Gpu::new(0)");
    let p = HostProgram::parse(&src, "main").unwrap();
    assert!(p.integer().unwrap().bounded_metal_plan());
}

#[test]
fn source_plan_round_trips_and_rejects_stale_code() -> anyhow::Result<()> {
    let dir = tempfile::tempdir()?;
    let plan = dir.path().join("example.json");
    let json = host("token_spans.lam", &["--emit-plan"]);
    std::fs::write(&plan, &json)?;
    let run = || {
        Command::new(env!("CARGO_BIN_EXE_laminar"))
            .arg("host")
            .arg(&plan)
            .args(["--load-plan", "--input", r#""12 +""#])
            .output()
    };
    let output = run()?;
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    assert_eq!(String::from_utf8(output.stdout)?.trim(), "[0,0,2,1,3,1]");
    let mut data: serde_json::Value = serde_json::from_str(&json)?;
    data["bytecode"][0] = serde_json::json!(112);
    std::fs::write(&plan, data.to_string())?;
    let invalid = run()?;
    assert!(!invalid.status.success() && invalid.stdout.is_empty());
    assert!(String::from_utf8_lossy(&invalid.stderr).contains("does not match"));
    std::fs::write(&plan, r#"{"version":99}"#)?;
    assert!(String::from_utf8_lossy(&run()?.stderr).contains("unsupported host plan version"));
    Ok(())
}

#[test]
fn saved_compiler_can_replace_the_seed_frontend() -> anyhow::Result<()> {
    let dir = tempfile::tempdir()?;
    let seed = dir.path().join("compiler.json");
    let json = host("bootstrap.lam", &["--emit-bytecode"]);
    std::fs::write(&seed, &json)?;
    let saved = [
        "--compiler-bytecode",
        seed.to_str().unwrap(),
        "--emit-bytecode",
    ];
    assert_eq!(host("bootstrap.lam", &saved), json);
    let emit = [saved[0], saved[1], "--emit-keel"];
    if laminar_runtime::host::CPU_USES_KEEL {
        let ir = host("bootstrap.lam", &emit);
        assert!(ir.contains("func @lam_word_0("));
        assert!(ir.contains("return_call_indirect"));
        let seed_ir = host("bootstrap.lam", &["--emit-keel"]);
        assert_eq!(ir.len(), seed_ir.len());
        for (actual, expected) in ir.lines().zip(seed_ir.lines()) {
            assert_eq!(actual, expected);
        }
    } else {
        let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../examples/host/bootstrap.lam");
        reject(&path, &emit, "requires the Keel CPU backend")?;
    }
    assert_eq!(
        host("map_compiler.lam", &saved),
        host("map_compiler.lam", &["--emit-bytecode"])
    );
    assert!(
        host("bootstrap.lam", &[saved[0], saved[1], "--bootstrap"]).contains("3 identical stages")
    );
    let run = |file, input| host(file, &[saved[0], saved[1], "--input", input]);
    assert_eq!(run("line_lengths.lam", r#""π\n\na\n""#).trim(), "[2,0,1,0]");
    assert_eq!(
        run("line_lengths.lam", r#"{"src":[0,255,10]}"#).trim(),
        "[2,0]"
    );
    assert_eq!(run("line_lengths.lam", "[]").trim(), "[0]");
    let file = dir.path().join("input");
    std::fs::write(&file, [255, 10, 0, 1])?;
    assert_eq!(
        host(
            "line_lengths.lam",
            &[saved[0], saved[1], "--input-file", file.to_str().unwrap()]
        )
        .trim(),
        "[1,2]"
    );
    assert_eq!(
        host(
            "map_compiler.lam",
            &[
                saved[0],
                saved[1],
                "--map-source",
                "map i in 0..N { x[i] + i }",
                "--input",
                "[8,9]"
            ]
        )
        .trim(),
        "[8,10]"
    );
    let input = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../examples/host/token_spans.lam");
    reject(&input, &saved[..2], "requires --bootstrap, --emit-bytecode")?;
    // A failing compiler must never silently fall back to the Rust parser,
    // even when both frontends would normally accept the source.
    let fail = dir.path().join("fail.lam");
    std::fs::write(
        &fail,
        "fn main(src: u8[N]) -> Result<u32[_]> { let mut out = Vec::new(); ensure(0, 987, 0)?; Ok(out) }",
    )?;
    std::fs::write(&seed, host(fail.to_str().unwrap(), &["--emit-bytecode"]))?;
    reject(&input, &saved, "check 987 failed at source byte 0")?;
    std::fs::write(&seed, "[35, 999, 0]")?;
    reject(&input, &saved, "verifying compiler bytecode")
}

#[test]
fn saved_compiler_preserves_record_layout_and_source_bytes() -> anyhow::Result<()> {
    let dir = tempfile::tempdir()?;
    let seed = dir.path().join("compiler.json");
    std::fs::write(&seed, host("bootstrap.lam", &["--emit-bytecode"]))?;
    let saved = [
        "--compiler-bytecode",
        seed.to_str().unwrap(),
        "--emit-bytecode",
    ];
    assert_eq!(
        host("token_spans.lam", &saved),
        host("token_spans.lam", &["--emit-bytecode"])
    );
    assert_eq!(
        host(
            "token_spans.lam",
            &[saved[0], saved[1], "--input", r#"" 12+3 *""#]
        )
        .trim(),
        "[0,1,2,1,3,1,0,4,1,2,6,1]"
    );
    let source =
        include_str!("../../../examples/host/token_spans.lam").replace("len: u32", "start: u32");
    let byte = source.rfind("start: u32").unwrap();
    let malformed = dir.path().join("duplicate_field.lam");
    std::fs::write(&malformed, source)?;
    reject(
        &malformed,
        &saved,
        &format!("failed at source byte {byte} at program byte"),
    )
}

#[test]
fn rebuilt_compiler_runs_checked_collections_and_cpu_calls() -> anyhow::Result<()> {
    let dir = tempfile::tempdir()?;
    let snapshot = dir.path().join("compiler.json");
    let saved = ["--compiler-bytecode", snapshot.to_str().unwrap()];
    std::fs::write(&snapshot, host("bootstrap.lam", &["--emit-bytecode"]))?;
    let rebuilt = host("bootstrap.lam", &[saved[0], saved[1], "--emit-bytecode"]);
    std::fs::write(&snapshot, rebuilt)?;
    let run = [saved[0], saved[1], "--input", r#""banana""#];
    assert_eq!(host("vocabulary.lam", &run).trim(), "[97,98,110]");

    let path = dir.path().join("stack.lam");
    let source = "fn main(src:u8[N])->Result<u32[_]>{
        let mut v=Vec::new();
        let cpu=Cpu::new()?;
        v.push(src[0])?;
        v.push(src[1])?;
        let x=v.pop()?;
        v.truncate(0)?;
        v.push(x)?;
        v=cpu.unique(&v)?;
        Ok(v)
    }";
    std::fs::write(&path, source)?;
    assert_eq!(host(path.to_str().unwrap(), &run).trim(), "[97]");
    let empty = source.replace("let x=", "v.truncate(0)?;let x=");
    std::fs::write(&path, &empty)?;
    let byte = empty.find("v.pop").unwrap();
    reject(
        &path,
        &run,
        &format!("cannot pop from empty vector at program byte {byte}"),
    )
}

#[test]
fn saved_lowerer_drives_emission_and_execution() -> anyhow::Result<()> {
    let dir = tempfile::tempdir()?;
    let compiler = dir.path().join("compiler.json");
    let lowerer = dir.path().join("lowerer.json");
    let input = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../examples/host/functions.lam");
    std::fs::write(&compiler, host("bootstrap.lam", &["--emit-bytecode"]))?;
    let options = [
        "--compiler-bytecode",
        compiler.to_str().unwrap(),
        "--lowerer-bytecode",
        lowerer.to_str().unwrap(),
    ];
    let run = |action: &[&'static str]| [options.as_slice(), action].concat();
    let lowerer_source = "../../host/compiler/keel.lam";
    std::fs::write(
        &lowerer,
        host(lowerer_source, &[options[0], options[1], "--emit-bytecode"]),
    )?;
    if !laminar_runtime::host::CPU_USES_KEEL {
        return reject(
            &input,
            &run(&["--input", "[]"]),
            "requires the Keel CPU backend",
        );
    }
    assert_eq!(
        host("functions.lam", &run(&["--emit-keel"])),
        host("functions.lam", &["--emit-keel"])
    );
    assert_eq!(
        host("functions.lam", &run(&["--input", "[12,18,30]"])).trim(),
        "[12,6,6]"
    );
    // Even a legitimate word program cannot impersonate an IR emitter.
    std::fs::write(&lowerer, host("functions.lam", &["--emit-bytecode"]))?;
    reject(
        &input,
        &run(&["--emit-bytecode"]),
        "lowering the saved lowerer",
    )?;
    std::fs::write(&lowerer, "[35,999,0]")?;
    reject(&input, &run(&["--emit-keel"]), "verifying lowerer bytecode")
}
