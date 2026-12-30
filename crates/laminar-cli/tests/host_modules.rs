//! Both frontends receive the same text and keep offsets into that text.
use std::{fs, path::Path, process::Command};

const ROOT: &str = "fn main(src:u8[N])->Result<u32[_]>{let mut out=Vec::new();out.push(math::inc(src[0]))?;Ok(out)}";
const MATH: &str = "mod math {\r\nfn inc(n:u32)->u32{return scale::twice(n)+1;}\r\n}\r\n";
const SCALE: &str = "mod scale { fn twice(n:u32)->u32{return n*2;} }";
const FILES: &[&str] = &["root.lam", "--module", "math.lam", "--module", "scale.lam"];
const SAVED: &[&str] = &["--compiler-bytecode", "compiler.json"];

fn host(dir: &Path, args: &[&[&str]], success: bool) -> String {
    let output = Command::new(env!("CARGO_BIN_EXE_laminar"))
        .current_dir(dir)
        .arg("host")
        .args(args.iter().flat_map(|group| group.iter()))
        .output()
        .unwrap();
    let error = String::from_utf8(output.stderr).unwrap();
    assert_eq!(output.status.success(), success, "{args:?} {error}");
    if success {
        String::from_utf8(output.stdout).unwrap()
    } else {
        assert_eq!(output.stdout, b"");
        error
    }
}

fn fixture() -> anyhow::Result<tempfile::TempDir> {
    let dir = tempfile::tempdir()?;
    let path = dir.path();
    fs::write(path.join("root.lam"), ROOT)?;
    fs::write(path.join("math.lam"), MATH)?;
    fs::write(path.join("scale.lam"), SCALE)?;
    fs::write(
        path.join("compiler.lam"),
        include_str!("../../../examples/host/bootstrap.lam"),
    )?;
    let compiler = host(path, &[&["compiler.lam", "--emit-bytecode"]], true);
    fs::write(path.join("compiler.json"), compiler)?;
    Ok(dir)
}

#[test]
fn module_order_offsets_and_standalone_plan() -> anyhow::Result<()> {
    let dir = fixture()?;
    let path = dir.path();
    let combined = format!("{ROOT}\n{MATH}\n{SCALE}");
    fs::write(path.join("combined.lam"), &combined)?;
    let expected = host(path, &[&["combined.lam", "--emit-bytecode"]], true);
    for compiler in [&[][..], SAVED] {
        assert_eq!(
            host(path, &[FILES, compiler, &["--emit-bytecode"]], true),
            expected
        );
        assert_eq!(
            host(path, &[FILES, compiler, &["--input", "[20]"]], true).trim(),
            "[41]"
        );
    }
    let formatted = host(path, &[FILES, &["--format"]], true);
    assert_eq!(
        formatted,
        host(path, &[&["combined.lam", "--format"]], true)
    );
    let plan = host(path, &[FILES, &["--emit-plan"]], true);
    assert_eq!(
        serde_json::from_str::<serde_json::Value>(&plan)?["source"],
        combined
    );
    fs::write(path.join("plan.json"), plan)?;
    fs::remove_file(path.join("math.lam"))?;
    fs::remove_file(path.join("scale.lam"))?;
    assert_eq!(
        host(
            path,
            &[&["plan.json", "--load-plan", "--input", "[7]"]],
            true
        )
        .trim(),
        "[15]"
    );
    Ok(())
}

#[test]
fn diagnostics_name_the_module_and_distinguish_input_from_program() -> anyhow::Result<()> {
    let dir = fixture()?;
    let path = dir.path();
    let invalid = "mod scale {\n    fn twice(n:u32)->u32{\n        return missing(n);\n    }\n}";
    fs::write(path.join("scale.lam"), invalid)?;
    let seed = host(path, &[FILES, &["--emit-bytecode"]], false);
    assert!(seed.contains("scale.lam:3:16"), "{seed}");
    let saved = host(path, &[FILES, SAVED, &["--emit-bytecode"]], false);
    let local = invalid.find("missing").unwrap();
    let absolute = ROOT.len() + 1 + MATH.len() + 1 + local;
    assert!(
        saved.contains(&format!("scale.lam at byte {local}")),
        "{saved}"
    );
    assert!(
        saved.contains(&format!("failed at source byte {absolute}")),
        "{saved}"
    );

    let failing = "mod scale {fn twice(n:u32)->u32{ensure(0,44,1)?;return n;}}";
    fs::write(path.join("scale.lam"), failing)?;
    let local = failing.find("ensure").unwrap();
    for compiler in [&[][..], SAVED] {
        let err = host(path, &[FILES, compiler, &["--input", "[4]"]], false);
        assert!(err.contains(&format!("scale.lam at byte {local}")), "{err}");
        assert!(err.contains("check 44 failed at source byte 1"), "{err}");
    }
    Ok(())
}

#[test]
fn saved_compiler_alone_decides_the_module_grammar() -> anyhow::Result<()> {
    let dir = tempfile::tempdir()?;
    let path = dir.path();
    fs::write(path.join("root.lam"), "A")?;
    fs::write(path.join("math.lam"), "B")?;
    fs::write(path.join("scale.lam"), "C")?;
    // This compiler accepts A, B and C separated by LF, then emits an empty
    // vector program. The Rust frontend cannot parse any of these inputs.
    let compiler = "fn main(src:u8[N])->Result<u32[_]>{
        let mut out=Vec::new();
        ensure(src.len()==5,1)?;
        ensure((src[0]==65)*(src[1]==10)*(src[2]==66)*(src[3]==10)*(src[4]==67),2)?;
        out.push(2)?;out.push(0)?;out.push(0)?;
        out.push(24)?;out.push(1)?;out.push(1)?;
        Ok(out)
    }";
    fs::write(path.join("compiler.lam"), compiler)?;
    let snapshot = host(path, &[&["compiler.lam", "--emit-bytecode"]], true);
    fs::write(path.join("compiler.json"), snapshot)?;
    assert_eq!(
        host(path, &[FILES, SAVED, &["--input", "[]"]], true).trim(),
        "[]"
    );
    Ok(())
}

#[test]
fn explicit_module_files_and_option_conflicts() -> anyhow::Result<()> {
    let dir = tempfile::tempdir()?;
    let path = dir.path();
    fs::write(path.join("root.lam"), ROOT)?;
    let missing = host(path, &[FILES], false);
    assert!(missing.contains("math.lam"), "{missing}");
    for args in [&["root.lam", "--load-plan"][..], &["--cpu-info"][..]] {
        let error = host(path, &[args, &["--module", "math.lam"]], false);
        assert!(error.contains("cannot be used with"), "{error}");
    }
    Ok(())
}
