//! A saved verifier must check snapshots, each stage's output and the probe.
use std::{fs, path::Path, process::Command};

use laminar_runtime::host::CPU_USES_KEEL;

const COMPILER: [&str; 2] = ["--compiler-bytecode", "compiler.json"];
const VERIFIER: [&str; 2] = ["--verifier-bytecode", "verify.json"];
const LOWERER: [&str; 2] = ["--lowerer-bytecode", "keel.json"];

fn host(dir: &Path, args: &[&[&str]], success: bool) -> String {
    let output = Command::new(env!("CARGO_BIN_EXE_laminar"))
        .current_dir(dir)
        .arg("host")
        .args(args.iter().flat_map(|a| a.iter()))
        .output()
        .unwrap();
    let stderr = String::from_utf8(output.stderr).unwrap();
    assert_eq!(output.status.success(), success, "{args:?} {stderr}");
    if success {
        String::from_utf8(output.stdout).unwrap()
    } else {
        assert_eq!(output.stdout, Vec::<u8>::new());
        stderr
    }
}

fn fixture() -> anyhow::Result<tempfile::TempDir> {
    let dir = tempfile::tempdir()?;
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    for name in [
        "examples/host/bootstrap.lam",
        "examples/host/functions.lam",
        "host/compiler/verify.lam",
        "host/compiler/keel.lam",
    ] {
        let source = root.join(name);
        fs::copy(&source, dir.path().join(source.file_name().unwrap()))?;
    }
    let seed = host(dir.path(), &[&["bootstrap.lam", "--emit-bytecode"]], true);
    fs::write(dir.path().join("compiler.json"), seed)?;
    Ok(dir)
}

fn save_verifier(dir: &Path) -> anyhow::Result<()> {
    let verifier = host(dir, &[&["verify.lam", "--emit-bytecode"], &COMPILER], true);
    fs::write(dir.join("verify.json"), verifier)?;
    Ok(())
}

#[test]
fn rebuild_and_execute_with_saved_passes() -> anyhow::Result<()> {
    let dir = fixture()?;
    let path = dir.path();
    save_verifier(path)?;
    let verified = |args: &[&str]| host(path, &[args, &COMPILER, &VERIFIER], true);
    let json = verified(&["verify.lam", "--emit-bytecode"]);
    assert_eq!(json, fs::read_to_string(path.join("verify.json"))?);
    assert_eq!(
        verified(&["functions.lam", "--input", "[12,18,30]"]).trim(),
        "[12,6,6]"
    );
    let mut options: Vec<&[&str]> = vec![&COMPILER, &VERIFIER, &["bootstrap.lam", "--bootstrap"]];
    if CPU_USES_KEEL {
        let lowerer = verified(&["keel.lam", "--emit-bytecode"]);
        fs::write(path.join("keel.json"), lowerer)?;
        options.push(&LOWERER);
        let args = ["functions.lam", "--emit-keel"];
        assert_eq!(
            host(path, &[&args, &COMPILER, &LOWERER, &VERIFIER], true),
            host(path, &[&args], true)
        );
    }
    assert!(host(path, &options, true).contains("3 identical stages"));
    Ok(())
}

#[test]
fn inconsistent_or_malformed_snapshots_fail_before_emission() -> anyhow::Result<()> {
    let dir = fixture()?;
    let path = dir.path();
    let emit = ["functions.lam", "--emit-bytecode"];
    assert!(host(path, &[&emit, &VERIFIER], false).contains("--compiler-bytecode"));
    let reject = || host(path, &[&emit, &COMPILER, &VERIFIER], false);
    fs::write(path.join("verify.json"), "[1]")?;
    assert!(reject().contains("verifying verifier bytecode"));
    let impostor = host(path, &[&emit], true);
    fs::write(path.join("verify.json"), impostor)?;
    assert!(reject().contains("checking the saved verifier with itself"));
    save_verifier(path)?;
    if CPU_USES_KEEL {
        fs::write(path.join("keel.json"), "[9]")?;
        let error = host(path, &[&emit, &COMPILER, &VERIFIER, &LOWERER], false);
        assert!(
            error.contains("verifying lowerer bytecode: partial instruction"),
            "{error}"
        );
    }
    fs::write(path.join("compiler.json"), "[2,0,0,22,0,81,24,1,99]")?;
    let error = reject();
    assert!(
        error.contains("verifying compiler bytecode: invalid jump target at program byte 81"),
        "{error}"
    );
    Ok(())
}

#[test]
fn verifier_errors_cannot_fall_back_to_rust() -> anyhow::Result<()> {
    let dir = fixture()?;
    let path = dir.path();
    // Reject short sources (including the separate bootstrap probe) and
    // snapshots with exactly two instructions plus the eight-byte header.
    let source = fs::read_to_string(path.join("verify.lam"))?;
    let guard = "ensure((src[0] == 0) + src[5] + src[6] + src[7], 888)?;
    ensure(src.len() != 32, 889)?;
    ";
    let pos = source.rfind("Ok(").unwrap();
    fs::write(
        path.join("verify.lam"),
        format!("{}{guard}{}", &source[..pos], &source[pos..]),
    )?;
    save_verifier(path)?;
    fs::write(
        path.join("small.lam"),
        "fn main(src:u8[N])->Result<u32[_]>{let mut out=Vec::new();Ok(out)}",
    )?;
    for action in [
        &["small.lam", "--emit-bytecode"][..],
        &["small.lam", "--emit-keel"],
        &["small.lam", "--input", "[]"],
        &["bootstrap.lam", "--bootstrap"],
    ] {
        let error = host(path, &[action, &COMPILER, &VERIFIER], false);
        assert!(error.contains("check 888 failed"), "{error}");
        if action[1] == "--bootstrap" {
            assert!(error.contains("compiling the separate program"), "{error}");
        }
    }
    let tiny = "[2,0,0,24,1,0]";
    let emit = ["small.lam", "--emit-bytecode"];
    if CPU_USES_KEEL {
        fs::write(path.join("keel.json"), tiny)?;
        let error = host(path, &[&emit, &COMPILER, &VERIFIER, &LOWERER], false);
        assert!(
            error.contains("verifying lowerer bytecode") && error.contains("check 889 failed"),
            "{error}"
        );
    }
    fs::write(path.join("compiler.json"), tiny)?;
    let error = host(path, &[&emit, &COMPILER, &VERIFIER], false);
    assert!(
        error.contains("verifying compiler bytecode") && error.contains("check 889 failed"),
        "{error}"
    );
    Ok(())
}
