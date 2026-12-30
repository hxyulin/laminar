//! Compare `--frontend laminar` with the Rust frontend through the CLI.
use std::{fs, path::Path, process::Command};

use laminar_runtime::host::CPU_USES_KEEL;

const SOURCE: &str = r"mod child;
kernel affine(act x: f32, out y: f32, param n: u32) {
    map i in 0..n { y[i] = x[i] * 2.0 + 1.0; }
}
";
const CHILD: &str = r#"#[doc("Add {K} on {T}")]
kernel offset<T: dtype, comptime K: u32 = 1>(act x: T, out y: T, param n: u32) {
    map i in 0..n { y[i] = x[i] + f32(comptime(K)); }
}
export offset<f32> as "offset_{T}_{K}";
"#;

struct Output {
    success: bool,
    stdout: String,
    stderr: String,
}

fn laminar(dir: &Path, cache: &Path, args: &[&str]) -> Output {
    let result = Command::new(env!("CARGO_BIN_EXE_laminar"))
        .current_dir(dir)
        .env_remove("LAMINAR_STDLIB_PATH")
        .env("LAMINAR_CACHE_DIR", cache)
        .args(args)
        .output()
        .unwrap();
    Output {
        success: result.status.success(),
        stdout: String::from_utf8(result.stdout).unwrap(),
        stderr: String::from_utf8(result.stderr).unwrap(),
    }
}

/// Run with both frontends and require the same result.
fn compare(dir: &Path, args: &[&str]) -> Output {
    let cache = dir.join("cache");
    let rust = laminar(dir, &cache, args);
    let own = laminar(dir, &cache, &[args, &["--frontend", "laminar"]].concat());
    assert_eq!(own.success, rust.success, "{args:?} {}", own.stderr);
    assert_eq!(own.stdout, rust.stdout, "{args:?}");
    assert_eq!(own.stderr, rust.stderr, "{args:?}");
    own
}

#[test]
fn builtin_frontend_matches_rust_across_commands() -> anyhow::Result<()> {
    let dir = tempfile::tempdir()?;
    let path = dir.path();
    fs::write(path.join("root.lam"), SOURCE)?;
    fs::write(path.join("child.lam"), CHILD)?;
    let check = compare(path, &["check", "root.lam"]);
    assert!(check.stdout.contains("offset_f32_1"), "{}", check.stdout);
    for arch in ["cuda-sm120a", "metal", "vulkan", "cpu-neon"] {
        let args = ["emit", "root.lam", "--arch", arch, "--kernel", "affine"];
        assert!(compare(path, &args).success, "{arch}");
    }
    assert!(compare(path, &["expand", "root.lam"]).success);
    assert!(compare(path, &["symbols", "--path", "child.lam"]).success);
    compare(path, &["fmt", "root.lam"]);

    // Only the Laminar frontend saves native images, one for each pass.
    let images = path.join("cache/kernels");
    let count = fs::read_dir(&images).map_or(0, Iterator::count);
    assert_eq!(count, if CPU_USES_KEEL { 2 } else { 0 });

    fs::write(path.join("child.lam"), "kernel broken(act x: ) {}")?;
    let error = compare(path, &["check", "root.lam"]);
    assert!(!error.success && error.stderr.contains("child.lam"));
    Ok(())
}

#[test]
fn builtin_frontend_formats_in_place() -> anyhow::Result<()> {
    let dir = tempfile::tempdir()?;
    let path = dir.path();
    let file = path.join("child.lam");
    let formatted = [&[][..], &["--frontend", "laminar"]].map(|frontend| {
        fs::write(&file, CHILD).unwrap();
        let args = [&["fmt", "--write", "child.lam"], frontend].concat();
        assert!(laminar(path, path, &args).success);
        fs::read_to_string(&file).unwrap()
    });
    assert_ne!(formatted[0], CHILD);
    assert_eq!(formatted[0], formatted[1]);
    Ok(())
}

#[test]
fn builtin_frontend_never_falls_back_to_rust() -> anyhow::Result<()> {
    let dir = tempfile::tempdir()?;
    let path = dir.path();
    let named = laminar(path, path, &["check", "rms_norm", "--frontend", "laminar"]);
    assert!(!named.success);
    assert!(named.stderr.contains("requires existing files"));
    fs::write(path.join("root.lam"), SOURCE)?;
    for extra in [
        ["--lexer-bytecode", "lexer.json"],
        ["--stdlib", "."],
        ["--host-entry", "main"],
    ] {
        let args = [&["check", "root.lam", "--frontend", "laminar"], &extra[..]].concat();
        let error = laminar(path, path, &args);
        assert!(!error.success && error.stderr.contains("cannot be used with"));
    }
    Ok(())
}
