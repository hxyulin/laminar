#![cfg(feature = "keel")]

use std::fs;
use std::path::Path;
use std::process::{Command, Output};

fn cc(dir: &Path, arguments: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_laminar"))
        .current_dir(dir)
        .arg("cc")
        .args(arguments)
        .output()
        .unwrap()
}

fn success(output: &Output) {
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
}

#[test]
#[cfg(any(
    all(target_arch = "aarch64", target_os = "macos"),
    all(
        any(target_arch = "aarch64", target_arch = "x86_64"),
        target_os = "linux"
    )
))]
fn compiles_and_links_two_units_with_a_header() {
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path();
    fs::create_dir(dir.join("include")).unwrap();
    fs::write(dir.join("include/sum.h"), "int sum(const int *, int);\n").unwrap();
    fs::write(
        dir.join("sum.c"),
        r"
        #include <sum.h>
        int sum(const int *p, int n) {
            int total = BIAS;
            for (int i = 0; i < n; ++i) total += p[i];
            return total;
        }
    ",
    )
    .unwrap();
    fs::write(
        dir.join("main.c"),
        r#"
        #include <stdio.h>
        #include <sum.h>
        int main(void) {
            int values[] = {10, 20, 11};
            printf("%d\n", sum(values, 3));
            return 0;
        }
    "#,
    )
    .unwrap();
    success(&cc(dir, &["-Iinclude", "-DBIAS=1", "-c", "sum.c"]));
    success(&cc(
        dir,
        &["-I", "include", "main.c", "sum.o", "-o", "sample"],
    ));
    let output = Command::new(dir.join("sample")).output().unwrap();
    success(&output);
    assert_eq!(output.stdout, b"42\n");
}

#[test]
fn explicit_cross_target_and_preprocessed_round_trip() {
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path();
    fs::write(dir.join("defs.h"), "#define INC(x) ((x)+1)\n").unwrap();
    fs::write(dir.join("value.c"), "int value(int x) { return INC(x); }\n").unwrap();
    let linux = "x86_64-unknown-linux-gnu";
    success(&cc(
        dir,
        &[
            "--target",
            linux,
            "-E",
            "--include",
            "defs.h",
            "value.c",
            "-o",
            "value.i",
        ],
    ));
    let ir = cc(dir, &["--target", linux, "--emit-ir", "value.i"]);
    success(&ir);
    let text = String::from_utf8(ir.stdout).unwrap();
    assert!(
        text.contains("func @value") && text.contains("iadd"),
        "{text}"
    );
    for args in [
        &["--linux-kernel", "-c", "value.i"][..],
        &["--linux-kernel=vdso", "-c", "value.i"],
        &["--linux-kernel", "-c", "--include", "defs.h", "value.c"],
        &["--target", linux, "-c", "value.i"],
    ] {
        success(&cc(dir, args));
        let bytes = fs::read(dir.join("value.o")).unwrap();
        assert_eq!(&bytes[..6], b"\x7fELF\x02\x01");
        assert_eq!(&bytes[16..20], &[1, 0, 62, 0]); // ET_REL, EM_X86_64
        fs::remove_file(dir.join("value.o")).unwrap();
    }
}

#[test]
fn rejects_bad_modes_and_preserves_existing_files() {
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path();
    let invalid = "int broken( {\n";
    fs::write(dir.join("bad.c"), invalid).unwrap();
    fs::write(dir.join("old.o"), "unchanged").unwrap();
    let bad = cc(
        dir,
        &["--target", "x86_64-linux-gnu", "-c", "bad.c", "-o", "old.o"],
    );
    assert!(!bad.status.success());
    assert!(String::from_utf8_lossy(&bad.stderr).contains("bad.c:"));
    assert_eq!(fs::read_to_string(dir.join("old.o")).unwrap(), "unchanged");
    let valid = "int value(void) { return 3; }\n";
    fs::write(dir.join("good.c"), valid).unwrap();
    for args in [
        &["--target", "wasm32-unknown-unknown", "-c", "good.c"][..],
        &[
            "--linux-kernel",
            "--target",
            "aarch64-apple-darwin",
            "-c",
            "good.c",
        ],
        &["--linux-kernel", "good.c"],
        &["-c", "-E", "good.c"],
        &["-c", "good.c", "-o", "./good.c"],
        &["-c", "good.c", "good.c"],
    ] {
        assert!(!cc(dir, args).status.success(), "{args:?}");
    }
    assert_eq!(fs::read_to_string(dir.join("good.c")).unwrap(), valid);
}
