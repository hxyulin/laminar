use serde_json::{Value, json};
use std::{
    fs,
    process::{Command, Output},
};

fn invoke(args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_laminar"))
        .current_dir(concat!(env!("CARGO_MANIFEST_DIR"), "/../../examples/host"))
        .args(args)
        .output()
        .unwrap()
}

fn output(args: &[&str]) -> String {
    let result = invoke(args);
    assert!(
        result.status.success(),
        "{args:?}: {}",
        String::from_utf8_lossy(&result.stderr)
    );
    String::from_utf8(result.stdout).unwrap()
}

#[test]
fn check_and_format_host_files_only_when_selected() -> anyhow::Result<()> {
    let dir = tempfile::tempdir()?;
    let file = dir.path().join("host.lam");
    let path = file.to_str().unwrap();
    let canonical = include_str!("../../../examples/host/scan.lam");
    fs::write(&file, canonical.replace("fn inclusive", "fn     inclusive"))?;
    assert!(output(&["check", "--host-entry", "inclusive", path]).contains("inclusive"));
    assert_eq!(
        output(&["fmt", "--host-entry", "inclusive", path]),
        canonical
    );
    assert!(
        !invoke(&["fmt", "--host-entry", "inclusive", "--check", path])
            .status
            .success()
    );
    output(&["fmt", "--host-entry", "inclusive", "--write", path]);
    assert_eq!(fs::read_to_string(&file)?, canonical);
    output(&["fmt", "--host-entry", "inclusive", "--check", path]);
    let with_comment = format!("// annotation\n{canonical}");
    fs::write(&file, &with_comment)?;
    assert!(
        !invoke(&["fmt", "--host-entry", "inclusive", "--write", path])
            .status
            .success()
    );
    assert_eq!(fs::read_to_string(&file)?, with_comment);
    let literal = include_str!("../../../examples/host/postfix.lam")
        .replace("invalid instruction", "https://example.test/*");
    fs::write(&file, literal.replace("fn main", "fn   main"))?;
    output(&["fmt", "--host-entry", "main", "--write", path]);
    assert_eq!(fs::read_to_string(&file)?, literal);
    Ok(())
}

#[test]
fn host_symbols_report_declarations_and_stage_locations() -> anyhow::Result<()> {
    let all: Vec<Value> = serde_json::from_str(&output(&[
        "symbols",
        "--host-entry",
        "main",
        "-p",
        "postfix.lam",
        "-p",
        "token_spans.lam",
        "--json",
    ]))?;
    let find = |name: &str| all.iter().find(|v| v["name"] == name).unwrap();
    for (name, kind, line, col) in [
        ("Kind", "enum", 1, 6),
        ("Token", "struct", 3, 8),
        ("encode", "kernel", 5, 8),
        ("validate_stack", "fn", 9, 4),
    ] {
        let symbol = find(name);
        assert_eq!(symbol["kind"], kind);
        assert_eq!(symbol["line"], line);
        assert_eq!(symbol["col"], col);
    }
    let encode = find("main::encode#2");
    assert_eq!(encode["line"], 28);
    assert_eq!(encode["stage"]["declaration"], json!([5, 8]));
    assert_eq!(encode["stage"]["device"], "Cpu");
    assert!(find("main::compact#1")["stage"]["declaration"].is_null());
    let scale = output(&[
        "symbols",
        "*scale*",
        "--host-entry",
        "main",
        "-p",
        "integers.lam",
    ]);
    assert!(scale.contains("captures=[0]"));
    assert!(!scale.contains("positive"));
    Ok(())
}

#[test]
fn qualified_symbols_use_the_function_name_position() -> anyhow::Result<()> {
    let symbols: Vec<Value> = serde_json::from_str(&output(&[
        "symbols",
        "lexer::lex",
        "--host-entry",
        "main",
        "-p",
        "bootstrap.lam",
        "--json",
    ]))?;
    let source = include_str!("../../../examples/host/bootstrap.lam");
    let line = source
        .lines()
        .position(|line| line.starts_with("    fn lex("))
        .unwrap()
        + 1;
    assert_eq!(symbols.len(), 1);
    assert_eq!(symbols[0]["name"], "lexer::lex");
    assert_eq!(symbols[0]["kind"], "fn");
    assert_eq!(symbols[0]["line"], line);
    assert_eq!(symbols[0]["col"], 8);
    assert_eq!(
        output(&["expand", "--host-entry", "main", "bootstrap.lam"]),
        source
    );
    Ok(())
}

#[test]
fn expansion_keeps_the_program_and_provenance() -> anyhow::Result<()> {
    let expanded = output(&["expand", "--host-entry", "main", "postfix.lam"]);
    assert!(expanded.contains("main::compact#1"));
    assert!(expanded.ends_with(include_str!("../../../examples/host/postfix.lam")));
    let dir = tempfile::tempdir()?;
    let file = dir.path().join("out.lam");
    output(&[
        "expand",
        "--host-entry",
        "main",
        "postfix.lam",
        "--kernel",
        "enc*",
        "-o",
        file.to_str().unwrap(),
    ]);
    let filtered = fs::read_to_string(file)?;
    assert!(filtered.contains("kernel encode("));
    assert!(!filtered.contains("kernel mark("));
    assert!(!filtered.contains("fn main("));
    let jobs = output(&["expand", "--host-entry", "main", "jobs.lam"]);
    assert!(jobs.contains("main::square#0"));
    assert!(jobs.contains("main::square#1"));
    Ok(())
}

#[test]
fn incompatible_or_missing_host_options_are_errors() {
    for args in [
        &["check", "--host-entry", "bad", "postfix.lam"][..],
        &[
            "check",
            "--host-entry",
            "main",
            "postfix.lam",
            "--verify-lowered",
        ],
        &["symbols", "--host-entry", "main"],
        &[
            "symbols",
            "--host-entry",
            "main",
            "-p",
            "postfix.lam",
            "--templates",
        ],
        &[
            "expand",
            "--host-entry",
            "main",
            "postfix.lam",
            "--kernel",
            "unknown",
        ],
    ] {
        assert!(!invoke(args).status.success(), "{args:?}");
    }
}
