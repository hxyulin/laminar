//! A guarded block keeps each lane's initialized array slots private.
use laminar_core::{dsl::ScalarStmt, lang::host::HostProgram};

const BLOCK: &str = include_str!("../../../examples/host/block_relu.lam");

fn local(body: &str) -> String {
    BLOCK
        .replace("let i:", "local tmp: [f32; 2]; let i:")
        .replace("y[i] = max(x[i], 0.0);", body)
}

#[test]
fn a_write_preserves_previous_reads_and_other_slots() -> anyhow::Result<()> {
    let source = local(
        "tmp[0u] = x[i];
         tmp[1u] = tmp[0u] * 2.0;
         tmp[0u] = tmp[0u] + 1.0;
         y[i] = tmp[1u] + tmp[0u];",
    );
    let p = HostProgram::parse(&source, "main")?;
    let formatted = p.to_string();
    assert!(formatted.contains("local tmp: [f32; 2];"));
    let reparsed = HostProgram::parse(&formatted, "main")?;
    assert_eq!(reparsed.to_string(), formatted);
    assert_eq!(reparsed.kernel(), p.kernel());
    let [
        ScalarStmt::Let { name: first, .. },
        ScalarStmt::Let { name: second, .. },
        ScalarStmt::Let { name: third, .. },
        ScalarStmt::Store { .. },
    ] = p.kernel().stmts.as_slice()
    else {
        panic!("expected a separate binding for each write");
    };
    assert!(first != second && second != third && first != third);
    p.emit_rust()?;
    let exec = p.compile()?;
    let input: Vec<_> = (-128_i16..=128).map(f32::from).collect();
    let expected: Vec<_> = input.iter().map(|x| x * 3.0 + 1.0).collect();
    assert_eq!(exec.run(&input)?, expected);
    assert_eq!(exec.run(&[])?, Vec::<f32>::new());
    assert_eq!(exec.run(&[-1., 0., 1.])?, [-2., 1., 4.]);
    Ok(())
}

#[test]
fn a_read_requires_a_prior_write_to_that_exact_slot() {
    for (body, diagnostic) in [
        ("y[i] = tmp[0u];", "before initialization"),
        ("tmp[0u] = x[i]; y[i] = tmp[1u];", "before initialization"),
        (
            "tmp[0u] = tmp[0u] + x[i]; y[i] = tmp[0u];",
            "before initialization",
        ),
        ("tmp[2u] = x[i]; y[i] = x[i];", "out of bounds"),
        ("y[i] = tmp[2u];", "out of bounds"),
        ("tmp[i] = x[i]; y[i] = x[i];", "u32 literal"),
        ("tmp[0u] = x[i]; y[i] = tmp[i];", "u32 literal"),
        ("y[i] = tmp[0u + 0u];", "u32 literal"),
    ] {
        let error = HostProgram::parse(&local(body), "main").unwrap_err();
        assert!(error.message.contains(diagnostic), "{error} for {body}");
    }
}

#[test]
fn a_local_cannot_shadow_bindings_or_expand_global_access() -> anyhow::Result<()> {
    let source = local("tmp[0u] = x[i]; y[i] = tmp[0u];");
    for bad in [
        source.replace("tmp", "x"),
        source.replace("tmp", "y"),
        source.replace("tmp", "n"),
        source.replace("tmp", "i"),
        source.replace("f32; 2", "f32; 0"),
        source.replace("f32; 2", "f32; 65"),
        source.replace("f32; 2", "u32; 2"),
        source.replace("x[i]", "x[i + 1u]"),
        source.replace("x[i]", "y[i]"),
        source.replace("y[i] =", "y[i] = x[i]; y[i] ="),
        source.replace("y[i] = tmp[0u];", "y[i] = tmp[0u]; tmp[0u] = x[i];"),
        source.replace("y[i] = tmp[0u];", ""),
    ] {
        assert!(HostProgram::parse(&bad, "main").is_err(), "accepted {bad}");
    }
    let largest = source.replace("f32; 2", "f32; 64").replace("0u", "63u");
    let exec = HostProgram::parse(&largest, "main")?.compile()?;
    assert_eq!(exec.run(&[-3., 7.])?, [-3., 7.]);
    Ok(())
}

#[test]
fn a_state_update_must_depend_on_the_previous_value() -> anyhow::Result<()> {
    let source = local("tmp[0u] = x[i]; tmp[0u] = tmp[0u] + 2.0; x[i] = tmp[0u];")
        .replace("act x: f32,\n    out y: f32,", "state x: f32,")
        .replace("zeros::<f32>(N)?", "x")
        .replace("&x, &mut y", "&mut y");
    let p = HostProgram::parse(&source, "main")?;
    assert_eq!(p.compile()?.run(&[-3., 7.])?, [-1., 9.]);
    let overwritten = source.replace("tmp[0u] + 2.0", "2.0");
    let error = HostProgram::parse(&overwritten, "main").unwrap_err();
    assert!(error.message.contains("current state"), "{error}");
    Ok(())
}
