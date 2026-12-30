//! CLI contract for experimental host modules.

use std::{
    fs,
    path::Path,
    process::{Command, Output},
};

const CPU_VARIANT: &str = if laminar_runtime::host::CPU_USES_KEEL {
    "variant=cpu-keel-jit-f32"
} else {
    "variant=cpu-block-ir-f32"
};

fn cpu_transfer(input: usize, output: usize) -> String {
    if laminar_runtime::host::CPU_USES_KEEL {
        "stage_in=0B read_out=0B".to_owned()
    } else {
        format!("stage_in={input}B read_out={output}B")
    }
}

const CPU: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/../../examples/host/twice.lam");
const METAL: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../../examples/host/twice_metal.lam"
);

fn host(file: impl AsRef<Path>, args: &[&str]) -> Command {
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_laminar"));
    cmd.arg("host").arg(file.as_ref()).args(args);
    cmd
}

fn stdout(result: Output) -> String {
    assert!(
        result.status.success(),
        "{}",
        String::from_utf8_lossy(&result.stderr)
    );
    String::from_utf8(result.stdout).unwrap()
}

#[test]
fn host_check_format_plan_and_run() {
    let cpu = |args: &[&str]| stdout(host(CPU, args).output().unwrap());
    assert!(cpu(&[]).contains("Cpu.run(twice)"));
    assert_eq!(
        cpu(&["--format"]),
        include_str!("../../../examples/host/twice.lam")
    );
    assert_eq!(cpu(&["--input", "[-2,0,3]"]).trim(), "[-4.0,0.0,6.0]");
    assert_eq!(cpu(&["--input", "[]"]).trim(), "[]");
    assert!(cpu(&["--plan", "0"]).contains("dispatches=0"));
    let plan = cpu(&["--plan", "257"]);
    assert!(plan.contains(CPU_VARIANT));
    assert!(plan.contains("bind=x.len() N=257 device=Cpu"));
    assert!(plan.contains("inlined=demo"));
    assert!(plan.contains("grid=[2, 1, 1]"));
    assert!(plan.contains(&format!("{} wait=synchronous", cpu_transfer(1028, 1028))));
}

#[test]
fn host_rejects_conflicting_actions_and_invalid_json_tensors() {
    for args in [
        &["--input", "[]", "--plan", "0"][..],
        &["--emit-rust", "--input", "[]"],
        &["--emit-rust", "--plan", "257"],
        &["--emit-rust", "--format"],
        &["--input", "[[1.0]]"],
        &["--input", "[1e60]"],
        &["--input", "[3e38]"],
        &["--entry", "unknown"],
    ] {
        let result = host(CPU, args).output().unwrap();
        assert!(!result.status.success(), "{args:?}");
        assert_eq!(result.stdout, Vec::<u8>::new());
        assert!(result.stderr.starts_with(b"error:"), "{args:?}");
    }
}

#[test]
fn gpu_checks_are_offline_and_unavailable_ordinals_are_never_substituted() -> anyhow::Result<()> {
    let temp = tempfile::tempdir()?;
    let path = temp.path().join("unavailable.lam");
    let source = fs::read_to_string(METAL)?.replace("Gpu::new(0)", "Gpu::new(1)");
    fs::write(&path, &source)?;
    // A regular file cannot be opened as a cache directory. Even on a Metal
    // host these checks must not need a runtime or the Objective-C++ shim.
    let offline = |args: &[&str]| host(&path, args).env("LAMINAR_CACHE_DIR", &path).output();
    assert!(stdout(offline(&[])?).contains("Gpu(1).run(twice)"));
    assert_eq!(stdout(offline(&["--format"])?), source);
    let cpu = host(CPU, &["--input", "[3]"])
        .env("LAMINAR_CACHE_DIR", &path)
        .output()?;
    assert_eq!(stdout(cpu).trim(), "[6.0]");
    for args in [["--plan", "257"], ["--input", "[3]"], ["--input", "[]"]] {
        let result = host(&path, &args).output()?;
        assert!(!result.status.success(), "{args:?}");
        assert_eq!(result.stdout, Vec::<u8>::new());
        let error = String::from_utf8(result.stderr)?;
        assert!(error.contains("Gpu::new(1)"), "{error}");
    }
    Ok(())
}

#[test]
fn metal_example_runs_the_same_kernel_or_reports_no_adapter() -> anyhow::Result<()> {
    assert_eq!(
        fs::read_to_string(METAL)?,
        fs::read_to_string(CPU)?.replace("Cpu::new()", "Gpu::new(0)")
    );
    let available =
        laminar_runtime::MetalRuntime::is_available(&laminar_runtime::KernelCache::default_dir()?);
    let run = host(METAL, &["--input", "[-2,0,3]"]).output()?;
    if !available && std::env::var("LAMINAR_REQUIRE_METAL").as_deref() != Ok("1") {
        assert!(!run.status.success());
        assert_eq!(run.stdout, Vec::<u8>::new());
        let error = String::from_utf8(run.stderr)?;
        assert!(error.contains("Gpu::new(0)"), "{error}");
        return Ok(());
    }
    assert_eq!(stdout(run).trim(), "[-4.0,0.0,6.0]");
    let plan = stdout(host(METAL, &["--plan", "257"]).output()?);
    assert!(plan.contains("kernel=twice variant=metal-block-ir-f32"));
    assert!(plan.contains("metal_device="));
    assert!(plan.contains("storage=shared"));
    assert!(plan.contains("device=Gpu(0)"));
    assert!(plan.contains("grid=[2, 1, 1]"));
    assert!(
        plan.contains("dispatches=1 stage_in=1028B read_out=1028B wait=command-buffer-completion")
    );
    let empty = stdout(host(METAL, &["--plan", "0"]).output()?);
    assert!(empty.contains("dispatches=0 stage_in=0B read_out=0B wait=none"));
    assert_eq!(
        stdout(host(METAL, &["--input", "[]"]).output()?).trim(),
        "[]"
    );
    Ok(())
}

const MAP: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/../../examples/host/map.lam");
const ZIP: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/../../examples/host/zip.lam");
const ENHANCE: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../../examples/host/enhance.lam"
);

#[test]
fn callbacks_accept_named_inputs_and_bind_in_declaration_order() -> anyhow::Result<()> {
    for file in [MAP, ZIP, ENHANCE] {
        let formatted = stdout(host(file, &["--format"]).output()?);
        assert_eq!(formatted, fs::read_to_string(file)?);
    }
    for json in ["[-2,3]", r#"{"x":[-2,3]}"#] {
        assert_eq!(
            stdout(host(MAP, &["--input", json]).output()?).trim(),
            "[4.0,9.0]"
        );
    }
    for (json, expected) in [
        (r#"{"y":[10,20],"gain":2,"x":[1,-3]}"#, "[12.0,14.0]"),
        (r#"{"x":[1,-3],"y":[10,20],"gain":0.5}"#, "[10.5,18.5]"),
        (r#"{"gain":2,"x":[],"y":[]}"#, "[]"),
    ] {
        assert_eq!(
            stdout(host(ZIP, &["--input", json]).output()?).trim(),
            expected
        );
    }
    let plan = stdout(host(ZIP, &["--plan", "257"]).output()?);
    assert!(
        plan.contains("inputs=[x,y] captures=[gain] result=return"),
        "{plan}"
    );
    assert!(
        plan.contains(&format!(
            "dispatches=1 {} wait=synchronous",
            cpu_transfer(2056, 1028)
        )),
        "{plan}"
    );
    Ok(())
}

#[test]
fn reject_incomplete_mistyped_and_mismatched_bindings() -> anyhow::Result<()> {
    for (json, message) in [
        ("[1,2]", "JSON object"),
        (r#"{"x":[],"y":[]}"#, "missing scalar `gain`"),
        (r#"{"x":[],"gain":1}"#, "missing tensor `y`"),
        (
            r#"{"x":[],"y":[],"gain":1,"bias":2}"#,
            "unknown entry parameter `bias`",
        ),
        (r#"{"x":[1],"y":[],"gain":1}"#, "length 0, expected 1"),
        (
            r#"{"x":[1],"y":[[1]],"gain":1}"#,
            "rank-one f32 array for `y`",
        ),
        (r#"{"x":[],"y":[],"gain":[]}"#, "scalar f32 for `gain`"),
        (
            r#"{"x":[],"y":[],"gain":1e60}"#,
            "scalar `gain` exceeds finite f32",
        ),
        (
            r#"{"x":[1e60],"y":[1],"gain":0}"#,
            "tensor `x` exceeds finite f32",
        ),
    ] {
        let bad = host(ZIP, &["--input", json]).output()?;
        assert!(!bad.status.success(), "{json}");
        assert_eq!(bad.stdout, Vec::<u8>::new());
        let error = String::from_utf8(bad.stderr)?;
        assert!(error.contains(message), "{json}: {error}");
    }
    Ok(())
}

#[test]
fn mixed_pipeline_reports_both_stages_and_clamps_before_silu() -> anyhow::Result<()> {
    let offline = stdout(host(ENHANCE, &[]).output()?);
    assert!(offline.contains("Cpu.run(") && offline.contains("Gpu(0).run("));
    let available =
        laminar_runtime::MetalRuntime::is_available(&laminar_runtime::KernelCache::default_dir()?);
    let plan = host(ENHANCE, &["--plan", "257"]).output()?;
    if !available && std::env::var("LAMINAR_REQUIRE_METAL").as_deref() != Ok("1") {
        assert!(!plan.status.success());
        assert!(String::from_utf8(plan.stderr)?.contains("Gpu::new(0)"));
        return Ok(());
    }
    let plan = stdout(plan);
    let (cpu, gpu) = plan.split_once("stage=2 ").expect("two stages");
    assert!(cpu.contains(CPU_VARIANT));
    assert!(cpu.contains("inputs=[x] captures=[] result=clean"));
    assert!(gpu.contains("variant=metal-block-ir-f32"));
    assert!(gpu.contains("inputs=[clean] captures=[gain] result=return"));
    let bytes = if laminar_runtime::host::CPU_USES_KEEL {
        1028
    } else {
        2056
    };
    assert!(gpu.contains(&format!(
        "total dispatches=2 stage_in={bytes}B read_out={bytes}B"
    )));
    let empty = stdout(host(ENHANCE, &["--plan", "0"]).output()?);
    assert!(empty.contains("total dispatches=0 stage_in=0B read_out=0B"));

    let input = r#"{"gain":0.25,"x":[-30,-2,0,3,30]}"#;
    let run = stdout(host(ENHANCE, &["--input", input]).output()?);
    let actual: Vec<f32> = serde_json::from_str(&run)?;
    let expected = [-10_f32, -2., 0., 3., 10.].map(|x| {
        let z = x * 0.25;
        z / (1. + (-z).exp())
    });
    assert_eq!(actual.len(), expected.len());
    for (got, want) in actual.into_iter().zip(expected) {
        assert!((got - want).abs() < 1e-5, "{got} vs {want}");
    }
    Ok(())
}

#[test]
fn plan_names_captures_by_first_use_but_inputs_bind_by_name() -> anyhow::Result<()> {
    let temp = tempfile::tempdir()?;
    let path = temp.path().join("multiple.lam");
    fs::write(
        &path,
        "fn main(data: f32[N], offset: f32, scale: f32) -> Result<f32[N]> {
            let dev = Cpu::new()?;
            dev.map(&data, |x| x * scale + offset * scale)
        }",
    )?;
    let plan = stdout(host(&path, &["--plan", "1"]).output()?);
    assert!(
        plan.contains("inputs=[data] captures=[scale,offset]"),
        "{plan}"
    );
    let input = r#"{"scale":3,"data":[4],"offset":2}"#;
    assert_eq!(
        stdout(host(&path, &["--input", input]).output()?).trim(),
        "[18.0]"
    );
    Ok(())
}

#[test]
fn dynamic_plans_are_offline_and_keep_both_paths() {
    let root = Path::new(CPU).parent().unwrap();
    for example in ["choose.lam", "repeat.lam", "threshold.lam"] {
        let file = root.join(example);
        let invoke = |args: &[&str]| {
            stdout(
                host(&file, args)
                    .env("LAMINAR_CACHE_DIR", CPU)
                    .output()
                    .unwrap(),
            )
        };
        assert!(invoke(&[]).contains("dynamic control flow"));
        let source = fs::read_to_string(file.as_path()).unwrap();
        assert_eq!(invoke(&["--format"]), source);
        let plan = invoke(&["--plan", "257"]);
        assert!(plan.contains("dispatches=path-dependent"));
        assert!(plan.contains("grid=[2, 1, 1]"));
        assert!(plan.contains(&source));
    }
}

#[test]
fn host_counts_and_reads_validate_json_before_returning_output() {
    let root = Path::new(CPU).parent().unwrap();
    let repeat = |input: &str| {
        host(root.join("repeat.lam"), &["--input", input])
            .output()
            .unwrap()
    };
    let threshold = |input: &str| {
        host(root.join("threshold.lam"), &["--input", input])
            .output()
            .unwrap()
    };
    assert_eq!(
        stdout(repeat(r#"{"steps":3,"x":[1,-2],"gain":2}"#)).trim(),
        "[8.0,-16.0]"
    );
    assert_eq!(
        stdout(repeat(r#"{"steps":0,"x":[1,-2],"gain":2}"#)).trim(),
        "[1.0,-2.0]"
    );
    for value in ["-1", "0.5", "4294967296", "null", "true"] {
        let result = repeat(&format!(r#"{{"x":[],"gain":1,"steps":{value}}}"#));
        assert!(!result.status.success());
        assert!(String::from_utf8_lossy(&result.stderr).contains("expected a u32 for `steps`"));
    }
    let missing = repeat(r#"{"x":[],"gain":1}"#);
    assert!(String::from_utf8_lossy(&missing.stderr).contains("missing count `steps`"));
    assert_eq!(stdout(threshold("[3]")).trim(), "[9.0]");
    assert_eq!(stdout(threshold("[-2]")).trim(), "[-2.0]");
    for input in ["[]", "[1,2]"] {
        let result = threshold(input);
        assert!(!result.status.success());
        assert!(String::from_utf8_lossy(&result.stderr).contains("read_one"));
    }
}

#[test]
fn window_plans_separate_parent_and_view_extents() -> anyhow::Result<()> {
    let file = Path::new(CPU).parent().unwrap().join("window.lam");
    let invoke = |args: &[&str]| host(&file, args).output();
    assert_eq!(stdout(invoke(&["--format"])?), fs::read_to_string(&file)?);
    let plan = stdout(invoke(&["--plan", "257"])?);
    assert!(plan.contains("N=257"));
    assert!(plan.contains("input_bytes=1028 map_lengths=operand-dependent result=f32[_]"));
    assert!(!plan.contains("per_map grid="));
    for (start, end, expected) in [(1, 3, "[4.0,6.0]"), (4, 4, "[]")] {
        let json = format!(r#"{{"end":{end},"x":[1,2,3,4],"start":{start}}}"#);
        assert_eq!(stdout(invoke(&["--input", &json])?).trim(), expected);
    }
    let invalid = invoke(&["--input", r#"{"x":[1,2,3],"start":2,"end":4}"#])?;
    assert!(!invalid.status.success());
    assert!(String::from_utf8_lossy(&invalid.stderr).contains("slice 2..4"));
    Ok(())
}

const MATRIX: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../../examples/host/matrix.lam"
);

#[test]
fn matrix_plans_and_json_results_preserve_both_dimensions() -> anyhow::Result<()> {
    let invoke = |args: &[&str]| host(MATRIX, args).output();
    assert_eq!(stdout(invoke(&["--format"])?), fs::read_to_string(MATRIX)?);
    let plan = stdout(invoke(&["--plan", "2x3"])?);
    assert!(plan.contains("R=2 C=3"), "{plan}");
    assert!(
        plan.contains("input=f32[2, 3] output=fresh-f32[2, 3]"),
        "{plan}"
    );
    assert!(plan.contains(&cpu_transfer(24, 24)), "{plan}");
    for (input, expected) in [
        (
            r#"{"x":{"shape":[2,3],"data":[1,-2,3,-4,5,6]}}"#,
            r#"{"shape":[2,3],"data":[2.0,-4.0,6.0,-8.0,10.0,12.0]}"#,
        ),
        (
            r#"{"x":{"shape":[0,7],"data":[]}}"#,
            r#"{"shape":[0,7],"data":[]}"#,
        ),
        (
            r#"{"x":{"data":[],"shape":[9,0]}}"#,
            r#"{"shape":[9,0],"data":[]}"#,
        ),
    ] {
        let output = stdout(invoke(&["--input", input])?);
        assert_eq!(
            serde_json::from_str::<serde_json::Value>(&output)?,
            serde_json::from_str::<serde_json::Value>(expected)?
        );
    }
    let empty = stdout(invoke(&["--plan", "0x3"])?);
    assert!(empty.contains("R=0 C=3"), "{empty}");
    assert!(
        empty.contains("dispatches=0 stage_in=0B read_out=0B"),
        "{empty}"
    );
    Ok(())
}

#[test]
fn matrix_shape_and_storage_errors_do_not_infer_or_flatten_axes() -> anyhow::Result<()> {
    for size in ["6", "2.5x3", "2x", "2x3x1", "0x4294967296", "65536x65536"] {
        let result = host(MATRIX, &["--plan", size]).output()?;
        assert!(!result.status.success(), "{size}");
        assert_eq!(result.stdout, Vec::<u8>::new());
    }
    assert!(!host(CPU, &["--plan", "2x3"]).output()?.status.success());
    for input in [
        "[]",
        r#"{"x":[1,2]}"#,
        r#"{"x":[[1,2],[1,2]]}"#,
        r#"{"x":{"shape":[2],"data":[1,2]}}"#,
        r#"{"x":{"shape":[1,2,1],"data":[1,2]}}"#,
        r#"{"x":{"shape":[-1,0],"data":[]}}"#,
        r#"{"x":{"shape":[0,4294967296],"data":[]}}"#,
        r#"{"x":{"shape":[2,2],"data":[1,2]}}"#,
        r#"{"x":{"shape":[2,2],"data":[[1,2],[3,4]]}}"#,
        r#"{"x":{"shape":[0,1],"data":[],"stride":1}}"#,
        r#"{"x":{"shape":[1,1],"data":[1e60]}}"#,
        r#"{"x":{"shape":[1,1],"data":[3e38]}}"#,
    ] {
        let result = host(MATRIX, &["--input", input]).output()?;
        assert!(!result.status.success(), "{input}");
        assert_eq!(result.stdout, Vec::<u8>::new());
    }
    Ok(())
}

#[test]
fn matrix_zips_bind_parameters_and_reject_shape_mismatch_before_device_work() -> anyhow::Result<()>
{
    let temp = tempfile::tempdir()?;
    let path = temp.path().join("pair.lam");
    let source =
        "fn main(a: f32[M, K], b: f32[M, K], scale: f32, steps: u32) -> Result<f32[M, K]> {
        let cpu = Cpu::new()?;
        let mut y = a;
        for i in 0..steps {
            y = cpu.zip(&y, &b, |v, w| v + w * scale)?;
        }
        Ok(y)
    }";
    fs::write(&path, source)?;
    let input = r#"{"steps":2,"a":{"shape":[1,2],"data":[1,0]},"scale":0.5,"b":{"shape":[1,2],"data":[3,4]}}"#;
    let result = stdout(host(&path, &["--input", input]).output()?);
    assert_eq!(
        serde_json::from_str::<serde_json::Value>(&result)?,
        serde_json::json!({"shape":[1,2],"data":[4.0,4.0]})
    );
    let plan = stdout(host(&path, &["--plan", "1x2"]).output()?);
    assert!(plan.contains("M=1 K=2 dispatch_sites=1"), "{plan}");
    fs::write(
        &path,
        "fn main(a: f32[R, C], b: f32[R, C]) -> Result<f32[R, C]> {
        let dev = Gpu::new(7)?;
        dev.zip(&a, &b, |v, w| v + w)
    }",
    )?;
    for json in [
        r#"{"a":{"shape":[2,3],"data":[1,2,3,4,5,6]},"b":{"shape":[3,2],"data":[1,2,3,4,5,6]}}"#,
        r#"{"a":{"shape":[0,3],"data":[]},"b":{"shape":[3,0],"data":[]}}"#,
    ] {
        let result = host(&path, &["--input", json]).output()?;
        assert!(!result.status.success());
        let err = String::from_utf8(result.stderr)?;
        assert!(err.contains("shape") && !err.contains("Gpu::new"), "{err}");
    }
    Ok(())
}

#[test]
fn tuple_row_and_buffer_examples_preserve_json_layouts() -> anyhow::Result<()> {
    let dir = Path::new(CPU).parent().unwrap();
    for (file, input, expected) in [
        (
            "split_sign",
            "[-2,0,3]",
            serde_json::json!([[0.0, 0.0, 3.0], [2.0, 0.0, 0.0]]),
        ),
        (
            "rectify_into",
            "[-2,0,3]",
            serde_json::json!([0.0, 0.0, 3.0]),
        ),
        (
            "row_sums",
            r#"{"x":{"shape":[2,3],"data":[1,2,3,4,5,6]}}"#,
            serde_json::json!([6.0, 15.0]),
        ),
        (
            "normalize",
            r#"{"x":{"shape":[2,2],"data":[1,1,1,1]},"eps":3}"#,
            serde_json::json!([{"shape":[2,2],"data":[0.5,0.5,0.5,0.5]},[0.5,0.5]]),
        ),
        (
            "normalize",
            r#"{"x":{"shape":[0,7],"data":[]},"eps":1}"#,
            serde_json::json!([{"shape":[0,7],"data":[]},[]]),
        ),
    ] {
        let source = dir.join(format!("{file}.lam"));
        assert_eq!(
            stdout(host(&source, &["--format"]).output()?),
            fs::read_to_string(&source)?
        );
        let out = stdout(host(source, &["--input", input]).output()?);
        assert_eq!(serde_json::from_str::<serde_json::Value>(&out)?, expected);
    }
    let norm = dir.join("normalize.lam");
    let plan = stdout(host(&norm, &["--plan", "2x3"]).output()?);
    assert!(
        plan.contains("grid=[2, 1, 1]") && plan.contains("output_bytes=[24, 8]"),
        "{plan}"
    );
    for input in [
        r#"{"x":{"shape":[2,0],"data":[]},"eps":1}"#,
        r#"{"x":{"shape":[1,1],"data":[2]},"eps":0}"#,
    ] {
        let out = host(&norm, &["--input", input]).output()?;
        assert!(!out.status.success() && out.stdout.is_empty());
    }
    Ok(())
}

#[test]
fn state_loop_reports_the_cpu_variant_and_uses_the_explicit_count() -> anyhow::Result<()> {
    #[cfg(all(
        feature = "keel",
        any(
            all(target_arch = "aarch64", target_os = "macos"),
            all(target_arch = "x86_64", target_os = "linux")
        )
    ))]
    assert_eq!(laminar_runtime::host::CPU_VARIANT, "cpu-keel-jit-f32");
    let file = Path::new(CPU)
        .parent()
        .unwrap()
        .join("add_bias_inplace.lam");
    let invoke = |args: &[&str]| host(&file, args).output();
    assert_eq!(stdout(invoke(&["--format"])?), fs::read_to_string(&file)?);
    let plan = stdout(invoke(&["--plan", "257"])?);
    assert!(plan.contains(&format!("cpu_{CPU_VARIANT}")), "{plan}");
    assert!(plan.contains("dispatch_sites=1"), "{plan}");
    let output = stdout(invoke(&[
        "--input",
        r#"{"x":[-1,0,2],"bias":0.5,"steps":3}"#,
    ])?);
    assert_eq!(output.trim(), "[0.5,1.5,3.5]");
    Ok(())
}

#[test]
fn multi_input_state_plan_preserves_access_modes_and_parameter_order() -> anyhow::Result<()> {
    let source = Path::new(CPU).parent().unwrap().join("accumulate.lam");
    let invoke = |args: &[&str]| host(&source, args).output();
    assert_eq!(stdout(invoke(&["--format"])?), fs::read_to_string(&source)?);
    let plan = stdout(invoke(&["--plan", "257"])?);
    assert!(
        plan.contains("kernel=accumulate buffers=[read x, read y, read/write acc]"),
        "{plan}"
    );
    let input = r#"{"steps":2,"initial":[10,20],"gain":2,"y":[3,4],"x":[1,-2]}"#;
    assert_eq!(stdout(invoke(&["--input", input])?).trim(), "[20.0,20.0]");
    let invalid = invoke(&["--input", &input.replace("[3,4]", "[3]")])?;
    assert!(!invalid.status.success());
    assert_eq!(invalid.stdout, Vec::<u8>::new());
    Ok(())
}

#[test]
fn guarded_block_reports_its_exact_grid_and_checks_the_schedule() -> anyhow::Result<()> {
    let path = Path::new(CPU).parent().unwrap().join("block_relu.lam");
    let invoke = |args: &[&str]| host(&path, args).output();
    let source = fs::read_to_string(&path)?;
    assert_eq!(stdout(invoke(&["--format"])?), source);
    for (n, groups) in [("0", 0), ("128", 1), ("257", 3)] {
        let plan = stdout(invoke(&["--plan", n])?);
        assert!(
            plan.contains(&format!(
                "kernel=block_relu grid=[{groups}, 1, 1] block=[128, 1, 1]"
            )),
            "{plan}"
        );
        assert!(!plan.contains("per_map"));
    }
    assert_eq!(
        stdout(invoke(&["--input", "[-1,0,4]"])?).trim(),
        "[0.0,0.0,4.0]"
    );
    let dir = tempfile::tempdir()?;
    let bad = dir.path().join("bad.lam");
    fs::write(&bad, source.replace("threads: 128", "threads: 64"))?;
    let output = host(&bad, &["--plan", "257"]).output()?;
    assert!(!output.status.success());
    assert!(String::from_utf8(output.stderr)?.contains("grid divisor"));
    Ok(())
}

#[test]
fn tile_plan_keeps_grid_axes_separate_and_preserves_matrix_results() -> anyhow::Result<()> {
    let path = Path::new(CPU).parent().unwrap().join("tile_relu.lam");
    let invoke = |args: &[&str]| host(&path, args).output();
    assert_eq!(stdout(invoke(&["--format"])?), fs::read_to_string(&path)?);
    let plan = stdout(invoke(&["--plan", "9x33"])?);
    assert!(
        plan.contains("kernel=tile_relu grid=[3, 2, 1] block=[16, 8, 1]"),
        "{plan}"
    );
    let input = r#"{"x":{"shape":[2,3],"data":[-2,1,3,4,-1,6]}}"#;
    assert_eq!(
        stdout(invoke(&["--input", input])?).trim(),
        r#"{"shape":[2,3],"data":[0.0,1.0,3.0,4.0,0.0,6.0]}"#
    );
    let bad = invoke(&["--input", &input.replace("[2,3]", "[2,4]")])?;
    assert!(!bad.status.success());
    assert_eq!(bad.stdout, Vec::<u8>::new());
    Ok(())
}

#[test]
fn transpose_reports_workgroup_storage_and_swaps_json_axes() -> anyhow::Result<()> {
    let path = Path::new(CPU).parent().unwrap().join("transpose.lam");
    let invoke = |args: &[&str]| host(&path, args).output();
    assert_eq!(stdout(invoke(&["--format"])?), fs::read_to_string(&path)?);
    let plan = stdout(invoke(&["--plan", "17x33"])?);
    assert!(
        plan.contains("kernel=transpose grid=[3, 2, 1] block=[16, 16, 1]"),
        "{plan}"
    );
    assert!(
        plan.contains("output_shape=[33, 17] shared_bytes=1024 sync(cta, shared)"),
        "{plan}"
    );
    for (input, expected) in [
        (
            r#"{"x":{"shape":[2,3],"data":[1,2,3,4,5,6]}}"#,
            r#"{"shape":[3,2],"data":[1.0,4.0,2.0,5.0,3.0,6.0]}"#,
        ),
        (
            r#"{"x":{"shape":[0,7],"data":[]}}"#,
            r#"{"shape":[7,0],"data":[]}"#,
        ),
    ] {
        assert_eq!(stdout(invoke(&["--input", input])?).trim(), expected);
    }
    Ok(())
}

#[test]
fn product_plan_and_json_bind_all_three_axes() -> anyhow::Result<()> {
    let path = Path::new(CPU).parent().unwrap().join("matmul.lam");
    let invoke = |args: &[&str]| host(&path, args).output();
    assert_eq!(stdout(invoke(&["--format"])?), fs::read_to_string(&path)?);
    let plan = stdout(invoke(&["--plan", "17x33x35"])?);
    for part in [
        "M=17 N=33 K=35",
        "kernel=matmul grid=[3, 2, 1] block=[16, 16, 1]",
        "input_bytes=[2380, 4620]",
        "output_shape=[17, 33] output_bytes=2244",
        "shared_bytes=2048 k_tiles=3 barriers_per_tile=2",
    ] {
        assert!(plan.contains(part), "{plan}");
    }
    for shape in [
        "2x3",
        "2x3x4x5",
        "65536x65536x0",
        "65536x1x65536",
        "1x65536x65536",
    ] {
        assert!(!invoke(&["--plan", shape])?.status.success(), "{shape}");
    }
    for (input, expected) in [
        (
            r#"{"b":{"shape":[3,1],"data":[1,2,3]},"a":{"shape":[2,3],"data":[1,2,3,4,5,6]}}"#,
            r#"{"shape":[2,1],"data":[14.0,32.0]}"#,
        ),
        (
            r#"{"a":{"shape":[2,0],"data":[]},"b":{"shape":[0,2],"data":[]}}"#,
            r#"{"shape":[2,2],"data":[0.0,0.0,0.0,0.0]}"#,
        ),
        (
            r#"{"a":{"shape":[0,1],"data":[]},"b":{"shape":[1,2],"data":[3,4]}}"#,
            r#"{"shape":[0,2],"data":[]}"#,
        ),
    ] {
        assert_eq!(stdout(invoke(&["--input", input])?).trim(), expected);
    }
    let bad =
        r#"{"a":{"shape":[2,3],"data":[1,2,3,4,5,6]},"b":{"shape":[2,3],"data":[1,2,3,4,5,6]}}"#;
    let result = invoke(&["--input", bad])?;
    assert!(!result.status.success());
    assert!(String::from_utf8(result.stderr)?.contains("inner dimensions"));
    Ok(())
}

#[test]
fn cpu_info_needs_no_source_or_executor() -> anyhow::Result<()> {
    let report: serde_json::Value = serde_json::from_str(&stdout(
        Command::new(env!("CARGO_BIN_EXE_laminar"))
            .args(["host", "--cpu-info"])
            .output()?,
    ))?;
    assert!(report["parallelism"].as_u64().unwrap() > 0);
    assert!(report["classes"].is_array());
    assert_eq!(report["supports_affinity"], false);
    assert!(!host(CPU, &["--cpu-info"]).output()?.status.success());
    Ok(())
}

#[test]
fn integer_fields_and_plans_are_exact() -> anyhow::Result<()> {
    let dir = tempfile::tempdir()?;
    let path = dir.path().join("input.lam");
    let src = include_str!("../../../examples/host/mark.lam");
    fs::write(&path, src)?;
    let cli = |args: &[&str]| stdout(host(&path, args).output().unwrap());
    assert_eq!(cli(&["--format"]), src);
    assert!(
        cli(&["--plan", "257"]).contains("input_bytes=257 output_bytes=1028 status_bytes=1028")
    );
    assert_eq!(cli(&["--input", "[0,32,255]"]).trim(), "[1,0,1]");
    for json in [
        "[256]",
        "[-1]",
        "[1.0]",
        "[2.5]",
        "[true]",
        "{\"src\":[],\"extra\":1}",
    ] {
        assert!(
            !host(&path, &["--input", json]).output()?.status.success(),
            "{json}"
        );
    }
    fs::write(
        &path,
        "kernel k(x:u32[N],bias:u32)->u32[N]{map i in 0..N{x[i]+bias}}
    fn main(x:u32[N],bias:u32)->Result<u32[N]>{let cpu=Cpu::new()?;cpu.run(k,&x,bias)}",
    )?;
    assert_eq!(
        cli(&["--input", r#"{"bias":1,"x":[16777216,4294967294]}"#]).trim(),
        "[16777217,4294967295]"
    );
    for json in [
        r#"{"bias":4294967296,"x":[]}"#,
        r#"{"bias":-1,"x":[]}"#,
        r#"{"bias":1,"x":[0,4294967295]}"#,
    ] {
        let output = host(&path, &["--input", json]).output()?;
        assert!(!output.status.success() && output.stdout.is_empty());
    }
    Ok(())
}

#[test]
fn checked_scan_and_compact_plans() -> anyhow::Result<()> {
    let dir = tempfile::tempdir()?;
    let path = dir.path().join("input.lam");
    let src = include_str!("../../../examples/host/compact.lam");
    fs::write(&path, src)?;
    let cli = |args: &[&str]| stdout(host(&path, args).output().unwrap());
    assert_eq!(cli(&["--format"]), src);
    let plan = cli(&["--plan", "257"]);
    assert!(plan.contains("primitive=compact device=Cpu backend=cpu-workers"));
    assert!(plan.contains("mask_bytes=1028 output_bytes<=257 len<=257"));
    assert_eq!(cli(&["--input", "[50,32,51,32,43]"]).trim(), "[50,51,43]");
    fs::write(&path, include_str!("../../../examples/host/scan.lam"))?;
    assert_eq!(
        cli(&["--entry", "inclusive", "--input", "[1,0,2]"]).trim(),
        "[1,1,3]"
    );
    let bad = host(&path, &["--input", "[4294967295,1]"]).output()?;
    assert!(!bad.status.success() && bad.stdout.is_empty());
    assert!(String::from_utf8_lossy(&bad.stderr).contains("overflow at element 1"));
    Ok(())
}

#[test]
fn postfix_compiles_json_text_and_reports_only_the_first_failure() -> anyhow::Result<()> {
    let dir = tempfile::tempdir()?;
    let path = dir.path().join("program.lam");
    let source = include_str!("../../../examples/host/postfix.lam");
    fs::write(&path, source)?;
    let cli = |args: &[&str]| stdout(host(&path, args).output().unwrap());
    assert_eq!(cli(&["--format"]), source);
    let plan = cli(&["--plan", "9"]);
    assert!(plan.contains("kernel=encode"));
    assert!(plan.contains("check=validate_stack backend=host order=sequential"));
    assert_eq!(cli(&["--input", r#""2 3 + 4 *""#]).trim(), "[2,3,10,4,11]");
    assert_eq!(cli(&["--input", r#"{"src":"23+"}"#]).trim(), "[2,3,10]");
    assert_eq!(
        cli(&["--entry", "validate_stack", "--input", "[2,3,10]"]).trim(),
        "[2,3,10]"
    );
    for (src, msg) in [
        (r#""2 + ?""#, "stack underflow at index 1 (byte 2)"),
        (r#"" 2 é +""#, "invalid instruction at index 1 (byte 3)"),
        ("[]", "invalid final depth (got 0) at byte 0 (EOF)"),
    ] {
        let output = host(&path, &["--input", src]).output()?;
        assert!(!output.status.success() && output.stdout.is_empty());
        assert!(String::from_utf8_lossy(&output.stderr).contains(msg));
    }
    Ok(())
}
