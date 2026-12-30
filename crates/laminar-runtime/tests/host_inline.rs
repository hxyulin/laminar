//! Compare the expanded helper bodies and first diagnostics with Rust.

use std::cell::RefCell;

use laminar_core::lang::{
    LamModule, ParseError, format_lam_module,
    lexer::tokenize,
    parser::{Frontend, parse_module_unresolved, parse_module_unresolved_with_frontend},
};
use laminar_runtime::host::WordExecutable;

mod parser_support;
use parser_support::{PARSER, compile};

fn compare(
    parser: &WordExecutable,
    source: &str,
    expected_parameters: &[&str],
) -> Result<LamModule, ParseError> {
    let file = Some("inline.lam");
    let expected = parse_module_unresolved(source, file);
    let calls = RefCell::new(Vec::new());
    let actual = parse_module_unresolved_with_frontend(
        source,
        file,
        Frontend {
            inline_renamer: Some(&|tokens, params| {
                calls.borrow_mut().push(params.join(" "));
                parser.inline_renames(tokens, params)
            }),
            scalars: Some(&|tokens, request, registry| {
                parser.parse_scalar(tokens, request, registry)
            }),
            block_helpers: Some(&|tokens, request| parser.parse_block_helpers(tokens, request)),
            block_exprs: Some(&|tokens| parser.parse_block_expr(tokens)),
            block_flow: Some(&|tokens, request| parser.parse_block_flow(tokens, request)),
            ..Frontend::new(&tokenize)
        },
    );
    assert_eq!(actual, expected, "{source}");
    assert_eq!(calls.into_inner(), expected_parameters, "{source}");
    actual
}

const SCALAR: &str = r"
    fn add(z: &mut f32, a: f32) { z = z + a; }
    fn shifted(v: f32) -> f32 {
        let mut t = v;
        for j in 0..2 { add(t, f32(j)); }
        t
    }
    kernel scalar(act x: f32, out y: f32, param n: u32) {
        map i in 0..n {
            let t = shifted(x[i]);
            y[i] = shifted(t) - t;
        }
    }
";

#[test]
fn scalar_references_bind_to_the_current_expansion() -> anyhow::Result<()> {
    let parser = compile(PARSER)?;
    let module = compare(&parser, SCALAR, &["v", "a z", "v", "a z"])?;
    let expanded = format_lam_module(&module);
    assert!(expanded.contains("__inl0_t = __inl0_t + __inl1_a;"));
    assert!(expanded.contains("__inl2_t = __inl2_t + __inl3_a;"));
    Ok(())
}

#[test]
fn loop_bounds_are_renamed_and_option_keys_stay_literal() -> anyhow::Result<()> {
    let parser = compile(PARSER)?;
    let source = r"
        uniform fn run(dst: &mut global<f32>, src: &global<f32>, scope: u32) {
            local tmp: [f32; 1];
            for_uniform row in 0u..2u {
                lane_for j in tid_x()..scope step bdim_x() {
                    let mut i = j;
                    tmp[0u] = src[i];
                    lane_if i < row { let i = row; tmp[0u] = src[i]; }
                    store<f32>(global, dst, i, tmp[0u], scope=disjoint);
                }
            }
        }
        kernel copy(act x: f32, out y: f32) { block { run(y, x, 32u); } schedule { threads: 32; } }
    ";
    let module = compare(&parser, source, &["dst scope src"])?;
    let expanded = format_lam_module(&module);
    // A double dot starts a range, even when the bound shares a name with an option.
    assert!(
        expanded.contains("tid_x()..__inl0_scope step bdim_x()"),
        "{expanded}"
    );
    assert!(expanded.contains("scope = disjoint"), "{expanded}");
    Ok(())
}

const LANE_CALLS: &[&str] = &["i", "i result write", "x", "dst idx v", "x"];

const LANES: &str = r"
    uniform fn offset(i: u32) -> u32 { let t = i * 32u; t }
    fn scale(x: f32) -> f32 { let t = x * 2.0; t }
    codec Ops {
        storage: u32, group_size: 4, elems_per_word: 2,
        fn write(dst: &mut global<f32>, idx: u32, v: f32) {
            let t = scale(v);
            dst[idx] = t + v;
        }
    }
    fn apply(write: f32, i: u32, result: &mut global<f32>) {
        let t = scale(write);
        Ops::write(result, i, t + 1.0);
    }
    kernel project(act x: f32, out y: f32) {
        block {
            let t = offset(bid_x());
            let i = t + tid_x();
            lane_if i < 32u { apply(x[i], i, y); }
        }
        schedule { threads: 32; }
    }
";

#[test]
fn codec_member_survives_a_parameter_of_the_same_name() -> anyhow::Result<()> {
    let parser = compile(PARSER)?;
    compare(&parser, LANES, LANE_CALLS)?;
    Ok(())
}

#[test]
fn errors_refer_to_the_original_helper_tokens() -> anyhow::Result<()> {
    let parser = compile(PARSER)?;
    let invalid = SCALAR.replace("t = v;", "t = v + ?;");
    assert!(compare(&parser, &invalid, &["v"]).is_err());
    let invalid = LANES.replace("let t = scale(v);", "let t = scale(v) + ?;");
    assert!(compare(&parser, &invalid, LANE_CALLS).is_err());
    let invalid = LANES.replace("i * 32u", "i * ?");
    assert!(compare(&parser, &invalid, &["i"]).is_err());
    Ok(())
}

#[cfg(feature = "keel")]
#[test]
fn nested_locals_and_forwarded_output_execute_on_keel() -> anyhow::Result<()> {
    use laminar_keel::KeelJitRuntime;

    let parser = compile(PARSER)?;
    let module = compare(&parser, LANES, LANE_CALLS)?;
    let input: Vec<_> = (-16i16..16)
        .flat_map(|i| f32::from(i).to_ne_bytes())
        .collect();
    let mut expected = vec![0x55; 16];
    // apply computes 2*x + 1, then Ops::write adds that value to its double.
    expected.extend((-16i16..16).flat_map(|i| (6.0 * f32::from(i) + 3.0).to_ne_bytes()));
    expected.extend([0x55; 16]);
    for optimize in [false, true] {
        let mut runtime = KeelJitRuntime::with_optimize(optimize)?;
        runtime.compile_and_load(&module.kernels[0])?;
        let mut x = input.clone();
        let mut output = vec![0x55; expected.len()];
        runtime.launch("project", &mut [&mut x, &mut output[16..]], &[], [1; 3])?;
        assert_eq!(output, expected, "optimize={optimize}");
        assert_eq!(x, input);
    }
    Ok(())
}

#[cfg(feature = "keel")]
#[test]
fn range_uses_the_argument_even_when_the_caller_has_a_binding_with_the_same_name()
-> anyhow::Result<()> {
    use laminar_keel::KeelJitRuntime;
    let parser = compile(PARSER)?;
    let source = r"
        uniform fn fill(dst: &mut global<f32>, stop: u32) {
            lane_for j in tid_x()..stop step bdim_x() { dst[j] = f32(j) + 0.5; }
        }
        kernel bounded(out y: f32) {
            block { let stop = 1u; fill(y, 45u); }
            schedule { threads: 32; }
        }
    ";
    let module = compare(&parser, source, &["dst stop"])?;
    let mut expected = vec![0x55; 16];
    expected.extend((0u16..45).flat_map(|j| (f32::from(j) + 0.5).to_ne_bytes()));
    expected.extend([0x55; 16]);
    for optimize in [false, true] {
        let mut runtime = KeelJitRuntime::with_optimize(optimize)?;
        runtime.compile_and_load(&module.kernels[0])?;
        let mut output = vec![0x55; expected.len()];
        runtime.launch("bounded", &mut [&mut output[16..]], &[], [1; 3])?;
        assert_eq!(output, expected, "optimize={optimize}");
    }
    Ok(())
}
