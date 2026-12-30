//! A single dispatch may return two tensors with independently checked spans.

use laminar_core::lang::host::{CpuMap, HostIr, HostProgram, MatrixRef, Stage};
use laminar_runtime::{KernelCache, MetalRuntime, host::HostExecutable};

const SPLIT: &str = include_str!("../../../examples/host/split_sign.lam");
const NORMALIZE: &str = include_str!("../../../examples/host/normalize.lam");
const SUM: &str = include_str!("../../../examples/host/row_sums.lam");

fn executables(source: &str) -> anyhow::Result<Vec<HostExecutable>> {
    let cpu = HostProgram::parse(source, "main")?;
    let gpu = HostProgram::parse(&source.replace("Cpu::new()", "Gpu::new(0)"), "main")?;
    let mut execs = vec![HostExecutable::compile(&cpu)?];
    if std::env::var("LAMINAR_REQUIRE_METAL").as_deref() != Ok("1")
        && (!MetalRuntime::is_available(&KernelCache::default_dir()?)
            || gpu.ir().emit_metal().is_err_and(|err| {
                err.root_cause().to_string() == "Metal emission requires laminar-core/backend-metal"
            }))
    {
        return Ok(execs);
    }
    execs.push(HostExecutable::compile(&gpu)?);
    Ok(execs)
}

#[test]
fn tuple_dispatch_preserves_output_order_and_independent_storage() -> anyhow::Result<()> {
    let x: Vec<_> = (-129_i16..=129).map(f32::from).collect();
    for exec in executables(SPLIT)? {
        assert!(exec.run(&x).is_err());
        for n in [0, 1, 255, 256, 257] {
            let outputs = exec.run_outputs(&[&x[..n]], &[], &[])?;
            assert_eq!(outputs.len(), 2);
            assert_eq!(
                outputs[0],
                x[..n].iter().map(|v| v.max(0.)).collect::<Vec<_>>()
            );
            assert_eq!(
                outputs[1],
                x[..n].iter().map(|v| (-v).max(0.)).collect::<Vec<_>>()
            );
            if n > 0 {
                assert_ne!(outputs[0].as_ptr(), outputs[1].as_ptr());
            }
        }
    }
    Ok(())
}

#[test]
fn row_sums_return_one_element_per_row_on_partial_and_multi_pass_blocks() -> anyhow::Result<()> {
    let x: Vec<_> = (0..1600_i16).map(|v| f32::from(v % 17 - 8)).collect();
    for exec in executables(SUM)? {
        for c in [1, 31, 32, 33, 255, 256, 257, 513] {
            let m = MatrixRef {
                shape: [3, c],
                data: &x[..3 * c],
            };
            let expected: Vec<_> = m
                .data
                .chunks_exact(c)
                .map(|row| row.iter().sum::<f32>())
                .collect();
            assert_eq!(exec.run_matrices(&[m], &[], &[])?, expected, "cols={c}");
            assert_eq!(exec.run_matrix_outputs(&[m], &[], &[])?, [expected]);
        }
    }
    Ok(())
}

fn assert_close(actual: f32, expected: f64) {
    assert!(
        (f64::from(actual) - expected).abs() <= 2e-5 * expected.abs().max(1.0),
        "got {actual}, expected {expected}"
    );
}

#[test]
fn normalization_matches_an_independent_f64_reference_and_can_reuse_row_results()
-> anyhow::Result<()> {
    let mapped = NORMALIZE.replace(
        "cpu.run(normalize, &x, eps)",
        "let (y, inv) = cpu.run(normalize, &x, eps)?;
        let doubled = cpu.map(&inv, |v| v + v)?;
        Ok((y, doubled))",
    );
    for (src, scale) in [(NORMALIZE, 1.), (mapped.as_str(), 2.)] {
        for exec in executables(src)? {
            for (c, eps) in [(1, 0.25), (17, 1e-4), (256, 0.5), (257, 1e-5), (513, 1e-3)] {
                let mut x = vec![0.; c];
                x.extend(
                    (0_i16..=1100)
                        .take(2 * c)
                        .map(|n| f32::from(n % 23 - 11) * 0.33),
                );
                let m = MatrixRef {
                    shape: [3, c],
                    data: &x,
                };
                let out = exec.run_matrix_outputs(&[m], &[eps], &[])?;
                assert_eq!(out.len(), 2);
                assert_eq!(out[0].len(), x.len());
                assert_eq!(out[1].len(), 3);
                for (r, row) in x.chunks_exact(c).enumerate() {
                    let energy = row.iter().map(|&v| f64::from(v).powi(2)).sum::<f64>();
                    let inv = (energy / c as f64 + f64::from(eps)).sqrt().recip();
                    assert_close(out[1][r], inv * scale);
                    for (j, &v) in row.iter().enumerate() {
                        assert_close(out[0][r * c + j], f64::from(v) * inv);
                    }
                }
            }
            let empty = MatrixRef {
                shape: [0, 17],
                data: &[],
            };
            assert_eq!(
                exec.run_matrix_outputs(&[empty], &[0.1], &[])?,
                [Vec::<f32>::new(), Vec::new()]
            );
            for eps in [0., -1., f32::NAN, f32::INFINITY] {
                assert!(exec.run_matrix_outputs(&[empty], &[eps], &[]).is_err());
            }
            let no_columns = MatrixRef {
                shape: [3, 0],
                data: &[],
            };
            assert!(exec.run_matrix_outputs(&[no_columns], &[1.0], &[]).is_err());
        }
    }
    Ok(())
}

#[test]
fn direct_cpu_launch_checks_output_arity_and_row_geometry() -> anyhow::Result<()> {
    let program = HostProgram::parse(NORMALIZE, "main")?;
    let map = CpuMap::compile(program.ir())?;
    let inputs: &[&[f32]] = &[&[1., 2., 3., 4., 5., 6.]];
    let flat = HostIr::plan(6)?;
    let mut rows = flat;
    rows.grid = [2, 1, 1];
    assert!(map.execute(flat, inputs, &[1.]).is_err());
    assert!(map.execute_many(flat, inputs, &[1.], [2, 3]).is_err());
    assert!(map.execute_many(rows, inputs, &[1.], [2, 4]).is_err());
    assert!(
        map.execute_many(rows, inputs, &[1.], [u32::MAX, 2])
            .is_err()
    );
    assert!(map.execute_many(rows, inputs, &[0.], [2, 3]).is_err());
    assert!(map.execute_many(rows, inputs, &[], [2, 3]).is_err());
    let outputs = map.execute_many(rows, inputs, &[1.], [2, 3])?;
    assert_eq!(outputs[0].len(), 6);
    assert_eq!(outputs[1].len(), 2);
    Ok(())
}

#[test]
fn two_row_statistics_share_one_kernel() -> anyhow::Result<()> {
    let src = SUM
        .replace("f32[R]", "(f32[R], f32[R])")
        .replace("sum(x[r, c])", "let v = x[r, c]; (sum(v), sum(v * v))");
    let x = MatrixRef {
        shape: [2, 3],
        data: &[1., 2., 3., -1., 2., -3.],
    };
    for exec in executables(&src)? {
        assert_eq!(
            exec.run_matrix_outputs(&[x], &[], &[])?,
            [vec![6., -2.], vec![14., 14.]]
        );
    }
    Ok(())
}
