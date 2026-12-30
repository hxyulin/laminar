//! Whole-buffer state borrows publish a fresh version after each successful call.

use laminar_core::lang::host::{Device, HostProgram};
use laminar_runtime::{KernelCache, MetalRuntime, host::HostExecutable};

const ADD: &str = include_str!("../../../examples/host/add_bias_inplace.lam");

fn on_devices(
    source: &str,
    check: impl Fn(&HostExecutable) -> anyhow::Result<()>,
) -> anyhow::Result<()> {
    for (constructor, device) in [("Cpu::new()", Device::Cpu), ("Gpu::new(0)", Device::Gpu(0))] {
        let program = HostProgram::parse(&source.replace("Cpu::new()", constructor), "main")?;
        assert_eq!(program.device(), device);
        if device == Device::Gpu(0)
            && std::env::var("LAMINAR_REQUIRE_METAL").as_deref() != Ok("1")
            && (!MetalRuntime::is_available(&KernelCache::default_dir()?)
                || program.ir().emit_metal().is_err_and(|err| {
                    err.root_cause().to_string()
                        == "Metal emission requires laminar-core/backend-metal"
                }))
        {
            continue;
        }
        check(&HostExecutable::compile(&program)?)?;
    }
    Ok(())
}

#[test]
fn repeated_updates_read_the_previous_version_and_leave_input_intact() -> anyhow::Result<()> {
    on_devices(ADD, |exec| {
        // Adding 1.0 repeatedly to 2^24 rounds differently from adding the
        // number of iterations just once. Every iteration must observe f32.
        let input: Vec<_> = [1.25_f32, -9.5, 16_777_216., 0., 0.25, 3., -4.]
            .into_iter()
            .cycle()
            .take(513)
            .collect();
        let original = input.clone();
        for n in [0, 1, 255, 256, 257, 513, 0] {
            for (bias, steps) in [(2., 0), (0.25, 1), (1., 3), (-1.5, 2)] {
                let got = exec.run_with_counts(&[&input[..n]], &[bias], &[steps])?;
                let expected: Vec<_> = original[..n]
                    .iter()
                    .map(|&x| (0..steps).fold(x, |v, _| v + bias))
                    .collect();
                assert_eq!(got, expected, "length {n}, bias {bias}, steps {steps}");
                assert_eq!(input, original);
            }
        }
        Ok(())
    })
}

#[test]
fn only_reached_updates_require_exact_coverage_and_failure_is_recoverable() -> anyhow::Result<()> {
    let counted = ADD
        .replace("steps: u32", "steps: u32, extent: u32")
        .replace("u32::try_from(N)?", "extent");
    on_devices(&counted, |exec| {
        for x in [&[][..], &[3., -4., 9.]] {
            let original = x.to_vec();
            let n = u32::try_from(x.len())?;
            for wrong in [n.wrapping_sub(1), n + 1] {
                assert_eq!(exec.run_with_counts(&[x], &[2.], &[0, wrong])?, original);
                let error = exec.run_with_counts(&[x], &[2.], &[1, wrong]).unwrap_err();
                assert!(format!("{error:#}").contains("length"), "{error:#}");
                assert_eq!(x, original);
            }
            assert_eq!(
                exec.run_with_counts(&[x], &[2.], &[2, n])?,
                original.iter().map(|v| v + 4.).collect::<Vec<_>>()
            );
            assert_eq!(x, original);
        }
        Ok(())
    })
}

#[test]
fn consecutive_state_calls_bind_scalars_in_kernel_order() -> anyhow::Result<()> {
    let source = "
        kernel affine(state dst: f32, param scale: f32, param offset: f32, param n: u32) {
            map i in 0..n { dst[i] = dst[i] * scale + offset; }
        }
        kernel double(state value: f32, param n: u32) {
            map j in 0..n { value[j] = value[j] + value[j]; }
        }
        fn main(x: f32[N], offset: f32, scale: f32) -> Result<f32[N]> {
            let cpu = Cpu::new()?;
            let mut y = x;
            cpu.run(affine, &mut y, scale, offset, N)?;
            cpu.run(double, &mut y, N)?;
            Ok(y)
        }";
    on_devices(source, |exec| {
        let x = [3., -2., 1.];
        assert_eq!(exec.run_with(&[&x], &[1., 2.])?, [14., -6., 6.]);
        assert_eq!(exec.run_with(&[&x], &[2., -1.])?, [-2., 8., 2.]);
        Ok(())
    })
}
