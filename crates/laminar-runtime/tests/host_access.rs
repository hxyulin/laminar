//! A state update can combine immutable aliases and one exclusive whole vector.

use std::fmt::Write as _;

use laminar_core::lang::host::{Device, HostProgram};
use laminar_runtime::{KernelCache, MetalRuntime, host::HostExecutable};

const ACCUMULATE: &str = include_str!("../../../examples/host/accumulate.lam");

fn on_devices(
    source: &str,
    check: impl Fn(Device, &HostExecutable) -> anyhow::Result<()>,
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
        check(device, &HostExecutable::compile(&program)?)?;
    }
    Ok(())
}

#[test]
fn state_versions_preserve_the_original_inputs_across_dispatches() -> anyhow::Result<()> {
    let x: Vec<_> = (-256_i16..=256).map(f32::from).collect();
    let y: Vec<_> = [1., -3., 7., 4., 2.]
        .into_iter()
        .cycle()
        .take(x.len())
        .collect();
    let initial: Vec<_> = x.iter().map(|v| v + 0.25).collect();
    let originals = (x.clone(), y.clone(), initial.clone());
    on_devices(ACCUMULATE, |device, exec| {
        for n in [0, 1, 255, 256, 257, 513, 0] {
            let inputs = [&x[..n], &y[..n], &initial[..n]];
            for (steps, gain) in [(0, 2.), (1, 0.5), (3, -0.25)] {
                let got = exec.run_with_counts(&inputs, &[gain], &[steps])?;
                let expected: Vec<_> = (0..n)
                    .map(|i| (0..steps).fold(initial[i], |acc, _| acc + x[i] * gain + y[i]))
                    .collect();
                assert_eq!(
                    got, expected,
                    "{device:?} with {n} elements and {steps} steps"
                );
            }
        }
        Ok(())
    })?;
    assert_eq!((x, y, initial), originals);
    Ok(())
}

#[test]
fn state_position_and_shared_aliases_preserve_argument_order() -> anyhow::Result<()> {
    let source = "
        kernel first(state dst: f32, act x: f32, act y: f32, param n: u32) {
            map i in 0..n { dst[i] = dst[i] * 2.0 + x[i] * 3.0 + y[i]; }
        }
        kernel middle(act x: f32, state dst: f32, act y: f32, param n: u32) {
            map i in 0..n { dst[i] = x[i] + dst[i] * 4.0 + y[i] * 5.0; }
        }
        fn main(x: f32[N], y: f32[N], initial: f32[N]) -> Result<f32[N]> {
            let cpu = Cpu::new()?;
            let mut acc = initial;
            let view = x.slice(0..N)?;
            cpu.run(first, &mut acc, &x, &view, N)?;
            cpu.run(middle, &y, &mut acc, &x, N)?;
            Ok(acc)
        }";
    on_devices(source, |_, exec| {
        let x = [2., 3.];
        let y = [-1., 6.];
        let initial = [5., 7.];
        assert_eq!(exec.run_with(&[&x, &y, &initial], &[])?, [81., 125.]);
        // The embedding may supply the same read-only slice in every slot.
        assert_eq!(exec.run_with(&[&x, &x, &x], &[])?, [60., 90.]);
        Ok(())
    })
}

#[test]
fn exact_coverage_errors_do_not_poison_the_next_update() -> anyhow::Result<()> {
    let source = ACCUMULATE
        .replace("steps: u32", "steps: u32, extent: u32")
        .replace("u32::try_from(N)?", "extent");
    on_devices(&source, |_, exec| {
        let x = [4., 2., 7.];
        let y = [-1., -4., 0.];
        let initial = [1., 4., 8.];
        let inputs = [&x[..], &y[..], &initial[..]];
        for wrong in [2, 4] {
            assert_eq!(exec.run_with_counts(&inputs, &[2.], &[0, wrong])?, initial);
            assert!(exec.run_with_counts(&inputs, &[2.], &[1, wrong]).is_err());
        }
        for slot in 0..3 {
            let mut short = inputs;
            short[slot] = &short[slot][..2];
            assert!(exec.run_with_counts(&short, &[2.], &[1, 3]).is_err());
        }
        assert_eq!(
            exec.run_with_counts(&inputs, &[2.], &[1, 3])?,
            [8., 4., 22.]
        );
        Ok(())
    })
}

#[test]
fn metal_counts_shared_slots_both_state_versions_and_the_scalar_block() -> anyhow::Result<()> {
    // A repeated argument still consumes one binding per declared parameter.
    for count in [28, 29] {
        let mut params = String::new();
        for i in 0..count {
            write!(params, "act a{i}: f32, ")?;
        }
        let args = "&x, ".repeat(count);
        let last = count - 1;
        let source = format!(
            "
            kernel wide({params}state dst: f32, param n: u32) {{
                map i in 0..n {{ dst[i] = dst[i] + a0[i] + a{last}[i]; }}
            }}
            fn main(x: f32[N]) -> Result<f32[N]> {{
                let cpu = Cpu::new()?;
                let mut acc = x;
                cpu.run(wide, {args}&mut acc, N)?;
                Ok(acc)
            }}"
        );
        on_devices(&source, |device, exec| {
            let result = exec.run(&[2., -1.]);
            if device == Device::Gpu(0) && count == 29 {
                let err = result.unwrap_err();
                assert!(format!("{err:#}").contains("32 buffer bindings"), "{err:#}");
            } else {
                assert_eq!(result?, [6., -3.]);
            }
            Ok(())
        })?;
    }
    Ok(())
}
