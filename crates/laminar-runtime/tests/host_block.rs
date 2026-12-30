//! Checked one-dimensional blocks run with their declared geometry on both devices.

use laminar_core::lang::host::{Device, HostProgram};
use laminar_runtime::{KernelCache, MetalRuntime, host::HostExecutable};

const BLOCK: &str = include_str!("../../../examples/host/block_relu.lam");

fn on_devices(
    source: &str,
    entry: &str,
    check: impl Fn(&HostProgram, &HostExecutable) -> anyhow::Result<()>,
) -> anyhow::Result<()> {
    for (constructor, device) in [("Cpu::new()", Device::Cpu), ("Gpu::new(0)", Device::Gpu(0))] {
        let program = HostProgram::parse(&source.replace("Cpu::new()", constructor), entry)?;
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
        check(&program, &HostExecutable::compile(&program)?)?;
    }
    Ok(())
}

#[test]
fn checked_blocks_cover_partial_and_empty_grids() -> anyhow::Result<()> {
    for width in [32_u32, 128] {
        let source = BLOCK.replace("128", &width.to_string());
        on_devices(&source, "main", |program, exec| {
            // A positive value on either side of each boundary exposes dropped stores.
            let input: Vec<f32> = [2., -3., 0., 1.25, -5., 0.5, 3., 7.]
                .into_iter()
                .cycle()
                .take(513)
                .collect();
            for n in [0, 1, width - 1, width, width + 1, 513, 0] {
                let launch = program.ir().plan_for(n as usize)?;
                assert_eq!(launch.block, [width, 1, 1]);
                assert_eq!(launch.grid, [n.div_ceil(width), 1, 1]);
                let x = &input[..n as usize];
                let expected: Vec<_> = x.iter().map(|v| v.max(0.)).collect();
                assert_eq!(
                    exec.run(x)?,
                    expected,
                    "{:?} with {n} elements and {width} threads",
                    program.device()
                );
            }
            Ok(())
        })?;
    }
    Ok(())
}

#[test]
fn maps_and_blocks_retain_distinct_launch_sizes() -> anyhow::Result<()> {
    let source = format!(
        "{BLOCK}
        fn pipeline(x: f32[N], count: u32) -> Result<f32[N]> {{
            let cpu = Cpu::new()?;
            let shifted = cpu.map(&x, |v| v + 1.0)?;
            let mut y = zeros::<f32>(N)?;
            cpu.run(block_relu, &shifted, &mut y, count)?;
            cpu.map(&y, |v| v * 2.0)
        }}"
    );
    on_devices(&source, "pipeline", |program, exec| {
        let input: Vec<_> = (-128_i16..=128).map(f32::from).collect();
        let mut grids = Vec::new();
        for ir in program.stages() {
            let launch = ir.plan_for(input.len())?;
            grids.push((launch.grid[0], launch.block[0]));
        }
        assert_eq!(grids, [(2, 256), (3, 128), (2, 256)]);
        for n in [0, 129, 257] {
            let x = &input[..n as usize];
            let run = |count| exec.run_with_counts(&[x], &[], &[count]);
            assert!(run(n + 1).is_err());
            if n > 0 {
                assert!(run(n - 1).is_err());
            }
            let expected: Vec<_> = x.iter().map(|v| (v + 1.).max(0.) * 2.).collect();
            assert_eq!(
                run(n)?,
                expected,
                "{:?} with {n} elements",
                program.device()
            );
        }
        Ok(())
    })
}

#[test]
fn block_state_uses_the_current_value_and_scalar_parameter() -> anyhow::Result<()> {
    let source = "
        kernel accumulate(state dst: f32, act src: f32, param gain: f32, param count: u32) {
            grid (ceil_div(count, 64), 1, 1);
            block {
                let lane: u32 = bid_x() * bdim_x() + tid_x();
                lane_if (lane < count) {
                    dst[lane] = dst[lane] + src[lane] * gain;
                }
            }
            schedule { threads: 64; }
        }
        fn main(x: f32[N], initial: f32[N], gain: f32) -> Result<f32[N]> {
            let cpu = Cpu::new()?;
            let mut acc = initial;
            for step in 0..2 {
                cpu.run(accumulate, &mut acc, &x, gain, N)?;
            }
            Ok(acc)
        }";
    on_devices(source, "main", |program, exec| {
        let input: Vec<_> = (-64_i16..=64).map(f32::from).collect();
        let initial = [7.5; 129];
        for gain in [0.25, -2.] {
            let expected: Vec<_> = input.iter().map(|x| 7.5 + x * gain * 2.).collect();
            assert_eq!(
                exec.run_with(&[&input, &initial], &[gain])?,
                expected,
                "{:?} with gain {gain}",
                program.device()
            );
        }
        Ok(())
    })
}
