//! Checked host calls into a legacy pointwise buffer kernel.

use laminar_core::lang::host::{Device, HostProgram};
use laminar_runtime::{KernelCache, MetalRuntime, host::HostExecutable};

const RECTIFY: &str = include_str!("../../../examples/host/rectify_into.lam");

fn check(source: &str, explicit_count: bool) -> anyhow::Result<()> {
    for (constructor, device) in [("Cpu::new()", Device::Cpu), ("Gpu::new(0)", Device::Gpu(0))] {
        let program = HostProgram::parse(&source.replace("Cpu::new()", constructor), "main")?;
        assert_eq!(program.device(), device);
        if device == Device::Gpu(0)
            && std::env::var("LAMINAR_REQUIRE_METAL").as_deref() != Ok("1")
            && (!MetalRuntime::is_available(&KernelCache::default_dir()?)
                || program.ir().emit_metal().is_err_and(|e| {
                    e.root_cause().to_string()
                        == "Metal emission requires laminar-core/backend-metal"
                }))
        {
            continue;
        }
        let exec = HostExecutable::compile(&program)?;
        // Keep the first and last elements positive at the partial block
        // boundaries so an omitted store cannot look like a valid zero.
        let input: Vec<_> = [3.5, -5.25, 0., 1., -0.5, 7., 1.25, 2.5]
            .into_iter()
            .cycle()
            .take(513)
            .collect();
        for n in [0_u32, 1, 255, 256, 257, 513, 0, 17] {
            let x = &input[..n as usize];
            let result = if explicit_count {
                for bad in [n.wrapping_sub(1), n + 1] {
                    let error = exec.run_with_counts(&[x], &[], &[bad]).unwrap_err();
                    assert!(format!("{error:#}").contains("length"), "{error:#}");
                }
                exec.run_with_counts(&[x], &[], &[n])?
            } else {
                exec.run(x)?
            };
            let expected: Vec<_> = x.iter().map(|v| v.max(0.)).collect();
            assert_eq!(result, expected, "{constructor} with {n} elements");
        }
    }
    Ok(())
}

#[test]
fn buffer_dispatch_matches_rectification_across_block_boundaries() -> anyhow::Result<()> {
    check(RECTIFY, false)
}

#[test]
fn explicit_count_checks_empty_inputs_and_recovers_on_valid_calls() -> anyhow::Result<()> {
    let source = RECTIFY
        .replace("fn main(x: f32[N])", "fn main(x: f32[N], count: u32)")
        .replace("u32::try_from(N)?", "count");
    check(&source, true)
}
