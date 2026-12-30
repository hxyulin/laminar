//! Checked CPU dispatch for host maps, zips and row reductions.
use std::time::Instant;

use anyhow::{Context as _, ensure};
use laminar_core::lang::host::{Cpu, HostIr, IntTensor, IntegerStage, Launch, Stage, StageLayout};

use crate::{KeelJitRuntime, KeelScalar};

fn stage_runtime() -> anyhow::Result<KeelJitRuntime> {
    ensure!(
        cfg!(all(target_pointer_width = "64", target_endian = "little")),
        "Keel host dispatch requires a little-endian 64-bit CPU"
    );
    // Each stage only loads one small module. Reserve a fraction of the
    // default bundle arena so a pipeline can own many independent images.
    KeelJitRuntime::with_options(
        true,
        keel_jit::Options {
            arena_size: 16 << 20,
            ..Default::default()
        },
    )
}

/// Compiled integer map with one source, a fresh result and per-lane status.
pub struct KeelIntegerMap {
    runtime: KeelJitRuntime,
    symbol: &'static str,
    stage: IntegerStage,
}

impl KeelIntegerMap {
    /// Compile the same verified kernel used by the BlockIR interpreter.
    pub fn compile(stage: &IntegerStage) -> anyhow::Result<Self> {
        let mut runtime = stage_runtime()?;
        let start = Instant::now();
        let (module, symbol) = stage.emit_keel()?;
        runtime.compile_ir(symbol, &module, start)?;
        Ok(Self {
            runtime,
            symbol,
            stage: stage.clone(),
        })
    }

    /// Bind exact scalar words and withhold outputs on arithmetic faults.
    pub fn run(&self, input: &IntTensor, args: &[u32]) -> anyhow::Result<IntTensor> {
        let launch = self.stage.validate(input, args)?;
        let mut src = input.bytes();
        let mut dst = vec![0; input.len() * self.stage.output_type().width()];
        let mut status = vec![0; launch.bytes_per_buffer];
        if !input.is_empty() {
            let params: Vec<_> = args
                .iter()
                .copied()
                .chain([launch.len])
                .map(KeelScalar::U32)
                .collect();
            self.runtime.launch(
                self.symbol,
                &mut [&mut src, &mut dst, &mut status],
                &params,
                launch.grid,
            )?;
            IntegerStage::check_status_bytes(&status)?;
        }
        IntTensor::from_bytes(self.stage.output_type(), &dst)
    }
}

/// A verified host stage with a private executable image. Reuse the compiled
/// thunk for every invocation, including changes in dimensions and captures.
pub struct KeelMap {
    runtime: KeelJitRuntime,
    symbol: &'static str,
    layout: StageLayout,
}

impl KeelMap {
    /// Compile the same checked BlockIR that the reference interpreter uses.
    pub fn compile(ir: &HostIr) -> anyhow::Result<Self> {
        let layout = StageLayout::new(ir)?;
        let mut runtime = stage_runtime()?;
        let start = Instant::now();
        let (module, symbol) = ir.emit_keel()?;
        runtime
            .compile_ir(symbol, &module, start)
            .with_context(|| format!("compiling `{}` with Keel", ir.kernel_name()))?;
        Ok(Self {
            runtime,
            symbol,
            layout,
        })
    }

    /// Run disjoint pointwise ranges on scoped workers. Share only the
    /// immutable compiled entry. The JIT and its arena stay on this thread.
    pub fn execute_on(
        &self,
        cpu: &Cpu,
        launch: Launch,
        inputs: &[&[f32]],
        captures: &[f32],
    ) -> anyhow::Result<Vec<f32>> {
        self.validate(launch)?;
        let kernel = self.runtime.get(self.symbol).context("missing CPU entry")?;
        self.layout
            .execute_on(cpu, launch, inputs, captures, |local, sources, out| {
                let buffers: Vec<_> = sources
                    .iter()
                    .map(|x| x.as_ptr().cast_mut().cast::<u8>())
                    .chain(std::iter::once(out.as_mut_ptr().cast()))
                    .collect();
                let params: Vec<_> = captures
                    .iter()
                    .copied()
                    .map(KeelScalar::F32)
                    .chain(std::iter::once(KeelScalar::U32(local.len)))
                    .collect();
                // SAFETY: StageLayout admits only verified flat maps with a final
                // u32 length. Each worker owns its output slice and reads only
                // rebased inputs. The scoped join precedes destruction of the JIT.
                unsafe { kernel.launch_raw(&buffers, &params, local.grid) }
            })
    }

    /// Dispatch all fields together. No output becomes visible before the
    /// native call returns. Input slices may overlap, including a self-zip.
    pub fn execute_many(
        &self,
        launch: Launch,
        inputs: &[&[f32]],
        captures: &[f32],
        axes: [u32; 2],
    ) -> anyhow::Result<Vec<Vec<f32>>> {
        let sizes = self.layout.output_bytes(launch, inputs, captures, axes)?;
        self.validate(launch)?;
        if launch.grid[0] == 0 {
            return launch.zero_outputs(sizes.len());
        }
        let mut outputs = Vec::with_capacity(sizes.len());
        for bytes in sizes {
            let len = bytes / size_of::<f32>();
            let mut dst = Vec::new();
            dst.try_reserve_exact(len)?;
            dst.resize(len, 0.0_f32);
            outputs.push(dst);
        }
        let buffers: Vec<_> = inputs
            .iter()
            .map(|x| x.as_ptr().cast_mut().cast::<u8>())
            .chain(outputs.iter_mut().map(|y| y.as_mut_ptr().cast::<u8>()))
            .collect();
        let params: Vec<_> = captures
            .iter()
            .copied()
            .map(KeelScalar::F32)
            .chain(self.layout.extents(launch, axes).map(KeelScalar::U32))
            .collect();
        // SAFETY: Only the checked host compiler can create these stages.
        // It permits writes solely to fresh output slots. The input pointers
        // use the thunk's erased type and are only read. StageLayout validated
        // counts, extents and every byte span. The allocations remain live and
        // unmoved until this synchronous launch completes.
        unsafe {
            self.runtime
                .launch_raw(self.symbol, &buffers, &params, launch.grid)
        }?;
        Ok(outputs)
    }
}

impl Stage for KeelMap {
    fn validate(&self, launch: Launch) -> anyhow::Result<()> {
        // The native grid loop uses a signed i32 comparison for each axis.
        ensure!(
            launch.grid.into_iter().all(|n| i32::try_from(n).is_ok()),
            "Keel grid exceeds i32"
        );
        Ok(())
    }

    fn execute(
        &self,
        launch: Launch,
        inputs: &[&[f32]],
        captures: &[f32],
    ) -> anyhow::Result<Vec<f32>> {
        self.execute_on(
            &Cpu::new().map_err(anyhow::Error::msg)?,
            launch,
            inputs,
            captures,
        )
    }
}
