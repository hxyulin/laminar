//! Checked integer vectors share the same BlockIR across the native adapters.
use anyhow::{bail, ensure};
use laminar_core::lang::host::{Device, HostProgram, IntTensor, IntegerProgram, IntegerStage};

use super::{Execution, HostExecutable, IntegerCpu, WordExecutable};
use crate::{KernelCache, MetalPipeline, MetalRuntime};

mod bounded;

enum Backend {
    Cpu(Box<IntegerCpu>),
    CpuPrimitive,
    MetalScan(Box<super::scan::Scan>),
    Metal(MetalPipeline),
}

enum Plan {
    Sequential(Box<WordExecutable>),
    Staged(Vec<Backend>),
    Bounded(Box<bounded::Bounded>),
}

pub(super) struct Pipeline {
    pub(super) program: IntegerProgram,
    plan: Plan,
    // Pipelines must drop before their dynamic library.
    metal: Option<MetalRuntime>,
}

impl HostExecutable {
    /// Whether the compiled plan keeps the compacted length on the GPU
    /// through the following map.
    #[must_use]
    pub fn uses_bounded_metal_plan(&self) -> bool {
        matches!(&self.0, Execution::Integer(p) if p.is_bounded())
    }

    /// Compile an integer program with explicit host staging for parity
    /// checks. Device placement and scalar binding are unchanged.
    pub fn compile_staged_integer(program: &HostProgram) -> anyhow::Result<Self> {
        let Some(integer) = program.integer() else {
            bail!("expected an integer program")
        };
        Ok(Self(Execution::Integer(Box::new(Pipeline::staged(
            integer,
        )?))))
    }
}

impl Pipeline {
    pub(super) fn is_bounded(&self) -> bool {
        matches!(self.plan, Plan::Bounded(_))
    }

    pub(super) fn metal_buffer_limit(&self) -> Option<usize> {
        self.metal.as_ref().map(MetalRuntime::max_buffer_length)
    }

    pub(super) fn compile(program: &IntegerProgram) -> anyhow::Result<Self> {
        if program.bounded_metal_plan() {
            let runtime = MetalRuntime::new(&KernelCache::default_dir()?)?;
            let plan = bounded::Bounded::compile(&runtime, program)?;
            return Ok(Self {
                program: program.clone(),
                plan: Plan::Bounded(Box::new(plan)),
                metal: Some(runtime),
            });
        }
        Self::staged(program)
    }

    fn staged(program: &IntegerProgram) -> anyhow::Result<Self> {
        if let Some(code) = program.bytecode() {
            return Ok(Self {
                program: program.clone(),
                plan: Plan::Sequential(Box::new(WordExecutable::compile(code)?)),
                metal: None,
            });
        }
        // On a later compilation error drop earlier pipelines before the library.
        let mut metal = None;
        let mut stages = Vec::new();
        for stage in program.stages() {
            stages.push(match stage.device() {
                Device::Cpu if stage.primitive().is_some() => Backend::CpuPrimitive,
                Device::Cpu => Backend::Cpu(Box::new(IntegerCpu::compile(stage)?)),
                Device::Gpu(0) => {
                    if metal.is_none() {
                        metal = Some(MetalRuntime::new(&KernelCache::default_dir()?)?);
                    }
                    let runtime = metal.as_ref().unwrap();
                    if let Some(op) = stage.primitive() {
                        Backend::MetalScan(Box::new(super::scan::Scan::compile(
                            runtime, stage, op,
                        )?))
                    } else {
                        let pipeline = compile_map(runtime, stage.emit_metal()?)?;
                        Backend::Metal(pipeline)
                    }
                }
                Device::Gpu(index) => {
                    bail!("Gpu::new({index}) is unavailable, only Metal ordinal 0 is supported")
                }
            });
        }
        Ok(Self {
            program: program.clone(),
            plan: Plan::Staged(stages),
            metal,
        })
    }

    pub(super) fn run(&self, input: &IntTensor, scalars: &[i64]) -> anyhow::Result<IntTensor> {
        let stages = match &self.plan {
            Plan::Sequential(executable) => {
                return executable
                    .run(self.program.bind_bytes(input, scalars)?)
                    .map(IntTensor::U32)
                    .map_err(anyhow::Error::msg);
            }
            Plan::Staged(stages) => stages,
            Plan::Bounded(plan) => {
                return plan.run(self.metal.as_ref().unwrap(), &self.program, input, scalars);
            }
        };
        self.program.execute(
            input,
            scalars,
            |i, stage, input, mask, args| match &stages[i] {
                Backend::CpuPrimitive => stage.run_cpu_primitive(input, mask),
                Backend::MetalScan(scan) => scan.run(self.metal.as_ref().unwrap(), input, mask),
                Backend::Cpu(map) => map.run(input, args),
                Backend::Metal(pipeline) => {
                    metal_map(self.metal.as_ref().unwrap(), pipeline, stage, input, args)
                }
            },
        )
    }
}

fn compile_map(
    runtime: &MetalRuntime,
    (source, symbol): (String, &str),
) -> anyhow::Result<MetalPipeline> {
    let pipeline = runtime.compile_msl_precise(&source, symbol)?;
    ensure!(
        pipeline.stats().max_total_threads_per_threadgroup >= IntegerProgram::plan(1)?.block[0],
        "integer map exceeds Metal thread limit"
    );
    Ok(pipeline)
}

fn params(args: &[u32], n: u32) -> Vec<u8> {
    args.iter()
        .copied()
        .chain([n])
        .flat_map(u32::to_le_bytes)
        .collect()
}

fn metal_map(
    runtime: &MetalRuntime,
    pipeline: &MetalPipeline,
    stage: &IntegerStage,
    input: &IntTensor,
    args: &[u32],
) -> anyhow::Result<IntTensor> {
    let launch = stage.validate(input, args)?;
    let ty = stage.output_type();
    if input.is_empty() {
        return IntTensor::from_bytes(ty, &[]);
    }
    ensure!(
        launch.bytes_per_buffer <= runtime.max_buffer_length(),
        "integer map exceeds Metal buffer limit"
    );
    let mut src = runtime.alloc_buffer(input.len() * stage.input_type().width())?;
    src.as_bytes_mut().copy_from_slice(&input.bytes());
    let output = runtime.alloc_buffer(input.len() * ty.width())?;
    let status = runtime.alloc_buffer(launch.bytes_per_buffer)?;
    runtime.dispatch_device_buffers(
        pipeline,
        &[&src, &output, &status],
        &params(args, launch.len),
        launch.grid,
        launch.block,
        1,
    )?;
    IntegerStage::check_status_bytes(status.as_bytes())?;
    IntTensor::from_bytes(ty, output.as_bytes())
}
