//! Execute host stages on their explicitly selected devices.

mod builtin;
mod flow;
mod integer;
mod lexer;
mod metal;
mod parser;
mod placement;
mod plan_cache;
mod scan;
mod verification;

pub use builtin::{LEXER_SOURCE, PARSER_SOURCE};
pub use placement::{IntegerCosts, IntegerPlacement, PlacementChoice};
pub use plan_cache::IntegerPlanCache;

use std::collections::HashMap;

use anyhow::{Context as _, bail, ensure};
use laminar_core::lang::host::{
    Device, FlowExecutable, HostProgram, IntTensor, IntegerProgram, Launch, MatrixRef, Pipeline,
    Stage, WordLimits, WordMap, WordProgram,
};

use crate::KernelCache;

// Keel's in-process loader implements these two native ABIs. Select the
// backend at build time so a failed JIT never retries through the interpreter.
cfg_if::cfg_if! {
    if #[cfg(all(feature = "keel", any(
        all(target_arch = "aarch64", target_os = "macos"),
        all(target_arch = "x86_64", target_os = "linux"),
    )))] {
        mod image_cache;
        use laminar_keel::{KeelMap as CpuMap, KeelIntegerMap as IntegerCpu, KeelWordProgram as WordBackend};
        impl WordExecutable {
            /// Emit deterministic Keel IR without loading a native image.
            pub fn emit_keel(program: &WordProgram) -> anyhow::Result<String> {
                WordBackend::emit_ir(program)
            }

            /// Emit Keel IR using a native Laminar lowerer. It receives
            /// little-endian instruction triples and returns a frame size
            /// in 64-bit slots followed by one UTF-8 byte per word.
            pub fn emit_keel_with(program: &WordProgram, lowerer: &Self) -> anyhow::Result<String> {
                WordBackend::emit_ir_with(program, &lowerer.0)
            }

            /// Compile the Laminar lowerer's output after checking its
            /// frame layout and IR against the independent Rust emitter.
            pub fn compile_with(program: &WordProgram, lowerer: &Self) -> anyhow::Result<Self> {
                WordBackend::compile_with(program, &lowerer.0).map(Self)
            }

            /// Lower verified bytecode to a reusable native image.
            pub fn compile(program: &WordProgram) -> anyhow::Result<Self> {
                WordBackend::compile(program).map(Self)
            }

            /// Reuse the native image that this executable saved earlier, or
            /// compile one and save it. An unusable cache costs only time.
            pub fn compile_cached(program: &WordProgram, cache: &KernelCache) -> anyhow::Result<Self> {
                let Some(entry) = image_cache::Entry::new(program, cache) else {
                    return Self::compile(program);
                };
                if let Some(object) = entry.read() {
                    // SAFETY: the entry's digest covers this program, the
                    // object and the identity of the running executable, so
                    // these bytes came from compile_object in this build.
                    if let Ok(image) = unsafe { WordBackend::from_object(program, &object) } {
                        return Ok(Self(image));
                    }
                }
                let object = WordBackend::compile_object(program)?;
                // A read-only cache must not stop the compiler.
                let _ = entry.write(&object);
                // SAFETY: compile_object produced these bytes for this program.
                unsafe { WordBackend::from_object(program, &object) }.map(Self)
            }
        }
        /// The default CPU backend compiles verified kernels with Keel.
        pub const CPU_USES_KEEL: bool = true;
    } else {
        use laminar_core::lang::host::{CpuMap, IntegerCpuMap as IntegerCpu};
        type WordBackend = WordProgram;
        impl WordExecutable {
            /// Keel emission requires a build with the native CPU backend.
            pub fn emit_keel(_: &WordProgram) -> anyhow::Result<String> {
                bail!("sequential Keel emission requires the Keel CPU backend")
            }

            /// Laminar Keel lowering needs the native CPU backend.
            pub fn emit_keel_with(_: &WordProgram, _: &Self) -> anyhow::Result<String> {
                bail!("Laminar lowering requires the Keel CPU backend")
            }

            /// Laminar Keel lowering needs the native CPU backend.
            pub fn compile_with(_: &WordProgram, _: &Self) -> anyhow::Result<Self> {
                bail!("Laminar lowering requires the Keel CPU backend")
            }

            /// Retain verified bytecode for execution in the portable VM.
            pub fn compile(program: &WordProgram) -> anyhow::Result<Self> {
                Ok(Self(program.clone()))
            }

            /// The portable VM has no native image to save.
            pub fn compile_cached(program: &WordProgram, _: &KernelCache) -> anyhow::Result<Self> {
                Self::compile(program)
            }
        }
        /// The interpreter stages tensors through byte buffers.
        pub const CPU_USES_KEEL: bool = false;
    }
}

/// A reusable sequential program. Every run starts with fresh storage.
pub struct WordExecutable(WordBackend);

impl WordExecutable {
    /// Execution engine selected by this build.
    pub const BACKEND: &'static str = if CPU_USES_KEEL {
        "cpu-keel-jit"
    } else {
        "cpu-word-vm"
    };

    /// Run with the standard instruction and storage budgets.
    pub fn run(&self, input: &[u8]) -> Result<Vec<u32>, String> {
        self.0.run(input)
    }

    /// Run with explicit instruction and storage budgets.
    pub fn run_with_limits(&self, input: &[u8], limits: WordLimits) -> Result<Vec<u32>, String> {
        self.0.run_with_limits(input, limits)
    }

    /// Run a Laminar compiler and verify its code and source offsets.
    pub fn compile_host(&self, source: &[u8]) -> Result<WordProgram, String> {
        WordProgram::decode_host(&self.run(source)?, source.len())
    }

    /// Run a map compiler and verify the resulting postfix expression.
    pub fn compile_map(&self, source: &[u8]) -> Result<WordMap, String> {
        WordMap::decode(&self.run(source)?, source.len())
    }
}

/// CPU implementation used by f32 host dispatches in this build.
pub const CPU_VARIANT: &str = if CPU_USES_KEEL {
    "cpu-keel-jit-f32"
} else {
    "cpu-block-ir-f32"
};

/// A reusable pipeline on the explicitly requested devices. Compilation never
/// falls back to a different adapter or to the CPU.
pub struct HostExecutable(Execution);

enum Execution {
    Integer(Box<integer::Pipeline>),
    Static(Pipeline<Backend>),
    Dynamic(Box<FlowExecutable<flow::Devices>>),
}

enum Backend {
    Cpu(Box<CpuMap>),
    Metal(metal::MetalMap),
}

impl Backend {
    fn device_name(&self) -> Option<&str> {
        match self {
            Self::Cpu(_) => None,
            Self::Metal(map) => Some(map.device_name()),
        }
    }
}

impl Stage for Backend {
    fn validate(&self, launch: Launch) -> anyhow::Result<()> {
        match self {
            Self::Cpu(map) => map.validate(launch),
            Self::Metal(map) => map.validate(launch),
        }
    }

    fn execute(
        &self,
        launch: Launch,
        inputs: &[&[f32]],
        captures: &[f32],
    ) -> anyhow::Result<Vec<f32>> {
        match self {
            Self::Cpu(map) => map.execute(launch, inputs, captures),
            Self::Metal(map) => map.execute(launch, inputs, captures),
        }
    }
}

impl HostExecutable {
    /// Prepare straight-line pipelines immediately. Dynamic entries open
    /// devices on the selected path and cache each reached kernel.
    pub fn compile(program: &HostProgram) -> anyhow::Result<Self> {
        if let Some(p) = program.integer() {
            return Ok(Self(Execution::Integer(Box::new(
                integer::Pipeline::compile(p)?,
            ))));
        }
        if program.flow().is_some() {
            let flow = FlowExecutable::new(program, flow::Devices::default());
            return Ok(Self(Execution::Dynamic(Box::new(flow))));
        }
        let mut devices = HashMap::new();
        let pipeline = Pipeline::compile_with(program, |ir| match ir.device() {
            Device::Cpu => Ok(Backend::Cpu(Box::new(CpuMap::compile(ir)?))),
            Device::Gpu(0) => {
                let map = metal::MetalMap::compile(ir, devices.entry(ir.open.span).or_default())
                    .with_context(|| {
                        format!(
                            "{}: Gpu::new(0) for kernel `{}`",
                            ir.open.span,
                            ir.kernel_name()
                        )
                    })?;
                Ok(Backend::Metal(map))
            }
            Device::Gpu(index) => bail!(
                "{}: Gpu::new({index}) is unavailable, only the default Metal device (ordinal 0) is supported",
                ir.open.span
            ),
        })?;
        Ok(Self(Execution::Static(pipeline)))
    }

    /// Execute an integer entry. Scalar values must fit their declared types.
    pub fn run_integer(&self, input: &IntTensor, scalars: &[i64]) -> anyhow::Result<IntTensor> {
        let Execution::Integer(p) = &self.0 else {
            bail!("expected an integer entry")
        };
        p.run(input, scalars)
    }

    /// Hardware name for the final static Metal stage. A dynamic entry may
    /// choose different devices each time it runs, so has no fixed name.
    #[must_use]
    pub fn device_name(&self) -> Option<&str> {
        match &self.0 {
            Execution::Static(pipeline) => pipeline.last_stage().device_name(),
            Execution::Dynamic(_) | Execution::Integer(_) => None,
        }
    }

    /// Metal device name for the requested stage, if present.
    #[must_use]
    pub fn stage_device_name(&self, index: usize) -> Option<&str> {
        match &self.0 {
            Execution::Static(pipeline) => pipeline.stage(index).and_then(Backend::device_name),
            Execution::Dynamic(_) | Execution::Integer(_) => None,
        }
    }

    /// Check portable geometry and any statically selected device limits.
    /// Dynamic entries validate device limits when a dispatch is reached.
    pub fn plan(&self, len: usize) -> anyhow::Result<Launch> {
        match &self.0 {
            Execution::Integer(_) => IntegerProgram::plan(len),
            Execution::Static(pipeline) => pipeline.plan(len),
            Execution::Dynamic(flow) => flow.plan(len),
        }
    }

    /// Plan the first matrix product for M rows, N columns and inner size K.
    pub fn plan_matmul(&self, shape: [usize; 3]) -> anyhow::Result<Launch> {
        match &self.0 {
            Execution::Static(_) | Execution::Integer(_) => {
                anyhow::bail!("expected a matrix product entry")
            }
            Execution::Dynamic(flow) => flow.plan_matmul(shape),
        }
    }

    /// Plan a contiguous row-major matrix without allocating its storage.
    pub fn plan_matrix(&self, shape: [usize; 2]) -> anyhow::Result<Launch> {
        match &self.0 {
            Execution::Static(p) => p.plan_matrix(shape),
            Execution::Integer(_) => bail!("integer vectors require run_integer"),
            Execution::Dynamic(flow) => flow.plan_matrix(shape),
        }
    }

    /// Return the vector results of the entry in declaration order.
    pub fn run_outputs(
        &self,
        inputs: &[&[f32]],
        scalars: &[f32],
        counts: &[u32],
    ) -> anyhow::Result<Vec<Vec<f32>>> {
        match &self.0 {
            Execution::Static(_) => Ok(vec![self.run_with_counts(inputs, scalars, counts)?]),
            Execution::Integer(_) => bail!("integer vectors require run_integer"),
            Execution::Dynamic(flow) => flow.run_outputs(inputs, scalars, counts),
        }
    }

    /// Return all results of a matrix entry. Full tensors use row-major order,
    /// while row statistics contain one value per row.
    pub fn run_matrix_outputs(
        &self,
        inputs: &[MatrixRef<'_>],
        scalars: &[f32],
        counts: &[u32],
    ) -> anyhow::Result<Vec<Vec<f32>>> {
        match &self.0 {
            Execution::Static(p) => Ok(vec![p.run_matrices(inputs, scalars, counts)?]),
            Execution::Integer(_) => bail!("integer vectors require run_integer"),
            Execution::Dynamic(flow) => flow.run_matrix_outputs(inputs, scalars, counts),
        }
    }

    /// Run a matrix entry that returns a single tensor.
    pub fn run_matrices(
        &self,
        inputs: &[MatrixRef<'_>],
        scalars: &[f32],
        counts: &[u32],
    ) -> anyhow::Result<Vec<f32>> {
        match &self.0 {
            Execution::Static(p) => p.run_matrices(inputs, scalars, counts),
            Execution::Integer(_) => bail!("integer vectors require run_integer"),
            Execution::Dynamic(flow) => flow.run_matrices(inputs, scalars, counts),
        }
    }

    /// Convenience entry for programs taking a single tensor and no scalars.
    pub fn run(&self, input: &[f32]) -> anyhow::Result<Vec<f32>> {
        self.run_with(&[input], &[])
    }

    /// Bind tensors and scalars in declaration order and return a fresh result.
    pub fn run_with(&self, inputs: &[&[f32]], scalars: &[f32]) -> anyhow::Result<Vec<f32>> {
        self.run_with_counts(inputs, scalars, &[])
    }

    /// Supply tensors, f32 values and u32 counts in each group's parameter order.
    pub fn run_with_counts(
        &self,
        inputs: &[&[f32]],
        scalars: &[f32],
        counts: &[u32],
    ) -> anyhow::Result<Vec<f32>> {
        match &self.0 {
            Execution::Static(pipeline) => {
                ensure!(
                    counts.is_empty(),
                    "expected no u32 arguments, got {}",
                    counts.len()
                );
                pipeline.run_with(inputs, scalars)
            }
            Execution::Integer(_) => bail!("integer vectors require run_integer"),
            Execution::Dynamic(flow) => flow.run_with_counts(inputs, scalars, counts),
        }
    }
}
