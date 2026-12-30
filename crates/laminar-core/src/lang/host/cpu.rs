//! CPU execution of host maps and zips.

use super::{
    CpuJobCompiler, Device, FlowBackend, FlowExecutable, HostIr, HostProgram, Launch, MatrixRef,
    OpenDevice, OutputShape, Pipeline, Stage, launch::validate_inputs, validate_rows,
};
use crate::dsl::{
    CompiledBlockKernel, EvalPrecision, EvalScalar, TileParam, eval_compiled_block_ir,
};

/// A host program compiled for the CPU interpreter.
pub struct Executable(Execution);

enum Execution {
    Integer(super::IntegerProgram, Vec<Option<super::IntegerCpuMap>>),
    Linear(Pipeline<CpuMap>),
    Dynamic(Box<FlowExecutable<Interpreter>>),
}

#[derive(Default)]
struct Interpreter(std::collections::BTreeMap<usize, CpuMap>);

impl FlowBackend for Interpreter {
    fn discover(&mut self) -> anyhow::Result<Vec<u64>> {
        anyhow::bail!("GPU discovery requires the runtime")
    }
    fn open(&mut self, device: OpenDevice, _: Option<u64>) -> anyhow::Result<()> {
        if let Device::Gpu(index) = device.device {
            anyhow::bail!("Gpu::new({index}) is unavailable for CPU execution");
        }
        Ok(())
    }
    fn max_buffer_length(&self, _: OpenDevice) -> anyhow::Result<usize> {
        anyhow::bail!("GPU queries require the runtime")
    }
    fn cpu_job_compiler(&self) -> Option<CpuJobCompiler> {
        Some(|ir| {
            let map = CpuMap::compile(ir)?;
            Ok(Box::new(move |cpu, launch, input, captures| {
                map.execute_on(cpu, launch, &[input], captures)
            }))
        })
    }

    fn dispatch_cpu(
        &mut self,
        cpu: &crate::lang::host::Cpu,
        index: usize,
        ir: &HostIr,
        launch: Launch,
        inputs: &[&[f32]],
        captures: &[f32],
    ) -> anyhow::Result<Vec<f32>> {
        self.stage(index, ir)?
            .execute_on(cpu, launch, inputs, captures)
    }

    fn dispatch(
        &mut self,
        index: usize,
        ir: &HostIr,
        launch: Launch,
        inputs: &[&[f32]],
        captures: &[f32],
    ) -> anyhow::Result<Vec<f32>> {
        self.stage(index, ir)?.execute(launch, inputs, captures)
    }

    fn dispatch_many(
        &mut self,
        index: usize,
        ir: &HostIr,
        launch: Launch,
        inputs: &[&[f32]],
        captures: &[f32],
        axes: [u32; 2],
    ) -> anyhow::Result<Vec<Vec<f32>>> {
        self.stage(index, ir)?
            .execute_many(launch, inputs, captures, axes)
    }
}

impl Interpreter {
    fn stage(&mut self, index: usize, ir: &HostIr) -> anyhow::Result<&CpuMap> {
        use std::collections::btree_map::Entry;
        Ok(match self.0.entry(index) {
            Entry::Occupied(e) => e.into_mut(),
            Entry::Vacant(e) => e.insert(CpuMap::compile(ir)?),
        })
    }
}

impl Executable {
    pub(super) fn compile(program: &HostProgram) -> anyhow::Result<Self> {
        Ok(Self(if let Some(p) = program.integer() {
            let maps = p
                .stages()
                .iter()
                .map(|s| {
                    anyhow::ensure!(
                        s.device() == super::Device::Cpu,
                        "GPU placement requires the runtime"
                    );
                    s.primitive()
                        .is_none()
                        .then(|| super::IntegerCpuMap::compile(s))
                        .transpose()
                })
                .collect::<anyhow::Result<_>>()?;
            Execution::Integer(p.clone(), maps)
        } else if program.flow().is_some() {
            Execution::Dynamic(Box::new(FlowExecutable::new(
                program,
                Interpreter::default(),
            )))
        } else {
            Execution::Linear(Pipeline::compile_with(program, CpuMap::compile)?)
        }))
    }

    /// Evaluate a typed integer vector with checked scalar arguments.
    pub fn run_integer(
        &self,
        input: &super::IntTensor,
        scalars: &[i64],
    ) -> anyhow::Result<super::IntTensor> {
        let Execution::Integer(p, maps) = &self.0 else {
            anyhow::bail!("expected an integer entry")
        };
        p.execute(input, scalars, |i, stage, input, mask, args| {
            match &maps[i] {
                Some(map) => map.run(input, args),
                None => stage.run_cpu_primitive(input, mask),
            }
        })
    }

    /// Check the portable launch bounds for this tensor length.
    pub fn plan(&self, len: usize) -> anyhow::Result<Launch> {
        match &self.0 {
            Execution::Integer(..) => super::IntegerProgram::plan(len),
            Execution::Linear(p) => p.plan(len),
            Execution::Dynamic(flow) => flow.plan(len),
        }
    }

    /// Plan the first matrix product for M rows, N columns and inner size K.
    pub fn plan_matmul(&self, shape: [usize; 3]) -> anyhow::Result<Launch> {
        match &self.0 {
            Execution::Linear(_) | Execution::Integer(..) => {
                anyhow::bail!("expected a matrix product entry")
            }
            Execution::Dynamic(flow) => flow.plan_matmul(shape),
        }
    }

    /// Plan a contiguous row-major matrix without allocating its storage.
    pub fn plan_matrix(&self, shape: [usize; 2]) -> anyhow::Result<Launch> {
        match &self.0 {
            Execution::Integer(..) => anyhow::bail!("integer vectors require run_integer"),
            Execution::Linear(p) => p.plan_matrix(shape),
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
            Execution::Integer(..) => anyhow::bail!("integer vectors require run_integer"),
            Execution::Linear(_) => Ok(vec![self.run_with_counts(inputs, scalars, counts)?]),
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
            Execution::Integer(..) => anyhow::bail!("integer vectors require run_integer"),
            Execution::Linear(p) => Ok(vec![p.run_matrices(inputs, scalars, counts)?]),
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
            Execution::Integer(..) => anyhow::bail!("integer vectors require run_integer"),
            Execution::Linear(p) => p.run_matrices(inputs, scalars, counts),
            Execution::Dynamic(flow) => flow.run_matrices(inputs, scalars, counts),
        }
    }

    /// Run a single tensor entry.
    pub fn run(&self, input: &[f32]) -> anyhow::Result<Vec<f32>> {
        self.run_with(&[input], &[])
    }

    /// Bind tensors and f32 parameters.
    pub fn run_with(&self, inputs: &[&[f32]], scalars: &[f32]) -> anyhow::Result<Vec<f32>> {
        self.run_with_counts(inputs, scalars, &[])
    }

    /// Bind tensors, f32 parameters and u32 arguments.
    pub fn run_with_counts(
        &self,
        inputs: &[&[f32]],
        scalars: &[f32],
        counts: &[u32],
    ) -> anyhow::Result<Vec<f32>> {
        match &self.0 {
            Execution::Integer(..) => anyhow::bail!("integer vectors require run_integer"),
            Execution::Linear(p) => {
                anyhow::ensure!(
                    counts.is_empty(),
                    "expected 0 u32 arguments, got {}",
                    counts.len()
                );
                p.run_with(inputs, scalars)
            }
            Execution::Dynamic(p) => p.run_with_counts(inputs, scalars, counts),
        }
    }

    /// Statically compiled stage, if present.
    #[must_use]
    pub fn stage(&self, index: usize) -> Option<&CpuMap> {
        match &self.0 {
            Execution::Linear(p) => p.stage(index),
            Execution::Dynamic(_) | Execution::Integer(..) => None,
        }
    }

    /// Final stage of a static program.
    /// # Panics
    /// Panics for dynamic or integer programs without a fixed f32 stage.
    #[must_use]
    pub fn last_stage(&self) -> &CpuMap {
        match &self.0 {
            Execution::Linear(p) => p.last_stage(),
            Execution::Integer(..) => panic!("integer program has no f32 stage"),
            Execution::Dynamic(_) => panic!("dynamic program has no fixed last stage"),
        }
    }
}

/// Buffer counts, result shapes and scalar ABI shared by the CPU and Metal
/// adapters. All sizes are validated before either backend allocates buffers.
pub struct StageLayout {
    inputs: usize,
    captures: usize,
    outputs: Box<[OutputShape]>,
    rows: bool,
    matmul: bool,
    block_threads: Option<u32>,
    tile: Option<[u32; 2]>,
    epsilon: Option<usize>,
}

impl StageLayout {
    /// Retain the checked shape information alongside a compiled stage.
    pub fn new(ir: &HostIr) -> anyhow::Result<Self> {
        let params = &ir.kernel().params;
        let buffers = params
            .iter()
            .take_while(|p| matches!(p, TileParam::Buffer { .. }))
            .count();
        let extent_count = if ir.is_matmul() {
            3
        } else if ir.is_rows() || ir.tile().is_some() {
            2
        } else {
            1
        };
        // Use the block's real extents even when the equivalent scalar
        // expression only needs one synthetic length.
        let arity = ir
            .dispatch
            .block
            .as_ref()
            .map_or(params.len(), |block| block.abi.params.len());
        anyhow::ensure!(
            ir.inputs.len() + ir.outputs().len() == buffers
                && ir.captures.len() + extent_count + buffers == arity,
            "stage argument count differs from the kernel ABI"
        );
        Ok(Self {
            inputs: ir.inputs.len(),
            captures: ir.captures.len(),
            outputs: ir.outputs().into(),
            rows: ir.is_rows(),
            matmul: ir.is_matmul(),
            block_threads: ir.block_threads(),
            tile: ir.tile(),
            epsilon: ir.epsilon(),
        })
    }

    /// Check the original single-output pointwise API before using it.
    pub fn check_single(&self) -> anyhow::Result<()> {
        anyhow::ensure!(
            !self.rows && self.tile.is_none() && self.outputs.len() == 1,
            "this stage requires execute_many"
        );
        Ok(())
    }

    /// Validate geometry, including shape metadata supplied by direct callers.
    /// The returned lengths are the required output buffer sizes in bytes.
    pub fn output_bytes(
        &self,
        launch: Launch,
        inputs: &[&[f32]],
        captures: &[f32],
        axes: [u32; 2],
    ) -> anyhow::Result<Vec<usize>> {
        if self.matmul {
            let [left, right] = inputs else {
                anyhow::bail!("matrix product requires two input buffers");
            };
            anyhow::ensure!(captures.is_empty(), "unexpected matrix product captures");
            let [m, n] = axes.map(|v| v as usize);
            let k = launch
                .inner
                .ok_or_else(|| anyhow::anyhow!("missing inner extent"))?
                as usize;
            let tile = self
                .tile
                .ok_or_else(|| anyhow::anyhow!("missing product tile"))?;
            let expected =
                super::matrix::plan_matmul_for([m, n, k], tile).map_err(anyhow::Error::msg)?;
            anyhow::ensure!(
                launch == expected && left.len() == m * k && right.len() == k * n,
                "launch does not match the matrix product inputs"
            );
            return Ok(vec![launch.bytes_per_buffer]);
        }
        let len = validate_inputs(inputs, captures, self.inputs, self.captures)
            .map_err(anyhow::Error::msg)?;
        let mut expected = if let Some(tile) = self.tile {
            let expected = super::matrix::plan_matrix_for(axes.map(|d| d as usize), Some(tile))
                .map_err(anyhow::Error::msg)?;
            anyhow::ensure!(
                expected.len as usize == len,
                "matrix shape does not match the stage inputs"
            );
            expected
        } else {
            super::launch::plan_for(len, self.block_threads).map_err(anyhow::Error::msg)?
        };
        if self.rows {
            validate_rows(axes, captures, self.epsilon).map_err(anyhow::Error::msg)?;
            anyhow::ensure!(
                axes[0].checked_mul(axes[1]) == Some(expected.len),
                "matrix shape does not match the stage inputs"
            );
            expected.grid = [axes[0], 1, 1];
        }
        anyhow::ensure!(launch == expected, "launch does not match the stage inputs");
        // A pointwise map always preserves its operand length, even when the
        // operand itself holds the row statistics of a previous reduction.
        Ok(self
            .outputs
            .iter()
            .map(|shape| {
                if self.rows {
                    // The positive column count bounds every output by the input.
                    shape.length(len, axes) * size_of::<f32>()
                } else {
                    launch.bytes_per_buffer
                }
            })
            .collect())
    }

    /// Partition an independent, single-output pointwise stage. Rebase every
    /// input to the same range and replan the grid for that local length.
    pub fn execute_on(
        &self,
        cpu: &super::Cpu,
        launch: Launch,
        inputs: &[&[f32]],
        captures: &[f32],
        run: impl Fn(Launch, &[&[f32]], &mut [f32]) -> anyhow::Result<()> + Sync,
    ) -> anyhow::Result<Vec<f32>> {
        self.check_single()?;
        self.output_bytes(launch, inputs, captures, [0; 2])?;
        let mut output = Vec::new();
        output.try_reserve_exact(launch.len as usize)?;
        output.resize(launch.len as usize, 0.);
        cpu.for_each_chunk(&mut output, |start, out| {
            let local = super::launch::plan_for(out.len(), self.block_threads)?;
            let operands: Vec<_> = inputs
                .iter()
                .map(|x| &x[start..start + out.len()])
                .collect();
            run(local, &operands, out).map_err(|e| format!("{e:#}"))
        })
        .map_err(anyhow::Error::msg)?;
        Ok(output)
    }

    /// Scalar extent parameters follow the captures in ABI order.
    pub fn extents(&self, launch: Launch, axes: [u32; 2]) -> impl Iterator<Item = u32> {
        let matrix = self.rows || self.tile.is_some();
        let first = if matrix { axes[0] } else { launch.len };
        std::iter::once(first)
            .chain(matrix.then_some(axes[1]))
            .chain(launch.inner)
    }
}

/// A single checked stage compiled for the CPU interpreter.
pub struct CpuMap {
    kernel: CompiledBlockKernel,
    layout: StageLayout,
}

impl CpuMap {
    /// Verify and compile CPU placement once for all valid tensor lengths.
    pub fn compile(ir: &HostIr) -> anyhow::Result<Self> {
        Ok(Self {
            kernel: CompiledBlockKernel::compile(&ir.lower_cpu()?)?,
            layout: StageLayout::new(ir)?,
        })
    }

    fn dispatch(
        &self,
        launch: Launch,
        buffers: &mut [&mut [u8]],
        captures: &[f32],
        axes: [u32; 2],
    ) -> anyhow::Result<()> {
        let mut params: Vec<_> = captures.iter().copied().map(EvalScalar::F32).collect();
        params.extend(self.layout.extents(launch, axes).map(EvalScalar::U32));
        eval_compiled_block_ir(
            &self.kernel,
            buffers,
            &params,
            launch.grid,
            launch.block,
            EvalPrecision::F32,
        )
    }

    /// Run a checked pointwise stage on this unpinned CPU executor.
    pub fn execute_on(
        &self,
        cpu: &super::Cpu,
        launch: Launch,
        inputs: &[&[f32]],
        captures: &[f32],
    ) -> anyhow::Result<Vec<f32>> {
        if cpu.chunks(launch.len as usize) <= 1 {
            self.layout.check_single()?;
            return Ok(self
                .execute_many(launch, inputs, captures, [0; 2])?
                .remove(0));
        }
        self.layout
            .execute_on(cpu, launch, inputs, captures, |local, sources, out| {
                out.copy_from_slice(&self.execute_many(local, sources, captures, [0; 2])?[0]);
                Ok(())
            })
    }

    /// Execute one kernel with all input and output buffers bound together.
    pub fn execute_many(
        &self,
        launch: Launch,
        inputs: &[&[f32]],
        captures: &[f32],
        axes: [u32; 2],
    ) -> anyhow::Result<Vec<Vec<f32>>> {
        let sizes = self.layout.output_bytes(launch, inputs, captures, axes)?;
        if launch.grid[0] == 0 {
            return launch.zero_outputs(sizes.len());
        }
        // The interpreter takes mutable, little-endian byte slices, so even
        // repeated uses of the same caller tensor get independent staging.
        let mut sources = Vec::with_capacity(inputs.len());
        for input in inputs {
            let mut src = Vec::new();
            src.try_reserve_exact(size_of_val(*input))?;
            src.extend(input.iter().flat_map(|v| v.to_le_bytes()));
            sources.push(src);
        }
        let mut outputs = Vec::with_capacity(sizes.len());
        for bytes in sizes {
            let mut dst = Vec::new();
            dst.try_reserve_exact(bytes)?;
            dst.resize(bytes, 0);
            outputs.push(dst);
        }
        let mut buffers: Vec<_> = sources
            .iter_mut()
            .chain(&mut outputs)
            .map(Vec::as_mut_slice)
            .collect();
        self.dispatch(launch, &mut buffers, captures, axes)?;
        drop(sources);
        outputs
            .into_iter()
            .map(|dst| {
                let (words, _) = dst.as_chunks::<4>();
                let mut result = Vec::new();
                result.try_reserve_exact(words.len())?;
                result.extend(words.iter().copied().map(f32::from_le_bytes));
                Ok(result)
            })
            .collect()
    }
}

impl Stage for CpuMap {
    fn execute(
        &self,
        launch: Launch,
        inputs: &[&[f32]],
        captures: &[f32],
    ) -> anyhow::Result<Vec<f32>> {
        self.execute_on(
            &super::Cpu::new().map_err(anyhow::Error::msg)?,
            launch,
            inputs,
            captures,
        )
    }
}

#[cfg(test)]
mod tests {
    use crate::lang::host::{
        HostProgram,
        launch::{BLOCK, plan},
    };

    #[test]
    fn empty_and_partial_blocks() {
        assert_eq!(plan(0).unwrap().grid, [0, 1, 1]);
        for (n, blocks) in [(1, 1), (255, 1), (256, 1), (257, 2)] {
            let launch = plan(n).unwrap();
            assert_eq!(launch.grid, [blocks, 1, 1]);
            assert_eq!(launch.block, [256, 1, 1]);
        }
    }

    #[test]
    #[cfg(target_pointer_width = "64")]
    fn large_launches_cannot_wrap_the_final_increment() {
        let last_safe = u32::MAX as usize + 1 - BLOCK[0] as usize;
        assert_eq!(plan(last_safe).unwrap().grid, [1, 1, 1]);
        assert!(plan(last_safe + 1).is_err());
        assert!(plan(u32::MAX as usize).is_err());
        assert!(plan(u32::MAX as usize + 1).is_err());
        for n in [(1 << 31) - 1, 1 << 31, (1 << 31) + 1, last_safe] {
            let launch = plan(n).unwrap();
            let stride = launch.grid[0].checked_mul(launch.block[0]).unwrap();
            assert!(stride > 0);
            assert!((launch.len - 1).checked_add(stride).is_some());
        }
    }

    #[test]
    fn repeated_dispatch_preserves_input_and_output_guards() -> anyhow::Result<()> {
        let source = include_str!("../../../../../examples/host/twice.lam");
        let compiled = HostProgram::parse(source, "main")?.compile()?;
        assert_eq!(compiled.run(&[])?, Vec::<f32>::new());
        assert_eq!(compiled.run(&[-2., 0., 3.])?, [-4., 0., 6.]);
        let mut input = 3.0_f32.to_le_bytes().repeat(257);
        let original = input.clone();
        let mut output = vec![0xa5; input.len() + 8];
        compiled.last_stage().dispatch(
            compiled.plan(257)?,
            &mut [&mut input, &mut output[4..4 + original.len()]],
            &[],
            [0; 2],
        )?;
        assert_eq!(input, original);
        assert_eq!(&output[..4], &[0xa5; 4]);
        assert_eq!(
            &output[4..4 + original.len()],
            6.0_f32.to_le_bytes().repeat(257)
        );
        assert_eq!(&output[4 + original.len()..], &[0xa5; 4]);
        Ok(())
    }
}
