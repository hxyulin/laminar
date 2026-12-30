//! Metal execution for a checked f32 kernel.

use std::rc::Rc;

use anyhow::{Context as _, ensure};
use laminar_core::lang::host::{
    GpuCompletion, GpuTensor, HostIr, Launch, ResidentCompletion, StageLayout,
};

use crate::{KernelCache, MetalBuffer, MetalPipeline, MetalRuntime, metal::MetalAllocation};

fn upload(runtime: &MetalRuntime, input: &[f32]) -> anyhow::Result<MetalBuffer> {
    ensure!(
        size_of_val(input) <= runtime.max_buffer_length(),
        "input exceeds the Metal device buffer limit"
    );
    let mut src = runtime.alloc_buffer(size_of_val(input))?;
    let (words, _) = src.as_bytes_mut().as_chunks_mut::<4>();
    for (word, value) in words.iter_mut().zip(input) {
        *word = value.to_le_bytes();
    }
    Ok(src)
}

pub(super) fn upload_resident(
    runtime: &Rc<MetalRuntime>,
    input: &[f32],
) -> anyhow::Result<GpuTensor> {
    let allocation = MetalAllocation {
        buffer: upload(runtime, input)?,
        runtime: Rc::clone(runtime),
    };
    Ok(GpuTensor::new(input.len(), Rc::new(allocation)))
}

fn allocation(input: &GpuTensor) -> anyhow::Result<Rc<MetalAllocation>> {
    Rc::clone(&input.storage)
        .downcast::<MetalAllocation>()
        .map_err(|_| anyhow::anyhow!("expected a resident Metal tensor"))
}

pub(super) fn download(runtime: &MetalRuntime, input: &GpuTensor) -> anyhow::Result<Vec<f32>> {
    let input = allocation(input)?;
    ensure!(
        runtime.adapter_id.is_some() && runtime.adapter_id == input.runtime.adapter_id,
        "download from a different Metal adapter"
    );
    read_buffer(&input.buffer)
}

pub(super) struct MetalMap {
    // Rust drops fields in declaration order. The pipeline's destructor calls
    // into the dynamic library held by the runtime.
    pipeline: MetalPipeline,
    layout: StageLayout,
    runtime: Rc<MetalRuntime>,
    device_name: String,
}

impl MetalMap {
    pub(super) fn compile(
        ir: &HostIr,
        device: &mut Option<Rc<MetalRuntime>>,
    ) -> anyhow::Result<Self> {
        Self::compile_on(ir, || {
            if let Some(runtime) = device {
                return Ok(Rc::clone(runtime));
            }
            let runtime = Rc::new(MetalRuntime::new(&KernelCache::default_dir()?)?);
            *device = Some(Rc::clone(&runtime));
            Ok(runtime)
        })
    }

    pub(super) fn compile_on(
        ir: &HostIr,
        open: impl FnOnce() -> anyhow::Result<Rc<MetalRuntime>>,
    ) -> anyhow::Result<Self> {
        let layout = StageLayout::new(ir)?;
        // Metal's buffer argument table has slots 0..=30. A state update
        // reads the old state, writes a fresh buffer and binds one scalar block.
        let bindings = ir.inputs.len() + ir.outputs().len() + 1;
        ensure!(
            bindings <= 31,
            "Metal requires {bindings} buffer bindings including packed scalars, limit is 31"
        );
        // The shim passes a packed scalar block via setBytes (4 KiB maximum).
        let tiled = ir.tile().is_some();
        let extents = if ir.is_matmul() {
            3
        } else if ir.is_rows() || tiled {
            2
        } else {
            1
        };
        ensure!(
            ir.captures.len() + extents <= 1024,
            "Metal accepts at most 1024 scalar parameters including extents"
        );
        let (source, entry) = ir.emit_metal()?;
        let runtime = open()?;
        let device_name = runtime.device_name();
        let pipeline = runtime
            .compile_msl_precise(&source, entry)
            .with_context(|| format!("compiling `{}` for {device_name}", ir.kernel_name()))?;
        let launch = if ir.is_matmul() {
            ir.plan_matmul_for([1; 3])?
        } else if tiled {
            ir.plan_matrix_for([1, 1])?
        } else {
            ir.plan_for(1)?
        };
        let threads = launch.block.into_iter().product::<u32>();
        let limit = pipeline.stats().max_total_threads_per_threadgroup;
        ensure!(
            threads <= limit,
            "kernel `{}` requires {threads} threads per threadgroup, {device_name} pipeline allows {limit}",
            ir.kernel_name()
        );
        Ok(Self {
            pipeline,
            layout,
            runtime,
            device_name,
        })
    }

    pub(super) fn device_name(&self) -> &str {
        &self.device_name
    }

    pub(super) fn validate(&self, launch: Launch) -> anyhow::Result<()> {
        check_limit(launch, self.runtime.max_buffer_length())
    }

    pub(super) fn execute(
        &self,
        launch: Launch,
        inputs: &[&[f32]],
        captures: &[f32],
    ) -> anyhow::Result<Vec<f32>> {
        self.layout.check_single()?;
        Ok(self
            .execute_many(launch, inputs, captures, [0; 2])?
            .remove(0))
    }

    pub(super) fn execute_many(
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
        let sources = inputs
            .iter()
            .map(|input| upload(&self.runtime, input))
            .collect::<anyhow::Result<Vec<_>>>()?;
        let outputs = sizes
            .into_iter()
            .map(|bytes| self.runtime.alloc_buffer(bytes))
            .collect::<anyhow::Result<Vec<_>>>()?;
        self.dispatch(launch, &sources, &outputs, captures, axes)?;
        drop(sources);
        outputs.iter().map(read_buffer).collect()
    }

    pub(super) fn submit(
        &self,
        launch: Launch,
        input: &[f32],
        captures: &[f32],
    ) -> anyhow::Result<GpuCompletion> {
        self.layout.check_single()?;
        let sizes = self
            .layout
            .output_bytes(launch, &[input], captures, [0; 2])?;
        let mut submission = self.runtime.submit_map(
            &self.pipeline,
            vec![Rc::new(MetalAllocation {
                buffer: upload(&self.runtime, input)?,
                runtime: Rc::clone(&self.runtime),
            })],
            self.runtime.alloc_buffer(sizes[0])?,
            &self.params(launch, captures, [0; 2]),
            launch,
        )?;
        Ok(Box::new(move || read_buffer(&submission.wait()?.buffer)))
    }

    pub(super) fn submit_resident(
        &self,
        launch: Launch,
        inputs: &[&GpuTensor],
        captures: &[f32],
    ) -> anyhow::Result<ResidentCompletion> {
        self.layout.check_single()?;
        let inputs = inputs
            .iter()
            .map(|input| allocation(input))
            .collect::<anyhow::Result<Vec<_>>>()?;
        ensure!(
            inputs
                .iter()
                .all(|input| input.buffer.len() == launch.bytes_per_buffer),
            "wrong resident Metal buffer length"
        );
        let mut submission = self.runtime.submit_map(
            &self.pipeline,
            inputs,
            self.runtime.alloc_buffer(launch.bytes_per_buffer)?,
            &self.params(launch, captures, [0; 2]),
            launch,
        )?;
        Ok(Box::new(move || {
            let output = Rc::clone(submission.wait()?);
            Ok(GpuTensor::new(launch.len as usize, output))
        }))
    }

    fn params(&self, launch: Launch, captures: &[f32], axes: [u32; 2]) -> Vec<u8> {
        // MSL binds a single scalar parameter struct after all buffers.
        let extents = self.layout.extents(launch, axes);
        let mut params = Vec::with_capacity((captures.len() + extents.size_hint().0) * 4);
        for value in captures {
            params.extend_from_slice(&value.to_le_bytes());
        }
        for extent in extents {
            params.extend_from_slice(&extent.to_le_bytes());
        }
        params
    }

    fn dispatch(
        &self,
        launch: Launch,
        sources: &[MetalBuffer],
        outputs: &[MetalBuffer],
        captures: &[f32],
        axes: [u32; 2],
    ) -> anyhow::Result<()> {
        let buffers: Vec<_> = sources.iter().chain(outputs).collect();
        let params = self.params(launch, captures, axes);
        self.runtime.dispatch_device_buffers(
            &self.pipeline,
            &buffers,
            &params,
            launch.grid,
            launch.block,
            1,
        )?;
        Ok(())
    }
}

fn read_buffer(dst: &MetalBuffer) -> anyhow::Result<Vec<f32>> {
    let (words, _) = dst.as_bytes().as_chunks::<4>();
    let mut result = Vec::new();
    result.try_reserve_exact(words.len())?;
    result.extend(words.iter().copied().map(f32::from_le_bytes));
    Ok(result)
}

fn check_limit(launch: Launch, max_buffer_length: usize) -> anyhow::Result<()> {
    ensure!(
        launch.bytes_per_buffer <= max_buffer_length,
        "map requires {} bytes per buffer, Metal device limit is {max_buffer_length} bytes",
        launch.bytes_per_buffer
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::{HostIr, check_limit};

    #[test]
    fn device_limit_is_per_buffer_and_checked_before_allocation() -> anyhow::Result<()> {
        check_limit(HostIr::plan(0)?, 0)?;
        let launch = HostIr::plan(257)?;
        check_limit(launch, 1028)?;
        let error = check_limit(launch, 1027).unwrap_err().to_string();
        assert!(error.contains("1028") && error.contains("1027"), "{error}");
        Ok(())
    }

    #[cfg(target_os = "macos")]
    fn live_stage(
        source: &str,
        axes: [u32; 2],
        inner: Option<u32>,
    ) -> anyhow::Result<Option<(super::MetalMap, super::Launch)>> {
        use super::{KernelCache, MetalMap, MetalRuntime};
        use laminar_core::lang::host::HostProgram;

        let program = HostProgram::parse(source, "main")?;
        if std::env::var("LAMINAR_REQUIRE_METAL").as_deref() != Ok("1")
            && (program.ir().emit_metal().is_err()
                || !MetalRuntime::is_available(&KernelCache::default_dir()?))
        {
            return Ok(None);
        }
        let ir = program.ir();
        let launch = if let Some(k) = inner {
            ir.plan_matmul_for([axes[0], axes[1], k].map(|n| n as usize))?
        } else if ir.tile().is_some() {
            ir.plan_matrix_for(axes.map(|n| n as usize))?
        } else {
            ir.plan_for((axes[0] * axes[1]) as usize)?
        };
        Ok(Some((MetalMap::compile(ir, &mut None)?, launch)))
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn normalization_writes_only_the_declared_spans() -> anyhow::Result<()> {
        let source = include_str!("../../../../examples/host/normalize.lam")
            .replace("Cpu::new()", "Gpu::new(0)");
        let Some((map, mut launch)) = live_stage(&source, [2, 257], None)? else {
            return Ok(());
        };
        launch.grid = [2, 1, 1];
        let input = 0_f32.to_le_bytes().repeat(1024);
        let mut src = map.runtime.alloc_buffer(input.len())?;
        src.as_bytes_mut().copy_from_slice(&input);
        // Back the extra inactive lanes, including a full-sized second buffer,
        // so out-of-range stores leave a visible trace.
        let mut outputs = [
            map.runtime.alloc_buffer(input.len())?,
            map.runtime.alloc_buffer(input.len())?,
        ];
        for output in &mut outputs {
            output.as_bytes_mut().fill(0xa5);
        }
        map.dispatch(
            launch,
            std::slice::from_ref(&src),
            &outputs,
            &[1.],
            [2, 257],
        )?;
        assert_eq!(src.as_bytes(), input);
        for (buffer, len, expected) in [(&outputs[0], 514, 0_f32), (&outputs[1], 2, 1_f32)] {
            let (result, guard) = buffer.as_bytes().split_at(len * size_of::<f32>());
            assert_eq!(result, expected.to_le_bytes().repeat(len));
            assert!(guard.iter().all(|&b| b == 0xa5));
        }
        Ok(())
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn partial_threadgroup_preserves_shared_buffer_guards() -> anyhow::Result<()> {
        check_tail(
            include_str!("../../../../examples/host/twice_metal.lam"),
            [1, 257],
            6.,
        )?;
        let source = include_str!("../../../../examples/host/block_relu.lam")
            .replace("Cpu::new()", "Gpu::new(0)");
        check_tail(&source, [1, 257], 3.)
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn matrix_tile_preserves_guards_beyond_both_edges() -> anyhow::Result<()> {
        let source = include_str!("../../../../examples/host/tile_relu.lam")
            .replace("Cpu::new()", "Gpu::new(0)");
        // Only one lane of the bottom-right tile has a valid coordinate.
        check_tail(&source, [9, 17], 3.)
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn transpose_preserves_guards_beyond_both_edges() -> anyhow::Result<()> {
        let source = include_str!("../../../../examples/host/transpose.lam")
            .replace("Cpu::new()", "Gpu::new(0)");
        check_tail(&source, [17, 33], 3.)
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn matrix_product_ignores_padding_and_preserves_output_guards() -> anyhow::Result<()> {
        let source = include_str!("../../../../examples/host/matmul.lam")
            .replace("Cpu::new()", "Gpu::new(0)");
        let axes = [17, 33];
        let Some((map, launch)) = live_stage(&source, axes, Some(35))? else {
            return Ok(());
        };
        // Back all three padded dimensions. Reading past either input
        // exposes a NaN and writing past the output disturbs the guard.
        let padded = 48 * 48 * size_of::<f32>();
        let mut inputs = [
            map.runtime.alloc_buffer(padded)?,
            map.runtime.alloc_buffer(padded)?,
        ];
        for (src, len) in inputs.iter_mut().zip([17 * 35, 35 * 33]) {
            let bytes = src.as_bytes_mut();
            bytes.fill(0xff);
            bytes[..len * 4].copy_from_slice(&1_f32.to_le_bytes().repeat(len));
        }
        let mut dst = map.runtime.alloc_buffer(padded)?;
        dst.as_bytes_mut().fill(0xa5);
        map.dispatch(launch, &inputs, std::slice::from_ref(&dst), &[], axes)?;
        let (data, guard) = dst.as_bytes().split_at(launch.bytes_per_buffer);
        assert_eq!(data, 35_f32.to_le_bytes().repeat(17 * 33));
        assert!(guard.iter().all(|&byte| byte == 0xa5));
        Ok(())
    }

    #[cfg(target_os = "macos")]
    fn check_tail(source: &str, axes: [u32; 2], expected: f32) -> anyhow::Result<()> {
        let Some((map, launch)) = live_stage(source, axes, None)? else {
            return Ok(());
        };
        map.validate(launch)?;
        // Back every lane so a missing bounds check would change the sentinel.
        let lanes = launch.grid.into_iter().chain(launch.block).product::<u32>() as usize;
        assert!(lanes > launch.len as usize);
        let input = 3_f32.to_le_bytes().repeat(lanes);
        let mut src = map.runtime.alloc_buffer(input.len())?;
        let mut dst = map.runtime.alloc_buffer(input.len())?;
        src.as_bytes_mut().copy_from_slice(&input);
        dst.as_bytes_mut().fill(0xa5);
        map.dispatch(
            launch,
            std::slice::from_ref(&src),
            std::slice::from_ref(&dst),
            &[],
            axes,
        )?;
        assert_eq!(src.as_bytes(), input);
        let (result, guard) = dst.as_bytes().split_at(launch.bytes_per_buffer);
        assert_eq!(result, expected.to_le_bytes().repeat(launch.len as usize));
        assert!(guard.iter().all(|&byte| byte == 0xa5));
        Ok(())
    }
}
