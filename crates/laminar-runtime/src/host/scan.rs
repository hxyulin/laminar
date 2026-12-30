//! Device-wide prefix sums and stable, exact-length compaction on Metal.
use anyhow::{Context as _, ensure};
use laminar_core::lang::host::{
    IntTensor, IntType, IntegerPrimitive, IntegerProgram, IntegerStage,
};

use crate::{MetalBuffer, MetalPipeline, MetalRuntime};

pub(super) struct Prefix {
    groups: MetalPipeline,
    carries: MetalPipeline,
    width: usize,
}

pub(super) struct Scan {
    prefix: Prefix,
    scatter: Option<MetalPipeline>,
    op: IntegerPrimitive,
}

fn pipeline(runtime: &MetalRuntime, source: &str, name: &str) -> anyhow::Result<MetalPipeline> {
    let pipeline = runtime.compile_msl_precise(source, name)?;
    ensure!(
        IntegerProgram::plan(1)?.block == [256, 1, 1]
            && pipeline.stats().max_total_threads_per_threadgroup >= 256,
        "Metal scan requires 256 threads per group"
    );
    Ok(pipeline)
}

fn source(element: &str, count: &str) -> String {
    include_str!("scan.metal")
        .replace("Element", element)
        .replace("Count", count)
}

impl Prefix {
    fn compile(runtime: &MetalRuntime, source: &str, width: usize) -> anyhow::Result<Self> {
        Ok(Self {
            groups: pipeline(runtime, source, "scan_groups")?,
            carries: pipeline(runtime, source, "add_carries")?,
            width,
        })
    }

    // A vector of binary flags cannot sum above u32::MAX. Use its existing
    // word storage and avoid a conversion pass and a temporary allocation.
    pub(super) fn binary(runtime: &MetalRuntime) -> anyhow::Result<Self> {
        Self::compile(runtime, &source("uchar", "uint"), 4)
    }

    // Each dispatch completes before another reads its totals. Recursion
    // shrinks the domain by 256, so a u32 launch needs at most four levels.
    pub(super) fn run(
        &self,
        runtime: &MetalRuntime,
        values: &MetalBuffer,
        len: usize,
    ) -> anyhow::Result<()> {
        let launch = IntegerProgram::plan(len)?;
        let groups = launch.grid[0] as usize;
        let sums = runtime.alloc_buffer(groups * self.width)?;
        let dispatch = |pipeline| {
            runtime.dispatch_device_buffers(
                pipeline,
                &[values, &sums],
                &launch.len.to_le_bytes(),
                launch.grid,
                launch.block,
                1,
            )
        };
        dispatch(&self.groups)?;
        if groups > 1 {
            self.run(runtime, &sums, groups)?;
            dispatch(&self.carries)?;
        }
        Ok(())
    }
}

impl Scan {
    pub(super) fn compile(
        runtime: &MetalRuntime,
        stage: &IntegerStage,
        op: IntegerPrimitive,
    ) -> anyhow::Result<Self> {
        let element = if stage.input_type() == IntType::U8 {
            "uchar"
        } else {
            "uint"
        };
        let source = source(element, "ulong");
        Ok(Self {
            prefix: Prefix::compile(runtime, &source, 8)?,
            scatter: (op == IntegerPrimitive::Compact)
                .then(|| pipeline(runtime, &source, "scatter_selected"))
                .transpose()?,
            op,
        })
    }

    pub(super) fn run(
        &self,
        runtime: &MetalRuntime,
        input: &IntTensor,
        mask: Option<&[u32]>,
    ) -> anyhow::Result<IntTensor> {
        let words = match (mask, input) {
            (Some(flags), _) => flags,
            (None, IntTensor::U32(words)) => words.as_slice(),
            _ => anyhow::bail!("expected u32 scan input"),
        };
        let n = words.len();
        if n == 0 {
            return IntTensor::from_bytes(input.ty(), &[]);
        }
        let launch = IntegerProgram::plan(n)?;
        let bytes = n.checked_mul(8).context("scan size overflow")?;
        ensure!(
            bytes <= runtime.max_buffer_length(),
            "scan exceeds Metal buffer limit"
        );
        // Widen on upload. Even u32::MAX copies of u32::MAX fit in u64.
        let mut storage = runtime.alloc_buffer(bytes)?;
        for (i, (dst, &word)) in storage
            .as_bytes_mut()
            .as_chunks_mut::<8>()
            .0
            .iter_mut()
            .zip(words)
            .enumerate()
        {
            ensure!(
                mask.is_none() || word <= 1,
                "compact mask must be 0 or 1 at element {i}"
            );
            dst.copy_from_slice(&u64::from(word).to_le_bytes());
        }
        self.prefix.run(runtime, &storage, n)?;
        let (prefix, _) = storage.as_bytes().as_chunks::<8>();
        let total = u64::from_le_bytes(prefix[n - 1]);
        if let Some(scatter) = &self.scatter {
            ensure!(total <= u64::from(launch.len), "invalid compact count");
            if total == 0 {
                return IntTensor::from_bytes(input.ty(), &[]);
            }
            let width = input.ty().width();
            let mut src = runtime.alloc_buffer(n * width)?;
            src.as_bytes_mut().copy_from_slice(&input.bytes());
            let dst = runtime.alloc_buffer(total as usize * width)?;
            let mut params = [0u8; 8];
            params[..4].copy_from_slice(&launch.len.to_le_bytes());
            params[4..].copy_from_slice(&(total as u32).to_le_bytes());
            runtime.dispatch_device_buffers(
                scatter,
                &[&src, &storage, &dst],
                &params,
                launch.grid,
                launch.block,
                1,
            )?;
            return IntTensor::from_bytes(input.ty(), dst.as_bytes());
        }
        if total > u64::from(u32::MAX) {
            let bad = prefix.partition_point(|&v| u32::try_from(u64::from_le_bytes(v)).is_ok());
            anyhow::bail!("integer overflow at element {bad}");
        }
        let mut result = Vec::with_capacity(n);
        if self.op == IntegerPrimitive::ExclusiveScan {
            result.push(0);
        }
        result.extend(
            prefix[..n - result.len()]
                .iter()
                .map(|&v| u64::from_le_bytes(v) as u32),
        );
        Ok(IntTensor::U32(result))
    }
}
