//! Fixed-capacity mark -> scan -> scatter/map with a single host readback
//! boundary. Prefix values are device-only until all kernels finish.
use anyhow::ensure;
use laminar_core::lang::host::{IntTensor, IntType, IntegerProgram};

use super::{compile_map, params};
use crate::{MetalPipeline, MetalRuntime, host::scan::Prefix};

pub(super) struct Bounded {
    mark: MetalPipeline,
    prefix: Prefix,
    scatter_map: MetalPipeline,
}

impl Bounded {
    pub(super) fn compile(
        runtime: &MetalRuntime,
        program: &IntegerProgram,
    ) -> anyhow::Result<Self> {
        Ok(Self {
            mark: compile_map(runtime, program.stages()[0].emit_metal()?)?,
            prefix: Prefix::binary(runtime)?,
            scatter_map: compile_map(runtime, program.emit_bounded_metal()?)?,
        })
    }

    pub(super) fn run(
        &self,
        runtime: &MetalRuntime,
        program: &IntegerProgram,
        input: &IntTensor,
        scalars: &[i64],
    ) -> anyhow::Result<IntTensor> {
        let (mark_args, encode_args) = program.bounded_arguments(input, scalars)?;
        let IntTensor::U8(bytes) = input else {
            unreachable!()
        };
        let need_offsets = program.validator().is_some();
        if bytes.is_empty() {
            let result = IntTensor::U32(vec![]);
            program.validate_result(&result, 0, need_offsets.then_some(&[]))?;
            return Ok(result);
        }

        let launch = IntegerProgram::plan(bytes.len())?;
        let capacity = launch.bytes_per_buffer;
        ensure!(
            capacity <= runtime.max_buffer_length(),
            "integer map exceeds Metal buffer limit"
        );
        let mut src = runtime.alloc_buffer(bytes.len())?;
        src.as_bytes_mut().copy_from_slice(bytes);
        let prefix = runtime.alloc_buffer(capacity)?;
        let mark_status = runtime.alloc_buffer(capacity)?;
        let output = runtime.alloc_buffer(capacity)?;
        let encode_status = runtime.alloc_buffer(capacity)?;
        let offsets = runtime.alloc_buffer(capacity)?;

        runtime.dispatch_device_buffers(
            &self.mark,
            &[&src, &prefix, &mark_status],
            &params(&mark_args, launch.len),
            launch.grid,
            launch.block,
            1,
        )?;
        self.prefix.run(runtime, &prefix, bytes.len())?;
        runtime.dispatch_device_buffers(
            &self.scatter_map,
            &[&src, &output, &encode_status, &prefix, &offsets],
            &params(&encode_args, launch.len),
            launch.grid,
            launch.block,
            1,
        )?;

        // Fail in original dispatch order even if both maps fault. Inactive
        // tails are never read or exposed as part of the logical result.
        program.stages()[0].check_deferred_status(mark_status.as_bytes())?;
        let count = u32::from_le_bytes(prefix.as_bytes()[capacity - 4..].try_into().unwrap());
        ensure!(count <= launch.len, "invalid compact count");
        let size = count as usize * 4;
        program.stages()[2].check_deferred_status(&encode_status.as_bytes()[..size])?;
        let result = IntTensor::from_bytes(IntType::U32, &output.as_bytes()[..size])?;
        let positions = need_offsets.then(|| {
            offsets.as_bytes()[..size]
                .as_chunks::<4>()
                .0
                .iter()
                .map(|&v| u32::from_le_bytes(v))
                .collect::<Vec<_>>()
        });
        program.validate_result(&result, bytes.len(), positions.as_deref())?;
        Ok(result)
    }
}
