//! Keep shared buffers private until the committed command completes.
use super::{MetalBuffer, MetalPipeline, MetalRuntime, c_void};
use anyhow::{bail, ensure};
use std::rc::Rc;

enum Completion<'a> {
    Wait(u32),
    Submit(&'a mut *mut c_void),
}

// The buffer destructor calls into the library held by its allocating
// runtime, even when the last reader uses a different command queue.
pub(crate) struct MetalAllocation {
    pub(crate) buffer: MetalBuffer,
    pub(crate) runtime: Rc<MetalRuntime>,
}

pub(crate) struct Submission {
    command: *mut c_void,
    _inputs: Vec<Rc<MetalAllocation>>,
    output: Rc<MetalAllocation>,
}

impl Submission {
    fn finish(&mut self) -> anyhow::Result<()> {
        let command = std::mem::replace(&mut self.command, std::ptr::null_mut());
        if !command.is_null() {
            // SAFETY: Each committed handle transfers its one retained reference
            // back to ARC exactly once. The context and buffers are still live.
            let runtime = &self.output.runtime;
            let rc = unsafe { (runtime.wait_command_fn)(runtime.ctx, command) };
            if rc != 0 {
                bail!("Metal command failed (rc={rc}): {}", runtime.last_error());
            }
        }
        Ok(())
    }

    pub(crate) fn wait(&mut self) -> anyhow::Result<&Rc<MetalAllocation>> {
        ensure!(!self.command.is_null(), "Metal command already consumed");
        self.finish()?;
        Ok(&self.output)
    }
}

impl Drop for Submission {
    fn drop(&mut self) {
        let _ = self.finish();
    }
}

impl MetalRuntime {
    pub(crate) fn submit_map(
        self: &Rc<Self>,
        pipeline: &MetalPipeline,
        inputs: Vec<Rc<MetalAllocation>>,
        output: MetalBuffer,
        params: &[u8],
        launch: laminar_core::lang::host::Launch,
    ) -> anyhow::Result<Submission> {
        let output = Rc::new(MetalAllocation {
            buffer: output,
            runtime: Rc::clone(self),
        });
        let mut buffers = Vec::with_capacity(inputs.len() + 1);
        for input in &inputs {
            ensure!(
                Rc::ptr_eq(self, &input.runtime)
                    || (self.adapter_id.is_some() && self.adapter_id == input.runtime.adapter_id),
                "input is on a different Metal adapter"
            );
            buffers.push(&input.buffer);
        }
        buffers.push(&output.buffer);
        let mut command = std::ptr::null_mut();
        self.encode_device_buffers(
            pipeline,
            &buffers,
            params,
            launch.grid,
            launch.block,
            Completion::Submit(&mut command),
        )?;
        ensure!(
            !command.is_null(),
            "Metal did not return a committed command"
        );
        Ok(Submission {
            command,
            _inputs: inputs,
            output,
        })
    }

    /// Dispatches `pipeline` over persistent unified-memory [`MetalBuffer`]s for `iters`
    /// back-to-back iterations inside one `MTLCommandBuffer`, returning hardware GPU elapsed time
    /// in seconds (`GPUEndTime - GPUStartTime`).
    pub fn dispatch_device_buffers(
        &self,
        pipeline: &MetalPipeline,
        buffers: &[&MetalBuffer],
        params_bytes: &[u8],
        grid: [u32; 3],
        threadgroup: [u32; 3],
        iters: u32,
    ) -> anyhow::Result<f64> {
        self.encode_device_buffers(
            pipeline,
            buffers,
            params_bytes,
            grid,
            threadgroup,
            Completion::Wait(iters),
        )
    }

    fn encode_device_buffers(
        &self,
        pipeline: &MetalPipeline,
        buffers: &[&MetalBuffer],
        params_bytes: &[u8],
        grid: [u32; 3],
        threadgroup: [u32; 3],
        mode: Completion<'_>,
    ) -> anyhow::Result<f64> {
        let (iters, pending) = match mode {
            Completion::Wait(iters) => (iters.max(1), std::ptr::null_mut()),
            Completion::Submit(slot) => (1, std::ptr::from_mut(slot)),
        };
        let raw_bufs: Vec<*mut c_void> = buffers.iter().map(|b| b.raw).collect();
        let params_ptr = if params_bytes.is_empty() {
            std::ptr::null()
        } else {
            params_bytes.as_ptr().cast::<c_void>()
        };
        let mut gpu_secs = 0.0f64;
        // SAFETY: All `MetalBuffer` handles and `pipeline` are live for the duration of the call.
        let rc = unsafe {
            (self.dispatch_device_fn)(
                self.ctx,
                pipeline.raw,
                u32::try_from(raw_bufs.len())?,
                raw_bufs.as_ptr(),
                params_ptr,
                params_bytes.len() as u64,
                grid[0],
                grid[1],
                grid[2],
                threadgroup[0],
                threadgroup[1],
                threadgroup[2],
                iters,
                &raw mut gpu_secs,
                pending,
            )
        };
        if rc != 0 {
            bail!(
                "Metal device-buffer dispatch failed (rc={rc}): {}",
                self.last_error()
            );
        }
        Ok(gpu_secs)
    }
}
