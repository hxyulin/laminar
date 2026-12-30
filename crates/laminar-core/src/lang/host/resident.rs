//! Device storage stays opaque to the host interpreter. Only metadata travels
//! through shape checks. Empty values never reach an allocator or a queue.
use std::{any::Any, rc::Rc};

use anyhow::ensure;

use super::{FlowBackend, OpenDevice, State, Tensor, require_length};

/// An immutable f32 allocation and its logical element count. The backend
/// owns the payload and any leases needed to keep it alive across queues.
#[derive(Clone, Debug)]
pub struct GpuTensor {
    pub(super) len: usize,
    /// Backend-specific storage shared by read-only consumers.
    pub storage: Rc<dyn Any>,
}

impl GpuTensor {
    /// Wrap a completed allocation without reading its contents.
    #[must_use]
    pub fn new(len: usize, storage: Rc<dyn Any>) -> Self {
        Self { len, storage }
    }

    fn empty() -> Self {
        Self::new(0, Rc::new(()))
    }
}

/// Wait for completion without materializing host data.
pub type ResidentCompletion = Box<dyn FnOnce() -> anyhow::Result<GpuTensor>>;

impl<B: FlowBackend> State<'_, B> {
    pub(super) fn upload(
        &mut self,
        device: OpenDevice,
        from: usize,
        to: usize,
    ) -> anyhow::Result<()> {
        let input = self.tensors[from].data(&self.tensors);
        let tensor = if input.is_empty() {
            GpuTensor::empty()
        } else {
            ensure!(
                size_of_val(input) <= self.backend.max_buffer_length(device)?,
                "upload exceeds the GPU buffer limit"
            );
            self.backend.upload(device, input)?
        };
        require_length(tensor.len, input.len()).map_err(anyhow::Error::msg)?;
        self.tensors[to] = Tensor::Resident(tensor);
        Ok(())
    }

    pub(super) fn download(
        &mut self,
        device: OpenDevice,
        from: usize,
        to: usize,
    ) -> anyhow::Result<()> {
        let Tensor::Resident(input) = &self.tensors[from] else {
            anyhow::bail!("download requires a GPU tensor")
        };
        let output = if input.len == 0 {
            Vec::new()
        } else {
            self.backend.download(device, input)?
        };
        require_length(output.len(), input.len).map_err(anyhow::Error::msg)?;
        self.tensors[to] = output.into();
        Ok(())
    }

    pub(super) fn resident_job(&mut self, stage: usize) -> anyhow::Result<ResidentCompletion> {
        let ir = &self.stages[stage];
        let len = self.tensors[ir.inputs[0]].len();
        let mut inputs = Vec::with_capacity(ir.inputs.len());
        for &i in &ir.inputs {
            let Tensor::Resident(input) = &self.tensors[i] else {
                anyhow::bail!("expected a GPU tensor")
            };
            require_length(input.len, len).map_err(anyhow::Error::msg)?;
            inputs.push(input);
        }
        let launch = ir.plan_for(len)?;
        if len == 0 {
            return Ok(Box::new(|| Ok(GpuTensor::empty())));
        }
        let captures: Vec<_> = ir.captures.iter().map(|&i| self.scalars[i]).collect();
        let wait = self
            .backend
            .submit_resident(stage, ir, launch, &inputs, &captures)?;
        Ok(Box::new(move || {
            let output = wait()?;
            require_length(output.len, len).map_err(anyhow::Error::msg)?;
            Ok(output)
        }))
    }
}
