//! Track GPU ownership separately from tensor shape. Only explicit transfers
//! change placement, and queues inherit their parent's allocation domain.
use super::{Binding, Builder, Device, HostIr, Name, Op, OpenDevice, ParseError, Scope, Span};

impl Scope {
    fn owner(&self, gpu: OpenDevice) -> Span {
        self.queues.get(&gpu.span).copied().unwrap_or(gpu.span)
    }

    fn transfer_device(&self, name: &Name) -> Result<OpenDevice, ParseError> {
        match self.get(name)? {
            Binding::Device(gpu) | Binding::Queue(gpu) if matches!(gpu.device, Device::Gpu(_)) => {
                Ok(gpu)
            }
            _ => Err(ParseError::new(
                name.span,
                "transfer requires a GPU or GPU queue",
            )),
        }
    }

    pub(super) fn check_placement(
        &self,
        inputs: &[usize],
        open: OpenDevice,
        site: Span,
        graph: bool,
    ) -> Result<(), ParseError> {
        let owner = self.resident.get(&inputs[0]);
        if inputs
            .iter()
            .any(|i| self.resident.contains_key(i) != owner.is_some())
        {
            return Err(ParseError::new(
                site,
                "cannot mix host and GPU tensors, use upload or download",
            ));
        }
        if owner.is_some() {
            if graph {
                return Err(ParseError::new(
                    site,
                    "download GPU tensors before running a graph",
                ));
            }
            if !matches!(open.device, Device::Gpu(_)) {
                return Err(ParseError::new(
                    site,
                    "download GPU tensors before CPU execution",
                ));
            }
            if inputs.iter().any(|i| self.resident[i] != self.owner(open)) {
                return Err(ParseError::new(
                    site,
                    "GPU tensor belongs to another GPU binding",
                ));
            }
        }
        Ok(())
    }

    pub(super) fn propagate(
        &mut self,
        ir: &HostIr,
        to: usize,
        host_result: bool,
    ) -> Result<(), ParseError> {
        if let Some(&owner) = self.resident.get(&ir.inputs[0]) {
            if ir.is_rows() || ir.outputs().len() != 1 {
                return Err(ParseError::new(
                    ir.dispatch.span,
                    "GPU tensors require a single-output pointwise kernel",
                ));
            }
            if host_result {
                return Err(ParseError::new(
                    ir.dispatch.span,
                    "download the GPU tensor before returning or assigning it",
                ));
            }
            self.resident.insert(to, owner);
        }
        Ok(())
    }
}

impl Builder<'_> {
    pub(super) fn upload(
        &mut self,
        scope: &mut Scope,
        gpu: &Name,
        input: &Name,
        out: &Name,
        ops: &mut Vec<Op>,
    ) -> Result<(), ParseError> {
        let device = scope.transfer_device(gpu)?;
        let from = scope.tensor(input)?;
        let to = self.fresh_tensor(scope, Some(out), scope.shape(from))?;
        scope.resident.insert(to, scope.owner(device));
        self.flow.upload_sites += 1;
        ops.push(Op::Upload {
            device,
            from,
            to,
            span: gpu.span,
        });
        Ok(())
    }

    pub(super) fn download(
        &mut self,
        scope: &mut Scope,
        gpu: &Name,
        input: &Name,
        out: Option<&Name>,
        ops: &mut Vec<Op>,
    ) -> Result<(), ParseError> {
        let device = scope.transfer_device(gpu)?;
        let Binding::Tensor(from) = scope.get(input)? else {
            return Err(ParseError::new(
                input.span,
                "download requires a GPU tensor",
            ));
        };
        let Some(&owner) = scope.resident.get(&from) else {
            return Err(ParseError::new(
                input.span,
                "download requires a GPU tensor",
            ));
        };
        if scope.owner(device) != owner {
            return Err(ParseError::new(
                gpu.span,
                "GPU tensor belongs to another GPU binding",
            ));
        }
        let to = self.fresh_tensor(scope, out, scope.shape(from))?;
        self.flow.download_sites += 1;
        ops.push(Op::Download {
            device,
            from,
            to,
            span: gpu.span,
        });
        if out.is_none() {
            ops.push(self.return_op(scope, vec![to], gpu.span)?);
        }
        Ok(())
    }
}

// A child block cannot release its parent's tensors. Treat control flow and
// statements with length operands conservatively as uses of all earlier
// locals. Straight-line chains then need only their live inputs and output.
pub(super) fn release_locals(ops: &mut Vec<Op>, stages: &[HostIr], scope: &Scope, first: usize) {
    let mut pending: std::collections::BTreeSet<_> = scope
        .resident
        .range(first..)
        .map(|(&slot, _)| slot)
        .collect();
    if pending.is_empty() {
        return;
    }
    let mut reversed = Vec::with_capacity(ops.len() + pending.len());
    for op in ops.drain(..).rev() {
        let mut release = |slot| {
            if pending.remove(&slot) {
                reversed.push(Op::Release { slot });
            }
        };
        match &op {
            Op::Dispatch { stage, to, .. } => {
                release(*to);
                for &input in &stages[*stage].inputs {
                    release(input);
                }
            }
            Op::Submit { stage } => {
                for &input in &stages[*stage].inputs {
                    release(input);
                }
            }
            Op::Download { from, .. } => release(*from),
            Op::Upload { to, .. } | Op::Join { to, .. } => release(*to),
            Op::If { .. }
            | Op::For { .. }
            | Op::CheckExtent { .. }
            | Op::CheckAxis { .. }
            | Op::Slice { .. }
            | Op::Cpu(_) => {
                reversed.extend(
                    std::mem::take(&mut pending)
                        .into_iter()
                        .map(|slot| Op::Release { slot }),
                );
            }
            _ => {}
        }
        reversed.push(op);
    }
    reversed.reverse();
    *ops = reversed;
}
