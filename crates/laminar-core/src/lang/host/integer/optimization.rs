//! The bounded plan keeps a compacted domain on the device until its consumer
//! finishes. The proof uses typed slots, not user-defined kernel names.
use super::{
    Device, IntTensor, IntType, IntegerPrimitive, IntegerProgram, IntegerStage,
    expr::{Expression, Node},
};
use anyhow::{Context as _, ensure};

// Each selected lane writes at inclusive_count - 1. Binary flags make this
// destination unique and bound every intermediate count by the input length.
fn binary(expr: &Expression) -> bool {
    match &expr.node {
        Node::Literal(0 | 1, _) => true,
        Node::Select(_, yes, no) => binary(yes) && binary(no),
        _ => false,
    }
}

impl IntegerProgram {
    /// Can the GPU scan a mask in place and fuse stable scatter with the
    /// following map, without returning an intermediate count to the host?
    #[must_use]
    pub fn bounded_metal_plan(&self) -> bool {
        let [mark, compact, encode] = self.stages() else {
            return false;
        };
        self.input == IntType::U8
            && self.result.slot == 3
            && encode.output_type() == IntType::U32
            && mark.device() == Device::Gpu(0)
            && mark.open.span == compact.open.span
            && mark.open.span == encode.open.span
            && mark.input.slot == 0
            && mark
                .map()
                .is_ok_and(|map| map.iteration.is_none() && binary(&map.expr))
            && compact.primitive() == Some(IntegerPrimitive::Compact)
            && compact.input.slot == 0
            && compact.mask == Some(1)
            && encode.input.slot == 2
            && encode.map().is_ok_and(|map| map.iteration.is_none())
    }

    /// Bind the two scalar argument lists before executing a bounded plan.
    pub fn bounded_arguments(
        &self,
        input: &IntTensor,
        scalars: &[i64],
    ) -> anyhow::Result<(Vec<u32>, Vec<u32>)> {
        ensure!(self.bounded_metal_plan(), "expected a bounded Metal plan");
        let mut args = self.bind(input, scalars)?;
        let encode = args.pop().unwrap();
        Ok((args.swap_remove(0), encode))
    }

    /// Emit a guarded scatter and map. The input is the original source,
    /// followed by the result, status, inclusive prefix and source offsets.
    pub fn emit_bounded_metal(&self) -> anyhow::Result<(String, &'static str)> {
        ensure!(self.bounded_metal_plan(), "expected a bounded Metal plan");
        self.stages[2].emit_metal_variant(true)
    }
}

impl IntegerStage {
    /// Preserve the original stage and logical index in a deferred fault.
    pub fn check_deferred_status(&self, status: &[u8]) -> anyhow::Result<()> {
        Self::check_status_bytes(status)
            .with_context(|| format!("{}: running integer stage {}", self.open.span, self.name()))
    }
}

impl IntegerProgram {
    /// Check two explicit alternatives before opting into whole-entry placement.
    /// Canonical module equality and unique declarations make a kernel or
    /// validator name refer to the same body in both entries. Separately check
    /// how each entry wires those bodies together, ignoring only placement,
    /// source locations and the names of local bindings.
    pub fn check_placement_pair(&self, other: &Self) -> anyhow::Result<[Device; 2]> {
        let device = |p: &Self| -> anyhow::Result<_> {
            let first = p
                .stages
                .first()
                .context("placement requires integer dispatches")?;
            let device = first.device();
            ensure!(
                p.stages.iter().all(|stage| stage.device() == device),
                "each placement candidate must use a single device"
            );
            Ok(device)
        };
        let devices = [device(self)?, device(other)?];
        ensure!(
            matches!(
                devices,
                [Device::Cpu, Device::Gpu(0)] | [Device::Gpu(0), Device::Cpu]
            ),
            "placement requires one CPU plan and one Metal GPU(0) plan"
        );
        ensure!(
            self.to_string() == other.to_string(),
            "placement requires the same integer module"
        );
        ensure!(
            self.input == other.input
                && self.input_binding == other.input_binding
                && self.scalars == other.scalars
                && self.result == other.result
                && self.validator() == other.validator(),
            "placement entries differ in signature, result binding or validator"
        );
        ensure!(
            self.stages.len() == other.stages.len() && self.last_use == other.last_use,
            "placement entries differ in stage count or slot usage"
        );
        for (i, (a, b)) in self.stages.iter().zip(&other.stages).enumerate() {
            ensure!(
                a.primitive() == b.primitive()
                    && a.name() == b.name()
                    && a.input == b.input
                    && a.output_type() == b.output_type()
                    && a.mask == b.mask
                    && a.args == b.args
                    && a.record_offsets == b.record_offsets,
                "placement entries differ in operation or bindings at stage {i}"
            );
        }
        Ok(devices)
    }
}
