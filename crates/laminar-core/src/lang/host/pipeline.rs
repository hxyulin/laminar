//! Bind entry arguments and completed tensors to synchronous map and zip stages.

use anyhow::ensure;

use super::{
    HostIr, HostProgram, Launch, MatrixRef, launch::validate_inputs, plan_matrix, validate_matrices,
};

/// A prepared implementation of one checked map or zip.
pub trait Stage {
    /// Check any additional device limits before the first dispatch.
    fn validate(&self, _launch: Launch) -> anyhow::Result<()> {
        Ok(())
    }

    /// Run with the stage's operands and captures in kernel ABI order.
    /// Return a fresh tensor of the same length after completion.
    fn execute(
        &self,
        launch: Launch,
        inputs: &[&[f32]],
        captures: &[f32],
    ) -> anyhow::Result<Vec<f32>>;
}

/// Each stage owns one intermediate until its last synchronous consumer returns.
/// A stage with no consumer can drop its output immediately unless it is the tail.
pub(super) fn last_uses(program: &HostProgram) -> Vec<usize> {
    let mut uses: Vec<_> = (0..program.stages().len()).collect();
    for (index, ir) in program.stages().iter().enumerate() {
        for slot in &ir.inputs {
            if let Some(producer) = slot.checked_sub(program.inputs().len()) {
                uses[producer] = index;
            }
        }
    }
    uses
}

struct BoundStage<B> {
    backend: B,
    inputs: Vec<usize>,
    captures: Vec<usize>,
    last_use: usize,
}

/// A compiled host entry. Tensor slots start with the caller's inputs and
/// continue with the result of each stage in program order.
pub struct Pipeline<B> {
    matrix: bool,
    inputs: usize,
    scalars: usize,
    stages: Vec<BoundStage<B>>,
}

impl<B: Stage> Pipeline<B> {
    /// Prepare each stage once, retaining bindings but no runtime values.
    pub fn compile_with(
        program: &HostProgram,
        mut compile: impl FnMut(&HostIr) -> anyhow::Result<B>,
    ) -> anyhow::Result<Self> {
        ensure!(
            program.integer().is_none(),
            "integer tensors require the typed integer execution API"
        );
        ensure!(
            program.flow().is_none(),
            "dynamic host entries require structured execution"
        );
        let inputs = program.inputs().len();
        let scalars = program.scalars().len();
        let mut stages = Vec::with_capacity(program.stages().len());
        for (ir, last_use) in program.stages().iter().zip(last_uses(program)) {
            stages.push(BoundStage {
                backend: compile(ir)?,
                inputs: ir.inputs.clone(),
                captures: ir.captures.clone(),
                last_use,
            });
        }
        Ok(Self {
            matrix: program.is_matrix(),
            inputs,
            scalars,
            stages,
        })
    }

    /// Look up a prepared stage in source order.
    #[must_use]
    pub fn stage(&self, index: usize) -> Option<&B> {
        self.stages.get(index).map(|stage| &stage.backend)
    }

    /// The stage that produces the entry's returned tensor.
    #[must_use]
    pub fn last_stage(&self) -> &B {
        &self
            .stages
            .last()
            .expect("checked entries return a tensor")
            .backend
    }

    /// All stages share one shape. Check every device before allocating tensors.
    pub fn plan(&self, len: usize) -> anyhow::Result<Launch> {
        ensure!(!self.matrix, "matrix entry requires both dimensions");
        self.validate(HostIr::plan(len)?)
    }

    /// Validate shape and all selected devices without allocating tensors.
    pub fn plan_matrix(&self, shape: [usize; 2]) -> anyhow::Result<Launch> {
        ensure!(self.matrix, "expected a matrix entry");
        self.validate(plan_matrix(shape).map_err(anyhow::Error::msg)?)
    }

    fn validate(&self, launch: Launch) -> anyhow::Result<Launch> {
        for stage in &self.stages {
            stage.backend.validate(launch)?;
        }
        Ok(launch)
    }

    /// Convenience entry for programs taking a single tensor and no scalars.
    pub fn run(&self, input: &[f32]) -> anyhow::Result<Vec<f32>> {
        self.run_with(&[input], &[])
    }

    /// Bind tensors and scalars in declaration order, then run synchronously.
    pub fn run_with(&self, inputs: &[&[f32]], scalars: &[f32]) -> anyhow::Result<Vec<f32>> {
        ensure!(
            !self.matrix,
            "matrix entry requires explicit shapes via run_matrices"
        );
        self.execute(inputs, scalars, &[])
    }

    /// Validate all matrix arguments before staging any flat buffers.
    pub fn run_matrices(
        &self,
        matrices: &[MatrixRef<'_>],
        scalars: &[f32],
        counts: &[u32],
    ) -> anyhow::Result<Vec<f32>> {
        ensure!(self.matrix, "expected a matrix entry");
        validate_matrices(matrices, self.inputs).map_err(anyhow::Error::msg)?;
        let inputs: Vec<_> = matrices.iter().map(|m| m.data).collect();
        self.execute(&inputs, scalars, counts)
    }

    fn execute(
        &self,
        inputs: &[&[f32]],
        scalars: &[f32],
        counts: &[u32],
    ) -> anyhow::Result<Vec<f32>> {
        let len = validate_inputs(inputs, scalars, self.inputs, self.scalars)
            .map_err(anyhow::Error::msg)?;
        ensure!(
            counts.is_empty(),
            "expected 0 u32 arguments, got {}",
            counts.len()
        );
        let launch = self.validate(HostIr::plan(len)?)?;
        if len == 0 {
            return Ok(Vec::new());
        }

        let mut results: Vec<Vec<f32>> = Vec::with_capacity(self.stages.len());
        for (i, stage) in self.stages.iter().enumerate() {
            let args: Vec<_> = stage
                .inputs
                .iter()
                .map(|&slot| {
                    if slot < self.inputs {
                        inputs[slot]
                    } else {
                        results[slot - self.inputs].as_slice()
                    }
                })
                .collect();
            let captures: Vec<_> = stage.captures.iter().map(|&slot| scalars[slot]).collect();
            let output = stage.backend.execute(launch, &args, &captures)?;
            ensure!(
                output.len() == len,
                "stage {i} returned the wrong tensor length"
            );
            if i + 1 == self.stages.len() {
                return Ok(output);
            }
            // The synchronous call has completed, so dead intermediates can be
            // released now even if a later stage uses an earlier result.
            for slot in &stage.inputs {
                if let Some(index) = slot.checked_sub(self.inputs)
                    && self.stages[index].last_use == i
                {
                    results[index] = Vec::new();
                }
            }
            results.push(if stage.last_use == i {
                Vec::new()
            } else {
                output
            });
        }
        unreachable!("checked entries return a tensor")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct RejectLast(bool);

    impl Stage for RejectLast {
        fn validate(&self, _: Launch) -> anyhow::Result<()> {
            ensure!(!self.0, "last launch rejected");
            Ok(())
        }

        fn execute(&self, _: Launch, _: &[&[f32]], _: &[f32]) -> anyhow::Result<Vec<f32>> {
            panic!("dispatch before preflight completed")
        }
    }

    #[test]
    fn all_launches_are_validated_before_any_dispatch() -> anyhow::Result<()> {
        let source = include_str!("../../../../../examples/host/enhance.lam");
        let program = HostProgram::parse(source, "main")?;
        let pipeline = Pipeline::compile_with(&program, |ir| Ok(RejectLast(ir.output.is_none())))?;
        for input in [&[1.0][..], &[]] {
            let err = pipeline.run_with(&[input], &[1.0]).unwrap_err();
            assert_eq!(err.to_string(), "last launch rejected");
        }
        Ok(())
    }

    #[test]
    fn direct_stage_invocation_checks_launch_and_arguments() -> anyhow::Result<()> {
        let source = include_str!("../../../../../examples/host/zip.lam");
        let pipeline = HostProgram::parse(source, "main")?.compile()?;
        let stage = pipeline.last_stage();
        let launch = pipeline.plan(1)?;
        let x = &[2.][..];
        let y = &[3.][..];
        assert!(stage.execute(launch, &[x], &[1.]).is_err());
        assert!(stage.execute(launch, &[x, &[]], &[1.]).is_err());
        assert!(stage.execute(launch, &[x, y], &[]).is_err());
        let forged = Launch {
            grid: [0, 0, 0],
            ..launch
        };
        assert!(stage.execute(forged, &[x, y], &[1.]).is_err());
        assert_eq!(stage.execute(launch, &[x, y], &[2.])?, [7.]);
        Ok(())
    }

    #[test]
    fn shared_intermediate_lives_through_its_final_consumer() -> anyhow::Result<()> {
        let source = "fn main(x: f32[N]) -> Result<f32[N]> {
            let d = Cpu::new()?;
            let a = d.map(&x, |v| v + v)?;
            let b = d.map(&a, |v| v * v)?;
            d.zip(&a, &b, |u, v| u + v)
        }";
        let program = HostProgram::parse(source, "main")?;
        assert_eq!(last_uses(&program), [2, 2, 2]);
        assert_eq!(program.compile()?.run(&[1., 2.])?, [6., 20.]);
        Ok(())
    }
}
