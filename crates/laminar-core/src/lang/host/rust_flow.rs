//! Translate checked host control flow to native Rust blocks. Tensor, scalar,
//! and counter locals use disjoint slot-based names, never source identifiers.

use std::{collections::BTreeSet, fmt::Write as _};

use anyhow::{bail, ensure};

use super::{cpu_name, emit_stage, reserve, results, scalar, tensor};
use crate::lang::host::{
    Bound, Cmp, CpuOp, Device, Flow, HostProgram, Op, Operand, OutputShape, Test,
};

pub(super) fn emit(source: &mut String, program: &HostProgram, flow: &Flow) -> anyhow::Result<()> {
    if flow.job_sites > 0 {
        source.push_str("    let mut _pool = _workers::JobPool::<()>::default();\n    let mut _jobs = _workers::Jobs::<Vec<f32>>::default();\n    let _result: Result<_, String> = (|| {\n");
    }
    Emitter {
        source,
        program,
        dynamic_result: flow.dynamic_result,
        mutable: BTreeSet::new(),
    }
    .block(
        &flow.ops,
        if flow.job_sites > 0 {
            "        "
        } else {
            "    "
        },
    )?;
    if flow.job_sites > 0 {
        source.push_str("    })();\n    _result.map_err(|err| err + &_jobs.drain())\n");
    }
    Ok(())
}

struct Emitter<'a> {
    source: &'a mut String,
    program: &'a HostProgram,
    dynamic_result: bool,
    mutable: BTreeSet<usize>,
}

impl Emitter<'_> {
    fn count(&self, slot: usize) -> String {
        if slot < self.program.counts().len() {
            format!("counts[{slot}]")
        } else {
            format!("_c{slot}")
        }
    }

    fn bound(&self, bound: Bound) -> String {
        match bound {
            Bound::Count(slot) => self.count(slot),
            Bound::Axis(i) => format!("_axes[{i}]"),
            Bound::Literal(n) => format!("{n}_u32"),
            // Entry planning has already checked the conversion.
            Bound::Length => "len as u32".to_owned(),
            Bound::TensorLength(i) => format!("{}.len() as u32", self.tensor(i)),
        }
    }

    fn tensor(&self, slot: usize) -> String {
        tensor(slot, self.program.inputs().len())
    }

    fn check_extent(&mut self, end: Bound, expected: &str, indent: &str) -> anyhow::Result<()> {
        let end = self.bound(end);
        writeln!(
            self.source,
            "{indent}require_length({end} as usize, {expected})?;"
        )?;
        Ok(())
    }

    fn condition(&self, test: &Test) -> anyhow::Result<String> {
        let left = match &test.left {
            Operand::Scalar(slot) => {
                format!("f64::from({})", scalar(*slot, self.program.scalars().len()))
            }
            Operand::Count(slot) => format!("f64::from({})", self.count(*slot)),
            Operand::Axis(i) => format!("f64::from(_axes[{i}])"),
            Operand::Length => "(len as f64)".to_owned(),
            Operand::TensorLength(slot) => format!("({}.len() as f64)", self.tensor(*slot)),
            Operand::Threads(site) => format!("f64::from({}.threads())", cpu_name(*site)),
            Operand::Affinity => return Ok("_workers::Cpu::info()?.supports_affinity".into()),
            Operand::CoreTopology => return Ok("_workers::Cpu::info()?.has_core_topology".into()),
            Operand::Classes(Some(name)) => format!("(_workers::Cpu::info()?.class({name:?}).count() as f64)"),
            Operand::Classes(None) => "(_workers::Cpu::info()?.classes.len() as f64)".into(),
            Operand::Parallelism => {
                "(std::thread::available_parallelism().map_err(|err| err.to_string())?.get() as f64)".to_owned()
            }
            Operand::Adapters(_) | Operand::MaxBuffer(_) => {
                bail!("standalone CPU Rust cannot query a GPU")
            }
        };
        let op = match test.op {
            Cmp::Eq => "==",
            Cmp::Ne => "!=",
            Cmp::Lt => "<",
            Cmp::Le => "<=",
            Cmp::Gt => ">",
            Cmp::Ge => ">=",
        };
        ensure!(test.right.is_finite(), "non-finite comparison literal");
        Ok(format!("{left} {op} {:?}_f64", test.right))
    }

    fn copy(&mut self, from: usize, target: &str, indent: &str) -> anyhow::Result<()> {
        let input = self.tensor(from);
        reserve(self.source, target, &format!("{input}.len()"), indent)?;
        writeln!(
            self.source,
            "{indent}{target}.extend_from_slice(&{input}[..]);"
        )?;
        Ok(())
    }

    fn slice(
        &mut self,
        from: usize,
        to: usize,
        start: Bound,
        end: Bound,
        span: crate::lang::Span,
        indent: &str,
    ) -> anyhow::Result<()> {
        let input = self.tensor(from);
        let start = self.bound(start);
        let end = self.bound(end);
        writeln!(
            self.source,
            r#"{indent}let _range = checked_range({input}.len(), {start}, {end}).map_err(|err| format!("{span}: {{err}}"))?;"#
        )?;
        writeln!(self.source, "{indent}let _t{to} = &{input}[_range];")?;
        Ok(())
    }

    fn submit(&mut self, stage: usize, indent: &str) -> anyhow::Result<()> {
        let mut ir = self.program.stages()[stage].clone();
        let owner = ir.open.span;
        let cpu = cpu_name(owner);
        let input = self.tensor(ir.inputs[0]);
        let captures = ir
            .captures
            .iter()
            .map(|&i| scalar(i, self.program.scalars().len()))
            .collect::<Vec<_>>();
        writeln!(self.source, "{indent}let _n = {input}.len();")?;
        writeln!(self.source, "{indent}plan_for(_n, None)?;")?;
        self.copy(ir.inputs[0], "_owned", indent)?;
        if !captures.is_empty() {
            writeln!(
                self.source,
                "{indent}let _captures = [{}];",
                captures.join(", ")
            )?;
        }
        writeln!(
            self.source,
            "{indent}_jobs.submit(&mut _pool, {stage}, ({}, {}), &{cpu}, _n, move |_cpu, _| {{",
            owner.line, owner.col
        )?;
        writeln!(
            self.source,
            "{indent}    let inputs = [_owned.as_slice()]; let _ = inputs;"
        )?;
        if !captures.is_empty() {
            writeln!(
                self.source,
                "{indent}    let scalars = _captures; let _ = scalars;"
            )?;
        }
        // Remap host slots to the closure's compact, owned argument list.
        ir.inputs[0] = 0;
        ir.captures = (0..captures.len()).collect();
        emit_stage(
            self.source,
            (1, captures.len()),
            &ir,
            "_cpu",
            "_out",
            "_n",
            &format!("{indent}    "),
        )?;
        writeln!(self.source, "{indent}    Ok(_out)\n{indent}}})?;")?;
        Ok(())
    }

    fn wait_for(&mut self, stage: usize, indent: &str) -> anyhow::Result<()> {
        if self.program.flow().is_some_and(|flow| flow.job_sites > 0) {
            let owner = self.program.stages()[stage].open.span;
            writeln!(
                self.source,
                "{indent}_jobs.wait_for(({}, {}));",
                owner.line, owner.col
            )?;
        }
        Ok(())
    }

    fn dispatch(
        &mut self,
        stage: usize,
        to: usize,
        expected: Option<usize>,
        indent: &str,
    ) -> anyhow::Result<()> {
        let ir = &self.program.stages()[stage];
        if ir.is_matmul() {
            for (operand, &slot) in ir.inputs.iter().enumerate() {
                let input = self.tensor(slot);
                writeln!(
                    self.source,
                    "{indent}require_length({input}.len(), inputs[{operand}].len())?;"
                )?;
            }
            let Some(tile) = ir.tile() else {
                bail!("expected a tiled matrix product");
            };
            writeln!(
                self.source,
                "{indent}let _n = plan_matmul_for(_axes.map(|v| v as usize), {tile:?})?.len as usize;"
            )?;
        } else {
            let input = self.tensor(ir.inputs[0]);
            writeln!(self.source, "{indent}let _n = {input}.len();")?;
            for &other in &ir.inputs[1..] {
                let other = self.tensor(other);
                writeln!(self.source, "{indent}require_length({other}.len(), _n)?;")?;
            }
            if let Some(tile) = ir.tile() {
                writeln!(
                    self.source,
                    "{indent}plan_matrix_for([_axes[0] as usize, _axes[1] as usize], Some({tile:?}))?;"
                )?;
            } else {
                writeln!(
                    self.source,
                    "{indent}plan_for(_n, {:?})?;",
                    ir.block_threads()
                )?;
            }
        }
        if let Some(slot) = expected {
            let target = self.tensor(slot);
            writeln!(self.source, "{indent}require_length(_n, {target}.len())?;")?;
        }
        if self.mutable.contains(&to) {
            // Read the previous iteration until the new result is complete.
            emit_stage(
                self.source,
                (self.program.inputs().len(), self.program.scalars().len()),
                ir,
                &cpu_name(ir.open.span),
                "_next",
                "_n",
                indent,
            )?;
            writeln!(self.source, "{indent}_t{to} = _next;")?;
        } else {
            emit_stage(
                self.source,
                (self.program.inputs().len(), self.program.scalars().len()),
                ir,
                &cpu_name(ir.open.span),
                &format!("_t{to}"),
                "_n",
                indent,
            )?;
        }
        Ok(())
    }

    fn finish(&mut self, slots: &[usize], indent: &str) -> anyhow::Result<()> {
        ensure!(
            slots.len() == self.program.outputs().len(),
            "invalid return arity"
        );
        let mut results = Vec::new();
        for (i, (&slot, shape)) in slots.iter().zip(self.program.outputs()).enumerate() {
            let name = self.tensor(slot);
            if !self.dynamic_result {
                let length = match shape {
                    OutputShape::Full | OutputShape::Transposed => "len",
                    OutputShape::Rows => "_axes[0] as usize",
                    OutputShape::Left => "inputs[0].len()",
                    OutputShape::Right => "inputs[1].len()",
                };
                writeln!(
                    self.source,
                    "{indent}require_length({name}.len(), {length})?;"
                )?;
            }
            if slot < self.program.inputs().len() {
                let owned = format!("_result{i}");
                self.copy(slot, &owned, indent)?;
                results.push(owned);
            } else {
                results.push(name);
            }
        }
        let value = match results.as_slice() {
            [one] => one.clone(),
            [a, b] => format!("({a}, {b})"),
            _ => bail!("unsupported return arity"),
        };
        writeln!(self.source, "{indent}return Ok({value});")?;
        Ok(())
    }

    fn cpu_op(&mut self, op: &CpuOp, indent: &str) -> anyhow::Result<()> {
        match op {
            CpuOp::WithThreads { to, count } => {
                writeln!(
                    self.source,
                    "{indent}let {} = _workers::Cpu::with_threads({})?;",
                    cpu_name(*to),
                    self.bound(*count)
                )?;
            }
            CpuOp::Split {
                from,
                left,
                right,
                count,
            } => {
                writeln!(
                    self.source,
                    "{indent}let ({}, {}) = {}.split_at({})?;",
                    cpu_name(*left),
                    cpu_name(*right),
                    cpu_name(*from),
                    self.bound(*count)
                )?;
            }
            CpuOp::Combine { left, right, to } => {
                writeln!(
                    self.source,
                    "{indent}let {} = _workers::Cpu::combine({}, {})?;",
                    cpu_name(*to),
                    cpu_name(*left),
                    cpu_name(*right)
                )?;
            }
        }
        Ok(())
    }

    fn read(
        &mut self,
        from: usize,
        to: usize,
        span: crate::lang::Span,
        indent: &str,
    ) -> anyhow::Result<()> {
        let input = self.tensor(from);
        writeln!(self.source, "{indent}if {input}.len() != 1 {{")?;
        writeln!(
            self.source,
            r#"{indent}    return Err(format!("{span}: read_one requires exactly one element, got {{}}", {input}.len()));"#
        )?;
        writeln!(self.source, "{indent}}}")?;
        writeln!(self.source, "{indent}let _s{to} = {input}[0];")?;
        Ok(())
    }

    fn block(&mut self, ops: &[Op], indent: &str) -> anyhow::Result<()> {
        for op in ops {
            match op {
                Op::Open { device, list: None } if device.device == Device::Cpu => {
                    writeln!(
                        self.source,
                        "{indent}let {} = _workers::Cpu::new()?;",
                        cpu_name(device.span)
                    )?;
                }
                Op::Release { .. }
                | Op::Upload { .. }
                | Op::Download { .. }
                | Op::Queue { .. }
                | Op::Open { .. } => {
                    bail!("standalone CPU Rust cannot open a GPU")
                }
                Op::Cpu(op) => self.cpu_op(op, indent)?,
                Op::Submit { stage } => self.submit(*stage, indent)?,
                Op::Join { stage, to, span } => {
                    writeln!(
                        self.source,
                        r#"{indent}let _t{to} = _jobs.join({stage}).map_err(|err| format!("{span}: joining CPU job: {{err}}"))?;"#
                    )?;
                }
                Op::Discover { .. } => bail!("standalone CPU Rust cannot discover GPUs"),
                Op::Slice {
                    from,
                    to,
                    start,
                    end,
                    span,
                } => self.slice(*from, *to, *start, *end, *span, indent)?,
                Op::CheckLength { first, other } => {
                    let first = self.tensor(*first);
                    let other = self.tensor(*other);
                    writeln!(
                        self.source,
                        "{indent}require_length({other}.len(), {first}.len())?;"
                    )?;
                }
                Op::Read { from, to, span } => self.read(*from, *to, *span, indent)?,
                Op::Zeros { to } => {
                    self.mutable.insert(*to);
                    reserve(self.source, &format!("_t{to}"), "len", indent)?;
                    writeln!(self.source, "{indent}_t{to}.resize(len, 0.0_f32);")?;
                }
                Op::CheckExtent { end } => self.check_extent(*end, "len", indent)?,
                Op::CheckAxis { axis, end } => {
                    self.check_extent(*end, &format!("_axes[{axis}] as usize"), indent)?;
                }
                Op::Copy { from, to } => {
                    self.mutable.insert(*to);
                    self.copy(*from, &format!("_t{to}"), indent)?;
                }
                Op::Dispatch {
                    stage,
                    to,
                    expected,
                } => {
                    self.wait_for(*stage, indent)?;
                    self.dispatch(*stage, *to, *expected, indent)?;
                }
                Op::DispatchMany { stage, targets } => {
                    self.wait_for(*stage, indent)?;
                    results::emit(
                        self.source,
                        self.program,
                        &self.program.stages()[*stage],
                        targets,
                        indent,
                    )?;
                }
                Op::Return(slot) => self.finish(&[*slot], indent)?,
                Op::ReturnMany(slots) => self.finish(slots, indent)?,
                Op::If { test, yes, no } => {
                    let condition = self.condition(test)?;
                    writeln!(self.source, "{indent}if {condition} {{")?;
                    let child = format!("{indent}    ");
                    self.block(yes, &child)?;
                    if !no.is_empty() {
                        writeln!(self.source, "{indent}}} else {{")?;
                        self.block(no, &child)?;
                    }
                    writeln!(self.source, "{indent}}}")?;
                }
                Op::For { counter, end, body } => {
                    let end = self.bound(*end);
                    writeln!(self.source, "{indent}for _c{counter} in 0..{end} {{")?;
                    self.block(body, &format!("{indent}    "))?;
                    writeln!(self.source, "{indent}}}")?;
                }
            }
        }
        Ok(())
    }
}
