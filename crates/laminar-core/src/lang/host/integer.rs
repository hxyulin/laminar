//! Integer value kernels use typed vectors, exact literals and a checked
//! pointwise ABI. The f32 pipeline cannot carry these values losslessly.
use anyhow::{Context as _, ensure};
use std::{collections::BTreeMap, fmt, sync::Arc};

use super::{
    Device, Flow, HostProgram, Launch, OpenDevice, OutputShape, TensorInput,
    function::{self, Name, Stmt},
    launch, value,
};
use crate::lang::{
    ParseError, Span,
    cursor::TokenCursor,
    lexer::{Token, TokenKind as K},
};

mod diagnostic;
pub use diagnostic::IntegerDiagnostic;
mod expr;
mod lower;
mod optimization;
pub use lower::IntegerCpuMap;
mod rust;
mod scan {
    use super::super::Cpu;
    include!("integer/scan.rs");
}
mod tensor;
mod validation;
use expr::Expression;
pub use tensor::{IntTensor, IntType};
use validation::Validator;

#[derive(Debug)]
struct Signature {
    name: Name,
    input: Name,
    ty: IntType,
    shape: value::Dimensions,
    scalars: Vec<(String, IntType)>,
    output: IntType,
    dynamic: bool,
}

impl Signature {
    fn sequential_signature(&self) -> bool {
        self.ty == IntType::U8
            && self.output == IntType::U32
            && self.dynamic
            && self.scalars.is_empty()
    }

    fn tensor_input(&self) -> TensorInput {
        TensorInput {
            element: self.ty.scalar(),
            name: self.input.text.clone(),
            span: self.input.span,
            length: self.shape.first.0,
            length_span: self.shape.first.1,
            columns: None,
        }
    }

    fn scope<'a>(&'a self, index: &'a str) -> expr::Scope<'a> {
        expr::Scope {
            vector: Some((&self.input.text, index, self.ty)),
            scalars: &self.scalars,
        }
    }

    fn parse(cur: &mut TokenCursor<'_>, host: bool) -> Result<Self, ParseError> {
        cur.bump();
        let name = Name::parse(cur, "declaration name")?;
        cur.expect(&K::LParen)?;
        let input = Name::parse(cur, "tensor")?;
        cur.expect(&K::Colon)?;
        let ty = IntType::parse(cur)?;
        let shape = value::dimensions(cur)?;
        if let Some((_, span)) = shape.columns {
            return Err(ParseError::new(span, "integer maps require a vector"));
        }
        let mut names = std::collections::BTreeSet::from([shape.first.0.to_string()]);
        unique(&mut names, &input)?;
        let mut scalars = Vec::new();
        while cur.at(&K::Comma) {
            cur.bump();
            if cur.at(&K::RParen) {
                break;
            }
            let param = Name::parse(cur, "integer scalar")?;
            unique(&mut names, &param)?;
            if scalars.len() >= super::scalar::MAX_COMPLEXITY {
                return Err(ParseError::new(param.span, "too many integer parameters"));
            }
            cur.expect(&K::Colon)?;
            scalars.push((param.text, IntType::parse(cur)?));
        }
        cur.expect(&K::RParen)?;
        cur.expect(&K::Arrow)?;
        if host {
            cur.expect_keyword("Result")?;
            cur.expect(&K::Lt)?;
        }
        let output = IntType::parse(cur)?;
        let dynamic = host && matches!(&cur.peek_next().kind,K::Ident(s) if s=="_");
        if dynamic {
            cur.expect(&K::LBracket)?;
            cur.expect_keyword("_")?;
            cur.expect(&K::RBracket)?;
        } else if let Some(site) = value::dimensions(cur)?.mismatch(&shape) {
            return Err(ParseError::new(
                site,
                format!("expected result shape [{shape}]"),
            ));
        }
        if host {
            cur.expect(&K::Gt)?;
        }
        Ok(Self {
            name,
            input,
            ty,
            shape,
            scalars,
            output,
            dynamic,
        })
    }

    fn write(&self, f: &mut fmt::Formatter<'_>, host: bool) -> fmt::Result {
        let kind = if host { "fn" } else { "kernel" };
        write!(
            f,
            "{kind} {}({}: {}[{}]",
            self.name.text, self.input.text, self.ty, self.shape
        )?;
        for (name, ty) in &self.scalars {
            write!(f, ", {name}: {ty}")?;
        }
        let (left, right) = if host { ("Result<", ">") } else { ("", "") };
        let result = if self.dynamic {
            "_".to_owned()
        } else {
            self.shape.to_string()
        };
        writeln!(f, ") -> {left}{}[{result}]{right} {{", self.output)
    }
}

fn unique(names: &mut std::collections::BTreeSet<String>, name: &Name) -> Result<(), ParseError> {
    if !names.insert(name.text.clone()) {
        return Err(ParseError::new(
            name.span,
            format!("duplicate binding `{}`", name.text),
        ));
    }
    Ok(())
}

#[derive(Debug)]
struct Map {
    sig: Signature,
    index: String,
    expr: Expression,
    iteration: Option<Iteration>,
}

#[derive(Debug)]
struct Iteration {
    // The two final slots follow the kernel's scalar parameters in the
    // update expression only. Neither slot becomes an ABI argument.
    bindings: Vec<(String, IntType)>,
    count: u32,
    update: Expression,
}

impl Iteration {
    fn parse(
        cur: &mut TokenCursor<'_>,
        sig: &Signature,
        index: &str,
    ) -> Result<(Expression, Self), ParseError> {
        let mut names = std::collections::BTreeSet::from([
            sig.input.text.clone(),
            sig.shape.first.0.to_string(),
            index.to_owned(),
        ]);
        names.extend(sig.scalars.iter().map(|(s, _)| s.clone()));
        cur.expect_keyword("let")?;
        cur.expect_keyword("mut")?;
        let acc = Name::parse(cur, "accumulator")?;
        unique(&mut names, &acc)?;
        cur.expect(&K::Eq)?;
        let initial = sig.scope(index).value(cur, sig.output)?;
        cur.expect(&K::Semi)?;
        cur.expect_keyword("for")?;
        let step = Name::parse(cur, "loop counter")?;
        unique(&mut names, &step)?;
        cur.expect_keyword("in")?;
        cur.expect(&K::Int(0))?;
        cur.expect(&K::Dot)?;
        cur.expect(&K::Dot)?;
        let site = cur.peek().span;
        let count = cur.expect_u32("constant lane loop bound")?;
        if count > 64 {
            return Err(ParseError::new(site, "lane loop bound must be in 0..=64"));
        }
        cur.expect(&K::LBrace)?;
        cur.expect_keyword(&acc.text)?;
        cur.expect(&K::Eq)?;
        let mut bindings = sig.scalars.clone();
        bindings.push((acc.text.clone(), sig.output));
        bindings.push((step.text, IntType::U32));
        let scope = expr::Scope {
            scalars: &bindings,
            ..sig.scope(index)
        };
        let update = scope.value(cur, sig.output)?;
        cur.expect(&K::Semi)?;
        cur.expect(&K::RBrace)?;
        cur.expect_keyword(&acc.text)?;
        Ok((
            initial,
            Self {
                bindings,
                count,
                update,
            },
        ))
    }
}

impl Map {
    fn parse(cur: &mut TokenCursor<'_>, sig: Signature) -> Result<Self, ParseError> {
        cur.expect(&K::LBrace)?;
        cur.expect_keyword("map")?;
        let mut axes = value::parse_axes(cur, &sig.shape, &sig.input.text, sig.input.span)?;
        let index = axes.remove(0).index;
        if sig.scalars.iter().any(|(n, _)| n == &index) {
            return Err(ParseError::new(
                sig.name.span,
                "index shadows a scalar parameter",
            ));
        }
        cur.expect(&K::LBrace)?;
        let (expr, iteration) =
            if cur.at_ident("let") && matches!(&cur.peek_next().kind,K::Ident(s) if s=="mut") {
                let (initial, iteration) = Iteration::parse(cur, &sig, &index)?;
                (initial, Some(iteration))
            } else {
                (sig.scope(&index).value(cur, sig.output)?, None)
            };
        cur.expect(&K::RBrace)?;
        cur.expect(&K::RBrace)?;
        Ok(Self {
            sig,
            index,
            expr,
            iteration,
        })
    }

    fn write(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.sig.write(f, false)?;
        write!(f, "    map {} in 0..{} {{", self.index, self.sig.shape)?;
        let scope = self.sig.scope(&self.index);
        if let Some(iter) = &self.iteration {
            let n = self.sig.scalars.len();
            let acc = &iter.bindings[n].0;
            let step = &iter.bindings[n + 1].0;
            write!(f, "\n        let mut {acc} = ")?;
            self.expr.write(f, scope, 0)?;
            writeln!(f, ";")?;
            writeln!(f, "        for {step} in 0..{} {{", iter.count)?;
            write!(f, "            {acc} = ")?;
            iter.update.write(
                f,
                expr::Scope {
                    scalars: &iter.bindings,
                    ..scope
                },
                0,
            )?;
            writeln!(f, ";\n        }}\n        {acc}\n    }}")
        } else {
            f.write_str(" ")?;
            self.expr.write(f, scope, 0)?;
            writeln!(f, " }}")
        }
    }
}

#[derive(Debug)]
struct Entry {
    sig: Signature,
    body: Vec<Stmt>,
}

#[derive(Debug)]
enum Item {
    Kernel(Arc<Map>),
    Sequential(Signature),
    Entry(Entry),
    Validator(Arc<Validator>),
}

/// Parallel library operations with checked lengths and totals.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum IntegerPrimitive {
    /// Sum all preceding words, starting at zero.
    ExclusiveScan,
    /// Sum all preceding words including this one.
    InclusiveScan,
    /// Retain the elements selected by a binary mask, in order.
    Compact,
}

#[derive(Debug, Clone)]
enum Operation {
    Map(Arc<Map>),
    Primitive(IntegerPrimitive),
}

// Slot zero is the entry input. A compact creates a fresh length identity
// even when both source vectors happened to have the same capacity.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Vector {
    slot: usize,
    ty: IntType,
    shape: usize,
}

/// One checked call with immutable vector and scalar bindings.
#[derive(Debug, Clone)]
pub struct IntegerStage {
    op: Operation,
    input: Vector,
    mask: Option<usize>,
    record_offsets: bool,
    open: OpenDevice,
    args: Vec<usize>,
}

impl IntegerStage {
    fn map(&self) -> anyhow::Result<&Map> {
        let Operation::Map(map) = &self.op else {
            anyhow::bail!("expected a named integer map")
        };
        Ok(map)
    }

    /// Parallel primitive, or None for a named pointwise kernel.
    #[must_use]
    pub fn primitive(&self) -> Option<IntegerPrimitive> {
        match self.op {
            Operation::Primitive(p) => Some(p),
            Operation::Map(_) => None,
        }
    }

    /// Whether the input length depends on an earlier compaction.
    #[must_use]
    pub fn dynamic_input(&self) -> bool {
        self.input.shape != 0
    }

    /// Execute a CPU library call using the range workers shared with maps.
    pub fn run_cpu_primitive(
        &self,
        input: &IntTensor,
        mask: Option<&[u32]>,
    ) -> anyhow::Result<IntTensor> {
        ensure!(
            self.device() == Device::Cpu && input.ty() == self.input_type(),
            "invalid CPU primitive invocation"
        );
        IntegerProgram::plan(input.len())?;
        let result = match (self.primitive(), input, mask) {
            (Some(IntegerPrimitive::Compact), IntTensor::U8(v), Some(m)) => {
                scan::compact(v, m).map(IntTensor::U8)
            }
            (Some(IntegerPrimitive::Compact), IntTensor::U32(v), Some(m)) => {
                scan::compact(v, m).map(IntTensor::U32)
            }
            (Some(IntegerPrimitive::Compact), IntTensor::I32(v), Some(m)) => {
                scan::compact(v, m).map(IntTensor::I32)
            }
            (
                Some(p @ (IntegerPrimitive::InclusiveScan | IntegerPrimitive::ExclusiveScan)),
                IntTensor::U32(v),
                None,
            ) => scan::prefix(v, p == IntegerPrimitive::InclusiveScan).map(IntTensor::U32),
            _ => anyhow::bail!("invalid CPU primitive arguments"),
        };
        result.map_err(anyhow::Error::msg)
    }

    /// Concrete placement for this call.
    #[must_use]
    pub fn device(&self) -> Device {
        self.open.device
    }
    /// Kernel declaration name.
    #[must_use]
    pub fn name(&self) -> &str {
        match &self.op {
            Operation::Map(map) => &map.sig.name.text,
            Operation::Primitive(IntegerPrimitive::ExclusiveScan) => "exclusive_scan",
            Operation::Primitive(IntegerPrimitive::InclusiveScan) => "inclusive_scan",
            Operation::Primitive(IntegerPrimitive::Compact) => "compact",
        }
    }
    /// Input element type.
    #[must_use]
    pub fn input_type(&self) -> IntType {
        self.input.ty
    }
    /// Output element type.
    #[must_use]
    pub fn output_type(&self) -> IntType {
        match &self.op {
            Operation::Map(map) => map.sig.output,
            Operation::Primitive(_) => self.input.ty,
        }
    }
}

/// Integer dispatches with an optional sequential check of the result.
#[derive(Debug, Clone)]
pub struct IntegerProgram {
    sequential: Option<Arc<super::sequential::Program>>,
    items: Arc<[Item]>,
    stages: Vec<IntegerStage>,
    last_use: Vec<usize>,
    result: Vector,
    validator: Option<Arc<Validator>>,
    input: IntType,
    input_binding: (String, char),
    scalars: Vec<(String, IntType)>,
}

impl IntegerProgram {
    /// Checked sequential bytecode for a general host entry, if any.
    #[must_use]
    pub fn bytecode(&self) -> Option<&super::WordProgram> {
        self.sequential.as_ref().map(|p| &p.code)
    }

    /// Type of the entry vector, including for standalone host checks.
    #[must_use]
    pub fn input_type(&self) -> IntType {
        self.input
    }

    /// Name of the sequential host check applied before publishing the result.
    #[must_use]
    pub fn validator(&self) -> Option<&str> {
        self.validator.as_ref().map(|v| v.sig.name.text.as_str())
    }

    /// Ordered dispatches for this entry.
    #[must_use]
    pub fn stages(&self) -> &[IntegerStage] {
        &self.stages
    }
    /// Scalar parameter names and types in declaration order.
    #[must_use]
    pub fn scalars(&self) -> &[(String, IntType)] {
        &self.scalars
    }
    /// Plan one lane per element. Map status uses four bytes per lane.
    pub fn plan(len: usize) -> anyhow::Result<Launch> {
        launch::plan_for(len, Some(launch::BLOCK[0])).map_err(anyhow::Error::msg)
    }
    /// Bind and validate all arguments before dispatching a chain.
    fn bind(&self, input: &IntTensor, scalars: &[i64]) -> anyhow::Result<Vec<Vec<u32>>> {
        ensure!(input.ty() == self.input, "wrong integer input type");
        Self::plan(input.len())?;
        ensure!(
            scalars.len() == self.scalars.len(),
            "wrong integer scalar count"
        );
        let words = self
            .scalars
            .iter()
            .zip(scalars)
            .map(|((name, ty), &v)| {
                ensure!(ty.contains(v), "{name} is outside {ty}");
                Ok(v.cast_unsigned() as u32)
            })
            .collect::<anyhow::Result<Vec<_>>>()?;
        Ok(self
            .stages
            .iter()
            .map(|stage| stage.args.iter().map(|&i| words[i]).collect())
            .collect())
    }

    /// Check the arguments of a sequential byte-to-word entry before execution.
    pub fn bind_bytes<'a>(
        &self,
        input: &'a IntTensor,
        scalars: &[i64],
    ) -> anyhow::Result<&'a [u8]> {
        ensure!(self.bytecode().is_some(), "expected a sequential entry");
        self.bind(input, scalars)?;
        let IntTensor::U8(src) = input else {
            unreachable!("sequential entries require byte input")
        };
        Ok(src)
    }

    /// Check a device-produced vector before publishing it. Byte entries with
    /// a validator and a compacted result require one strictly increasing
    /// original byte offset per result lane. Other entries pass no offsets.
    pub fn validate_result(
        &self,
        result: &IntTensor,
        input_len: usize,
        offsets: Option<&[u32]>,
    ) -> anyhow::Result<()> {
        let len = Self::plan(input_len)?.len;
        let compact = self.result.shape != 0;
        ensure!(
            result.ty() == self.result.ty
                && if compact {
                    result.len() <= input_len
                } else {
                    result.len() == input_len
                },
            "incorrect integer result layout"
        );
        let byte_len = (self.input == IntType::U8).then_some(len);
        if compact && byte_len.is_some() && self.validator.is_some() {
            let bytes = offsets.context("missing compacted source offsets")?;
            ensure!(
                bytes.len() == result.len()
                    && bytes.last().is_none_or(|&last| last < len)
                    && bytes.windows(2).all(|pair| pair[0] < pair[1]),
                "invalid compacted source offsets"
            );
        } else {
            ensure!(offsets.is_none(), "unexpected source offsets");
        }
        if let Some(check) = &self.validator {
            let IntTensor::U32(words) = result else {
                unreachable!()
            };
            check
                .run(words, byte_len, offsets)
                .with_context(|| format!("checking {}", check.sig.name.text))?;
        }
        Ok(())
    }

    /// Drive a backend with the same checked slot and shape rules as the interpreter.
    pub fn execute(
        &self,
        input: &IntTensor,
        scalars: &[i64],
        mut run: impl FnMut(
            usize,
            &IntegerStage,
            &IntTensor,
            Option<&[u32]>,
            &[u32],
        ) -> anyhow::Result<IntTensor>,
    ) -> anyhow::Result<IntTensor> {
        if let Some(code) = self.bytecode() {
            return code
                .run(self.bind_bytes(input, scalars)?)
                .map(IntTensor::U32)
                .map_err(anyhow::Error::msg);
        }
        let params = self.bind(input, scalars)?;
        let mut offsets = None;
        let mut slots: Vec<Option<IntTensor>> = vec![None];
        for (i, (stage, args)) in self.stages.iter().zip(params).enumerate() {
            let get = |slot: usize| {
                if slot == 0 {
                    input
                } else {
                    slots[slot].as_ref().unwrap()
                }
            };
            let src = get(stage.input.slot);
            let mask = stage.mask.map(|slot| {
                let IntTensor::U32(words) = get(slot) else {
                    unreachable!()
                };
                words.as_slice()
            });
            ensure!(
                mask.is_none_or(|words| words.len() == src.len()),
                "compact mask length mismatch"
            );
            let next = run(i, stage, src, mask, &args).with_context(|| {
                format!(
                    "{}: running integer stage {}",
                    stage.open.span,
                    stage.name()
                )
            })?;
            let valid_len = if mask.is_some() {
                next.len() <= src.len()
            } else {
                next.len() == src.len()
            };
            ensure!(
                next.ty() == stage.output_type() && valid_len,
                "incorrect integer result layout"
            );
            if stage.record_offsets {
                diagnostic::compact_offsets(&mut offsets, mask.unwrap(), next.len())
                    .map_err(anyhow::Error::msg)?;
            }
            for slot in [Some(stage.input.slot), stage.mask].into_iter().flatten() {
                if self.last_use[slot] == i {
                    slots[slot] = None;
                }
            }
            // An unused binding must still execute and report any error.
            let keep = self.last_use[i + 1] > i;
            slots.push(keep.then_some(next));
        }
        let result = slots[self.result.slot].take();
        self.validate_result(
            result.as_ref().unwrap_or(input),
            input.len(),
            offsets.as_deref(),
        )?;
        Ok(result.unwrap_or_else(|| input.clone()))
    }
}

#[derive(Default)]
struct Resolved {
    stages: Vec<IntegerStage>,
    validator: Option<Arc<Validator>>,
}

fn checked_argument(
    call: &function::Call,
    vectors: &BTreeMap<&str, Vector>,
) -> Result<Vector, ParseError> {
    let site = call.target.span;
    let [arg] = call.arguments.as_slice() else {
        return Err(ParseError::new(site, "expected one owned word vector"));
    };
    vectors
        .get(arg.name.text.as_str())
        .copied()
        .filter(|v| call.output.is_none() && !arg.borrowed && v.ty == IntType::U32)
        .ok_or_else(|| {
            ParseError::new(
                site,
                "return the host check directly with one owned u32 vector",
            )
        })
}

impl Entry {
    fn resolve_operands(
        &self,
        call: &function::Call,
        open: OpenDevice,
        op: Operation,
        vectors: &BTreeMap<&str, Vector>,
    ) -> Result<IntegerStage, ParseError> {
        let site = call.target.span;
        let vector = |index| {
            let arg: &function::Argument = call
                .arguments
                .get(index)
                .ok_or_else(|| ParseError::new(site, "missing integer tensor argument"))?;
            vectors
                .get(arg.name.text.as_str())
                .copied()
                .filter(|_| arg.borrowed)
                .ok_or_else(|| ParseError::new(arg.name.span, "expected a borrowed integer tensor"))
        };
        let input = vector(0)?;
        let mut stage = IntegerStage {
            open,
            input,
            mask: None,
            record_offsets: false,
            args: Vec::new(),
            op,
        };
        match &stage.op {
            Operation::Map(map) => {
                if map.sig.ty != input.ty || call.arguments.len() != 1 + map.sig.scalars.len() {
                    return Err(ParseError::new(
                        site,
                        format!(
                            "expected &{} vector and {} scalar arguments",
                            map.sig.ty,
                            map.sig.scalars.len()
                        ),
                    ));
                }
                for (arg, (_, expected)) in call.arguments[1..].iter().zip(&map.sig.scalars) {
                    let slot = self
                        .sig
                        .scalars
                        .iter()
                        .position(|(name, t)| {
                            !arg.borrowed && name == &arg.name.text && t == expected
                        })
                        .ok_or_else(|| {
                            ParseError::new(
                                arg.name.span,
                                format!("expected a {expected} scalar argument"),
                            )
                        })?;
                    stage.args.push(slot);
                }
            }
            Operation::Primitive(IntegerPrimitive::Compact) => {
                let mask = vector(1)?;
                if call.arguments.len() != 2 || mask.ty != IntType::U32 || input.shape != mask.shape
                {
                    return Err(ParseError::new(
                        site,
                        "compact requires a source and a u32 mask of the same shape",
                    ));
                }
                stage.mask = Some(mask.slot);
            }
            Operation::Primitive(_) if input.ty != IntType::U32 || call.arguments.len() != 1 => {
                return Err(ParseError::new(
                    site,
                    "scan requires one borrowed u32 vector",
                ));
            }
            Operation::Primitive(_) => {}
        }
        Ok(stage)
    }

    fn resolve(
        &self,
        kernels: &BTreeMap<String, Arc<Map>>,
        validators: &BTreeMap<String, Arc<Validator>>,
    ) -> Result<(Resolved, Vector), ParseError> {
        let sig = &self.sig;
        let mut names = std::collections::BTreeSet::from([
            sig.input.text.clone(),
            sig.shape.first.0.to_string(),
        ]);
        names.extend(sig.scalars.iter().map(|(s, _)| s.clone()));
        let mut devices = BTreeMap::new();
        let mut result = Vector {
            slot: 0,
            ty: sig.ty,
            shape: 0,
        };
        let mut vectors = BTreeMap::from([(sig.input.text.as_str(), result)]);
        let mut resolved = Resolved::default();
        let stages = &mut resolved.stages;
        for stmt in &self.body {
            let call = match stmt {
                Stmt::Open(name, dev, None) if stages.is_empty() => {
                    unique(&mut names, name)?;
                    devices.insert(name.text.as_str(), *dev);
                    continue;
                }
                Stmt::Call(call)
                    if !call.submit && call.callback.is_none() && call.second.is_none() =>
                {
                    call
                }
                _ => {
                    return Err(ParseError::new(
                        sig.name.span,
                        "expected device constructors and integer run, scan or compact calls",
                    ));
                }
            };
            let site = call.target.span;
            let Some(receiver) = &call.receiver else {
                let check = validators
                    .get(&call.target.text)
                    .filter(|_| !names.contains(&call.target.text))
                    .ok_or_else(|| {
                        ParseError::new(site, "expected a host check or explicit executor")
                    })?;
                result = checked_argument(call, &vectors)?;
                resolved.validator = Some(Arc::clone(check));
                break;
            };
            let open = *devices
                .get(receiver.text.as_str())
                .ok_or_else(|| ParseError::new(site, "expected an explicit integer executor"))?;
            let op = if let Some(p) = call.primitive {
                Operation::Primitive(p)
            } else {
                let map = kernels
                    .get(&call.target.text)
                    .filter(|_| !names.contains(&call.target.text))
                    .ok_or_else(|| ParseError::new(site, "expected a named integer kernel"))?;
                Operation::Map(Arc::clone(map))
            };
            let stage = self.resolve_operands(call, open, op, &vectors)?;
            let shape = if stage.mask.is_some() {
                stages.len() + 1
            } else {
                stage.input.shape
            };
            result = Vector {
                slot: stages.len() + 1,
                ty: stage.output_type(),
                shape,
            };
            stages.push(stage);
            if let Some(name) = &call.output {
                unique(&mut names, name)?;
                vectors.insert(&name.text, result);
            }
        }
        if sig.output != result.ty || sig.dynamic != (result.shape != 0) {
            let dimension = if result.shape == 0 {
                sig.shape.first.0
            } else {
                '_'
            };
            return Err(ParseError::new(
                sig.name.span,
                format!("tail call returns {}[{dimension}]", result.ty),
            ));
        }
        if devices
            .values()
            .any(|dev| !stages.iter().any(|stage| stage.open.span == dev.span))
        {
            return Err(ParseError::new(sig.name.span, "unused integer executor"));
        }
        Ok((resolved, result))
    }
}

pub(super) fn is_integer_module(tokens: &[Token]) -> bool {
    tokens.windows(7).any(|t| {
        matches!(&t[0].kind,K::Ident(s) if s=="fn")
            && t[2].kind == K::LParen
            && t[4].kind == K::Colon
            && matches!(&t[5].kind,K::Ident(s) if IntType::named(s).is_some())
            && t[6].kind == K::LBracket
    })
}

// The returned vector remains live through the final host check, even
// when a later map also borrowed it.
fn plan_slots(stages: &mut [IntegerStage], result: Vector, track_bytes: bool) -> Vec<usize> {
    // Shape identities point directly at the producing compact. Follow only
    // the returned vector's lineage. Other branches never change its offsets.
    if track_bytes {
        let mut shape = result.shape;
        while shape != 0 {
            let stage = &mut stages[shape - 1];
            stage.record_offsets = true;
            shape = stage.input.shape;
        }
    }
    let mut last_use = vec![0; stages.len() + 1];
    for (i, stage) in stages.iter().enumerate() {
        last_use[stage.input.slot] = i;
        if let Some(slot) = stage.mask {
            last_use[slot] = i;
        }
    }
    last_use[result.slot] = stages.len();
    last_use
}

fn select_entry<'a>(
    items: &'a [Item],
    kernels: &BTreeMap<String, Arc<Map>>,
    validators: &BTreeMap<String, Arc<Validator>>,
    entry: &str,
) -> Result<(&'a Signature, Resolved, Vector), ParseError> {
    let mut selected = None;
    for item in items {
        match item {
            Item::Sequential(sig) => {
                selected = Some((
                    sig,
                    Resolved::default(),
                    Vector {
                        slot: 0,
                        shape: 0,
                        ty: IntType::U32,
                    },
                ));
            }
            Item::Entry(e) => {
                let (resolved, result) = e.resolve(kernels, validators)?;
                if e.sig.name.text == entry {
                    selected = Some((&e.sig, resolved, result));
                }
            }
            Item::Validator(v) if v.sig.name.text == entry => {
                selected = Some((
                    &v.sig,
                    Resolved {
                        stages: vec![],
                        validator: Some(Arc::clone(v)),
                    },
                    Vector {
                        slot: 0,
                        shape: 0,
                        ty: v.sig.ty,
                    },
                ));
            }
            _ => {}
        }
    }
    selected.ok_or_else(|| {
        ParseError::new(
            Span { line: 1, col: 1 },
            format!("unknown integer entry {entry}"),
        )
    })
}

pub(super) fn parse(
    source: &str,
    tokens: &[Token],
    entry: &str,
) -> Result<HostProgram, ParseError> {
    let mut pos = 0;
    let mut cur = TokenCursor::new(tokens, &mut pos);
    let mut items = Vec::new();
    let mut sequential = None;
    let layouts = Arc::new(super::sequential::Layouts::parse(&mut cur)?);
    let mut declared = std::collections::BTreeSet::new();
    let mut kernels = BTreeMap::new();
    let mut validators = BTreeMap::new();
    while !cur.at(&K::Eof) {
        let host = cur.at_ident("fn");
        if !host && !cur.at_ident("kernel") {
            return Err(ParseError::new(
                cur.peek().span,
                "expected an integer kernel or entry",
            ));
        }
        let sig = Signature::parse(&mut cur, host)?;
        unique(&mut declared, &sig.name)?;
        if host && sig.sequential_signature() && Validator::starts(&cur) {
            if !items.is_empty() || sig.name.text != entry {
                return Err(ParseError::new(
                    sig.name.span,
                    "a sequential program has one entry",
                ));
            }
            let header = format!(
                "fn {}({}: u8[{}]) -> Result<u32[_]>",
                sig.name.text, sig.input.text, sig.shape
            );
            sequential = Some(Arc::new(super::sequential::Program::parse(
                source,
                &mut cur,
                &sig.input.text,
                &sig.name.text,
                header,
                &layouts,
            )?));
            items.push(Item::Sequential(sig));
        } else if !layouts.is_empty() {
            return Err(ParseError::new(
                sig.name.span,
                "portable types require a sequential entry",
            ));
        } else if host && Validator::starts(&cur) {
            let v = Arc::new(Validator::parse(&mut cur, sig)?);
            validators.insert(v.sig.name.text.clone(), Arc::clone(&v));
            items.push(Item::Validator(v));
        } else if host {
            let body = function::parse_block(&mut cur, &mut Vec::new(), 0)?;
            function::check_tails(&body, Some(sig.name.span))?;
            items.push(Item::Entry(Entry { sig, body }));
        } else {
            let map = Arc::new(Map::parse(&mut cur, sig)?);
            kernels.insert(map.sig.name.text.clone(), Arc::clone(&map));
            items.push(Item::Kernel(map));
        }
    }
    let (sig, resolved, result) = select_entry(&items, &kernels, &validators, entry)?;
    let Resolved {
        mut stages,
        validator,
    } = resolved;
    let input = sig.tensor_input();
    let scalars = sig.scalars.clone();
    let ty = sig.ty;
    let last_use = plan_slots(
        &mut stages,
        result,
        ty == IntType::U8 && validator.is_some(),
    );
    Ok(HostProgram {
        integer: Some(Box::new(IntegerProgram {
            sequential,
            items: items.into(),
            stages,
            last_use,
            validator,
            result,
            input: ty,
            input_binding: (input.name.clone(), input.length),
            scalars,
        })),
        inputs: vec![input],
        flow: Flow {
            outputs: vec![OutputShape::Full],
            ..Flow::default()
        },
        graph_items: vec![],
        maps: vec![],
        buffers: vec![],
        functions: vec![],
        helpers: vec![],
        stages: vec![],
        scalars: vec![],
        counts: vec![],
    })
}

impl fmt::Display for IntegerProgram {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        for (i, item) in self.items.iter().enumerate() {
            if i > 0 {
                writeln!(f)?;
            }
            match item {
                Item::Sequential(_) => {
                    return f.write_str(&self.sequential.as_ref().unwrap().formatted);
                }
                Item::Kernel(map) => map.write(f)?,

                Item::Validator(v) => v.write(f)?,
                Item::Entry(e) => {
                    e.sig.write(f, true)?;
                    function::write_block(f, &e.body, 1)?;
                }
            }
            writeln!(f, "}}")?;
        }
        Ok(())
    }
}
