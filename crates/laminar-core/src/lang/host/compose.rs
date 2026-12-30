//! Resolve entry parameters, borrowed helpers and intermediate tensors into
//! static slots. Only tensor elements and copied f32 values enter a callback.

#[path = "residency.rs"]
mod residency;

use super::{
    Bound, BufferAccess, Cmp, Device, F32MapDispatch, Flow, HostIr, InlinedHelper, Op, OpenDevice,
    Operand, OutputShape, Test,
    buffer::BufferCall,
    function::{self, Argument, Call, Callback, Function, Name, Stmt},
    graph::Graph,
    legacy::{BlockKind, BufferMap},
    resolve::Resolver,
    scalar::Expr,
    value::{self, ValueMap},
};
use crate::{
    dsl::{ArgRole, ScalarExpr},
    lang::{ParseError, Span, lexer::TokenKind as K},
};
use std::collections::{BTreeMap, BTreeSet};

#[derive(Clone, Copy)]
enum Binding {
    Job(usize),
    Tensor(usize),
    Scalar(usize),
    Device(OpenDevice),
    Queue(OpenDevice),
    Dimension,
    Axis(usize),
    List(usize),
    Count(usize),
}

#[derive(Clone)]
struct JobBorrow {
    executor: Span,
    owner: usize,
    site: Span,
}

#[derive(Clone, Default)]
struct Scope {
    jobs: BTreeMap<usize, JobBorrow>,
    names: BTreeMap<String, (Binding, Span)>,
    moved: BTreeMap<String, Span>,
    mutable: BTreeSet<usize>,
    // Matrix operands and locals retain their axis order even when different
    // dimensions happen to be equal at runtime.
    shapes: BTreeMap<usize, OutputShape>,
    // A view freezes its original owner, including through nested slices.
    views: BTreeMap<usize, usize>,
    // The GPU constructor identifies the owner across all of its queues.
    queues: std::collections::HashMap<Span, Span>,
    resident: BTreeMap<usize, Span>,
}

impl Scope {
    fn bind(&mut self, name: &str, span: Span, value: Binding) -> Result<(), ParseError> {
        if let Some((_, first)) = self.names.insert(name.into(), (value, span)) {
            return Err(ParseError::new(
                span,
                format!("`{name}` shadows a binding declared at {first}"),
            ));
        }
        Ok(())
    }

    fn get(&self, name: &Name) -> Result<Binding, ParseError> {
        if let Some(site) = self.moved.get(&name.text) {
            return Err(ParseError::new(
                name.span,
                format!("CPU `{}` was moved at {site}", name.text),
            ));
        }
        self.names
            .get(&name.text)
            .map(|(v, _)| *v)
            .ok_or_else(|| ParseError::new(name.span, format!("unknown binding `{}`", name.text)))
    }

    fn queue(&mut self, name: &Name, gpu: &Name) -> Result<Op, ParseError> {
        let Binding::Device(
            parent @ OpenDevice {
                device: Device::Gpu(_),
                ..
            },
        ) = self.get(gpu)?
        else {
            return Err(ParseError::new(gpu.span, "queue() requires an owning GPU"));
        };
        let queue = OpenDevice {
            span: name.span,
            ..parent
        };
        self.bind(&name.text, name.span, Binding::Queue(queue))?;
        self.queues.insert(queue.span, parent.span);
        Ok(Op::Queue { parent, queue })
    }

    fn consume_cpu(&mut self, name: &Name) -> Result<Span, ParseError> {
        let Binding::Device(OpenDevice {
            device: Device::Cpu,
            span,
        }) = self.get(name)?
        else {
            return Err(ParseError::new(name.span, "expected an owned CPU executor"));
        };
        if let Some(job) = self.jobs.values().find(|j| j.executor == span) {
            return Err(ParseError::new(
                name.span,
                format!(
                    "CPU `{}` is borrowed by the job at {} until join",
                    name.text, job.site
                ),
            ));
        }
        self.moved.insert(name.text.clone(), name.span);
        Ok(span)
    }

    fn bind_cpu(&mut self, name: &Name) -> Result<Span, ParseError> {
        self.bind(
            &name.text,
            name.span,
            Binding::Device(OpenDevice {
                device: Device::Cpu,
                span: name.span,
            }),
        )?;
        Ok(name.span)
    }

    fn arg(&self, arg: &Argument, borrow: bool) -> Result<Binding, ParseError> {
        let value = self.get(&arg.name)?;
        if arg.borrowed != borrow {
            let prefix = if borrow { "&" } else { "" };
            return Err(ParseError::new(
                arg.name.span,
                format!(
                    "expected `{prefix}{}` for binding declared at {}",
                    arg.name.text, self.names[&arg.name.text].1
                ),
            ));
        }
        Ok(value)
    }

    fn executor(&self, call: &Call, borrowed: Option<&Name>) -> Result<OpenDevice, ParseError> {
        if call.primitive.is_some() {
            return Err(ParseError::new(
                call.target.span,
                "scan and compact require an integer entry",
            ));
        }
        let receiver = call.receiver.as_ref().ok_or_else(|| {
            ParseError::new(call.target.span, "a borrowed helper must return a dispatch")
        })?;
        if let Some(dev) = borrowed
            && receiver.text != dev.text
        {
            return Err(ParseError::new(
                receiver.span,
                format!("expected `{}` bound at {}", dev.text, dev.span),
            ));
        }
        let (Binding::Device(open) | Binding::Queue(open)) = self.get(receiver)? else {
            return Err(ParseError::new(receiver.span, "expected an executor"));
        };
        Ok(open)
    }

    fn callable(&self, name: &str, site: Span) -> Result<(), ParseError> {
        if let Some((_, decl)) = self.names.get(name) {
            return Err(ParseError::new(
                site,
                format!("local `{name}` declared at {decl} is not callable"),
            ));
        }
        Ok(())
    }

    fn parameters(
        function: &Function,
        args: Option<(&Scope, &[Argument])>,
    ) -> Result<Self, ParseError> {
        let mut scope = Self::default();
        let first = &function.inputs[0];
        if let Some(axes) = function::product_axes(&function.inputs) {
            for (axis, (name, site)) in axes.into_iter().enumerate() {
                scope.bind(&name.to_string(), site, Binding::Axis(axis))?;
            }
            scope.shapes.insert(0, OutputShape::Left);
            scope.shapes.insert(1, OutputShape::Right);
        } else if let Some((column, site)) = first.columns {
            scope.bind(
                &first.length.to_string(),
                first.length_span,
                Binding::Axis(0),
            )?;
            scope.bind(&column.to_string(), site, Binding::Axis(1))?;
        } else {
            scope.bind(
                &first.length.to_string(),
                first.length_span,
                Binding::Dimension,
            )?;
        }
        let mut position = 0;
        let mut bind = |name: &str, site: Span, default: Binding| {
            let value = if let Some((caller, args)) = args {
                let arg = &args[position];
                position += 1;
                let actual = caller.arg(arg, !matches!(default, Binding::Scalar(_)))?;
                // A borrowed &Device helper may dispatch through a queue.
                let actual = match actual {
                    Binding::Queue(q) => Binding::Device(q),
                    other => other,
                };
                if std::mem::discriminant(&actual) != std::mem::discriminant(&default) {
                    return Err(ParseError::new(
                        arg.name.span,
                        format!("argument does not match `{name}` declared at {site}"),
                    ));
                }
                actual
            } else {
                default
            };
            scope.bind(name, site, value)
        };
        if let Some(dev) = &function.borrowed {
            // A standalone check of an unselected helper has no placement.
            bind(
                &dev.text,
                dev.span,
                Binding::Device(OpenDevice {
                    device: Device::Cpu,
                    span: dev.span,
                }),
            )?;
        }
        for (i, input) in function.inputs.iter().enumerate() {
            bind(&input.name, input.span, Binding::Tensor(i))?;
        }
        for (i, (name, span)) in function.scalars.iter().enumerate() {
            bind(name, *span, Binding::Scalar(i))?;
        }
        for (i, (name, span)) in function.counts.iter().enumerate() {
            scope.bind(name, *span, Binding::Count(i))?;
        }
        Ok(scope)
    }
}

struct Module<'a> {
    functions: BTreeMap<&'a str, &'a Function>,
    maps: &'a BTreeMap<String, ValueMap>,
    buffers: &'a BTreeMap<String, BufferMap>,
    graphs: &'a BTreeMap<String, Graph>,
    resolver: &'a Resolver<'a>,
}

pub(super) fn resolve<'a>(
    functions: &'a [Function],
    maps: &BTreeMap<String, ValueMap>,
    buffers: &BTreeMap<String, BufferMap>,
    graphs: &BTreeMap<String, Graph>,
    resolver: &Resolver<'_>,
    entry: &str,
) -> Result<(Vec<HostIr>, Flow, &'a Function), ParseError> {
    let module = Module {
        functions: functions.iter().map(|f| (f.name.as_str(), f)).collect(),
        maps,
        buffers,
        graphs,
        resolver,
    };
    let mut selected = None;
    for function in functions {
        let mut scope = Scope::parameters(function, None)?;
        let mut builder = Builder {
            module: &module,
            entry: function,
            stages: Vec::new(),
            flow: Flow {
                outputs: function.outputs.clone(),
                tensors: function.inputs.len(),
                scalars: function.scalars.len(),
                counts: function.counts.len(),
                dynamic: !function.counts.is_empty() || function.dynamic_result,
                dynamic_result: function.dynamic_result,
                ..Flow::default()
            },
        };
        builder.flow.ops = builder.block(&function.body, &mut scope)?;
        if function::product_axes(&function.inputs).is_some()
            && !builder.stages.iter().any(HostIr::is_matmul)
        {
            return Err(ParseError::new(
                function.span,
                "matrix inputs with different shapes require a matrix multiplication dispatch",
            ));
        }
        if !builder.flow.dynamic {
            for stmt in &function.body {
                if let Stmt::Open(name, open, _) = stmt
                    && !builder.stages.iter().any(|s| s.open.span == open.span)
                {
                    return Err(ParseError::new(
                        name.span,
                        format!("unused executor `{}`", name.text),
                    ));
                }
            }
        }
        if function.name == entry {
            if function.borrowed.is_some() {
                return Err(ParseError::new(
                    function.span,
                    "entry must own its tensor and construct an executor",
                ));
            }
            selected = Some((builder.stages, builder.flow, function));
        }
    }
    selected.ok_or_else(|| {
        if let Some(h) = resolver.helper(entry) {
            ParseError::new(
                h.span,
                format!("scalar helper `{entry}` cannot be a host entry"),
            )
        } else {
            ParseError::new(
                Span { line: 1, col: 1 },
                format!("unknown host entry `{entry}`"),
            )
        }
    })
}

struct Site<'a> {
    index: usize,
    next_tensor: usize,
    ops: &'a mut Vec<Op>,
}

impl Module<'_> {
    fn resolve_call(
        &self,
        entry: &Function,
        call: &Call,
        scope: &Scope,
        site: &mut Site<'_>,
    ) -> Result<Vec<HostIr>, ParseError> {
        if call.receiver.is_some() {
            return self.stage(entry, call, scope, entry.borrowed.as_ref(), site);
        }
        let name = &call.target.text;
        let span = call.target.span;
        scope.callable(name, span)?;
        if let Some(graph) = self.graphs.get(name) {
            return Err(ParseError::new(
                span,
                format!(
                    "graph `{name}` declared at {} requires placement via `device.run`",
                    graph.span
                ),
            ));
        }
        if let Some(kernel) = self.maps.get(name) {
            return Err(ParseError::new(
                span,
                format!(
                    "kernel `{name}` declared at {} requires placement via `device.run`",
                    kernel.span
                ),
            ));
        }
        let Some(helper) = self.functions.get(name.as_str()) else {
            return Err(self.wrong_target(&call.target, "host function"));
        };
        if entry.borrowed.is_some() || helper.borrowed.is_none() {
            return Err(ParseError::new(
                span,
                format!(
                    "only an owning entry can call a borrowed helper, `{name}` declared at {}",
                    helper.span
                ),
            ));
        }
        if entry.inputs[0].columns.is_some() != helper.inputs[0].columns.is_some() {
            return Err(ParseError::new(
                span,
                format!(
                    "tensor rank does not match helper `{name}` declared at {}",
                    helper.span
                ),
            ));
        }
        if call.arguments.len() != 1 + helper.inputs.len() + helper.scalars.len() {
            return Err(ParseError::new(
                span,
                format!(
                    "wrong argument count for `{name}` declared at {}",
                    helper.span
                ),
            ));
        }
        let inner = Scope::parameters(helper, Some((scope, &call.arguments)))?;
        // Inlining may omit unused inputs. Their declared dimensions still bind.
        let tensors = &call.arguments[1..=helper.inputs.len()];
        for arg in tensors {
            if scope.shape(scope.tensor(&arg.name)?) != OutputShape::Full {
                return Err(ParseError::new(
                    arg.name.span,
                    "helper arguments must have the entry tensor shape",
                ));
            }
        }
        let first = scope.tensor(&tensors[0].name)?;
        for arg in &tensors[1..] {
            let other = scope.tensor(&arg.name)?;
            site.ops.push(Op::CheckLength { first, other });
        }
        let [Stmt::Call(tail)] = helper.body.as_slice() else {
            unreachable!("borrowed helpers have one dispatch")
        };
        let mut stages = self.stage(entry, tail, &inner, helper.borrowed.as_ref(), site)?;
        for stage in &mut stages {
            stage.dispatch.helper = Some(InlinedHelper {
                name: name.clone(),
                call: span,
                declaration: helper.span,
            });
        }
        Ok(stages)
    }

    fn wrong_target(&self, name: &Name, kind: &str) -> ParseError {
        let message = self.resolver.helper(&name.text).map_or_else(
            || format!("unknown {kind} `{}`", name.text),
            |h| {
                format!(
                    "scalar helper `{}` declared at {} requires f32 elements inside a map",
                    h.name, h.span
                )
            },
        );
        ParseError::new(name.span, message)
    }

    fn stage(
        &self,
        entry: &Function,
        call: &Call,
        scope: &Scope,
        borrowed: Option<&Name>,
        site: &mut Site<'_>,
    ) -> Result<Vec<HostIr>, ParseError> {
        let open = scope.executor(call, borrowed)?;
        let target = &call.target;
        let graph = if call.callback.is_none() {
            scope.callable(&target.text, target.span)?;
            self.graphs.get(&target.text)
        } else {
            None
        };
        let (inputs, input_shape) = scope.operands(call, borrowed.is_none(), graph)?;
        scope.check_placement(&inputs, open, target.span, graph.is_some())?;
        if let Some(graph) = graph {
            let matrix = entry.inputs[0].columns.is_some() && input_shape != OutputShape::Rows;
            if matrix != graph.matrix {
                return Err(ParseError::new(
                    target.span,
                    format!(
                        "tensor rank does not match graph `{}` declared at {}",
                        target.text, graph.span
                    ),
                ));
            }
            for &other in &inputs[1..] {
                site.ops.push(Op::CheckLength {
                    first: inputs[0],
                    other,
                });
            }
            return Ok(graph.expand(entry, target, open, inputs, input_shape, site.next_tensor));
        }
        let i = site.index;
        let mut outputs = vec![input_shape];
        let mut epsilon = None;
        let mut captures = Vec::new();
        let (name, declaration, spec) = if let Some(callback) = &call.callback {
            let slots = callback.slots(scope, inputs.len(), &mut captures)?;
            let body = self
                .resolver
                .callback(&callback.body, target.span, &slots)?;
            let spec = value::lower(body, inputs.len(), captures.len());
            (format!("host_{}_{i}", target.text), target.span, spec)
        } else {
            let map = self
                .maps
                .get(&target.text)
                .ok_or_else(|| self.wrong_target(target, "kernel"))?;
            check_map_input(entry, input_shape, map, target.span)?;
            if call.arguments.len() != 1 + map.scalars.len() {
                return Err(ParseError::new(
                    target.span,
                    format!(
                        "kernel `{}` requires one tensor and {} scalar arguments",
                        target.text,
                        map.scalars.len()
                    ),
                ));
            }
            for arg in &call.arguments[1..] {
                let Binding::Scalar(slot) = scope.arg(arg, false)? else {
                    return Err(ParseError::new(
                        arg.name.span,
                        "expected an f32 scalar argument",
                    ));
                };
                captures.push(slot);
            }
            outputs = if input_shape == OutputShape::Rows {
                vec![OutputShape::Rows; map.outputs.len()]
            } else {
                map.outputs.clone()
            };
            epsilon = map.epsilon();
            (map.name.clone(), map.span, map.spec.clone())
        };
        Ok(vec![HostIr {
            entry: entry.name.clone(),
            entry_span: entry.span,
            input: entry.inputs[0].clone(),
            open,
            inputs,
            captures,
            output: None,
            dispatch: F32MapDispatch {
                accesses: Vec::new(),
                block: None,
                kind: BlockKind::Flat,
                outputs,
                epsilon,
                name,
                declaration,
                spec,
                span: target.span,
                helper: None,
                graph: None,
            },
        }])
    }
}

fn check_map_input(
    entry: &Function,
    shape: OutputShape,
    map: &ValueMap,
    site: Span,
) -> Result<(), ParseError> {
    let matrix = match shape {
        OutputShape::Full => entry.inputs[0].columns.is_some(),
        OutputShape::Rows => false,
        OutputShape::Transposed => {
            return Err(ParseError::new(
                site,
                "named kernels cannot consume transposed matrices",
            ));
        }
        OutputShape::Left | OutputShape::Right => {
            return Err(ParseError::new(
                site,
                "use map or zip to transform matrix multiplication operands",
            ));
        }
    };
    if matrix != map.is_matrix() {
        return Err(ParseError::new(
            site,
            format!(
                "tensor rank does not match kernel `{}` declared at {}",
                map.name, map.span
            ),
        ));
    }
    Ok(())
}

impl Callback {
    fn slots(
        &self,
        scope: &Scope,
        arity: usize,
        captures: &mut Vec<usize>,
    ) -> Result<Vec<ScalarExpr>, ParseError> {
        let mut slots = vec![ScalarExpr::Var(String::new()); self.scope.len().max(arity)];
        for (i, slot) in slots.iter_mut().take(arity).enumerate() {
            *slot = ScalarExpr::Load {
                buf: value::input_name(i),
                index: value::current_index(),
            };
        }
        // Walk source order before scalar inlining, which may permute arguments.
        let mut pending = vec![&self.body];
        while let Some(expr) = pending.pop() {
            match expr {
                Expr::Param(index) if *index >= arity => {
                    let name = &self.scope[*index].0;
                    let (Binding::Scalar(binding), _) = scope.names[name] else {
                        unreachable!("only declared f32 scalars enter the callback scope")
                    };
                    let id = captures
                        .iter()
                        .position(|&slot| slot == binding)
                        .unwrap_or_else(|| {
                            captures.push(binding);
                            captures.len() - 1
                        });
                    slots[*index] = ScalarExpr::Var(format!("capture{id}"));
                }
                Expr::Neg(arg) => pending.push(arg),
                Expr::Binary(_, lhs, rhs) => pending.extend([rhs.as_ref(), lhs.as_ref()]),
                Expr::Call { name, span, args } => {
                    scope.callable(name, *span)?;
                    pending.extend(args.iter().rev());
                }
                _ => {}
            }
        }
        Ok(slots)
    }
}

// Each declaration has a unique slot, even across mutually exclusive arms.
// Forking the visible names preserves writes to existing mutable slots.
struct Builder<'a> {
    module: &'a Module<'a>,
    entry: &'a Function,
    stages: Vec<HostIr>,
    flow: Flow,
}

impl Builder<'_> {
    fn block(&mut self, body: &[Stmt], scope: &mut Scope) -> Result<Vec<Op>, ParseError> {
        let first_stage = self.stages.len();
        let first_tensor = self.flow.tensors;
        let mut ops = Vec::new();
        for stmt in body {
            self.flow.dynamic |= !matches!(stmt, Stmt::Open(..) | Stmt::Call(_));
            match stmt {
                Stmt::Open(name, device, list) => {
                    // Preserve error order when a constructor follows a fallible map.
                    self.flow.dynamic |= !self.stages.is_empty();
                    let list = list.as_ref().map(|n| scope.list(n)).transpose()?;
                    scope.bind(&name.text, name.span, Binding::Device(*device))?;
                    ops.push(Op::Open {
                        device: *device,
                        list,
                    });
                }
                Stmt::Queue(name, gpu) => {
                    ops.push(scope.queue(name, gpu)?);
                    self.flow.queue_sites += 1;
                }
                Stmt::Upload(out, gpu, input) => self.upload(scope, gpu, input, out, &mut ops)?,
                Stmt::Download(out, gpu, input) => {
                    self.download(scope, gpu, input, out.as_ref(), &mut ops)?;
                }
                Stmt::WithThreads(name, count) => {
                    let count = scope.bound(count)?;
                    ops.push(Op::Cpu(super::CpuOp::WithThreads {
                        to: scope.bind_cpu(name)?,
                        count,
                    }));
                }
                Stmt::Split(a, b, parent, count) => {
                    let count = scope.bound(count)?;
                    let from = scope.consume_cpu(parent)?;
                    ops.push(Op::Cpu(super::CpuOp::Split {
                        from,
                        left: scope.bind_cpu(a)?,
                        right: scope.bind_cpu(b)?,
                        count,
                    }));
                }
                Stmt::Combine(out, a, b) => {
                    let left = scope.consume_cpu(a)?;
                    let right = scope.consume_cpu(b)?;
                    ops.push(Op::Cpu(super::CpuOp::Combine {
                        left,
                        right,
                        to: scope.bind_cpu(out)?,
                    }));
                }
                Stmt::Discover(name) => {
                    let slot = self.flow.lists;
                    self.flow.lists += 1;
                    scope.bind(&name.text, name.span, Binding::List(slot))?;
                    ops.push(Op::Discover {
                        slot,
                        span: name.span,
                    });
                }
                Stmt::Read(name, tensor) => ops.push(self.read(scope, name, tensor)?),
                Stmt::Slice(name, source, start, end) => {
                    ops.push(self.slice(scope, name, source, start, end)?);
                }
                Stmt::Bind(name, tensor) => {
                    let from = scope.owned(tensor)?;
                    let shape = scope.shape(from);
                    let to = self.fresh_tensor(scope, Some(name), shape)?;
                    scope.mutable.insert(to);
                    ops.push(Op::Copy { from, to });
                }
                Stmt::Assign(name, call) => {
                    let to = scope.assignment_target(name)?;
                    self.dispatch(call, scope, Some(to), &mut ops)?;
                }
                Stmt::Join(job, output) => self.join(scope, job, output.as_ref(), &mut ops)?,
                Stmt::Call(call) if call.submit => self.submit(scope, call, &mut ops)?,
                Stmt::Call(call) => self.dispatch(call, scope, None, &mut ops)?,
                Stmt::Return(name, second) => {
                    ops.push(self.return_names(scope, name, second.as_ref())?);
                }
                Stmt::Buffer(call) => self.buffer(call, scope, &mut ops)?,
                Stmt::Zeros(name, dim, columns) => {
                    ops.push(self.zeros(scope, name, dim, columns.as_ref())?);
                }
                Stmt::If(cond, yes, no) => ops.push(self.branch(scope, cond, yes, no)?),
                Stmt::For(name, end, body) => ops.push(self.loop_body(scope, name, end, body)?),
            }
        }
        if let Some((_, job)) = scope.jobs.range(first_stage..).next() {
            return Err(ParseError::new(
                job.site,
                "job must be joined before leaving its scope",
            ));
        }
        residency::release_locals(&mut ops, &self.stages, scope, first_tensor);
        Ok(ops)
    }

    fn read(&mut self, scope: &mut Scope, name: &Name, tensor: &Name) -> Result<Op, ParseError> {
        let from = scope.tensor(tensor)?;
        let to = self.flow.scalars;
        self.flow.scalars += 1;
        scope.bind(&name.text, name.span, Binding::Scalar(to))?;
        Ok(Op::Read {
            from,
            to,
            span: name.span,
        })
    }

    fn zeros(
        &mut self,
        scope: &mut Scope,
        name: &Name,
        dim: &Name,
        columns: Option<&Name>,
    ) -> Result<Op, ParseError> {
        scope.callable("zeros", name.span)?;
        let second = columns.map(|col| scope.get(col)).transpose()?;
        let shape = match (scope.get(dim)?, second) {
            (Binding::Dimension, None) | (Binding::Axis(0), Some(Binding::Axis(1))) => {
                OutputShape::Full
            }
            (Binding::Axis(1), Some(Binding::Axis(0))) => OutputShape::Transposed,
            _ => {
                return Err(ParseError::new(
                    dim.span,
                    "zeros requires each entry dimension exactly once",
                ));
            }
        };
        let to = self.fresh_tensor(scope, Some(name), shape)?;
        scope.mutable.insert(to);
        Ok(Op::Zeros { to })
    }

    fn loop_body(
        &mut self,
        scope: &mut Scope,
        name: &Name,
        end: &function::Bound,
        body: &[Stmt],
    ) -> Result<Op, ParseError> {
        let end = scope.bound(end)?;
        let counter = self.flow.counts;
        self.flow.counts += 1;
        let mut inner = scope.clone();
        inner.bind(&name.text, name.span, Binding::Count(counter))?;
        let body = self.block(body, &mut inner)?;
        if let Some((_, job)) = scope
            .jobs
            .iter()
            .find(|(id, _)| !inner.jobs.contains_key(id))
        {
            return Err(ParseError::new(
                name.span,
                format!("loop cannot join outer job created at {}", job.site),
            ));
        }
        for (key, site) in inner.moved {
            if scope.names.contains_key(&key) && !scope.moved.contains_key(&key) {
                return Err(ParseError::new(
                    site,
                    format!("loop cannot move outer CPU `{key}` across iterations"),
                ));
            }
        }
        Ok(Op::For { counter, end, body })
    }

    fn branch(
        &mut self,
        scope: &mut Scope,
        cond: &function::Condition,
        yes: &[Stmt],
        no: &[Stmt],
    ) -> Result<Op, ParseError> {
        let test = scope.condition(cond)?;
        let (mut then_scope, mut else_scope) = (scope.clone(), scope.clone());
        let yes = self.block(yes, &mut then_scope)?;
        let no = self.block(no, &mut else_scope)?;
        for (id, job) in &scope.jobs {
            if then_scope.jobs.contains_key(id) != else_scope.jobs.contains_key(id) {
                return Err(ParseError::new(
                    cond.span,
                    format!(
                        "both branches must agree on joining the job at {}",
                        job.site
                    ),
                ));
            }
        }
        scope.jobs = then_scope.jobs;
        // Subsequent code must have an owner on both paths.
        for (name, site) in then_scope.moved.into_iter().chain(else_scope.moved) {
            if scope.names.contains_key(&name) {
                scope.moved.insert(name, site);
            }
        }
        Ok(Op::If { test, yes, no })
    }

    fn buffer(
        &mut self,
        call: &BufferCall,
        scope: &Scope,
        ops: &mut Vec<Op>,
    ) -> Result<(), ParseError> {
        let (Binding::Device(open) | Binding::Queue(open)) = scope.get(&call.device)? else {
            return Err(ParseError::new(call.device.span, "expected an executor"));
        };
        scope.callable(&call.kernel.text, call.kernel.span)?;
        let buffer =
            self.module.buffers.get(&call.kernel.text).ok_or_else(|| {
                ParseError::new(call.kernel.span, "expected a checked buffer kernel")
            })?;
        if self.entry.inputs[0].columns.is_some() != (buffer.kind != BlockKind::Flat) {
            return Err(ParseError::new(
                call.kernel.span,
                "buffer kernel rank differs from the entry",
            ));
        }
        let accesses = scope.buffer_operands(call, buffer)?;
        let to = accesses[call.mutable].slot;
        let (args, extents) = call.arguments.split_at(buffer.scalar_count);
        let captures = args
            .iter()
            .map(|arg| {
                let name = arg.scalar().ok_or_else(|| {
                    ParseError::new(call.kernel.span, "expected a named f32 scalar argument")
                })?;
                match scope.get(name)? {
                    Binding::Scalar(slot) => Ok(slot),
                    _ => Err(ParseError::new(
                        name.span,
                        "expected an f32 scalar argument",
                    )),
                }
            })
            .collect::<Result<_, _>>()?;
        for (axis, arg) in extents.iter().enumerate() {
            let end = scope.bound(&arg.value)?;
            ops.push(if buffer.kind == BlockKind::Flat {
                Op::CheckExtent { end }
            } else {
                if matches!(end, Bound::Axis(other) if other != axis) {
                    return Err(ParseError::new(
                        call.kernel.span,
                        if buffer.kind == BlockKind::Matmul {
                            "expected row, column and inner extents in order"
                        } else {
                            "expected row and column extents in order"
                        },
                    ));
                }
                Op::CheckAxis { axis, end }
            });
        }
        // Validate even unused formals. Only the state has both a previous
        // value in the input list and a fresh result replacing its slot.
        let mut inputs = Vec::with_capacity(accesses.len());
        for access in &accesses {
            // The first matrix operand has M*K elements, while the product
            // has M*N. Only equal-shape entries share slot zero's length.
            if function::product_axes(&self.entry.inputs).is_none() {
                ops.push(Op::CheckLength {
                    first: 0,
                    other: access.slot,
                });
            }
            if access.role != ArgRole::Output {
                inputs.push(access.slot);
            }
        }
        let stage = self.stages.len();
        self.stages.push(HostIr {
            entry: self.entry.name.clone(),
            entry_span: self.entry.span,
            input: self.entry.inputs[0].clone(),
            open,
            inputs,
            captures,
            output: Some(call.buffers[call.mutable].text.clone()),
            dispatch: F32MapDispatch {
                accesses,
                outputs: vec![scope.shape(to)],
                epsilon: None,
                name: buffer.name.clone(),
                span: call.kernel.span,
                declaration: buffer.span,
                helper: None,
                graph: None,
                spec: buffer.spec.clone(),
                block: buffer.block.clone(),
                kind: buffer.kind,
            },
        });
        ops.push(Op::Dispatch {
            stage,
            to,
            expected: Some(to),
        });
        Ok(())
    }

    fn return_names(
        &self,
        scope: &Scope,
        name: &Name,
        second: Option<&Name>,
    ) -> Result<Op, ParseError> {
        let mut slots = vec![scope.owned(name)?];
        if let Some(other) = second {
            let slot = scope.owned(other)?;
            if slot == slots[0] {
                return Err(ParseError::new(
                    other.span,
                    "cannot return the same owned tensor twice",
                ));
            }
            slots.push(slot);
        }
        self.return_op(scope, slots, name.span)
    }

    fn slice(
        &mut self,
        scope: &mut Scope,
        name: &Name,
        source: &Name,
        start: &function::Bound,
        end: &function::Bound,
    ) -> Result<Op, ParseError> {
        if self.entry.inputs[0].columns.is_some() {
            return Err(ParseError::new(
                source.span,
                "slice requires a rank-one tensor",
            ));
        }
        let from = scope.tensor(source)?;
        let start = scope.bound(start)?;
        let end = scope.bound(end)?;
        let to = self.fresh_tensor(scope, Some(name), OutputShape::Full)?;
        let owner = scope.views.get(&from).copied().unwrap_or(from);
        scope.views.insert(to, owner);
        self.flow.has_views = true;
        Ok(Op::Slice {
            from,
            to,
            start,
            end,
            span: source.span,
        })
    }

    fn fresh_tensor(
        &mut self,
        scope: &mut Scope,
        name: Option<&Name>,
        shape: OutputShape,
    ) -> Result<usize, ParseError> {
        let to = self.flow.tensors;
        self.flow.tensors += 1;
        scope.shapes.insert(to, shape);
        if let Some(name) = name {
            scope.bind(&name.text, name.span, Binding::Tensor(to))?;
        }
        Ok(to)
    }

    fn submit(
        &mut self,
        scope: &mut Scope,
        call: &Call,
        ops: &mut Vec<Op>,
    ) -> Result<(), ParseError> {
        let name = call.output.as_ref().expect("submit requires a binding");
        if call.second.is_some() || !self.module.maps.contains_key(&call.target.text) {
            return Err(ParseError::new(
                call.target.span,
                "submit requires a named value kernel and one job binding",
            ));
        }
        let stage = self.stages.len();
        let mut site = Site {
            index: stage,
            next_tensor: self.flow.tensors,
            ops,
        };
        let mut stages = self
            .module
            .resolve_call(self.entry, call, scope, &mut site)?;
        let ir = stages.pop().expect("one named kernel");
        if ir.outputs().len() != 1 || ir.is_rows() {
            return Err(ParseError::new(
                call.target.span,
                "submit requires a single-output pointwise kernel",
            ));
        }
        let input = ir.inputs[0];
        scope.bind(&name.text, name.span, Binding::Job(stage))?;
        scope.jobs.insert(
            stage,
            JobBorrow {
                executor: ir.open.span,
                owner: scope.views.get(&input).copied().unwrap_or(input),
                site: name.span,
            },
        );
        self.flow.dynamic = true;
        self.flow.job_sites += 1;
        self.flow.gpu_job_sites += usize::from(matches!(ir.device(), Device::Gpu(_)));
        self.stages.push(ir);
        ops.push(Op::Submit { stage });
        Ok(())
    }

    fn join(
        &mut self,
        scope: &mut Scope,
        job: &Name,
        output: Option<&Name>,
        ops: &mut Vec<Op>,
    ) -> Result<(), ParseError> {
        let Binding::Job(stage) = scope.get(job)? else {
            return Err(ParseError::new(job.span, "join requires a job"));
        };
        if scope.jobs.remove(&stage).is_none() {
            return Err(ParseError::new(
                job.span,
                format!(
                    "job `{}` created at {} was already joined",
                    job.text, scope.names[&job.text].1
                ),
            ));
        }
        let to = self.fresh_tensor(scope, output, self.stages[stage].outputs()[0])?;
        scope.propagate(&self.stages[stage], to, output.is_none())?;
        ops.push(Op::Join {
            stage,
            to,
            span: job.span,
        });
        if output.is_none() {
            ops.push(self.return_op(scope, vec![to], job.span)?);
        }
        Ok(())
    }

    fn dispatch(
        &mut self,
        call: &Call,
        scope: &mut Scope,
        assignment: Option<usize>,
        ops: &mut Vec<Op>,
    ) -> Result<(), ParseError> {
        let mut site = Site {
            index: self.stages.len(),
            next_tensor: self.flow.tensors,
            ops,
        };
        let mut stages = self
            .module
            .resolve_call(self.entry, call, scope, &mut site)?;
        let mut ir = stages.pop().expect("a checked call has a final operation");
        for intermediate in stages {
            let to = self.fresh_tensor(scope, None, intermediate.outputs()[0])?;
            ops.push(Op::Dispatch {
                stage: self.stages.len(),
                to,
                expected: None,
            });
            self.stages.push(intermediate);
        }
        let stage = self.stages.len();
        let tail = assignment.is_none() && call.output.is_none();
        let fields = ir.outputs().to_vec();
        let multi = fields.len() > 1 || ir.is_rows();
        if !tail && fields.len() != 1 + usize::from(call.second.is_some()) {
            return Err(ParseError::new(
                call.target.span,
                "result count does not match binding pattern",
            ));
        }
        if let Some(slot) = assignment
            && (multi || fields[0] != scope.shape(slot))
        {
            return Err(ParseError::new(
                call.target.span,
                "assignment requires a single map result of the original shape",
            ));
        }
        ir.output = call.output.as_ref().map(|n| n.text.clone());
        self.stages.push(ir);
        let mut targets = Vec::new();
        for (shape, name) in fields
            .iter()
            .zip([call.output.as_ref(), call.second.as_ref()])
        {
            let slot = match assignment {
                Some(slot) => slot,
                None => self.fresh_tensor(scope, name, *shape)?,
            };
            targets.push(slot);
        }
        scope.propagate(
            &self.stages[stage],
            targets[0],
            tail || assignment.is_some(),
        )?;
        if multi {
            self.flow.dynamic = true;
            ops.push(Op::DispatchMany {
                stage,
                targets: targets.clone(),
            });
        } else {
            let fixed = tail
                && !self.flow.dynamic_result
                && fields[0] != OutputShape::Rows
                && function::product_axes(&self.entry.inputs).is_none();
            let expected = assignment.or_else(|| fixed.then_some(0));
            ops.push(Op::Dispatch {
                stage,
                to: targets[0],
                expected,
            });
        }
        if tail {
            ops.push(self.return_op(scope, targets, call.target.span)?);
        }
        Ok(())
    }

    fn return_op(&self, scope: &Scope, slots: Vec<usize>, span: Span) -> Result<Op, ParseError> {
        if slots
            .iter()
            .map(|&slot| scope.shape(slot))
            .ne(self.entry.outputs.iter().copied())
        {
            return Err(ParseError::new(
                span,
                "return count or shape does not match the declared result",
            ));
        }
        Ok(if slots.len() == 1 {
            Op::Return(slots[0])
        } else {
            Op::ReturnMany(slots)
        })
    }
}

impl Scope {
    fn buffer_operands(
        &self,
        call: &BufferCall,
        kernel: &BufferMap,
    ) -> Result<Vec<BufferAccess>, ParseError> {
        let (extent_count, extents) = if kernel.kind == BlockKind::Matmul {
            (3, "three u32 extents")
        } else if kernel.kind != BlockKind::Flat {
            (2, "two u32 extents")
        } else {
            (1, "a u32 extent")
        };
        if call.buffers.len() != kernel.buffer_count
            || call.arguments.len() != kernel.scalar_count + extent_count
        {
            return Err(ParseError::new(
                call.kernel.span,
                format!(
                    "kernel `{}` declared at {} expects {} buffers, {} f32 arguments and {}",
                    kernel.name, kernel.span, kernel.buffer_count, kernel.scalar_count, extents
                ),
            ));
        }
        let write = kernel.state_index.unwrap_or(kernel.buffer_count - 1);
        if call.mutable != write {
            return Err(ParseError::new(
                call.buffers[call.mutable].span,
                format!(
                    "expected `&mut` on buffer {} of `{}` declared at {}",
                    write + 1,
                    kernel.name,
                    kernel.span
                ),
            ));
        }
        let target = &call.buffers[write];
        let to = self.owned(target)?;
        let mut accesses = Vec::with_capacity(call.buffers.len());
        for (i, arg) in call.buffers.iter().enumerate() {
            let slot = self.tensor(arg)?;
            let (expected, message) = match i {
                0 if kernel.kind == BlockKind::Matmul => (
                    OutputShape::Left,
                    "left operand requires row and inner dimensions",
                ),
                1 if kernel.kind == BlockKind::Matmul => (
                    OutputShape::Right,
                    "right operand requires inner and column dimensions",
                ),
                _ if i == write && kernel.kind == BlockKind::Transpose => (
                    OutputShape::Transposed,
                    "transpose output requires the entry dimensions in reverse order",
                ),
                _ => (
                    OutputShape::Full,
                    "buffer requires the entry dimensions in order",
                ),
            };
            if self.shape(slot) != expected {
                return Err(ParseError::new(arg.span, message));
            }
            let owner = self.views.get(&slot).copied().unwrap_or(slot);
            let role = if i == write {
                if kernel.state_index.is_some() {
                    ArgRole::State
                } else {
                    ArgRole::Output
                }
            } else {
                if owner == to {
                    return Err(ParseError::new(
                        arg.span,
                        format!(
                            "shared input `{}` aliases mutable buffer `{}` at {}",
                            arg.text, target.text, target.span
                        ),
                    ));
                }
                ArgRole::ActivationIn
            };
            accesses.push(BufferAccess {
                name: arg.text.clone(),
                slot,
                owner,
                role,
            });
        }
        // Views outside the argument list also freeze their owner.
        self.assignment_target(target)?;
        Ok(accesses)
    }

    fn assignment_target(&self, name: &Name) -> Result<usize, ParseError> {
        let to = self.tensor(name)?;
        if !self.mutable.contains(&to) {
            return Err(ParseError::new(
                name.span,
                format!(
                    "assignment to immutable tensor `{}`, use let mut",
                    name.text
                ),
            ));
        }
        if let Some(job) = self.jobs.values().find(|j| j.owner == to) {
            return Err(ParseError::new(
                name.span,
                format!(
                    "tensor `{}` is borrowed by the job at {} until join",
                    name.text, job.site
                ),
            ));
        }
        if self.views.values().any(|&owner| owner == to) {
            return Err(ParseError::new(
                name.span,
                format!("cannot replace `{}` while a view borrows it", name.text),
            ));
        }
        Ok(to)
    }

    fn operands(
        &self,
        call: &Call,
        borrow: bool,
        graph: Option<&Graph>,
    ) -> Result<(Vec<usize>, OutputShape), ParseError> {
        let tensor_count = if let Some(graph) = graph {
            if call.arguments.len() != graph.arity {
                return Err(ParseError::new(
                    call.target.span,
                    format!(
                        "graph `{}` requires {} tensor arguments",
                        call.target.text, graph.arity
                    ),
                ));
            }
            graph.arity
        } else if call.callback.is_some() {
            call.arguments.len()
        } else {
            1
        };
        let Some(tensors) = call.arguments.get(..tensor_count) else {
            return Err(ParseError::new(
                call.target.span,
                "expected one input tensor",
            ));
        };
        let inputs = tensors
            .iter()
            .map(|arg| match self.arg(arg, borrow)? {
                Binding::Tensor(slot) => Ok(slot),
                _ => Err(ParseError::new(arg.name.span, "expected a tensor")),
            })
            .collect::<Result<Vec<_>, _>>()?;
        let input_shape = self.shape(inputs[0]);
        if inputs.iter().any(|&slot| self.shape(slot) != input_shape) {
            return Err(ParseError::new(
                call.target.span,
                if graph.is_some() {
                    "graph requires equal tensor shapes"
                } else {
                    "zip requires equal tensor shapes"
                },
            ));
        }
        Ok((inputs, input_shape))
    }

    fn shape(&self, slot: usize) -> OutputShape {
        self.shapes.get(&slot).copied().unwrap_or(OutputShape::Full)
    }

    fn tensor(&self, name: &Name) -> Result<usize, ParseError> {
        match self.get(name)? {
            Binding::Tensor(i) if self.resident.contains_key(&i) => Err(ParseError::new(
                name.span,
                "GPU tensor requires an explicit download before host use",
            )),
            Binding::Tensor(i) => Ok(i),
            _ => Err(ParseError::new(name.span, "expected a tensor binding")),
        }
    }

    fn owned(&self, name: &Name) -> Result<usize, ParseError> {
        let slot = self.tensor(name)?;
        if self.views.contains_key(&slot) {
            return Err(ParseError::new(
                name.span,
                "expected an owned tensor, found a borrowed view",
            ));
        }
        Ok(slot)
    }

    fn list(&self, name: &Name) -> Result<usize, ParseError> {
        match self.get(name)? {
            Binding::List(i) => Ok(i),
            _ => Err(ParseError::new(name.span, "expected an adapter list")),
        }
    }

    fn bound(&self, bound: &function::Bound) -> Result<Bound, ParseError> {
        match bound {
            function::Bound::Literal(n) => Ok(Bound::Literal(*n)),
            function::Bound::Len(name) => match self.get(name)? {
                Binding::Tensor(i) => Ok(Bound::TensorLength(i)),
                _ => Err(ParseError::new(name.span, "expected a tensor binding")),
            },
            function::Bound::Name(name) => match self.get(name)? {
                Binding::Count(i) => Ok(Bound::Count(i)),
                Binding::Dimension => Ok(Bound::Length),
                Binding::Axis(i) => Ok(Bound::Axis(i)),
                _ => Err(ParseError::new(
                    name.span,
                    "expected a u32 loop bound or slice endpoint",
                )),
            },
        }
    }

    fn condition(&self, cond: &function::Condition) -> Result<Test, ParseError> {
        use function::Operand as Source;
        let error = |msg| ParseError::new(cond.span, msg);
        let left = match &cond.left {
            Source::Name(n) => match self.get(n)? {
                Binding::Scalar(i) => Operand::Scalar(i),
                Binding::Count(i) => Operand::Count(i),
                Binding::Dimension => Operand::Length,
                Binding::Axis(i) => Operand::Axis(i),
                _ => {
                    return Err(error(
                        "expected a scalar condition, use read_one(&tensor)? for an element",
                    ));
                }
            },
            Source::Len(n) => match self.get(n)? {
                Binding::Tensor(i) => Operand::TensorLength(i),
                Binding::List(i) => Operand::Adapters(i),
                _ => return Err(error("len() requires a tensor or adapter list")),
            },
            Source::Threads(n) => match self.get(n)? {
                Binding::Device(OpenDevice {
                    device: Device::Cpu,
                    span,
                }) => Operand::Threads(span),
                _ => return Err(error("threads() requires a CPU")),
            },
            Source::MaxBuffer(n) => match self.get(n)? {
                Binding::Device(d) | Binding::Queue(d) if matches!(d.device, Device::Gpu(_)) => {
                    Operand::MaxBuffer(d)
                }
                _ => return Err(error("max_buffer_length requires a GPU")),
            },
            Source::Parallelism => Operand::Parallelism,
            Source::Affinity => Operand::Affinity,
            Source::CoreTopology => Operand::CoreTopology,
            Source::Classes(label) => Operand::Classes(label.clone()),
        };
        let op = match cond.op {
            K::EqEq => Cmp::Eq,
            K::BangEq => Cmp::Ne,
            K::Lt => Cmp::Lt,
            K::Le => Cmp::Le,
            K::Gt => Cmp::Gt,
            K::Ge => Cmp::Ge,
            _ => unreachable!("parser checks comparison operators"),
        };
        let right = match cond.right {
            K::Int(i) if matches!(left, Operand::Scalar(_)) => f64::from(i as f32),
            K::Float(v) if matches!(left, Operand::Scalar(_)) => f64::from(v as f32),
            K::Int(i) if i <= 1 << 53 => i as f64,
            _ => {
                return Err(error(
                    "expected an exactly representable unsigned integer comparison literal",
                ));
            }
        };
        if !right.is_finite() {
            return Err(error("expected a finite f32 comparison literal"));
        }
        Ok(Test { left, op, right })
    }
}
