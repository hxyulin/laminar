//! Experimental host programs.
//!
//! Select an entry explicitly with [`HostProgram::parse`]. Kernel-only modules
//! continue to use [`super::parse_lam_module`], even if they define a helper
//! named `main`. This subset has no imports or implicit device discovery.

mod artifact;
pub use artifact::HostPlan;
mod buffer;
mod chunks;
mod compose;
mod cpu;
mod flow;
mod function;
mod graph;
mod integer;
mod sequential;
pub use integer::{
    IntTensor, IntType, IntegerCpuMap, IntegerDiagnostic, IntegerPrimitive, IntegerProgram,
    IntegerStage,
};
pub use sequential::{
    Instruction as WordInstruction, Limits as WordLimits, Op as WordOp, WordEffect, WordMap,
    WordProgram, WordStorage, WordType,
};
mod ir;
mod launch {
    include!("launch.rs");

    pub(super) fn plan(len: usize) -> Result<Launch, &'static str> {
        plan_for(len, None)
    }
}
mod legacy;
mod matrix {
    use super::launch::{Launch, checked_groups, checked_layout, plan_for};
    include!("matrix.rs");
    include!("matmul.rs");

    /// Plan a matrix using an ordinary flat map.
    pub fn plan_matrix(shape: [usize; 2]) -> Result<Launch, String> {
        plan_matrix_for(shape, None)
    }
}
mod parallel;
mod pipeline;
mod resolve;
mod row_shape;
mod rust;
mod scalar;
mod value;
mod view;
mod workers {
    include!("workers.rs");
    include!("jobs.rs");
    include!("topology.rs");
}
pub use workers::{Cpu, CpuClass, CpuInfo};

use std::{collections::BTreeMap, fmt};

use super::{
    ParseError, Span,
    cursor::TokenCursor,
    lexer::{TokenKind, tokenize},
};
use crate::dsl::ScalarKernelSpec;
pub use cpu::{CpuMap, Executable, StageLayout};
pub use flow::{
    Bound, Cmp, CpuJobCompiler, CpuJobKernel, CpuOp, CpuTask, Flow, FlowBackend, FlowExecutable,
    GpuCompletion, GpuTensor, Op, Operand, ResidentCompletion, Test,
};
pub use ir::{
    BufferAccess, F32Input, F32MapDispatch, HostIr, InlinedHelper, OpenDevice, TensorInput,
};
pub use launch::Launch;
pub use matrix::{MatrixRef, plan_matrix, validate_matmul, validate_matrices};
pub use pipeline::{Pipeline, Stage};
pub use row_shape::validate_rows;

impl Launch {
    /// Produce empty outputs or a matrix of zero sums without reading a buffer.
    pub fn zero_outputs(self, count: usize) -> anyhow::Result<Vec<Vec<f32>>> {
        anyhow::ensure!(self.grid[0] == 0, "expected an empty launch");
        let mut outputs = Vec::with_capacity(count);
        for _ in 0..count {
            let mut output = Vec::new();
            output.try_reserve_exact(self.len as usize)?;
            output.resize(self.len as usize, 0.);
            outputs.push(output);
        }
        Ok(outputs)
    }
}

/// Shape of each owned output relative to the input domain.
#[derive(Debug, Copy, Clone, PartialEq, Eq)]
pub enum OutputShape {
    /// One element at each input coordinate.
    Full,
    /// The left operand of a matrix product, with axes M and K.
    Left,
    /// The right operand of a matrix product, with axes K and N.
    Right,
    /// A matrix with the input axes reversed.
    Transposed,
    /// One element per row of a matrix.
    Rows,
}

impl OutputShape {
    /// Element count for this result given the input length and matrix shape.
    #[must_use]
    pub fn length(self, len: usize, axes: [u32; 2]) -> usize {
        match self {
            Self::Full | Self::Transposed | Self::Left | Self::Right => len,
            Self::Rows => axes[0] as usize,
        }
    }
}

/// The executor explicitly constructed by a host entry.
#[derive(Debug, Copy, Clone, PartialEq, Eq)]
pub enum Device {
    /// Synchronous CPU execution.
    Cpu,
    /// A GPU adapter ordinal. The runtime resolves the requested device.
    Gpu(u32),
}

/// The shared prefix of a scalar or host function, up to the first type.
struct FunctionHead {
    name: String,
    span: Span,
    first: (String, Span),
}

impl FunctionHead {
    fn parse(cur: &mut TokenCursor<'_>) -> Result<Self, ParseError> {
        cur.expect_keyword("fn")?;
        let (name, span) = cur.expect_ident("function name")?;
        if cur.at(&TokenKind::Lt) {
            return Err(ParseError::new(
                cur.peek().span,
                "generic helpers are not supported yet, use concrete f32 parameters",
            ));
        }
        cur.expect(&TokenKind::LParen)?;
        let first = cur.expect_ident("function parameter")?;
        cur.expect(&TokenKind::Colon)?;
        Ok(Self { name, span, first })
    }
}

/// A checked module with synchronous dispatches and scoped CPU and GPU jobs.
/// The original declarations are retained for canonical printing.
#[derive(Debug)]
pub struct HostProgram {
    integer: Option<Box<IntegerProgram>>,
    graph_items: Vec<(Span, String)>,
    maps: Vec<value::ValueMap>,
    buffers: Vec<legacy::BufferMap>,
    functions: Vec<function::Function>,
    helpers: Vec<scalar::Helper>,
    stages: Vec<HostIr>,
    inputs: Vec<TensorInput>,
    scalars: Vec<String>,
    counts: Vec<String>,
    flow: Flow,
}

impl HostProgram {
    /// Parse and check all declarations, including calls to later declarations.
    /// The selected entry owns its inputs and constructs any executors it uses.
    pub fn parse(source: &str, entry: &str) -> Result<Self, ParseError> {
        let tokens = tokenize(source)?;
        if integer::is_integer_module(&tokens) {
            return integer::parse(source, &tokens, entry);
        }
        let mut parser = super::parser::Parser::new(tokens, None);
        let mut graph_items = Vec::new();
        let mut definitions = Vec::new();
        let mut declarations = BTreeMap::new();
        let mut kernels = BTreeMap::new();
        let mut buffers = BTreeMap::new();
        let mut functions = Vec::new();
        let mut helpers = Vec::new();
        while !parser.cur().at(&TokenKind::Eof) {
            let mut cur = parser.cur();
            let site = cur.peek().span;
            if cur.at_ident("type") {
                let alias = parser.parse_module_alias()?;
                graph_items.push((site, graph::format_alias(alias)));
                continue;
            }
            let (name, span) = if cur.at_ident("graph") || cur.at(&TokenKind::Hash) {
                let def = parser.parse_host_graph()?;
                let name = def.name.clone();
                definitions.push((site, def));
                (name, site)
            } else if cur.at_ident("kernel")
                && matches!(&cur.peek_at(3).kind, TokenKind::Ident(role) if matches!(role.as_str(), "act" | "state"))
                && matches!(cur.peek_at(4).kind, TokenKind::Ident(_))
            {
                let map = legacy::parse(&mut cur, source)?;
                let declaration = (map.name.clone(), map.span);
                buffers.insert(map.name.clone(), map);
                declaration
            } else if cur.at_ident("kernel") {
                let map = value::parse(&mut cur)?;
                let declaration = (map.name.clone(), map.span);
                kernels.insert(map.name.clone(), map);
                declaration
            } else if cur.at_ident("fn") {
                let head = FunctionHead::parse(&mut cur)?;
                let declaration = (head.name.clone(), head.span);
                // Host functions take a borrowed device or an owned tensor first.
                if cur.at(&TokenKind::Amp) || cur.peek_next().kind == TokenKind::LBracket {
                    functions.push(function::parse(&mut cur, head)?);
                } else {
                    helpers.push(scalar::parse(&mut cur, head)?);
                }
                declaration
            } else {
                return Err(ParseError::new(
                    cur.peek().span,
                    "expected a kernel, graph, type alias or function",
                ));
            };
            if let Some(first) = declarations.insert(name.clone(), span) {
                return Err(ParseError::new(
                    span,
                    format!("duplicate declaration `{name}`, first declared at {first}"),
                ));
            }
        }

        let resolver = resolve::Resolver::new(&kernels, &buffers, &helpers, &functions)?;
        let kernels = resolver.lower_maps(kernels)?;
        let mut graphs = BTreeMap::new();
        for (span, def) in definitions {
            let graph = graph::Graph::check(&def, span, &kernels)?;
            graphs.insert(def.name.clone(), graph);
            graph_items.push((span, graph::format_graph(def)));
        }
        let (stages, flow, selected) =
            compose::resolve(&functions, &kernels, &buffers, &graphs, &resolver, entry)?;
        let inputs = selected.inputs.clone();
        let counts = selected.counts.iter().map(|(s, _)| s.clone()).collect();
        let scalars = selected.scalars.iter().map(|(s, _)| s.clone()).collect();
        Ok(Self {
            integer: None,
            graph_items,
            maps: kernels.into_values().collect(),
            buffers: buffers.into_values().collect(),
            functions,
            helpers,
            stages,
            flow,
            counts,
            inputs,
            scalars,
        })
    }

    /// Typed integer entry, with its own stages and scalar ABI.
    #[must_use]
    pub fn integer(&self) -> Option<&IntegerProgram> {
        self.integer.as_deref()
    }

    /// Entry outputs in tuple order.
    #[must_use]
    pub fn outputs(&self) -> &[OutputShape] {
        &self.flow.outputs
    }

    /// f32 dispatch sites in source order after helper inlining. A dynamic entry
    /// can execute each site zero or more times. See [`Self::flow`].
    #[must_use]
    pub fn stages(&self) -> &[HostIr] {
        &self.stages
    }

    /// Whether this entry requires explicit row and column dimensions.
    #[must_use]
    pub fn is_matrix(&self) -> bool {
        self.inputs[0].columns.is_some()
    }

    /// Whether the entry binds a pair of matrices on three independent axes.
    #[must_use]
    pub fn is_matmul(&self) -> bool {
        function::product_axes(&self.inputs).is_some()
    }

    /// Tensor argument order for `run_with`.
    #[must_use]
    pub fn inputs(&self) -> &[TensorInput] {
        &self.inputs
    }

    /// Scalar argument order for `run_with`.
    #[must_use]
    pub fn scalars(&self) -> &[String] {
        &self.scalars
    }

    /// Trailing u32 arguments in declaration order.
    #[must_use]
    pub fn counts(&self) -> &[String] {
        &self.counts
    }

    /// Structured operations for dynamic entries. Static entries use the linear pipeline.
    #[must_use]
    pub fn flow(&self) -> Option<&Flow> {
        self.flow.dynamic.then_some(&self.flow)
    }

    /// Last syntactic f32 dispatch. Dynamic programs can return without any dispatch.
    /// Use `stages()` and `flow()` when inspecting such programs.
    ///
    /// # Panics
    /// Panics for integer entries and entries without dispatch sites.
    #[must_use]
    pub fn ir(&self) -> &HostIr {
        self.stages
            .last()
            .expect("entry contains no dispatch sites")
    }

    /// Executor selected for the last syntactic dispatch.
    ///
    /// # Panics
    /// Panics if the entry contains no dispatch sites.
    #[must_use]
    pub fn device(&self) -> Device {
        self.integer()
            .and_then(|p| p.stages().last())
            .map_or_else(|| self.ir().device(), IntegerStage::device)
    }

    /// Name of the last syntactic kernel.
    ///
    /// # Panics
    /// Panics if the entry contains no dispatch sites.
    #[must_use]
    pub fn kernel_name(&self) -> &str {
        self.integer()
            .and_then(|p| p.stages().last())
            .map_or_else(|| self.ir().kernel_name(), IntegerStage::name)
    }

    /// Scalar IR of the last syntactic kernel.
    ///
    /// # Panics
    /// Panics for integer entries and entries without dispatch sites.
    #[must_use]
    pub fn kernel(&self) -> &ScalarKernelSpec {
        self.ir().kernel()
    }

    /// Compile every stage for the CPU interpreter, preserving dynamic arguments.
    /// For device selection, use `laminar_runtime::host::HostExecutable::compile`.
    pub fn compile(&self) -> anyhow::Result<Executable> {
        Executable::compile(self)
    }

    /// Emit a standalone Rust entry for a CPU-only sequence.
    /// Unsupported placements and invalid lowerings fail before emitting source.
    pub fn emit_rust(&self) -> anyhow::Result<String> {
        if let Some(program) = self.integer() {
            return program.emit_rust();
        }
        for stage in self.stages() {
            stage.lower_cpu()?;
        }
        anyhow::ensure!(
            !self.flow.requires_gpu(),
            "standalone CPU Rust does not support GPU discovery or placement"
        );
        rust::emit(self)
    }
}

impl fmt::Display for HostProgram {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if let Some(program) = self.integer() {
            return program.fmt(f);
        }
        let mut items: Vec<(Span, &dyn fmt::Display)> = self
            .maps
            .iter()
            .map(|map| (map.span, map as &dyn fmt::Display))
            .chain(
                self.graph_items
                    .iter()
                    .map(|(span, item)| (*span, item as &dyn fmt::Display)),
            )
            .chain(
                self.buffers
                    .iter()
                    .map(|map| (map.span, &map.canonical as &dyn fmt::Display)),
            )
            .chain(
                self.functions
                    .iter()
                    .map(|func| (func.span, func as &dyn fmt::Display)),
            )
            .chain(
                self.helpers
                    .iter()
                    .map(|helper| (helper.span, helper as &dyn fmt::Display)),
            )
            .collect();
        items.sort_unstable_by_key(|(span, _)| (span.line, span.col));
        for (index, (_, item)) in items.into_iter().enumerate() {
            if index > 0 {
                writeln!(f)?;
            }
            writeln!(f, "{item}")?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod topology_tests {
    use super::CpuInfo;

    #[test]
    fn native_labels_and_ranks_are_independent() -> Result<(), String> {
        let mut info = CpuInfo {
            parallelism: 2,
            logical_cpus: None,
            physical_cores: None,
            classes: Vec::new(),
            supports_affinity: false,
            has_core_topology: false,
        };
        info.read_levels(|key| {
            Some(
                match key {
                    "hw.nperflevels" => "4",
                    "hw.perflevel0.name" => "New Tier",
                    "hw.perflevel1.name" | "hw.perflevel2.name" => "Performance",
                    "hw.perflevel0.physicalcpu" => "3",
                    _ => return None,
                }
                .to_owned(),
            )
        });
        assert_eq!(info.classes.len(), 4);
        assert_eq!(info.class("Performance").count(), 2);
        assert_eq!(info.fastest()?[0].name.as_deref(), Some("New Tier"));
        assert_eq!(info.classes[0].physical_cores, Some(3));
        assert_eq!(info.classes[3].name, None);
        info.classes[1].rank = Some(0);
        assert_eq!(info.fastest()?.len(), 2);
        info.classes[2].rank = None;
        assert!(info.fastest().is_err());
        Ok(())
    }
}
