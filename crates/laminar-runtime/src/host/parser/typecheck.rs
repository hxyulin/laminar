//! Version 31 checks the types of graphs and intrinsic kernels. Names become
//! numbers and every shape is a range in one table of postfix dimensions.

use std::collections::BTreeMap;

use laminar_core::{
    dsl::{ArgRole, CustomKernelOp, KernelAbi, QuantEncoding},
    lang::{
        DimExpr, DimParam, GraphAttrValue, GraphDef, GraphStmt, TensorType,
        parser::{
            CheckDecision, CheckRequest, GraphIssue, GraphOp, GraphTypes, KernelIssue, MatchSite,
            OperatorRule as Rule, TypeMismatch, TypeSite,
        },
    },
};

use super::{ParseError, START, WordExecutable, invalid};

/// Tag of a call that is not a builtin operator.
const CUSTOM: u32 = GraphOp::Sample as u32 + 1;

/// Encodings in declaration order, which is also their number on the wire.
const ENCODINGS: [QuantEncoding; 16] = [
    QuantEncoding::F64,
    QuantEncoding::F32,
    QuantEncoding::Bf16,
    QuantEncoding::F16,
    QuantEncoding::Fp8E4m3,
    QuantEncoding::Int8,
    QuantEncoding::Mxfp8,
    QuantEncoding::Nvfp4,
    QuantEncoding::Int4G32,
    QuantEncoding::Int4G64,
    QuantEncoding::U8,
    QuantEncoding::U16,
    QuantEncoding::I32,
    QuantEncoding::U32,
    QuantEncoding::I64,
    QuantEncoding::U64,
];

impl WordExecutable {
    /// Check a graph or an intrinsic kernel and infer the types in a graph.
    pub fn check_types(&self, request: CheckRequest<'_>) -> Result<CheckDecision, ParseError> {
        let one = DimExpr::Const(1);
        let mut encoder = Encoder::default();
        let (op, params) = match request {
            CheckRequest::Graph(graph, abis) => {
                if abis.len() != graph.stmts.len() {
                    return Err(ParseError::new(START, "wrong number of kernel interfaces"));
                }
                // Scalar results refer to a constant at a fixed position.
                encoder.dims.push(&one);
                encoder.graph(graph, abis)?;
                (0, &graph.dim_params)
            }
            CheckRequest::Kernel(kernel) => {
                encoder.kernel(kernel)?;
                (1, &kernel.dim_params)
            }
        };
        let input = encoder.finish([255, 84, op], params)?;
        let reply = self.run_parser(&input)?;
        let [31, tag, code, site, a, b, detail, payload @ ..] = reply.as_slice() else {
            return Err(invalid("invalid type checking header"));
        };
        if *tag != u32::from(op) {
            return Err(invalid("invalid type checking request"));
        }
        let issue = [*code, *site, *a, *b, *detail].map(|word| word as usize);
        let names = encoder.names();
        match request {
            CheckRequest::Graph(..) => Ok(CheckDecision::Graph(GraphTypes {
                values: values(payload, &encoder.dims)?,
                issue: graph_issue(issue, &names)?,
            })),
            CheckRequest::Kernel(_) if payload.is_empty() => {
                Ok(CheckDecision::Kernel(kernel_issue(issue, &names)?))
            }
            CheckRequest::Kernel(_) => Err(invalid("unexpected kernel types")),
        }
    }
}

#[derive(Default)]
pub(super) struct Encoder<'a> {
    pub body: Vec<u32>,
    pub dims: Vec<&'a DimExpr>,
    symbols: BTreeMap<&'a str, u32>,
}

pub(super) fn size(value: usize) -> Result<u32, ParseError> {
    u32::try_from(value).map_err(|_| ParseError::new(START, "definition is too large to check"))
}

/// Split a 64-bit size into its low and high words.
pub(super) fn halves(value: u64) -> [u32; 2] {
    [value as u32, (value >> 32) as u32]
}

impl<'a> Encoder<'a> {
    pub fn symbol(&mut self, name: &'a str) -> Result<u32, ParseError> {
        let next = size(self.symbols.len())?;
        Ok(*self.symbols.entry(name).or_insert(next))
    }

    fn named(&mut self, name: &'a str) -> Result<(), ParseError> {
        let symbol = self.symbol(name)?;
        self.body.push(symbol);
        Ok(())
    }

    pub fn count(&mut self, count: usize) -> Result<(), ParseError> {
        self.body.push(size(count)?);
        Ok(())
    }

    pub fn shape(&mut self, dtype: QuantEncoding, shape: &'a [DimExpr]) -> Result<(), ParseError> {
        let words = [dtype as u32, size(shape.len())?, size(self.dims.len())?];
        self.body.extend(words);
        self.dims.extend(shape);
        Ok(())
    }

    /// Encode a shape that may be missing, after a flag.
    fn optional(
        &mut self,
        dtype: QuantEncoding,
        shape: Option<&'a [DimExpr]>,
    ) -> Result<(), ParseError> {
        self.body.push(u32::from(shape.is_some()));
        self.shape(dtype, shape.unwrap_or_default())
    }

    fn ty(&mut self, ty: &'a TensorType) -> Result<(), ParseError> {
        self.shape(ty.dtype, &ty.shape)
    }

    fn graph(
        &mut self,
        graph: &'a GraphDef,
        abis: &'a [Option<KernelAbi>],
    ) -> Result<(), ParseError> {
        self.count(graph.inputs.len())?;
        for input in &graph.inputs {
            self.named(&input.name)?;
            self.ty(&input.ty)?;
        }
        self.count(graph.outputs.len())?;
        for ty in &graph.outputs {
            self.ty(ty)?;
        }
        self.count(graph.stmts.len())?;
        for (stmt, abi) in graph.stmts.iter().zip(abis) {
            self.statement(stmt, abi.as_ref())?;
        }
        self.count(graph.return_values.len())?;
        for name in &graph.return_values {
            self.named(name)?;
        }
        Ok(())
    }

    fn statement(
        &mut self,
        stmt: &'a GraphStmt,
        abi: Option<&'a KernelAbi>,
    ) -> Result<(), ParseError> {
        self.body
            .push(GraphOp::from_name(&stmt.op).map_or(CUSTOM, |op| op as u32));
        for key in ["out_dtype", "dtype"] {
            self.body.push(match stmt.attrs.get(key) {
                Some(GraphAttrValue::Encoding(encoding)) => *encoding as u32 + 1,
                _ => 0,
            });
        }
        for key in ["out_dim", "top_k"] {
            let position = match stmt.attrs.get(key) {
                Some(GraphAttrValue::Dim(dim)) => {
                    self.dims.push(dim);
                    size(self.dims.len())?
                }
                _ => 0,
            };
            self.body.push(position);
        }
        self.count(stmt.args.len())?;
        for name in &stmt.args {
            self.named(name)?;
        }
        self.count(stmt.bindings.len())?;
        for (name, annotation) in &stmt.bindings {
            self.named(name)?;
            let (dtype, shape) = annotation.as_ref().map_or((ENCODINGS[0], None), |ty| {
                (ty.dtype, Some(ty.shape.as_slice()))
            });
            self.optional(dtype, shape)?;
        }
        let Some(abi) = abi else {
            self.body.push(0);
            return Ok(());
        };
        self.count(abi.buffers().count() + 1)?;
        for arg in abi.buffers() {
            self.body.push(u32::from(arg.role == ArgRole::Output));
            // The flag follows the encoding here.
            self.body.push(arg.encoding as u32);
            self.body.push(u32::from(arg.shape.is_some()));
            let shape = arg.shape.as_deref().unwrap_or_default();
            self.count(shape.len())?;
            self.count(self.dims.len())?;
            self.dims.extend(shape);
        }
        Ok(())
    }

    fn kernel(&mut self, kernel: &'a CustomKernelOp) -> Result<(), ParseError> {
        self.count(kernel.args.len())?;
        for arg in &kernel.args {
            self.named(&arg.name)?;
            self.optional(arg.encoding, arg.shape.as_deref())?;
        }
        self.count(kernel.scalar_params.len())?;
        for (_, name) in &kernel.scalar_params {
            self.named(name)?;
        }
        if let Some(grid) = &kernel.grid_sym {
            self.count(self.dims.len() + 1)?;
            self.dims.extend(grid);
        } else {
            self.body.push(0);
        }
        Ok(())
    }

    fn postfix(&mut self, dim: &'a DimExpr, out: &mut Vec<u32>) -> Result<(), ParseError> {
        let (tag, a, b) = match dim {
            DimExpr::Const(value) => {
                let [low, high] = halves(*value);
                out.extend([0, low, high]);
                return Ok(());
            }
            DimExpr::Sym(name) => {
                out.extend([1, self.symbol(name)?, 0]);
                return Ok(());
            }
            DimExpr::Add(a, b) => (2, a, b),
            DimExpr::Sub(a, b) => (3, a, b),
            DimExpr::Mul(a, b) => (4, a, b),
            DimExpr::Div(a, b) => (5, a, b),
            DimExpr::CeilDiv(a, b) => (6, a, b),
        };
        self.postfix(a, out)?;
        self.postfix(b, out)?;
        out.extend([tag, 0, 0]);
        Ok(())
    }

    /// Encode the header, names, parameters and dimensions before the body.
    pub fn finish(
        &mut self,
        header: [u8; 3],
        params: &'a [DimParam],
    ) -> Result<Vec<u8>, ParseError> {
        let mut head = vec![0, size(params.len())?];
        for param in params {
            let [low, high] = halves(param.default.unwrap_or_default());
            let symbol = self.symbol(&param.name)?;
            head.extend([symbol, u32::from(param.default.is_some()), low, high]);
        }
        head.push(size(self.dims.len())?);
        for index in 0..self.dims.len() {
            let start = head.len();
            head.push(0);
            self.postfix(self.dims[index], &mut head)?;
            head[start] = size((head.len() - start - 1) / 3)?;
        }
        head[0] = size(self.symbols.len())?;
        let mut input = header.to_vec();
        input.extend(head.iter().chain(&self.body).flat_map(|w| w.to_le_bytes()));
        Ok(input)
    }

    /// Names in the order of their numbers.
    pub fn names(&self) -> Vec<&'a str> {
        let mut names: Vec<_> = self.symbols.iter().map(|(name, id)| (*id, *name)).collect();
        names.sort_unstable();
        names.into_iter().map(|(_, name)| name).collect()
    }
}

fn values(mut payload: &[u32], dims: &[&DimExpr]) -> Result<Vec<Vec<TensorType>>, ParseError> {
    let mut statements = Vec::new();
    while let [count, rest @ ..] = payload {
        payload = rest;
        let types = (0..*count).map(|_| inferred(&mut payload, dims));
        statements.push(types.collect::<Result<_, _>>()?);
    }
    Ok(statements)
}

/// Take one inferred type from the front of a reply.
pub(super) fn inferred(payload: &mut &[u32], dims: &[&DimExpr]) -> Result<TensorType, ParseError> {
    let [dtype, rank, rest @ ..] = *payload else {
        return Err(invalid("invalid inferred type count"));
    };
    let (shape, rest) = rest
        .split_at_checked(*rank as usize)
        .ok_or_else(|| invalid("invalid inferred type count"))?;
    *payload = rest;
    let dtype = *ENCODINGS
        .get(*dtype as usize)
        .ok_or_else(|| invalid("invalid inferred encoding"))?;
    let shape = shape
        .iter()
        .map(|&index| dims.get(index as usize).map(|&dim| dim.clone()))
        .collect::<Option<Vec<_>>>()
        .ok_or_else(|| invalid("invalid inferred dimension"))?;
    Ok(TensorType::new(shape, dtype))
}

pub(super) fn symbol(id: usize, names: &[&str]) -> Result<String, ParseError> {
    let name = names.get(id).ok_or_else(|| invalid("invalid name number"));
    name.map(|&name| name.to_owned())
}

/// Decode `[code, site, a, b, detail]`. Unused words must be zero.
fn graph_issue(issue: [usize; 5], names: &[&str]) -> Result<Option<GraphIssue>, ParseError> {
    use GraphIssue as I;

    let type_site = |site, a, b| {
        Ok(match (site, b) {
            (0, 0) => TypeSite::Input(a),
            (1, 0) => TypeSite::Output(a),
            (2, _) => TypeSite::Binding(a, b),
            _ => return Err(invalid("invalid type position")),
        })
    };
    Ok(Some(match issue {
        [0, 0, 0, 0, 0] => return Ok(None),
        [1, 0, a, 0, 0] => I::DuplicateDim(a),
        [2, 0, a, 0, 0] => I::ZeroDefault(a),
        [3, 0, a, 0, 0] => I::DuplicateInput(a),
        [4, site, a, b, 0] => I::EmptyShape(type_site(site, a, b)?),
        [5, site, a, b, name] => I::Undeclared(type_site(site, a, b)?, symbol(name, names)?),
        [6, 0, stmt, arg, 0] => I::UndefinedValue { stmt, arg },
        [7, rule, stmt, 0, detail] => {
            let rule = match (rule, detail) {
                (0, 0) => Rule::Args,
                (1, 0) => Rule::Rank,
                (2, 0) => Rule::Hidden,
                (3, 0) => Rule::Empty,
                (4, 0) => Rule::Attribute,
                (5, 0) => Rule::ExpertTypes,
                (6, 0) => Rule::Unknown,
                (7, 0) => Rule::KernelArgs,
                (8, input) => Rule::KernelDtype(input),
                _ => return Err(invalid("invalid operator rule")),
            };
            I::Rule(stmt, rule)
        }
        [8, 0, stmt, 0, 0] => I::BindingCount(stmt),
        [9, site, a, b, detail] => {
            let site = match (site, b) {
                (2, _) => MatchSite::Binding(a, b),
                (3, 0) => MatchSite::Operands(a),
                (4, 0) => MatchSite::Return(a),
                _ => return Err(invalid("invalid mismatch position")),
            };
            I::Mismatch(site, difference(detail)?)
        }
        [10, 0, stmt, binding, 0] => I::DuplicateBinding { stmt, binding },
        [11, 0, 0, 0, 0] => I::ReturnArity,
        [12, 0, a, 0, 0] => I::UndefinedReturn(a),
        _ => return Err(invalid("invalid graph type error")),
    }))
}

/// Decode the first difference between two types.
pub(super) fn difference(detail: usize) -> Result<TypeMismatch, ParseError> {
    Ok(match detail {
        0 => return Err(invalid("invalid type mismatch")),
        1 => TypeMismatch::Dtype,
        2 => TypeMismatch::Rank,
        dim => TypeMismatch::Dim(dim - 3),
    })
}

fn kernel_issue(issue: [usize; 5], names: &[&str]) -> Result<Result<(), KernelIssue>, ParseError> {
    use KernelIssue as I;

    Ok(Err(match issue {
        [0, 0, 0, 0, 0] => return Ok(Ok(())),
        [1, 0, a, 0, 0] => I::DuplicateDim(a),
        [2, 0, a, 0, 0] => I::ZeroDefault(a),
        [3, 0, a, 0, 0] => I::DuplicateArg(a),
        [4, 0, a, 0, 0] => I::EmptyShape(a),
        [5, 0, arg, dim, name] => I::Undeclared {
            arg,
            dim,
            name: symbol(name, names)?,
        },
        [13, 0, a, b, 0] => I::ZeroDim(a, b),
        [14, 0, a, 0, 0] => I::Indivisible(a),
        [15, 0, a, 0, 0] => I::DuplicateScalar(a),
        [16, 0, a, 0, name] => I::UndeclaredGrid(a, symbol(name, names)?),
        [17, 0, a, 0, 0] => I::ZeroGrid(a),
        _ => return Err(invalid("invalid kernel type error")),
    }))
}
