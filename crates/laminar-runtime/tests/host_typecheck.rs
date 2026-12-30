//! Version 31 checks the types of graphs and intrinsic kernels.
use std::{
    cell::RefCell,
    collections::{BTreeMap, BTreeSet},
};

use laminar_core::{
    dsl::{
        ArgRole, CustomKernelOp, KernelArgSpec, KernelBody, KernelBuilder, KernelProgram,
        MemLayout, QuantEncoding as Q,
    },
    lang::{
        DimExpr, DimParam, GraphAttrValue, GraphDef, GraphParam, GraphStmt, LamModule, TensorType,
        parser::{CheckDecision, TypeChecker},
        typecheck_module, typecheck_module_with,
    },
};

mod parser_support;
use parser_support::{PARSER, compile};

type Outcome = Result<Vec<String>, String>;

fn outcome(module: &LamModule, checker: Option<&TypeChecker<'_>>) -> Outcome {
    match typecheck_module_with(module, checker) {
        Ok(graphs) => Ok(graphs
            .iter()
            .map(|graph| format!("{:?} {:?}", graph.env, graph.defaults))
            .collect()),
        Err(err) => Err(err.to_string()),
    }
}

/// Drop positions, so that a set of issues shows which kinds occurred.
fn kind(decision: &CheckDecision) -> String {
    let text = match decision {
        CheckDecision::Graph(types) => format!("graph {:?}", types.issue),
        CheckDecision::Kernel(result) => format!("kernel {result:?}"),
    };
    let text: String = text.chars().filter(|c| !c.is_ascii_digit()).collect();
    match text.split_once('"') {
        Some((head, _)) => head.to_owned(),
        None => text,
    }
}

/// A graph that adds `a` and `b`, which needs equivalent dimensions.
fn sum(a: &DimExpr, b: &DimExpr, params: &[DimParam]) -> LamModule {
    let input = |name: &str, dim: &DimExpr| GraphParam {
        name: name.to_owned(),
        role: ArgRole::ActivationIn,
        ty: TensorType::new(vec![dim.clone()], Q::F32),
        type_alias: None,
        role_from_alias: false,
    };
    let mut module = empty_graph(params.to_vec());
    module.graphs[0].inputs = vec![input("a", a), input("b", b)];
    module.graphs[0].stmts = vec![GraphStmt {
        bindings: vec![("c".to_owned(), None)],
        binding_type_refs: Vec::new(),
        op: "add".to_owned(),
        args: vec!["a".to_owned(), "b".to_owned()],
        attrs: BTreeMap::new(),
        bin_sugar: None,
    }];
    module
}

fn empty_graph(dim_params: Vec<DimParam>) -> LamModule {
    LamModule {
        graphs: vec![GraphDef {
            name: "g".to_owned(),
            doc: String::new(),
            dim_params,
            inputs: Vec::new(),
            outputs: Vec::new(),
            output_type_refs: Vec::new(),
            type_aliases: Vec::new(),
            stmts: Vec::new(),
            return_values: Vec::new(),
        }],
        ..LamModule::default()
    }
}

#[test]
fn dimension_arithmetic_covers_all_64_bits() -> anyhow::Result<()> {
    let parser = compile(PARSER)?;
    let checker: &TypeChecker<'_> = &|request| parser.check_types(request);
    let mut random = Random(64);
    let mut evaluated = 0;
    for case in 0..3000 {
        // Vary the width so that quotients, carries and overflow all occur.
        let mut size = || random.next() >> random.below(64);
        let (mut a, b) = (size(), size());
        if case % 3 == 0 {
            a = a.checked_div(b).unwrap_or(a).saturating_mul(b);
        }
        let params = [("A", a), ("B", b)].map(|(name, value)| DimParam {
            name: name.to_owned(),
            default: Some(value.max(1)),
        });
        // Defaults keep the operation symbolic. Constants fold it.
        let operands = if random.one_in(2) {
            [DimExpr::sym("A"), DimExpr::sym("B")]
        } else {
            [DimExpr::Const(a), DimExpr::Const(b)]
        };
        let [lhs, rhs] = operands.map(Box::new);
        let dim = match case % 5 {
            0 => DimExpr::Add(lhs, rhs),
            1 => DimExpr::Sub(lhs, rhs),
            2 => DimExpr::Mul(lhs, rhs),
            3 => DimExpr::Div(lhs, rhs),
            _ => DimExpr::CeilDiv(lhs, rhs),
        };
        let defaults = params
            .iter()
            .map(|param| (param.name.clone(), param.default.unwrap()))
            .collect();
        let value = dim.eval(&defaults).ok();
        evaluated += usize::from(value.is_some());
        let value = value.unwrap_or_default();
        for other in [value, value ^ 1, value ^ (1 << random.below(64))] {
            let other = DimExpr::Const(other);
            let module = sum(&dim, &other, &params);
            assert_eq!(
                outcome(&module, Some(checker)),
                outcome(&module, None),
                "`{dim}` against `{other}` with {defaults:?}"
            );
        }
    }
    assert!(evaluated > 2000, "{evaluated} sizes have a value");
    Ok(())
}

struct Random(u64);

impl Random {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    fn below(&mut self, limit: usize) -> usize {
        (self.next() % limit as u64) as usize
    }

    fn pick<T: Clone>(&mut self, items: &[T]) -> T {
        items[self.below(items.len())].clone()
    }

    fn one_in(&mut self, chance: usize) -> bool {
        self.below(chance) == 0
    }

    fn dim(&mut self, depth: usize) -> DimExpr {
        if depth == 0 || !self.one_in(3) {
            let limits = [
                0,
                1,
                2,
                3,
                16,
                48,
                64,
                65_535,
                65_536,
                1 << 32,
                (1 << 32) - 1,
                (1 << 63) + 1,
                u64::MAX,
            ];
            return match self.below(8) {
                0 => DimExpr::Const(self.pick(&limits)),
                1 => DimExpr::Const(16),
                2 if self.one_in(12) => DimExpr::sym("Q"),
                _ => DimExpr::sym(self.pick(&["A", "B", "C", "D"])),
            };
        }
        let lhs = Box::new(self.dim(depth - 1));
        let rhs = Box::new(self.dim(depth - 1));
        match self.below(5) {
            0 => DimExpr::Add(lhs, rhs),
            1 => DimExpr::Sub(lhs, rhs),
            2 => DimExpr::Mul(lhs, rhs),
            3 => DimExpr::Div(lhs, rhs),
            _ => DimExpr::CeilDiv(lhs, rhs),
        }
    }

    fn encoding(&mut self) -> Q {
        if self.one_in(4) {
            return self.pick(&[Q::I32, Q::Nvfp4, Q::Mxfp8, Q::Int4G64, Q::Int4G32, Q::F64]);
        }
        self.pick(&[Q::F32, Q::F32, Q::F32, Q::Bf16])
    }

    fn ty(&mut self) -> TensorType {
        let rank = if self.one_in(40) {
            0
        } else {
            self.pick(&[1, 2, 2, 2, 3])
        };
        let shape = (0..rank).map(|_| self.dim(2)).collect();
        TensorType::new(shape, self.encoding())
    }

    fn params(&mut self) -> Vec<DimParam> {
        let defaults = [None, Some(16), Some(32), Some(64), Some(7), Some(1 << 40)];
        let mut params: Vec<_> = ["A", "B", "C", "D"]
            .iter()
            .map(|name| DimParam {
                name: (*name).to_owned(),
                default: self.pick(&defaults),
            })
            .collect();
        if self.one_in(60) {
            "A".clone_into(&mut params[2].name);
        }
        if self.one_in(60) {
            params[1].default = Some(0);
        }
        params
    }

    fn arg(&mut self, name: &str) -> KernelArgSpec {
        let ty = self.ty();
        KernelArgSpec {
            name: name.to_owned(),
            role: self.pick(&[
                ArgRole::ActivationIn,
                ArgRole::ReadOnlyWeight,
                ArgRole::Output,
            ]),
            encoding: ty.dtype,
            layout: MemLayout::RowMajor,
            read_only: false,
            shape: (!self.one_in(4)).then_some(ty.shape),
        }
    }

    fn kernel(&mut self, name: &str) -> KernelProgram {
        custom(name, |op| {
            op.dim_params = self.params();
            op.args = (0..self.below(4))
                .map(|i| self.arg(&format!("x{i}")))
                .collect();
            op.scalar_params = (0..self.below(3))
                .map(|i| ("u32".to_owned(), format!("n{i}")))
                .collect();
            if self.one_in(30) {
                op.scalar_params
                    .push(("u32".to_owned(), self.pick(&["x0", "n0"]).to_owned()));
            }
            if op.args.len() == 3 && self.one_in(20) {
                "x0".clone_into(&mut op.args[2].name);
            }
            if !self.one_in(3) {
                let mut grid = [self.dim(2), self.dim(1), DimExpr::Const(1)];
                if self.one_in(4) {
                    grid[2] = DimExpr::sym(self.pick(&["n0", "n1"]));
                }
                op.grid_sym = Some(grid);
            }
        })
    }

    fn statement(&mut self, index: usize, values: &[(String, TensorType)]) -> GraphStmt {
        let (op, count, results) = self.pick(&[
            ("embed", 2, 1),
            ("rms_norm", 2, 1),
            ("linear", 2, 1),
            ("linear", 3, 1),
            ("lm_head", 2, 1),
            ("swiglu_linear", 3, 1),
            ("silu_mul", 2, 1),
            ("add", 2, 1),
            ("mul", 2, 1),
            ("gelu", 1, 1),
            ("all_reduce", 1, 1),
            ("cast_quant", 1, 1),
            ("rope", 2, 2),
            ("sdpa", 4, 1),
            ("qsa", 4, 1),
            ("gdn_recurrent", 2, 1),
            ("conv1d", 3, 1),
            ("moe_route", 2, 2),
            ("moe_experts", 5, 1),
            ("sample", 1, 1),
            ("k0", 1, 1),
            ("k1", 2, 2),
            ("missing", 1, 1),
        ]);
        let count = if self.one_in(30) {
            self.below(6)
        } else {
            count
        };
        let mut args: Vec<_> = (0..count).map(|_| self.pick(values).0).collect();
        if count > 0 && self.one_in(40) {
            "undefined".clone_into(&mut args[count - 1]);
        }
        let results = if self.one_in(30) {
            self.below(3)
        } else {
            results
        };
        let bindings = (0..results)
            .map(|i| {
                let name = if self.one_in(40) {
                    self.pick(values).0
                } else {
                    format!("v{index}_{i}")
                };
                (name, self.one_in(20).then(|| self.ty()))
            })
            .collect();
        let mut attrs = BTreeMap::new();
        for key in ["dtype", "out_dtype"] {
            if !self.one_in(4) {
                attrs.insert(key.to_owned(), GraphAttrValue::Encoding(self.encoding()));
            }
        }
        for key in ["top_k", "out_dim"] {
            if !self.one_in(4) {
                attrs.insert(key.to_owned(), GraphAttrValue::Dim(self.dim(2)));
            }
        }
        if self.one_in(20) {
            let value = GraphAttrValue::Bool(true);
            attrs.insert(self.pick(&["top_k", "dtype"]).to_owned(), value);
        }
        GraphStmt {
            bindings,
            binding_type_refs: Vec::new(),
            op: op.to_owned(),
            args,
            attrs,
            bin_sugar: None,
        }
    }

    /// Prefer valid statements, so that errors also occur late in a graph.
    fn graph(&mut self, kernels: &[KernelProgram]) -> LamModule {
        let mut module = empty_graph(self.params());
        module.kernels = kernels.to_vec();
        let mut types: Vec<TensorType> = Vec::new();
        for _ in 0..3 + self.below(5) {
            // Related shapes let operators with several operands succeed.
            let ty = match types.last() {
                Some(ty) if self.one_in(2) => {
                    let mut ty = ty.clone();
                    ty.shape.reverse();
                    ty.dtype = self.encoding();
                    if self.one_in(3) {
                        ty.shape.truncate(1);
                    }
                    ty
                }
                _ => self.ty(),
            };
            types.push(ty);
        }
        let mut values: Vec<_> = types
            .into_iter()
            .enumerate()
            .map(|(i, ty)| (format!("i{i}"), ty))
            .collect();
        if self.one_in(50) {
            "i0".clone_into(&mut values[1].0);
        }
        let input = |(name, ty): &(String, TensorType)| GraphParam {
            name: name.clone(),
            role: ArgRole::ActivationIn,
            ty: ty.clone(),
            type_alias: None,
            role_from_alias: false,
        };
        module.graphs[0].inputs = values.iter().map(input).collect();
        for index in 0..self.below(6) {
            let mut attempts = if self.one_in(8) { 1 } else { 40 };
            loop {
                let stmt = self.statement(index, &values);
                module.graphs[0].stmts.push(stmt);
                attempts -= 1;
                match typecheck_module(&module) {
                    Ok(graphs) => {
                        values = graphs[0].env.clone().into_iter().collect();
                        break;
                    }
                    Err(_) if attempts == 0 => return module,
                    Err(_) => module.graphs[0].stmts.pop(),
                };
            }
        }
        for _ in 0..self.below(3) {
            let (name, ty) = self.pick(&values);
            let graph = &mut module.graphs[0];
            graph.return_values.push(name);
            graph.outputs.push(ty);
        }
        let output = self.ty();
        let graph = &mut module.graphs[0];
        match self.below(16) {
            0 => graph.outputs.push(output),
            1 => graph.return_values.push("undefined".to_owned()),
            2 => {
                graph.outputs.push(output);
                graph.return_values.push("undefined".to_owned());
            }
            3 | 4 => {
                graph.outputs.push(output);
                graph.return_values.push("i0".to_owned());
            }
            _ => {}
        }
        module
    }
}

fn custom(name: &str, build: impl FnOnce(&mut CustomKernelOp)) -> KernelProgram {
    let mut program = KernelBuilder::custom(name, name).build();
    let KernelBody::Custom(op) = &mut program.body else {
        panic!("expected an intrinsic kernel, found {:?}", program.body);
    };
    build(op);
    program
}

fn buffer(name: &str, role: ArgRole, encoding: Q, shape: Option<Vec<DimExpr>>) -> KernelArgSpec {
    KernelArgSpec {
        name: name.to_owned(),
        role,
        encoding,
        layout: MemLayout::RowMajor,
        read_only: false,
        shape,
    }
}

fn callees() -> [KernelProgram; 2] {
    [
        custom("k0", |op| {
            op.args = vec![
                buffer("x", ArgRole::ActivationIn, Q::F32, None),
                buffer("y", ArgRole::Output, Q::Bf16, None),
            ];
        }),
        custom("k1", |op| {
            op.dim_params = vec![DimParam {
                name: "A".to_owned(),
                default: None,
            }];
            op.args = vec![
                buffer("ids", ArgRole::Output, Q::I32, None),
                buffer("a", ArgRole::ReadOnlyWeight, Q::F32, None),
                buffer(
                    "w",
                    ArgRole::Output,
                    Q::F32,
                    Some(vec![DimExpr::sym("A"), DimExpr::Const(4)]),
                ),
                buffer("b", ArgRole::ActivationIn, Q::Bf16, None),
            ];
        }),
    ]
}

#[test]
fn seeded_graphs_and_kernels_match_rust() -> anyhow::Result<()> {
    let parser = compile(PARSER)?;
    let seen = RefCell::new(BTreeSet::new());
    let checker: &TypeChecker<'_> = &|request| {
        let decision = parser.check_types(request)?;
        seen.borrow_mut().insert(kind(&decision));
        Ok(decision)
    };
    let callees = callees();
    let mut random = Random(31);
    for case in 0..6000 {
        let module = if case % 3 == 0 {
            LamModule {
                kernels: vec![random.kernel("k")],
                ..LamModule::default()
            }
        } else {
            random.graph(&callees)
        };
        let expected = outcome(&module, None);
        assert_eq!(
            outcome(&module, Some(checker)),
            expected,
            "case {case}: {module:#?}"
        );
    }
    // All issues except the rule for empty operands, which needs a kernel that
    // `typecheck_module` rejects first. The wire tests cover it.
    let seen = seen.into_inner();
    assert_eq!(seen.len(), 43, "{seen:#?}");
    Ok(())
}
