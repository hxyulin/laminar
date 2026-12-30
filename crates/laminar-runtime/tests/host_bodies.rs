//! Version 33 checks the bodies of scalar kernels.
use std::collections::BTreeSet;

use laminar_core::dsl::{
    ArgRole, MemLayout, QuantEncoding as Q, ScalarBinaryOp, ScalarBound as Bound, ScalarDomain,
    ScalarExpr as E, ScalarIndex, ScalarKernelSpec, ScalarReduceOp, ScalarStmt as S, ScalarUnaryOp,
    TileParam,
};

mod parser_support;
#[path = "parser_support/random.rs"]
mod random;
use parser_support::{PARSER, compile};
use random::Random;

const BUFFERS: [&str; 5] = ["x", "y", "count", "half", "x"];
/// Buffers, grid names and undeclared names in the place of a variable.
const STRANGE: [&str; 5] = ["b", "x", "grid_rows", "grid_groups", "undefined"];

/// Names and buffers are drawn from small sets, so that most of them resolve.
struct Bodies {
    random: Random,
    rows: bool,
}

impl Bodies {
    fn name(&mut self) -> String {
        let name = if self.random.one_in(60) {
            self.random.pick(&STRANGE)
        } else if self.rows {
            self.random.pick(&["n", "m", "r", "c", "a"])
        } else {
            self.random.pick(&["n", "m", "i", "a"])
        };
        name.to_owned()
    }

    fn buffer(&mut self) -> String {
        let name = if self.random.one_in(60) {
            self.random.pick(&["n", "undefined"])
        } else {
            self.random.pick(&BUFFERS)
        };
        name.to_owned()
    }

    fn target(&mut self, usual: &str) -> String {
        if self.random.one_in(15) {
            self.buffer()
        } else {
            usual.to_owned()
        }
    }

    fn index(&mut self) -> ScalarIndex {
        let pairs = if self.rows { 2 } else { 80 };
        if self.random.one_in(pairs) {
            ScalarIndex::Idx2(Box::new(self.expr(0)), Box::new(self.expr(0)))
        } else {
            ScalarIndex::Idx1(Box::new(self.expr(1)))
        }
    }

    fn expr(&mut self, depth: usize) -> E {
        let reductions = if self.rows { 12 } else { 80 };
        if depth > 0 && self.random.one_in(reductions) {
            use ScalarReduceOp::{Max, Mean, Min, Sum};
            return E::Reduce {
                op: self.random.pick(&[Sum, Max, Min, Mean]),
                expr: Box::new(self.expr(depth - 1)),
            };
        }
        let choice = self.random.below(if depth == 0 { 4 } else { 10 });
        let mut next = || Box::new(self.expr(depth - 1));
        match choice {
            0 => E::Int(3),
            4 => E::Unary {
                op: ScalarUnaryOp::Neg,
                expr: next(),
            },
            5 => E::Binary {
                op: ScalarBinaryOp::Add,
                lhs: next(),
                rhs: next(),
            },
            6 => E::Clamp {
                x: next(),
                lo: next(),
                hi: next(),
            },
            7 => E::Fma {
                a: next(),
                b: next(),
                c: next(),
            },
            8 => E::Select {
                cond: next(),
                then_val: next(),
                else_val: next(),
            },
            9 => E::Load {
                buf: self.buffer(),
                index: self.index(),
            },
            _ => E::Var(self.name()),
        }
    }

    fn bound(&mut self) -> Bound {
        match self.random.below(6) {
            0 => Bound::Lit(8),
            1 => Bound::GridX,
            2 => Bound::Expr(Box::new(E::Binary {
                op: ScalarBinaryOp::Mul,
                lhs: Box::new(E::Var(
                    self.random.pick(&["n", "grid_rows", "grid_groups"]).into(),
                )),
                rhs: Box::new(self.expr(1)),
            })),
            _ if self.random.one_in(30) => Bound::Param(self.random.pick(&STRANGE).into()),
            _ => Bound::Param(self.random.pick(&["n", "m"]).into()),
        }
    }

    fn block(&mut self, depth: usize) -> Vec<S> {
        (0..=self.random.below(3))
            .map(|_| self.statement(depth))
            .collect()
    }

    fn statement(&mut self, depth: usize) -> S {
        let name = self.random.pick(&["a", "b", "n", "x"]).to_owned();
        match self.random.below(if depth == 0 { 6 } else { 9 }) {
            0 => S::Let {
                name,
                expr: self.expr(2),
            },
            1 => S::LetMut {
                name,
                expr: self.expr(2),
            },
            2 if self.random.one_in(3) => S::Assign {
                name,
                expr: self.expr(1),
            },
            3 => S::AtomicAdd {
                buf: self.target("count"),
                index: self.index(),
                value: self.expr(1),
            },
            6 => S::If {
                cond: self.expr(1),
                then_stmts: self.block(depth - 1),
                else_stmts: self.block(depth - 1),
            },
            7 => S::For {
                var: name,
                bound: self.bound(),
                body: self.block(depth - 1),
            },
            8 if self.rows || self.random.one_in(10) => S::Once {
                body: self.block(depth - 1),
            },
            _ => S::Store {
                buf: self.target("y"),
                index: self.index(),
                value: self.expr(2),
            },
        }
    }

    fn spec(&mut self) -> ScalarKernelSpec {
        self.rows = self.random.one_in(2);
        let mut params = vec![
            buffer("x", ArgRole::ActivationIn, Q::Bf16),
            buffer("y", ArgRole::Output, Q::F32),
            buffer(
                "count",
                ArgRole::State,
                self.random.pick(&[Q::F32, Q::U32, Q::I32]),
            ),
            buffer("half", ArgRole::Output, Q::F16),
            scalar("n"),
            scalar("m"),
        ];
        if self.random.one_in(40) {
            let name = self.random.pick(&["x", "n", "y"]);
            params.push(if self.random.one_in(2) {
                scalar(name)
            } else {
                buffer(name, ArgRole::Output, Q::F32)
            });
        }
        let domain = if self.rows {
            let mut axes = ["r", "c"];
            if self.random.one_in(40) {
                axes = ["r", "r"];
            }
            let grouped = self.random.one_in(3);
            let group = if self.random.one_in(15) {
                self.random.pick(&["r", "c"])
            } else {
                "g"
            };
            ScalarDomain::ReduceRows {
                group_var: grouped.then(|| group.to_owned()),
                groups_bound: grouped.then(|| self.bound()),
                row_var: axes[0].to_owned(),
                rows_bound: self.bound(),
                col_var: axes[1].to_owned(),
                cols_bound: self.bound(),
            }
        } else {
            ScalarDomain::Map {
                var: "i".to_owned(),
                bound: self.bound(),
            }
        };
        let mut stmts = vec![S::LetMut {
            name: "a".to_owned(),
            expr: E::Int(1),
        }];
        stmts.extend(self.block(2));
        ScalarKernelSpec {
            params,
            domain,
            stmts,
        }
    }
}

fn buffer(name: &str, role: ArgRole, encoding: Q) -> TileParam {
    TileParam::Buffer {
        name: name.to_owned(),
        role,
        encoding,
        read_only: role == ArgRole::ActivationIn,
        layout: MemLayout::RowMajor,
        shape: None,
    }
}

fn scalar(name: &str) -> TileParam {
    TileParam::Scalar {
        name: name.to_owned(),
        encoding: Q::U32,
    }
}

#[test]
fn seeded_bodies_match_rust() -> anyhow::Result<()> {
    let parser = compile(PARSER)?;
    let mut bodies = Bodies {
        random: Random(33),
        rows: false,
    };
    let mut seen = BTreeSet::new();
    let mut valid = 0;
    for case in 0..6000 {
        let spec = bodies.spec();
        let expected = spec.check();
        assert_eq!(
            parser.check_scalar(&spec)?,
            expected,
            "case {case}: {spec:#?}"
        );
        match expected {
            Ok(()) => valid += 1,
            Err(issue) => {
                // Keep the variant and the first operand of an issue, but no names.
                let text = format!("{issue:?}");
                seen.insert(text.split(['"', '{']).next().unwrap_or_default().to_owned());
            }
        }
    }
    // Every issue occurs, with each operator, bound and kind of write.
    assert_eq!(seen.len(), 27, "{seen:#?}");
    assert!(valid > 2000, "{valid}");
    Ok(())
}

#[test]
fn scopes_restore_names_and_mutability() -> anyhow::Result<()> {
    use laminar_core::lang::parser::parse_module_unresolved;

    let parser = compile(PARSER)?;
    // Parse a valid kernel for its parameters, then replace the statements.
    let source =
        "kernel k(act x: f32, out y: f32, param n: u32) { map i in 0..n { y[i] = x[i]; } }";
    let module = parse_module_unresolved(source, None)?;
    let laminar_core::dsl::KernelBody::BlockKernel(block) = &module.kernels[0].body else {
        anyhow::bail!("expected a scalar kernel");
    };
    let spec = block.scalar_source().expect("a scalar body");
    let int = |name: &str| S::Let {
        name: name.to_owned(),
        expr: E::Int(1),
    };
    let mutable = |name: &str| S::LetMut {
        name: name.to_owned(),
        expr: E::Int(1),
    };
    let assign = |name: &str, from: &str| S::Assign {
        name: name.to_owned(),
        expr: E::Var(from.to_owned()),
    };
    let repeat = |var: &str, body: Vec<S>| S::For {
        var: var.to_owned(),
        bound: Bound::Param("n".to_owned()),
        body,
    };
    for (stmts, valid) in [
        // A nested binding hides the outer one until its scope closes.
        (
            vec![mutable("a"), repeat("j", vec![int("a")]), assign("a", "n")],
            true,
        ),
        (
            vec![mutable("a"), repeat("j", vec![int("a"), assign("a", "n")])],
            false,
        ),
        (
            vec![int("a"), repeat("j", vec![mutable("a")]), assign("a", "n")],
            false,
        ),
        // A loop index is immutable and ends with the loop.
        (
            vec![mutable("a"), repeat("a", vec![assign("a", "n")])],
            false,
        ),
        (
            vec![mutable("a"), repeat("a", vec![]), assign("a", "n")],
            true,
        ),
        (
            vec![mutable("a"), repeat("j", vec![]), assign("a", "j")],
            false,
        ),
        // Repeated bindings in one scope are undone together.
        (
            vec![
                mutable("a"),
                repeat("j", vec![int("a"), int("a"), mutable("a")]),
                assign("a", "a"),
            ],
            true,
        ),
        (vec![mutable("a"), int("a"), assign("a", "n")], false),
        // An assignment is checked before its value.
        (
            vec![mutable("a"), repeat("j", vec![assign("a", "j")])],
            true,
        ),
    ] {
        let spec = ScalarKernelSpec {
            stmts,
            ..spec.clone()
        };
        let result = parser.check_scalar(&spec)?;
        assert_eq!(result, spec.check(), "{:?}", spec.stmts);
        assert_eq!(result.is_ok(), valid, "{:?}", spec.stmts);
    }
    Ok(())
}
