//! Version 32 checks rewrites and tuning spaces.
use std::{
    cell::RefCell,
    collections::{BTreeMap, BTreeSet},
};

use laminar_core::{
    dsl::{
        ArgRole, KernelBuilder, KernelProgram, QuantEncoding as Q, TuneBinOp, TuneConstraint,
        TuneExpr, TuneParam, TuneSpace, TuneValue,
    },
    lang::{
        Checkers, DimExpr, GraphAttrValue, LamModule, PatternExpr, RewriteCmpOp, RewriteDef,
        RewriteGuard, RewriteParam, RewriteParamType, TensorType,
        parser::{RuleChecker, RuleDecision},
        typecheck_module, typecheck_module_with,
    },
};

mod parser_support;
#[path = "parser_support/random.rs"]
mod random;
#[path = "parser_support/random_types.rs"]
mod random_types;
use parser_support::{PARSER, compile};
use random::Random;

fn outcome(module: &LamModule, rules: Option<&RuleChecker<'_>>) -> Result<(), String> {
    let checkers = Checkers {
        types: None,
        rules,
        specs: None,
    };
    match typecheck_module_with(module, checkers) {
        Ok(_) => Ok(()),
        Err(err) => Err(err.to_string()),
    }
}

/// Drop positions and names, so that a set of issues shows which kinds occurred.
fn kind(decision: &RuleDecision) -> String {
    let text = match decision {
        RuleDecision::Rewrite(types) => format!("rewrite {:?}", types.issue),
        RuleDecision::Tune(result) => format!("tune {result:?}"),
    };
    let text: String = text.chars().filter(|c| !c.is_ascii_digit()).collect();
    match text.split_once('"') {
        Some((head, _)) => head.to_owned(),
        None => text,
    }
}

const TOLERANCES: [f64; 7] = [
    0.0,
    -0.0,
    1e-6,
    f64::MAX,
    f64::MIN_POSITIVE,
    1.5,
    f64::EPSILON,
];
const BAD_TOLERANCES: [f64; 5] = [
    f64::NAN,
    f64::INFINITY,
    f64::NEG_INFINITY,
    -1.0,
    -f64::MIN_POSITIVE,
];

type Tensors = Vec<(String, TensorType)>;

impl Random {
    fn tolerance(&mut self) -> f64 {
        if self.one_in(30) {
            self.pick(&BAD_TOLERANCES)
        } else {
            self.pick(&TOLERANCES)
        }
    }

    fn pattern(&mut self, depth: usize, tensors: &Tensors) -> PatternExpr {
        if depth == 0 || self.one_in(4) {
            let name = if self.one_in(60) {
                self.pick(&["flag", "undefined"]).to_owned()
            } else {
                self.pick(tensors).0
            };
            return PatternExpr::Var(name);
        }
        let (op, count) = self.pick(&[
            ("add", 2),
            ("sub", 2),
            ("mul", 2),
            ("silu_mul", 2),
            ("swiglu", 2),
            ("neg", 1),
            ("silu", 1),
            ("gelu", 1),
            ("rms_norm", 2),
            ("post_norm_add_rmsnorm", 3),
            ("post_norm_add_rmsnorm", 4),
            ("linear", 2),
            ("linear", 3),
            ("lm_head", 2),
            ("swiglu_linear", 3),
            ("cast_quant", 1),
            ("unsupported", 1),
        ]);
        let count = if self.one_in(30) {
            self.below(6)
        } else {
            count
        };
        let args = (0..count)
            .map(|_| self.pattern(depth - 1, tensors))
            .collect();
        let mut attrs = BTreeMap::new();
        for key in ["dtype", "out_dtype"] {
            if !self.one_in(4) {
                attrs.insert(key.to_owned(), GraphAttrValue::Encoding(self.encoding()));
            }
        }
        for key in ["k", "bias"] {
            if self.one_in(6) {
                let dim = match self.below(8) {
                    0 => DimExpr::sym("flag"),
                    1 => DimExpr::sym("undefined"),
                    _ => self.dim(2),
                };
                attrs.insert(key.to_owned(), GraphAttrValue::Dim(dim));
            }
        }
        PatternExpr::Call {
            op: op.to_owned(),
            args,
            attrs,
        }
    }

    fn guard(&mut self, depth: usize, tensors: &Tensors) -> RewriteGuard {
        if depth > 0 && self.one_in(2) {
            let a = Box::new(self.guard(depth - 1, tensors));
            let b = Box::new(self.guard(depth - 1, tensors));
            return if self.one_in(2) {
                RewriteGuard::And(a, b)
            } else {
                RewriteGuard::Or(a, b)
            };
        }
        let (mut var, ty) = self.pick(tensors);
        if self.one_in(20) {
            self.pick(&["flag", "missing"]).clone_into(&mut var);
        }
        match self.below(3) {
            0 => RewriteGuard::MaxAbsErrLe(self.tolerance()),
            1 => {
                let dtype = if self.one_in(4) {
                    self.encoding()
                } else {
                    ty.dtype
                };
                let eq = (dtype == ty.dtype) != self.one_in(8);
                RewriteGuard::DtypeCmp { var, eq, dtype }
            }
            _ => RewriteGuard::RankCmp {
                var,
                op: self.pick(&[
                    RewriteCmpOp::Eq,
                    RewriteCmpOp::Ne,
                    RewriteCmpOp::Lt,
                    RewriteCmpOp::Le,
                    RewriteCmpOp::Gt,
                    RewriteCmpOp::Ge,
                ]),
                rank: self.pick(&[ty.rank(), ty.rank(), 0, 1, 2, 3, usize::MAX]),
            },
        }
    }

    /// Prefer patterns that have a type, so that errors also occur late.
    fn rewrite(&mut self) -> LamModule {
        let mut params = Vec::new();
        let mut tensors: Tensors = Vec::new();
        for i in 0..2 + self.below(4) {
            // Weights that fit an earlier operand let larger patterns succeed.
            let ty = match tensors.last() {
                Some((_, ty)) if !ty.shape.is_empty() && !self.one_in(3) => {
                    let last = ty.shape[ty.rank() - 1].clone();
                    let shape = match self.below(3) {
                        0 => vec![last],
                        1 => vec![self.dim(1), last],
                        _ => ty.shape.clone(),
                    };
                    TensorType::new(shape, ty.dtype)
                }
                _ => self.ty(),
            };
            tensors.push((format!("x{i}"), ty));
        }
        if self.one_in(60) {
            "x0".clone_into(&mut tensors[1].0);
        }
        for (name, ty) in &tensors {
            params.push(RewriteParam {
                name: name.clone(),
                ty: RewriteParamType::Tensor {
                    role: ArgRole::ActivationIn,
                    ty: ty.clone(),
                },
            });
        }
        let ty = self.pick(&[RewriteParamType::Bool, RewriteParamType::Scalar(Q::F32)]);
        params.push(RewriteParam {
            name: "flag".to_owned(),
            ty,
        });
        let mut rewrite = RewriteDef {
            name: "r".to_owned(),
            doc: String::new(),
            params,
            lhs: PatternExpr::Var(tensors[0].0.clone()),
            rhs: PatternExpr::Var(tensors[0].0.clone()),
            guard: None,
            max_abs_tol: self.tolerance(),
        };
        let mut attempts = if self.one_in(4) { 1 } else { 30 };
        while attempts > 0 {
            attempts -= 1;
            let lhs = self.pattern(3, &tensors);
            // An equal pattern reaches the checks after both sides.
            let rhs = if self.one_in(2) {
                lhs.clone()
            } else {
                self.pattern(3, &tensors)
            };
            (rewrite.lhs, rewrite.rhs) = (lhs, rhs);
            let module = LamModule {
                rewrites: vec![rewrite.clone()],
                ..LamModule::default()
            };
            if typecheck_module(&module).is_ok() {
                break;
            }
        }
        if self.one_in(2) {
            rewrite.guard = Some(self.guard(2, &tensors));
        }
        LamModule {
            rewrites: vec![rewrite],
            ..LamModule::default()
        }
    }

    fn value(&mut self) -> TuneValue {
        match self.below(5) {
            0 => TuneValue::Bool(self.one_in(2)),
            1 => TuneValue::Ident(self.pick(&["warp", "block", "true", "i1", "b"]).to_owned()),
            _ => TuneValue::Int(self.pick(&[0, 1, 2, 12, -1, i64::MIN, i64::MAX])),
        }
    }

    fn expression(&mut self, depth: usize) -> TuneExpr {
        if depth > 0 && !self.one_in(3) {
            let op = self.pick(&[TuneBinOp::Add, TuneBinOp::And, TuneBinOp::Ge]);
            let lhs = self.expression(depth - 1);
            return TuneExpr::binary(op, lhs, self.expression(depth - 1));
        }
        match self.below(8) {
            0 => TuneExpr::lit(self.value()),
            1 | 2 => TuneExpr::target_prop(self.pick(&["tma", "id", "arch", "max_smem"])),
            3 if self.one_in(4) => TuneExpr::target_prop(self.pick(&["tm", "tmas", "threads"])),
            4 if self.one_in(4) => {
                TuneExpr::param(self.pick(&["warpx", "thread", "tma", "i2", "minus"]))
            }
            _ => TuneExpr::param(self.pick(&["knob", "warp", "threads", "smem", "size", "i1"])),
        }
    }

    fn tune(&mut self) -> LamModule {
        let mut names = ["knob", "size", "warp", "i1"].map(str::to_owned).to_vec();
        names.truncate(1 + self.below(4));
        if names.len() > 1 && self.one_in(20) {
            self.pick(&["knob", "", " \t"]).clone_into(&mut names[1]);
        }
        let params = names
            .into_iter()
            .map(|name| {
                let count = if self.one_in(20) {
                    0
                } else {
                    1 + self.below(4)
                };
                let values: Vec<_> = (0..count).map(|_| self.value()).collect();
                let default = match values.first() {
                    Some(value) if self.one_in(2) => Some(value.clone()),
                    _ if self.one_in(8) => Some(self.value()),
                    _ => None,
                };
                TuneParam {
                    name,
                    values,
                    default,
                }
            })
            .collect();
        let constraints = (0..self.below(4))
            .map(|_| TuneConstraint::new(self.expression(2)))
            .collect();
        tuned(TuneSpace {
            params,
            constraints,
        })
    }
}

fn tuned(space: TuneSpace) -> LamModule {
    let mut kernel: KernelProgram = KernelBuilder::custom("k", "k").build();
    kernel.tune_space = Some(space);
    LamModule {
        kernels: vec![kernel],
        ..LamModule::default()
    }
}

#[test]
fn seeded_rewrites_and_tuning_spaces_match_rust() -> anyhow::Result<()> {
    let parser = compile(PARSER)?;
    let seen = RefCell::new(BTreeSet::new());
    let checker: &RuleChecker<'_> = &|request| {
        let decision = parser.check_rules(request)?;
        seen.borrow_mut().insert(kind(&decision));
        Ok(decision)
    };
    let mut random = Random(32);
    for case in 0..6000 {
        let module = if case % 3 == 0 {
            random.tune()
        } else {
            random.rewrite()
        };
        let expected = outcome(&module, None);
        assert_eq!(
            outcome(&module, Some(checker)),
            expected,
            "case {case}: {module:#?}"
        );
    }
    // Every rewrite and tuning issue occurs, and success for both.
    let seen = seen.into_inner();
    assert_eq!(seen.len(), 28, "{seen:#?}");
    Ok(())
}

#[test]
fn every_builtin_tuning_name_is_known() -> anyhow::Result<()> {
    use laminar_core::dsl::{KNOWN_SCHEDULE_FIELDS, KNOWN_TARGET_PROPS};

    let parser = compile(PARSER)?;
    let checker: &RuleChecker<'_> = &|request| parser.check_rules(request);
    let check = |expr| {
        let module = tuned(TuneSpace {
            params: Vec::new(),
            constraints: vec![TuneConstraint::new(expr)],
        });
        let result = outcome(&module, Some(checker));
        assert_eq!(result, outcome(&module, None));
        result
    };
    for name in KNOWN_SCHEDULE_FIELDS {
        assert_eq!(check(TuneExpr::param(*name)), Ok(()), "{name}");
        // The two lists are separate, and only whole names match.
        assert!(check(TuneExpr::target_prop(*name)).is_err(), "{name}");
        assert!(check(TuneExpr::param(format!("{name}_"))).is_err());
        assert!(check(TuneExpr::param(&name[..name.len() - 1])).is_err());
    }
    for name in KNOWN_TARGET_PROPS {
        assert_eq!(check(TuneExpr::target_prop(*name)), Ok(()), "{name}");
        assert!(check(TuneExpr::param(*name)).is_err(), "{name}");
    }
    Ok(())
}
