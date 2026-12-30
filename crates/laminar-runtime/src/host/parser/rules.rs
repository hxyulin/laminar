//! Version 32 checks rewrites and tuning spaces. Rewrites use the numbered names
//! and dimension table of [`super::typecheck`]. Tuning spaces are sent as text.

use std::collections::BTreeSet;

use laminar_core::{
    dsl::{TuneIssue, TuneSpace, TuneValue},
    lang::{
        DimExpr, GraphAttrValue, RewriteCmpOp, RewriteDef, RewriteGuard, RewriteParamType,
        parser::{
            OperatorRule as Rule, PatternOp, PatternStep, RewriteIssue, RewriteTypes, RuleDecision,
            RuleRequest, guard_comparisons, pattern_steps,
        },
    },
};

use super::{
    ParseError, START, WordExecutable, invalid,
    typecheck::{Encoder, difference, halves, inferred, size, symbol},
    validate_identifier,
};

/// Tag of a call that is not a pattern operator.
const UNKNOWN: u32 = PatternOp::CastQuant as u32 + 1;

impl WordExecutable {
    /// Check a rewrite and infer the types in its patterns, or check a tuning space.
    pub fn check_rules(&self, request: RuleRequest<'_>) -> Result<RuleDecision, ParseError> {
        match request {
            RuleRequest::Rewrite(rewrite) => {
                let mut encoder = Encoder::default();
                encode_rewrite(rewrite, &mut encoder)?;
                let reply = self.run_parser(&encoder.finish([255, 85, 0], &[])?)?;
                let (issue, mut payload) = header(&reply, 0)?;
                let mut values = Vec::new();
                while !payload.is_empty() {
                    values.push(inferred(&mut payload, &encoder.dims)?);
                }
                let issue = rewrite_issue(issue, &encoder.names())?;
                Ok(RuleDecision::Rewrite(RewriteTypes { values, issue }))
            }
            RuleRequest::Tune(tune) => {
                let reply = self.run_parser(&encode_tune(tune)?)?;
                match header(&reply, 1)? {
                    (issue, []) => Ok(RuleDecision::Tune(tune_issue(issue)?)),
                    _ => Err(invalid("unexpected tuning space data")),
                }
            }
        }
    }
}

fn header(reply: &[u32], op: u32) -> Result<([usize; 5], &[u32]), ParseError> {
    match reply {
        [32, tag, code, site, a, b, detail, payload @ ..] if *tag == op => Ok((
            [*code, *site, *a, *b, *detail].map(|word| word as usize),
            payload,
        )),
        _ => Err(invalid("invalid rule checking header")),
    }
}

/// Collect all names in order, so that the smallest number is the first name.
fn names<'a>(rewrite: &'a RewriteDef, steps: &[PatternStep<'a>]) -> BTreeSet<&'a str> {
    fn dimension<'a>(dim: &'a DimExpr, names: &mut BTreeSet<&'a str>) {
        match dim {
            DimExpr::Const(_) => {}
            DimExpr::Sym(name) => {
                names.insert(name);
            }
            DimExpr::Add(a, b)
            | DimExpr::Sub(a, b)
            | DimExpr::Mul(a, b)
            | DimExpr::Div(a, b)
            | DimExpr::CeilDiv(a, b) => {
                dimension(a, names);
                dimension(b, names);
            }
        }
    }
    let mut names = BTreeSet::new();
    for param in &rewrite.params {
        names.insert(param.name.as_str());
        if let RewriteParamType::Tensor { ty, .. } = &param.ty {
            for dim in &ty.shape {
                dimension(dim, &mut names);
            }
        }
    }
    for step in steps {
        match step {
            PatternStep::Variable(name) => {
                names.insert(name);
            }
            PatternStep::Attributes { dims, .. } => {
                for (_, dim) in dims {
                    dimension(dim, &mut names);
                }
            }
            PatternStep::Call { .. } => {}
        }
    }
    names
}

fn encode_rewrite<'a>(
    rewrite: &'a RewriteDef,
    encoder: &mut Encoder<'a>,
) -> Result<(), ParseError> {
    let mut steps = pattern_steps(&rewrite.lhs);
    let split = steps.len();
    steps.extend(pattern_steps(&rewrite.rhs));
    for name in names(rewrite, &steps) {
        encoder.symbol(name)?;
    }
    encoder.body.extend(halves(rewrite.max_abs_tol.to_bits()));
    encoder.count(rewrite.params.len())?;
    for param in &rewrite.params {
        let name = encoder.symbol(&param.name)?;
        if let RewriteParamType::Tensor { ty, .. } = &param.ty {
            encoder.body.extend([name, 1]);
            encoder.shape(ty.dtype, &ty.shape)?;
        } else {
            encoder.body.extend([name, 0, 0, 0, 0]);
        }
    }
    encoder.count(split)?;
    encoder.count(steps.len())?;
    for step in steps {
        let words = match step {
            PatternStep::Variable(name) => [0, encoder.symbol(name)?, 0, 0, 0],
            PatternStep::Attributes { dims, .. } => {
                let first = size(encoder.dims.len())?;
                encoder.dims.extend(dims.iter().map(|(_, dim)| dim));
                [1, first, size(dims.len())?, 0, 0]
            }
            PatternStep::Call { op, args, attrs } => {
                let encoding = |key| match attrs.get(key) {
                    Some(GraphAttrValue::Encoding(encoding)) => *encoding as u32 + 1,
                    _ => 0,
                };
                let op = PatternOp::from_name(op).map_or(UNKNOWN, |op| op as u32);
                [2, op, size(args)?, encoding("out_dtype"), encoding("dtype")]
            }
        };
        encoder.body.extend(words);
    }
    let comparisons = guard_comparisons(rewrite.guard.as_ref());
    encoder.count(comparisons.len())?;
    for comparison in comparisons {
        let words = guard(comparison, encoder)?;
        encoder.body.extend(words);
    }
    Ok(())
}

fn guard<'a>(
    comparison: &'a RewriteGuard,
    encoder: &mut Encoder<'a>,
) -> Result<[u32; 4], ParseError> {
    Ok(match comparison {
        RewriteGuard::MaxAbsErrLe(tolerance) => {
            let [low, high] = halves(tolerance.to_bits());
            [0, low, high, 0]
        }
        RewriteGuard::DtypeCmp { var, eq, dtype } => {
            [1, encoder.symbol(var)?, u32::from(!eq), *dtype as u32]
        }
        RewriteGuard::RankCmp { var, op, rank } => {
            let op = match op {
                RewriteCmpOp::Eq => 0,
                RewriteCmpOp::Ne => 1,
                RewriteCmpOp::Lt => 2,
                RewriteCmpOp::Le => 3,
                RewriteCmpOp::Gt => 4,
                RewriteCmpOp::Ge => 5,
            };
            // No type has this many dimensions, so clamping keeps the result.
            let rank = u32::try_from(*rank).unwrap_or(u32::MAX);
            [2, encoder.symbol(var)?, op, rank]
        }
        RewriteGuard::And(..) | RewriteGuard::Or(..) => {
            return Err(ParseError::new(START, "expected a single guard comparison"));
        }
    })
}

/// Decode `[code, site, a, b, detail]`. Unused words must be zero.
fn rewrite_issue(issue: [usize; 5], names: &[&str]) -> Result<Option<RewriteIssue>, ParseError> {
    use RewriteIssue as I;

    Ok(Some(match issue {
        [0, 0, 0, 0, 0] => return Ok(None),
        [1, 0, 0, 0, 0] => I::Tolerance,
        [2, 0, a, 0, 0] => I::DuplicateParam(a),
        [3, 0, a, 0, 0] => I::EmptyShape(a),
        [4, 0, step, 0, 0] => I::UnboundTensor(step),
        [5, 0, step, attribute, name] => I::UnboundSymbol {
            step,
            attribute,
            name: symbol(name, names)?,
        },
        [6, rule, step, 0, 0] => {
            let rule = match rule {
                0 => Rule::Args,
                1 => Rule::Rank,
                2 => Rule::Hidden,
                4 => Rule::Attribute,
                6 => Rule::Unknown,
                _ => return Err(invalid("invalid pattern rule")),
            };
            I::Rule(step, rule)
        }
        [7, actual, step, expected, detail] => I::Operands {
            step,
            actual,
            expected,
            mismatch: difference(detail)?,
        },
        [8, 0, 0, 0, name] => I::UnboundResult(symbol(name, names)?),
        [9, 0, a, 0, 0] => I::GuardTolerance(a),
        [10, 0, a, 0, 0] => I::GuardUnbound(a),
        [11, 0, a, 0, 0] => I::GuardContradiction(a),
        [12, 0, 0, 0, detail] => I::Result(difference(detail)?),
        _ => return Err(invalid("invalid rewrite error")),
    }))
}

fn text(input: &mut Vec<u8>, name: &str) -> Result<(), ParseError> {
    validate_identifier(name, START)?;
    input.extend(name.bytes().chain([0]));
    Ok(())
}

fn value(input: &mut Vec<u8>, value: &TuneValue) -> Result<(), ParseError> {
    match value {
        TuneValue::Int(value) => input.extend(format!("i{value}\0").bytes()),
        TuneValue::Bool(value) => input.extend(format!("b{value}\0").bytes()),
        TuneValue::Ident(name) => {
            input.push(b'n');
            text(input, name)?;
        }
    }
    Ok(())
}

fn encode_tune(tune: &TuneSpace) -> Result<Vec<u8>, ParseError> {
    let mut input = vec![255, 85, 1];
    for param in &tune.params {
        input.push(1);
        if param.name.trim().is_empty() {
            input.push(0);
        } else {
            text(&mut input, &param.name)?;
        }
        for item in &param.values {
            input.push(2);
            value(&mut input, item)?;
        }
        input.push(3);
        match &param.default {
            Some(default) => value(&mut input, default)?,
            None => input.push(0),
        }
    }
    for constraint in &tune.constraints {
        let (names, properties) = constraint.references();
        input.push(4);
        for name in names {
            input.extend([5, b'n']);
            text(&mut input, &name)?;
        }
        for property in properties {
            input.push(6);
            text(&mut input, &property)?;
        }
    }
    input.push(0);
    Ok(input)
}

fn tune_issue(issue: [usize; 5]) -> Result<Result<(), TuneIssue>, ParseError> {
    use TuneIssue as I;

    Ok(Err(match issue {
        [0, 0, 0, 0, 0] => return Ok(Ok(())),
        [1, 0, a, 0, 0] => I::EmptyName(a),
        [2, 0, a, 0, 0] => I::DuplicateParam(a),
        [3, 0, a, 0, 0] => I::NoValues(a),
        [4, 0, a, 0, 0] => I::DefaultOutsideValues(a),
        [5, 0, constraint, name, 0] => I::UnknownIdentifier { constraint, name },
        [6, 0, constraint, property, 0] => I::UnknownTarget {
            constraint,
            property,
        },
        _ => return Err(invalid("invalid tuning space error")),
    }))
}
