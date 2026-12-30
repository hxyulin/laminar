//! Eliminate fixed lane-local storage by naming each write. Both the device
//! block and the Rust scalar form bind subsequent reads to the same version.
use super::super::{B, E, ParseError, ScalarKernelSpec, ScalarStmt, Signature, Span, U, value};
use crate::dsl::{
    BlockBinaryOp as Binary, BlockExpr as Expr, BlockUnaryOp as Unary, LaneStmt, MemSpace,
    ScalarType,
    block_dsl::{f32_lit, l_let_f32, var},
};

pub(super) fn check(
    body: &mut [LaneStmt],
    local: Option<(&str, usize)>,
    lane: &str,
    sig: &Signature,
    site: Span,
) -> Result<ScalarKernelSpec, ParseError> {
    let (array, len) = match local {
        Some((name, len @ 1..=64)) => (Some(name), len),
        Some(_) => {
            return Err(ParseError::new(
                site,
                "local array length must be in 1..=64",
            ));
        }
        None => (None, 0),
    };
    let [
        writes @ ..,
        LaneStmt::Store {
            space: MemSpace::Global,
            elem_ty: ScalarType::F32,
            buf,
            index,
            value,
            ..
        },
    ] = body
    else {
        return Err(ParseError::new(
            site,
            "expected one final guarded global f32 store",
        ));
    };
    if *buf != sig.output || *index != var(lane) {
        return Err(ParseError::new(
            site,
            format!("expected a store to {}[{lane}]", sig.output),
        ));
    }

    let mut reads = Reads {
        sig,
        site,
        lane,
        array,
        slots: vec![None; len],
        state: false,
    };
    let mut locals = Vec::with_capacity(writes.len());
    for (version, write) in writes.iter_mut().enumerate() {
        let LaneStmt::Store {
            space: MemSpace::Register,
            elem_ty: ScalarType::F32,
            buf,
            index,
            value,
            ..
        } = write
        else {
            return Err(ParseError::new(
                site,
                "only local f32 stores may precede the output store",
            ));
        };
        let slot = reads.slot(buf, index)?;
        // Check the RHS before publishing this definition. A self-update must
        // read the previous value, including its dependency on the old state.
        reads.state = false;
        let expr = reads.check(value)?;
        reads.slots[slot] = Some(Definition {
            version,
            state: reads.state,
        });
        let name = format!("local{version}");
        let rhs = std::mem::replace(value, f32_lit(0.0));
        *write = l_let_f32(name.clone(), rhs);
        locals.push(ScalarStmt::Let { name, expr });
    }

    reads.state = false;
    let result = reads.check(value)?;
    if sig.state_index.is_some() && !reads.state {
        return Err(ParseError::new(
            site,
            "state block must read the current state element",
        ));
    }
    *index = var("i");
    "output".clone_into(buf);
    let mut spec = value::lower(result, sig.inputs.len(), sig.scalars.len());
    spec.stmts.splice(0..0, locals);
    Ok(spec)
}

#[derive(Clone, Copy)]
struct Definition {
    version: usize,
    state: bool,
}

struct Reads<'a> {
    sig: &'a Signature,
    site: Span,
    lane: &'a str,
    array: Option<&'a str>,
    slots: Vec<Option<Definition>>,
    state: bool,
}

impl Reads<'_> {
    fn slot(&self, buf: &str, index: &Expr) -> Result<usize, ParseError> {
        if self.array != Some(buf) {
            return Err(ParseError::new(
                self.site,
                format!("unknown local array `{buf}`"),
            ));
        }
        let Expr::UIntLit(n, ScalarType::U32) = index else {
            return Err(ParseError::new(
                self.site,
                "local index must be a u32 literal",
            ));
        };
        usize::try_from(*n)
            .ok()
            .filter(|&i| i < self.slots.len())
            .ok_or_else(|| {
                ParseError::new(
                    self.site,
                    format!(
                        "index {n} is out of bounds for `{buf}` of length {}",
                        self.slots.len()
                    ),
                )
            })
    }

    fn check(&mut self, expr: &mut Expr) -> Result<E, ParseError> {
        let site = self.site;
        let unsupported = || ParseError::new(site, "expected a same-index f32 block expression");
        Ok(match expr {
            Expr::FloatLit(v, ScalarType::F32) if v.abs() <= f64::from(f32::MAX) => E::Float(*v),
            Expr::Var(name) => {
                let slot = self
                    .sig
                    .scalars
                    .iter()
                    .position(|s| s == name)
                    .ok_or_else(unsupported)?;
                *name = format!("capture{slot}");
                E::Var(name.clone())
            }
            Expr::Load {
                buf,
                index,
                space: MemSpace::Global,
                elem_ty: ScalarType::F32,
                ..
            } if **index == var(self.lane) => {
                let slot = self
                    .sig
                    .inputs
                    .iter()
                    .position(|s| s == buf)
                    .ok_or_else(unsupported)?;
                self.state |= self.sig.state_index == Some(slot);
                *buf = value::input_name(slot);
                **index = var("i");
                E::Load {
                    buf: buf.clone(),
                    index: value::current_index(),
                }
            }
            Expr::Load {
                buf,
                index,
                space: MemSpace::Register,
                elem_ty: ScalarType::F32,
                ..
            } => {
                let slot = self.slot(buf, index)?;
                let def = self.slots[slot].ok_or_else(|| {
                    ParseError::new(
                        site,
                        format!("read of `{buf}[{slot}]` before initialization"),
                    )
                })?;
                self.state |= def.state;
                let name = format!("local{}", def.version);
                *expr = var(&name);
                E::Var(name)
            }
            Expr::Binary { op, lhs, rhs } => E::Binary {
                op: match op {
                    Binary::Add => B::Add,
                    Binary::Mul => B::Mul,
                    Binary::Div => B::Div,
                    Binary::Max => B::Max,
                    _ => return Err(unsupported()),
                },
                lhs: Box::new(self.check(lhs)?),
                rhs: Box::new(self.check(rhs)?),
            },
            Expr::Unary { op, expr } => E::Unary {
                op: match op {
                    Unary::Neg => U::Neg,
                    Unary::Rsqrt => U::Rsqrt,
                    Unary::Silu => U::Silu,
                    _ => return Err(unsupported()),
                },
                expr: Box::new(self.check(expr)?),
            },
            _ => return Err(unsupported()),
        })
    }
}
