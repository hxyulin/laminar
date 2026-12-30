//! Rebuild device expressions using compiler-owned identifiers. Record the
//! corresponding scalar expression from the proved producer of each load.
use super::{
    AccessScope, B, BlockKind, Checker, E, Expr, Meaning, MemSpace, Op, Region, Result,
    ScalarBound, ScalarDomain, ScalarIndex, ScalarKernelSpec, ScalarStmt, ScalarType, value,
};
use crate::dsl::{
    QuantEncoding, TileParam,
    block_dsl::{load_f32, load_shared_f32, var},
};

impl Checker<'_> {
    pub(super) fn expression(&mut self, expr: &Expr, region: Region) -> Result<(Expr, Meaning)> {
        let invalid = "expected a checked f32 expression at the guarded coordinate";
        let (native, scalar, inputs, cost) = match expr {
            Expr::FloatLit(v, ScalarType::F32) if v.abs() <= f64::from(f32::MAX) => {
                if (region == Region::Step || self.term.is_some()) && *v != 0. {
                    return Err("the reduction and its output must preserve zero for empty tiles");
                }
                (expr.clone(), E::Float(*v), 0, 1)
            }
            Expr::Var(name) if self.term.is_some() && self.accumulator.as_ref() == Some(name) => {
                (var("acc"), E::Var("acc".into()), 3, 1)
            }
            Expr::Binary { op, lhs, rhs } => {
                let binary = match op {
                    Op::Add => B::Add,
                    Op::Sub => B::Sub,
                    Op::Mul => B::Mul,
                    Op::Max => B::Max,
                    _ => return Err(invalid),
                };
                let (left, a) = self.expression(lhs, region)?;
                let (right, b) = self.expression(rhs, region)?;
                (
                    left.bin(*op, right),
                    bin(binary, a.scalar, b.scalar),
                    a.inputs | b.inputs,
                    a.cost + b.cost + 1,
                )
            }
            Expr::Load {
                space: MemSpace::Global,
                elem_ty: ScalarType::F32,
                buf,
                index,
                ..
            } => {
                let slot = match region {
                    Region::Direct if self.coords.sig.inner.is_none() => 0,
                    Region::Left => 0,
                    Region::Right => 1,
                    _ => return Err("global load is not covered by the input guard"),
                };
                if self.coords.sig.inputs.get(slot) != Some(buf) {
                    return Err("global load has the wrong operand axes");
                }
                self.coords.check_index(index, region)?;
                let name = value::input_name(slot);
                (
                    load_f32(&name, region.index(self.coords.tile)),
                    E::Var(name),
                    1 << slot,
                    1,
                )
            }
            Expr::Load {
                space: MemSpace::Shared,
                elem_ty: ScalarType::F32,
                buf,
                index,
                ..
            } => {
                let slot = self.coords.linear(index)?.slot()?;
                let array = self.arrays.get_mut(buf).ok_or("unknown shared array")?;
                let writer = array
                    .writer
                    .as_mut()
                    .ok_or("shared read before initialization")?;
                if writer.epoch >= self.epoch {
                    return Err("shared read requires sync(cta, shared) after the writer");
                }
                if writer.slot.read(writer.region, region)? != slot {
                    return Err(
                        "shared read does not match the producer for every active coordinate",
                    );
                }
                writer.read = true;
                array.last_read = Some(self.epoch);
                self.dirty = true;
                return Ok((
                    load_shared_f32(&array.name, slot.expr(), AccessScope::CrossWarp),
                    writer.value.clone(),
                ));
            }
            _ => return Err(invalid),
        };
        if cost > 256 {
            return Err("shared expression exceeds the scalar expansion limit");
        }
        Ok((
            native,
            Meaning {
                scalar,
                inputs,
                cost,
            },
        ))
    }
}

fn bin(op: B, lhs: E, rhs: E) -> E {
    E::Binary {
        op,
        lhs: Box::new(lhs),
        rhs: Box::new(rhs),
    }
}

fn v(name: &str) -> E {
    E::Var(name.into())
}

fn bind_loads(expr: &mut E, kind: BlockKind) {
    match expr {
        E::Binary { lhs, rhs, .. } => {
            bind_loads(lhs, kind);
            bind_loads(rhs, kind);
        }
        E::Var(name) if name != "acc" => {
            let index = match kind {
                BlockKind::Matmul if name == "input" => bin(
                    B::Add,
                    bin(B::Mul, bin(B::Div, v("i"), v("cols")), v("inner")),
                    v("p"),
                ),
                BlockKind::Matmul => bin(
                    B::Add,
                    bin(B::Mul, v("p"), v("cols")),
                    bin(B::Rem, v("i"), v("cols")),
                ),
                BlockKind::Transpose => bin(
                    B::Add,
                    bin(B::Mul, bin(B::Rem, v("i"), v("rows")), v("cols")),
                    bin(B::Div, v("i"), v("rows")),
                ),
                _ => v("i"),
            };
            *expr = E::Load {
                buf: std::mem::take(name),
                index: ScalarIndex::Idx1(Box::new(index)),
            };
        }
        _ => {}
    }
}

pub(super) fn spec(kind: BlockKind, term: Option<E>, mut output: E) -> ScalarKernelSpec {
    bind_loads(&mut output, kind);
    if kind == BlockKind::Matrix {
        return value::lower(output, 1, 0);
    }
    let mut params = value::parameters(if term.is_some() { 2 } else { 1 }, 0, 1, true);
    let mut stmts = Vec::new();
    if let Some(mut term) = term {
        bind_loads(&mut term, kind);
        params.push(TileParam::Scalar {
            name: "inner".into(),
            encoding: QuantEncoding::U32,
        });
        stmts.push(ScalarStmt::LetMut {
            name: "acc".into(),
            expr: E::Float(0.),
        });
        stmts.push(ScalarStmt::For {
            var: "p".into(),
            bound: ScalarBound::Param("inner".into()),
            body: vec![ScalarStmt::Assign {
                name: "acc".into(),
                expr: bin(B::Add, v("acc"), term),
            }],
        });
    }
    stmts.push(ScalarStmt::Store {
        buf: "output".into(),
        index: value::current_index(),
        value: output,
    });
    ScalarKernelSpec {
        params,
        domain: ScalarDomain::Map {
            var: "i".into(),
            bound: ScalarBound::Expr(Box::new(bin(B::Mul, v("rows"), v("cols")))),
        },
        stmts,
    }
}
