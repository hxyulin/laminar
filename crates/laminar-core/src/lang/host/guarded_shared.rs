//! Verify shared storage by tracking writers across barrier epochs. Only
//! operations proved safe here are rebuilt for the native block emitters.
use std::collections::{BTreeMap, BTreeSet};

use super::super::{B, E, ScalarBound, ScalarDomain, ScalarIndex, ScalarStmt};
use super::{BlockKind, ParseError, ScalarKernelSpec, Signature, Span, unique_names, value};
use crate::dsl::{
    BlockBinaryOp as Op, BlockExpr as Expr, BlockKernel, BlockStmt as Stmt, BlockType, ForStep,
    LaneStmt as Lane, MemSpace, ScalarType, SharedAlloc,
    block_dsl::{
        f32_lit, l_add_assign, l_assign, l_store_f32, l_store_shared_f32, lane_for, lane_pred,
        let_f32, let_u32, select, store_shared_f32, sync_cta, tid_x, tid_y, u32_lit,
        uniform_for_u32, var,
    },
    memory_model::AccessScope,
};

#[path = "shared_affine.rs"]
mod affine;
#[path = "shared_value.rs"]
mod expressions;
use affine::{Coordinates, Linear, Region, Slot};

type Error = &'static str;
type Result<T> = std::result::Result<T, Error>;

struct Write {
    epoch: usize,
    region: Region,
    slot: Slot,
    value: Meaning,
    read: bool,
}

struct Array {
    name: String,
    count: usize,
    writer: Option<Write>,
    last_read: Option<usize>,
}

// The source of each value is a checked logical matrix coordinate.
// Keep a bound on substitution when one phase uses a prior result twice.
#[derive(Clone)]
struct Meaning {
    scalar: E,
    inputs: u8,
    cost: usize,
}

struct Checker<'a> {
    coords: Coordinates<'a>,
    arrays: BTreeMap<String, Array>,
    names: BTreeSet<String>,
    epoch: usize,
    dirty: bool,
    accumulator: Option<String>,
    term: Option<E>,
    output: Option<(BlockKind, E)>,
}

pub(super) fn check(
    block: &mut BlockKernel,
    sig: &Signature,
    site: Span,
) -> std::result::Result<(BlockKind, ScalarKernelSpec), ParseError> {
    let [width, height, _] = block.launch.block_dim;
    if sig.state_index.is_some()
        || !sig.scalars.is_empty()
        || sig.columns.is_none()
        || (sig.inner.is_some() && width != height)
    {
        return Err(ParseError::new(
            site,
            "shared blocks require matrix inputs and a separate output, with square tiles for a contraction",
        ));
    }
    let mut checker = Checker {
        coords: Coordinates {
            sig,
            tile: [width, height],
            aliases: BTreeMap::new(),
        },
        arrays: BTreeMap::new(),
        names: BTreeSet::new(),
        epoch: 0,
        dirty: false,
        accumulator: None,
        term: None,
        output: None,
    };
    let mut offset = 0;
    for (i, array) in block.shared_allocs.iter_mut().enumerate() {
        if array.count == 0
            || array.count > 4096
            || offset + array.count * 4 > 16384
            || *array != SharedAlloc::new(&array.name, ScalarType::F32, array.count, offset)
        {
            return Err(ParseError::new(
                site,
                "expected disjoint contiguous f32 arrays within 16 KiB of shared storage",
            ));
        }
        offset += array.size_bytes();
        let name = format!("scratch{i}");
        let source = std::mem::replace(&mut array.name, name.clone());
        checker
            .name(&source)
            .map_err(|e| ParseError::new(site, e))?;
        checker.arrays.insert(
            source,
            Array {
                name,
                count: array.count,
                writer: None,
                last_read: None,
            },
        );
    }
    let mut lowered = vec![let_u32("tx", tid_x()), let_u32("ty", tid_y())];
    checker
        .sequence(&block.body, false, &mut lowered)
        .map_err(|e| ParseError::new(site, e))?;
    let mut distinct = unique_names(sig, site);
    for name in &checker.names {
        distinct(name)?;
    }
    let (kind, result) = checker
        .output
        .ok_or_else(|| ParseError::new(site, "expected one guarded output store"))?;
    if checker
        .arrays
        .values()
        .any(|a| !a.writer.as_ref().is_some_and(|w| w.read))
    {
        return Err(ParseError::new(
            site,
            "every shared array must have a writer and a consumer",
        ));
    }
    block.body = lowered;
    Ok((kind, expressions::spec(kind, checker.term, result)))
}

impl Checker<'_> {
    fn name(&mut self, name: &str) -> Result<()> {
        if !self.names.insert(name.to_owned()) {
            return Err("shared arrays, loop variables and local names must be distinct");
        }
        Ok(())
    }

    fn sequence(&mut self, body: &[Stmt], in_loop: bool, out: &mut Vec<Stmt>) -> Result<()> {
        for stmt in body {
            if self.output.is_some() {
                return Err("the global output must be the last statement");
            }
            match stmt {
                Stmt::Let { name, ty, expr } if *ty == BlockType::scalar(ScalarType::U32) => {
                    self.name(name)?;
                    let coord = self.coords.linear(expr)?;
                    self.coords.aliases.insert(name.clone(), coord);
                }
                Stmt::Let { name, ty, expr }
                    if !in_loop
                        && self.coords.sig.inner.is_some()
                        && self.accumulator.is_none()
                        && *ty == BlockType::scalar(ScalarType::F32)
                        && *expr == f32_lit(0.) =>
                {
                    self.name(name)?;
                    self.accumulator = Some(name.clone());
                    out.push(let_f32("acc", f32_lit(0.)));
                }
                Stmt::LanePredicated { cond, body } => {
                    self.store(cond, body, None, in_loop, out)?;
                }
                Stmt::LaneIf {
                    cond,
                    then_body,
                    else_body,
                } => self.store(cond, then_body, Some(else_body), in_loop, out)?,
                Stmt::Sync(_) if *stmt == sync_cta() && self.dirty => {
                    self.epoch += 1;
                    self.dirty = false;
                    out.push(sync_cta());
                }
                Stmt::Sync(_) => {
                    return Err(
                        "expected one unconditional sync(cta, shared) between shared phases",
                    );
                }
                Stmt::UniformFor {
                    var,
                    ty: ScalarType::U32,
                    start,
                    end,
                    step,
                    body,
                    unroll: None,
                } if !in_loop && *start == u32_lit(0) && *step == ForStep::Add(u32_lit(1)) => {
                    if self.coords.sig.inner.is_some() {
                        out.push(self.uniform_loop(var, end, body)?);
                    } else {
                        self.fixed_loop(var, end, body, out)?;
                    }
                }
                Stmt::LaneFor {
                    var,
                    ty: ScalarType::U32,
                    start,
                    end,
                    step,
                    body,
                    unroll: None,
                } if in_loop && *start == u32_lit(0) && *step == ForStep::Add(u32_lit(1)) => {
                    out.push(self.reduction(var, end, body)?);
                }
                _ => {
                    return Err(
                        "expected affine indices, guarded stores, workgroup barriers or bounded tile loops",
                    );
                }
            }
        }
        Ok(())
    }

    // Expand short fixed loops while proving each iteration. The writer
    // table survives the back edge, but local coordinate bindings do not.
    fn fixed_loop(
        &mut self,
        name: &str,
        end: &Expr,
        body: &[Stmt],
        out: &mut Vec<Stmt>,
    ) -> Result<()> {
        let Expr::UIntLit(trips @ 1..=8, ScalarType::U32) = end else {
            return Err("a fixed tile loop requires 1 through 8 iterations");
        };
        if body.iter().any(|s| {
            !matches!(
                s,
                Stmt::Let { .. } | Stmt::LanePredicated { .. } | Stmt::Sync(_)
            )
        }) || body.last() != Some(&sync_cta())
        {
            return Err(
                "a fixed tile loop requires guarded shared stores and a final sync(cta, shared)",
            );
        }
        self.name(name)?;
        let outer = self.coords.aliases.clone();
        let names = self.names.clone();
        for pass in 0..*trips {
            self.names.clone_from(&names);
            self.coords.aliases.clone_from(&outer);
            self.coords
                .aliases
                .insert(name.into(), Linear::literal(pass as u32));
            self.sequence(body, false, out)?;
        }
        self.coords.aliases = outer;
        Ok(())
    }

    fn uniform_loop(&mut self, name: &str, end: &Expr, body: &[Stmt]) -> Result<Stmt> {
        let Some(inner) = &self.coords.sig.inner else {
            return Err("a tile loop requires an inner extent");
        };
        let width = self.coords.tile[0];
        let bound = |key: &str| {
            var(key) / u32_lit(width)
                + select(
                    (var(key) % u32_lit(width)).ne_val(u32_lit(0)),
                    u32_lit(1),
                    u32_lit(0),
                )
        };
        if self.accumulator.is_none() || self.term.is_some() || *end != bound(inner) {
            return Err(
                "expected a zero accumulator and a uniform loop covering the inner extent once",
            );
        }
        self.name(name)?;
        let outer = self.coords.aliases.clone();
        self.coords.aliases.insert(name.into(), Linear::TILE);
        let mut lowered = Vec::new();
        self.sequence(body, true, &mut lowered)?;
        self.coords.aliases = outer;
        if self.term.is_none() || self.dirty {
            return Err("the inner loop must accumulate then sync(cta, shared) before tile reuse");
        }
        Ok(uniform_for_u32(
            "t",
            u32_lit(0),
            bound("inner"),
            u32_lit(1),
            lowered,
        ))
    }

    fn reduction(&mut self, name: &str, end: &Expr, body: &[Lane]) -> Result<Stmt> {
        let invalid = "expected one bounded lane loop adding a tile expression to the accumulator";
        let [
            Lane::Assign {
                name: dst,
                expr:
                    Expr::Binary {
                        op: Op::Add,
                        lhs,
                        rhs,
                    },
            },
        ] = body
        else {
            return Err(invalid);
        };
        if self.accumulator.as_ref() != Some(dst)
            || self.term.is_some()
            || **lhs != var(dst)
            || *end != u32_lit(self.coords.tile[0])
        {
            return Err(invalid);
        }
        self.name(name)?;
        self.coords.aliases.insert(name.into(), Linear::STEP);
        let (term, meaning) = self.expression(rhs, Region::Step)?;
        self.coords.aliases.remove(name);
        if meaning.inputs != 3 {
            return Err("a contraction must read both operands");
        }
        self.term = Some(meaning.scalar);
        Ok(lane_for(
            "p",
            ScalarType::U32,
            u32_lit(0),
            end.clone(),
            ForStep::Add(u32_lit(1)),
            vec![l_add_assign("acc", term)],
        ))
    }

    fn output_store(&mut self, index: &Expr, value: &Expr, region: Region) -> Result<Stmt> {
        let tile = self.coords.tile;
        let guard = region.guard(tile);
        self.coords.check_index(index, region)?;
        let kind = if self.coords.sig.inner.is_some() {
            if self.term.is_none() || region != Region::Direct {
                return Err("expected row-major output after the inner loop");
            }
            BlockKind::Matmul
        } else if region == Region::Swapped {
            BlockKind::Transpose
        } else {
            BlockKind::Matrix
        };
        let (result, meaning) = self.expression(value, region)?;
        if meaning.inputs == 0 {
            return Err("output must depend on the checked input");
        }
        self.output = Some((kind, meaning.scalar));
        Ok(lane_pred(
            guard,
            vec![l_store_f32("output", region.index(tile), result)],
        ))
    }

    fn store(
        &mut self,
        cond: &Expr,
        body: &[Lane],
        otherwise: Option<&[Lane]>,
        in_loop: bool,
        out: &mut Vec<Stmt>,
    ) -> Result<()> {
        let [
            Lane::Store {
                space,
                elem_ty: ScalarType::F32,
                buf,
                index,
                value,
                ..
            },
        ] = body
        else {
            return Err("expected one guarded f32 store");
        };
        let region = self.coords.region(cond, in_loop)?;
        let tile = self.coords.tile;
        if *space == MemSpace::Global {
            if in_loop || otherwise.is_some() || *buf != self.coords.sig.output {
                return Err("expected a single guarded output after all tile phases");
            }
            out.push(self.output_store(index, value, region)?);
            return Ok(());
        }
        if *space != MemSpace::Shared
            || in_loop != otherwise.is_some()
            || self.coords.sig.inner.is_some() && (!in_loop || self.term.is_some())
        {
            return Err("contraction loads need an explicit zero tail before accumulation");
        }
        let guard = region.guard(tile);
        let slot = self.coords.linear(index)?.slot()?;
        if let Some(other) = otherwise {
            let [
                Lane::Store {
                    space: MemSpace::Shared,
                    elem_ty: ScalarType::F32,
                    buf: target,
                    index: at,
                    value: zero,
                    ..
                },
            ] = other
            else {
                return Err("expected a shared tail store");
            };
            if target != buf || self.coords.linear(at)?.slot()? != slot || *zero != f32_lit(0.) {
                return Err("inactive lanes must zero the same shared slot");
            }
        }
        let (expr, meaning) = self.expression(value, region)?;
        let array = self
            .arrays
            .get_mut(buf)
            .ok_or("unknown shared destination")?;
        slot.check_writer(tile, array.count)?;
        if array.last_read == Some(self.epoch)
            || array
                .writer
                .as_ref()
                .is_some_and(|w| w.epoch == self.epoch || !w.read)
        {
            return Err("shared storage cannot be overwritten before all readers synchronize");
        }
        array.writer = Some(Write {
            epoch: self.epoch,
            region,
            slot,
            value: meaning,
            read: false,
        });
        self.dirty = true;
        let key = &array.name;
        if in_loop {
            // Merge the two branches before the store so the memory verifier
            // sees a single writer for each shared address.
            let local = format!("{key}_v{}", self.epoch);
            out.push(let_f32(&local, f32_lit(0.)));
            out.push(lane_pred(guard, vec![l_assign(&local, expr)]));
            out.push(store_shared_f32(
                key,
                slot.expr(),
                var(local),
                AccessScope::CrossWarp,
            ));
        } else {
            out.push(lane_pred(
                guard,
                vec![l_store_shared_f32(
                    key,
                    slot.expr(),
                    expr,
                    AccessScope::CrossWarp,
                )],
            ));
        }
        Ok(())
    }
}
