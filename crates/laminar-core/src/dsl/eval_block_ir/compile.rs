//! Slot-indexed compiler from [`BlockKernel`] to [`CompiledBlockKernel`].

use std::collections::{BTreeMap, HashMap};

use anyhow::{Context as _, bail, ensure};

use crate::dsl::{
    abi::KernelAbiParam,
    block_ir::{
        AsyncCopyOp, BlockExpr, BlockKernel, BlockQuantAccess, BlockStmt, BlockType,
        CommonLeafStmtRef, ForStep, LaneStmt, MemSpace, MmaSourceKind, MmaTailGuard, ScalarType,
        VecLoadStore,
    },
};

use super::{
    CBlockStmt, CCopyTile, CExpr, CForStep, CFragStore, CLaneStmt, CLeafStmt, CMmaAccum,
    CQuantRead, CTileMmaCompute, CTileMmaDirectDst, CVecLoad, CompiledBlockKernel,
};

struct Compiler {
    kernel_name: String,
    buf_map: HashMap<String, usize>,
    shared_map: HashMap<String, (usize, usize, ScalarType)>,
    frag_map: HashMap<String, (usize, usize, usize, ScalarType)>,
    scopes: Vec<HashMap<String, (usize, ScalarType)>>,
    vec_scopes: Vec<HashMap<String, usize>>,
    local_scopes: Vec<HashMap<String, (usize, usize, ScalarType)>>,
    num_vars: usize,
    num_vec_vars: usize,
    local_mem_len: usize,
    frag_mem_len: usize,
    has_cta_collective: bool,
}

impl Compiler {
    fn alloc_var(&mut self, name: &str, ty: ScalarType) -> usize {
        let slot = self.num_vars;
        self.num_vars += 1;
        if let Some(top) = self.scopes.last_mut() {
            top.insert(name.to_owned(), (slot, ty));
        }
        slot
    }

    fn alloc_vec_var(&mut self, name: &str) -> usize {
        let slot = self.num_vec_vars;
        self.num_vec_vars += 1;
        if let Some(top) = self.vec_scopes.last_mut() {
            top.insert(name.to_owned(), slot);
        }
        slot
    }

    fn alloc_local_array(&mut self, name: &str, elem_ty: ScalarType, len: usize) {
        let base = self.local_mem_len;
        self.local_mem_len += len;
        if let Some(top) = self.local_scopes.last_mut() {
            top.insert(name.to_owned(), (base, len, elem_ty));
        }
    }

    fn lookup_var(&self, name: &str) -> anyhow::Result<(usize, ScalarType)> {
        for scope in self.scopes.iter().rev() {
            if let Some(&entry) = scope.get(name) {
                return Ok(entry);
            }
        }
        bail!(
            "eval_block_ir(`{}`): undefined variable `{name}`",
            self.kernel_name
        )
    }

    fn lookup_vec_var(&self, name: &str) -> anyhow::Result<usize> {
        for scope in self.vec_scopes.iter().rev() {
            if let Some(&slot) = scope.get(name) {
                return Ok(slot);
            }
        }
        bail!(
            "eval_block_ir(`{}`): undefined vector variable `{name}`",
            self.kernel_name
        )
    }

    fn lookup_local(&self, name: &str) -> anyhow::Result<(usize, usize, ScalarType)> {
        for scope in self.local_scopes.iter().rev() {
            if let Some(&entry) = scope.get(name) {
                return Ok(entry);
            }
        }
        bail!(
            "eval_block_ir(`{}`): undefined local array `{name}`",
            self.kernel_name
        )
    }

    fn lookup_buf(&self, name: &str) -> anyhow::Result<usize> {
        self.buf_map.get(name).copied().with_context(|| {
            format!(
                "eval_block_ir(`{}`): undefined global buffer `{name}`",
                self.kernel_name
            )
        })
    }

    fn lookup_shared(&self, name: &str) -> anyhow::Result<(usize, usize, ScalarType)> {
        self.shared_map.get(name).copied().with_context(|| {
            format!(
                "eval_block_ir(`{}`): undefined shared alloc `{name}`",
                self.kernel_name
            )
        })
    }

    fn lookup_tile_buf(
        &self,
        op_name: &str,
        label: &str,
        role: &str,
        space: MemSpace,
        buf: &str,
    ) -> anyhow::Result<(usize, usize)> {
        match space {
            MemSpace::Shared => {
                let &(base, count, _) = self.shared_map.get(buf).with_context(|| {
                    format!(
                        "eval_block_ir(`{}`): {op_name} `{label}` unknown shared {role} `{buf}`",
                        self.kernel_name
                    )
                })?;
                Ok((base, count))
            }
            MemSpace::Global => Ok((self.lookup_buf(buf)?, 0)),
            other => bail!(
                "eval_block_ir(`{}`): {op_name} `{label}` unsupported {role} space {other:?}",
                self.kernel_name
            ),
        }
    }

    fn lookup_mma_src(
        &self,
        label: &str,
        role: &str,
        src: MmaSourceKind,
        buf: &str,
    ) -> anyhow::Result<usize> {
        match src {
            MmaSourceKind::SharedTile => Ok(self
                .shared_map
                .get(buf)
                .with_context(|| {
                    format!(
                        "eval_block_ir(`{}`): MmaTile `{label}` unknown shared {role} `{buf}`",
                        self.kernel_name
                    )
                })?
                .0),
            MmaSourceKind::DeviceTensor => self.buf_map.get(buf).copied().with_context(|| {
                format!(
                    "eval_block_ir(`{}`): MmaTile `{label}` unknown device {role} `{buf}`",
                    self.kernel_name
                )
            }),
        }
    }

    fn lookup_frag(
        &self,
        op_name: &str,
        label: &str,
        name: &str,
        m: usize,
        n: usize,
    ) -> anyhow::Result<usize> {
        let &(frag_base, fr, fc, _) = self.frag_map.get(name).with_context(|| {
            format!(
                "eval_block_ir(`{}`): {op_name} `{label}` unknown TileFragment `{name}`",
                self.kernel_name
            )
        })?;
        ensure!(
            fr == m && fc == n,
            "eval_block_ir(`{}`): {op_name} `{label}` dims ({m}x{n}) != fragment `{name}` ({fr}x{fc})",
            self.kernel_name
        );
        Ok(frag_base)
    }

    fn push_scope(&mut self) {
        self.scopes.push(HashMap::new());
        self.vec_scopes.push(HashMap::new());
        self.local_scopes.push(HashMap::new());
    }

    fn pop_scope(&mut self) {
        let _ = self.scopes.pop();
        let _ = self.vec_scopes.pop();
        let _ = self.local_scopes.pop();
    }

    fn compile_vec_load(&mut self, vl: &VecLoadStore) -> anyhow::Result<CVecLoad> {
        let slot = match vl.space {
            MemSpace::Global | MemSpace::Constant => self.lookup_buf(&vl.buf)?,
            MemSpace::Shared => {
                self.has_cta_collective = true;
                self.lookup_shared(&vl.buf)?.0
            }
            MemSpace::Register => self.lookup_local(&vl.buf)?.0,
        };
        Ok(CVecLoad {
            space: vl.space,
            slot,
            elem_ty: vl.elem_ty,
            lanes: vl.lanes,
            index: Box::new(self.compile_expr(&vl.index)?),
        })
    }

    fn compile_step(&mut self, step: &ForStep) -> anyhow::Result<CForStep> {
        match step {
            ForStep::Add(e) => Ok(CForStep::Add(self.compile_expr(e)?)),
            ForStep::Shr(s) => Ok(CForStep::Shr(*s)),
        }
    }

    fn compile_guard(
        &mut self,
        guard: Option<&MmaTailGuard>,
    ) -> anyhow::Result<(Option<CExpr>, Vec<CBlockStmt>)> {
        match guard {
            None | Some(MmaTailGuard::StaticallyFull) => Ok((None, Vec::new())),
            Some(MmaTailGuard::UniformGuarded {
                guard_cond,
                tail_fallback,
            }) => Ok((
                Some(self.compile_expr(guard_cond)?),
                self.compile_block_stmts(tail_fallback)?,
            )),
        }
    }

    #[expect(
        clippy::too_many_lines,
        reason = "Compiles all BlockExpr variants to dense slot-indexed CExpr."
    )]
    fn compile_expr(&mut self, expr: &BlockExpr) -> anyhow::Result<CExpr> {
        match expr {
            BlockExpr::IntLit(v, ty) => Ok(CExpr::IntLit(*v, *ty)),
            BlockExpr::UIntLit(v, ty) => Ok(CExpr::UIntLit(*v, *ty)),
            BlockExpr::FloatLit(v, ty) => Ok(CExpr::FloatLit(*v, *ty)),
            BlockExpr::BoolLit(b) => Ok(CExpr::BoolLit(*b)),
            BlockExpr::Var(name) => Ok(CExpr::Var(self.lookup_var(name)?.0)),
            BlockExpr::Builtin(b) => Ok(CExpr::Builtin(*b)),
            BlockExpr::Cast { expr, to } => Ok(CExpr::Cast {
                expr: Box::new(self.compile_expr(expr)?),
                to: *to,
            }),
            BlockExpr::CodecConvert { op, expr } => Ok(CExpr::CodecConvert {
                op: *op,
                expr: Box::new(self.compile_expr(expr)?),
            }),
            BlockExpr::Unary { op, expr } => Ok(CExpr::Unary {
                op: *op,
                expr: Box::new(self.compile_expr(expr)?),
            }),
            BlockExpr::Binary { op, lhs, rhs } => Ok(CExpr::Binary {
                op: *op,
                lhs: Box::new(self.compile_expr(lhs)?),
                rhs: Box::new(self.compile_expr(rhs)?),
            }),
            BlockExpr::Fma { a, b, c } => Ok(CExpr::Fma {
                a: Box::new(self.compile_expr(a)?),
                b: Box::new(self.compile_expr(b)?),
                c: Box::new(self.compile_expr(c)?),
            }),
            BlockExpr::Dot4I8 { a, b, acc } => Ok(CExpr::Dot4I8 {
                a: Box::new(self.compile_expr(a)?),
                b: Box::new(self.compile_expr(b)?),
                acc: Box::new(self.compile_expr(acc)?),
            }),
            BlockExpr::Select {
                cond,
                then_val,
                else_val,
            } => Ok(CExpr::Select {
                cond: Box::new(self.compile_expr(cond)?),
                then_val: Box::new(self.compile_expr(then_val)?),
                else_val: Box::new(self.compile_expr(else_val)?),
            }),
            BlockExpr::Load {
                space,
                buf,
                elem_ty,
                index,
                ..
            } => {
                let idx = Box::new(self.compile_expr(index)?);
                match space {
                    MemSpace::Global | MemSpace::Constant => Ok(CExpr::LoadGlobal {
                        buf_id: self.lookup_buf(buf)?,
                        elem_ty: *elem_ty,
                        index: idx,
                    }),
                    MemSpace::Shared => {
                        self.has_cta_collective = true;
                        let (base, count, _) = self.lookup_shared(buf)?;
                        Ok(CExpr::LoadShared {
                            base,
                            count,
                            index: idx,
                        })
                    }
                    MemSpace::Register => {
                        let (base, len, _) = self.lookup_local(buf)?;
                        Ok(CExpr::LoadLocal {
                            base,
                            len,
                            index: idx,
                        })
                    }
                }
            }
            BlockExpr::VecLoad(_) => bail!(
                "eval_block_ir(`{}`): VecLoad must appear as direct RHS of Let",
                self.kernel_name
            ),
            BlockExpr::VecExtract { vec, lane, .. } => {
                let BlockExpr::Var(name) = vec.as_ref() else {
                    bail!(
                        "eval_block_ir(`{}`): VecExtract operand must be a vector Var",
                        self.kernel_name
                    );
                };
                Ok(CExpr::VecExtract {
                    vec_slot: self.lookup_vec_var(name)?,
                    lane: *lane,
                })
            }
            BlockExpr::QuantRead(q) => self.compile_quant_read(q),
            BlockExpr::WarpShuffleXor { value, mask } => {
                self.has_cta_collective = true;
                Ok(CExpr::WarpShuffleXor {
                    value: Box::new(self.compile_expr(value)?),
                    mask: Box::new(self.compile_expr(mask)?),
                })
            }
            BlockExpr::WarpReduce { op, value } => {
                self.has_cta_collective = true;
                Ok(CExpr::WarpReduce {
                    op: *op,
                    value: Box::new(self.compile_expr(value)?),
                })
            }
        }
    }

    fn compile_quant_read(&mut self, q: &BlockQuantAccess) -> anyhow::Result<CExpr> {
        let data_buf = self.lookup_buf(&q.data_buf)?;
        let scale_buf = self.lookup_buf(&q.scale_buf)?;
        let outer_scale = q
            .outer_scale
            .as_ref()
            .map(|e| self.compile_expr(e).map(Box::new))
            .transpose()?;
        Ok(CExpr::QuantRead(Box::new(CQuantRead {
            data_buf,
            scale_buf,
            outer_scale,
            data_base: Box::new(self.compile_expr(&q.data_base)?),
            scale_base: Box::new(self.compile_expr(&q.scale_base)?),
            block_index: Box::new(self.compile_expr(&q.block_index)?),
            n_blocks: Box::new(self.compile_expr(&q.n_blocks)?),
            elem_in_block: Box::new(self.compile_expr(&q.elem_in_block)?),
            predicated: q.predicated,
        })))
    }

    /// Unified leaf-statement compiler shared across [`LaneStmt`] and [`BlockStmt`].
    #[expect(
        clippy::too_many_lines,
        reason = "Compiles all CommonLeafStmtRef variants into slot-indexed CLeafStmt."
    )]
    fn compile_common_leaf(
        &mut self,
        leaf: CommonLeafStmtRef<'_>,
        check_warp: bool,
    ) -> anyhow::Result<Option<CLeafStmt>> {
        match leaf {
            CommonLeafStmtRef::Let { name, ty, expr } => match ty {
                BlockType::Scalar(st) => {
                    let ce = self.compile_expr(expr)?;
                    let has_warp_op = check_warp && expr_has_warp_op(&ce);
                    let slot = self.alloc_var(name, st);
                    Ok(Some(CLeafStmt::LetScalar {
                        slot,
                        ty: st,
                        expr: ce,
                        has_warp_op,
                    }))
                }
                BlockType::Vector { .. } => {
                    let BlockExpr::VecLoad(vl) = expr else {
                        bail!(
                            "eval_block_ir(`{}`): vector Let `{name}` requires VecLoad RHS",
                            self.kernel_name
                        );
                    };
                    let load = self.compile_vec_load(vl)?;
                    let vec_slot = self.alloc_vec_var(name);
                    Ok(Some(CLeafStmt::LetVec { vec_slot, load }))
                }
                BlockType::Array { elem, len } => {
                    self.alloc_local_array(name, elem, len);
                    Ok(None)
                }
                BlockType::TileFragment { elem, rows, cols } => {
                    let base = self.frag_mem_len;
                    let r = usize::from(rows);
                    let c = usize::from(cols);
                    self.frag_mem_len += r * c;
                    self.frag_map.insert(name.to_owned(), (base, r, c, elem));
                    Ok(None)
                }
            },
            CommonLeafStmtRef::LocalArray { name, elem_ty, len } => {
                self.alloc_local_array(name, elem_ty, len);
                Ok(None)
            }
            CommonLeafStmtRef::Assign { name, expr } => {
                let (slot, ty) = self.lookup_var(name)?;
                let ce = self.compile_expr(expr)?;
                let has_warp_op = check_warp && expr_has_warp_op(&ce);
                Ok(Some(CLeafStmt::Assign {
                    slot,
                    ty,
                    expr: ce,
                    has_warp_op,
                }))
            }
            CommonLeafStmtRef::Store {
                space,
                buf,
                elem_ty,
                index,
                value,
                ..
            } => {
                let idx = self.compile_expr(index)?;
                let val = self.compile_expr(value)?;
                match space {
                    MemSpace::Global | MemSpace::Constant => Ok(Some(CLeafStmt::StoreGlobal {
                        buf_id: self.lookup_buf(buf)?,
                        elem_ty,
                        index: idx,
                        value: val,
                    })),
                    MemSpace::Shared => {
                        self.has_cta_collective = true;
                        let (base, count, _) = self.lookup_shared(buf)?;
                        Ok(Some(CLeafStmt::StoreShared {
                            base,
                            count,
                            elem_ty,
                            index: idx,
                            value: val,
                        }))
                    }
                    MemSpace::Register => {
                        let (base, len, _) = self.lookup_local(buf)?;
                        Ok(Some(CLeafStmt::StoreLocal {
                            base,
                            len,
                            elem_ty,
                            index: idx,
                            value: val,
                        }))
                    }
                }
            }
            CommonLeafStmtRef::AtomicRmw {
                dst,
                space,
                buf,
                elem_ty,
                index,
                value,
                op,
            } => {
                let dst_slot = dst.map(|n| self.lookup_var(n)).transpose()?;
                let idx = self.compile_expr(index)?;
                let val = self.compile_expr(value)?;
                match space {
                    MemSpace::Global => Ok(Some(CLeafStmt::AtomicRmwGlobal {
                        dst: dst_slot,
                        buf_id: self.lookup_buf(buf)?,
                        elem_ty,
                        index: idx,
                        value: val,
                        op,
                    })),
                    MemSpace::Shared => {
                        self.has_cta_collective = true;
                        let (base, count, _) = self.lookup_shared(buf)?;
                        Ok(Some(CLeafStmt::AtomicRmwShared {
                            dst: dst_slot,
                            base,
                            count,
                            elem_ty,
                            index: idx,
                            value: val,
                            op,
                        }))
                    }
                    other => bail!(
                        "eval_block_ir(`{}`): unsupported AtomicRmw space {other:?}",
                        self.kernel_name
                    ),
                }
            }
            CommonLeafStmtRef::VecStore(_) => bail!(
                "eval_block_ir(`{}`): VecStore not supported yet",
                self.kernel_name
            ),
            CommonLeafStmtRef::Comment(_) => Ok(None),
        }
    }

    fn compile_lane_stmts(&mut self, stmts: &[LaneStmt]) -> anyhow::Result<Vec<CLaneStmt>> {
        self.push_scope();
        let mut out = Vec::with_capacity(stmts.len());
        for stmt in stmts {
            if let Some(leaf) = stmt.as_common_leaf() {
                if let Some(compiled) = self.compile_common_leaf(leaf, false)? {
                    out.push(CLaneStmt::Leaf(compiled));
                }
                continue;
            }
            match stmt {
                LaneStmt::If {
                    cond,
                    then_body,
                    else_body,
                } => {
                    let c = self.compile_expr(cond)?;
                    let tb = self.compile_lane_stmts(then_body)?;
                    let eb = self.compile_lane_stmts(else_body)?;
                    out.push(CLaneStmt::If {
                        cond: c,
                        then_body: tb,
                        else_body: eb,
                    });
                }
                LaneStmt::For {
                    var,
                    ty,
                    start,
                    end,
                    step,
                    body,
                    ..
                } => {
                    let s = self.compile_expr(start)?;
                    let e = self.compile_expr(end)?;
                    let st = self.compile_step(step)?;
                    self.push_scope();
                    let slot = self.alloc_var(var, *ty);
                    let cb = self.compile_lane_stmts(body)?;
                    self.pop_scope();
                    out.push(CLaneStmt::For {
                        slot,
                        ty: *ty,
                        start: s,
                        end: e,
                        step: st,
                        body: cb,
                    });
                }
                LaneStmt::ComptimeIf { .. } | LaneStmt::ComptimeFor { .. } => {
                    bail!(
                        "eval_block_ir(`{}`): unspecialized LaneStmt ComptimeIf/ComptimeFor (run Pass 0 first)",
                        self.kernel_name
                    );
                }
                LaneStmt::Let { .. }
                | LaneStmt::LocalArray { .. }
                | LaneStmt::Assign { .. }
                | LaneStmt::Store { .. }
                | LaneStmt::VecStore(_)
                | LaneStmt::AtomicRmw { .. }
                | LaneStmt::Comment(_) => unreachable!("handled by as_common_leaf"),
            }
        }
        self.pop_scope();
        Ok(out)
    }

    #[expect(
        clippy::too_many_lines,
        reason = "Compiles all BlockStmt variants to dense slot-indexed CBlockStmt."
    )]
    fn compile_block_stmts(&mut self, stmts: &[BlockStmt]) -> anyhow::Result<Vec<CBlockStmt>> {
        self.push_scope();
        let mut out = Vec::with_capacity(stmts.len());
        for stmt in stmts {
            if let Some(leaf) = stmt.as_common_leaf() {
                if let Some(compiled) = self.compile_common_leaf(leaf, true)? {
                    out.push(CBlockStmt::Leaf(compiled));
                }
                continue;
            }
            match stmt {
                BlockStmt::UniformIf {
                    cond,
                    then_body,
                    else_body,
                } => {
                    let c = self.compile_expr(cond)?;
                    let tb = self.compile_block_stmts(then_body)?;
                    let eb = self.compile_block_stmts(else_body)?;
                    out.push(CBlockStmt::UniformIf {
                        cond: c,
                        then_body: tb,
                        else_body: eb,
                    });
                }
                BlockStmt::UniformFor {
                    var,
                    ty,
                    start,
                    end,
                    step,
                    body,
                    ..
                } => {
                    let s = self.compile_expr(start)?;
                    let e = self.compile_expr(end)?;
                    let st = self.compile_step(step)?;
                    self.push_scope();
                    let slot = self.alloc_var(var, *ty);
                    let cb = self.compile_block_stmts(body)?;
                    self.pop_scope();
                    out.push(CBlockStmt::UniformFor {
                        slot,
                        ty: *ty,
                        start: s,
                        end: e,
                        step: st,
                        body: cb,
                    });
                }
                BlockStmt::UniformEarlyReturn { cond } => {
                    out.push(CBlockStmt::UniformEarlyReturn {
                        cond: self.compile_expr(cond)?,
                    });
                }
                BlockStmt::LanePredicated { cond, body } => {
                    let c = self.compile_expr(cond)?;
                    let cb = self.compile_lane_stmts(body)?;
                    out.push(CBlockStmt::LanePredicated { cond: c, body: cb });
                }
                BlockStmt::LaneIf {
                    cond,
                    then_body,
                    else_body,
                } => {
                    let c = self.compile_expr(cond)?;
                    let tb = self.compile_lane_stmts(then_body)?;
                    let eb = self.compile_lane_stmts(else_body)?;
                    out.push(CBlockStmt::LaneIf {
                        cond: c,
                        then_body: tb,
                        else_body: eb,
                    });
                }
                BlockStmt::LaneFor {
                    var,
                    ty,
                    start,
                    end,
                    step,
                    body,
                    ..
                } => {
                    let s = self.compile_expr(start)?;
                    let e = self.compile_expr(end)?;
                    let st = self.compile_step(step)?;
                    self.push_scope();
                    let slot = self.alloc_var(var, *ty);
                    let cb = self.compile_lane_stmts(body)?;
                    self.pop_scope();
                    out.push(CBlockStmt::LaneFor {
                        slot,
                        ty: *ty,
                        start: s,
                        end: e,
                        step: st,
                        body: cb,
                    });
                }
                BlockStmt::Sync(_) => {
                    self.has_cta_collective = true;
                    out.push(CBlockStmt::Sync);
                }
                BlockStmt::BlockReduce {
                    dst,
                    op,
                    value,
                    width,
                    ..
                } => {
                    self.has_cta_collective = true;
                    let ce = self.compile_expr(value)?;
                    let dst_slot = self.alloc_var(dst, ScalarType::F32);
                    out.push(CBlockStmt::BlockReduce {
                        dst_slot,
                        op: *op,
                        value: ce,
                        width: *width,
                    });
                }
                BlockStmt::AsyncCopy(op) => {
                    self.has_cta_collective = true;
                    if let AsyncCopyOp::Copy {
                        dst_shared,
                        dst_index,
                        src_global,
                        src_index,
                        bytes,
                        ..
                    } = op
                    {
                        let (dst_base, dst_count, dst_elem_ty) = self.lookup_shared(dst_shared)?;
                        let src_buf = self.lookup_buf(src_global)?;
                        out.push(CBlockStmt::AsyncCopy {
                            dst_base,
                            dst_count,
                            dst_elem_ty,
                            dst_index: self.compile_expr(dst_index)?,
                            src_buf,
                            src_index: self.compile_expr(src_index)?,
                            bytes: *bytes,
                        });
                    }
                }
                BlockStmt::MmaTile(mma) => {
                    self.has_cta_collective = true;
                    let compute = if let Some(c) = &mma.compute {
                        let a_slot = self.lookup_mma_src(&mma.label, "A", mma.a_src, &mma.a_buf)?;
                        let b_slot = self.lookup_mma_src(&mma.label, "B", mma.b_src, &mma.b_buf)?;
                        let (c_base, direct_dst) = if let Some(d) = &c.direct_dst {
                            (
                                0usize,
                                Some(CTileMmaDirectDst {
                                    buf_id: self.lookup_buf(&d.dst_buf)?,
                                    dst_ty: d.dst_ty,
                                    ldc: self.compile_expr(&d.ldc)?,
                                    c_offset: self.compile_expr(&d.c_offset)?,
                                    add_inplace: d.add_inplace,
                                }),
                            )
                        } else {
                            let base = self
                                .shared_map
                                .get(&c.c_shared)
                                .with_context(|| {
                                    format!(
                                        "eval_block_ir(`{}`): MmaTile `{}` unknown c_shared `{}`",
                                        self.kernel_name, mma.label, c.c_shared
                                    )
                                })?
                                .0;
                            (base, None)
                        };
                        Some(Box::new(CTileMmaCompute {
                            m: mma.m as usize,
                            n: mma.n as usize,
                            k: mma.k as usize,
                            a_src: mma.a_src,
                            b_src: mma.b_src,
                            a_slot,
                            b_slot,
                            c_base,
                            direct_dst,
                            a_ty: c.a_ty,
                            b_ty: c.b_ty,
                            transpose_b: c.transpose_b,
                            lda: self.compile_expr(&c.lda)?,
                            ldb: self.compile_expr(&c.ldb)?,
                            a_offset: self.compile_expr(&c.a_offset)?,
                            b_offset: self.compile_expr(&c.b_offset)?,
                            m_valid: self.compile_expr(&c.m_valid)?,
                            n_valid: self.compile_expr(&c.n_valid)?,
                            zero_init_c: c.zero_init_c,
                        }))
                    } else {
                        None
                    };
                    let fast_body = self.compile_block_stmts(&mma.fast_body)?;
                    let (guard_cond, tail_fallback) = self.compile_guard(Some(&mma.tail_guard))?;
                    out.push(CBlockStmt::MmaTile {
                        guard_cond,
                        compute,
                        fast_body,
                        tail_fallback,
                    });
                }
                BlockStmt::CopyTile(ct) => {
                    self.has_cta_collective = true;
                    let (src_slot, src_count) = self.lookup_tile_buf(
                        "CopyTile",
                        &ct.label,
                        "src",
                        ct.src_space,
                        &ct.src_buf,
                    )?;
                    let (dst_slot, dst_count) = self.lookup_tile_buf(
                        "CopyTile",
                        &ct.label,
                        "dst",
                        ct.dst_space,
                        &ct.dst_buf,
                    )?;
                    out.push(CBlockStmt::CopyTile(Box::new(CCopyTile {
                        label: ct.label.clone(),
                        src_space: ct.src_space,
                        src_slot,
                        src_count,
                        src_offset: self.compile_expr(&ct.src_offset)?,
                        src_stride: self.compile_expr(&ct.src_stride)?,
                        dst_space: ct.dst_space,
                        dst_slot,
                        dst_count,
                        dst_offset: self.compile_expr(&ct.dst_offset)?,
                        dst_stride: self.compile_expr(&ct.dst_stride)?,
                        elem_ty: ct.elem_ty,
                        rows: ct.rows as usize,
                        cols: ct.cols as usize,
                        swizzle: ct.swizzle,
                        row_limit: ct
                            .row_limit
                            .as_ref()
                            .map(|e| self.compile_expr(e))
                            .transpose()?,
                        col_limit: ct
                            .col_limit
                            .as_ref()
                            .map(|e| self.compile_expr(e))
                            .transpose()?,
                    })));
                }
                BlockStmt::FragZero {
                    name,
                    rows,
                    cols,
                    elem_ty,
                } => {
                    self.has_cta_collective = true;
                    let r = usize::from(*rows);
                    let c = usize::from(*cols);
                    let len = r * c;
                    let base = if let Some(&(b, fr, fc, _)) = self.frag_map.get(name) {
                        ensure!(
                            fr == r && fc == c,
                            "eval_block_ir(`{}`): FragZero `{name}` redeclared with mismatched dims ({r}x{c} vs {fr}x{fc})",
                            self.kernel_name
                        );
                        b
                    } else {
                        let b = self.frag_mem_len;
                        self.frag_mem_len += len;
                        self.frag_map.insert(name.clone(), (b, r, c, *elem_ty));
                        b
                    };
                    out.push(CBlockStmt::FragZero {
                        base,
                        len,
                        elem_ty: *elem_ty,
                    });
                }
                BlockStmt::MmaAccum(ma) => {
                    self.has_cta_collective = true;
                    let m = usize::from(ma.m);
                    let n = usize::from(ma.n);
                    let k = usize::from(ma.k);
                    let frag_base = self.lookup_frag("MmaAccum", &ma.label, &ma.acc, m, n)?;
                    let (a_base, a_count) = self.lookup_tile_buf(
                        "MmaAccum",
                        &ma.label,
                        "A",
                        MemSpace::Shared,
                        &ma.a_buf,
                    )?;
                    let (b_base, b_count) = self.lookup_tile_buf(
                        "MmaAccum",
                        &ma.label,
                        "B",
                        MemSpace::Shared,
                        &ma.b_buf,
                    )?;
                    out.push(CBlockStmt::MmaAccum(Box::new(CMmaAccum {
                        label: ma.label.clone(),
                        frag_base,
                        a_base,
                        a_count,
                        a_offset: self.compile_expr(&ma.a_offset)?,
                        a_stride: self.compile_expr(&ma.a_stride)?,
                        a_swizzle: ma.a_swizzle,
                        a_ty: ma.a_ty,
                        b_base,
                        b_count,
                        b_offset: self.compile_expr(&ma.b_offset)?,
                        b_stride: self.compile_expr(&ma.b_stride)?,
                        b_swizzle: ma.b_swizzle,
                        b_ty: ma.b_ty,
                        b_transposed: ma.b_transposed,
                        m,
                        n,
                        k,
                    })));
                }
                BlockStmt::FragStore(fs) => {
                    self.has_cta_collective = true;
                    let m = usize::from(fs.m);
                    let n = usize::from(fs.n);
                    let frag_base = self.lookup_frag("FragStore", &fs.label, &fs.src, m, n)?;
                    let (dst_slot, dst_count) = self.lookup_tile_buf(
                        "FragStore",
                        &fs.label,
                        "dst",
                        fs.dst_space,
                        &fs.dst_buf,
                    )?;
                    let (guard_cond, tail_fallback) = self.compile_guard(fs.guard.as_ref())?;
                    out.push(CBlockStmt::FragStore(Box::new(CFragStore {
                        label: fs.label.clone(),
                        frag_base,
                        dst_space: fs.dst_space,
                        dst_slot,
                        dst_count,
                        dst_offset: self.compile_expr(&fs.dst_offset)?,
                        dst_stride: self.compile_expr(&fs.dst_stride)?,
                        m,
                        n,
                        dst_ty: fs.dst_ty,
                        row_limit: fs
                            .row_limit
                            .as_ref()
                            .map(|e| self.compile_expr(e))
                            .transpose()?,
                        col_limit: fs
                            .col_limit
                            .as_ref()
                            .map(|e| self.compile_expr(e))
                            .transpose()?,
                        guard_cond,
                        tail_fallback,
                    })));
                }
                BlockStmt::ComptimeIf { .. } | BlockStmt::ComptimeFor { .. } => {
                    bail!(
                        "eval_block_ir(`{}`): unspecialized ComptimeIf/ComptimeFor (run Pass 0 first)",
                        self.kernel_name
                    );
                }
                BlockStmt::Pdl(_) => {}
                BlockStmt::Let { .. }
                | BlockStmt::LocalArray { .. }
                | BlockStmt::Assign { .. }
                | BlockStmt::Store { .. }
                | BlockStmt::VecStore(_)
                | BlockStmt::AtomicRmw { .. }
                | BlockStmt::Comment(_) => unreachable!("handled by as_common_leaf"),
            }
        }
        self.pop_scope();
        Ok(out)
    }
}

fn expr_has_warp_op(expr: &CExpr) -> bool {
    match expr {
        CExpr::WarpShuffleXor { .. } | CExpr::WarpReduce { .. } => true,
        CExpr::Cast { expr, .. }
        | CExpr::CodecConvert { expr, .. }
        | CExpr::Unary { expr, .. }
        | CExpr::LoadGlobal { index: expr, .. }
        | CExpr::LoadShared { index: expr, .. }
        | CExpr::LoadLocal { index: expr, .. } => expr_has_warp_op(expr),
        CExpr::Binary { lhs, rhs, .. } => expr_has_warp_op(lhs) || expr_has_warp_op(rhs),
        CExpr::Fma { a, b, c }
        | CExpr::Dot4I8 { a, b, acc: c }
        | CExpr::Select {
            cond: a,
            then_val: b,
            else_val: c,
        } => expr_has_warp_op(a) || expr_has_warp_op(b) || expr_has_warp_op(c),
        _ => false,
    }
}

impl CompiledBlockKernel {
    /// Compiles a [`BlockKernel`] into dense slot-indexed form for fast repeated evaluation.
    ///
    /// # Errors
    /// Returns an error if the kernel references undefined variables, buffers, or shared allocs.
    pub fn compile(kernel: &BlockKernel) -> anyhow::Result<Self> {
        let specialized_owned;
        let kernel = if crate::dsl::block_comptime::has_unspecialized_comptime(kernel) {
            specialized_owned =
                crate::dsl::block_comptime::specialize_block_kernel(kernel, &BTreeMap::new())
                    .map_err(|e| anyhow::anyhow!("eval_block_ir(`{}`): {e}", kernel.name))?;
            &specialized_owned
        } else {
            kernel
        };
        let mut buf_map = HashMap::new();
        let mut buffer_names = Vec::new();
        let mut scalar_types = Vec::new();
        let mut top_scope = HashMap::new();
        let mut num_vars = 0usize;

        for p in &kernel.abi.params {
            match p {
                KernelAbiParam::Buffer(arg) => {
                    let idx = buffer_names.len();
                    buf_map.insert(arg.name.clone(), idx);
                    buffer_names.push(arg.name.clone());
                }
                KernelAbiParam::Scalar(s) => {
                    let st = ScalarType::from_quant_encoding(s.encoding);
                    top_scope.insert(s.name.clone(), (num_vars, st));
                    scalar_types.push(st);
                    num_vars += 1;
                }
            }
        }

        let mut shared_map = HashMap::new();
        let mut shared_inits = Vec::new();
        let mut shared_mem_len = 0usize;
        for a in &kernel.shared_allocs {
            shared_map.insert(a.name.clone(), (shared_mem_len, a.count, a.elem_ty));
            if let Some(vals) = &a.init_values {
                shared_inits.push((shared_mem_len, a.elem_ty, vals.clone()));
            }
            shared_mem_len += a.count;
        }

        let mut compiler = Compiler {
            kernel_name: kernel.name.clone(),
            buf_map,
            shared_map,
            frag_map: HashMap::new(),
            scopes: vec![top_scope],
            vec_scopes: vec![HashMap::new()],
            local_scopes: vec![HashMap::new()],
            num_vars,
            num_vec_vars: 0,
            local_mem_len: 0,
            frag_mem_len: 0,
            has_cta_collective: !kernel.shared_allocs.is_empty(),
        };

        let body = compiler.compile_block_stmts(&kernel.body)?;
        Ok(Self {
            name: kernel.name.clone(),
            num_buffers: buffer_names.len(),
            buffer_names,
            scalar_types,
            default_block: kernel.launch.block_dim,
            num_vars: compiler.num_vars,
            num_vec_vars: compiler.num_vec_vars,
            local_mem_len: compiler.local_mem_len,
            shared_mem_len,
            frag_mem_len: compiler.frag_mem_len,
            shared_inits,
            lane_independent: !compiler.has_cta_collective,
            body,
        })
    }
}
