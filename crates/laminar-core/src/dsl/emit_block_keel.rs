//! Thin **Keel SSA IR** textual emitter for [`crate::dsl::block_ir::BlockKernel`].
//!
//! Emits standalone, verifier-clean Keel IR modules matching Keel's textual grammar
//! (`func @name(ptr, ...) cc(c) { ss0 = stack_slot ... block0(...): ... }`) with **zero**
//! compile-time Cargo dependency on the `keel` workspace.
//!
//! ## SPMD-to-CPU Barrier-Splitting Lowering
//!
//! - Uses Pass 1's `uniformity_vars` lattice: `CtaUniform` locals allocate a scalar
//!   `stack_slot`, while `LaneVarying` locals allocate a `[block_threads]`-element
//!   `stack_slot` indexed by `tid` so per-lane values survive across barrier-split phases.
//! - Every [`crate::dsl::block_ir::SharedAlloc`] lowers to a `stack_slot` shared across all
//!   phases of the CTA invocation.
//! - Consecutive lane-level statements between barriers are grouped into a `tid = 0..block_x`
//!   SPMD phase loop; [`BlockStmt::Sync`] terminates the current phase loop (implicit barrier).
//! - [`BlockStmt::BlockReduce`] lowers to a sequential `tid = 0..width` scalar reduction loop
//!   writing the CTA-uniform result into `dst`.
//! - Low-precision codecs (`bf16`, `fp8_e4m3`, `fp4_e2m1`, `ue8m0`) lower to pure SSA helper
//!   functions and read-only `data` LUTs inside the same `.keel` module.

use std::{collections::BTreeMap, fmt::Write as _};

use anyhow::bail;

use crate::dsl::{
    abi::KernelAbiParam,
    block_ir::{
        AsyncCopyOp, BlockBinaryOp, BlockBuiltin, BlockExpr, BlockKernel, BlockQuantAccess,
        BlockReduceOp, BlockStmt, BlockType, BlockUnaryOp, CodecConvertOp, ForStep, LaneStmt,
        MemSpace, MmaTailGuard, ScalarType, Uniformity,
    },
    block_passes::BlockPassReport,
    lower_to_block_ir::try_lower_to_block_ir,
    schedule::TargetArch,
    spec::KernelProgram,
};

/// Keel SSA value type emitted in textual IR.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum KTy {
    I8,
    I16,
    I32,
    I64,
    F32,
    F64,
    Ptr,
}

impl KTy {
    const fn name(self) -> &'static str {
        match self {
            Self::I8 => "i8",
            Self::I16 => "i16",
            Self::I32 => "i32",
            Self::I64 => "i64",
            Self::F32 => "f32",
            Self::F64 => "f64",
            Self::Ptr => "ptr",
        }
    }

    const fn byte_size(self) -> u32 {
        match self {
            Self::I8 => 1,
            Self::I16 => 2,
            Self::I32 | Self::F32 => 4,
            Self::I64 | Self::F64 | Self::Ptr => 8,
        }
    }

    const fn int_bits(self) -> Option<u32> {
        match self {
            Self::I8 => Some(8),
            Self::I16 => Some(16),
            Self::I32 => Some(32),
            Self::I64 => Some(64),
            _ => None,
        }
    }

    const fn is_float(self) -> bool {
        matches!(self, Self::F32 | Self::F64)
    }

    const fn from_scalar(ty: ScalarType) -> Self {
        match ty {
            ScalarType::Bool | ScalarType::I8 | ScalarType::U8 => Self::I8,
            ScalarType::I16 | ScalarType::U16 | ScalarType::F16 | ScalarType::Bf16 => Self::I16,
            ScalarType::I32 | ScalarType::U32 => Self::I32,
            ScalarType::I64 | ScalarType::U64 => Self::I64,
            ScalarType::F32 => Self::F32,
            ScalarType::F64 => Self::F64,
        }
    }

    /// Register computation type (sub-32-bit integers are promoted to `i32` for arithmetic,
    /// except `Bool` which stays `i8`).
    const fn reg_from_scalar(ty: ScalarType) -> Self {
        match ty {
            ScalarType::Bool => Self::I8,
            ScalarType::I8
            | ScalarType::U8
            | ScalarType::I16
            | ScalarType::U16
            | ScalarType::I32
            | ScalarType::U32 => Self::I32,
            ScalarType::I64 | ScalarType::U64 => Self::I64,
            ScalarType::F16 | ScalarType::Bf16 => Self::I16,
            ScalarType::F32 => Self::F32,
            ScalarType::F64 => Self::F64,
        }
    }
}

/// Storage descriptor for a local variable, local array, or shared allocation.
#[derive(Clone, Debug)]
struct SlotInfo {
    slot_id: usize,
    elem_ty: KTy,
    scalar_ty: ScalarType,
    per_lane: bool,
    array_len: usize,
}

#[derive(Default)]
#[expect(
    clippy::struct_excessive_bools,
    reason = "Tracks which optional Keel IR codec helper functions/tables need to be emitted in the module."
)]
struct HelperNeeds {
    expf: bool,
    tanhf: bool,
    sinf: bool,
    cosf: bool,
    powf: bool,
    f32_to_bf16: bool,
    e4m3_to_f32: bool,
    f32_to_e4m3: bool,
    e2m1_lut: bool,
    f32_to_e2m1: bool,
}

/// Lowers `program` through `BlockIr` + all 4 verification passes and emits standalone Keel IR text.
///
/// # Errors
/// Returns an error if `program` is not yet lowered to `BlockIr` or fails any `BlockIr` pass.
pub fn emit_keel_ir(program: &KernelProgram, _arch: TargetArch) -> anyhow::Result<String> {
    match try_lower_to_block_ir(program) {
        Some(Ok((kernel, report))) => Ok(emit_block_kernel_keel(&kernel, &report)),
        Some(Err(err)) => Err(err),
        None => bail!(
            "kernel `{}` ({}) is not yet lowered through BlockIr for Keel IR emission",
            program.name,
            program.body.kind_name()
        ),
    }
}

/// Emits a verified [`BlockKernel`] (together with its Pass-1..4 [`BlockPassReport`]) as a
/// complete, standalone Keel IR textual module.
#[must_use]
pub fn emit_block_kernel_keel(kernel: &BlockKernel, report: &BlockPassReport) -> String {
    let mut needs = HelperNeeds::default();
    scan_block_helpers(&kernel.body, &mut needs);

    let mut module = String::with_capacity(4096);
    let _ = writeln!(
        module,
        "; Laminar BlockIr -> Keel SSA IR (4-pass verified: {})",
        kernel.name
    );
    let _ = writeln!(
        module,
        "; Launch block_dim = [{}, {}, {}], shared_bytes = {}",
        kernel.launch.block_dim[0],
        kernel.launch.block_dim[1],
        kernel.launch.block_dim[2],
        kernel.total_shared_bytes()
    );

    if needs.expf {
        let _ = writeln!(module, "decl @expf(f32) -> f32");
    }
    if needs.tanhf {
        let _ = writeln!(module, "decl @tanhf(f32) -> f32");
    }
    if needs.sinf {
        let _ = writeln!(module, "decl @sinf(f32) -> f32");
    }
    if needs.cosf {
        let _ = writeln!(module, "decl @cosf(f32) -> f32");
    }
    if needs.powf {
        let _ = writeln!(module, "decl @powf(f32, f32) -> f32");
    }
    if needs.e2m1_lut {
        emit_e2m1_lut_data(&mut module);
    }
    if needs.f32_to_bf16 {
        emit_helper_f32_to_bf16(&mut module);
    }
    if needs.e4m3_to_f32 {
        emit_helper_e4m3_to_f32(&mut module);
    }
    if needs.f32_to_e4m3 {
        emit_helper_f32_to_e4m3(&mut module);
    }
    if needs.f32_to_e2m1 {
        emit_helper_f32_to_e2m1(&mut module);
    }

    let mut emitter = KeelFuncEmitter::new(kernel, report);
    emitter.emit_function(&mut module);
    module
}

struct KeelFuncEmitter<'a> {
    kernel: &'a BlockKernel,
    report: &'a BlockPassReport,
    block_threads: u32,
    next_val: usize,
    next_blk: usize,
    slots_decl: Vec<(usize, u32, u32)>,
    /// Named stack slots: local vars, local arrays, and shared allocations.
    slots: BTreeMap<String, SlotInfo>,
    /// Global buffer param value IDs and their storage scalar type.
    buffers: BTreeMap<String, (usize, ScalarType)>,
    /// Scalar ABI param value IDs and their scalar/Keel types.
    scalars: BTreeMap<String, (usize, ScalarType, KTy)>,
    /// Implicit grid coordinate parameter value IDs (`bx`, `by`, `grid_x`).
    param_bx: usize,
    param_by: usize,
    param_grid_x: usize,
    /// Current `tid` SSA value (`i32`) when inside a per-lane SPMD phase loop.
    cur_tid: Option<usize>,
    /// Basic block buffers: `(header_line, inst_lines)`.
    blocks: Vec<(String, Vec<String>)>,
    cur_block: usize,
    terminated: bool,
}

impl<'a> KeelFuncEmitter<'a> {
    fn new(kernel: &'a BlockKernel, report: &'a BlockPassReport) -> Self {
        Self {
            kernel,
            report,
            block_threads: kernel.launch.block_dim[0].max(1),
            next_val: 0,
            next_blk: 0,
            slots_decl: Vec::new(),
            slots: BTreeMap::new(),
            buffers: BTreeMap::new(),
            scalars: BTreeMap::new(),
            param_bx: 0,
            param_by: 0,
            param_grid_x: 0,
            cur_tid: None,
            blocks: Vec::new(),
            cur_block: 0,
            terminated: false,
        }
    }

    fn fresh_val(&mut self) -> usize {
        let id = self.next_val;
        self.next_val += 1;
        id
    }

    fn alloc_slot(&mut self, bytes: u32, align: u32) -> usize {
        let id = self.slots_decl.len();
        self.slots_decl.push((id, bytes.max(1), align.max(1)));
        id
    }

    fn new_block(&mut self, params: &[(usize, KTy)]) -> usize {
        let bid = self.next_blk;
        self.next_blk += 1;
        let header = if params.is_empty() {
            format!("b{bid}:")
        } else {
            let p_str = params
                .iter()
                .map(|(v, t)| format!("v{v}: {}", t.name()))
                .collect::<Vec<_>>()
                .join(", ");
            format!("b{bid}({p_str}):")
        };
        self.blocks.push((header, Vec::new()));
        bid
    }

    fn switch_to(&mut self, bid: usize) {
        self.cur_block = bid;
        self.terminated = false;
    }

    fn push_inst(&mut self, mut line: String) {
        if !self.terminated {
            line.insert_str(0, "    ");
            self.blocks[self.cur_block].1.push(line);
        }
    }

    fn terminate(&mut self, mut line: String) {
        if !self.terminated {
            line.insert_str(0, "    ");
            self.blocks[self.cur_block].1.push(line);
            self.terminated = true;
        }
    }

    fn emit_function(&mut self, out: &mut String) {
        // 1. Build function signature: ABI params + (bx: i32, by: i32, grid_x: i32).
        let mut sig_tys = Vec::new();
        let mut entry_params = Vec::new();
        for param in &self.kernel.abi.params {
            match param {
                KernelAbiParam::Buffer(arg) => {
                    let v = self.fresh_val();
                    sig_tys.push(KTy::Ptr);
                    entry_params.push((v, KTy::Ptr));
                    self.buffers.insert(
                        arg.name.clone(),
                        (v, ScalarType::from_quant_encoding(arg.encoding)),
                    );
                }
                KernelAbiParam::Scalar(s) => {
                    let st = ScalarType::from_quant_encoding(s.encoding);
                    let kt = KTy::reg_from_scalar(st);
                    let v = self.fresh_val();
                    sig_tys.push(kt);
                    entry_params.push((v, kt));
                    self.scalars.insert(s.name.clone(), (v, st, kt));
                }
            }
        }
        self.param_bx = self.fresh_val();
        self.param_by = self.fresh_val();
        self.param_grid_x = self.fresh_val();
        sig_tys.extend([KTy::I32, KTy::I32, KTy::I32]);
        entry_params.extend([
            (self.param_bx, KTy::I32),
            (self.param_by, KTy::I32),
            (self.param_grid_x, KTy::I32),
        ]);

        // 2. Pre-allocate stack slots for all SharedAllocs and all local variables/arrays.
        for alloc in &self.kernel.shared_allocs {
            let elem_ty = KTy::from_scalar(alloc.elem_ty);
            let bytes = elem_ty.byte_size().saturating_mul(alloc.count as u32);
            let align = elem_ty.byte_size().max(4);
            let slot_id = self.alloc_slot(bytes, align);
            self.slots.insert(
                alloc.name.clone(),
                SlotInfo {
                    slot_id,
                    elem_ty,
                    scalar_ty: alloc.elem_ty,
                    per_lane: false,
                    array_len: alloc.count,
                },
            );
        }
        self.preallocate_block_locals(&self.kernel.body);

        // 3. Emit entry block and lower statements.
        let b0 = self.new_block(&entry_params);
        self.switch_to(b0);
        self.lower_block_stmts(&self.kernel.body);
        if !self.terminated {
            self.terminate("return".to_owned());
        }

        // 4. Write textual Keel function.
        let sig_str = sig_tys
            .iter()
            .map(|t| t.name())
            .collect::<Vec<_>>()
            .join(", ");
        let _ = writeln!(out, "\nfunc @{}({sig_str}) cc(c) {{", self.kernel.name);
        for &(id, size, align) in &self.slots_decl {
            let _ = writeln!(out, "    ss{id} = stack_slot {size}, align {align}");
        }
        for (hdr, insts) in &self.blocks {
            let _ = writeln!(out, "{hdr}");
            for line in insts {
                let _ = writeln!(out, "{line}");
            }
        }
        let _ = writeln!(out, "}}");
    }

    fn preallocate_block_locals(&mut self, stmts: &[BlockStmt]) {
        for stmt in stmts {
            match stmt {
                BlockStmt::Let { name, ty, .. } => {
                    let st = match ty {
                        BlockType::Scalar(s)
                        | BlockType::Vector { elem: s, .. }
                        | BlockType::Array { elem: s, .. } => *s,
                    };
                    self.ensure_var_slot(name, st);
                }
                BlockStmt::LocalArray { name, elem_ty, len } => {
                    self.ensure_local_array_slot(name, *elem_ty, *len);
                }
                BlockStmt::BlockReduce { dst, .. } => {
                    self.ensure_var_slot_with_uniformity(dst, ScalarType::F32, false);
                }
                BlockStmt::UniformIf {
                    then_body,
                    else_body,
                    ..
                } => {
                    self.preallocate_block_locals(then_body);
                    self.preallocate_block_locals(else_body);
                }
                BlockStmt::UniformFor { var, ty, body, .. } => {
                    self.ensure_var_slot_with_uniformity(var, *ty, false);
                    self.preallocate_block_locals(body);
                }
                BlockStmt::LanePredicated { body, .. } => {
                    self.preallocate_lane_locals(body);
                }
                BlockStmt::LaneIf {
                    then_body,
                    else_body,
                    ..
                } => {
                    self.preallocate_lane_locals(then_body);
                    self.preallocate_lane_locals(else_body);
                }
                BlockStmt::LaneFor { var, ty, body, .. } => {
                    self.ensure_var_slot_with_uniformity(var, *ty, true);
                    self.preallocate_lane_locals(body);
                }
                BlockStmt::MmaTile(mma) => {
                    self.preallocate_block_locals(&mma.fast_body);
                    if let MmaTailGuard::UniformGuarded { tail_fallback, .. } = &mma.tail_guard {
                        self.preallocate_block_locals(tail_fallback);
                    }
                }
                _ => {}
            }
        }
    }

    fn preallocate_lane_locals(&mut self, stmts: &[LaneStmt]) {
        for stmt in stmts {
            match stmt {
                LaneStmt::Let { name, ty, .. } => {
                    let st = match ty {
                        BlockType::Scalar(s)
                        | BlockType::Vector { elem: s, .. }
                        | BlockType::Array { elem: s, .. } => *s,
                    };
                    self.ensure_var_slot_with_uniformity(name, st, true);
                }
                LaneStmt::LocalArray { name, elem_ty, len } => {
                    self.ensure_local_array_slot(name, *elem_ty, *len);
                }
                LaneStmt::If {
                    then_body,
                    else_body,
                    ..
                } => {
                    self.preallocate_lane_locals(then_body);
                    self.preallocate_lane_locals(else_body);
                }
                LaneStmt::For { var, ty, body, .. } => {
                    self.ensure_var_slot_with_uniformity(var, *ty, true);
                    self.preallocate_lane_locals(body);
                }
                _ => {}
            }
        }
    }

    fn ensure_var_slot(&mut self, name: &str, scalar_ty: ScalarType) {
        let per_lane = self
            .report
            .uniformity_vars
            .get(name)
            .copied()
            .unwrap_or(Uniformity::LaneVarying)
            != Uniformity::CtaUniform;
        self.ensure_var_slot_with_uniformity(name, scalar_ty, per_lane);
    }

    fn ensure_var_slot_with_uniformity(
        &mut self,
        name: &str,
        scalar_ty: ScalarType,
        per_lane: bool,
    ) {
        if self.slots.contains_key(name) {
            return;
        }
        let elem_ty = KTy::reg_from_scalar(scalar_ty);
        let count = if per_lane { self.block_threads } else { 1 };
        let bytes = elem_ty.byte_size().saturating_mul(count);
        let align = elem_ty.byte_size().max(4);
        let slot_id = self.alloc_slot(bytes, align);
        self.slots.insert(
            name.to_owned(),
            SlotInfo {
                slot_id,
                elem_ty,
                scalar_ty,
                per_lane,
                array_len: 1,
            },
        );
    }

    fn ensure_local_array_slot(&mut self, name: &str, scalar_ty: ScalarType, len: usize) {
        if self.slots.contains_key(name) {
            return;
        }
        let elem_ty = KTy::from_scalar(scalar_ty);
        let bytes = elem_ty
            .byte_size()
            .saturating_mul(len as u32)
            .saturating_mul(self.block_threads);
        let align = elem_ty.byte_size().max(4);
        let slot_id = self.alloc_slot(bytes, align);
        self.slots.insert(
            name.to_owned(),
            SlotInfo {
                slot_id,
                elem_ty,
                scalar_ty,
                per_lane: true,
                array_len: len,
            },
        );
    }

    fn lower_block_stmts(&mut self, stmts: &[BlockStmt]) {
        let mut i = 0usize;
        while i < stmts.len() {
            if self.terminated {
                break;
            }
            if is_cta_level_stmt(&stmts[i], self.report) {
                self.lower_cta_stmt(&stmts[i]);
                i += 1;
            } else {
                // Collect a contiguous run of lane-level statements into one SPMD phase loop
                // (`for tid = 0..block_threads`), splitting cleanly at Sync / BlockReduce / CTA CF.
                let start = i;
                while i < stmts.len() && !is_cta_level_stmt(&stmts[i], self.report) {
                    i += 1;
                }
                self.lower_spmd_phase(&stmts[start..i]);
            }
        }
    }

    fn lower_spmd_phase(&mut self, phase: &[BlockStmt]) {
        let init_tid = self.emit_iconst(KTy::I32, 0);
        let tid_param = self.fresh_val();
        let hdr_blk = self.new_block(&[(tid_param, KTy::I32)]);
        let body_blk = self.new_block(&[]);
        let exit_blk = self.new_block(&[]);

        self.terminate(format!("jump b{hdr_blk}(v{init_tid})"));

        self.switch_to(hdr_blk);
        let limit = self.emit_iconst(KTy::I32, i64::from(self.block_threads));
        let cond = self.emit_icmp("ult", tid_param, limit);
        self.terminate(format!("brif v{cond}, b{body_blk}, b{exit_blk}"));

        self.switch_to(body_blk);
        let prev_tid = self.cur_tid.replace(tid_param);
        for stmt in phase {
            self.lower_phase_block_stmt(stmt);
        }
        self.cur_tid = prev_tid;
        if !self.terminated {
            let one = self.emit_iconst(KTy::I32, 1);
            let next_tid = self.emit_bin("iadd", tid_param, one);
            self.terminate(format!("jump b{hdr_blk}(v{next_tid})"));
        }

        self.switch_to(exit_blk);
    }

    #[expect(
        clippy::too_many_lines,
        reason = "Lowers CTA-uniform control flow, early returns, loops, and BlockReduce into Keel SSA basic blocks."
    )]
    fn lower_cta_stmt(&mut self, stmt: &BlockStmt) {
        match stmt {
            BlockStmt::Let { name, expr, .. } | BlockStmt::Assign { name, expr } => {
                let (val, vty) = self.emit_expr(expr);
                self.store_var(name, val, vty);
            }
            BlockStmt::UniformEarlyReturn { cond } => {
                let (cv, ct) = self.emit_expr(cond);
                let c8 = self.coerce_to_bool_i8(cv, ct);
                let ret_blk = self.new_block(&[]);
                let cont_blk = self.new_block(&[]);
                self.terminate(format!("brif v{c8}, b{ret_blk}, b{cont_blk}"));
                self.switch_to(ret_blk);
                self.terminate("return".to_owned());
                self.switch_to(cont_blk);
            }
            BlockStmt::UniformIf {
                cond,
                then_body,
                else_body,
            } => {
                let (cv, ct) = self.emit_expr(cond);
                let c8 = self.coerce_to_bool_i8(cv, ct);
                let then_blk = self.new_block(&[]);
                let else_blk = self.new_block(&[]);
                let merge_blk = self.new_block(&[]);
                self.terminate(format!("brif v{c8}, b{then_blk}, b{else_blk}"));

                self.switch_to(then_blk);
                self.lower_block_stmts(then_body);
                if !self.terminated {
                    self.terminate(format!("jump b{merge_blk}"));
                }

                self.switch_to(else_blk);
                self.lower_block_stmts(else_body);
                if !self.terminated {
                    self.terminate(format!("jump b{merge_blk}"));
                }

                self.switch_to(merge_blk);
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
                let iv_kt = KTy::reg_from_scalar(*ty);
                let (sv, st) = self.emit_expr(start);
                let sv_c = self.coerce_val(sv, st, iv_kt, ty.is_unsigned_int());
                self.store_var(var, sv_c, iv_kt);

                let hdr_blk = self.new_block(&[]);
                let body_blk = self.new_block(&[]);
                let exit_blk = self.new_block(&[]);
                self.terminate(format!("jump b{hdr_blk}"));

                self.switch_to(hdr_blk);
                let cur_v = self.load_var(var).0;
                let (ev, et) = self.emit_expr(end);
                let ev_c = self.coerce_val(ev, et, iv_kt, ty.is_unsigned_int());
                let cc = match (step, ty.is_unsigned_int()) {
                    (ForStep::Add(_), true) => "ult",
                    (ForStep::Add(_), false) => "slt",
                    (ForStep::Shr(_), true) => "ugt",
                    (ForStep::Shr(_), false) => "sgt",
                };
                let cond = self.emit_icmp(cc, cur_v, ev_c);
                self.terminate(format!("brif v{cond}, b{body_blk}, b{exit_blk}"));

                self.switch_to(body_blk);
                self.lower_block_stmts(body);
                if !self.terminated {
                    let cur_end = self.load_var(var).0;
                    let next_v = match step {
                        ForStep::Add(step_e) => {
                            let (step_val, step_ty) = self.emit_expr(step_e);
                            let step_c =
                                self.coerce_val(step_val, step_ty, iv_kt, ty.is_unsigned_int());
                            self.emit_bin("iadd", cur_end, step_c)
                        }
                        ForStep::Shr(shift) => {
                            let sh = self.emit_iconst(iv_kt, i64::from(*shift));
                            let op = if ty.is_unsigned_int() { "ushr" } else { "sshr" };
                            self.emit_bin(op, cur_end, sh)
                        }
                    };
                    self.store_var(var, next_v, iv_kt);
                    self.terminate(format!("jump b{hdr_blk}"));
                }

                self.switch_to(exit_blk);
            }
            BlockStmt::BlockReduce {
                dst,
                op,
                value,
                width,
                ..
            } => {
                let init_bits: f32 = match op {
                    BlockReduceOp::Sum => 0.0,
                    BlockReduceOp::Max => -3.402_823_5e38,
                    BlockReduceOp::Min => 3.402_823_5e38,
                };
                let init_acc = self.emit_fconst_f32(init_bits);
                let init_tid = self.emit_iconst(KTy::I32, 0);
                let tid_p = self.fresh_val();
                let acc_p = self.fresh_val();
                let hdr_blk = self.new_block(&[(tid_p, KTy::I32), (acc_p, KTy::F32)]);
                let body_blk = self.new_block(&[]);
                let exit_blk = self.new_block(&[]);

                self.terminate(format!("jump b{hdr_blk}(v{init_tid}, v{init_acc})"));

                self.switch_to(hdr_blk);
                let limit = self.emit_iconst(KTy::I32, i64::from((*width).max(1)));
                let cond = self.emit_icmp("ult", tid_p, limit);
                self.terminate(format!("brif v{cond}, b{body_blk}, b{exit_blk}"));

                self.switch_to(body_blk);
                let prev_tid = self.cur_tid.replace(tid_p);
                let (val_v, val_t) = self.emit_expr(value);
                let val_f = self.coerce_val(val_v, val_t, KTy::F32, false);
                self.cur_tid = prev_tid;
                let comb_op = match op {
                    BlockReduceOp::Sum => "fadd",
                    BlockReduceOp::Max => "fmax",
                    BlockReduceOp::Min => "fmin",
                };
                let next_acc = self.emit_bin(comb_op, acc_p, val_f);
                let one = self.emit_iconst(KTy::I32, 1);
                let next_tid = self.emit_bin("iadd", tid_p, one);
                self.terminate(format!("jump b{hdr_blk}(v{next_tid}, v{next_acc})"));

                self.switch_to(exit_blk);
                self.store_var(dst, acc_p, KTy::F32);
            }
            BlockStmt::MmaTile(mma) => match &mma.tail_guard {
                MmaTailGuard::StaticallyFull => {
                    if !mma.fast_body.is_empty() {
                        self.lower_block_stmts(&mma.fast_body);
                    }
                }
                MmaTailGuard::UniformGuarded {
                    guard_cond,
                    tail_fallback,
                } => {
                    let (cv, ct) = self.emit_expr(guard_cond);
                    let c8 = self.coerce_to_bool_i8(cv, ct);
                    let fast_blk = self.new_block(&[]);
                    let fb_blk = self.new_block(&[]);
                    let merge_blk = self.new_block(&[]);
                    self.terminate(format!("brif v{c8}, b{fast_blk}, b{fb_blk}"));
                    self.switch_to(fast_blk);
                    if !mma.fast_body.is_empty() {
                        self.lower_block_stmts(&mma.fast_body);
                    }
                    if !self.terminated {
                        self.terminate(format!("jump b{merge_blk}"));
                    }
                    self.switch_to(fb_blk);
                    self.lower_block_stmts(tail_fallback);
                    if !self.terminated {
                        self.terminate(format!("jump b{merge_blk}"));
                    }
                    self.switch_to(merge_blk);
                }
            },
            _ => {}
        }
    }

    fn lower_phase_block_stmt(&mut self, stmt: &BlockStmt) {
        match stmt {
            BlockStmt::Let { name, expr, .. } | BlockStmt::Assign { name, expr } => {
                let (v, t) = self.emit_expr(expr);
                self.store_var(name, v, t);
            }
            BlockStmt::Store {
                space,
                buf,
                elem_ty,
                index,
                value,
                ..
            } => {
                self.emit_mem_store(*space, buf, *elem_ty, index, value);
            }
            BlockStmt::VecStore(vs) => {
                if let Some(val) = &vs.value {
                    self.emit_mem_store(vs.space, &vs.buf, vs.elem_ty, &vs.index, val);
                }
            }
            BlockStmt::AsyncCopy(AsyncCopyOp::Copy {
                dst_shared,
                dst_index,
                src_global,
                src_index,
                ..
            }) => {
                let st = self
                    .slots
                    .get(dst_shared)
                    .map_or(ScalarType::F32, |s| s.scalar_ty);
                let val_expr = BlockExpr::load_global(src_global, st, src_index.clone());
                self.emit_mem_store(MemSpace::Shared, dst_shared, st, dst_index, &val_expr);
            }
            BlockStmt::LanePredicated { cond, body } => {
                self.emit_lane_if(cond, body, &[]);
            }
            BlockStmt::LaneIf {
                cond,
                then_body,
                else_body,
            } => {
                self.emit_lane_if(cond, then_body, else_body);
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
                self.emit_lane_for(var, *ty, start, end, step, body);
            }
            _ => {}
        }
    }

    fn lower_lane_stmts(&mut self, stmts: &[LaneStmt]) {
        for stmt in stmts {
            if self.terminated {
                break;
            }
            match stmt {
                LaneStmt::Let { name, expr, .. } | LaneStmt::Assign { name, expr } => {
                    let (v, t) = self.emit_expr(expr);
                    self.store_var(name, v, t);
                }
                LaneStmt::LocalArray { .. } | LaneStmt::Comment(_) => {}
                LaneStmt::Store {
                    space,
                    buf,
                    elem_ty,
                    index,
                    value,
                    ..
                } => {
                    self.emit_mem_store(*space, buf, *elem_ty, index, value);
                }
                LaneStmt::VecStore(vs) => {
                    if let Some(val) = &vs.value {
                        self.emit_mem_store(vs.space, &vs.buf, vs.elem_ty, &vs.index, val);
                    }
                }
                LaneStmt::If {
                    cond,
                    then_body,
                    else_body,
                } => {
                    self.emit_lane_if(cond, then_body, else_body);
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
                    self.emit_lane_for(var, *ty, start, end, step, body);
                }
            }
        }
    }

    fn emit_lane_if(&mut self, cond: &BlockExpr, then_body: &[LaneStmt], else_body: &[LaneStmt]) {
        let (cv, ct) = self.emit_expr(cond);
        let c8 = self.coerce_to_bool_i8(cv, ct);
        let then_blk = self.new_block(&[]);
        let else_blk = self.new_block(&[]);
        let merge_blk = self.new_block(&[]);
        self.terminate(format!("brif v{c8}, b{then_blk}, b{else_blk}"));

        self.switch_to(then_blk);
        self.lower_lane_stmts(then_body);
        if !self.terminated {
            self.terminate(format!("jump b{merge_blk}"));
        }

        self.switch_to(else_blk);
        self.lower_lane_stmts(else_body);
        if !self.terminated {
            self.terminate(format!("jump b{merge_blk}"));
        }

        self.switch_to(merge_blk);
    }

    fn emit_lane_for(
        &mut self,
        var: &str,
        ty: ScalarType,
        start: &BlockExpr,
        end: &BlockExpr,
        step: &ForStep,
        body: &[LaneStmt],
    ) {
        let iv_kt = KTy::reg_from_scalar(ty);
        let (sv, st) = self.emit_expr(start);
        let sv_c = self.coerce_val(sv, st, iv_kt, ty.is_unsigned_int());
        self.store_var(var, sv_c, iv_kt);

        let hdr_blk = self.new_block(&[]);
        let body_blk = self.new_block(&[]);
        let exit_blk = self.new_block(&[]);
        self.terminate(format!("jump b{hdr_blk}"));

        self.switch_to(hdr_blk);
        let cur_v = self.load_var(var).0;
        let (ev, et) = self.emit_expr(end);
        let ev_c = self.coerce_val(ev, et, iv_kt, ty.is_unsigned_int());
        let cc = match (step, ty.is_unsigned_int()) {
            (ForStep::Add(_), true) => "ult",
            (ForStep::Add(_), false) => "slt",
            (ForStep::Shr(_), true) => "ugt",
            (ForStep::Shr(_), false) => "sgt",
        };
        let cond = self.emit_icmp(cc, cur_v, ev_c);
        self.terminate(format!("brif v{cond}, b{body_blk}, b{exit_blk}"));

        self.switch_to(body_blk);
        self.lower_lane_stmts(body);
        if !self.terminated {
            let cur_end = self.load_var(var).0;
            let next_v = match step {
                ForStep::Add(step_e) => {
                    let (step_val, step_ty) = self.emit_expr(step_e);
                    let step_c = self.coerce_val(step_val, step_ty, iv_kt, ty.is_unsigned_int());
                    self.emit_bin("iadd", cur_end, step_c)
                }
                ForStep::Shr(shift) => {
                    let sh = self.emit_iconst(iv_kt, i64::from(*shift));
                    let op = if ty.is_unsigned_int() { "ushr" } else { "sshr" };
                    self.emit_bin(op, cur_end, sh)
                }
            };
            self.store_var(var, next_v, iv_kt);
            self.terminate(format!("jump b{hdr_blk}"));
        }

        self.switch_to(exit_blk);
    }

    fn emit_mem_addr(
        &mut self,
        space: MemSpace,
        buf: &str,
        index: &BlockExpr,
    ) -> (usize, KTy, ScalarType) {
        let (idx_v, idx_t) = self.emit_expr(index);
        let idx64 = self.coerce_val(idx_v, idx_t, KTy::I64, true);
        match space {
            MemSpace::Global | MemSpace::Constant => {
                let &(base_ptr, st) = self.buffers.get(buf).unwrap_or(&(0, ScalarType::F32));
                let mem_ty = KTy::from_scalar(st);
                let stride = self.emit_iconst(KTy::I64, i64::from(mem_ty.byte_size()));
                let byte_off = self.emit_bin("imul", idx64, stride);
                let addr = self.emit_bin("ptradd", base_ptr, byte_off);
                (addr, mem_ty, st)
            }
            MemSpace::Shared => {
                let info = self.slots.get(buf).cloned().unwrap_or(SlotInfo {
                    slot_id: 0,
                    elem_ty: KTy::F32,
                    scalar_ty: ScalarType::F32,
                    per_lane: false,
                    array_len: 1,
                });
                let base_ptr = self.emit_stack_addr(info.slot_id);
                let stride = self.emit_iconst(KTy::I64, i64::from(info.elem_ty.byte_size()));
                let byte_off = self.emit_bin("imul", idx64, stride);
                let addr = self.emit_bin("ptradd", base_ptr, byte_off);
                (addr, info.elem_ty, info.scalar_ty)
            }
            MemSpace::Register => {
                let info = self.slots.get(buf).cloned().unwrap_or(SlotInfo {
                    slot_id: 0,
                    elem_ty: KTy::F32,
                    scalar_ty: ScalarType::F32,
                    per_lane: true,
                    array_len: 1,
                });
                let base_ptr = self.emit_stack_addr(info.slot_id);
                let tid = self
                    .cur_tid
                    .unwrap_or_else(|| self.emit_iconst(KTy::I32, 0));
                let tid64 = self.coerce_val(tid, KTy::I32, KTy::I64, true);
                let alen = self.emit_iconst(KTy::I64, i64::try_from(info.array_len).unwrap_or(1));
                let lane_base = self.emit_bin("imul", tid64, alen);
                let elem_idx = self.emit_bin("iadd", lane_base, idx64);
                let stride = self.emit_iconst(KTy::I64, i64::from(info.elem_ty.byte_size()));
                let byte_off = self.emit_bin("imul", elem_idx, stride);
                let addr = self.emit_bin("ptradd", base_ptr, byte_off);
                (addr, info.elem_ty, info.scalar_ty)
            }
        }
    }

    fn emit_mem_store(
        &mut self,
        space: MemSpace,
        buf: &str,
        _elem_ty: ScalarType,
        index: &BlockExpr,
        value: &BlockExpr,
    ) {
        let (addr, mem_ty, st) = self.emit_mem_addr(space, buf, index);
        let (val_v, val_t) = self.emit_expr(value);
        let val_c = self.coerce_val(val_v, val_t, mem_ty, st.is_unsigned_int());
        self.push_inst(format!("store v{val_c}, v{addr}"));
    }

    fn var_slot_addr(&mut self, name: &str) -> (usize, KTy, ScalarType) {
        let info = self.slots.get(name).cloned().unwrap_or_else(|| {
            self.ensure_var_slot(name, ScalarType::F32);
            self.slots[name].clone()
        });
        let base_ptr = self.emit_stack_addr(info.slot_id);
        if info.per_lane {
            let tid = self
                .cur_tid
                .unwrap_or_else(|| self.emit_iconst(KTy::I32, 0));
            let tid64 = self.coerce_val(tid, KTy::I32, KTy::I64, true);
            let stride = self.emit_iconst(KTy::I64, i64::from(info.elem_ty.byte_size()));
            let off = self.emit_bin("imul", tid64, stride);
            let addr = self.emit_bin("ptradd", base_ptr, off);
            (addr, info.elem_ty, info.scalar_ty)
        } else {
            (base_ptr, info.elem_ty, info.scalar_ty)
        }
    }

    fn store_var(&mut self, name: &str, val: usize, vty: KTy) {
        let (addr, slot_ty, st) = self.var_slot_addr(name);
        let coerced = self.coerce_val(val, vty, slot_ty, st.is_unsigned_int());
        self.push_inst(format!("store v{coerced}, v{addr}"));
    }

    fn load_var(&mut self, name: &str) -> (usize, KTy, ScalarType) {
        if let Some(&(v, st, kt)) = self.scalars.get(name) {
            return (v, kt, st);
        }
        let (addr, slot_ty, st) = self.var_slot_addr(name);
        let res = self.fresh_val();
        self.push_inst(format!("v{res} = load.{} v{addr}", slot_ty.name()));
        (res, slot_ty, st)
    }

    #[expect(
        clippy::too_many_lines,
        reason = "Emits exact SSA Keel instructions for all BlockExpr variants including codecs, FMA, select, and quantized reads."
    )]
    fn emit_expr(&mut self, expr: &BlockExpr) -> (usize, KTy) {
        match expr {
            BlockExpr::IntLit(v, st) => {
                let kt = KTy::reg_from_scalar(*st);
                (self.emit_iconst(kt, *v), kt)
            }
            BlockExpr::UIntLit(v, st) => {
                let kt = KTy::reg_from_scalar(*st);
                let imm = match kt {
                    KTy::I32 => i64::from(*v as i32),
                    KTy::I16 => i64::from(*v as i16),
                    KTy::I8 => i64::from(*v as i8),
                    _ => (*v).cast_signed(),
                };
                (self.emit_iconst(kt, imm), kt)
            }
            BlockExpr::FloatLit(v, ScalarType::F64) => {
                let r = self.fresh_val();
                let bits = v.to_bits();
                self.push_inst(format!("v{r} = fconst.f64 {bits:#018x}"));
                (r, KTy::F64)
            }
            BlockExpr::FloatLit(v, _) => (self.emit_fconst_f32(*v as f32), KTy::F32),
            BlockExpr::BoolLit(b) => (self.emit_iconst(KTy::I8, i64::from(*b)), KTy::I8),
            BlockExpr::Var(name) => {
                let (v, kt, _) = self.load_var(name);
                (v, kt)
            }
            BlockExpr::Builtin(b) => match b {
                BlockBuiltin::BlockIdxX => (self.param_bx, KTy::I32),
                BlockBuiltin::BlockIdxY => (self.param_by, KTy::I32),
                BlockBuiltin::BlockIdxZ | BlockBuiltin::ThreadIdxY | BlockBuiltin::ThreadIdxZ => {
                    (self.emit_iconst(KTy::I32, 0), KTy::I32)
                }
                BlockBuiltin::ThreadIdxX => {
                    let t = self
                        .cur_tid
                        .unwrap_or_else(|| self.emit_iconst(KTy::I32, 0));
                    (t, KTy::I32)
                }
                BlockBuiltin::BlockDimX => (
                    self.emit_iconst(KTy::I32, i64::from(self.block_threads)),
                    KTy::I32,
                ),
                BlockBuiltin::GridDimX => (self.param_grid_x, KTy::I32),
                BlockBuiltin::WarpId => {
                    let t = self
                        .cur_tid
                        .unwrap_or_else(|| self.emit_iconst(KTy::I32, 0));
                    let five = self.emit_iconst(KTy::I32, 5);
                    (self.emit_bin("ushr", t, five), KTy::I32)
                }
                BlockBuiltin::LaneId => {
                    let t = self
                        .cur_tid
                        .unwrap_or_else(|| self.emit_iconst(KTy::I32, 0));
                    let mask = self.emit_iconst(KTy::I32, 31);
                    (self.emit_bin("and", t, mask), KTy::I32)
                }
            },
            BlockExpr::Cast { expr, to } => {
                let unsigned_src = self.expr_is_unsigned(expr);
                let (v, vt) = self.emit_expr(expr);
                let dst_kt = KTy::reg_from_scalar(*to);
                let c = self.coerce_val(v, vt, dst_kt, unsigned_src);
                (c, dst_kt)
            }
            BlockExpr::CodecConvert { op, expr } => {
                let (v, vt) = self.emit_expr(expr);
                match op {
                    CodecConvertOp::Bf16ToF32 => {
                        let u32v = self.coerce_val(v, vt, KTy::I32, true);
                        let sh = self.emit_iconst(KTy::I32, 16);
                        let shifted = self.emit_bin("shl", u32v, sh);
                        let r = self.fresh_val();
                        self.push_inst(format!("v{r} = bitcast.f32 v{shifted}"));
                        (r, KTy::F32)
                    }
                    CodecConvertOp::F32ToBf16 | CodecConvertOp::F32ToF16 => {
                        let f = self.coerce_val(v, vt, KTy::F32, false);
                        let r = self.fresh_val();
                        self.push_inst(format!("v{r} = call @laminar_f32_to_bf16(v{f})"));
                        (r, KTy::I16)
                    }
                    CodecConvertOp::F16ToF32 => {
                        // Reuse BF16-style bitcast fallback for non-F16 Phase 1 ops.
                        let u32v = self.coerce_val(v, vt, KTy::I32, true);
                        let sh = self.emit_iconst(KTy::I32, 16);
                        let shifted = self.emit_bin("shl", u32v, sh);
                        let r = self.fresh_val();
                        self.push_inst(format!("v{r} = bitcast.f32 v{shifted}"));
                        (r, KTy::F32)
                    }
                    CodecConvertOp::E4m3ToF32 => {
                        let u = self.coerce_val(v, vt, KTy::I32, true);
                        let r = self.fresh_val();
                        self.push_inst(format!("v{r} = call @laminar_e4m3_to_f32(v{u})"));
                        (r, KTy::F32)
                    }
                    CodecConvertOp::F32ToE4m3 => {
                        let f = self.coerce_val(v, vt, KTy::F32, false);
                        let r = self.fresh_val();
                        self.push_inst(format!("v{r} = call @laminar_f32_to_e4m3(v{f})"));
                        (r, KTy::I32)
                    }
                    CodecConvertOp::E2m1NibbleToF32 => {
                        let u = self.coerce_val(v, vt, KTy::I32, true);
                        let mask = self.emit_iconst(KTy::I32, 15);
                        let nib = self.emit_bin("and", u, mask);
                        let r = self.emit_e2m1_lut_load(nib);
                        (r, KTy::F32)
                    }
                    CodecConvertOp::F32ToE2m1Nibble => {
                        let f = self.coerce_val(v, vt, KTy::F32, false);
                        let r = self.fresh_val();
                        self.push_inst(format!("v{r} = call @laminar_f32_to_e2m1(v{f})"));
                        (r, KTy::I32)
                    }
                    CodecConvertOp::Ue8m0ToF32 => {
                        let u = self.coerce_val(v, vt, KTy::I32, true);
                        let zero = self.emit_iconst(KTy::I32, 0);
                        let is_z = self.emit_icmp("eq", u, zero);
                        let sh = self.emit_iconst(KTy::I32, 23);
                        let norm = self.emit_bin("shl", u, sh);
                        let sub = self.emit_iconst(KTy::I32, 0x0040_0000);
                        let sel = self.fresh_val();
                        self.push_inst(format!("v{sel} = select v{is_z}, v{sub}, v{norm}"));
                        let r = self.fresh_val();
                        self.push_inst(format!("v{r} = bitcast.f32 v{sel}"));
                        (r, KTy::F32)
                    }
                }
            }
            BlockExpr::Unary { op, expr } => {
                let (v, vt) = self.emit_expr(expr);
                match op {
                    BlockUnaryOp::Neg => {
                        if vt.is_float() {
                            let r = self.fresh_val();
                            self.push_inst(format!("v{r} = fneg v{v}"));
                            (r, vt)
                        } else {
                            let r = self.fresh_val();
                            self.push_inst(format!("v{r} = ineg v{v}"));
                            (r, vt)
                        }
                    }
                    BlockUnaryOp::Not => {
                        let b = self.coerce_to_bool_i8(v, vt);
                        let one = self.emit_iconst(KTy::I8, 1);
                        (self.emit_bin("xor", b, one), KTy::I8)
                    }
                    BlockUnaryOp::Abs => {
                        let f = self.coerce_val(v, vt, KTy::F32, false);
                        let r = self.fresh_val();
                        self.push_inst(format!("v{r} = fabs v{f}"));
                        (r, KTy::F32)
                    }
                    BlockUnaryOp::Sqrt => {
                        let f = self.coerce_val(v, vt, KTy::F32, false);
                        let r = self.fresh_val();
                        self.push_inst(format!("v{r} = fsqrt v{f}"));
                        (r, KTy::F32)
                    }
                    BlockUnaryOp::Rsqrt => {
                        let f = self.coerce_val(v, vt, KTy::F32, false);
                        let sq = self.fresh_val();
                        self.push_inst(format!("v{sq} = fsqrt v{f}"));
                        let one = self.emit_fconst_f32(1.0);
                        (self.emit_bin("fdiv", one, sq), KTy::F32)
                    }
                    BlockUnaryOp::Exp => {
                        let f = self.coerce_val(v, vt, KTy::F32, false);
                        let r = self.fresh_val();
                        self.push_inst(format!("v{r} = call @expf(v{f})"));
                        (r, KTy::F32)
                    }
                    BlockUnaryOp::Tanh => {
                        let f = self.coerce_val(v, vt, KTy::F32, false);
                        let r = self.fresh_val();
                        self.push_inst(format!("v{r} = call @tanhf(v{f})"));
                        (r, KTy::F32)
                    }
                    BlockUnaryOp::Sigmoid => {
                        let f = self.coerce_val(v, vt, KTy::F32, false);
                        let neg = self.fresh_val();
                        self.push_inst(format!("v{neg} = fneg v{f}"));
                        let ex = self.fresh_val();
                        self.push_inst(format!("v{ex} = call @expf(v{neg})"));
                        let one = self.emit_fconst_f32(1.0);
                        let denom = self.emit_bin("fadd", one, ex);
                        (self.emit_bin("fdiv", one, denom), KTy::F32)
                    }
                    BlockUnaryOp::Silu => {
                        let f = self.coerce_val(v, vt, KTy::F32, false);
                        let neg = self.fresh_val();
                        self.push_inst(format!("v{neg} = fneg v{f}"));
                        let ex = self.fresh_val();
                        self.push_inst(format!("v{ex} = call @expf(v{neg})"));
                        let one = self.emit_fconst_f32(1.0);
                        let denom = self.emit_bin("fadd", one, ex);
                        (self.emit_bin("fdiv", f, denom), KTy::F32)
                    }
                    BlockUnaryOp::Floor => {
                        let f = self.coerce_val(v, vt, KTy::F32, false);
                        let r = self.fresh_val();
                        self.push_inst(format!("v{r} = ffloor v{f}"));
                        (r, KTy::F32)
                    }
                    BlockUnaryOp::Ceil => {
                        let f = self.coerce_val(v, vt, KTy::F32, false);
                        let r = self.fresh_val();
                        self.push_inst(format!("v{r} = fceil v{f}"));
                        (r, KTy::F32)
                    }
                    BlockUnaryOp::RoundEven => {
                        let f = self.coerce_val(v, vt, KTy::F32, false);
                        let r = self.fresh_val();
                        self.push_inst(format!("v{r} = fnearest v{f}"));
                        (r, KTy::F32)
                    }
                    BlockUnaryOp::Sin => {
                        let f = self.coerce_val(v, vt, KTy::F32, false);
                        let r = self.fresh_val();
                        self.push_inst(format!("v{r} = call @sinf(v{f})"));
                        (r, KTy::F32)
                    }
                    BlockUnaryOp::Cos => {
                        let f = self.coerce_val(v, vt, KTy::F32, false);
                        let r = self.fresh_val();
                        self.push_inst(format!("v{r} = call @cosf(v{f})"));
                        (r, KTy::F32)
                    }
                }
            }
            BlockExpr::Binary { op, lhs, rhs } => self.emit_binary(*op, lhs, rhs),
            BlockExpr::Fma { a, b, c } => {
                let (av, at) = self.emit_expr(a);
                let (bv, bt) = self.emit_expr(b);
                let (cv, ct) = self.emit_expr(c);
                let af = self.coerce_val(av, at, KTy::F32, false);
                let bf = self.coerce_val(bv, bt, KTy::F32, false);
                let cf = self.coerce_val(cv, ct, KTy::F32, false);
                let r = self.fresh_val();
                self.push_inst(format!("v{r} = fma v{af}, v{bf}, v{cf}"));
                (r, KTy::F32)
            }
            BlockExpr::Select {
                cond,
                then_val,
                else_val,
            } => {
                let (cv, ct) = self.emit_expr(cond);
                let c8 = self.coerce_to_bool_i8(cv, ct);
                let (tv, tt) = self.emit_expr(then_val);
                let (ev, et) = self.emit_expr(else_val);
                let res_ty = common_ty(tt, et);
                let uns = self.expr_is_unsigned(then_val) || self.expr_is_unsigned(else_val);
                let tc = self.coerce_val(tv, tt, res_ty, uns);
                let ec = self.coerce_val(ev, et, res_ty, uns);
                let r = self.fresh_val();
                self.push_inst(format!("v{r} = select v{c8}, v{tc}, v{ec}"));
                (r, res_ty)
            }
            BlockExpr::Load {
                space,
                buf,
                elem_ty,
                index,
                ..
            } => {
                let (addr, mem_ty, st) = self.emit_mem_addr(*space, buf, index);
                let raw = self.fresh_val();
                self.push_inst(format!("v{raw} = load.{} v{addr}", mem_ty.name()));
                let reg_ty = KTy::reg_from_scalar(*elem_ty);
                let coerced = self.coerce_val(raw, mem_ty, reg_ty, st.is_unsigned_int());
                (coerced, reg_ty)
            }
            BlockExpr::VecLoad(vl) => {
                let (addr, mem_ty, st) = self.emit_mem_addr(vl.space, &vl.buf, &vl.index);
                let raw = self.fresh_val();
                self.push_inst(format!("v{raw} = load.{} v{addr}", mem_ty.name()));
                let reg_ty = KTy::reg_from_scalar(vl.elem_ty);
                let coerced = self.coerce_val(raw, mem_ty, reg_ty, st.is_unsigned_int());
                (coerced, reg_ty)
            }
            BlockExpr::QuantRead(q) => self.emit_quant_read(q),
            BlockExpr::WarpShuffleXor { value, .. } | BlockExpr::WarpReduce { value, .. } => {
                self.emit_expr(value)
            }
        }
    }

    #[expect(
        clippy::too_many_lines,
        reason = "Dispatches all BlockBinaryOp variants across float and signed/unsigned integer Keel IR instructions."
    )]
    fn emit_binary(&mut self, op: BlockBinaryOp, lhs: &BlockExpr, rhs: &BlockExpr) -> (usize, KTy) {
        let uns = self.expr_is_unsigned(lhs) || self.expr_is_unsigned(rhs);
        let (lv, lt) = self.emit_expr(lhs);
        let (rv, rt) = self.emit_expr(rhs);

        if matches!(op, BlockBinaryOp::And | BlockBinaryOp::Or) {
            let lb = self.coerce_to_bool_i8(lv, lt);
            let rb = self.coerce_to_bool_i8(rv, rt);
            let k = if op == BlockBinaryOp::And {
                "and"
            } else {
                "or"
            };
            return (self.emit_bin(k, lb, rb), KTy::I8);
        }

        let ty = common_ty(lt, rt);
        let lc = self.coerce_val(lv, lt, ty, uns);
        let rc = self.coerce_val(rv, rt, ty, uns);

        if ty.is_float() {
            match op {
                BlockBinaryOp::Add => (self.emit_bin("fadd", lc, rc), ty),
                BlockBinaryOp::Sub => (self.emit_bin("fsub", lc, rc), ty),
                BlockBinaryOp::Mul => (self.emit_bin("fmul", lc, rc), ty),
                BlockBinaryOp::Div => (self.emit_bin("fdiv", lc, rc), ty),
                BlockBinaryOp::Min => (self.emit_bin("fmin", lc, rc), ty),
                BlockBinaryOp::Max => (self.emit_bin("fmax", lc, rc), ty),
                BlockBinaryOp::Pow => {
                    let lf = self.coerce_val(lc, ty, KTy::F32, false);
                    let rf = self.coerce_val(rc, ty, KTy::F32, false);
                    let r = self.fresh_val();
                    self.push_inst(format!("v{r} = call @powf(v{lf}, v{rf})"));
                    (r, KTy::F32)
                }
                BlockBinaryOp::Eq => (self.emit_fcmp("eq", lc, rc), KTy::I8),
                BlockBinaryOp::Ne => (self.emit_fcmp("ne", lc, rc), KTy::I8),
                BlockBinaryOp::Lt => (self.emit_fcmp("lt", lc, rc), KTy::I8),
                BlockBinaryOp::Le => (self.emit_fcmp("le", lc, rc), KTy::I8),
                BlockBinaryOp::Gt => (self.emit_fcmp("gt", lc, rc), KTy::I8),
                BlockBinaryOp::Ge => (self.emit_fcmp("ge", lc, rc), KTy::I8),
                _ => (lc, ty),
            }
        } else {
            match op {
                BlockBinaryOp::Add => (self.emit_bin("iadd", lc, rc), ty),
                BlockBinaryOp::Sub => (self.emit_bin("isub", lc, rc), ty),
                BlockBinaryOp::Mul => (self.emit_bin("imul", lc, rc), ty),
                BlockBinaryOp::Div => {
                    let k = if uns { "udiv" } else { "sdiv" };
                    (self.emit_bin(k, lc, rc), ty)
                }
                BlockBinaryOp::Rem => {
                    let k = if uns { "urem" } else { "srem" };
                    (self.emit_bin(k, lc, rc), ty)
                }
                BlockBinaryOp::BitAnd => (self.emit_bin("and", lc, rc), ty),
                BlockBinaryOp::BitOr => (self.emit_bin("or", lc, rc), ty),
                BlockBinaryOp::BitXor => (self.emit_bin("xor", lc, rc), ty),
                BlockBinaryOp::Shl => (self.emit_bin("shl", lc, rc), ty),
                BlockBinaryOp::Shr => {
                    let k = if uns { "ushr" } else { "sshr" };
                    (self.emit_bin(k, lc, rc), ty)
                }
                BlockBinaryOp::Min => {
                    let cc = if uns { "ult" } else { "slt" };
                    let cmp = self.emit_icmp(cc, lc, rc);
                    let r = self.fresh_val();
                    self.push_inst(format!("v{r} = select v{cmp}, v{lc}, v{rc}"));
                    (r, ty)
                }
                BlockBinaryOp::Max => {
                    let cc = if uns { "ugt" } else { "sgt" };
                    let cmp = self.emit_icmp(cc, lc, rc);
                    let r = self.fresh_val();
                    self.push_inst(format!("v{r} = select v{cmp}, v{lc}, v{rc}"));
                    (r, ty)
                }
                BlockBinaryOp::Eq => (self.emit_icmp("eq", lc, rc), KTy::I8),
                BlockBinaryOp::Ne => (self.emit_icmp("ne", lc, rc), KTy::I8),
                BlockBinaryOp::Lt => (
                    self.emit_icmp(if uns { "ult" } else { "slt" }, lc, rc),
                    KTy::I8,
                ),
                BlockBinaryOp::Le => (
                    self.emit_icmp(if uns { "ule" } else { "sle" }, lc, rc),
                    KTy::I8,
                ),
                BlockBinaryOp::Gt => (
                    self.emit_icmp(if uns { "ugt" } else { "sgt" }, lc, rc),
                    KTy::I8,
                ),
                BlockBinaryOp::Ge => (
                    self.emit_icmp(if uns { "uge" } else { "sge" }, lc, rc),
                    KTy::I8,
                ),
                BlockBinaryOp::Pow => {
                    let lf = self.coerce_val(lc, ty, KTy::F32, uns);
                    let rf = self.coerce_val(rc, ty, KTy::F32, uns);
                    let r = self.fresh_val();
                    self.push_inst(format!("v{r} = call @powf(v{lf}, v{rf})"));
                    (r, KTy::F32)
                }
                BlockBinaryOp::And | BlockBinaryOp::Or => unreachable!(),
            }
        }
    }

    fn emit_quant_read(&mut self, q: &BlockQuantAccess) -> (usize, KTy) {
        let (dbv, dbt) = self.emit_expr(&q.data_base);
        let db64 = self.coerce_val(dbv, dbt, KTy::I64, true);
        let (sbv, sbt) = self.emit_expr(&q.scale_base);
        let sb64 = self.coerce_val(sbv, sbt, KTy::I64, true);
        let (biv, bit) = self.emit_expr(&q.block_index);
        let bi64 = self.coerce_val(biv, bit, KTy::I64, true);
        let (eiv, eit) = self.emit_expr(&q.elem_in_block);
        let ei32 = self.coerce_val(eiv, eit, KTy::I32, true);

        // byte_idx = data_base + bi * 8 + (elem_in_block >> 1)
        let eight = self.emit_iconst(KTy::I64, 8);
        let bi8 = self.emit_bin("imul", bi64, eight);
        let one32 = self.emit_iconst(KTy::I32, 1);
        let half_ei = self.emit_bin("ushr", ei32, one32);
        let half_ei64 = self.coerce_val(half_ei, KTy::I32, KTy::I64, true);
        let off0 = self.emit_bin("iadd", db64, bi8);
        let byte_idx = self.emit_bin("iadd", off0, half_ei64);

        let data_ptr = self.buffers.get(&q.data_buf).map_or(0, |&(v, _)| v);
        let data_addr = self.emit_bin("ptradd", data_ptr, byte_idx);
        let raw_byte = self.fresh_val();
        self.push_inst(format!("v{raw_byte} = load.i8 v{data_addr}"));
        let byte32 = self.coerce_val(raw_byte, KTy::I8, KTy::I32, true);
        let odd = self.emit_bin("and", ei32, one32);
        let two32 = self.emit_iconst(KTy::I32, 2);
        let shift = self.emit_bin("shl", odd, two32);
        let shifted = self.emit_bin("ushr", byte32, shift);
        let mask15 = self.emit_iconst(KTy::I32, 15);
        let nib = self.emit_bin("and", shifted, mask15);
        let qval = self.emit_e2m1_lut_load(nib);

        // sc = e4m3_to_f32(scale_buf[scale_base + bi])
        let sc_ptr = self.buffers.get(&q.scale_buf).map_or(0, |&(v, _)| v);
        let sc_off = self.emit_bin("iadd", sb64, bi64);
        let sc_addr = self.emit_bin("ptradd", sc_ptr, sc_off);
        let sc_byte = self.fresh_val();
        self.push_inst(format!("v{sc_byte} = load.i8 v{sc_addr}"));
        let sc_u32 = self.coerce_val(sc_byte, KTy::I8, KTy::I32, true);
        let sc_f = self.fresh_val();
        self.push_inst(format!("v{sc_f} = call @laminar_e4m3_to_f32(v{sc_u32})"));
        let full_sc = if let Some(outer) = &q.outer_scale {
            let (ov, ot) = self.emit_expr(outer);
            let of = self.coerce_val(ov, ot, KTy::F32, false);
            self.emit_bin("fmul", sc_f, of)
        } else {
            sc_f
        };
        let prod = self.emit_bin("fmul", qval, full_sc);
        (prod, KTy::F32)
    }

    fn emit_e2m1_lut_load(&mut self, nib_i32: usize) -> usize {
        let base = self.fresh_val();
        self.push_inst(format!("v{base} = symbol_addr @laminar_e2m1_lut"));
        let idx64 = self.coerce_val(nib_i32, KTy::I32, KTy::I64, true);
        let four = self.emit_iconst(KTy::I64, 4);
        let off = self.emit_bin("imul", idx64, four);
        let addr = self.emit_bin("ptradd", base, off);
        let res = self.fresh_val();
        self.push_inst(format!("v{res} = load.f32 v{addr}"));
        res
    }

    fn expr_is_unsigned(&self, expr: &BlockExpr) -> bool {
        match expr {
            BlockExpr::UIntLit(..) | BlockExpr::Builtin(_) => true,
            BlockExpr::Var(n) => {
                if let Some(&(_, st, _)) = self.scalars.get(n) {
                    return st.is_unsigned_int();
                }
                self.slots
                    .get(n)
                    .is_some_and(|s| s.scalar_ty.is_unsigned_int())
            }
            BlockExpr::Cast { to, .. } => to.is_unsigned_int(),
            BlockExpr::Load { elem_ty, .. } => elem_ty.is_unsigned_int(),
            BlockExpr::Binary { lhs, rhs, .. } => {
                self.expr_is_unsigned(lhs) || self.expr_is_unsigned(rhs)
            }
            _ => false,
        }
    }

    fn coerce_to_bool_i8(&mut self, val: usize, ty: KTy) -> usize {
        if ty == KTy::I8 {
            return val;
        }
        let zero = self.emit_iconst(ty, 0);
        self.emit_icmp("ne", val, zero)
    }

    fn coerce_val(&mut self, val: usize, from: KTy, to: KTy, unsigned: bool) -> usize {
        if from == to {
            return val;
        }
        match (from.int_bits(), to.int_bits()) {
            (Some(fb), Some(tb)) if tb > fb => {
                let op = if unsigned { "uext" } else { "sext" };
                let r = self.fresh_val();
                self.push_inst(format!("v{r} = {op}.{} v{val}", to.name()));
                r
            }
            (Some(fb), Some(tb)) if tb < fb => {
                let r = self.fresh_val();
                self.push_inst(format!("v{r} = trunc.{} v{val}", to.name()));
                r
            }
            (Some(_), None) if to.is_float() => {
                let src = if from.int_bits().is_some_and(|b| b < 32) {
                    self.coerce_val(val, from, KTy::I32, unsigned)
                } else {
                    val
                };
                let op = if unsigned { "uitofp" } else { "sitofp" };
                let r = self.fresh_val();
                self.push_inst(format!("v{r} = {op}.{} v{src}", to.name()));
                r
            }
            (None, Some(tb)) if from.is_float() => {
                let target = if tb < 32 { KTy::I32 } else { to };
                let op = if unsigned { "fptoui" } else { "fptosi" };
                let r = self.fresh_val();
                self.push_inst(format!("v{r} = {op}.{} v{val}", target.name()));
                if target == to {
                    r
                } else {
                    self.coerce_val(r, target, to, unsigned)
                }
            }
            (None, None) if from == KTy::F32 && to == KTy::F64 => {
                let r = self.fresh_val();
                self.push_inst(format!("v{r} = fpext.f64 v{val}"));
                r
            }
            (None, None) if from == KTy::F64 && to == KTy::F32 => {
                let r = self.fresh_val();
                self.push_inst(format!("v{r} = fptrunc.f32 v{val}"));
                r
            }
            _ => val,
        }
    }

    fn emit_iconst(&mut self, ty: KTy, imm: i64) -> usize {
        let r = self.fresh_val();
        self.push_inst(format!("v{r} = iconst.{} {imm}", ty.name()));
        r
    }

    fn emit_fconst_f32(&mut self, val: f32) -> usize {
        let r = self.fresh_val();
        let bits = val.to_bits();
        self.push_inst(format!("v{r} = fconst.f32 {bits:#010x}"));
        r
    }

    fn emit_stack_addr(&mut self, slot_id: usize) -> usize {
        let r = self.fresh_val();
        self.push_inst(format!("v{r} = stack_addr ss{slot_id}"));
        r
    }

    fn emit_bin(&mut self, op: &str, a: usize, b: usize) -> usize {
        let r = self.fresh_val();
        self.push_inst(format!("v{r} = {op} v{a}, v{b}"));
        r
    }

    fn emit_icmp(&mut self, cc: &str, a: usize, b: usize) -> usize {
        let r = self.fresh_val();
        self.push_inst(format!("v{r} = icmp.{cc} v{a}, v{b}"));
        r
    }

    fn emit_fcmp(&mut self, cc: &str, a: usize, b: usize) -> usize {
        let r = self.fresh_val();
        self.push_inst(format!("v{r} = fcmp.{cc} v{a}, v{b}"));
        r
    }
}

fn is_cta_level_stmt(stmt: &BlockStmt, report: &BlockPassReport) -> bool {
    match stmt {
        BlockStmt::UniformIf { .. }
        | BlockStmt::UniformFor { .. }
        | BlockStmt::UniformEarlyReturn { .. }
        | BlockStmt::Sync(_)
        | BlockStmt::BlockReduce { .. }
        | BlockStmt::MmaTile(_)
        | BlockStmt::Pdl(_)
        | BlockStmt::Comment(_) => true,
        BlockStmt::Let { name, .. } | BlockStmt::Assign { name, .. } => {
            report.uniformity_vars.get(name).copied() == Some(Uniformity::CtaUniform)
        }
        BlockStmt::LocalArray { .. }
        | BlockStmt::Store { .. }
        | BlockStmt::VecStore(_)
        | BlockStmt::LanePredicated { .. }
        | BlockStmt::LaneIf { .. }
        | BlockStmt::LaneFor { .. }
        | BlockStmt::AsyncCopy(_) => false,
    }
}

const fn common_ty(a: KTy, b: KTy) -> KTy {
    if matches!(a, KTy::F64) || matches!(b, KTy::F64) {
        return KTy::F64;
    }
    if matches!(a, KTy::F32) || matches!(b, KTy::F32) {
        return KTy::F32;
    }
    if matches!(a, KTy::I64) || matches!(b, KTy::I64) {
        return KTy::I64;
    }
    if matches!(a, KTy::I32) || matches!(b, KTy::I32) {
        return KTy::I32;
    }
    if matches!(a, KTy::I16) || matches!(b, KTy::I16) {
        return KTy::I16;
    }
    KTy::I8
}

// ============================================================================
// Helper Usage Scanner & Inline Pure-Keel Codec Helpers
// ============================================================================

fn scan_block_helpers(stmts: &[BlockStmt], needs: &mut HelperNeeds) {
    for stmt in stmts {
        match stmt {
            BlockStmt::Let { expr, .. }
            | BlockStmt::Assign { expr, .. }
            | BlockStmt::UniformEarlyReturn { cond: expr }
            | BlockStmt::BlockReduce { value: expr, .. } => scan_expr_helpers(expr, needs),
            BlockStmt::Store { index, value, .. } => {
                scan_expr_helpers(index, needs);
                scan_expr_helpers(value, needs);
            }
            BlockStmt::VecStore(vs) => {
                scan_expr_helpers(&vs.index, needs);
                if let Some(v) = &vs.value {
                    scan_expr_helpers(v, needs);
                }
            }
            BlockStmt::UniformIf {
                cond,
                then_body,
                else_body,
            } => {
                scan_expr_helpers(cond, needs);
                scan_block_helpers(then_body, needs);
                scan_block_helpers(else_body, needs);
            }
            BlockStmt::UniformFor {
                start,
                end,
                step,
                body,
                ..
            } => {
                scan_expr_helpers(start, needs);
                scan_expr_helpers(end, needs);
                if let ForStep::Add(s) = step {
                    scan_expr_helpers(s, needs);
                }
                scan_block_helpers(body, needs);
            }
            BlockStmt::LanePredicated { cond, body } => {
                scan_expr_helpers(cond, needs);
                scan_lane_helpers(body, needs);
            }
            BlockStmt::LaneIf {
                cond,
                then_body,
                else_body,
            } => {
                scan_expr_helpers(cond, needs);
                scan_lane_helpers(then_body, needs);
                scan_lane_helpers(else_body, needs);
            }
            BlockStmt::LaneFor {
                start,
                end,
                step,
                body,
                ..
            } => {
                scan_expr_helpers(start, needs);
                scan_expr_helpers(end, needs);
                if let ForStep::Add(s) = step {
                    scan_expr_helpers(s, needs);
                }
                scan_lane_helpers(body, needs);
            }
            BlockStmt::MmaTile(mma) => {
                scan_block_helpers(&mma.fast_body, needs);
                if let MmaTailGuard::UniformGuarded {
                    guard_cond,
                    tail_fallback,
                } = &mma.tail_guard
                {
                    scan_expr_helpers(guard_cond, needs);
                    scan_block_helpers(tail_fallback, needs);
                }
            }
            _ => {}
        }
    }
}

fn scan_lane_helpers(stmts: &[LaneStmt], needs: &mut HelperNeeds) {
    for stmt in stmts {
        match stmt {
            LaneStmt::Let { expr, .. } | LaneStmt::Assign { expr, .. } => {
                scan_expr_helpers(expr, needs);
            }
            LaneStmt::Store { index, value, .. } => {
                scan_expr_helpers(index, needs);
                scan_expr_helpers(value, needs);
            }
            LaneStmt::VecStore(vs) => {
                scan_expr_helpers(&vs.index, needs);
                if let Some(v) = &vs.value {
                    scan_expr_helpers(v, needs);
                }
            }
            LaneStmt::If {
                cond,
                then_body,
                else_body,
            } => {
                scan_expr_helpers(cond, needs);
                scan_lane_helpers(then_body, needs);
                scan_lane_helpers(else_body, needs);
            }
            LaneStmt::For {
                start,
                end,
                step,
                body,
                ..
            } => {
                scan_expr_helpers(start, needs);
                scan_expr_helpers(end, needs);
                if let ForStep::Add(s) = step {
                    scan_expr_helpers(s, needs);
                }
                scan_lane_helpers(body, needs);
            }
            _ => {}
        }
    }
}

fn scan_expr_helpers(expr: &BlockExpr, needs: &mut HelperNeeds) {
    match expr {
        BlockExpr::CodecConvert { op, expr } => {
            match op {
                CodecConvertOp::F32ToBf16 | CodecConvertOp::F32ToF16 => needs.f32_to_bf16 = true,
                CodecConvertOp::E4m3ToF32 => needs.e4m3_to_f32 = true,
                CodecConvertOp::F32ToE4m3 => needs.f32_to_e4m3 = true,
                CodecConvertOp::E2m1NibbleToF32 => needs.e2m1_lut = true,
                CodecConvertOp::F32ToE2m1Nibble => needs.f32_to_e2m1 = true,
                _ => {}
            }
            scan_expr_helpers(expr, needs);
        }
        BlockExpr::Unary { op, expr } => {
            match op {
                BlockUnaryOp::Exp | BlockUnaryOp::Sigmoid | BlockUnaryOp::Silu => {
                    needs.expf = true;
                }
                BlockUnaryOp::Tanh => needs.tanhf = true,
                BlockUnaryOp::Sin => needs.sinf = true,
                BlockUnaryOp::Cos => needs.cosf = true,
                _ => {}
            }
            scan_expr_helpers(expr, needs);
        }
        BlockExpr::Cast { expr, .. } | BlockExpr::WarpReduce { value: expr, .. } => {
            scan_expr_helpers(expr, needs);
        }
        BlockExpr::Binary { op, lhs, rhs } => {
            if matches!(op, BlockBinaryOp::Pow) {
                needs.powf = true;
            }
            scan_expr_helpers(lhs, needs);
            scan_expr_helpers(rhs, needs);
        }
        BlockExpr::WarpShuffleXor {
            value: lhs,
            mask: rhs,
        } => {
            scan_expr_helpers(lhs, needs);
            scan_expr_helpers(rhs, needs);
        }
        BlockExpr::Fma { a, b, c } => {
            scan_expr_helpers(a, needs);
            scan_expr_helpers(b, needs);
            scan_expr_helpers(c, needs);
        }
        BlockExpr::Select {
            cond,
            then_val,
            else_val,
        } => {
            scan_expr_helpers(cond, needs);
            scan_expr_helpers(then_val, needs);
            scan_expr_helpers(else_val, needs);
        }
        BlockExpr::Load { index, .. } => scan_expr_helpers(index, needs),
        BlockExpr::VecLoad(vl) => scan_expr_helpers(&vl.index, needs),
        BlockExpr::QuantRead(q) => {
            needs.e2m1_lut = true;
            needs.e4m3_to_f32 = true;
            scan_expr_helpers(&q.data_base, needs);
            scan_expr_helpers(&q.scale_base, needs);
            scan_expr_helpers(&q.block_index, needs);
            scan_expr_helpers(&q.n_blocks, needs);
            scan_expr_helpers(&q.elem_in_block, needs);
            if let Some(o) = &q.outer_scale {
                scan_expr_helpers(o, needs);
            }
        }
        _ => {}
    }
}

fn emit_e2m1_lut_data(out: &mut String) {
    let vals: [f32; 16] = [
        0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
    ];
    let items: Vec<String> = vals
        .iter()
        .map(|v| format!("i32 {}", v.to_bits().cast_signed()))
        .collect();
    let _ = writeln!(
        out,
        "data @laminar_e2m1_lut = const align 4 {{ {} }}",
        items.join(", ")
    );
}

fn emit_helper_f32_to_bf16(out: &mut String) {
    out.push_str(
        r"
func @laminar_f32_to_bf16(f32) -> i16 cc(c) local {
b0(v0: f32):
    v1 = bitcast.i32 v0
    v2 = iconst.i32 16
    v3 = ushr v1, v2
    v4 = iconst.i32 1
    v5 = and v3, v4
    v6 = iconst.i32 32767
    v7 = iadd v1, v6
    v8 = iadd v7, v5
    v9 = ushr v8, v2
    v10 = trunc.i16 v9
    return v10
}
",
    );
}

fn emit_helper_e4m3_to_f32(out: &mut String) {
    out.push_str(
        r"
func @laminar_e4m3_to_f32(i32) -> f32 cc(c) local {
b0(v0: i32):
    v1 = iconst.i32 7
    v2 = ushr v0, v1
    v3 = iconst.i32 1
    v4 = and v2, v3
    v5 = iconst.i32 3
    v6 = ushr v0, v5
    v7 = iconst.i32 15
    v8 = and v6, v7
    v9 = and v0, v1
    v10 = iconst.i32 0
    v11 = icmp.eq v8, v10
    brif v11, b1, b2
b1:
    v12 = uitofp.f32 v9
    v13 = fconst.f32 0x3b000000
    v14 = fmul v12, v13
    jump b3(v14)
b2:
    v15 = iconst.i32 120
    v16 = iadd v8, v15
    v17 = iconst.i32 23
    v18 = shl v16, v17
    v19 = iconst.i32 20
    v20 = shl v9, v19
    v21 = or v18, v20
    v22 = bitcast.f32 v21
    jump b3(v22)
b3(v23: f32):
    v24 = icmp.ne v4, v10
    v25 = fneg v23
    v26 = select v24, v25, v23
    return v26
}
",
    );
}

fn emit_helper_f32_to_e4m3(out: &mut String) {
    out.push_str(
        r"
func @laminar_f32_to_e4m3(f32) -> i32 cc(c) local {
b0(v0: f32):
    v1 = fconst.f32 0x00000000
    v2 = fcmp.lt v0, v1
    v3 = iconst.i32 128
    v4 = iconst.i32 0
    v5 = select v2, v3, v4
    v6 = fabs v0
    v7 = fconst.f32 0x43e00000
    v8 = fmin v6, v7
    v9 = fcmp.eq v8, v1
    brif v9, b1, b2
b1:
    return v5
b2:
    v10 = fconst.f32 0x3c800000
    v11 = fcmp.lt v8, v10
    brif v11, b3, b4
b3:
    v12 = fconst.f32 0x44000000
    v13 = fmul v8, v12
    v14 = fnearest v13
    v15 = fptoui.i32 v14
    v16 = iconst.i32 8
    v17 = icmp.uge v15, v16
    v18 = select v17, v16, v15
    v19 = or v5, v18
    return v19
b4:
    v20 = bitcast.i32 v8
    v21 = iconst.i32 23
    v22 = ushr v20, v21
    v23 = iconst.i32 255
    v24 = and v22, v23
    v25 = iconst.i32 120
    v26 = isub v24, v25
    v27 = iconst.i32 8388607
    v28 = and v20, v27
    v29 = iconst.i32 20
    v30 = ushr v28, v29
    v31 = iconst.i32 15
    v32 = icmp.sge v26, v31
    v33 = select v32, v31, v26
    v34 = iconst.i32 6
    v35 = icmp.ugt v30, v34
    v36 = and v32, v35
    v37 = select v36, v34, v30
    v38 = iconst.i32 3
    v39 = shl v33, v38
    v40 = or v5, v39
    v41 = or v40, v37
    return v41
}
",
    );
}

fn emit_helper_f32_to_e2m1(out: &mut String) {
    out.push_str(
        r"
func @laminar_f32_to_e2m1(f32) -> i32 cc(c) local {
b0(v0: f32):
    v1 = fconst.f32 0x00000000
    v2 = fcmp.lt v0, v1
    v3 = iconst.i32 8
    v4 = iconst.i32 0
    v5 = select v2, v3, v4
    v6 = fabs v0
    v7 = fconst.f32 0x40c00000
    v8 = fmin v6, v7
    v9 = fconst.f32 0x3e800000
    v10 = fcmp.lt v8, v9
    v11 = fconst.f32 0x3f400000
    v12 = fcmp.lt v8, v11
    v13 = fconst.f32 0x3fa00000
    v14 = fcmp.lt v8, v13
    v15 = fconst.f32 0x3fe00000
    v16 = fcmp.lt v8, v15
    v17 = fconst.f32 0x40200000
    v18 = fcmp.lt v8, v17
    v19 = fconst.f32 0x40600000
    v20 = fcmp.lt v8, v19
    v21 = fconst.f32 0x40a00000
    v22 = fcmp.lt v8, v21
    v23 = iconst.i32 7
    v24 = iconst.i32 6
    v25 = select v22, v24, v23
    v26 = iconst.i32 5
    v27 = select v20, v26, v25
    v28 = iconst.i32 4
    v29 = select v18, v28, v27
    v30 = iconst.i32 3
    v31 = select v16, v30, v29
    v32 = iconst.i32 2
    v33 = select v14, v32, v31
    v34 = iconst.i32 1
    v35 = select v12, v34, v33
    v36 = select v10, v4, v35
    v37 = or v5, v36
    return v37
}
",
    );
}
