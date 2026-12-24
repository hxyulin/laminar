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
        AsyncCopyOp, AtomicOp, BlockBinaryOp, BlockBuiltin, BlockExpr, BlockKernel,
        BlockQuantAccess, BlockReduceOp, BlockStmt, BlockType, BlockUnaryOp, CodecConvertOp,
        CopyTileOp, ForStep, FragStoreOp, LaneStmt, MemSpace, MmaAccumOp, MmaTailGuard, ScalarType,
        SwizzleMode, Uniformity,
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
            ScalarType::Bool | ScalarType::I8 | ScalarType::U8 | ScalarType::Fp8E4m3 => Self::I8,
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
            | ScalarType::Fp8E4m3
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
    logf: bool,
    tanhf: bool,
    sinf: bool,
    cosf: bool,
    powf: bool,
    f32_to_bf16: bool,
    f16_to_f32: bool,
    f32_to_f16: bool,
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
    if needs.logf {
        let _ = writeln!(module, "decl @logf(f32) -> f32");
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
    if needs.f16_to_f32 {
        emit_helper_f16_to_f32(&mut module);
    }
    if needs.f32_to_f16 {
        emit_helper_f32_to_f16(&mut module);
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
    emit_grid_loop_thunk(&mut module, kernel);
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
    /// Implicit grid coordinate parameter value IDs (`bx`, `by`, `bz`, `grid_x`, `grid_y`).
    param_bx: usize,
    param_by: usize,
    param_bz: usize,
    param_grid_x: usize,
    param_grid_y: usize,
    /// Current `tid` SSA value (`i32`) when inside a per-lane SPMD phase loop.
    cur_tid: Option<usize>,
    /// Precomputed warp-op results for the current barrier-split statement:
    /// maps AST node pointer -> `(slot_id, result_ty, indexed_by_warp)`.
    warp_precomputed: BTreeMap<usize, (usize, KTy, bool)>,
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
            param_bz: 0,
            param_grid_x: 0,
            param_grid_y: 0,
            cur_tid: None,
            warp_precomputed: BTreeMap::new(),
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

    #[expect(
        clippy::too_many_lines,
        reason = "Emits Keel function parameters, shared slots with static init, and lowered body."
    )]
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
        self.param_bz = self.fresh_val();
        self.param_grid_x = self.fresh_val();
        self.param_grid_y = self.fresh_val();
        sig_tys.extend([KTy::I32, KTy::I32, KTy::I32, KTy::I32, KTy::I32]);
        entry_params.extend([
            (self.param_bx, KTy::I32),
            (self.param_by, KTy::I32),
            (self.param_bz, KTy::I32),
            (self.param_grid_x, KTy::I32),
            (self.param_grid_y, KTy::I32),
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
        for alloc in self.kernel.shared_allocs.clone() {
            if let Some(vals) = alloc.init_values {
                for (i, v) in vals.into_iter().enumerate() {
                    let lit = match alloc.elem_ty {
                        ScalarType::Bool => BlockExpr::BoolLit(v != 0.0),
                        ScalarType::Fp8E4m3 => BlockExpr::UIntLit(
                            u64::from(crate::dsl::scalar_codec::f64_to_fp8_e4m3(v)),
                            ScalarType::U8,
                        ),
                        ScalarType::F16 => BlockExpr::UIntLit(
                            u64::from(crate::dsl::scalar_codec::f64_to_f16(v)),
                            ScalarType::U16,
                        ),
                        ScalarType::Bf16 => BlockExpr::UIntLit(
                            u64::from(crate::dsl::scalar_codec::f64_to_bf16(v)),
                            ScalarType::U16,
                        ),
                        ScalarType::F32 | ScalarType::F64 => BlockExpr::FloatLit(v, alloc.elem_ty),
                        ScalarType::I8 | ScalarType::I16 | ScalarType::I32 | ScalarType::I64 =>
                        {
                            #[expect(
                                clippy::cast_possible_truncation,
                                reason = "Static LUT integer literal"
                            )]
                            BlockExpr::IntLit(v as i64, alloc.elem_ty)
                        }
                        ScalarType::U8 | ScalarType::U16 | ScalarType::U32 | ScalarType::U64 =>
                        {
                            #[expect(
                                clippy::cast_possible_truncation,
                                clippy::cast_sign_loss,
                                reason = "Static LUT unsigned literal"
                            )]
                            BlockExpr::UIntLit(v as u64, alloc.elem_ty)
                        }
                    };
                    self.emit_mem_store(
                        MemSpace::Shared,
                        &alloc.name,
                        alloc.elem_ty,
                        &BlockExpr::UIntLit(i as u64, ScalarType::U32),
                        &lit,
                    );
                }
            }
        }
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
                BlockStmt::Let { name, ty, .. } => match ty {
                    BlockType::Vector { elem, lanes } => {
                        self.ensure_local_array_slot(name, *elem, usize::from(*lanes));
                    }
                    BlockType::Scalar(s)
                    | BlockType::Array { elem: s, .. }
                    | BlockType::TileFragment { elem: s, .. } => {
                        self.ensure_var_slot(name, *s);
                    }
                },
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
                BlockStmt::FragZero {
                    name,
                    rows,
                    cols,
                    elem_ty,
                } => {
                    if !self.slots.contains_key(name) {
                        let kt = KTy::from_scalar(*elem_ty);
                        let count = usize::from(*rows) * usize::from(*cols);
                        let bytes = kt.byte_size().saturating_mul(count as u32);
                        let slot_id = self.alloc_slot(bytes, kt.byte_size().max(4));
                        self.slots.insert(
                            name.clone(),
                            SlotInfo {
                                slot_id,
                                elem_ty: kt,
                                scalar_ty: *elem_ty,
                                per_lane: false,
                                array_len: count,
                            },
                        );
                    }
                }
                BlockStmt::FragStore(fs) => {
                    if let Some(MmaTailGuard::UniformGuarded { tail_fallback, .. }) = &fs.guard {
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
                LaneStmt::Let { name, ty, .. } => match ty {
                    BlockType::Vector { elem, lanes } => {
                        self.ensure_local_array_slot(name, *elem, usize::from(*lanes));
                    }
                    BlockType::Scalar(s)
                    | BlockType::Array { elem: s, .. }
                    | BlockType::TileFragment { elem: s, .. } => {
                        self.ensure_var_slot_with_uniformity(name, *s, true);
                    }
                },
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
        reason = "Lowers CTA-uniform control flow, early returns, loops, warp ops, and BlockReduce into Keel SSA basic blocks."
    )]
    fn lower_cta_stmt(&mut self, stmt: &BlockStmt) {
        if block_stmt_has_warp_op(stmt) {
            self.lower_warp_op_stmt(stmt);
            return;
        }
        match stmt {
            BlockStmt::Let { name, expr, .. } | BlockStmt::Assign { name, expr } => {
                if let BlockExpr::VecLoad(vl) = expr {
                    self.emit_vec_load_to_local(name, vl);
                } else {
                    let (val, vty) = self.emit_expr(expr);
                    self.store_var(name, val, vty);
                }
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
            BlockStmt::CopyTile(ct) => self.lower_copy_tile(ct),
            BlockStmt::FragZero {
                name,
                rows,
                cols,
                elem_ty,
            } => self.lower_frag_zero(name, *rows, *cols, *elem_ty),
            BlockStmt::MmaAccum(ma) => self.lower_mma_accum(ma),
            BlockStmt::FragStore(fs) => self.lower_frag_store(fs),
            _ => {}
        }
    }

    fn emit_keel_swizzle_offset(
        &mut self,
        swizzle: SwizzleMode,
        row64: usize,
        col64: usize,
        stride64: usize,
    ) -> usize {
        let r_st = self.emit_bin("imul", row64, stride64);
        let linear = self.emit_bin("iadd", r_st, col64);
        match swizzle {
            SwizzleMode::None => linear,
            SwizzleMode::Xor { bits, base, shift } => {
                let shifted_r = if base == 0 {
                    row64
                } else {
                    let b = self.emit_iconst(KTy::I64, i64::from(base));
                    self.emit_bin("ushr", row64, b)
                };
                let mask_val = (1i64 << bits) - 1;
                let mask = self.emit_iconst(KTy::I64, mask_val);
                let masked = self.emit_bin("and", shifted_r, mask);
                let sh = self.emit_iconst(KTy::I64, i64::from(shift));
                let xbits = self.emit_bin("shl", masked, sh);
                self.emit_bin("xor", linear, xbits)
            }
        }
    }

    fn emit_keel_mem_addr_val(
        &mut self,
        space: MemSpace,
        buf: &str,
        idx64: usize,
    ) -> (usize, KTy, ScalarType) {
        match space {
            MemSpace::Global | MemSpace::Constant => {
                let &(base_ptr, st) = self.buffers.get(buf).unwrap_or(&(0, ScalarType::F32));
                let mem_ty = KTy::from_scalar(st);
                let stride = self.emit_iconst(KTy::I64, i64::from(mem_ty.byte_size()));
                let byte_off = self.emit_bin("imul", idx64, stride);
                let addr = self.emit_bin("ptradd", base_ptr, byte_off);
                (addr, mem_ty, st)
            }
            MemSpace::Shared | MemSpace::Register => {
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
        }
    }

    fn emit_keel_elem_to_f32(&mut self, raw: usize, mem_ty: KTy, st: ScalarType) -> usize {
        match st {
            ScalarType::Bf16 => {
                let u32v = self.coerce_val(raw, mem_ty, KTy::I32, true);
                let sh = self.emit_iconst(KTy::I32, 16);
                let shifted = self.emit_bin("shl", u32v, sh);
                let r = self.fresh_val();
                self.push_inst(format!("v{r} = bitcast.f32 v{shifted}"));
                r
            }
            ScalarType::F16 => {
                let u32v = self.coerce_val(raw, mem_ty, KTy::I32, true);
                let r = self.fresh_val();
                self.push_inst(format!("v{r} = call @laminar_f16_to_f32(v{u32v})"));
                r
            }
            _ => self.coerce_val(raw, mem_ty, KTy::F32, st.is_unsigned_int()),
        }
    }

    fn emit_expr_u64(&mut self, expr: &BlockExpr) -> usize {
        let (v, t) = self.emit_expr(expr);
        self.coerce_val(v, t, KTy::I64, true)
    }

    fn lower_copy_tile(&mut self, ct: &CopyTileOp) {
        let src_off = self.emit_expr_u64(&ct.src_offset);
        let src_st = self.emit_expr_u64(&ct.src_stride);
        let dst_off = self.emit_expr_u64(&ct.dst_offset);
        let dst_st = self.emit_expr_u64(&ct.dst_stride);
        let rlim = match &ct.row_limit {
            Some(e) => self.emit_expr_u64(e),
            None => self.emit_iconst(KTy::I64, i64::from(ct.rows)),
        };
        let clim = match &ct.col_limit {
            Some(e) => self.emit_expr_u64(e),
            None => self.emit_iconst(KTy::I64, i64::from(ct.cols)),
        };

        let swizzle_src = ct.src_space == MemSpace::Shared && ct.dst_space != MemSpace::Shared;
        let swizzle_dst = ct.dst_space == MemSpace::Shared;

        let zero_r = self.emit_iconst(KTy::I64, 0);
        let r_p = self.fresh_val();
        let r_hdr = self.new_block(&[(r_p, KTy::I64)]);
        let r_body = self.new_block(&[]);
        let r_exit = self.new_block(&[]);
        self.terminate(format!("jump b{r_hdr}(v{zero_r})"));

        self.switch_to(r_hdr);
        let r_max = self.emit_iconst(KTy::I64, i64::from(ct.rows));
        let r_cond = self.emit_icmp("ult", r_p, r_max);
        self.terminate(format!("brif v{r_cond}, b{r_body}, b{r_exit}"));

        self.switch_to(r_body);
        let zero_c = self.emit_iconst(KTy::I64, 0);
        let c_p = self.fresh_val();
        let c_hdr = self.new_block(&[(c_p, KTy::I64)]);
        let c_body = self.new_block(&[]);
        let c_exit = self.new_block(&[]);
        self.terminate(format!("jump b{c_hdr}(v{zero_c})"));

        self.switch_to(c_hdr);
        let c_max = self.emit_iconst(KTy::I64, i64::from(ct.cols));
        let c_cond = self.emit_icmp("ult", c_p, c_max);
        self.terminate(format!("brif v{c_cond}, b{c_body}, b{c_exit}"));

        self.switch_to(c_body);
        let in_r = self.emit_icmp("ult", r_p, rlim);
        let in_c = self.emit_icmp("ult", c_p, clim);
        let in_b = self.emit_bin("and", in_r, in_c);
        let dst_rel = if swizzle_dst {
            self.emit_keel_swizzle_offset(ct.swizzle, r_p, c_p, dst_st)
        } else {
            let t = self.emit_bin("imul", r_p, dst_st);
            self.emit_bin("iadd", t, c_p)
        };
        let dst_idx = self.emit_bin("iadd", dst_off, dst_rel);
        let (dst_addr, dst_mem_ty, _) =
            self.emit_keel_mem_addr_val(ct.dst_space, &ct.dst_buf, dst_idx);

        let ib_blk = self.new_block(&[]);
        let oob_blk = self.new_block(&[]);
        let next_blk = self.new_block(&[]);
        self.terminate(format!("brif v{in_b}, b{ib_blk}, b{oob_blk}"));

        self.switch_to(ib_blk);
        let src_rel = if swizzle_src {
            self.emit_keel_swizzle_offset(ct.swizzle, r_p, c_p, src_st)
        } else {
            let t = self.emit_bin("imul", r_p, src_st);
            self.emit_bin("iadd", t, c_p)
        };
        let src_idx = self.emit_bin("iadd", src_off, src_rel);
        let (src_addr, src_mem_ty, src_scalar_ty) =
            self.emit_keel_mem_addr_val(ct.src_space, &ct.src_buf, src_idx);
        let raw = self.fresh_val();
        self.push_inst(format!("v{raw} = load.{} v{src_addr}", src_mem_ty.name()));
        let cv = self.coerce_val(raw, src_mem_ty, dst_mem_ty, src_scalar_ty.is_unsigned_int());
        self.push_inst(format!("store v{cv}, v{dst_addr}"));
        self.terminate(format!("jump b{next_blk}"));

        self.switch_to(oob_blk);
        if ct.dst_space == MemSpace::Shared {
            let zv = match dst_mem_ty {
                KTy::F32 => self.emit_fconst_f32(0.0),
                KTy::F64 => {
                    let r = self.fresh_val();
                    self.push_inst(format!("v{r} = fconst.f64 0x0000000000000000"));
                    r
                }
                other => self.emit_iconst(other, 0),
            };
            self.push_inst(format!("store v{zv}, v{dst_addr}"));
        }
        self.terminate(format!("jump b{next_blk}"));

        self.switch_to(next_blk);
        let one_c = self.emit_iconst(KTy::I64, 1);
        let c_next = self.emit_bin("iadd", c_p, one_c);
        self.terminate(format!("jump b{c_hdr}(v{c_next})"));

        self.switch_to(c_exit);
        let one_r = self.emit_iconst(KTy::I64, 1);
        let r_next = self.emit_bin("iadd", r_p, one_r);
        self.terminate(format!("jump b{r_hdr}(v{r_next})"));

        self.switch_to(r_exit);
    }

    fn lower_frag_zero(&mut self, name: &str, rows: u8, cols: u8, elem_ty: ScalarType) {
        let total = i64::from(rows) * i64::from(cols);
        let kt = KTy::from_scalar(elem_ty);
        let slot_id = self.slots.get(name).map_or(0, |s| s.slot_id);
        let base_ptr = self.emit_stack_addr(slot_id);
        let zv = match kt {
            KTy::F32 => self.emit_fconst_f32(0.0),
            KTy::F64 => {
                let r = self.fresh_val();
                self.push_inst(format!("v{r} = fconst.f64 0x0000000000000000"));
                r
            }
            other => self.emit_iconst(other, 0),
        };
        let zero_i = self.emit_iconst(KTy::I64, 0);
        let i_p = self.fresh_val();
        let hdr = self.new_block(&[(i_p, KTy::I64)]);
        let body = self.new_block(&[]);
        let exit = self.new_block(&[]);
        self.terminate(format!("jump b{hdr}(v{zero_i})"));

        self.switch_to(hdr);
        let lim = self.emit_iconst(KTy::I64, total);
        let cond = self.emit_icmp("ult", i_p, lim);
        self.terminate(format!("brif v{cond}, b{body}, b{exit}"));

        self.switch_to(body);
        let esz = self.emit_iconst(KTy::I64, i64::from(kt.byte_size()));
        let boff = self.emit_bin("imul", i_p, esz);
        let addr = self.emit_bin("ptradd", base_ptr, boff);
        self.push_inst(format!("store v{zv}, v{addr}"));
        let one = self.emit_iconst(KTy::I64, 1);
        let inext = self.emit_bin("iadd", i_p, one);
        self.terminate(format!("jump b{hdr}(v{inext})"));

        self.switch_to(exit);
    }

    fn lower_mma_accum(&mut self, ma: &MmaAccumOp) {
        let a_off = self.emit_expr_u64(&ma.a_offset);
        let a_st = self.emit_expr_u64(&ma.a_stride);
        let b_off = self.emit_expr_u64(&ma.b_offset);
        let b_st = self.emit_expr_u64(&ma.b_stride);

        let n64 = self.emit_iconst(KTy::I64, i64::from(ma.n));
        let zero_r = self.emit_iconst(KTy::I64, 0);
        let r_p = self.fresh_val();
        let r_hdr = self.new_block(&[(r_p, KTy::I64)]);
        let r_body = self.new_block(&[]);
        let r_exit = self.new_block(&[]);
        self.terminate(format!("jump b{r_hdr}(v{zero_r})"));

        self.switch_to(r_hdr);
        let m_lim = self.emit_iconst(KTy::I64, i64::from(ma.m));
        let r_cond = self.emit_icmp("ult", r_p, m_lim);
        self.terminate(format!("brif v{r_cond}, b{r_body}, b{r_exit}"));

        self.switch_to(r_body);
        let zero_c = self.emit_iconst(KTy::I64, 0);
        let c_p = self.fresh_val();
        let c_hdr = self.new_block(&[(c_p, KTy::I64)]);
        let c_body = self.new_block(&[]);
        let c_exit = self.new_block(&[]);
        self.terminate(format!("jump b{c_hdr}(v{zero_c})"));

        self.switch_to(c_hdr);
        let c_cond = self.emit_icmp("ult", c_p, n64);
        self.terminate(format!("brif v{c_cond}, b{c_body}, b{c_exit}"));

        self.switch_to(c_body);
        let rn = self.emit_bin("imul", r_p, n64);
        let f_idx = self.emit_bin("iadd", rn, c_p);
        let (f_addr, _, _) = self.emit_keel_mem_addr_val(MemSpace::Register, &ma.acc, f_idx);
        let init_acc = self.fresh_val();
        self.push_inst(format!("v{init_acc} = load.f32 v{f_addr}"));

        let zero_k = self.emit_iconst(KTy::I64, 0);
        let k_p = self.fresh_val();
        let acc_p = self.fresh_val();
        let k_hdr = self.new_block(&[(k_p, KTy::I64), (acc_p, KTy::F32)]);
        let k_body = self.new_block(&[]);
        let k_exit = self.new_block(&[]);
        self.terminate(format!("jump b{k_hdr}(v{zero_k}, v{init_acc})"));

        self.switch_to(k_hdr);
        let k_lim = self.emit_iconst(KTy::I64, i64::from(ma.k));
        let k_cond = self.emit_icmp("ult", k_p, k_lim);
        self.terminate(format!("brif v{k_cond}, b{k_body}, b{k_exit}"));

        self.switch_to(k_body);
        let a_rel = self.emit_keel_swizzle_offset(ma.a_swizzle, r_p, k_p, a_st);
        let a_idx = self.emit_bin("iadd", a_off, a_rel);
        let (a_addr, a_mem_ty, _) = self.emit_keel_mem_addr_val(MemSpace::Shared, &ma.a_buf, a_idx);
        let a_raw = self.fresh_val();
        self.push_inst(format!("v{a_raw} = load.{} v{a_addr}", a_mem_ty.name()));
        let a_f32 = self.emit_keel_elem_to_f32(a_raw, a_mem_ty, ma.a_ty);

        let b_rel = if ma.b_transposed {
            self.emit_keel_swizzle_offset(ma.b_swizzle, c_p, k_p, b_st)
        } else {
            self.emit_keel_swizzle_offset(ma.b_swizzle, k_p, c_p, b_st)
        };
        let b_idx = self.emit_bin("iadd", b_off, b_rel);
        let (b_addr, b_mem_ty, _) = self.emit_keel_mem_addr_val(MemSpace::Shared, &ma.b_buf, b_idx);
        let b_raw = self.fresh_val();
        self.push_inst(format!("v{b_raw} = load.{} v{b_addr}", b_mem_ty.name()));
        let b_f32 = self.emit_keel_elem_to_f32(b_raw, b_mem_ty, ma.b_ty);

        let prod = self.emit_bin("fmul", a_f32, b_f32);
        let next_acc = self.emit_bin("fadd", acc_p, prod);
        let one_k = self.emit_iconst(KTy::I64, 1);
        let k_next = self.emit_bin("iadd", k_p, one_k);
        self.terminate(format!("jump b{k_hdr}(v{k_next}, v{next_acc})"));

        self.switch_to(k_exit);
        self.push_inst(format!("store v{acc_p}, v{f_addr}"));
        let one_c = self.emit_iconst(KTy::I64, 1);
        let c_next = self.emit_bin("iadd", c_p, one_c);
        self.terminate(format!("jump b{c_hdr}(v{c_next})"));

        self.switch_to(c_exit);
        let one_r = self.emit_iconst(KTy::I64, 1);
        let r_next = self.emit_bin("iadd", r_p, one_r);
        self.terminate(format!("jump b{r_hdr}(v{r_next})"));

        self.switch_to(r_exit);
    }

    fn lower_frag_store(&mut self, fs: &FragStoreOp) {
        if let Some(MmaTailGuard::UniformGuarded {
            guard_cond,
            tail_fallback,
        }) = &fs.guard
        {
            let (cv, ct) = self.emit_expr(guard_cond);
            let c8 = self.coerce_to_bool_i8(cv, ct);
            let fast_blk = self.new_block(&[]);
            let fb_blk = self.new_block(&[]);
            let merge_blk = self.new_block(&[]);
            self.terminate(format!("brif v{c8}, b{fast_blk}, b{fb_blk}"));
            self.switch_to(fast_blk);
            self.lower_frag_store_body(fs);
            if !self.terminated {
                self.terminate(format!("jump b{merge_blk}"));
            }
            self.switch_to(fb_blk);
            self.lower_block_stmts(tail_fallback);
            if !self.terminated {
                self.terminate(format!("jump b{merge_blk}"));
            }
            self.switch_to(merge_blk);
        } else {
            self.lower_frag_store_body(fs);
        }
    }

    fn lower_frag_store_body(&mut self, fs: &FragStoreOp) {
        let dst_off = self.emit_expr_u64(&fs.dst_offset);
        let dst_st = self.emit_expr_u64(&fs.dst_stride);
        let rlim = match &fs.row_limit {
            Some(e) => self.emit_expr_u64(e),
            None => self.emit_iconst(KTy::I64, i64::from(fs.m)),
        };
        let clim = match &fs.col_limit {
            Some(e) => self.emit_expr_u64(e),
            None => self.emit_iconst(KTy::I64, i64::from(fs.n)),
        };
        let n64 = self.emit_iconst(KTy::I64, i64::from(fs.n));

        let zero_r = self.emit_iconst(KTy::I64, 0);
        let r_p = self.fresh_val();
        let r_hdr = self.new_block(&[(r_p, KTy::I64)]);
        let r_body = self.new_block(&[]);
        let r_exit = self.new_block(&[]);
        self.terminate(format!("jump b{r_hdr}(v{zero_r})"));

        self.switch_to(r_hdr);
        let m_lim = self.emit_iconst(KTy::I64, i64::from(fs.m));
        let r_cond1 = self.emit_icmp("ult", r_p, m_lim);
        let r_cond2 = self.emit_icmp("ult", r_p, rlim);
        let r_cond = self.emit_bin("and", r_cond1, r_cond2);
        self.terminate(format!("brif v{r_cond}, b{r_body}, b{r_exit}"));

        self.switch_to(r_body);
        let zero_c = self.emit_iconst(KTy::I64, 0);
        let c_p = self.fresh_val();
        let c_hdr = self.new_block(&[(c_p, KTy::I64)]);
        let c_body = self.new_block(&[]);
        let c_exit = self.new_block(&[]);
        self.terminate(format!("jump b{c_hdr}(v{zero_c})"));

        self.switch_to(c_hdr);
        let c_cond1 = self.emit_icmp("ult", c_p, n64);
        let c_cond2 = self.emit_icmp("ult", c_p, clim);
        let c_cond = self.emit_bin("and", c_cond1, c_cond2);
        self.terminate(format!("brif v{c_cond}, b{c_body}, b{c_exit}"));

        self.switch_to(c_body);
        let rn = self.emit_bin("imul", r_p, n64);
        let f_idx = self.emit_bin("iadd", rn, c_p);
        let (f_addr, _, _) = self.emit_keel_mem_addr_val(MemSpace::Register, &fs.src, f_idx);
        let fv = self.fresh_val();
        self.push_inst(format!("v{fv} = load.f32 v{f_addr}"));
        let out_v = match fs.dst_ty {
            ScalarType::Bf16 => {
                let r = self.fresh_val();
                self.push_inst(format!("v{r} = call @laminar_f32_to_bf16(v{fv})"));
                r
            }
            ScalarType::F16 => {
                let r = self.fresh_val();
                self.push_inst(format!("v{r} = call @laminar_f32_to_f16(v{fv})"));
                r
            }
            other => {
                let dt = KTy::from_scalar(other);
                self.coerce_val(fv, KTy::F32, dt, other.is_unsigned_int())
            }
        };
        let row_base = self.emit_bin("imul", r_p, dst_st);
        let elem_off = self.emit_bin("iadd", row_base, c_p);
        let d_idx = self.emit_bin("iadd", dst_off, elem_off);
        let (d_addr, _, _) = self.emit_keel_mem_addr_val(fs.dst_space, &fs.dst_buf, d_idx);
        self.push_inst(format!("store v{out_v}, v{d_addr}"));

        let one_c = self.emit_iconst(KTy::I64, 1);
        let c_next = self.emit_bin("iadd", c_p, one_c);
        self.terminate(format!("jump b{c_hdr}(v{c_next})"));

        self.switch_to(c_exit);
        let one_r = self.emit_iconst(KTy::I64, 1);
        let r_next = self.emit_bin("iadd", r_p, one_r);
        self.terminate(format!("jump b{r_hdr}(v{r_next})"));

        self.switch_to(r_exit);
    }

    fn lower_warp_op_stmt(&mut self, stmt: &BlockStmt) {
        self.warp_precomputed.clear();
        match stmt {
            BlockStmt::Let { expr, .. } | BlockStmt::Assign { expr, .. } => {
                self.precompute_warp_ops_in_expr(expr);
            }
            BlockStmt::Store { index, value, .. } => {
                self.precompute_warp_ops_in_expr(index);
                self.precompute_warp_ops_in_expr(value);
            }
            BlockStmt::AtomicRmw {
                dst,
                space,
                buf,
                elem_ty,
                index,
                value,
                op,
            } => {
                self.emit_atomic_rmw(dst.as_deref(), *space, buf, *elem_ty, index, value, *op);
            }
            BlockStmt::VecStore(vs) => {
                self.precompute_warp_ops_in_expr(&vs.index);
                if let Some(v) = &vs.value {
                    self.precompute_warp_ops_in_expr(v);
                }
            }
            _ => {}
        }
        self.lower_spmd_phase(std::slice::from_ref(stmt));
        self.warp_precomputed.clear();
    }

    #[expect(
        clippy::too_many_lines,
        reason = "Recursively lowers WarpShuffleXor and WarpReduce into multi-phase SPMD stack-slot exchanges."
    )]
    fn precompute_warp_ops_in_expr(&mut self, expr: &BlockExpr) {
        match expr {
            BlockExpr::WarpShuffleXor { value, mask } => {
                self.precompute_warp_ops_in_expr(value);
                self.precompute_warp_ops_in_expr(mask);

                // Phase 1: evaluate `value` and `mask` for all lanes `tid = 0..block_threads`.
                let in_slot = self.alloc_slot(8u32.saturating_mul(self.block_threads), 8);
                let mask_slot = self.alloc_slot(4u32.saturating_mul(self.block_threads), 4);

                let init_tid = self.emit_iconst(KTy::I32, 0);
                let tid_p = self.fresh_val();
                let hdr1 = self.new_block(&[(tid_p, KTy::I32)]);
                let body1 = self.new_block(&[]);
                let exit1 = self.new_block(&[]);
                self.terminate(format!("jump b{hdr1}(v{init_tid})"));

                self.switch_to(hdr1);
                let lim1 = self.emit_iconst(KTy::I32, i64::from(self.block_threads));
                let cond1 = self.emit_icmp("ult", tid_p, lim1);
                self.terminate(format!("brif v{cond1}, b{body1}, b{exit1}"));

                self.switch_to(body1);
                let prev_tid = self.cur_tid.replace(tid_p);
                let (vv, val_ty) = self.emit_expr(value);
                let (mv, mt) = self.emit_expr(mask);
                let m32 = self.coerce_val(mv, mt, KTy::I32, true);
                self.cur_tid = prev_tid;

                let tid64 = self.coerce_val(tid_p, KTy::I32, KTy::I64, true);
                let eight = self.emit_iconst(KTy::I64, 8);
                let in_off = self.emit_bin("imul", tid64, eight);
                let in_base = self.emit_stack_addr(in_slot);
                let in_addr = self.emit_bin("ptradd", in_base, in_off);
                self.push_inst(format!("store v{vv}, v{in_addr}"));

                let four = self.emit_iconst(KTy::I64, 4);
                let m_off = self.emit_bin("imul", tid64, four);
                let m_base = self.emit_stack_addr(mask_slot);
                let m_addr = self.emit_bin("ptradd", m_base, m_off);
                self.push_inst(format!("store v{m32}, v{m_addr}"));

                let one1 = self.emit_iconst(KTy::I32, 1);
                let next1 = self.emit_bin("iadd", tid_p, one1);
                self.terminate(format!("jump b{hdr1}(v{next1})"));

                self.switch_to(exit1);

                // Phase 2: exchange across 32-lane warp peers (`peer = tid ^ (mask & 31)`).
                let out_slot = self.alloc_slot(8u32.saturating_mul(self.block_threads), 8);
                let init_tid2 = self.emit_iconst(KTy::I32, 0);
                let tid_p2 = self.fresh_val();
                let hdr2 = self.new_block(&[(tid_p2, KTy::I32)]);
                let body2 = self.new_block(&[]);
                let exit2 = self.new_block(&[]);
                self.terminate(format!("jump b{hdr2}(v{init_tid2})"));

                self.switch_to(hdr2);
                let lim2 = self.emit_iconst(KTy::I32, i64::from(self.block_threads));
                let cond2 = self.emit_icmp("ult", tid_p2, lim2);
                self.terminate(format!("brif v{cond2}, b{body2}, b{exit2}"));

                self.switch_to(body2);
                let tid64_2 = self.coerce_val(tid_p2, KTy::I32, KTy::I64, true);
                let four2 = self.emit_iconst(KTy::I64, 4);
                let m_off2 = self.emit_bin("imul", tid64_2, four2);
                let m_base2 = self.emit_stack_addr(mask_slot);
                let m_addr2 = self.emit_bin("ptradd", m_base2, m_off2);
                let m_ld = self.fresh_val();
                self.push_inst(format!("v{m_ld} = load.i32 v{m_addr2}"));
                let mask31 = self.emit_iconst(KTy::I32, 31);
                let m_clamped = self.emit_bin("and", m_ld, mask31);
                let raw_peer = self.emit_bin("xor", tid_p2, m_clamped);
                let lim_p = self.emit_iconst(KTy::I32, i64::from(self.block_threads));
                let peer_ok = self.emit_icmp("ult", raw_peer, lim_p);
                let peer = self.fresh_val();
                self.push_inst(format!(
                    "v{peer} = select v{peer_ok}, v{raw_peer}, v{tid_p2}"
                ));
                let peer64 = self.coerce_val(peer, KTy::I32, KTy::I64, true);
                let eight2 = self.emit_iconst(KTy::I64, 8);
                let src_off = self.emit_bin("imul", peer64, eight2);
                let src_base = self.emit_stack_addr(in_slot);
                let src_addr = self.emit_bin("ptradd", src_base, src_off);
                let peer_val = self.fresh_val();
                self.push_inst(format!("v{peer_val} = load.{} v{src_addr}", val_ty.name()));

                let dst_off = self.emit_bin("imul", tid64_2, eight2);
                let dst_base = self.emit_stack_addr(out_slot);
                let dst_addr = self.emit_bin("ptradd", dst_base, dst_off);
                self.push_inst(format!("store v{peer_val}, v{dst_addr}"));

                let one2 = self.emit_iconst(KTy::I32, 1);
                let next2 = self.emit_bin("iadd", tid_p2, one2);
                self.terminate(format!("jump b{hdr2}(v{next2})"));

                self.switch_to(exit2);
                self.warp_precomputed
                    .insert(std::ptr::from_ref(expr) as usize, (out_slot, val_ty, false));
            }
            BlockExpr::WarpReduce { op, value } => {
                self.precompute_warp_ops_in_expr(value);

                // Phase 1: evaluate `value` as f32 for all lanes `tid = 0..block_threads`.
                let in_slot = self.alloc_slot(4u32.saturating_mul(self.block_threads), 4);
                let num_warps = self.block_threads.div_ceil(32).max(1);
                let out_slot = self.alloc_slot(4u32.saturating_mul(num_warps), 4);

                let init_tid = self.emit_iconst(KTy::I32, 0);
                let tid_p = self.fresh_val();
                let hdr1 = self.new_block(&[(tid_p, KTy::I32)]);
                let body1 = self.new_block(&[]);
                let exit1 = self.new_block(&[]);
                self.terminate(format!("jump b{hdr1}(v{init_tid})"));

                self.switch_to(hdr1);
                let lim1 = self.emit_iconst(KTy::I32, i64::from(self.block_threads));
                let cond1 = self.emit_icmp("ult", tid_p, lim1);
                self.terminate(format!("brif v{cond1}, b{body1}, b{exit1}"));

                self.switch_to(body1);
                let prev_tid = self.cur_tid.replace(tid_p);
                let (vv, vt) = self.emit_expr(value);
                let vf = self.coerce_val(vv, vt, KTy::F32, false);
                self.cur_tid = prev_tid;

                let tid64 = self.coerce_val(tid_p, KTy::I32, KTy::I64, true);
                let four = self.emit_iconst(KTy::I64, 4);
                let off = self.emit_bin("imul", tid64, four);
                let base = self.emit_stack_addr(in_slot);
                let addr = self.emit_bin("ptradd", base, off);
                self.push_inst(format!("store v{vf}, v{addr}"));
                let one = self.emit_iconst(KTy::I32, 1);
                let next_tid = self.emit_bin("iadd", tid_p, one);
                self.terminate(format!("jump b{hdr1}(v{next_tid})"));

                self.switch_to(exit1);

                // Phase 2: reduce each 32-lane warp independently into `out_slot[w]`.
                let init_bits: f32 = match op {
                    BlockReduceOp::Sum => 0.0,
                    BlockReduceOp::Max => -3.402_823_5e38,
                    BlockReduceOp::Min => 3.402_823_5e38,
                };
                let comb_op = match op {
                    BlockReduceOp::Sum => "fadd",
                    BlockReduceOp::Max => "fmax",
                    BlockReduceOp::Min => "fmin",
                };
                let init_w = self.emit_iconst(KTy::I32, 0);
                let w_p = self.fresh_val();
                let w_hdr = self.new_block(&[(w_p, KTy::I32)]);
                let w_body = self.new_block(&[]);
                let w_exit = self.new_block(&[]);
                self.terminate(format!("jump b{w_hdr}(v{init_w})"));

                self.switch_to(w_hdr);
                let w_lim = self.emit_iconst(KTy::I32, i64::from(num_warps));
                let w_cond = self.emit_icmp("ult", w_p, w_lim);
                self.terminate(format!("brif v{w_cond}, b{w_body}, b{w_exit}"));

                self.switch_to(w_body);
                let five = self.emit_iconst(KTy::I32, 5);
                let w_start = self.emit_bin("shl", w_p, five);
                let c32 = self.emit_iconst(KTy::I32, 32);
                let w_end_raw = self.emit_bin("iadd", w_start, c32);
                let bt_lim = self.emit_iconst(KTy::I32, i64::from(self.block_threads));
                let use_raw = self.emit_icmp("ult", w_end_raw, bt_lim);
                let w_end = self.fresh_val();
                self.push_inst(format!(
                    "v{w_end} = select v{use_raw}, v{w_end_raw}, v{bt_lim}"
                ));
                let init_acc = self.emit_fconst_f32(init_bits);

                let l_p = self.fresh_val();
                let acc_p = self.fresh_val();
                let l_hdr = self.new_block(&[(l_p, KTy::I32), (acc_p, KTy::F32)]);
                let l_body = self.new_block(&[]);
                let l_exit = self.new_block(&[]);
                self.terminate(format!("jump b{l_hdr}(v{w_start}, v{init_acc})"));

                self.switch_to(l_hdr);
                let l_cond = self.emit_icmp("ult", l_p, w_end);
                self.terminate(format!("brif v{l_cond}, b{l_body}, b{l_exit}"));

                self.switch_to(l_body);
                let l64 = self.coerce_val(l_p, KTy::I32, KTy::I64, true);
                let four_l = self.emit_iconst(KTy::I64, 4);
                let l_off = self.emit_bin("imul", l64, four_l);
                let in_base2 = self.emit_stack_addr(in_slot);
                let l_addr = self.emit_bin("ptradd", in_base2, l_off);
                let l_val = self.fresh_val();
                self.push_inst(format!("v{l_val} = load.f32 v{l_addr}"));
                let next_acc = self.emit_bin(comb_op, acc_p, l_val);
                let one_l = self.emit_iconst(KTy::I32, 1);
                let next_l = self.emit_bin("iadd", l_p, one_l);
                self.terminate(format!("jump b{l_hdr}(v{next_l}, v{next_acc})"));

                self.switch_to(l_exit);
                let w64 = self.coerce_val(w_p, KTy::I32, KTy::I64, true);
                let four_w = self.emit_iconst(KTy::I64, 4);
                let w_off = self.emit_bin("imul", w64, four_w);
                let out_base = self.emit_stack_addr(out_slot);
                let w_addr = self.emit_bin("ptradd", out_base, w_off);
                self.push_inst(format!("store v{acc_p}, v{w_addr}"));
                let one_w = self.emit_iconst(KTy::I32, 1);
                let next_w = self.emit_bin("iadd", w_p, one_w);
                self.terminate(format!("jump b{w_hdr}(v{next_w})"));

                self.switch_to(w_exit);
                self.warp_precomputed.insert(
                    std::ptr::from_ref(expr) as usize,
                    (out_slot, KTy::F32, true),
                );
            }
            BlockExpr::Cast { expr, .. }
            | BlockExpr::CodecConvert { expr, .. }
            | BlockExpr::Unary { expr, .. } => self.precompute_warp_ops_in_expr(expr),
            BlockExpr::Binary { lhs, rhs, .. } => {
                self.precompute_warp_ops_in_expr(lhs);
                self.precompute_warp_ops_in_expr(rhs);
            }
            BlockExpr::Fma { a, b, c } | BlockExpr::Dot4I8 { a, b, acc: c } => {
                self.precompute_warp_ops_in_expr(a);
                self.precompute_warp_ops_in_expr(b);
                self.precompute_warp_ops_in_expr(c);
            }
            BlockExpr::Select {
                cond,
                then_val,
                else_val,
            } => {
                self.precompute_warp_ops_in_expr(cond);
                self.precompute_warp_ops_in_expr(then_val);
                self.precompute_warp_ops_in_expr(else_val);
            }
            BlockExpr::Load { index, .. } => self.precompute_warp_ops_in_expr(index),
            BlockExpr::VecLoad(vl) => self.precompute_warp_ops_in_expr(&vl.index),
            BlockExpr::VecExtract { vec, .. } => self.precompute_warp_ops_in_expr(vec),
            BlockExpr::QuantRead(q) => {
                self.precompute_warp_ops_in_expr(&q.data_base);
                self.precompute_warp_ops_in_expr(&q.scale_base);
                self.precompute_warp_ops_in_expr(&q.block_index);
                self.precompute_warp_ops_in_expr(&q.n_blocks);
                self.precompute_warp_ops_in_expr(&q.elem_in_block);
                if let Some(o) = &q.outer_scale {
                    self.precompute_warp_ops_in_expr(o);
                }
            }
            _ => {}
        }
    }

    fn lower_phase_block_stmt(&mut self, stmt: &BlockStmt) {
        match stmt {
            BlockStmt::Let { name, expr, .. } | BlockStmt::Assign { name, expr } => {
                if let BlockExpr::VecLoad(vl) = expr {
                    self.emit_vec_load_to_local(name, vl);
                } else {
                    let (v, t) = self.emit_expr(expr);
                    self.store_var(name, v, t);
                }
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
            BlockStmt::AtomicRmw {
                dst,
                space,
                buf,
                elem_ty,
                index,
                value,
                op,
            } => {
                self.emit_atomic_rmw(dst.as_deref(), *space, buf, *elem_ty, index, value, *op);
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
                    if let BlockExpr::VecLoad(vl) = expr {
                        self.emit_vec_load_to_local(name, vl);
                    } else {
                        let (v, t) = self.emit_expr(expr);
                        self.store_var(name, v, t);
                    }
                }
                LaneStmt::LocalArray { .. }
                | LaneStmt::ComptimeIf { .. }
                | LaneStmt::ComptimeFor { .. }
                | LaneStmt::Comment(_) => {}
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
                LaneStmt::AtomicRmw {
                    dst,
                    space,
                    buf,
                    elem_ty,
                    index,
                    value,
                    op,
                } => {
                    self.emit_atomic_rmw(dst.as_deref(), *space, buf, *elem_ty, index, value, *op);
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

    fn emit_vec_load_to_local(&mut self, name: &str, vl: &crate::dsl::block_ir::VecLoadStore) {
        let (base_idx_v, base_idx_t) = self.emit_expr(&vl.index);
        let base_idx64 = self.coerce_val(base_idx_v, base_idx_t, KTy::I64, true);
        let &(base_ptr, st) = self.buffers.get(&vl.buf).unwrap_or(&(0, vl.elem_ty));
        let mem_ty = KTy::from_scalar(st);
        let stride = self.emit_iconst(KTy::I64, i64::from(mem_ty.byte_size()));
        for lane in 0..vl.lanes {
            let off_i = self.emit_iconst(KTy::I64, i64::from(lane));
            let idx_i = self.emit_bin("iadd", base_idx64, off_i);
            let byte_off = self.emit_bin("imul", idx_i, stride);
            let src_addr = self.emit_bin("ptradd", base_ptr, byte_off);
            let raw = self.fresh_val();
            self.push_inst(format!("v{raw} = load.{} v{src_addr}", mem_ty.name()));
            let lane_idx = BlockExpr::u32_lit(u32::from(lane));
            let (dst_addr, dst_ty, dst_st) =
                self.emit_mem_addr(MemSpace::Register, name, &lane_idx);
            let coerced = self.coerce_val(raw, mem_ty, dst_ty, dst_st.is_unsigned_int());
            self.push_inst(format!("store v{coerced}, v{dst_addr}"));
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

    #[expect(
        clippy::too_many_arguments,
        reason = "Emits sequential read-modify-write in Keel SSA IR for AtomicRmw."
    )]
    fn emit_atomic_rmw(
        &mut self,
        dst: Option<&str>,
        space: MemSpace,
        buf: &str,
        elem_ty: ScalarType,
        index: &BlockExpr,
        value: &BlockExpr,
        op: AtomicOp,
    ) {
        let (addr, mem_ty, st) = self.emit_mem_addr(space, buf, index);
        let old = self.fresh_val();
        self.push_inst(format!("v{old} = load.{} v{addr}", mem_ty.name()));
        let (val_v, val_t) = self.emit_expr(value);
        let val_c = self.coerce_val(val_v, val_t, mem_ty, st.is_unsigned_int());
        let updated = match (op, elem_ty) {
            (AtomicOp::Add, ScalarType::F32 | ScalarType::F64) => self.emit_bin("fadd", old, val_c),
            (AtomicOp::Add, _) => self.emit_bin("iadd", old, val_c),
        };
        self.push_inst(format!("store v{updated}, v{addr}"));
        if let Some(d) = dst {
            self.store_var(d, old, mem_ty);
        }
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
                BlockBuiltin::BlockIdxZ => (self.param_bz, KTy::I32),
                BlockBuiltin::ThreadIdxY | BlockBuiltin::ThreadIdxZ => {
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
                BlockBuiltin::GridDimY => (self.param_grid_y, KTy::I32),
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
                    CodecConvertOp::F32ToBf16 => {
                        let f = self.coerce_val(v, vt, KTy::F32, false);
                        let r = self.fresh_val();
                        self.push_inst(format!("v{r} = call @laminar_f32_to_bf16(v{f})"));
                        (r, KTy::I16)
                    }
                    CodecConvertOp::F16ToF32 => {
                        let u = self.coerce_val(v, vt, KTy::I32, true);
                        let r = self.fresh_val();
                        self.push_inst(format!("v{r} = call @laminar_f16_to_f32(v{u})"));
                        (r, KTy::F32)
                    }
                    CodecConvertOp::F32ToF16 => {
                        let f = self.coerce_val(v, vt, KTy::F32, false);
                        let r = self.fresh_val();
                        self.push_inst(format!("v{r} = call @laminar_f32_to_f16(v{f})"));
                        (r, KTy::I16)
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
                    CodecConvertOp::F32BitsToU32 => {
                        let f = self.coerce_val(v, vt, KTy::F32, false);
                        let r = self.fresh_val();
                        self.push_inst(format!("v{r} = bitcast.i32 v{f}"));
                        (r, KTy::I32)
                    }
                    CodecConvertOp::U32BitsToF32 => {
                        let u = self.coerce_val(v, vt, KTy::I32, true);
                        let r = self.fresh_val();
                        self.push_inst(format!("v{r} = bitcast.f32 v{u}"));
                        (r, KTy::F32)
                    }
                    CodecConvertOp::F32ToOrderedU32 => {
                        let f = self.coerce_val(v, vt, KTy::F32, false);
                        let u = self.fresh_val();
                        self.push_inst(format!("v{u} = bitcast.i32 v{f}"));
                        let sign_bit =
                            self.emit_iconst(KTy::I32, i64::from(0x8000_0000u32.cast_signed()));
                        let zero = self.emit_iconst(KTy::I32, 0);
                        let masked = self.emit_bin("and", u, sign_bit);
                        let is_neg = self.emit_icmp("ne", masked, zero);
                        let all_ones = self.emit_iconst(KTy::I32, -1);
                        let mask = self.fresh_val();
                        self.push_inst(format!(
                            "v{mask} = select v{is_neg}, v{all_ones}, v{sign_bit}"
                        ));
                        let r = self.emit_bin("xor", u, mask);
                        (r, KTy::I32)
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
                    BlockUnaryOp::FastExp2 => {
                        let f = self.coerce_val(v, vt, KTy::F32, false);
                        let ln2 = self.emit_fconst_f32(std::f32::consts::LN_2);
                        let scaled = self.emit_bin("fmul", f, ln2);
                        let r = self.fresh_val();
                        self.push_inst(format!("v{r} = call @expf(v{scaled})"));
                        (r, KTy::F32)
                    }
                    BlockUnaryOp::Log => {
                        let f = self.coerce_val(v, vt, KTy::F32, false);
                        let r = self.fresh_val();
                        self.push_inst(format!("v{r} = call @logf(v{f})"));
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
            BlockExpr::Dot4I8 { a, b, acc } => {
                let (av, at) = self.emit_expr(a);
                let (bv, bt) = self.emit_expr(b);
                let (cv, ct) = self.emit_expr(acc);
                let a32 = self.coerce_val(av, at, KTy::I32, false);
                let b32 = self.coerce_val(bv, bt, KTy::I32, false);
                let mut sum = self.coerce_val(cv, ct, KTy::I32, false);
                let c24 = self.emit_iconst(KTy::I32, 24);
                for sh in [24i64, 16, 8, 0] {
                    let ash = if sh > 0 {
                        let s = self.emit_iconst(KTy::I32, sh);
                        self.emit_bin("shl", a32, s)
                    } else {
                        a32
                    };
                    let bsh = if sh > 0 {
                        let s = self.emit_iconst(KTy::I32, sh);
                        self.emit_bin("shl", b32, s)
                    } else {
                        b32
                    };
                    let ae = self.emit_bin("sshr", ash, c24);
                    let be = self.emit_bin("sshr", bsh, c24);
                    let prod = self.emit_bin("imul", ae, be);
                    sum = self.emit_bin("iadd", sum, prod);
                }
                (sum, KTy::I32)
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
            BlockExpr::VecExtract { vec, elem_ty, lane } => match vec.as_ref() {
                BlockExpr::Var(name) => {
                    let lane_idx = BlockExpr::u32_lit(u32::from(*lane));
                    let (addr, mem_ty, st) =
                        self.emit_mem_addr(MemSpace::Register, name, &lane_idx);
                    let raw = self.fresh_val();
                    self.push_inst(format!("v{raw} = load.{} v{addr}", mem_ty.name()));
                    let reg_ty = KTy::reg_from_scalar(*elem_ty);
                    let coerced = self.coerce_val(raw, mem_ty, reg_ty, st.is_unsigned_int());
                    (coerced, reg_ty)
                }
                BlockExpr::VecLoad(vl) => {
                    let elem_idx = vl
                        .index
                        .clone()
                        .bin(BlockBinaryOp::Add, BlockExpr::u64_lit(u64::from(*lane)));
                    let (addr, mem_ty, st) = self.emit_mem_addr(vl.space, &vl.buf, &elem_idx);
                    let raw = self.fresh_val();
                    self.push_inst(format!("v{raw} = load.{} v{addr}", mem_ty.name()));
                    let reg_ty = KTy::reg_from_scalar(*elem_ty);
                    let coerced = self.coerce_val(raw, mem_ty, reg_ty, st.is_unsigned_int());
                    (coerced, reg_ty)
                }
                other => self.emit_expr(other),
            },
            BlockExpr::QuantRead(q) => self.emit_quant_read(q),
            BlockExpr::WarpShuffleXor { value, .. } | BlockExpr::WarpReduce { value, .. } => {
                if let Some(&(slot_id, res_ty, by_warp)) = self
                    .warp_precomputed
                    .get(&(std::ptr::from_ref(expr) as usize))
                {
                    let tid = self
                        .cur_tid
                        .unwrap_or_else(|| self.emit_iconst(KTy::I32, 0));
                    let idx32 = if by_warp {
                        let five = self.emit_iconst(KTy::I32, 5);
                        self.emit_bin("ushr", tid, five)
                    } else {
                        tid
                    };
                    let idx64 = self.coerce_val(idx32, KTy::I32, KTy::I64, true);
                    let stride = self.emit_iconst(KTy::I64, if by_warp { 4 } else { 8 });
                    let off = self.emit_bin("imul", idx64, stride);
                    let base = self.emit_stack_addr(slot_id);
                    let addr = self.emit_bin("ptradd", base, off);
                    let r = self.fresh_val();
                    self.push_inst(format!("v{r} = load.{} v{addr}", res_ty.name()));
                    (r, res_ty)
                } else {
                    self.emit_expr(value)
                }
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
        let (biv, bit) = self.emit_expr(&q.block_index);
        let bi64 = self.coerce_val(biv, bit, KTy::I64, true);
        if q.predicated {
            let (nbv, nbt) = self.emit_expr(&q.n_blocks);
            let nb64 = self.coerce_val(nbv, nbt, KTy::I64, true);
            let in_bounds = self.emit_icmp("ult", bi64, nb64);
            let read_blk = self.new_block(&[]);
            let oob_blk = self.new_block(&[]);
            let res_p = self.fresh_val();
            let merge_blk = self.new_block(&[(res_p, KTy::F32)]);
            self.terminate(format!("brif v{in_bounds}, b{read_blk}, b{oob_blk}"));

            self.switch_to(read_blk);
            let prod = self.emit_quant_read_unchecked(q, bi64);
            self.terminate(format!("jump b{merge_blk}(v{prod})"));

            self.switch_to(oob_blk);
            let z = self.emit_fconst_f32(0.0);
            self.terminate(format!("jump b{merge_blk}(v{z})"));

            self.switch_to(merge_blk);
            (res_p, KTy::F32)
        } else {
            let prod = self.emit_quant_read_unchecked(q, bi64);
            (prod, KTy::F32)
        }
    }

    fn emit_quant_read_unchecked(&mut self, q: &BlockQuantAccess, bi64: usize) -> usize {
        let (dbv, dbt) = self.emit_expr(&q.data_base);
        let db64 = self.coerce_val(dbv, dbt, KTy::I64, true);
        let (sbv, sbt) = self.emit_expr(&q.scale_base);
        let sb64 = self.coerce_val(sbv, sbt, KTy::I64, true);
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
        self.emit_bin("fmul", qval, full_sc)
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
            BlockExpr::CodecConvert { op, .. } => matches!(
                op,
                CodecConvertOp::F32BitsToU32
                    | CodecConvertOp::F32ToOrderedU32
                    | CodecConvertOp::F32ToBf16
                    | CodecConvertOp::F32ToF16
                    | CodecConvertOp::F32ToE4m3
                    | CodecConvertOp::F32ToE2m1Nibble
            ),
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

fn block_stmt_has_warp_op(stmt: &BlockStmt) -> bool {
    match stmt {
        BlockStmt::Let { expr, .. } | BlockStmt::Assign { expr, .. } => expr_has_warp_op(expr),
        BlockStmt::Store { index, value, .. } | BlockStmt::AtomicRmw { index, value, .. } => {
            expr_has_warp_op(index) || expr_has_warp_op(value)
        }
        BlockStmt::VecStore(vs) => {
            expr_has_warp_op(&vs.index) || vs.value.as_ref().is_some_and(expr_has_warp_op)
        }
        _ => false,
    }
}

fn expr_has_warp_op(expr: &BlockExpr) -> bool {
    match expr {
        BlockExpr::WarpShuffleXor { .. } | BlockExpr::WarpReduce { .. } => true,
        BlockExpr::Cast { expr, .. }
        | BlockExpr::CodecConvert { expr, .. }
        | BlockExpr::Unary { expr, .. } => expr_has_warp_op(expr),
        BlockExpr::Binary { lhs, rhs, .. } => expr_has_warp_op(lhs) || expr_has_warp_op(rhs),
        BlockExpr::Fma { a, b, c } | BlockExpr::Dot4I8 { a, b, acc: c } => {
            expr_has_warp_op(a) || expr_has_warp_op(b) || expr_has_warp_op(c)
        }
        BlockExpr::Select {
            cond,
            then_val,
            else_val,
        } => expr_has_warp_op(cond) || expr_has_warp_op(then_val) || expr_has_warp_op(else_val),
        BlockExpr::Load { index, .. } => expr_has_warp_op(index),
        BlockExpr::VecLoad(vl) => expr_has_warp_op(&vl.index),
        BlockExpr::VecExtract { vec, .. } => expr_has_warp_op(vec),
        BlockExpr::QuantRead(q) => {
            expr_has_warp_op(&q.data_base)
                || expr_has_warp_op(&q.scale_base)
                || expr_has_warp_op(&q.block_index)
                || expr_has_warp_op(&q.n_blocks)
                || expr_has_warp_op(&q.elem_in_block)
                || q.outer_scale.as_deref().is_some_and(expr_has_warp_op)
        }
        _ => false,
    }
}

fn is_cta_level_stmt(stmt: &BlockStmt, report: &BlockPassReport) -> bool {
    if block_stmt_has_warp_op(stmt) {
        return true;
    }
    match stmt {
        BlockStmt::UniformIf { .. }
        | BlockStmt::UniformFor { .. }
        | BlockStmt::UniformEarlyReturn { .. }
        | BlockStmt::Sync(_)
        | BlockStmt::BlockReduce { .. }
        | BlockStmt::MmaTile(_)
        | BlockStmt::CopyTile(_)
        | BlockStmt::FragZero { .. }
        | BlockStmt::MmaAccum(_)
        | BlockStmt::FragStore(_)
        | BlockStmt::Pdl(_)
        | BlockStmt::ComptimeIf { .. }
        | BlockStmt::ComptimeFor { .. }
        | BlockStmt::Comment(_) => true,
        BlockStmt::Let { name, .. } | BlockStmt::Assign { name, .. } => {
            report.uniformity_vars.get(name).copied() == Some(Uniformity::CtaUniform)
        }
        BlockStmt::LocalArray { .. }
        | BlockStmt::Store { .. }
        | BlockStmt::AtomicRmw { .. }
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

#[expect(
    clippy::too_many_lines,
    reason = "Scans every BlockStmt variant for required inline Keel codec helpers."
)]
fn scan_block_helpers(stmts: &[BlockStmt], needs: &mut HelperNeeds) {
    for stmt in stmts {
        match stmt {
            BlockStmt::Let { expr, .. }
            | BlockStmt::Assign { expr, .. }
            | BlockStmt::UniformEarlyReturn { cond: expr }
            | BlockStmt::BlockReduce { value: expr, .. } => scan_expr_helpers(expr, needs),
            BlockStmt::Store { index, value, .. } | BlockStmt::AtomicRmw { index, value, .. } => {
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
            BlockStmt::CopyTile(ct) => {
                scan_expr_helpers(&ct.src_offset, needs);
                scan_expr_helpers(&ct.src_stride, needs);
                scan_expr_helpers(&ct.dst_offset, needs);
                scan_expr_helpers(&ct.dst_stride, needs);
                if let Some(rl) = &ct.row_limit {
                    scan_expr_helpers(rl, needs);
                }
                if let Some(cl) = &ct.col_limit {
                    scan_expr_helpers(cl, needs);
                }
            }
            BlockStmt::MmaAccum(ma) => {
                if ma.a_ty == ScalarType::F16 || ma.b_ty == ScalarType::F16 {
                    needs.f16_to_f32 = true;
                }
                scan_expr_helpers(&ma.a_offset, needs);
                scan_expr_helpers(&ma.a_stride, needs);
                scan_expr_helpers(&ma.b_offset, needs);
                scan_expr_helpers(&ma.b_stride, needs);
            }
            BlockStmt::FragStore(fs) => {
                if fs.dst_ty == ScalarType::Bf16 {
                    needs.f32_to_bf16 = true;
                } else if fs.dst_ty == ScalarType::F16 {
                    needs.f32_to_f16 = true;
                }
                scan_expr_helpers(&fs.dst_offset, needs);
                scan_expr_helpers(&fs.dst_stride, needs);
                if let Some(rl) = &fs.row_limit {
                    scan_expr_helpers(rl, needs);
                }
                if let Some(cl) = &fs.col_limit {
                    scan_expr_helpers(cl, needs);
                }
                if let Some(MmaTailGuard::UniformGuarded {
                    guard_cond,
                    tail_fallback,
                }) = &fs.guard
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
            LaneStmt::Store { index, value, .. } | LaneStmt::AtomicRmw { index, value, .. } => {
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
                CodecConvertOp::F32ToBf16 => needs.f32_to_bf16 = true,
                CodecConvertOp::F16ToF32 => needs.f16_to_f32 = true,
                CodecConvertOp::F32ToF16 => needs.f32_to_f16 = true,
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
                BlockUnaryOp::Exp
                | BlockUnaryOp::FastExp2
                | BlockUnaryOp::Sigmoid
                | BlockUnaryOp::Silu => {
                    needs.expf = true;
                }
                BlockUnaryOp::Log => needs.logf = true,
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
        BlockExpr::Fma { a, b, c } | BlockExpr::Dot4I8 { a, b, acc: c } => {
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
        BlockExpr::VecExtract { vec, .. } => scan_expr_helpers(vec, needs),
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
        "data @laminar_e2m1_lut = local const align 4 {{ {} }}",
        items.join(", ")
    );
}

/// Emits a uniform 5-arg C grid-loop thunk:
/// `void @<sym>_thunk(void** bufs_arr, const uint64_t* scalars_arr, int32_t gx, int32_t gy, int32_t gz)`
/// unpacking `bufs_arr[i]` and 8-byte `scalars_arr[j]` slots (with exact bitcasts for f32/f64)
/// and invoking `@<sym>(..., bx, by, bz, gx)` over `bz in 0..gz`, `by in 0..gy`, `bx in 0..gx`.
#[expect(
    clippy::too_many_lines,
    clippy::similar_names,
    reason = "Emits the complete 5-arg C grid-loop thunk (bx/by/bz loops + ABI unpacking) in one self-contained textual emitter."
)]
fn emit_grid_loop_thunk(out: &mut String, kernel: &BlockKernel) {
    let mut next_v = 5usize;
    let mut fresh = || {
        let id = next_v;
        next_v += 1;
        id
    };

    let mut insts = Vec::new();
    let mut call_args = Vec::new();
    let mut buf_idx = 0i64;
    let mut scl_idx = 0i64;

    for param in &kernel.abi.params {
        match param {
            KernelAbiParam::Buffer(_) => {
                let off_v = fresh();
                insts.push(format!("    v{off_v} = iconst.i64 {}", buf_idx * 8));
                let addr_v = fresh();
                insts.push(format!("    v{addr_v} = ptradd v0, v{off_v}"));
                let ptr_v = fresh();
                insts.push(format!("    v{ptr_v} = load.ptr v{addr_v}"));
                call_args.push(format!("v{ptr_v}"));
                buf_idx += 1;
            }
            KernelAbiParam::Scalar(s) => {
                let st = ScalarType::from_quant_encoding(s.encoding);
                let kt = KTy::reg_from_scalar(st);
                let off_v = fresh();
                insts.push(format!("    v{off_v} = iconst.i64 {}", scl_idx * 8));
                let addr_v = fresh();
                insts.push(format!("    v{addr_v} = ptradd v1, v{off_v}"));
                let val_v = match kt {
                    KTy::F32 => {
                        let bits_v = fresh();
                        insts.push(format!("    v{bits_v} = load.i32 v{addr_v}"));
                        let fv = fresh();
                        insts.push(format!("    v{fv} = bitcast.f32 v{bits_v}"));
                        fv
                    }
                    KTy::F64 => {
                        let bits_v = fresh();
                        insts.push(format!("    v{bits_v} = load.i64 v{addr_v}"));
                        let fv = fresh();
                        insts.push(format!("    v{fv} = bitcast.f64 v{bits_v}"));
                        fv
                    }
                    other => {
                        let iv = fresh();
                        insts.push(format!("    v{iv} = load.{} v{addr_v}", other.name()));
                        iv
                    }
                };
                call_args.push(format!("v{val_v}"));
                scl_idx += 1;
            }
        }
    }

    let zero_v = fresh();
    let one_v = fresh();
    let bz_v = fresh();
    let bz_cmp = fresh();
    let by_v = fresh();
    let by_cmp = fresh();
    let bx_v = fresh();
    let bx_cmp = fresh();
    let next_bx = fresh();
    let next_by = fresh();
    let next_bz = fresh();

    call_args.push(format!("v{bx_v}"));
    call_args.push(format!("v{by_v}"));
    call_args.push(format!("v{bz_v}"));
    call_args.push("v2".to_owned());
    call_args.push("v3".to_owned());

    let _ = writeln!(
        out,
        "\nfunc @{}_thunk(ptr, ptr, i32, i32, i32) cc(c) {{",
        kernel.name
    );
    let _ = writeln!(out, "b0(v0: ptr, v1: ptr, v2: i32, v3: i32, v4: i32):");
    for line in &insts {
        let _ = writeln!(out, "{line}");
    }
    let _ = writeln!(out, "    v{zero_v} = iconst.i32 0");
    let _ = writeln!(out, "    v{one_v} = iconst.i32 1");
    let _ = writeln!(out, "    jump b1(v{zero_v})");
    let _ = writeln!(out, "b1(v{bz_v}: i32):");
    let _ = writeln!(out, "    v{bz_cmp} = icmp.slt v{bz_v}, v4");
    let _ = writeln!(out, "    brif v{bz_cmp}, b2, b7");
    let _ = writeln!(out, "b2:");
    let _ = writeln!(out, "    jump b3(v{zero_v})");
    let _ = writeln!(out, "b3(v{by_v}: i32):");
    let _ = writeln!(out, "    v{by_cmp} = icmp.slt v{by_v}, v3");
    let _ = writeln!(out, "    brif v{by_cmp}, b4, b6");
    let _ = writeln!(out, "b4:");
    let _ = writeln!(out, "    jump b5(v{zero_v})");
    let _ = writeln!(out, "b5(v{bx_v}: i32):");
    let _ = writeln!(out, "    v{bx_cmp} = icmp.slt v{bx_v}, v2");
    let _ = writeln!(out, "    brif v{bx_cmp}, b8, b9");
    let _ = writeln!(out, "b8:");
    let _ = writeln!(out, "    call @{}({})", kernel.name, call_args.join(", "));
    let _ = writeln!(out, "    v{next_bx} = iadd v{bx_v}, v{one_v}");
    let _ = writeln!(out, "    jump b5(v{next_bx})");
    let _ = writeln!(out, "b9:");
    let _ = writeln!(out, "    v{next_by} = iadd v{by_v}, v{one_v}");
    let _ = writeln!(out, "    jump b3(v{next_by})");
    let _ = writeln!(out, "b6:");
    let _ = writeln!(out, "    v{next_bz} = iadd v{bz_v}, v{one_v}");
    let _ = writeln!(out, "    jump b1(v{next_bz})");
    let _ = writeln!(out, "b7:");
    let _ = writeln!(out, "    return");
    let _ = writeln!(out, "}}");
}

fn emit_helper_f16_to_f32(out: &mut String) {
    out.push_str(
        r"
func @laminar_f16_to_f32(i32) -> f32 cc(c) local {
b0(v0: i32):
    v1 = iconst.i32 32768
    v2 = and v0, v1
    v3 = iconst.i32 16
    v4 = shl v2, v3
    v5 = iconst.i32 10
    v6 = ushr v0, v5
    v7 = iconst.i32 31
    v8 = and v6, v7
    v9 = iconst.i32 1023
    v10 = and v0, v9
    v11 = iconst.i32 0
    v12 = icmp.eq v8, v11
    brif v12, b1, b2
b1:
    v13 = icmp.eq v10, v11
    brif v13, b3, b4
b3:
    v14 = bitcast.f32 v4
    return v14
b4:
    v15 = uitofp.f32 v10
    v16 = fconst.f32 0x33800000
    v17 = fmul v15, v16
    v18 = bitcast.i32 v17
    v19 = or v4, v18
    v20 = bitcast.f32 v19
    return v20
b2:
    v21 = icmp.eq v8, v7
    brif v21, b5, b6
b5:
    v22 = iconst.i32 2139095040
    v23 = iconst.i32 13
    v24 = shl v10, v23
    v25 = or v4, v22
    v26 = or v25, v24
    v27 = bitcast.f32 v26
    return v27
b6:
    v28 = iconst.i32 112
    v29 = iadd v8, v28
    v30 = iconst.i32 23
    v31 = shl v29, v30
    v32 = iconst.i32 13
    v33 = shl v10, v32
    v34 = or v4, v31
    v35 = or v34, v33
    v36 = bitcast.f32 v35
    return v36
}
",
    );
}

fn emit_helper_f32_to_f16(out: &mut String) {
    out.push_str(
        r"
func @laminar_f32_to_f16(f32) -> i16 cc(c) local {
b0(v0: f32):
    v1 = bitcast.i32 v0
    v2 = iconst.i32 16
    v3 = ushr v1, v2
    v4 = iconst.i32 32768
    v5 = and v3, v4
    v6 = iconst.i32 23
    v7 = ushr v1, v6
    v8 = iconst.i32 255
    v9 = and v7, v8
    v10 = iconst.i32 8388607
    v11 = and v1, v10
    v12 = icmp.eq v9, v8
    brif v12, b1, b2
b1:
    v13 = iconst.i32 0
    v14 = icmp.ne v11, v13
    v15 = iconst.i32 32256
    v16 = iconst.i32 31744
    v17 = select v14, v15, v16
    v18 = or v5, v17
    v19 = trunc.i16 v18
    return v19
b2:
    v20 = iconst.i32 112
    v21 = isub v9, v20
    v22 = iconst.i32 31
    v23 = icmp.sge v21, v22
    brif v23, b3, b4
b3:
    v24 = iconst.i32 31744
    v25 = or v5, v24
    v26 = trunc.i16 v25
    return v26
b4:
    v27 = iconst.i32 0
    v28 = icmp.sle v21, v27
    brif v28, b5, b6
b5:
    v29 = iconst.i32 -10
    v30 = icmp.slt v21, v29
    brif v30, b7, b8
b7:
    v31 = trunc.i16 v5
    return v31
b8:
    v32 = iconst.i32 8388608
    v33 = or v11, v32
    v34 = iconst.i32 14
    v35 = isub v34, v21
    v36 = iconst.i32 1
    v37 = isub v35, v36
    v38 = shl v36, v37
    v39 = isub v38, v36
    v40 = ushr v33, v35
    v41 = and v40, v36
    v42 = iadd v33, v39
    v43 = iadd v42, v41
    v44 = ushr v43, v35
    v45 = or v5, v44
    v46 = trunc.i16 v45
    return v46
b6:
    v47 = iconst.i32 13
    v48 = ushr v11, v47
    v49 = iconst.i32 1
    v50 = and v48, v49
    v51 = iconst.i32 4095
    v52 = iadd v11, v51
    v53 = iadd v52, v50
    v54 = ushr v53, v47
    v55 = iconst.i32 10
    v56 = shl v21, v55
    v57 = iadd v56, v54
    v58 = iconst.i32 31744
    v59 = icmp.sge v57, v58
    v60 = select v59, v58, v57
    v61 = or v5, v60
    v62 = trunc.i16 v61
    return v62
}
",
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
    v42 = iconst.i32 1048575
    v43 = and v28, v42
    v44 = iconst.i32 524288
    v45 = icmp.ugt v43, v44
    v46 = icmp.eq v43, v44
    v47 = iconst.i32 1
    v48 = and v30, v47
    v49 = icmp.ne v48, v4
    v50 = and v46, v49
    v51 = or v45, v50
    v52 = select v51, v47, v4
    v53 = iadd v30, v52
    v54 = iconst.i32 8
    v55 = icmp.uge v53, v54
    v56 = select v55, v4, v53
    v57 = select v55, v47, v4
    v58 = iadd v26, v57
    v31 = iconst.i32 15
    v32 = icmp.sge v58, v31
    v33 = select v32, v31, v58
    v34 = iconst.i32 6
    v35 = icmp.ugt v56, v34
    v36 = and v32, v35
    v37 = select v36, v34, v56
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
