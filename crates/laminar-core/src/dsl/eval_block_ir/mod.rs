//! Unified Fast Pure-Rust `BlockIr` Interpreter (`EvalPrecision::F32` & `EvalPrecision::F64`).
//!
//! Compiles any 4-pass-verified [`BlockKernel`] once into dense slot-indexed instructions
//! ([`CompiledBlockKernel`]) with flat `Vec<Val>` register/shared/local storage (zero
//! `HashMap<String, _>` lookups in inner loops!) and executes the CTA grid faithfully in either:
//! - [`EvalPrecision::F32`]: single-precision `f32` arithmetic (backing `RustCpuRuntime`)
//! - [`EvalPrecision::F64`]: double-precision `f64` arithmetic (backing `reference_eval` FP64 oracles)
//!
//! Supports all `BlockIr` constructs used across all canonical `BLOCK_IR_CANONICAL_KERNEL_NAMES`:
//! CTA barriers (`Sync`), `BlockReduce`, `WarpReduce`, `WarpShuffleXor`, `SharedAlloc`,
//! `LocalArray`, `UniformIf`, `UniformFor`, `UniformEarlyReturn`, `LanePredicated`, `LaneIf`,
//! `LaneFor`, `VecLoad`/`VecExtract`/`VecStore`, `QuantRead` (NVFP4), `AsyncCopy`, `MmaTile`,
//! `CopyTile`, `FragZero`, `MmaAccum`, `FragStore`, and all [`CodecConvertOp`] formats.

mod canonical;
mod compile;
mod exec;
mod mma;

use anyhow::ensure;

use crate::dsl::{
    block_ir::{
        AtomicOp, BlockBinaryOp, BlockBuiltin, BlockKernel, BlockReduceOp, BlockUnaryOp,
        CodecConvertOp, MemSpace, MmaSourceKind, ScalarType, SwizzleMode,
    },
    scalar_codec::{f64_to_bf16, f64_to_f16, f64_to_fp8_e4m3},
};

pub use canonical::{
    canonical_block_launch, canonical_compiled_block_kernel, eval_canonical_block_ir,
};

use exec::{
    LaneCtx, ThreadCoords, exec_cta_stmts, exec_lane_independent_stmts, init_shared_val,
    scalar_arg_to_val,
};

/// Floating-point execution precision mode for [`eval_block_ir`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EvalPrecision {
    /// IEEE-754 binary32 (`f32`) execution matching GPU/CPU runtime semantics.
    F32,
    /// IEEE-754 binary64 (`f64`) execution for high-precision golden reference verification.
    F64,
}

/// Typed scalar argument passed to [`eval_block_ir`] / [`eval_compiled_block_ir`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum EvalScalar {
    /// Unsigned 32-bit integer parameter.
    U32(u32),
    /// Signed 32-bit integer parameter.
    I32(i32),
    /// Unsigned 64-bit integer parameter.
    U64(u64),
    /// Signed 64-bit integer parameter.
    I64(i64),
    /// Single-precision floating-point parameter.
    F32(f32),
    /// Double-precision floating-point parameter.
    F64(f64),
}

impl EvalScalar {
    /// Extracts this scalar as `u32` (reinterpreting `f32` bits if needed).
    #[must_use]
    pub const fn as_u32(self) -> u32 {
        match self {
            Self::U32(v) => v,
            Self::I32(v) => v.cast_unsigned(),
            Self::U64(v) => v as u32,
            Self::I64(v) => v.cast_unsigned() as u32,
            Self::F32(v) => v.to_bits(),
            Self::F64(v) => (v as f32).to_bits(),
        }
    }

    /// Extracts this scalar as `f64`.
    #[must_use]
    pub fn as_f64(self) -> f64 {
        match self {
            Self::F64(v) => v,
            Self::F32(v) => f64::from(v),
            Self::U32(v) => f64::from(f32::from_bits(v)),
            Self::I32(v) => f64::from(f32::from_bits(v.cast_unsigned())),
            Self::U64(v) => v as f64,
            Self::I64(v) => v as f64,
        }
    }
}

/// Compact 16-byte register value used by the `BlockIr` interpreter.
#[derive(Clone, Copy, Debug)]
pub(super) enum Val {
    F32(f32),
    F64(f64),
    U32(u32),
    U64(u64),
    I32(i32),
    I64(i64),
    Bool(bool),
}

impl Default for Val {
    #[inline]
    fn default() -> Self {
        Self::U32(0)
    }
}

impl Val {
    #[inline]
    pub(super) const fn zero_for(ty: ScalarType, prec: EvalPrecision) -> Self {
        match ty {
            ScalarType::Bool => Self::Bool(false),
            ScalarType::I8 | ScalarType::I16 | ScalarType::I32 => Self::I32(0),
            ScalarType::I64 => Self::I64(0),
            ScalarType::U8
            | ScalarType::Fp8E4m3
            | ScalarType::U16
            | ScalarType::U32
            | ScalarType::F16
            | ScalarType::Bf16 => Self::U32(0),
            ScalarType::U64 => Self::U64(0),
            ScalarType::F32 => match prec {
                EvalPrecision::F32 => Self::F32(0.0),
                EvalPrecision::F64 => Self::F64(0.0),
            },
            ScalarType::F64 => Self::F64(0.0),
        }
    }

    #[inline]
    pub(super) fn float_val(v: f64, prec: EvalPrecision) -> Self {
        match prec {
            EvalPrecision::F32 => Self::F32(v as f32),
            EvalPrecision::F64 => Self::F64(v),
        }
    }

    #[inline]
    pub(super) fn as_f32(self) -> f32 {
        match self {
            Self::F32(v) => v,
            Self::F64(v) => v as f32,
            Self::U32(v) => v as f32,
            Self::U64(v) => v as f32,
            Self::I32(v) => v as f32,
            Self::I64(v) => v as f32,
            Self::Bool(b) => {
                if b {
                    1.0
                } else {
                    0.0
                }
            }
        }
    }

    #[inline]
    pub(super) fn as_f64(self) -> f64 {
        match self {
            Self::F64(v) => v,
            Self::F32(v) => f64::from(v),
            Self::U32(v) => f64::from(v),
            Self::U64(v) => v as f64,
            Self::I32(v) => f64::from(v),
            Self::I64(v) => v as f64,
            Self::Bool(b) => {
                if b {
                    1.0
                } else {
                    0.0
                }
            }
        }
    }

    #[expect(
        clippy::cast_sign_loss,
        reason = "Matches C/CUDA static_cast<uint32_t>(float/double) semantics in BlockIr."
    )]
    #[inline]
    pub(super) fn as_u32(self) -> u32 {
        match self {
            Self::U32(v) => v,
            Self::U64(v) => v as u32,
            Self::I32(v) => v.cast_unsigned(),
            Self::I64(v) => v.cast_unsigned() as u32,
            Self::F32(v) => v as u32,
            Self::F64(v) => v as u32,
            Self::Bool(b) => u32::from(b),
        }
    }

    #[expect(
        clippy::cast_sign_loss,
        reason = "Matches C/CUDA static_cast<uint64_t>(float/double) semantics in BlockIr."
    )]
    #[inline]
    pub(super) fn as_u64(self) -> u64 {
        match self {
            Self::U64(v) => v,
            Self::U32(v) => u64::from(v),
            Self::I32(v) => i64::from(v).cast_unsigned(),
            Self::I64(v) => v.cast_unsigned(),
            Self::F32(v) => v as u64,
            Self::F64(v) => v as u64,
            Self::Bool(b) => u64::from(b),
        }
    }

    #[inline]
    pub(super) fn as_i32(self) -> i32 {
        match self {
            Self::I32(v) => v,
            Self::U32(v) => v.cast_signed(),
            Self::I64(v) => v as i32,
            Self::U64(v) => v as i32,
            Self::F32(v) => v as i32,
            Self::F64(v) => v as i32,
            Self::Bool(b) => i32::from(b),
        }
    }

    #[inline]
    pub(super) fn as_i64(self) -> i64 {
        match self {
            Self::I64(v) => v,
            Self::I32(v) => i64::from(v),
            Self::U32(v) => i64::from(v),
            Self::U64(v) => v.cast_signed(),
            Self::F32(v) => v as i64,
            Self::F64(v) => v as i64,
            Self::Bool(b) => i64::from(b),
        }
    }

    #[inline]
    pub(super) fn as_usize(self) -> usize {
        self.as_u64() as usize
    }

    #[inline]
    pub(super) fn as_bool(self) -> bool {
        match self {
            Self::Bool(b) => b,
            Self::U32(v) => v != 0,
            Self::U64(v) => v != 0,
            Self::I32(v) => v != 0,
            Self::I64(v) => v != 0,
            Self::F32(v) => v != 0.0,
            Self::F64(v) => v != 0.0,
        }
    }

    #[inline]
    pub(super) const fn is_float(self) -> bool {
        matches!(self, Self::F32(_) | Self::F64(_))
    }

    #[inline]
    pub(super) fn coerce_to(self, ty: ScalarType, prec: EvalPrecision) -> Self {
        match ty {
            ScalarType::Bool => Self::Bool(self.as_bool()),
            ScalarType::I8 => Self::I32(i32::from(self.as_i32() as i8)),
            ScalarType::U8 => Self::U32(u32::from(self.as_u32() as u8)),
            ScalarType::Fp8E4m3 => match self {
                Self::U32(b) => Self::U32(b & 0xFF),
                other => Self::U32(u32::from(f64_to_fp8_e4m3(other.as_f64()))),
            },
            ScalarType::I16 => Self::I32(i32::from(self.as_i32() as i16)),
            ScalarType::U16 => Self::U32(u32::from(self.as_u32() as u16)),
            ScalarType::I32 => Self::I32(self.as_i32()),
            ScalarType::U32 => Self::U32(self.as_u32()),
            ScalarType::I64 => Self::I64(self.as_i64()),
            ScalarType::U64 => Self::U64(self.as_u64()),
            ScalarType::F16 => match self {
                Self::U32(bits) => Self::U32(bits & 0xFFFF),
                other => Self::U32(u32::from(f64_to_f16(other.as_f64()))),
            },
            ScalarType::Bf16 => match self {
                Self::U32(bits) => Self::U32(bits & 0xFFFF),
                other => Self::U32(u32::from(f64_to_bf16(other.as_f64()))),
            },
            ScalarType::F32 => match prec {
                EvalPrecision::F32 => Self::F32(self.as_f32()),
                EvalPrecision::F64 => Self::F64(self.as_f64()),
            },
            ScalarType::F64 => Self::F64(self.as_f64()),
        }
    }
}

// ============================================================================
// Slot-Indexed Compiled IR
// ============================================================================

#[derive(Clone, Debug)]
pub(super) enum CForStep {
    Add(CExpr),
    Shr(u32),
}

#[derive(Clone, Debug)]
pub(super) struct CQuantRead {
    pub(super) data_buf: usize,
    pub(super) scale_buf: usize,
    pub(super) outer_scale: Option<Box<CExpr>>,
    pub(super) data_base: Box<CExpr>,
    pub(super) scale_base: Box<CExpr>,
    pub(super) block_index: Box<CExpr>,
    pub(super) n_blocks: Box<CExpr>,
    pub(super) elem_in_block: Box<CExpr>,
    pub(super) predicated: bool,
}

#[derive(Clone, Debug)]
pub(super) struct CVecLoad {
    pub(super) space: MemSpace,
    pub(super) slot: usize,
    pub(super) elem_ty: ScalarType,
    pub(super) lanes: u8,
    pub(super) index: Box<CExpr>,
}

#[derive(Clone, Debug)]
pub(super) enum CExpr {
    IntLit(i64, ScalarType),
    UIntLit(u64, ScalarType),
    FloatLit(f64, ScalarType),
    BoolLit(bool),
    Var(usize),
    Builtin(BlockBuiltin),
    Cast {
        expr: Box<CExpr>,
        to: ScalarType,
    },
    CodecConvert {
        op: CodecConvertOp,
        expr: Box<CExpr>,
    },
    Unary {
        op: BlockUnaryOp,
        expr: Box<CExpr>,
    },
    Binary {
        op: BlockBinaryOp,
        lhs: Box<CExpr>,
        rhs: Box<CExpr>,
    },
    Fma {
        a: Box<CExpr>,
        b: Box<CExpr>,
        c: Box<CExpr>,
    },
    Dot4I8 {
        a: Box<CExpr>,
        b: Box<CExpr>,
        acc: Box<CExpr>,
    },
    Select {
        cond: Box<CExpr>,
        then_val: Box<CExpr>,
        else_val: Box<CExpr>,
    },
    LoadGlobal {
        buf_id: usize,
        elem_ty: ScalarType,
        index: Box<CExpr>,
    },
    LoadShared {
        base: usize,
        count: usize,
        index: Box<CExpr>,
    },
    LoadLocal {
        base: usize,
        len: usize,
        index: Box<CExpr>,
    },
    VecExtract {
        vec_slot: usize,
        lane: u8,
    },
    QuantRead(Box<CQuantRead>),
    WarpShuffleXor {
        value: Box<CExpr>,
        mask: Box<CExpr>,
    },
    WarpReduce {
        op: BlockReduceOp,
        value: Box<CExpr>,
    },
}

/// Slot-compiled leaf statement shared between `CLaneStmt` and `CBlockStmt`.
#[derive(Clone, Debug)]
pub(super) enum CLeafStmt {
    LetScalar {
        slot: usize,
        ty: ScalarType,
        expr: CExpr,
        has_warp_op: bool,
    },
    LetVec {
        vec_slot: usize,
        load: CVecLoad,
    },
    Assign {
        slot: usize,
        ty: ScalarType,
        expr: CExpr,
        has_warp_op: bool,
    },
    StoreGlobal {
        buf_id: usize,
        elem_ty: ScalarType,
        index: CExpr,
        value: CExpr,
    },
    StoreShared {
        base: usize,
        count: usize,
        elem_ty: ScalarType,
        index: CExpr,
        value: CExpr,
    },
    StoreLocal {
        base: usize,
        len: usize,
        elem_ty: ScalarType,
        index: CExpr,
        value: CExpr,
    },
    AtomicRmwGlobal {
        dst: Option<(usize, ScalarType)>,
        buf_id: usize,
        elem_ty: ScalarType,
        index: CExpr,
        value: CExpr,
        op: AtomicOp,
    },
    AtomicRmwShared {
        dst: Option<(usize, ScalarType)>,
        base: usize,
        count: usize,
        elem_ty: ScalarType,
        index: CExpr,
        value: CExpr,
        op: AtomicOp,
    },
}

impl CLeafStmt {
    #[inline]
    pub(super) const fn warp_assign(&self) -> Option<(usize, ScalarType, &CExpr)> {
        match self {
            Self::LetScalar {
                slot,
                ty,
                expr,
                has_warp_op: true,
            }
            | Self::Assign {
                slot,
                ty,
                expr,
                has_warp_op: true,
            } => Some((*slot, *ty, expr)),
            _ => None,
        }
    }
}

#[derive(Clone, Debug)]
pub(super) enum CLaneStmt {
    Leaf(CLeafStmt),
    If {
        cond: CExpr,
        then_body: Vec<CLaneStmt>,
        else_body: Vec<CLaneStmt>,
    },
    For {
        slot: usize,
        ty: ScalarType,
        start: CExpr,
        end: CExpr,
        step: CForStep,
        body: Vec<CLaneStmt>,
    },
}

#[derive(Clone, Debug)]
pub(super) enum CBlockStmt {
    Leaf(CLeafStmt),
    UniformIf {
        cond: CExpr,
        then_body: Vec<CBlockStmt>,
        else_body: Vec<CBlockStmt>,
    },
    UniformFor {
        slot: usize,
        ty: ScalarType,
        start: CExpr,
        end: CExpr,
        step: CForStep,
        body: Vec<CBlockStmt>,
    },
    UniformEarlyReturn {
        cond: CExpr,
    },
    LanePredicated {
        cond: CExpr,
        body: Vec<CLaneStmt>,
    },
    LaneIf {
        cond: CExpr,
        then_body: Vec<CLaneStmt>,
        else_body: Vec<CLaneStmt>,
    },
    LaneFor {
        slot: usize,
        ty: ScalarType,
        start: CExpr,
        end: CExpr,
        step: CForStep,
        body: Vec<CLaneStmt>,
    },
    Sync,
    BlockReduce {
        dst_slot: usize,
        op: BlockReduceOp,
        value: CExpr,
        width: u32,
    },
    AsyncCopy {
        dst_base: usize,
        dst_count: usize,
        dst_elem_ty: ScalarType,
        dst_index: CExpr,
        src_buf: usize,
        src_index: CExpr,
        bytes: usize,
    },
    MmaTile {
        guard_cond: Option<CExpr>,
        compute: Option<Box<CTileMmaCompute>>,
        fast_body: Vec<CBlockStmt>,
        tail_fallback: Vec<CBlockStmt>,
    },
    CopyTile(Box<CCopyTile>),
    FragZero {
        base: usize,
        len: usize,
        elem_ty: ScalarType,
    },
    MmaAccum(Box<CMmaAccum>),
    FragStore(Box<CFragStore>),
}

#[derive(Clone, Debug)]
pub(super) struct CCopyTile {
    pub(super) label: String,
    pub(super) src_space: MemSpace,
    pub(super) src_slot: usize,
    pub(super) src_count: usize,
    pub(super) src_offset: CExpr,
    pub(super) src_stride: CExpr,
    pub(super) dst_space: MemSpace,
    pub(super) dst_slot: usize,
    pub(super) dst_count: usize,
    pub(super) dst_offset: CExpr,
    pub(super) dst_stride: CExpr,
    pub(super) elem_ty: ScalarType,
    pub(super) rows: usize,
    pub(super) cols: usize,
    pub(super) swizzle: SwizzleMode,
    pub(super) row_limit: Option<CExpr>,
    pub(super) col_limit: Option<CExpr>,
}

#[derive(Clone, Debug)]
pub(super) struct CMmaAccum {
    pub(super) label: String,
    pub(super) frag_base: usize,
    pub(super) a_base: usize,
    pub(super) a_count: usize,
    pub(super) a_offset: CExpr,
    pub(super) a_stride: CExpr,
    pub(super) a_swizzle: SwizzleMode,
    pub(super) a_ty: ScalarType,
    pub(super) b_base: usize,
    pub(super) b_count: usize,
    pub(super) b_offset: CExpr,
    pub(super) b_stride: CExpr,
    pub(super) b_swizzle: SwizzleMode,
    pub(super) b_ty: ScalarType,
    pub(super) b_transposed: bool,
    pub(super) m: usize,
    pub(super) n: usize,
    pub(super) k: usize,
}

#[derive(Clone, Debug)]
pub(super) struct CFragStore {
    pub(super) label: String,
    pub(super) frag_base: usize,
    pub(super) dst_space: MemSpace,
    pub(super) dst_slot: usize,
    pub(super) dst_count: usize,
    pub(super) dst_offset: CExpr,
    pub(super) dst_stride: CExpr,
    pub(super) m: usize,
    pub(super) n: usize,
    pub(super) dst_ty: ScalarType,
    pub(super) row_limit: Option<CExpr>,
    pub(super) col_limit: Option<CExpr>,
    pub(super) guard_cond: Option<CExpr>,
    pub(super) tail_fallback: Vec<CBlockStmt>,
}

#[derive(Clone, Debug)]
pub(super) struct CTileMmaDirectDst {
    pub(super) buf_id: usize,
    pub(super) dst_ty: ScalarType,
    pub(super) ldc: CExpr,
    pub(super) c_offset: CExpr,
    pub(super) add_inplace: bool,
}

#[derive(Clone, Debug)]
pub(super) struct CTileMmaCompute {
    pub(super) m: usize,
    pub(super) n: usize,
    pub(super) k: usize,
    pub(super) a_src: MmaSourceKind,
    pub(super) b_src: MmaSourceKind,
    pub(super) a_slot: usize,
    pub(super) b_slot: usize,
    pub(super) c_base: usize,
    pub(super) direct_dst: Option<CTileMmaDirectDst>,
    pub(super) a_ty: ScalarType,
    pub(super) b_ty: ScalarType,
    pub(super) transpose_b: bool,
    pub(super) lda: CExpr,
    pub(super) ldb: CExpr,
    pub(super) a_offset: CExpr,
    pub(super) b_offset: CExpr,
    pub(super) m_valid: CExpr,
    pub(super) n_valid: CExpr,
    pub(super) zero_init_c: bool,
}

/// Slot-compiled [`BlockKernel`] ready for high-speed repeated CPU evaluation.
#[derive(Clone, Debug)]
pub struct CompiledBlockKernel {
    /// Entry-point kernel symbol name.
    pub name: String,
    /// Number of expected device buffer arguments.
    pub num_buffers: usize,
    /// Ordered buffer names (for diagnostics).
    pub buffer_names: Vec<String>,
    /// Expected scalar parameter types in ABI order.
    pub scalar_types: Vec<ScalarType>,
    /// Default CTA block dimensions from [`BlockKernel::launch`].
    pub default_block: [u32; 3],
    /// Total scalar variable slots per thread.
    pub(super) num_vars: usize,
    /// Total vector register slots per thread (`[Val; 8]`).
    pub(super) num_vec_vars: usize,
    /// Total local-array element slots per thread.
    pub(super) local_mem_len: usize,
    /// Total shared-memory element slots per CTA.
    pub(super) shared_mem_len: usize,
    /// Total register-resident [`BlockType::TileFragment`] element slots per CTA.
    pub(super) frag_mem_len: usize,
    /// Statically initialized shared-memory slices `(base_slot, elem_ty, values)`.
    pub(super) shared_inits: Vec<(usize, ScalarType, Vec<f64>)>,
    /// `true` when threads have zero cross-lane dependencies (no sync/shared/reduce/warp ops).
    pub(super) lane_independent: bool,
    /// Compiled top-level statements.
    pub(super) body: Vec<CBlockStmt>,
}

/// Executes a pre-compiled [`CompiledBlockKernel`] over strictly bounded device byte slices.
///
/// # Errors
/// Returns an error on ABI arity mismatch or any out-of-bounds global/shared/local access.
#[expect(
    clippy::too_many_lines,
    reason = "Dispatches compiled BlockIr kernel across lane-independent or lockstep CTA grid."
)]
pub fn eval_compiled_block_ir(
    compiled: &CompiledBlockKernel,
    bufs: &mut [&mut [u8]],
    scalars: &[EvalScalar],
    grid: [u32; 3],
    block: [u32; 3],
    prec: EvalPrecision,
) -> anyhow::Result<()> {
    ensure!(
        bufs.len() == compiled.num_buffers,
        "eval_block_ir(`{}`): expected {} buffers, got {}",
        compiled.name,
        compiled.num_buffers,
        bufs.len()
    );
    ensure!(
        scalars.len() == compiled.scalar_types.len(),
        "eval_block_ir(`{}`): expected {} scalars, got {}",
        compiled.name,
        compiled.scalar_types.len(),
        scalars.len()
    );
    if grid.contains(&0) || block.contains(&0) {
        return Ok(());
    }

    let n_threads = (block[0] as usize) * (block[1] as usize) * (block[2] as usize);
    let init_scalars: Vec<Val> = scalars
        .iter()
        .zip(compiled.scalar_types.iter())
        .map(|(&s, &ty)| scalar_arg_to_val(s, ty, prec))
        .collect();

    let mut shared = vec![Val::default(); compiled.shared_mem_len];
    let mut frags = vec![Val::default(); compiled.frag_mem_len];

    if compiled.lane_independent {
        let mut regs = vec![Val::default(); compiled.num_vars];
        let mut vec_regs = vec![[Val::default(); 8]; compiled.num_vec_vars];
        let mut local = vec![Val::default(); compiled.local_mem_len];
        let mut ctx = LaneCtx {
            kernel: compiled,
            bufs,
            shared: &mut shared,
            frags: &mut frags,
            prec,
        };
        for bz in 0..grid[2] {
            for by in 0..grid[1] {
                for bx in 0..grid[0] {
                    let mut linear_tid = 0u32;
                    for tz in 0..block[2] {
                        for ty in 0..block[1] {
                            for tx in 0..block[0] {
                                regs[..init_scalars.len()].copy_from_slice(&init_scalars);
                                local.fill(Val::default());
                                let tc = ThreadCoords {
                                    bid: [bx, by, bz],
                                    tid: [tx, ty, tz],
                                    bdim: block,
                                    gdim: grid,
                                    linear_tid,
                                };
                                let _ = exec_lane_independent_stmts(
                                    &mut ctx,
                                    &compiled.body,
                                    &mut regs,
                                    &mut vec_regs,
                                    &mut local,
                                    tc,
                                )?;
                                linear_tid += 1;
                            }
                        }
                    }
                }
            }
        }
        return Ok(());
    }

    let mut regs_all = vec![Val::default(); n_threads * compiled.num_vars];
    let mut vec_all = vec![[Val::default(); 8]; n_threads * compiled.num_vec_vars];
    let mut local_all = vec![Val::default(); n_threads * compiled.local_mem_len];
    let mut coords = Vec::with_capacity(n_threads);
    let mut ctx = LaneCtx {
        kernel: compiled,
        bufs,
        shared: &mut shared,
        frags: &mut frags,
        prec,
    };

    for bz in 0..grid[2] {
        for by in 0..grid[1] {
            for bx in 0..grid[0] {
                ctx.shared.fill(Val::zero_for(ScalarType::F32, prec));
                ctx.frags.fill(Val::zero_for(ScalarType::F32, prec));
                for (base, elem_ty, vals) in &compiled.shared_inits {
                    for (i, &v) in vals.iter().enumerate() {
                        ctx.shared[base + i] = init_shared_val(v, *elem_ty, prec);
                    }
                }
                local_all.fill(Val::default());
                coords.clear();
                let mut linear_tid = 0u32;
                for tz in 0..block[2] {
                    for ty in 0..block[1] {
                        for tx in 0..block[0] {
                            let base = (linear_tid as usize) * compiled.num_vars;
                            regs_all[base..base + init_scalars.len()]
                                .copy_from_slice(&init_scalars);
                            coords.push(ThreadCoords {
                                bid: [bx, by, bz],
                                tid: [tx, ty, tz],
                                bdim: block,
                                gdim: grid,
                                linear_tid,
                            });
                            linear_tid += 1;
                        }
                    }
                }
                let _ = exec_cta_stmts(
                    &mut ctx,
                    &compiled.body,
                    &mut regs_all,
                    &mut vec_all,
                    &mut local_all,
                    &coords,
                )?;
            }
        }
    }
    Ok(())
}

/// Compiles and executes a [`BlockKernel`] in a single call.
///
/// # Errors
/// Returns an error if compilation or execution fails.
pub fn eval_block_ir(
    kernel: &BlockKernel,
    bufs: &mut [&mut [u8]],
    scalars: &[EvalScalar],
    grid: [u32; 3],
    block: [u32; 3],
    prec: EvalPrecision,
) -> anyhow::Result<()> {
    let compiled = CompiledBlockKernel::compile(kernel)?;
    eval_compiled_block_ir(&compiled, bufs, scalars, grid, block, prec)
}
