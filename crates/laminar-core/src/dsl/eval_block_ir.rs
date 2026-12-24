//! Unified Fast Pure-Rust `BlockIr` Interpreter (`EvalPrecision::F32` & `EvalPrecision::F64`).
//!
//! Compiles any 4-pass-verified [`BlockKernel`] once into dense slot-indexed instructions
//! ([`CompiledBlockKernel`]) with flat `Vec<Val>` register/shared/local storage (zero
//! `HashMap<String, _>` lookups in inner loops!) and executes the CTA grid faithfully in either:
//! - [`EvalPrecision::F32`]: single-precision `f32` arithmetic (backing `RustCpuRuntime`)
//! - [`EvalPrecision::F64`]: double-precision `f64` arithmetic (backing `reference_eval` FP64 oracles)
//!
//! Supports all `BlockIr` constructs used across all 42 canonical `BLOCK_IR_CANONICAL_KERNEL_NAMES`:
//! CTA barriers (`Sync`), `BlockReduce`, `WarpReduce`, `WarpShuffleXor`, `SharedAlloc`,
//! `LocalArray`, `UniformIf`, `UniformFor`, `UniformEarlyReturn`, `LanePredicated`, `LaneIf`,
//! `LaneFor`, `VecLoad`/`VecExtract`/`VecStore`, `QuantRead` (NVFP4), `AsyncCopy`, `MmaTile`,
//! and all 9 [`CodecConvertOp`] formats (`BF16`, `F16`, `FP8 E4M3`, `FP4 E2M1`, `UE8M0`).

use std::collections::HashMap;
use std::sync::OnceLock;

use anyhow::{Context as _, bail, ensure};

use crate::dsl::{
    abi::KernelAbiParam,
    block_ir::{
        AsyncCopyOp, AtomicOp, BlockBinaryOp, BlockBuiltin, BlockExpr, BlockKernel,
        BlockQuantAccess, BlockReduceOp, BlockStmt, BlockType, BlockUnaryOp, CodecConvertOp,
        ForStep, LaneStmt, MemSpace, MmaSourceKind, MmaTailGuard, ScalarType, SwizzleMode,
        VecLoadStore,
    },
    canonical::canonical_core_programs,
    lower_to_block_ir::try_lower_to_block_ir,
    scalar_codec::{
        bf16_to_f64, f16_to_f64, f64_to_bf16, f64_to_f16, f64_to_fp4_e2m1, f64_to_fp8_e4m3,
        fp4_e2m1_to_f64, fp8_e4m3_to_f64, ue8m0_to_f64,
    },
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
enum Val {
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
    const fn zero_for(ty: ScalarType, prec: EvalPrecision) -> Self {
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
    fn float_val(v: f64, prec: EvalPrecision) -> Self {
        match prec {
            EvalPrecision::F32 => Self::F32(v as f32),
            EvalPrecision::F64 => Self::F64(v),
        }
    }

    #[inline]
    fn as_f32(self) -> f32 {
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
    fn as_f64(self) -> f64 {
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
    fn as_u32(self) -> u32 {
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
    fn as_u64(self) -> u64 {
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
    fn as_i32(self) -> i32 {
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
    fn as_i64(self) -> i64 {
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
    fn as_usize(self) -> usize {
        self.as_u64() as usize
    }

    #[inline]
    fn as_bool(self) -> bool {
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
    const fn is_float(self) -> bool {
        matches!(self, Self::F32(_) | Self::F64(_))
    }

    #[inline]
    fn coerce_to(self, ty: ScalarType, prec: EvalPrecision) -> Self {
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
enum CForStep {
    Add(CExpr),
    Shr(u32),
}

#[derive(Clone, Debug)]
struct CQuantRead {
    data_buf: usize,
    scale_buf: usize,
    outer_scale: Option<Box<CExpr>>,
    data_base: Box<CExpr>,
    scale_base: Box<CExpr>,
    block_index: Box<CExpr>,
    n_blocks: Box<CExpr>,
    elem_in_block: Box<CExpr>,
    predicated: bool,
}

#[derive(Clone, Debug)]
struct CVecLoad {
    space: MemSpace,
    slot: usize,
    elem_ty: ScalarType,
    lanes: u8,
    index: Box<CExpr>,
}

#[derive(Clone, Debug)]
enum CExpr {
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

#[derive(Clone, Debug)]
enum CLaneStmt {
    LetScalar {
        slot: usize,
        ty: ScalarType,
        expr: CExpr,
    },
    LetVec {
        vec_slot: usize,
        load: CVecLoad,
    },
    Assign {
        slot: usize,
        ty: ScalarType,
        expr: CExpr,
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
enum CBlockStmt {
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
struct CCopyTile {
    label: String,
    src_space: MemSpace,
    src_slot: usize,
    src_count: usize,
    src_offset: CExpr,
    src_stride: CExpr,
    dst_space: MemSpace,
    dst_slot: usize,
    dst_count: usize,
    dst_offset: CExpr,
    dst_stride: CExpr,
    elem_ty: ScalarType,
    rows: usize,
    cols: usize,
    swizzle: SwizzleMode,
    row_limit: Option<CExpr>,
    col_limit: Option<CExpr>,
}

#[derive(Clone, Debug)]
struct CMmaAccum {
    label: String,
    frag_base: usize,
    a_base: usize,
    a_count: usize,
    a_offset: CExpr,
    a_stride: CExpr,
    a_swizzle: SwizzleMode,
    a_ty: ScalarType,
    b_base: usize,
    b_count: usize,
    b_offset: CExpr,
    b_stride: CExpr,
    b_swizzle: SwizzleMode,
    b_ty: ScalarType,
    b_transposed: bool,
    m: usize,
    n: usize,
    k: usize,
}

#[derive(Clone, Debug)]
struct CFragStore {
    label: String,
    frag_base: usize,
    dst_space: MemSpace,
    dst_slot: usize,
    dst_count: usize,
    dst_offset: CExpr,
    dst_stride: CExpr,
    m: usize,
    n: usize,
    dst_ty: ScalarType,
    row_limit: Option<CExpr>,
    col_limit: Option<CExpr>,
    guard_cond: Option<CExpr>,
    tail_fallback: Vec<CBlockStmt>,
}

#[derive(Clone, Debug)]
struct CTileMmaDirectDst {
    buf_id: usize,
    dst_ty: ScalarType,
    ldc: CExpr,
    c_offset: CExpr,
    add_inplace: bool,
}

#[derive(Clone, Debug)]
struct CTileMmaCompute {
    m: usize,
    n: usize,
    k: usize,
    a_src: MmaSourceKind,
    b_src: MmaSourceKind,
    a_slot: usize,
    b_slot: usize,
    c_base: usize,
    direct_dst: Option<CTileMmaDirectDst>,
    a_ty: ScalarType,
    b_ty: ScalarType,
    transpose_b: bool,
    lda: CExpr,
    ldb: CExpr,
    a_offset: CExpr,
    b_offset: CExpr,
    m_valid: CExpr,
    n_valid: CExpr,
    zero_init_c: bool,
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
    num_vars: usize,
    /// Total vector register slots per thread (`[Val; 8]`).
    num_vec_vars: usize,
    /// Total local-array element slots per thread.
    local_mem_len: usize,
    /// Total shared-memory element slots per CTA.
    shared_mem_len: usize,
    /// Total register-resident [`BlockType::TileFragment`] element slots per CTA.
    frag_mem_len: usize,
    /// Statically initialized shared-memory slices `(base_slot, elem_ty, values)`.
    shared_inits: Vec<(usize, ScalarType, Vec<f64>)>,
    /// `true` when threads have zero cross-lane dependencies (no sync/shared/reduce/warp ops).
    lane_independent: bool,
    /// Compiled top-level statements.
    body: Vec<CBlockStmt>,
}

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

    #[expect(
        clippy::too_many_lines,
        reason = "Compiles all LaneStmt variants to dense slot-indexed CLaneStmt."
    )]
    fn compile_lane_stmts(&mut self, stmts: &[LaneStmt]) -> anyhow::Result<Vec<CLaneStmt>> {
        self.push_scope();
        let mut out = Vec::with_capacity(stmts.len());
        for stmt in stmts {
            match stmt {
                LaneStmt::Let { name, ty, expr } => match ty {
                    BlockType::Scalar(st) => {
                        let ce = self.compile_expr(expr)?;
                        let slot = self.alloc_var(name, *st);
                        out.push(CLaneStmt::LetScalar {
                            slot,
                            ty: *st,
                            expr: ce,
                        });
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
                        out.push(CLaneStmt::LetVec { vec_slot, load });
                    }
                    BlockType::Array { elem, len } => {
                        self.alloc_local_array(name, *elem, *len);
                    }
                    BlockType::TileFragment { elem, rows, cols } => {
                        let base = self.frag_mem_len;
                        let r = usize::from(*rows);
                        let c = usize::from(*cols);
                        self.frag_mem_len += r * c;
                        self.frag_map.insert(name.clone(), (base, r, c, *elem));
                    }
                },
                LaneStmt::LocalArray { name, elem_ty, len } => {
                    self.alloc_local_array(name, *elem_ty, *len);
                }
                LaneStmt::Assign { name, expr } => {
                    let (slot, ty) = self.lookup_var(name)?;
                    let ce = self.compile_expr(expr)?;
                    out.push(CLaneStmt::Assign { slot, ty, expr: ce });
                }
                LaneStmt::Store {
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
                        MemSpace::Global | MemSpace::Constant => out.push(CLaneStmt::StoreGlobal {
                            buf_id: self.lookup_buf(buf)?,
                            elem_ty: *elem_ty,
                            index: idx,
                            value: val,
                        }),
                        MemSpace::Shared => {
                            self.has_cta_collective = true;
                            let (base, count, _) = self.lookup_shared(buf)?;
                            out.push(CLaneStmt::StoreShared {
                                base,
                                count,
                                elem_ty: *elem_ty,
                                index: idx,
                                value: val,
                            });
                        }
                        MemSpace::Register => {
                            let (base, len, _) = self.lookup_local(buf)?;
                            out.push(CLaneStmt::StoreLocal {
                                base,
                                len,
                                elem_ty: *elem_ty,
                                index: idx,
                                value: val,
                            });
                        }
                    }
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
                    let dst_slot = dst.as_ref().map(|n| self.lookup_var(n)).transpose()?;
                    let idx = self.compile_expr(index)?;
                    let val = self.compile_expr(value)?;
                    match space {
                        MemSpace::Global => out.push(CLaneStmt::AtomicRmwGlobal {
                            dst: dst_slot,
                            buf_id: self.lookup_buf(buf)?,
                            elem_ty: *elem_ty,
                            index: idx,
                            value: val,
                            op: *op,
                        }),
                        MemSpace::Shared => {
                            self.has_cta_collective = true;
                            let (base, count, _) = self.lookup_shared(buf)?;
                            out.push(CLaneStmt::AtomicRmwShared {
                                dst: dst_slot,
                                base,
                                count,
                                elem_ty: *elem_ty,
                                index: idx,
                                value: val,
                                op: *op,
                            });
                        }
                        other => bail!(
                            "eval_block_ir(`{}`): unsupported AtomicRmw space {other:?}",
                            self.kernel_name
                        ),
                    }
                }
                LaneStmt::VecStore(_) => bail!(
                    "eval_block_ir(`{}`): LaneStmt::VecStore not supported yet",
                    self.kernel_name
                ),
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
                LaneStmt::Comment(_) => {}
                LaneStmt::ComptimeIf { .. } | LaneStmt::ComptimeFor { .. } => {
                    bail!(
                        "eval_block_ir(`{}`): unspecialized LaneStmt ComptimeIf/ComptimeFor (run Pass 0 first)",
                        self.kernel_name
                    );
                }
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
            match stmt {
                BlockStmt::Let { name, ty, expr } => match ty {
                    BlockType::Scalar(st) => {
                        let ce = self.compile_expr(expr)?;
                        let has_warp_op = expr_has_warp_op(&ce);
                        let slot = self.alloc_var(name, *st);
                        out.push(CBlockStmt::LetScalar {
                            slot,
                            ty: *st,
                            expr: ce,
                            has_warp_op,
                        });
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
                        out.push(CBlockStmt::LetVec { vec_slot, load });
                    }
                    BlockType::Array { elem, len } => {
                        self.alloc_local_array(name, *elem, *len);
                    }
                    BlockType::TileFragment { elem, rows, cols } => {
                        let base = self.frag_mem_len;
                        let r = usize::from(*rows);
                        let c = usize::from(*cols);
                        self.frag_mem_len += r * c;
                        self.frag_map.insert(name.clone(), (base, r, c, *elem));
                    }
                },
                BlockStmt::LocalArray { name, elem_ty, len } => {
                    self.alloc_local_array(name, *elem_ty, *len);
                }
                BlockStmt::Assign { name, expr } => {
                    let (slot, ty) = self.lookup_var(name)?;
                    let ce = self.compile_expr(expr)?;
                    let has_warp_op = expr_has_warp_op(&ce);
                    out.push(CBlockStmt::Assign {
                        slot,
                        ty,
                        expr: ce,
                        has_warp_op,
                    });
                }
                BlockStmt::Store {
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
                        MemSpace::Global | MemSpace::Constant => {
                            out.push(CBlockStmt::StoreGlobal {
                                buf_id: self.lookup_buf(buf)?,
                                elem_ty: *elem_ty,
                                index: idx,
                                value: val,
                            });
                        }
                        MemSpace::Shared => {
                            self.has_cta_collective = true;
                            let (base, count, _) = self.lookup_shared(buf)?;
                            out.push(CBlockStmt::StoreShared {
                                base,
                                count,
                                elem_ty: *elem_ty,
                                index: idx,
                                value: val,
                            });
                        }
                        MemSpace::Register => {
                            let (base, len, _) = self.lookup_local(buf)?;
                            out.push(CBlockStmt::StoreLocal {
                                base,
                                len,
                                elem_ty: *elem_ty,
                                index: idx,
                                value: val,
                            });
                        }
                    }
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
                    let dst_slot = dst.as_ref().map(|n| self.lookup_var(n)).transpose()?;
                    let idx = self.compile_expr(index)?;
                    let val = self.compile_expr(value)?;
                    match space {
                        MemSpace::Global => out.push(CBlockStmt::AtomicRmwGlobal {
                            dst: dst_slot,
                            buf_id: self.lookup_buf(buf)?,
                            elem_ty: *elem_ty,
                            index: idx,
                            value: val,
                            op: *op,
                        }),
                        MemSpace::Shared => {
                            self.has_cta_collective = true;
                            let (base, count, _) = self.lookup_shared(buf)?;
                            out.push(CBlockStmt::AtomicRmwShared {
                                dst: dst_slot,
                                base,
                                count,
                                elem_ty: *elem_ty,
                                index: idx,
                                value: val,
                                op: *op,
                            });
                        }
                        other => bail!(
                            "eval_block_ir(`{}`): unsupported AtomicRmw space {other:?}",
                            self.kernel_name
                        ),
                    }
                }
                BlockStmt::VecStore(_) => bail!(
                    "eval_block_ir(`{}`): BlockStmt::VecStore not supported yet",
                    self.kernel_name
                ),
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
                    let c = self.compile_expr(cond)?;
                    out.push(CBlockStmt::UniformEarlyReturn { cond: c });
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
                        let a_slot = match mma.a_src {
                            MmaSourceKind::SharedTile => self
                                .shared_map
                                .get(&mma.a_buf)
                                .with_context(|| {
                                    format!(
                                        "eval_block_ir(`{}`): MmaTile `{}` unknown shared A `{}`",
                                        self.kernel_name, mma.label, mma.a_buf
                                    )
                                })?
                                .0,
                            MmaSourceKind::DeviceTensor => {
                                *self.buf_map.get(&mma.a_buf).with_context(|| {
                                    format!(
                                        "eval_block_ir(`{}`): MmaTile `{}` unknown device A `{}`",
                                        self.kernel_name, mma.label, mma.a_buf
                                    )
                                })?
                            }
                        };
                        let b_slot = match mma.b_src {
                            MmaSourceKind::SharedTile => self
                                .shared_map
                                .get(&mma.b_buf)
                                .with_context(|| {
                                    format!(
                                        "eval_block_ir(`{}`): MmaTile `{}` unknown shared B `{}`",
                                        self.kernel_name, mma.label, mma.b_buf
                                    )
                                })?
                                .0,
                            MmaSourceKind::DeviceTensor => {
                                *self.buf_map.get(&mma.b_buf).with_context(|| {
                                    format!(
                                        "eval_block_ir(`{}`): MmaTile `{}` unknown device B `{}`",
                                        self.kernel_name, mma.label, mma.b_buf
                                    )
                                })?
                            }
                        };
                        let (c_base, direct_dst) = if let Some(d) = &c.direct_dst {
                            let buf_id = self.lookup_buf(&d.dst_buf)?;
                            (
                                0usize,
                                Some(CTileMmaDirectDst {
                                    buf_id,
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
                    let (guard_cond, tail_fallback) = match &mma.tail_guard {
                        MmaTailGuard::StaticallyFull => (None, Vec::new()),
                        MmaTailGuard::UniformGuarded {
                            guard_cond,
                            tail_fallback,
                        } => (
                            Some(self.compile_expr(guard_cond)?),
                            self.compile_block_stmts(tail_fallback)?,
                        ),
                    };
                    out.push(CBlockStmt::MmaTile {
                        guard_cond,
                        compute,
                        fast_body,
                        tail_fallback,
                    });
                }
                BlockStmt::CopyTile(ct) => {
                    self.has_cta_collective = true;
                    let (src_slot, src_count) = match ct.src_space {
                        MemSpace::Shared => {
                            let &(base, count, _) =
                                self.shared_map.get(&ct.src_buf).with_context(|| {
                                    format!(
                                        "eval_block_ir(`{}`): CopyTile `{}` unknown shared src `{}`",
                                        self.kernel_name, ct.label, ct.src_buf
                                    )
                                })?;
                            (base, count)
                        }
                        MemSpace::Global => (self.lookup_buf(&ct.src_buf)?, 0),
                        other => bail!(
                            "eval_block_ir(`{}`): CopyTile `{}` unsupported src_space {:?}",
                            self.kernel_name,
                            ct.label,
                            other
                        ),
                    };
                    let (dst_slot, dst_count) = match ct.dst_space {
                        MemSpace::Shared => {
                            let &(base, count, _) =
                                self.shared_map.get(&ct.dst_buf).with_context(|| {
                                    format!(
                                        "eval_block_ir(`{}`): CopyTile `{}` unknown shared dst `{}`",
                                        self.kernel_name, ct.label, ct.dst_buf
                                    )
                                })?;
                            (base, count)
                        }
                        MemSpace::Global => (self.lookup_buf(&ct.dst_buf)?, 0),
                        other => bail!(
                            "eval_block_ir(`{}`): CopyTile `{}` unsupported dst_space {:?}",
                            self.kernel_name,
                            ct.label,
                            other
                        ),
                    };
                    let row_limit = ct
                        .row_limit
                        .as_ref()
                        .map(|e| self.compile_expr(e))
                        .transpose()?;
                    let col_limit = ct
                        .col_limit
                        .as_ref()
                        .map(|e| self.compile_expr(e))
                        .transpose()?;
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
                        row_limit,
                        col_limit,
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
                    let &(frag_base, fr, fc, _) =
                        self.frag_map.get(&ma.acc).with_context(|| {
                            format!(
                                "eval_block_ir(`{}`): MmaAccum `{}` unknown TileFragment `{}`",
                                self.kernel_name, ma.label, ma.acc
                            )
                        })?;
                    let m = usize::from(ma.m);
                    let n = usize::from(ma.n);
                    let k = usize::from(ma.k);
                    ensure!(
                        fr == m && fc == n,
                        "eval_block_ir(`{}`): MmaAccum `{}` dims ({m}x{n}) != fragment `{}` ({fr}x{fc})",
                        self.kernel_name,
                        ma.label,
                        ma.acc
                    );
                    let &(a_base, a_count, _) =
                        self.shared_map.get(&ma.a_buf).with_context(|| {
                            format!(
                                "eval_block_ir(`{}`): MmaAccum `{}` unknown shared A `{}`",
                                self.kernel_name, ma.label, ma.a_buf
                            )
                        })?;
                    let &(b_base, b_count, _) =
                        self.shared_map.get(&ma.b_buf).with_context(|| {
                            format!(
                                "eval_block_ir(`{}`): MmaAccum `{}` unknown shared B `{}`",
                                self.kernel_name, ma.label, ma.b_buf
                            )
                        })?;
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
                    let &(frag_base, fr, fc, _) =
                        self.frag_map.get(&fs.src).with_context(|| {
                            format!(
                                "eval_block_ir(`{}`): FragStore `{}` unknown TileFragment `{}`",
                                self.kernel_name, fs.label, fs.src
                            )
                        })?;
                    let m = usize::from(fs.m);
                    let n = usize::from(fs.n);
                    ensure!(
                        fr == m && fc == n,
                        "eval_block_ir(`{}`): FragStore `{}` dims ({m}x{n}) != fragment `{}` ({fr}x{fc})",
                        self.kernel_name,
                        fs.label,
                        fs.src
                    );
                    let (dst_slot, dst_count) = match fs.dst_space {
                        MemSpace::Shared => {
                            let &(base, count, _) =
                                self.shared_map.get(&fs.dst_buf).with_context(|| {
                                    format!(
                                        "eval_block_ir(`{}`): FragStore `{}` unknown shared dst `{}`",
                                        self.kernel_name, fs.label, fs.dst_buf
                                    )
                                })?;
                            (base, count)
                        }
                        MemSpace::Global => (self.lookup_buf(&fs.dst_buf)?, 0),
                        other => bail!(
                            "eval_block_ir(`{}`): FragStore `{}` unsupported dst_space {:?}",
                            self.kernel_name,
                            fs.label,
                            other
                        ),
                    };
                    let row_limit = fs
                        .row_limit
                        .as_ref()
                        .map(|e| self.compile_expr(e))
                        .transpose()?;
                    let col_limit = fs
                        .col_limit
                        .as_ref()
                        .map(|e| self.compile_expr(e))
                        .transpose()?;
                    let (guard_cond, tail_fallback) = match &fs.guard {
                        None | Some(MmaTailGuard::StaticallyFull) => (None, Vec::new()),
                        Some(MmaTailGuard::UniformGuarded {
                            guard_cond,
                            tail_fallback,
                        }) => (
                            Some(self.compile_expr(guard_cond)?),
                            self.compile_block_stmts(tail_fallback)?,
                        ),
                    };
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
                        row_limit,
                        col_limit,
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
                BlockStmt::Pdl(_) | BlockStmt::Comment(_) => {}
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
            specialized_owned = crate::dsl::block_comptime::specialize_block_kernel(
                kernel,
                &std::collections::BTreeMap::new(),
            )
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

// ============================================================================
// Fast Execution Engine
// ============================================================================

#[derive(Clone, Copy)]
struct ThreadCoords {
    bid: [u32; 3],
    tid: [u32; 3],
    bdim: [u32; 3],
    gdim: [u32; 3],
    linear_tid: u32,
}

#[inline]
fn read_global_elem(
    kernel_name: &str,
    buf_name: &str,
    buf: &[u8],
    elem_ty: ScalarType,
    idx: usize,
    prec: EvalPrecision,
) -> anyhow::Result<Val> {
    let sz = elem_ty.byte_size();
    let off = idx.checked_mul(sz).with_context(|| {
        format!("eval_block_ir(`{kernel_name}`): index overflow on `{buf_name}`")
    })?;
    let end = off + sz;
    if end > buf.len() {
        bail!(
            "eval_block_ir(`{kernel_name}`): OOB global read on `{buf_name}` idx={idx} (byte {off}..{end}, len={})",
            buf.len()
        );
    }
    let val = match elem_ty {
        ScalarType::Bool => Val::Bool(buf[off] != 0),
        ScalarType::I8 => Val::I32(i32::from(buf[off].cast_signed())),
        ScalarType::U8 | ScalarType::Fp8E4m3 => Val::U32(u32::from(buf[off])),
        ScalarType::I16 => Val::I32(i32::from(i16::from_le_bytes([buf[off], buf[off + 1]]))),
        ScalarType::U16 | ScalarType::F16 | ScalarType::Bf16 => {
            Val::U32(u32::from(u16::from_le_bytes([buf[off], buf[off + 1]])))
        }
        ScalarType::I32 => Val::I32(i32::from_le_bytes([
            buf[off],
            buf[off + 1],
            buf[off + 2],
            buf[off + 3],
        ])),
        ScalarType::U32 => Val::U32(u32::from_le_bytes([
            buf[off],
            buf[off + 1],
            buf[off + 2],
            buf[off + 3],
        ])),
        ScalarType::I64 => Val::I64(i64::from_le_bytes(
            buf[off..end].try_into().expect("8-byte slice"),
        )),
        ScalarType::U64 => Val::U64(u64::from_le_bytes(
            buf[off..end].try_into().expect("8-byte slice"),
        )),
        ScalarType::F32 => {
            let f = f32::from_le_bytes([buf[off], buf[off + 1], buf[off + 2], buf[off + 3]]);
            match prec {
                EvalPrecision::F32 => Val::F32(f),
                EvalPrecision::F64 => Val::F64(f64::from(f)),
            }
        }
        ScalarType::F64 => Val::F64(f64::from_le_bytes(
            buf[off..end].try_into().expect("8-byte slice"),
        )),
    };
    Ok(val)
}

#[inline]
fn write_global_elem(
    kernel_name: &str,
    buf_name: &str,
    buf: &mut [u8],
    elem_ty: ScalarType,
    idx: usize,
    val: Val,
) -> anyhow::Result<()> {
    let sz = elem_ty.byte_size();
    let off = idx.checked_mul(sz).with_context(|| {
        format!("eval_block_ir(`{kernel_name}`): index overflow on `{buf_name}`")
    })?;
    let end = off + sz;
    if end > buf.len() {
        bail!(
            "eval_block_ir(`{kernel_name}`): OOB global write on `{buf_name}` idx={idx} (byte {off}..{end}, len={})",
            buf.len()
        );
    }
    match elem_ty {
        ScalarType::Bool => buf[off] = u8::from(val.as_bool()),
        ScalarType::I8 => buf[off] = (val.as_i32() as i8).cast_unsigned(),
        ScalarType::U8 => buf[off] = val.as_u32() as u8,
        ScalarType::Fp8E4m3 => {
            buf[off] = match val {
                Val::U32(b) => b as u8,
                other => f64_to_fp8_e4m3(other.as_f64()),
            };
        }
        ScalarType::I16 => buf[off..end].copy_from_slice(&(val.as_i32() as i16).to_le_bytes()),
        ScalarType::U16 => buf[off..end].copy_from_slice(&(val.as_u32() as u16).to_le_bytes()),
        ScalarType::F16 => {
            let bits = match val {
                Val::U32(b) => b as u16,
                other => f64_to_f16(other.as_f64()),
            };
            buf[off..end].copy_from_slice(&bits.to_le_bytes());
        }
        ScalarType::Bf16 => {
            let bits = match val {
                Val::U32(b) => b as u16,
                other => f64_to_bf16(other.as_f64()),
            };
            buf[off..end].copy_from_slice(&bits.to_le_bytes());
        }
        ScalarType::I32 => buf[off..end].copy_from_slice(&val.as_i32().to_le_bytes()),
        ScalarType::U32 => buf[off..end].copy_from_slice(&val.as_u32().to_le_bytes()),
        ScalarType::I64 => buf[off..end].copy_from_slice(&val.as_i64().to_le_bytes()),
        ScalarType::U64 => buf[off..end].copy_from_slice(&val.as_u64().to_le_bytes()),
        ScalarType::F32 => buf[off..end].copy_from_slice(&val.as_f32().to_le_bytes()),
        ScalarType::F64 => buf[off..end].copy_from_slice(&val.as_f64().to_le_bytes()),
    }
    Ok(())
}

#[inline]
fn eval_codec(op: CodecConvertOp, v: Val, prec: EvalPrecision) -> Val {
    match op {
        CodecConvertOp::Bf16ToF32 => {
            let f = match v {
                Val::U32(bits) => bf16_to_f64(bits as u16),
                other => other.as_f64(),
            };
            Val::float_val(f, prec)
        }
        CodecConvertOp::F32ToBf16 => Val::U32(u32::from(f64_to_bf16(v.as_f64()))),
        CodecConvertOp::F16ToF32 => {
            let f = match v {
                Val::U32(bits) => f16_to_f64(bits as u16),
                other => other.as_f64(),
            };
            Val::float_val(f, prec)
        }
        CodecConvertOp::F32ToF16 => Val::U32(u32::from(f64_to_f16(v.as_f64()))),
        CodecConvertOp::E4m3ToF32 => Val::float_val(fp8_e4m3_to_f64(v.as_u32() as u8), prec),
        CodecConvertOp::F32ToE4m3 => Val::U32(u32::from(f64_to_fp8_e4m3(v.as_f64()))),
        CodecConvertOp::E2m1NibbleToF32 => {
            Val::float_val(fp4_e2m1_to_f64((v.as_u32() & 0xF) as u8), prec)
        }
        CodecConvertOp::F32ToE2m1Nibble => Val::U32(u32::from(f64_to_fp4_e2m1(v.as_f64()))),
        CodecConvertOp::Ue8m0ToF32 => Val::float_val(ue8m0_to_f64(v.as_u32() as u8), prec),
        CodecConvertOp::F32BitsToU32 => Val::U32(v.as_f32().to_bits()),
        CodecConvertOp::U32BitsToF32 => Val::float_val(f64::from(f32::from_bits(v.as_u32())), prec),
        CodecConvertOp::F32ToOrderedU32 => {
            let u = v.as_f32().to_bits();
            let mask = if (u & 0x8000_0000) != 0 {
                0xFFFF_FFFF
            } else {
                0x8000_0000
            };
            Val::U32(u ^ mask)
        }
    }
}

#[inline]
fn eval_atomic_rmw_val(
    op: AtomicOp,
    old: Val,
    delta: Val,
    elem_ty: ScalarType,
    prec: EvalPrecision,
) -> Val {
    match op {
        AtomicOp::Add => match elem_ty {
            ScalarType::U32 => Val::U32(old.as_u32().wrapping_add(delta.as_u32())),
            ScalarType::I32 => Val::I32(old.as_i32().wrapping_add(delta.as_i32())),
            ScalarType::F32 => match prec {
                EvalPrecision::F32 => Val::F32(old.as_f32() + delta.as_f32()),
                EvalPrecision::F64 => Val::F64(old.as_f64() + delta.as_f64()),
            },
            other => eval_binary(BlockBinaryOp::Add, old, delta, prec).coerce_to(other, prec),
        },
    }
}

#[inline]
fn eval_unary(op: BlockUnaryOp, v: Val, prec: EvalPrecision) -> Val {
    match op {
        BlockUnaryOp::Neg => match v {
            Val::F32(x) => Val::F32(-x),
            Val::F64(x) => Val::F64(-x),
            Val::I32(x) => Val::I32(x.wrapping_neg()),
            Val::I64(x) => Val::I64(x.wrapping_neg()),
            Val::U32(x) => Val::U32(x.wrapping_neg()),
            Val::U64(x) => Val::U64(x.wrapping_neg()),
            Val::Bool(b) => Val::Bool(!b),
        },
        BlockUnaryOp::Not => Val::Bool(!v.as_bool()),
        BlockUnaryOp::Abs => match prec {
            EvalPrecision::F32 => Val::F32(v.as_f32().abs()),
            EvalPrecision::F64 => Val::F64(v.as_f64().abs()),
        },
        BlockUnaryOp::Sqrt => match prec {
            EvalPrecision::F32 => Val::F32(v.as_f32().sqrt()),
            EvalPrecision::F64 => Val::F64(v.as_f64().sqrt()),
        },
        BlockUnaryOp::Rsqrt => match prec {
            EvalPrecision::F32 => Val::F32(1.0_f32 / v.as_f32().sqrt()),
            EvalPrecision::F64 => Val::F64(1.0_f64 / v.as_f64().sqrt()),
        },
        BlockUnaryOp::Exp => match prec {
            EvalPrecision::F32 => Val::F32(v.as_f32().exp()),
            EvalPrecision::F64 => Val::F64(v.as_f64().exp()),
        },
        BlockUnaryOp::FastExp2 => match prec {
            EvalPrecision::F32 => Val::F32(v.as_f32().exp2()),
            EvalPrecision::F64 => Val::F64(v.as_f64().exp2()),
        },
        BlockUnaryOp::Log => match prec {
            EvalPrecision::F32 => Val::F32(v.as_f32().ln()),
            EvalPrecision::F64 => Val::F64(v.as_f64().ln()),
        },
        BlockUnaryOp::Tanh => match prec {
            EvalPrecision::F32 => Val::F32(v.as_f32().tanh()),
            EvalPrecision::F64 => Val::F64(v.as_f64().tanh()),
        },
        BlockUnaryOp::Sigmoid => match prec {
            EvalPrecision::F32 => {
                let x = v.as_f32();
                Val::F32(1.0_f32 / (1.0_f32 + (-x).exp()))
            }
            EvalPrecision::F64 => {
                let x = v.as_f64();
                Val::F64(1.0_f64 / (1.0_f64 + (-x).exp()))
            }
        },
        BlockUnaryOp::Silu => match prec {
            EvalPrecision::F32 => {
                let x = v.as_f32();
                Val::F32(x / (1.0_f32 + (-x).exp()))
            }
            EvalPrecision::F64 => {
                let x = v.as_f64();
                Val::F64(x / (1.0_f64 + (-x).exp()))
            }
        },
        BlockUnaryOp::Floor => match prec {
            EvalPrecision::F32 => Val::F32(v.as_f32().floor()),
            EvalPrecision::F64 => Val::F64(v.as_f64().floor()),
        },
        BlockUnaryOp::Ceil => match prec {
            EvalPrecision::F32 => Val::F32(v.as_f32().ceil()),
            EvalPrecision::F64 => Val::F64(v.as_f64().ceil()),
        },
        BlockUnaryOp::RoundEven => match prec {
            EvalPrecision::F32 => Val::F32(v.as_f32().round_ties_even()),
            EvalPrecision::F64 => Val::F64(v.as_f64().round_ties_even()),
        },
        BlockUnaryOp::Sin => match prec {
            EvalPrecision::F32 => Val::F32(v.as_f32().sin()),
            EvalPrecision::F64 => Val::F64(v.as_f64().sin()),
        },
        BlockUnaryOp::Cos => match prec {
            EvalPrecision::F32 => Val::F32(v.as_f32().cos()),
            EvalPrecision::F64 => Val::F64(v.as_f64().cos()),
        },
    }
}

#[expect(
    clippy::too_many_lines,
    clippy::float_cmp,
    reason = "Handles exact typed binary ops across F32/F64/U32/U64/I32/I64/Bool, including exact IEEE float equality for tie-breaking."
)]
#[inline]
fn eval_binary(op: BlockBinaryOp, lhs: Val, rhs: Val, prec: EvalPrecision) -> Val {
    match op {
        BlockBinaryOp::And => return Val::Bool(lhs.as_bool() && rhs.as_bool()),
        BlockBinaryOp::Or => return Val::Bool(lhs.as_bool() || rhs.as_bool()),
        BlockBinaryOp::Pow => {
            return match prec {
                EvalPrecision::F32 => Val::F32(lhs.as_f32().powf(rhs.as_f32())),
                EvalPrecision::F64 => Val::F64(lhs.as_f64().powf(rhs.as_f64())),
            };
        }
        _ => {}
    }

    if lhs.is_float() || rhs.is_float() {
        return match prec {
            EvalPrecision::F32 => {
                let a = lhs.as_f32();
                let b = rhs.as_f32();
                match op {
                    BlockBinaryOp::Add => Val::F32(a + b),
                    BlockBinaryOp::Sub => Val::F32(a - b),
                    BlockBinaryOp::Mul => Val::F32(a * b),
                    BlockBinaryOp::Div => Val::F32(a / b),
                    BlockBinaryOp::Rem => Val::F32(a % b),
                    BlockBinaryOp::Min => Val::F32(a.min(b)),
                    BlockBinaryOp::Max => Val::F32(a.max(b)),
                    BlockBinaryOp::Eq => Val::Bool(a == b),
                    BlockBinaryOp::Ne => Val::Bool(a != b),
                    BlockBinaryOp::Lt => Val::Bool(a < b),
                    BlockBinaryOp::Le => Val::Bool(a <= b),
                    BlockBinaryOp::Gt => Val::Bool(a > b),
                    BlockBinaryOp::Ge => Val::Bool(a >= b),
                    _ => Val::F32(0.0),
                }
            }
            EvalPrecision::F64 => {
                let a = lhs.as_f64();
                let b = rhs.as_f64();
                match op {
                    BlockBinaryOp::Add => Val::F64(a + b),
                    BlockBinaryOp::Sub => Val::F64(a - b),
                    BlockBinaryOp::Mul => Val::F64(a * b),
                    BlockBinaryOp::Div => Val::F64(a / b),
                    BlockBinaryOp::Rem => Val::F64(a % b),
                    BlockBinaryOp::Min => Val::F64(a.min(b)),
                    BlockBinaryOp::Max => Val::F64(a.max(b)),
                    BlockBinaryOp::Eq => Val::Bool(a == b),
                    BlockBinaryOp::Ne => Val::Bool(a != b),
                    BlockBinaryOp::Lt => Val::Bool(a < b),
                    BlockBinaryOp::Le => Val::Bool(a <= b),
                    BlockBinaryOp::Gt => Val::Bool(a > b),
                    BlockBinaryOp::Ge => Val::Bool(a >= b),
                    _ => Val::F64(0.0),
                }
            }
        };
    }

    match (lhs, rhs) {
        (Val::U64(_), _) | (_, Val::U64(_)) => {
            let a = lhs.as_u64();
            let b = rhs.as_u64();
            match op {
                BlockBinaryOp::Add => Val::U64(a.wrapping_add(b)),
                BlockBinaryOp::Sub => Val::U64(a.wrapping_sub(b)),
                BlockBinaryOp::Mul => Val::U64(a.wrapping_mul(b)),
                BlockBinaryOp::Div => Val::U64(a.checked_div(b).unwrap_or(0)),
                BlockBinaryOp::Rem => Val::U64(a.checked_rem(b).unwrap_or(0)),
                BlockBinaryOp::BitAnd => Val::U64(a & b),
                BlockBinaryOp::BitOr => Val::U64(a | b),
                BlockBinaryOp::BitXor => Val::U64(a ^ b),
                BlockBinaryOp::Shl => Val::U64(a.wrapping_shl(b as u32)),
                BlockBinaryOp::Shr => Val::U64(a.wrapping_shr(b as u32)),
                BlockBinaryOp::Min => Val::U64(a.min(b)),
                BlockBinaryOp::Max => Val::U64(a.max(b)),
                BlockBinaryOp::Eq => Val::Bool(a == b),
                BlockBinaryOp::Ne => Val::Bool(a != b),
                BlockBinaryOp::Lt => Val::Bool(a < b),
                BlockBinaryOp::Le => Val::Bool(a <= b),
                BlockBinaryOp::Gt => Val::Bool(a > b),
                BlockBinaryOp::Ge => Val::Bool(a >= b),
                _ => Val::U64(0),
            }
        }
        (Val::I64(_), _) | (_, Val::I64(_)) => {
            let a = lhs.as_i64();
            let b = rhs.as_i64();
            match op {
                BlockBinaryOp::Add => Val::I64(a.wrapping_add(b)),
                BlockBinaryOp::Sub => Val::I64(a.wrapping_sub(b)),
                BlockBinaryOp::Mul => Val::I64(a.wrapping_mul(b)),
                BlockBinaryOp::Div => Val::I64(if b == 0 { 0 } else { a.wrapping_div(b) }),
                BlockBinaryOp::Rem => Val::I64(if b == 0 { 0 } else { a.wrapping_rem(b) }),
                BlockBinaryOp::BitAnd => Val::I64(a & b),
                BlockBinaryOp::BitOr => Val::I64(a | b),
                BlockBinaryOp::BitXor => Val::I64(a ^ b),
                BlockBinaryOp::Shl => Val::I64(a.wrapping_shl(b.cast_unsigned() as u32)),
                BlockBinaryOp::Shr => Val::I64(a.wrapping_shr(b.cast_unsigned() as u32)),
                BlockBinaryOp::Min => Val::I64(a.min(b)),
                BlockBinaryOp::Max => Val::I64(a.max(b)),
                BlockBinaryOp::Eq => Val::Bool(a == b),
                BlockBinaryOp::Ne => Val::Bool(a != b),
                BlockBinaryOp::Lt => Val::Bool(a < b),
                BlockBinaryOp::Le => Val::Bool(a <= b),
                BlockBinaryOp::Gt => Val::Bool(a > b),
                BlockBinaryOp::Ge => Val::Bool(a >= b),
                _ => Val::I64(0),
            }
        }
        (Val::I32(a), Val::I32(b)) => match op {
            BlockBinaryOp::Add => Val::I32(a.wrapping_add(b)),
            BlockBinaryOp::Sub => Val::I32(a.wrapping_sub(b)),
            BlockBinaryOp::Mul => Val::I32(a.wrapping_mul(b)),
            BlockBinaryOp::Div => Val::I32(if b == 0 { 0 } else { a.wrapping_div(b) }),
            BlockBinaryOp::Rem => Val::I32(if b == 0 { 0 } else { a.wrapping_rem(b) }),
            BlockBinaryOp::BitAnd => Val::I32(a & b),
            BlockBinaryOp::BitOr => Val::I32(a | b),
            BlockBinaryOp::BitXor => Val::I32(a ^ b),
            BlockBinaryOp::Shl => Val::I32(a.wrapping_shl(b.cast_unsigned())),
            BlockBinaryOp::Shr => Val::I32(a.wrapping_shr(b.cast_unsigned())),
            BlockBinaryOp::Min => Val::I32(a.min(b)),
            BlockBinaryOp::Max => Val::I32(a.max(b)),
            BlockBinaryOp::Eq => Val::Bool(a == b),
            BlockBinaryOp::Ne => Val::Bool(a != b),
            BlockBinaryOp::Lt => Val::Bool(a < b),
            BlockBinaryOp::Le => Val::Bool(a <= b),
            BlockBinaryOp::Gt => Val::Bool(a > b),
            BlockBinaryOp::Ge => Val::Bool(a >= b),
            _ => Val::I32(0),
        },
        _ => {
            let a = lhs.as_u32();
            let b = rhs.as_u32();
            match op {
                BlockBinaryOp::Add => Val::U32(a.wrapping_add(b)),
                BlockBinaryOp::Sub => Val::U32(a.wrapping_sub(b)),
                BlockBinaryOp::Mul => Val::U32(a.wrapping_mul(b)),
                BlockBinaryOp::Div => Val::U32(a.checked_div(b).unwrap_or(0)),
                BlockBinaryOp::Rem => Val::U32(a.checked_rem(b).unwrap_or(0)),
                BlockBinaryOp::BitAnd => Val::U32(a & b),
                BlockBinaryOp::BitOr => Val::U32(a | b),
                BlockBinaryOp::BitXor => Val::U32(a ^ b),
                BlockBinaryOp::Shl => Val::U32(a.wrapping_shl(b)),
                BlockBinaryOp::Shr => Val::U32(a.wrapping_shr(b)),
                BlockBinaryOp::Min => Val::U32(a.min(b)),
                BlockBinaryOp::Max => Val::U32(a.max(b)),
                BlockBinaryOp::Eq => Val::Bool(a == b),
                BlockBinaryOp::Ne => Val::Bool(a != b),
                BlockBinaryOp::Lt => Val::Bool(a < b),
                BlockBinaryOp::Le => Val::Bool(a <= b),
                BlockBinaryOp::Gt => Val::Bool(a > b),
                BlockBinaryOp::Ge => Val::Bool(a >= b),
                _ => Val::U32(0),
            }
        }
    }
}

struct LaneCtx<'a, 'b> {
    kernel: &'a CompiledBlockKernel,
    bufs: &'a mut [&'b mut [u8]],
    shared: &'a mut [Val],
    frags: &'a mut [Val],
    prec: EvalPrecision,
}

impl LaneCtx<'_, '_> {
    #[expect(
        clippy::too_many_lines,
        reason = "Evaluates all CExpr variants directly on dense register slices."
    )]
    #[inline]
    fn eval_expr(
        &self,
        expr: &CExpr,
        regs: &[Val],
        vec_regs: &[[Val; 8]],
        local: &[Val],
        tc: ThreadCoords,
    ) -> anyhow::Result<Val> {
        match expr {
            CExpr::IntLit(v, ScalarType::I64) => Ok(Val::I64(*v)),
            CExpr::IntLit(v, _) => Ok(Val::I32(*v as i32)),
            CExpr::UIntLit(v, ScalarType::U64) => Ok(Val::U64(*v)),
            CExpr::UIntLit(v, _) => Ok(Val::U32(*v as u32)),
            CExpr::FloatLit(v, ScalarType::F64) => Ok(Val::F64(*v)),
            CExpr::FloatLit(v, ScalarType::F16) => Ok(Val::U32(u32::from(f64_to_f16(*v)))),
            CExpr::FloatLit(v, ScalarType::Bf16) => Ok(Val::U32(u32::from(f64_to_bf16(*v)))),
            CExpr::FloatLit(v, _) => Ok(Val::float_val(*v, self.prec)),
            CExpr::BoolLit(b) => Ok(Val::Bool(*b)),
            CExpr::Var(slot) => Ok(regs[*slot]),
            CExpr::Builtin(b) => Ok(match b {
                BlockBuiltin::BlockIdxX => Val::U32(tc.bid[0]),
                BlockBuiltin::BlockIdxY => Val::U32(tc.bid[1]),
                BlockBuiltin::BlockIdxZ => Val::U32(tc.bid[2]),
                BlockBuiltin::ThreadIdxX => Val::U32(tc.tid[0]),
                BlockBuiltin::ThreadIdxY => Val::U32(tc.tid[1]),
                BlockBuiltin::ThreadIdxZ => Val::U32(tc.tid[2]),
                BlockBuiltin::BlockDimX => Val::U32(tc.bdim[0]),
                BlockBuiltin::GridDimX => Val::U32(tc.gdim[0]),
                BlockBuiltin::GridDimY => Val::U32(tc.gdim[1]),
                BlockBuiltin::WarpId => Val::U32(tc.linear_tid >> 5),
                BlockBuiltin::LaneId => Val::U32(tc.linear_tid & 31),
            }),
            CExpr::Cast { expr, to } => {
                let v = self.eval_expr(expr, regs, vec_regs, local, tc)?;
                Ok(v.coerce_to(*to, self.prec))
            }
            CExpr::CodecConvert { op, expr } => {
                let v = self.eval_expr(expr, regs, vec_regs, local, tc)?;
                Ok(eval_codec(*op, v, self.prec))
            }
            CExpr::Unary { op, expr } => {
                let v = self.eval_expr(expr, regs, vec_regs, local, tc)?;
                Ok(eval_unary(*op, v, self.prec))
            }
            CExpr::Binary { op, lhs, rhs } => {
                // Short-circuit logical && and || (important for guarded memory loads!).
                if *op == BlockBinaryOp::And {
                    let l = self.eval_expr(lhs, regs, vec_regs, local, tc)?.as_bool();
                    if !l {
                        return Ok(Val::Bool(false));
                    }
                    let r = self.eval_expr(rhs, regs, vec_regs, local, tc)?.as_bool();
                    return Ok(Val::Bool(r));
                }
                if *op == BlockBinaryOp::Or {
                    let l = self.eval_expr(lhs, regs, vec_regs, local, tc)?.as_bool();
                    if l {
                        return Ok(Val::Bool(true));
                    }
                    let r = self.eval_expr(rhs, regs, vec_regs, local, tc)?.as_bool();
                    return Ok(Val::Bool(r));
                }
                let l = self.eval_expr(lhs, regs, vec_regs, local, tc)?;
                let r = self.eval_expr(rhs, regs, vec_regs, local, tc)?;
                Ok(eval_binary(*op, l, r, self.prec))
            }
            CExpr::Fma { a, b, c } => {
                let va = self.eval_expr(a, regs, vec_regs, local, tc)?;
                let vb = self.eval_expr(b, regs, vec_regs, local, tc)?;
                let vc = self.eval_expr(c, regs, vec_regs, local, tc)?;
                Ok(match self.prec {
                    EvalPrecision::F32 => Val::F32(va.as_f32().mul_add(vb.as_f32(), vc.as_f32())),
                    EvalPrecision::F64 => Val::F64(va.as_f64().mul_add(vb.as_f64(), vc.as_f64())),
                })
            }
            CExpr::Dot4I8 { a, b, acc } => {
                let au = self.eval_expr(a, regs, vec_regs, local, tc)?.as_u32();
                let bu = self.eval_expr(b, regs, vec_regs, local, tc)?.as_u32();
                let mut sum = self.eval_expr(acc, regs, vec_regs, local, tc)?.as_i32();
                for sh in [0u32, 8, 16, 24] {
                    let ab = i32::from((((au >> sh) & 0xFF) as u8).cast_signed());
                    let bb = i32::from((((bu >> sh) & 0xFF) as u8).cast_signed());
                    sum = sum.wrapping_add(ab * bb);
                }
                Ok(Val::I32(sum))
            }
            CExpr::Select {
                cond,
                then_val,
                else_val,
            } => {
                if self.eval_expr(cond, regs, vec_regs, local, tc)?.as_bool() {
                    self.eval_expr(then_val, regs, vec_regs, local, tc)
                } else {
                    self.eval_expr(else_val, regs, vec_regs, local, tc)
                }
            }
            CExpr::LoadGlobal {
                buf_id,
                elem_ty,
                index,
            } => {
                let idx = self.eval_expr(index, regs, vec_regs, local, tc)?.as_usize();
                read_global_elem(
                    &self.kernel.name,
                    &self.kernel.buffer_names[*buf_id],
                    self.bufs[*buf_id],
                    *elem_ty,
                    idx,
                    self.prec,
                )
            }
            CExpr::LoadShared { base, count, index } => {
                let idx = self.eval_expr(index, regs, vec_regs, local, tc)?.as_usize();
                ensure!(
                    idx < *count,
                    "eval_block_ir(`{}`): OOB shared read idx={idx} count={count}",
                    self.kernel.name
                );
                Ok(self.shared[*base + idx])
            }
            CExpr::LoadLocal { base, len, index } => {
                let idx = self.eval_expr(index, regs, vec_regs, local, tc)?.as_usize();
                ensure!(
                    idx < *len,
                    "eval_block_ir(`{}`): OOB local read idx={idx} len={len}",
                    self.kernel.name
                );
                Ok(local[*base + idx])
            }
            CExpr::VecExtract { vec_slot, lane } => Ok(vec_regs[*vec_slot][usize::from(*lane)]),
            CExpr::QuantRead(q) => {
                let bi = self
                    .eval_expr(&q.block_index, regs, vec_regs, local, tc)?
                    .as_u64();
                let nb = self
                    .eval_expr(&q.n_blocks, regs, vec_regs, local, tc)?
                    .as_u64();
                if q.predicated && bi >= nb {
                    return Ok(Val::float_val(0.0, self.prec));
                }
                let dbase = self
                    .eval_expr(&q.data_base, regs, vec_regs, local, tc)?
                    .as_u64();
                let sbase = self
                    .eval_expr(&q.scale_base, regs, vec_regs, local, tc)?
                    .as_u64();
                let eib = self
                    .eval_expr(&q.elem_in_block, regs, vec_regs, local, tc)?
                    .as_u64();
                let byte_idx = (dbase + bi * 8 + (eib >> 1)) as usize;
                let shift = ((eib & 1) << 2) as u32;
                let packed = read_global_elem(
                    &self.kernel.name,
                    &self.kernel.buffer_names[q.data_buf],
                    self.bufs[q.data_buf],
                    ScalarType::U8,
                    byte_idx,
                    self.prec,
                )?
                .as_u32();
                let nib = ((packed >> shift) & 0xF) as u8;
                let sc_byte = read_global_elem(
                    &self.kernel.name,
                    &self.kernel.buffer_names[q.scale_buf],
                    self.bufs[q.scale_buf],
                    ScalarType::U8,
                    (sbase + bi) as usize,
                    self.prec,
                )?
                .as_u32() as u8;
                let sc = fp8_e4m3_to_f64(sc_byte);
                let full_sc = match &q.outer_scale {
                    Some(os) => {
                        let o = self.eval_expr(os, regs, vec_regs, local, tc)?.as_f64();
                        match self.prec {
                            EvalPrecision::F32 => f64::from((sc as f32) * (o as f32)),
                            EvalPrecision::F64 => sc * o,
                        }
                    }
                    None => sc,
                };
                let e2m1 = fp4_e2m1_to_f64(nib);
                Ok(match self.prec {
                    EvalPrecision::F32 => Val::F32((e2m1 as f32) * (full_sc as f32)),
                    EvalPrecision::F64 => Val::F64(e2m1 * full_sc),
                })
            }
            CExpr::WarpShuffleXor { .. } | CExpr::WarpReduce { .. } => bail!(
                "eval_block_ir(`{}`): warp collective cannot be evaluated in single-lane context",
                self.kernel.name
            ),
        }
    }

    fn eval_vec_load(
        &self,
        vl: &CVecLoad,
        regs: &[Val],
        vec_regs: &[[Val; 8]],
        local: &[Val],
        tc: ThreadCoords,
    ) -> anyhow::Result<[Val; 8]> {
        let base_idx = self
            .eval_expr(&vl.index, regs, vec_regs, local, tc)?
            .as_usize();
        let mut out = [Val::default(); 8];
        for lane in 0..usize::from(vl.lanes) {
            out[lane] = match vl.space {
                MemSpace::Global | MemSpace::Constant => read_global_elem(
                    &self.kernel.name,
                    &self.kernel.buffer_names[vl.slot],
                    self.bufs[vl.slot],
                    vl.elem_ty,
                    base_idx + lane,
                    self.prec,
                )?,
                MemSpace::Shared => self.shared[vl.slot + base_idx + lane],
                MemSpace::Register => local[vl.slot + base_idx + lane],
            };
        }
        Ok(out)
    }

    #[expect(
        clippy::too_many_lines,
        reason = "Evaluates all CLaneStmt variants directly on dense register slices."
    )]
    fn exec_lane_stmts(
        &mut self,
        stmts: &[CLaneStmt],
        regs: &mut [Val],
        vec_regs: &mut [[Val; 8]],
        local: &mut [Val],
        tc: ThreadCoords,
    ) -> anyhow::Result<()> {
        for stmt in stmts {
            match stmt {
                CLaneStmt::LetScalar { slot, ty, expr } | CLaneStmt::Assign { slot, ty, expr } => {
                    let v = self.eval_expr(expr, regs, vec_regs, local, tc)?;
                    regs[*slot] = v.coerce_to(*ty, self.prec);
                }
                CLaneStmt::LetVec { vec_slot, load } => {
                    vec_regs[*vec_slot] = self.eval_vec_load(load, regs, vec_regs, local, tc)?;
                }
                CLaneStmt::StoreGlobal {
                    buf_id,
                    elem_ty,
                    index,
                    value,
                } => {
                    let idx = self.eval_expr(index, regs, vec_regs, local, tc)?.as_usize();
                    let val = self.eval_expr(value, regs, vec_regs, local, tc)?;
                    write_global_elem(
                        &self.kernel.name,
                        &self.kernel.buffer_names[*buf_id],
                        self.bufs[*buf_id],
                        *elem_ty,
                        idx,
                        val,
                    )?;
                }
                CLaneStmt::StoreShared {
                    base,
                    count,
                    elem_ty,
                    index,
                    value,
                } => {
                    let idx = self.eval_expr(index, regs, vec_regs, local, tc)?.as_usize();
                    ensure!(
                        idx < *count,
                        "eval_block_ir(`{}`): OOB shared write idx={idx} count={count}",
                        self.kernel.name
                    );
                    let val = self
                        .eval_expr(value, regs, vec_regs, local, tc)?
                        .coerce_to(*elem_ty, self.prec);
                    self.shared[*base + idx] = val;
                }
                CLaneStmt::StoreLocal {
                    base,
                    len,
                    elem_ty,
                    index,
                    value,
                } => {
                    let idx = self.eval_expr(index, regs, vec_regs, local, tc)?.as_usize();
                    ensure!(
                        idx < *len,
                        "eval_block_ir(`{}`): OOB local write idx={idx} len={len}",
                        self.kernel.name
                    );
                    let val = self
                        .eval_expr(value, regs, vec_regs, local, tc)?
                        .coerce_to(*elem_ty, self.prec);
                    local[*base + idx] = val;
                }
                CLaneStmt::AtomicRmwGlobal {
                    dst,
                    buf_id,
                    elem_ty,
                    index,
                    value,
                    op,
                } => {
                    let idx = self.eval_expr(index, regs, vec_regs, local, tc)?.as_usize();
                    let delta = self.eval_expr(value, regs, vec_regs, local, tc)?;
                    let old = read_global_elem(
                        &self.kernel.name,
                        &self.kernel.buffer_names[*buf_id],
                        self.bufs[*buf_id],
                        *elem_ty,
                        idx,
                        self.prec,
                    )?;
                    let updated = eval_atomic_rmw_val(*op, old, delta, *elem_ty, self.prec);
                    write_global_elem(
                        &self.kernel.name,
                        &self.kernel.buffer_names[*buf_id],
                        self.bufs[*buf_id],
                        *elem_ty,
                        idx,
                        updated,
                    )?;
                    if let Some((slot, ty)) = dst {
                        regs[*slot] = old.coerce_to(*ty, self.prec);
                    }
                }
                CLaneStmt::AtomicRmwShared {
                    dst,
                    base,
                    count,
                    elem_ty,
                    index,
                    value,
                    op,
                } => {
                    let idx = self.eval_expr(index, regs, vec_regs, local, tc)?.as_usize();
                    ensure!(
                        idx < *count,
                        "eval_block_ir(`{}`): OOB shared atomic idx={idx} count={count}",
                        self.kernel.name
                    );
                    let delta = self.eval_expr(value, regs, vec_regs, local, tc)?;
                    let old = self.shared[*base + idx];
                    self.shared[*base + idx] =
                        eval_atomic_rmw_val(*op, old, delta, *elem_ty, self.prec);
                    if let Some((slot, ty)) = dst {
                        regs[*slot] = old.coerce_to(*ty, self.prec);
                    }
                }
                CLaneStmt::If {
                    cond,
                    then_body,
                    else_body,
                } => {
                    if self.eval_expr(cond, regs, vec_regs, local, tc)?.as_bool() {
                        self.exec_lane_stmts(then_body, regs, vec_regs, local, tc)?;
                    } else if !else_body.is_empty() {
                        self.exec_lane_stmts(else_body, regs, vec_regs, local, tc)?;
                    }
                }
                CLaneStmt::For {
                    slot,
                    ty,
                    start,
                    end,
                    step,
                    body,
                } => {
                    let mut cur = self
                        .eval_expr(start, regs, vec_regs, local, tc)?
                        .coerce_to(*ty, self.prec);
                    let end_v = self
                        .eval_expr(end, regs, vec_regs, local, tc)?
                        .coerce_to(*ty, self.prec);
                    match step {
                        CForStep::Add(step_expr) => {
                            let step_v = self
                                .eval_expr(step_expr, regs, vec_regs, local, tc)?
                                .coerce_to(*ty, self.prec);
                            while eval_binary(BlockBinaryOp::Lt, cur, end_v, self.prec).as_bool() {
                                regs[*slot] = cur;
                                self.exec_lane_stmts(body, regs, vec_regs, local, tc)?;
                                cur = eval_binary(BlockBinaryOp::Add, cur, step_v, self.prec)
                                    .coerce_to(*ty, self.prec);
                            }
                        }
                        CForStep::Shr(shift) => {
                            let sh = Val::U32(*shift);
                            while eval_binary(BlockBinaryOp::Gt, cur, end_v, self.prec).as_bool() {
                                regs[*slot] = cur;
                                self.exec_lane_stmts(body, regs, vec_regs, local, tc)?;
                                cur = eval_binary(BlockBinaryOp::Shr, cur, sh, self.prec)
                                    .coerce_to(*ty, self.prec);
                            }
                        }
                    }
                }
            }
        }
        Ok(())
    }
}

/// Executes CTA-uniform block statements in lockstep across `n_threads`.
/// Returns `Ok(true)` if CTA exited via `UniformEarlyReturn`.
#[expect(
    clippy::too_many_lines,
    reason = "Lockstep CTA block-statement interpreter across all BlockStmt variants."
)]
fn exec_cta_stmts(
    ctx: &mut LaneCtx<'_, '_>,
    stmts: &[CBlockStmt],
    regs_all: &mut [Val],
    vec_all: &mut [[Val; 8]],
    local_all: &mut [Val],
    coords: &[ThreadCoords],
) -> anyhow::Result<bool> {
    let n_threads = coords.len();
    let nv = ctx.kernel.num_vars;
    let nvv = ctx.kernel.num_vec_vars;
    let nl = ctx.kernel.local_mem_len;

    for stmt in stmts {
        match stmt {
            CBlockStmt::LetScalar {
                slot,
                ty,
                expr,
                has_warp_op,
            }
            | CBlockStmt::Assign {
                slot,
                ty,
                expr,
                has_warp_op,
            } => {
                if *has_warp_op {
                    exec_warp_expr_assign(
                        ctx, *slot, *ty, expr, regs_all, vec_all, local_all, coords,
                    )?;
                } else {
                    for (t, &tc) in coords.iter().enumerate() {
                        let r = &mut regs_all[t * nv..(t + 1) * nv];
                        let vr = &vec_all[t * nvv..(t + 1) * nvv];
                        let lc = &local_all[t * nl..(t + 1) * nl];
                        let v = ctx.eval_expr(expr, r, vr, lc, tc)?;
                        r[*slot] = v.coerce_to(*ty, ctx.prec);
                    }
                }
            }
            CBlockStmt::LetVec { vec_slot, load } => {
                for (t, &tc) in coords.iter().enumerate() {
                    let r = &regs_all[t * nv..(t + 1) * nv];
                    let vr = &mut vec_all[t * nvv..(t + 1) * nvv];
                    let lc = &local_all[t * nl..(t + 1) * nl];
                    vr[*vec_slot] = ctx.eval_vec_load(load, r, vr, lc, tc)?;
                }
            }
            CBlockStmt::StoreGlobal {
                buf_id,
                elem_ty,
                index,
                value,
            } => {
                for (t, &tc) in coords.iter().enumerate() {
                    let r = &regs_all[t * nv..(t + 1) * nv];
                    let vr = &vec_all[t * nvv..(t + 1) * nvv];
                    let lc = &local_all[t * nl..(t + 1) * nl];
                    let idx = ctx.eval_expr(index, r, vr, lc, tc)?.as_usize();
                    let val = ctx.eval_expr(value, r, vr, lc, tc)?;
                    write_global_elem(
                        &ctx.kernel.name,
                        &ctx.kernel.buffer_names[*buf_id],
                        ctx.bufs[*buf_id],
                        *elem_ty,
                        idx,
                        val,
                    )?;
                }
            }
            CBlockStmt::StoreShared {
                base,
                count,
                elem_ty,
                index,
                value,
            } => {
                for (t, &tc) in coords.iter().enumerate() {
                    let r = &regs_all[t * nv..(t + 1) * nv];
                    let vr = &vec_all[t * nvv..(t + 1) * nvv];
                    let lc = &local_all[t * nl..(t + 1) * nl];
                    let idx = ctx.eval_expr(index, r, vr, lc, tc)?.as_usize();
                    ensure!(
                        idx < *count,
                        "eval_block_ir(`{}`): OOB shared write idx={idx} count={count}",
                        ctx.kernel.name
                    );
                    let val = ctx
                        .eval_expr(value, r, vr, lc, tc)?
                        .coerce_to(*elem_ty, ctx.prec);
                    ctx.shared[*base + idx] = val;
                }
            }
            CBlockStmt::StoreLocal {
                base,
                len,
                elem_ty,
                index,
                value,
            } => {
                for (t, &tc) in coords.iter().enumerate() {
                    let r = &regs_all[t * nv..(t + 1) * nv];
                    let vr = &vec_all[t * nvv..(t + 1) * nvv];
                    let lc = &mut local_all[t * nl..(t + 1) * nl];
                    let idx = ctx.eval_expr(index, r, vr, lc, tc)?.as_usize();
                    ensure!(
                        idx < *len,
                        "eval_block_ir(`{}`): OOB local write idx={idx} len={len}",
                        ctx.kernel.name
                    );
                    let val = ctx
                        .eval_expr(value, r, vr, lc, tc)?
                        .coerce_to(*elem_ty, ctx.prec);
                    lc[*base + idx] = val;
                }
            }
            CBlockStmt::AtomicRmwGlobal {
                dst,
                buf_id,
                elem_ty,
                index,
                value,
                op,
            } => {
                for (t, &tc) in coords.iter().enumerate() {
                    let r = &mut regs_all[t * nv..(t + 1) * nv];
                    let vr = &vec_all[t * nvv..(t + 1) * nvv];
                    let lc = &local_all[t * nl..(t + 1) * nl];
                    let idx = ctx.eval_expr(index, r, vr, lc, tc)?.as_usize();
                    let delta = ctx.eval_expr(value, r, vr, lc, tc)?;
                    let old = read_global_elem(
                        &ctx.kernel.name,
                        &ctx.kernel.buffer_names[*buf_id],
                        ctx.bufs[*buf_id],
                        *elem_ty,
                        idx,
                        ctx.prec,
                    )?;
                    let updated = eval_atomic_rmw_val(*op, old, delta, *elem_ty, ctx.prec);
                    write_global_elem(
                        &ctx.kernel.name,
                        &ctx.kernel.buffer_names[*buf_id],
                        ctx.bufs[*buf_id],
                        *elem_ty,
                        idx,
                        updated,
                    )?;
                    if let Some((slot, ty)) = dst {
                        r[*slot] = old.coerce_to(*ty, ctx.prec);
                    }
                }
            }
            CBlockStmt::AtomicRmwShared {
                dst,
                base,
                count,
                elem_ty,
                index,
                value,
                op,
            } => {
                for (t, &tc) in coords.iter().enumerate() {
                    let r = &mut regs_all[t * nv..(t + 1) * nv];
                    let vr = &vec_all[t * nvv..(t + 1) * nvv];
                    let lc = &local_all[t * nl..(t + 1) * nl];
                    let idx = ctx.eval_expr(index, r, vr, lc, tc)?.as_usize();
                    ensure!(
                        idx < *count,
                        "eval_block_ir(`{}`): OOB shared atomic idx={idx} count={count}",
                        ctx.kernel.name
                    );
                    let delta = ctx.eval_expr(value, r, vr, lc, tc)?;
                    let old = ctx.shared[*base + idx];
                    ctx.shared[*base + idx] =
                        eval_atomic_rmw_val(*op, old, delta, *elem_ty, ctx.prec);
                    if let Some((slot, ty)) = dst {
                        r[*slot] = old.coerce_to(*ty, ctx.prec);
                    }
                }
            }
            CBlockStmt::UniformEarlyReturn { cond } => {
                let c = ctx
                    .eval_expr(
                        cond,
                        &regs_all[0..nv],
                        &vec_all[0..nvv],
                        &local_all[0..nl],
                        coords[0],
                    )?
                    .as_bool();
                if c {
                    return Ok(true);
                }
            }
            CBlockStmt::UniformIf {
                cond,
                then_body,
                else_body,
            } => {
                let c = ctx
                    .eval_expr(
                        cond,
                        &regs_all[0..nv],
                        &vec_all[0..nvv],
                        &local_all[0..nl],
                        coords[0],
                    )?
                    .as_bool();
                if c {
                    if exec_cta_stmts(ctx, then_body, regs_all, vec_all, local_all, coords)? {
                        return Ok(true);
                    }
                } else if !else_body.is_empty()
                    && exec_cta_stmts(ctx, else_body, regs_all, vec_all, local_all, coords)?
                {
                    return Ok(true);
                }
            }
            CBlockStmt::UniformFor {
                slot,
                ty,
                start,
                end,
                step,
                body,
            } => {
                let mut cur = ctx
                    .eval_expr(
                        start,
                        &regs_all[0..nv],
                        &vec_all[0..nvv],
                        &local_all[0..nl],
                        coords[0],
                    )?
                    .coerce_to(*ty, ctx.prec);
                let end_v = ctx
                    .eval_expr(
                        end,
                        &regs_all[0..nv],
                        &vec_all[0..nvv],
                        &local_all[0..nl],
                        coords[0],
                    )?
                    .coerce_to(*ty, ctx.prec);
                match step {
                    CForStep::Add(step_expr) => {
                        let step_v = ctx
                            .eval_expr(
                                step_expr,
                                &regs_all[0..nv],
                                &vec_all[0..nvv],
                                &local_all[0..nl],
                                coords[0],
                            )?
                            .coerce_to(*ty, ctx.prec);
                        while eval_binary(BlockBinaryOp::Lt, cur, end_v, ctx.prec).as_bool() {
                            for t in 0..n_threads {
                                regs_all[t * nv + *slot] = cur;
                            }
                            if exec_cta_stmts(ctx, body, regs_all, vec_all, local_all, coords)? {
                                return Ok(true);
                            }
                            cur = eval_binary(BlockBinaryOp::Add, cur, step_v, ctx.prec)
                                .coerce_to(*ty, ctx.prec);
                        }
                    }
                    CForStep::Shr(shift) => {
                        let sh = Val::U32(*shift);
                        while eval_binary(BlockBinaryOp::Gt, cur, end_v, ctx.prec).as_bool() {
                            for t in 0..n_threads {
                                regs_all[t * nv + *slot] = cur;
                            }
                            if exec_cta_stmts(ctx, body, regs_all, vec_all, local_all, coords)? {
                                return Ok(true);
                            }
                            cur = eval_binary(BlockBinaryOp::Shr, cur, sh, ctx.prec)
                                .coerce_to(*ty, ctx.prec);
                        }
                    }
                }
            }
            CBlockStmt::LanePredicated { cond, body } => {
                for (t, &tc) in coords.iter().enumerate() {
                    let r = &mut regs_all[t * nv..(t + 1) * nv];
                    let vr = &mut vec_all[t * nvv..(t + 1) * nvv];
                    let lc = &mut local_all[t * nl..(t + 1) * nl];
                    if ctx.eval_expr(cond, r, vr, lc, tc)?.as_bool() {
                        ctx.exec_lane_stmts(body, r, vr, lc, tc)?;
                    }
                }
            }
            CBlockStmt::LaneIf {
                cond,
                then_body,
                else_body,
            } => {
                for (t, &tc) in coords.iter().enumerate() {
                    let r = &mut regs_all[t * nv..(t + 1) * nv];
                    let vr = &mut vec_all[t * nvv..(t + 1) * nvv];
                    let lc = &mut local_all[t * nl..(t + 1) * nl];
                    if ctx.eval_expr(cond, r, vr, lc, tc)?.as_bool() {
                        ctx.exec_lane_stmts(then_body, r, vr, lc, tc)?;
                    } else if !else_body.is_empty() {
                        ctx.exec_lane_stmts(else_body, r, vr, lc, tc)?;
                    }
                }
            }
            CBlockStmt::LaneFor {
                slot,
                ty,
                start,
                end,
                step,
                body,
            } => {
                for (t, &tc) in coords.iter().enumerate() {
                    let r = &mut regs_all[t * nv..(t + 1) * nv];
                    let vr = &mut vec_all[t * nvv..(t + 1) * nvv];
                    let lc = &mut local_all[t * nl..(t + 1) * nl];
                    let mut cur = ctx
                        .eval_expr(start, r, vr, lc, tc)?
                        .coerce_to(*ty, ctx.prec);
                    let end_v = ctx.eval_expr(end, r, vr, lc, tc)?.coerce_to(*ty, ctx.prec);
                    match step {
                        CForStep::Add(step_expr) => {
                            let step_v = ctx
                                .eval_expr(step_expr, r, vr, lc, tc)?
                                .coerce_to(*ty, ctx.prec);
                            while eval_binary(BlockBinaryOp::Lt, cur, end_v, ctx.prec).as_bool() {
                                r[*slot] = cur;
                                ctx.exec_lane_stmts(body, r, vr, lc, tc)?;
                                cur = eval_binary(BlockBinaryOp::Add, cur, step_v, ctx.prec)
                                    .coerce_to(*ty, ctx.prec);
                            }
                        }
                        CForStep::Shr(shift) => {
                            let sh = Val::U32(*shift);
                            while eval_binary(BlockBinaryOp::Gt, cur, end_v, ctx.prec).as_bool() {
                                r[*slot] = cur;
                                ctx.exec_lane_stmts(body, r, vr, lc, tc)?;
                                cur = eval_binary(BlockBinaryOp::Shr, cur, sh, ctx.prec)
                                    .coerce_to(*ty, ctx.prec);
                            }
                        }
                    }
                }
            }
            CBlockStmt::Sync => {}
            CBlockStmt::BlockReduce {
                dst_slot,
                op,
                value,
                width,
            } => {
                let active = (*width as usize).min(n_threads);
                let result = match ctx.prec {
                    EvalPrecision::F32 => {
                        let mut acc = match op {
                            BlockReduceOp::Sum => 0.0_f32,
                            BlockReduceOp::Max => -3.402_823_5e38_f32,
                            BlockReduceOp::Min => 3.402_823_5e38_f32,
                        };
                        for (t, &tc) in coords.iter().enumerate().take(active) {
                            let r = &regs_all[t * nv..(t + 1) * nv];
                            let vr = &vec_all[t * nvv..(t + 1) * nvv];
                            let lc = &local_all[t * nl..(t + 1) * nl];
                            let v = ctx.eval_expr(value, r, vr, lc, tc)?.as_f32();
                            match op {
                                BlockReduceOp::Sum => acc += v,
                                BlockReduceOp::Max => acc = acc.max(v),
                                BlockReduceOp::Min => acc = acc.min(v),
                            }
                        }
                        Val::F32(acc)
                    }
                    EvalPrecision::F64 => {
                        let mut acc = match op {
                            BlockReduceOp::Sum => 0.0_f64,
                            BlockReduceOp::Max => f64::NEG_INFINITY,
                            BlockReduceOp::Min => f64::INFINITY,
                        };
                        for (t, &tc) in coords.iter().enumerate().take(active) {
                            let r = &regs_all[t * nv..(t + 1) * nv];
                            let vr = &vec_all[t * nvv..(t + 1) * nvv];
                            let lc = &local_all[t * nl..(t + 1) * nl];
                            let v = ctx.eval_expr(value, r, vr, lc, tc)?.as_f64();
                            match op {
                                BlockReduceOp::Sum => acc += v,
                                BlockReduceOp::Max => acc = acc.max(v),
                                BlockReduceOp::Min => acc = acc.min(v),
                            }
                        }
                        Val::F64(acc)
                    }
                };
                for t in 0..n_threads {
                    regs_all[t * nv + *dst_slot] = result;
                }
            }
            CBlockStmt::AsyncCopy {
                dst_base,
                dst_count,
                dst_elem_ty,
                dst_index,
                src_buf,
                src_index,
                bytes,
            } => {
                let elems = (*bytes / dst_elem_ty.byte_size().max(1)).max(1);
                for (t, &tc) in coords.iter().enumerate() {
                    let r = &regs_all[t * nv..(t + 1) * nv];
                    let vr = &vec_all[t * nvv..(t + 1) * nvv];
                    let lc = &local_all[t * nl..(t + 1) * nl];
                    let di = ctx.eval_expr(dst_index, r, vr, lc, tc)?.as_usize();
                    let si = ctx.eval_expr(src_index, r, vr, lc, tc)?.as_usize();
                    ensure!(
                        di + elems <= *dst_count,
                        "eval_block_ir(`{}`): OOB AsyncCopy shared write",
                        ctx.kernel.name
                    );
                    for k in 0..elems {
                        ctx.shared[*dst_base + di + k] = read_global_elem(
                            &ctx.kernel.name,
                            &ctx.kernel.buffer_names[*src_buf],
                            ctx.bufs[*src_buf],
                            *dst_elem_ty,
                            si + k,
                            ctx.prec,
                        )?;
                    }
                }
            }
            CBlockStmt::MmaTile {
                guard_cond,
                compute,
                fast_body,
                tail_fallback,
            } => {
                let take_fast = match guard_cond {
                    None => true,
                    Some(c) => ctx
                        .eval_expr(
                            c,
                            &regs_all[0..nv],
                            &vec_all[0..nvv],
                            &local_all[0..nl],
                            coords[0],
                        )?
                        .as_bool(),
                };
                if take_fast {
                    if let Some(comp) = compute {
                        exec_tile_mma_compute(
                            ctx,
                            comp,
                            &regs_all[0..nv],
                            &vec_all[0..nvv],
                            &local_all[0..nl],
                            coords[0],
                        )?;
                    }
                    if exec_cta_stmts(ctx, fast_body, regs_all, vec_all, local_all, coords)? {
                        return Ok(true);
                    }
                } else if exec_cta_stmts(ctx, tail_fallback, regs_all, vec_all, local_all, coords)?
                {
                    return Ok(true);
                }
            }
            CBlockStmt::CopyTile(ct) => {
                exec_copy_tile(
                    ctx,
                    ct,
                    &regs_all[0..nv],
                    &vec_all[0..nvv],
                    &local_all[0..nl],
                    coords[0],
                )?;
            }
            CBlockStmt::FragZero { base, len, elem_ty } => {
                let z = Val::zero_for(*elem_ty, ctx.prec);
                ctx.frags[*base..*base + *len].fill(z);
            }
            CBlockStmt::MmaAccum(ma) => {
                exec_mma_accum(
                    ctx,
                    ma,
                    &regs_all[0..nv],
                    &vec_all[0..nvv],
                    &local_all[0..nl],
                    coords[0],
                )?;
            }
            CBlockStmt::FragStore(fs) => {
                let take_fast = match &fs.guard_cond {
                    None => true,
                    Some(c) => ctx
                        .eval_expr(
                            c,
                            &regs_all[0..nv],
                            &vec_all[0..nvv],
                            &local_all[0..nl],
                            coords[0],
                        )?
                        .as_bool(),
                };
                if take_fast {
                    exec_frag_store(
                        ctx,
                        fs,
                        &regs_all[0..nv],
                        &vec_all[0..nvv],
                        &local_all[0..nl],
                        coords[0],
                    )?;
                } else if exec_cta_stmts(
                    ctx,
                    &fs.tail_fallback,
                    regs_all,
                    vec_all,
                    local_all,
                    coords,
                )? {
                    return Ok(true);
                }
            }
        }
    }
    Ok(false)
}

#[expect(
    clippy::too_many_arguments,
    reason = "Evaluates WarpReduce and WarpShuffleXor lockstep across each 32-lane warp."
)]
fn exec_warp_expr_assign(
    ctx: &LaneCtx<'_, '_>,
    slot: usize,
    ty: ScalarType,
    expr: &CExpr,
    regs_all: &mut [Val],
    vec_all: &[[Val; 8]],
    local_all: &[Val],
    coords: &[ThreadCoords],
) -> anyhow::Result<()> {
    let n_threads = coords.len();
    let nv = ctx.kernel.num_vars;
    let nvv = ctx.kernel.num_vec_vars;
    let nl = ctx.kernel.local_mem_len;

    match expr {
        CExpr::WarpReduce { op, value } => {
            let mut warp_start = 0usize;
            while warp_start < n_threads {
                let warp_end = (warp_start + 32).min(n_threads);
                let result = match ctx.prec {
                    EvalPrecision::F32 => {
                        let mut acc = match op {
                            BlockReduceOp::Sum => 0.0_f32,
                            BlockReduceOp::Max => -3.402_823_5e38_f32,
                            BlockReduceOp::Min => 3.402_823_5e38_f32,
                        };
                        for (t, &tc) in coords.iter().enumerate().take(warp_end).skip(warp_start) {
                            let r = &regs_all[t * nv..(t + 1) * nv];
                            let vr = &vec_all[t * nvv..(t + 1) * nvv];
                            let lc = &local_all[t * nl..(t + 1) * nl];
                            let v = ctx.eval_expr(value, r, vr, lc, tc)?.as_f32();
                            match op {
                                BlockReduceOp::Sum => acc += v,
                                BlockReduceOp::Max => acc = acc.max(v),
                                BlockReduceOp::Min => acc = acc.min(v),
                            }
                        }
                        Val::F32(acc)
                    }
                    EvalPrecision::F64 => {
                        let mut acc = match op {
                            BlockReduceOp::Sum => 0.0_f64,
                            BlockReduceOp::Max => f64::NEG_INFINITY,
                            BlockReduceOp::Min => f64::INFINITY,
                        };
                        for (t, &tc) in coords.iter().enumerate().take(warp_end).skip(warp_start) {
                            let r = &regs_all[t * nv..(t + 1) * nv];
                            let vr = &vec_all[t * nvv..(t + 1) * nvv];
                            let lc = &local_all[t * nl..(t + 1) * nl];
                            let v = ctx.eval_expr(value, r, vr, lc, tc)?.as_f64();
                            match op {
                                BlockReduceOp::Sum => acc += v,
                                BlockReduceOp::Max => acc = acc.max(v),
                                BlockReduceOp::Min => acc = acc.min(v),
                            }
                        }
                        Val::F64(acc)
                    }
                };
                let coerced = result.coerce_to(ty, ctx.prec);
                for t in warp_start..warp_end {
                    regs_all[t * nv + slot] = coerced;
                }
                warp_start = warp_end;
            }
            Ok(())
        }
        CExpr::WarpShuffleXor { value, mask } => {
            let mut vals = [Val::default(); 32];
            let mut masks = [0u32; 32];
            let mut warp_start = 0usize;
            while warp_start < n_threads {
                let warp_end = (warp_start + 32).min(n_threads);
                let warp_len = warp_end - warp_start;
                for lane in 0..warp_len {
                    let t = warp_start + lane;
                    let r = &regs_all[t * nv..(t + 1) * nv];
                    let vr = &vec_all[t * nvv..(t + 1) * nvv];
                    let lc = &local_all[t * nl..(t + 1) * nl];
                    vals[lane] = ctx.eval_expr(value, r, vr, lc, coords[t])?;
                    masks[lane] = ctx.eval_expr(mask, r, vr, lc, coords[t])?.as_u32();
                }
                for lane in 0..warp_len {
                    let peer = lane ^ ((masks[lane] as usize) & 31);
                    let chosen = if peer < warp_len {
                        vals[peer]
                    } else {
                        vals[lane]
                    };
                    regs_all[(warp_start + lane) * nv + slot] = chosen.coerce_to(ty, ctx.prec);
                }
                warp_start = warp_end;
            }
            Ok(())
        }
        _ => bail!(
            "eval_block_ir(`{}`): warp collective must be top-level RHS of Let/Assign",
            ctx.kernel.name
        ),
    }
}

#[inline]
fn init_shared_val(v: f64, elem_ty: ScalarType, prec: EvalPrecision) -> Val {
    match elem_ty {
        ScalarType::Bool => Val::Bool(v != 0.0),
        ScalarType::I8 | ScalarType::I16 | ScalarType::I32 =>
        {
            #[expect(
                clippy::cast_possible_truncation,
                reason = "Static LUT initializer cast"
            )]
            Val::I32(v as i32)
        }
        ScalarType::I64 =>
        {
            #[expect(
                clippy::cast_possible_truncation,
                reason = "Static LUT initializer cast"
            )]
            Val::I64(v as i64)
        }
        ScalarType::U8 | ScalarType::U16 | ScalarType::U32 =>
        {
            #[expect(
                clippy::cast_possible_truncation,
                clippy::cast_sign_loss,
                reason = "Static LUT initializer cast"
            )]
            Val::U32(v as u32)
        }
        ScalarType::U64 =>
        {
            #[expect(
                clippy::cast_possible_truncation,
                clippy::cast_sign_loss,
                reason = "Static LUT initializer cast"
            )]
            Val::U64(v as u64)
        }
        ScalarType::Fp8E4m3 => Val::U32(u32::from(f64_to_fp8_e4m3(v))),
        ScalarType::F16 => Val::U32(u32::from(f64_to_f16(v))),
        ScalarType::Bf16 => Val::U32(u32::from(f64_to_bf16(v))),
        ScalarType::F32 | ScalarType::F64 => Val::float_val(v, prec),
    }
}

#[inline]
fn val_to_f64_with_ty(v: Val, ty: ScalarType) -> f64 {
    match ty {
        ScalarType::Fp8E4m3 => fp8_e4m3_to_f64(u8::try_from(v.as_u32() & 0xFF).unwrap_or(0)),
        ScalarType::F16 => f16_to_f64(u16::try_from(v.as_u32() & 0xFFFF).unwrap_or(0)),
        ScalarType::Bf16 => bf16_to_f64(u16::try_from(v.as_u32() & 0xFFFF).unwrap_or(0)),
        _ => v.as_f64(),
    }
}

#[expect(
    clippy::too_many_lines,
    reason = "Evaluates TileMmaCompute across F32 and F64 reference precision modes for SharedTile and DeviceTensor operands."
)]
fn exec_tile_mma_compute(
    ctx: &mut LaneCtx<'_, '_>,
    comp: &CTileMmaCompute,
    regs0: &[Val],
    vec0: &[[Val; 8]],
    local0: &[Val],
    coord0: ThreadCoords,
) -> anyhow::Result<()> {
    let lda = ctx
        .eval_expr(&comp.lda, regs0, vec0, local0, coord0)?
        .as_usize();
    let ldb = ctx
        .eval_expr(&comp.ldb, regs0, vec0, local0, coord0)?
        .as_usize();
    let a_off = ctx
        .eval_expr(&comp.a_offset, regs0, vec0, local0, coord0)?
        .as_usize();
    let b_off = ctx
        .eval_expr(&comp.b_offset, regs0, vec0, local0, coord0)?
        .as_usize();
    let m_valid = ctx
        .eval_expr(&comp.m_valid, regs0, vec0, local0, coord0)?
        .as_usize()
        .min(comp.m);
    let n_valid = ctx
        .eval_expr(&comp.n_valid, regs0, vec0, local0, coord0)?
        .as_usize()
        .min(comp.n);
    let direct_info = if let Some(d) = &comp.direct_dst {
        let ldc = ctx
            .eval_expr(&d.ldc, regs0, vec0, local0, coord0)?
            .as_usize();
        let c_off = ctx
            .eval_expr(&d.c_offset, regs0, vec0, local0, coord0)?
            .as_usize();
        Some((d.buf_id, d.dst_ty, ldc, c_off, d.add_inplace))
    } else {
        None
    };

    for r in 0..comp.m {
        for c in 0..comp.n {
            let c_idx = comp.c_base + r * comp.n + c;
            if r >= m_valid || c >= n_valid {
                if direct_info.is_none() && comp.zero_init_c {
                    ctx.shared[c_idx] = Val::zero_for(ScalarType::F32, ctx.prec);
                }
                continue;
            }
            let out_val = match ctx.prec {
                EvalPrecision::F32 => {
                    let mut acc =
                        if let Some((buf_id, dst_ty, ldc, c_off, add_inplace)) = direct_info {
                            if add_inplace {
                                val_to_f64_with_ty(
                                    read_global_elem(
                                        &ctx.kernel.name,
                                        &ctx.kernel.buffer_names[buf_id],
                                        ctx.bufs[buf_id],
                                        dst_ty,
                                        c_off + r * ldc + c,
                                        ctx.prec,
                                    )?,
                                    dst_ty,
                                ) as f32
                            } else {
                                0.0_f32
                            }
                        } else if comp.zero_init_c {
                            0.0_f32
                        } else {
                            ctx.shared[c_idx].as_f32()
                        };
                    for kk in 0..comp.k {
                        let a_idx = a_off + r * lda + kk;
                        let b_idx = if comp.transpose_b {
                            b_off + c * ldb + kk
                        } else {
                            b_off + kk * ldb + c
                        };
                        let av = match comp.a_src {
                            MmaSourceKind::SharedTile => {
                                val_to_f64_with_ty(ctx.shared[comp.a_slot + a_idx], comp.a_ty)
                                    as f32
                            }
                            MmaSourceKind::DeviceTensor => val_to_f64_with_ty(
                                read_global_elem(
                                    &ctx.kernel.name,
                                    &ctx.kernel.buffer_names[comp.a_slot],
                                    ctx.bufs[comp.a_slot],
                                    comp.a_ty,
                                    a_idx,
                                    ctx.prec,
                                )?,
                                comp.a_ty,
                            ) as f32,
                        };
                        let bv = match comp.b_src {
                            MmaSourceKind::SharedTile => {
                                val_to_f64_with_ty(ctx.shared[comp.b_slot + b_idx], comp.b_ty)
                                    as f32
                            }
                            MmaSourceKind::DeviceTensor => val_to_f64_with_ty(
                                read_global_elem(
                                    &ctx.kernel.name,
                                    &ctx.kernel.buffer_names[comp.b_slot],
                                    ctx.bufs[comp.b_slot],
                                    comp.b_ty,
                                    b_idx,
                                    ctx.prec,
                                )?,
                                comp.b_ty,
                            ) as f32,
                        };
                        acc = av.mul_add(bv, acc);
                    }
                    Val::F32(acc)
                }
                EvalPrecision::F64 => {
                    let mut acc =
                        if let Some((buf_id, dst_ty, ldc, c_off, add_inplace)) = direct_info {
                            if add_inplace {
                                val_to_f64_with_ty(
                                    read_global_elem(
                                        &ctx.kernel.name,
                                        &ctx.kernel.buffer_names[buf_id],
                                        ctx.bufs[buf_id],
                                        dst_ty,
                                        c_off + r * ldc + c,
                                        ctx.prec,
                                    )?,
                                    dst_ty,
                                )
                            } else {
                                0.0_f64
                            }
                        } else if comp.zero_init_c {
                            0.0_f64
                        } else {
                            ctx.shared[c_idx].as_f64()
                        };
                    for kk in 0..comp.k {
                        let a_idx = a_off + r * lda + kk;
                        let b_idx = if comp.transpose_b {
                            b_off + c * ldb + kk
                        } else {
                            b_off + kk * ldb + c
                        };
                        let av = match comp.a_src {
                            MmaSourceKind::SharedTile => {
                                val_to_f64_with_ty(ctx.shared[comp.a_slot + a_idx], comp.a_ty)
                            }
                            MmaSourceKind::DeviceTensor => val_to_f64_with_ty(
                                read_global_elem(
                                    &ctx.kernel.name,
                                    &ctx.kernel.buffer_names[comp.a_slot],
                                    ctx.bufs[comp.a_slot],
                                    comp.a_ty,
                                    a_idx,
                                    ctx.prec,
                                )?,
                                comp.a_ty,
                            ),
                        };
                        let bv = match comp.b_src {
                            MmaSourceKind::SharedTile => {
                                val_to_f64_with_ty(ctx.shared[comp.b_slot + b_idx], comp.b_ty)
                            }
                            MmaSourceKind::DeviceTensor => val_to_f64_with_ty(
                                read_global_elem(
                                    &ctx.kernel.name,
                                    &ctx.kernel.buffer_names[comp.b_slot],
                                    ctx.bufs[comp.b_slot],
                                    comp.b_ty,
                                    b_idx,
                                    ctx.prec,
                                )?,
                                comp.b_ty,
                            ),
                        };
                        acc = av.mul_add(bv, acc);
                    }
                    Val::F64(acc)
                }
            };
            if let Some((buf_id, dst_ty, ldc, c_off, _)) = direct_info {
                let stored = match dst_ty {
                    ScalarType::F16 => Val::U32(u32::from(f64_to_f16(out_val.as_f64()))),
                    ScalarType::Bf16 => Val::U32(u32::from(f64_to_bf16(out_val.as_f64()))),
                    _ => out_val,
                };
                write_global_elem(
                    &ctx.kernel.name,
                    &ctx.kernel.buffer_names[buf_id],
                    ctx.bufs[buf_id],
                    dst_ty,
                    c_off + r * ldc + c,
                    stored,
                )?;
            } else {
                ctx.shared[c_idx] = out_val;
            }
        }
    }
    Ok(())
}

fn exec_copy_tile(
    ctx: &mut LaneCtx<'_, '_>,
    ct: &CCopyTile,
    regs0: &[Val],
    vec0: &[[Val; 8]],
    local0: &[Val],
    coord0: ThreadCoords,
) -> anyhow::Result<()> {
    let src_off = ctx
        .eval_expr(&ct.src_offset, regs0, vec0, local0, coord0)?
        .as_usize();
    let src_stride = ctx
        .eval_expr(&ct.src_stride, regs0, vec0, local0, coord0)?
        .as_usize();
    let dst_off = ctx
        .eval_expr(&ct.dst_offset, regs0, vec0, local0, coord0)?
        .as_usize();
    let dst_stride = ctx
        .eval_expr(&ct.dst_stride, regs0, vec0, local0, coord0)?
        .as_usize();
    let rlim = match &ct.row_limit {
        Some(e) => ctx
            .eval_expr(e, regs0, vec0, local0, coord0)?
            .as_usize()
            .min(ct.rows),
        None => ct.rows,
    };
    let clim = match &ct.col_limit {
        Some(e) => ctx
            .eval_expr(e, regs0, vec0, local0, coord0)?
            .as_usize()
            .min(ct.cols),
        None => ct.cols,
    };
    let zero = Val::zero_for(ct.elem_ty, ctx.prec);
    let swizzle_src = ct.src_space == MemSpace::Shared && ct.dst_space != MemSpace::Shared;
    let swizzle_dst = ct.dst_space == MemSpace::Shared;

    for r in 0..ct.rows {
        for c in 0..ct.cols {
            let in_bounds = r < rlim && c < clim;
            let src_idx = if swizzle_src {
                src_off + ct.swizzle.apply_offset(r, c, src_stride)
            } else {
                src_off + r * src_stride + c
            };
            let dst_idx = if swizzle_dst {
                dst_off + ct.swizzle.apply_offset(r, c, dst_stride)
            } else {
                dst_off + r * dst_stride + c
            };

            let val = if in_bounds {
                match ct.src_space {
                    MemSpace::Global => read_global_elem(
                        &ctx.kernel.name,
                        &ctx.kernel.buffer_names[ct.src_slot],
                        ctx.bufs[ct.src_slot],
                        ct.elem_ty,
                        src_idx,
                        ctx.prec,
                    )?,
                    MemSpace::Shared => {
                        ensure!(
                            src_idx < ct.src_count,
                            "eval_block_ir(`{}`): CopyTile `{}` shared src index {src_idx} >= {}",
                            ctx.kernel.name,
                            ct.label,
                            ct.src_count
                        );
                        ctx.shared[ct.src_slot + src_idx]
                    }
                    _ => unreachable!("validated at compile time"),
                }
            } else {
                zero
            };

            match ct.dst_space {
                MemSpace::Shared => {
                    ensure!(
                        dst_idx < ct.dst_count,
                        "eval_block_ir(`{}`): CopyTile `{}` shared dst index {dst_idx} >= {}",
                        ctx.kernel.name,
                        ct.label,
                        ct.dst_count
                    );
                    ctx.shared[ct.dst_slot + dst_idx] = val;
                }
                MemSpace::Global => {
                    if in_bounds {
                        write_global_elem(
                            &ctx.kernel.name,
                            &ctx.kernel.buffer_names[ct.dst_slot],
                            ctx.bufs[ct.dst_slot],
                            ct.elem_ty,
                            dst_idx,
                            val,
                        )?;
                    }
                }
                _ => unreachable!("validated at compile time"),
            }
        }
    }
    Ok(())
}

fn exec_mma_accum(
    ctx: &mut LaneCtx<'_, '_>,
    ma: &CMmaAccum,
    regs0: &[Val],
    vec0: &[[Val; 8]],
    local0: &[Val],
    coord0: ThreadCoords,
) -> anyhow::Result<()> {
    let a_off = ctx
        .eval_expr(&ma.a_offset, regs0, vec0, local0, coord0)?
        .as_usize();
    let a_stride = ctx
        .eval_expr(&ma.a_stride, regs0, vec0, local0, coord0)?
        .as_usize();
    let b_off = ctx
        .eval_expr(&ma.b_offset, regs0, vec0, local0, coord0)?
        .as_usize();
    let b_stride = ctx
        .eval_expr(&ma.b_stride, regs0, vec0, local0, coord0)?
        .as_usize();

    for r in 0..ma.m {
        for c in 0..ma.n {
            let f_idx = ma.frag_base + r * ma.n + c;
            let updated = match ctx.prec {
                EvalPrecision::F32 => {
                    let mut acc = ctx.frags[f_idx].as_f32();
                    for kk in 0..ma.k {
                        let a_idx = a_off + ma.a_swizzle.apply_offset(r, kk, a_stride);
                        ensure!(
                            a_idx < ma.a_count,
                            "eval_block_ir(`{}`): MmaAccum `{}` shared A index {a_idx} >= {}",
                            ctx.kernel.name,
                            ma.label,
                            ma.a_count
                        );
                        let b_idx = if ma.b_transposed {
                            b_off + ma.b_swizzle.apply_offset(c, kk, b_stride)
                        } else {
                            b_off + ma.b_swizzle.apply_offset(kk, c, b_stride)
                        };
                        ensure!(
                            b_idx < ma.b_count,
                            "eval_block_ir(`{}`): MmaAccum `{}` shared B index {b_idx} >= {}",
                            ctx.kernel.name,
                            ma.label,
                            ma.b_count
                        );
                        let av = val_to_f64_with_ty(ctx.shared[ma.a_base + a_idx], ma.a_ty) as f32;
                        let bv = val_to_f64_with_ty(ctx.shared[ma.b_base + b_idx], ma.b_ty) as f32;
                        acc = av.mul_add(bv, acc);
                    }
                    Val::F32(acc)
                }
                EvalPrecision::F64 => {
                    let mut acc = ctx.frags[f_idx].as_f64();
                    for kk in 0..ma.k {
                        let a_idx = a_off + ma.a_swizzle.apply_offset(r, kk, a_stride);
                        ensure!(
                            a_idx < ma.a_count,
                            "eval_block_ir(`{}`): MmaAccum `{}` shared A index {a_idx} >= {}",
                            ctx.kernel.name,
                            ma.label,
                            ma.a_count
                        );
                        let b_idx = if ma.b_transposed {
                            b_off + ma.b_swizzle.apply_offset(c, kk, b_stride)
                        } else {
                            b_off + ma.b_swizzle.apply_offset(kk, c, b_stride)
                        };
                        ensure!(
                            b_idx < ma.b_count,
                            "eval_block_ir(`{}`): MmaAccum `{}` shared B index {b_idx} >= {}",
                            ctx.kernel.name,
                            ma.label,
                            ma.b_count
                        );
                        let av = val_to_f64_with_ty(ctx.shared[ma.a_base + a_idx], ma.a_ty);
                        let bv = val_to_f64_with_ty(ctx.shared[ma.b_base + b_idx], ma.b_ty);
                        acc = av.mul_add(bv, acc);
                    }
                    Val::F64(acc)
                }
            };
            ctx.frags[f_idx] = updated;
        }
    }
    Ok(())
}

fn exec_frag_store(
    ctx: &mut LaneCtx<'_, '_>,
    fs: &CFragStore,
    regs0: &[Val],
    vec0: &[[Val; 8]],
    local0: &[Val],
    coord0: ThreadCoords,
) -> anyhow::Result<()> {
    let dst_off = ctx
        .eval_expr(&fs.dst_offset, regs0, vec0, local0, coord0)?
        .as_usize();
    let dst_stride = ctx
        .eval_expr(&fs.dst_stride, regs0, vec0, local0, coord0)?
        .as_usize();
    let rlim = match &fs.row_limit {
        Some(e) => ctx
            .eval_expr(e, regs0, vec0, local0, coord0)?
            .as_usize()
            .min(fs.m),
        None => fs.m,
    };
    let clim = match &fs.col_limit {
        Some(e) => ctx
            .eval_expr(e, regs0, vec0, local0, coord0)?
            .as_usize()
            .min(fs.n),
        None => fs.n,
    };

    for r in 0..rlim {
        for c in 0..clim {
            let val = ctx.frags[fs.frag_base + r * fs.n + c];
            let stored = match fs.dst_ty {
                ScalarType::F16 => Val::U32(u32::from(f64_to_f16(val.as_f64()))),
                ScalarType::Bf16 => Val::U32(u32::from(f64_to_bf16(val.as_f64()))),
                ScalarType::F32 => val.coerce_to(ScalarType::F32, ctx.prec),
                other => val.coerce_to(other, ctx.prec),
            };
            let idx = dst_off + r * dst_stride + c;
            match fs.dst_space {
                MemSpace::Global => {
                    write_global_elem(
                        &ctx.kernel.name,
                        &ctx.kernel.buffer_names[fs.dst_slot],
                        ctx.bufs[fs.dst_slot],
                        fs.dst_ty,
                        idx,
                        stored,
                    )?;
                }
                MemSpace::Shared => {
                    ensure!(
                        idx < fs.dst_count,
                        "eval_block_ir(`{}`): FragStore `{}` shared dst index {idx} >= {}",
                        ctx.kernel.name,
                        fs.label,
                        fs.dst_count
                    );
                    ctx.shared[fs.dst_slot + idx] = stored;
                }
                _ => unreachable!("validated at compile time"),
            }
        }
    }
    Ok(())
}

/// Fast-path single-lane execution for kernels with zero CTA collectives or shared memory.
#[expect(
    clippy::too_many_lines,
    reason = "Fast-path single-lane interpreter for lane-independent BlockIr kernels."
)]
fn exec_lane_independent_stmts(
    ctx: &mut LaneCtx<'_, '_>,
    stmts: &[CBlockStmt],
    regs: &mut [Val],
    vec_regs: &mut [[Val; 8]],
    local: &mut [Val],
    tc: ThreadCoords,
) -> anyhow::Result<bool> {
    for stmt in stmts {
        match stmt {
            CBlockStmt::LetScalar { slot, ty, expr, .. }
            | CBlockStmt::Assign { slot, ty, expr, .. } => {
                let v = ctx.eval_expr(expr, regs, vec_regs, local, tc)?;
                regs[*slot] = v.coerce_to(*ty, ctx.prec);
            }
            CBlockStmt::LetVec { vec_slot, load } => {
                vec_regs[*vec_slot] = ctx.eval_vec_load(load, regs, vec_regs, local, tc)?;
            }
            CBlockStmt::StoreGlobal {
                buf_id,
                elem_ty,
                index,
                value,
            } => {
                let idx = ctx.eval_expr(index, regs, vec_regs, local, tc)?.as_usize();
                let val = ctx.eval_expr(value, regs, vec_regs, local, tc)?;
                write_global_elem(
                    &ctx.kernel.name,
                    &ctx.kernel.buffer_names[*buf_id],
                    ctx.bufs[*buf_id],
                    *elem_ty,
                    idx,
                    val,
                )?;
            }
            CBlockStmt::StoreLocal {
                base,
                len,
                elem_ty,
                index,
                value,
            } => {
                let idx = ctx.eval_expr(index, regs, vec_regs, local, tc)?.as_usize();
                ensure!(
                    idx < *len,
                    "eval_block_ir(`{}`): OOB local write idx={idx} len={len}",
                    ctx.kernel.name
                );
                let val = ctx
                    .eval_expr(value, regs, vec_regs, local, tc)?
                    .coerce_to(*elem_ty, ctx.prec);
                local[*base + idx] = val;
            }
            CBlockStmt::UniformEarlyReturn { cond } => {
                if ctx.eval_expr(cond, regs, vec_regs, local, tc)?.as_bool() {
                    return Ok(true);
                }
            }
            CBlockStmt::UniformIf {
                cond,
                then_body,
                else_body,
            } => {
                if ctx.eval_expr(cond, regs, vec_regs, local, tc)?.as_bool() {
                    if exec_lane_independent_stmts(ctx, then_body, regs, vec_regs, local, tc)? {
                        return Ok(true);
                    }
                } else if !else_body.is_empty()
                    && exec_lane_independent_stmts(ctx, else_body, regs, vec_regs, local, tc)?
                {
                    return Ok(true);
                }
            }
            CBlockStmt::UniformFor {
                slot,
                ty,
                start,
                end,
                step,
                body,
            } => {
                let mut cur = ctx
                    .eval_expr(start, regs, vec_regs, local, tc)?
                    .coerce_to(*ty, ctx.prec);
                let end_v = ctx
                    .eval_expr(end, regs, vec_regs, local, tc)?
                    .coerce_to(*ty, ctx.prec);
                match step {
                    CForStep::Add(step_expr) => {
                        let step_v = ctx
                            .eval_expr(step_expr, regs, vec_regs, local, tc)?
                            .coerce_to(*ty, ctx.prec);
                        while eval_binary(BlockBinaryOp::Lt, cur, end_v, ctx.prec).as_bool() {
                            regs[*slot] = cur;
                            if exec_lane_independent_stmts(ctx, body, regs, vec_regs, local, tc)? {
                                return Ok(true);
                            }
                            cur = eval_binary(BlockBinaryOp::Add, cur, step_v, ctx.prec)
                                .coerce_to(*ty, ctx.prec);
                        }
                    }
                    CForStep::Shr(shift) => {
                        let sh = Val::U32(*shift);
                        while eval_binary(BlockBinaryOp::Gt, cur, end_v, ctx.prec).as_bool() {
                            regs[*slot] = cur;
                            if exec_lane_independent_stmts(ctx, body, regs, vec_regs, local, tc)? {
                                return Ok(true);
                            }
                            cur = eval_binary(BlockBinaryOp::Shr, cur, sh, ctx.prec)
                                .coerce_to(*ty, ctx.prec);
                        }
                    }
                }
            }
            CBlockStmt::LanePredicated { cond, body } => {
                if ctx.eval_expr(cond, regs, vec_regs, local, tc)?.as_bool() {
                    ctx.exec_lane_stmts(body, regs, vec_regs, local, tc)?;
                }
            }
            CBlockStmt::LaneIf {
                cond,
                then_body,
                else_body,
            } => {
                if ctx.eval_expr(cond, regs, vec_regs, local, tc)?.as_bool() {
                    ctx.exec_lane_stmts(then_body, regs, vec_regs, local, tc)?;
                } else if !else_body.is_empty() {
                    ctx.exec_lane_stmts(else_body, regs, vec_regs, local, tc)?;
                }
            }
            CBlockStmt::LaneFor {
                slot,
                ty,
                start,
                end,
                step,
                body,
            } => {
                let mut cur = ctx
                    .eval_expr(start, regs, vec_regs, local, tc)?
                    .coerce_to(*ty, ctx.prec);
                let end_v = ctx
                    .eval_expr(end, regs, vec_regs, local, tc)?
                    .coerce_to(*ty, ctx.prec);
                match step {
                    CForStep::Add(step_expr) => {
                        let step_v = ctx
                            .eval_expr(step_expr, regs, vec_regs, local, tc)?
                            .coerce_to(*ty, ctx.prec);
                        while eval_binary(BlockBinaryOp::Lt, cur, end_v, ctx.prec).as_bool() {
                            regs[*slot] = cur;
                            ctx.exec_lane_stmts(body, regs, vec_regs, local, tc)?;
                            cur = eval_binary(BlockBinaryOp::Add, cur, step_v, ctx.prec)
                                .coerce_to(*ty, ctx.prec);
                        }
                    }
                    CForStep::Shr(shift) => {
                        let sh = Val::U32(*shift);
                        while eval_binary(BlockBinaryOp::Gt, cur, end_v, ctx.prec).as_bool() {
                            regs[*slot] = cur;
                            ctx.exec_lane_stmts(body, regs, vec_regs, local, tc)?;
                            cur = eval_binary(BlockBinaryOp::Shr, cur, sh, ctx.prec)
                                .coerce_to(*ty, ctx.prec);
                        }
                    }
                }
            }
            CBlockStmt::AtomicRmwGlobal {
                dst,
                buf_id,
                elem_ty,
                index,
                value,
                op,
            } => {
                let idx = ctx.eval_expr(index, regs, vec_regs, local, tc)?.as_usize();
                let delta = ctx.eval_expr(value, regs, vec_regs, local, tc)?;
                let old = read_global_elem(
                    &ctx.kernel.name,
                    &ctx.kernel.buffer_names[*buf_id],
                    ctx.bufs[*buf_id],
                    *elem_ty,
                    idx,
                    ctx.prec,
                )?;
                let updated = eval_atomic_rmw_val(*op, old, delta, *elem_ty, ctx.prec);
                write_global_elem(
                    &ctx.kernel.name,
                    &ctx.kernel.buffer_names[*buf_id],
                    ctx.bufs[*buf_id],
                    *elem_ty,
                    idx,
                    updated,
                )?;
                if let Some((slot, ty)) = dst {
                    regs[*slot] = old.coerce_to(*ty, ctx.prec);
                }
            }
            CBlockStmt::StoreShared { .. }
            | CBlockStmt::AtomicRmwShared { .. }
            | CBlockStmt::Sync
            | CBlockStmt::BlockReduce { .. }
            | CBlockStmt::AsyncCopy { .. }
            | CBlockStmt::MmaTile { .. }
            | CBlockStmt::CopyTile(_)
            | CBlockStmt::FragZero { .. }
            | CBlockStmt::MmaAccum(_)
            | CBlockStmt::FragStore(_) => {
                unreachable!("lane_independent kernel cannot contain CTA collective statements")
            }
        }
    }
    Ok(false)
}

fn scalar_arg_to_val(arg: EvalScalar, ty: ScalarType, prec: EvalPrecision) -> Val {
    match ty {
        ScalarType::Bool => Val::Bool(arg.as_u32() != 0),
        ScalarType::I8 | ScalarType::I16 | ScalarType::I32 => {
            let v = match arg {
                EvalScalar::I32(i) => i,
                EvalScalar::U32(u) => u.cast_signed(),
                EvalScalar::I64(i) => i as i32,
                EvalScalar::U64(u) => u as i32,
                EvalScalar::F32(f) => f.to_bits().cast_signed(),
                EvalScalar::F64(f) => (f as f32).to_bits().cast_signed(),
            };
            Val::I32(v).coerce_to(ty, prec)
        }
        ScalarType::U8 | ScalarType::Fp8E4m3 | ScalarType::U16 | ScalarType::U32 => {
            Val::U32(arg.as_u32()).coerce_to(ty, prec)
        }
        ScalarType::U64 => match arg {
            EvalScalar::U64(v) => Val::U64(v),
            other => Val::U64(u64::from(other.as_u32())),
        },
        ScalarType::I64 => match arg {
            EvalScalar::I64(v) => Val::I64(v),
            EvalScalar::I32(v) => Val::I64(i64::from(v)),
            other => Val::I64(i64::from(other.as_u32())),
        },
        ScalarType::F32 => Val::float_val(arg.as_f64(), prec),
        ScalarType::F64 => Val::F64(arg.as_f64()),
        ScalarType::F16 => Val::U32(u32::from(f64_to_f16(arg.as_f64()))),
        ScalarType::Bf16 => Val::U32(u32::from(f64_to_bf16(arg.as_f64()))),
    }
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
    if grid[0] == 0
        || grid[1] == 0
        || grid[2] == 0
        || block[0] == 0
        || block[1] == 0
        || block[2] == 0
    {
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

// ============================================================================
// Cached Canonical BlockKernel Registry & Launch-Grid Resolver
// ============================================================================

fn canonical_compiled_cache() -> &'static HashMap<String, CompiledBlockKernel> {
    static CACHE: OnceLock<HashMap<String, CompiledBlockKernel>> = OnceLock::new();
    CACHE.get_or_init(|| {
        let mut map = HashMap::new();
        for prog in canonical_core_programs() {
            if let Some(Ok((kernel, _))) = try_lower_to_block_ir(&prog)
                && let Ok(compiled) = CompiledBlockKernel::compile(&kernel)
            {
                map.insert(compiled.name.clone(), compiled);
            }
        }
        map
    })
}

/// Returns the cached slot-compiled [`CompiledBlockKernel`] for a canonical `BlockIr` symbol.
#[must_use]
pub fn canonical_compiled_block_kernel(symbol: &str) -> Option<&'static CompiledBlockKernel> {
    canonical_compiled_cache().get(symbol)
}

/// Resolves the exact `(grid, block)` launch geometry from `scalars` for any of the 42
/// canonical `BLOCK_IR_CANONICAL_KERNEL_NAMES`.
#[must_use]
#[expect(
    clippy::too_many_lines,
    reason = "Maps canonical BlockIr kernel names to their runtime (grid, block) launch tuples."
)]
pub fn canonical_block_launch(
    symbol: &str,
    scalars: &[EvalScalar],
) -> Option<([u32; 3], [u32; 3])> {
    let u = |i: usize| scalars.get(i).map(|s| s.as_u32());
    match symbol {
        // Row-per-CTA 256-thread reductions
        "laminar_rmsnorm_bf16" | "laminar_layernorm_bf16" => Some(([u(2)?, 1, 1], [256, 1, 1])),
        "laminar_post_norm_add_rmsnorm_bf16" | "laminar_embed_nvfp4_bf16" => {
            Some(([u(3)?, 1, 1], [256, 1, 1]))
        }
        // 1D elementwise & 2D/4D spatial 256-thread grids (scalars[0] = n_elems / total_out)
        "laminar_swiglu_bf16"
        | "laminar_relu2_bf16"
        | "laminar_clipped_swiglu_bf16"
        | "laminar_situ_bf16"
        | "laminar_add_inplace_bf16"
        | "laminar_attn_sigmoid_gate_bf16"
        | "laminar_conv2d_nchw_f32"
        | "laminar_dwconv2d_nchw_f32"
        | "laminar_maxpool2d_nchw_f32"
        | "laminar_bilinear_resize_add_nchw_f32" => {
            Some(([u(0)?.div_ceil(256), 1, 1], [256, 1, 1]))
        }
        // Row/head-per-CTA (scalars[1] = rows / n_heads)
        "laminar_add_bias_bf16" | "laminar_delta_rule_step_bf16" => {
            Some(([u(1)?, 1, 1], [256, 1, 1]))
        }
        // Row/token-per-CTA 256-thread (scalars[0] = n_tokens / rows / m / n_rows / blk_size)
        "laminar_attn_res_mix_bf16"
        | "laminar_argmax_f32"
        | "laminar_topk_f32_i32"
        | "laminar_sample_topkp_dflash_f32"
        | "laminar_quant_act_nvfp4"
        | "laminar_quant_act_fp8_e4m3"
        | "laminar_dflash_topk_vocab"
        | "laminar_moe_router_softmax_topk"
        | "laminar_moe_router_group_topk"
        | "laminar_softmax2d_spatial_f32"
        | "laminar_mhc_pre_rmsnorm_bf16"
        | "laminar_ihc_pre_mix_bf16"
        | "laminar_dfly_mtp_fusion_bf16"
        | "laminar_dfly_slot_scale_residual_bf16" => Some(([u(0)?, 1, 1], [256, 1, 1])),
        // Single-CTA 256-thread deterministic unique-expert CSR grouping
        "laminar_moe_csr_group_u32" => Some(([1, 1, 1], [256, 1, 1])),
        // Routed expert dense Gate+Up+SwiGLU & W1+Act:
        // scalars = [num_tokens, topk, hidden/latent_dim, inter/hidden_dim, ...]
        "laminar_moe_bf16_gate_up_swiglu"
        | "laminar_moe_nvfp4_gate_up_swiglu"
        | "laminar_moe_nvfp4_pe_gate_up_swiglu"
        | "laminar_moe_mxfp4_gate_up_swiglu"
        | "laminar_moe_bf16_w1_relu2"
        | "laminar_moe_nvfp4_w1_relu2"
        | "laminar_moe_nvfp4_w1_act"
        | "laminar_moe_mxfp4_w1_act"
        | "laminar_moe_int4_g128_gate_up_swiglu_bf16" => {
            Some(([u(3)?.div_ceil(4), u(1)?, u(0)?], [128, 1, 1]))
        }
        // Routed expert dense Down+Combine: scalars = [num_tokens, topk, latent_dim, hidden_dim, ...]
        "laminar_moe_bf16_down_combine"
        | "laminar_moe_nvfp4_w2_combine"
        | "laminar_moe_mxfp4_w2_combine"
        | "laminar_moe_nvfp4_pe_w2_combine"
        | "laminar_moe_int4_g128_down_combine_bf16" => {
            Some(([u(2)?.div_ceil(4), u(0)?, 1], [128, 1, 1]))
        }
        // 32-thread warp-per-(row, expert) router GEMM: scalars = [m, n, k], grid = [n, m, 1]
        "laminar_moe_router_gemm_bf16_f32" => Some(([u(1)?, u(0)?, 1], [32, 1, 1])),
        // 32-thread 2D FWHT256: scalars = [rows, k], grid = [k / 256, rows, 1]
        "laminar_fwht256_bf16_to_f32" | "laminar_fwht256_bf16" => {
            Some(([u(1)? / 256, u(0)?, 1], [32, 1, 1]))
        }
        // 64-thread row-per-CTA
        "laminar_mhc_sinkhorn_f32" | "laminar_quant_pack_nvfp4_b16_bf16" => {
            Some(([u(0)?, 1, 1], [64, 1, 1]))
        }
        // 128-thread token/group-per-CTA
        "laminar_moe_router_sigmoid_bias_topk" | "laminar_compressed_indexer_key_pool_f32" => {
            Some(([u(0)?, 1, 1], [128, 1, 1]))
        }
        // mHC & stream ops: [n_tokens, num_streams, dim, ...]
        "laminar_mhc_mix_bf16" | "laminar_gated_stream_inject_bf16" => {
            Some(([u(0)?, u(1)?, 1], [256, 1, 1]))
        }
        "laminar_mhc_pre_bf16" => Some(([u(2)?.div_ceil(256), u(0)?, 1], [256, 1, 1])),
        "laminar_mhc_post_bf16" => Some(([u(2)?.div_ceil(256), u(1)?, u(0)?], [256, 1, 1])),
        // Conv1d & Mamba-2 SSM
        "laminar_conv1d_short_bf16" | "laminar_mamba2_conv1d_silu" => {
            Some(([u(1)?.div_ceil(256), 1, 1], [256, 1, 1]))
        }
        "laminar_mamba2_ssd_scan" => Some(([u(2)?.div_ceil(4), u(1)?, 1], [128, 1, 1])),
        "laminar_mamba_rmsnorm_gated_bf16" | "laminar_ihc_post_inject_bf16" => {
            Some(([u(1)?, u(0)?, 1], [256, 1, 1]))
        }
        // GEMMs
        "laminar_gemm_bf16" => Some(([u(1)?.div_ceil(16), u(0)?.div_ceil(16), 1], [128, 1, 1])),
        "laminar_gemm_bf16_small_n" => {
            Some(([u(1)?.div_ceil(4), u(0)?.div_ceil(2), 1], [256, 1, 1]))
        }
        "laminar_gemm_fp8_b32_ue8m0_bf16" => {
            Some(([u(1)?.div_ceil(4), u(0)?.div_ceil(8), 1], [128, 1, 1]))
        }
        "laminar_gemm_fp8_b128_bf16" | "laminar_gemm_int4_g128_bf16" => {
            Some(([u(1)?.div_ceil(4), u(0)?, 1], [128, 1, 1]))
        }
        // DFlash-2
        "laminar_dflash_attn_bf16" => Some(([u(3)?, u(1)?, 1], [128, 1, 1])),
        "laminar_dflash_conv_apply" | "laminar_dflash_pack_taps" => {
            Some(([u(1)?.div_ceil(256), u(0)?, 1], [256, 1, 1]))
        }
        "laminar_dflash_selector_score" => Some(([u(2)?, u(1)?, 1], [256, 1, 1])),
        "laminar_dflash_qk_norm_rope_kv_append" => {
            let n_toks = u(1)?;
            let n_q = u(2)?;
            let n_kv = u(3)?;
            let head_dim = u(4)?;
            let do_q = u(8)?;
            let gx = if do_q != 0 { n_q + n_kv } else { n_kv };
            Some(([gx, n_toks, 1], [(head_dim / 2).max(1), 1, 1]))
        }
        // Attention & RoPE
        "laminar_gqa_attn_bf16" | "laminar_gqa_attn_sink_bf16" => {
            Some(([u(2)?, u(1)?, 1], [128, 1, 1]))
        }
        "laminar_gqa_attn_bf16_batched"
        | "laminar_sparse_kv_attn_sink_bf16"
        | "laminar_sparse_kv_attn_sink_nvfp4"
        | "laminar_compressed_indexer_group_score_f32"
        | "laminar_mla_sparse_kv_share_attn_sink_bf16" => Some(([u(1)?, u(0)?, 1], [128, 1, 1])),
        "laminar_gqa_attn_bf16_splitk" => Some(([u(2)?, u(1)?, u(9)?], [128, 1, 1])),
        "laminar_gqa_attn_bf16_batched_splitk" => Some(([u(1)?, u(0)?, u(8)?], [128, 1, 1])),
        "laminar_gqa_attn_nvfp4_splitk" => Some(([u(2)?, u(1)?, u(6)?], [128, 1, 1])),
        "laminar_gqa_attn_nvfp4_splitk_batched" => Some(([u(1)?, u(0)?, u(5)?], [128, 1, 1])),
        "laminar_gqa_attn_splitk_reduce" => {
            let n_toks = u(0)?;
            let n_q = u(1)?;
            let head_dim = u(2)?;
            Some(([n_q, n_toks, 1], [head_dim.max(1), 1, 1]))
        }
        "laminar_indexer_score_bf16" => Some(([u(3)?, u(0)?, 1], [128, 1, 1])),
        "laminar_rope_interleaved_partial_bf16" => Some(([u(1)?, u(0)?, 1], [64, 1, 1])),
        "laminar_qk_norm_rope_kv_append_bf16" => {
            let n_toks = u(1)?;
            let n_q = u(2)?;
            let n_kv = u(3)?;
            let head_dim = u(4)?;
            Some(([n_q + n_kv, n_toks, 1], [(head_dim / 2).max(1), 1, 1]))
        }
        "laminar_qk_norm_rope_kv_append_bf16_batched" => {
            let batch = u(0)?;
            let n_q = u(1)?;
            let n_kv = u(2)?;
            let head_dim = u(3)?;
            Some(([n_q + n_kv, batch, 1], [(head_dim / 2).max(1), 1, 1]))
        }
        "laminar_qk_norm_kv_append_nvfp4" => {
            let n_toks = u(1)?;
            let n_q = u(2)?;
            let n_kv = u(3)?;
            let head_dim = u(4)?;
            Some(([n_q + n_kv, n_toks, 1], [head_dim.max(1), 1, 1]))
        }
        "laminar_qk_norm_kv_append_nvfp4_batched" => {
            let batch = u(0)?;
            let n_q = u(1)?;
            let n_kv = u(2)?;
            let head_dim = u(3)?;
            Some(([n_q + n_kv, batch, 1], [head_dim.max(1), 1, 1]))
        }
        _ => None,
    }
}

/// Evaluates any of the 42 canonical `BlockIr` kernels via the cached slot-compiled interpreter.
///
/// # Errors
/// Returns an error if `symbol` is not a canonical `BlockIr` kernel or if execution fails.
pub fn eval_canonical_block_ir(
    symbol: &str,
    bufs: &mut [&mut [u8]],
    scalars: &[EvalScalar],
    prec: EvalPrecision,
) -> anyhow::Result<()> {
    let compiled = canonical_compiled_block_kernel(symbol)
        .with_context(|| format!("canonical BlockKernel `{symbol}` not found in BlockIr cache"))?;
    let (grid, block) = canonical_block_launch(symbol, scalars).with_context(|| {
        format!("cannot derive launch geometry for canonical BlockKernel `{symbol}`")
    })?;
    eval_compiled_block_ir(compiled, bufs, scalars, grid, block, prec)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dsl::lower_to_block_ir::BLOCK_IR_CANONICAL_KERNEL_NAMES;

    #[test]
    fn all_42_canonical_block_kernels_compile_into_slot_ir() {
        for name in BLOCK_IR_CANONICAL_KERNEL_NAMES {
            let compiled = canonical_compiled_block_kernel(name);
            assert!(
                compiled.is_some(),
                "canonical BlockKernel `{name}` failed to compile into CompiledBlockKernel"
            );
        }
        assert_eq!(
            canonical_compiled_cache().len(),
            BLOCK_IR_CANONICAL_KERNEL_NAMES.len()
        );
    }
}
