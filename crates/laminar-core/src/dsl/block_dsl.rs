//! Ergonomic Rust Builder DSL over Laminar's [`BlockIr`](super::block_ir).
//!
//! Provides operator-overloaded arithmetic/bitwise expressions (`+`, `-`, `*`, `/`, `%`, `&`,
//! `|`, `^`, `<<`, `>>`, unary `-`, `!`), chainable math/codec/cast combinators (`.silu()`,
//! `.exp()`, `.rsqrt()`, `.bf16_to_f32()`, `.f32_to_bf16()`, ...), concise [`BlockStmt`] and
//! [`LaneStmt`] constructors, and high-level kernel combinators (`elementwise_1d`,
//! `row_reduce_1d`, `grid_stride_for`).
//!
//! All helpers construct standard [`BlockKernel`] trees verified by Laminar's 4 deterministic
//! `BlockIr` passes with zero runtime overhead.

use std::collections::BTreeSet;
use std::ops::{Add, BitAnd, BitOr, BitXor, Div, Mul, Neg, Not, Rem, Shl, Shr, Sub};

use crate::dsl::{
    abi::KernelAbi,
    block_ir::{
        AlignProof, AtomicOp, BlockBinaryOp, BlockBuiltin, BlockExpr, BlockKernel, BlockReduceOp,
        BlockStmt, BlockType, BlockUnaryOp, CodecConvertOp, ForStep, LaneStmt, LaunchGeometry,
        MemSpace, MmaSourceKind, MmaTailGuard, MmaTileOp, ScalarType, SharedAlloc, SyncKind,
        SyncOp, SyncScope, SynthesizedBarrier, TileMmaCompute,
    },
    memory_model::AccessScope,
    schedule::PdlPolicy,
};

/// Alias for [`BlockExpr`] when writing ergonomic DSL kernel builders.
pub type Expr = BlockExpr;

// ============================================================================
// Operator Overloading on BlockExpr & &BlockExpr
// ============================================================================

macro_rules! impl_block_binop {
    ($trait_name:ident, $method:ident, $op:expr) => {
        impl $trait_name<BlockExpr> for BlockExpr {
            type Output = BlockExpr;

            #[inline]
            fn $method(self, rhs: BlockExpr) -> BlockExpr {
                self.bin($op, rhs)
            }
        }

        impl $trait_name<&BlockExpr> for BlockExpr {
            type Output = BlockExpr;

            #[inline]
            fn $method(self, rhs: &BlockExpr) -> BlockExpr {
                self.bin($op, rhs.clone())
            }
        }

        impl $trait_name<BlockExpr> for &BlockExpr {
            type Output = BlockExpr;

            #[inline]
            fn $method(self, rhs: BlockExpr) -> BlockExpr {
                self.clone().bin($op, rhs)
            }
        }

        impl $trait_name<&BlockExpr> for &BlockExpr {
            type Output = BlockExpr;

            #[inline]
            fn $method(self, rhs: &BlockExpr) -> BlockExpr {
                self.clone().bin($op, rhs.clone())
            }
        }
    };
}

impl_block_binop!(Add, add, BlockBinaryOp::Add);
impl_block_binop!(Sub, sub, BlockBinaryOp::Sub);
impl_block_binop!(Mul, mul, BlockBinaryOp::Mul);
impl_block_binop!(Div, div, BlockBinaryOp::Div);
impl_block_binop!(Rem, rem, BlockBinaryOp::Rem);
impl_block_binop!(BitAnd, bitand, BlockBinaryOp::BitAnd);
impl_block_binop!(BitOr, bitor, BlockBinaryOp::BitOr);
impl_block_binop!(BitXor, bitxor, BlockBinaryOp::BitXor);
impl_block_binop!(Shl, shl, BlockBinaryOp::Shl);
impl_block_binop!(Shr, shr, BlockBinaryOp::Shr);

impl Neg for BlockExpr {
    type Output = Self;

    #[inline]
    fn neg(self) -> Self {
        self.unary(BlockUnaryOp::Neg)
    }
}

impl Neg for &BlockExpr {
    type Output = BlockExpr;

    #[inline]
    fn neg(self) -> BlockExpr {
        self.clone().unary(BlockUnaryOp::Neg)
    }
}

impl Not for BlockExpr {
    type Output = Self;

    #[inline]
    fn not(self) -> Self {
        self.unary(BlockUnaryOp::Not)
    }
}

impl Not for &BlockExpr {
    type Output = BlockExpr;

    #[inline]
    fn not(self) -> BlockExpr {
        self.clone().unary(BlockUnaryOp::Not)
    }
}

// ============================================================================
// Chainable Math, Comparison, Cast & Codec Combinators on BlockExpr
// ============================================================================

impl BlockExpr {
    /// Floating-point absolute value (`fabs`).
    #[must_use]
    pub fn abs(self) -> Self {
        self.unary(BlockUnaryOp::Abs)
    }

    /// Square root (`sqrt`).
    #[must_use]
    pub fn sqrt(self) -> Self {
        self.unary(BlockUnaryOp::Sqrt)
    }

    /// Reciprocal square root (`rsqrt`).
    #[must_use]
    pub fn rsqrt(self) -> Self {
        self.unary(BlockUnaryOp::Rsqrt)
    }

    /// Natural exponential (`exp`).
    #[must_use]
    pub fn exp(self) -> Self {
        self.unary(BlockUnaryOp::Exp)
    }
    /// Fast FMA-polynomial base-2 exponential (`2^x`).
    #[must_use]
    pub fn fast_exp2(self) -> Self {
        self.unary(BlockUnaryOp::FastExp2)
    }

    /// Natural logarithm (`log`).
    #[must_use]
    pub fn log(self) -> Self {
        self.unary(BlockUnaryOp::Log)
    }

    /// Hyperbolic tangent (`tanh`).
    #[must_use]
    pub fn tanh(self) -> Self {
        self.unary(BlockUnaryOp::Tanh)
    }

    /// Logistic sigmoid (`1 / (1 + exp(-x))`).
    #[must_use]
    pub fn sigmoid(self) -> Self {
        self.unary(BlockUnaryOp::Sigmoid)
    }

    /// SiLU / Swish activation (`x * sigmoid(x)`).
    #[must_use]
    pub fn silu(self) -> Self {
        self.unary(BlockUnaryOp::Silu)
    }

    /// Floor (`floor`).
    #[must_use]
    pub fn floor(self) -> Self {
        self.unary(BlockUnaryOp::Floor)
    }

    /// Ceiling (`ceil`).
    #[must_use]
    pub fn ceil(self) -> Self {
        self.unary(BlockUnaryOp::Ceil)
    }

    /// Round to nearest even (`rint`).
    #[must_use]
    pub fn round_even(self) -> Self {
        self.unary(BlockUnaryOp::RoundEven)
    }

    /// Sine (`sin`).
    #[must_use]
    pub fn sin(self) -> Self {
        self.unary(BlockUnaryOp::Sin)
    }

    /// Cosine (`cos`).
    #[must_use]
    pub fn cos(self) -> Self {
        self.unary(BlockUnaryOp::Cos)
    }

    /// Binary maximum (`max(self, other)`).
    #[must_use]
    pub fn max(self, other: Self) -> Self {
        self.bin(BlockBinaryOp::Max, other)
    }

    /// Binary minimum (`min(self, other)`).
    #[must_use]
    pub fn min(self, other: Self) -> Self {
        self.bin(BlockBinaryOp::Min, other)
    }

    /// Clamps `self` to `[lo, hi]` via `self.max(lo).min(hi)`.
    #[must_use]
    pub fn clamp(self, lo: Self, hi: Self) -> Self {
        self.max(lo).min(hi)
    }

    /// Exponentiation (`pow(self, exp)`).
    #[must_use]
    pub fn pow(self, exp: Self) -> Self {
        self.bin(BlockBinaryOp::Pow, exp)
    }

    /// Equality comparison (`self == other`).
    #[must_use]
    pub fn eq_val(self, other: Self) -> Self {
        self.bin(BlockBinaryOp::Eq, other)
    }

    /// Inequality comparison (`self != other`).
    #[must_use]
    pub fn ne_val(self, other: Self) -> Self {
        self.bin(BlockBinaryOp::Ne, other)
    }

    /// Less-than comparison (`self < other`).
    #[must_use]
    pub fn lt(self, other: Self) -> Self {
        self.bin(BlockBinaryOp::Lt, other)
    }

    /// Less-than-or-equal comparison (`self <= other`).
    #[must_use]
    pub fn le(self, other: Self) -> Self {
        self.bin(BlockBinaryOp::Le, other)
    }

    /// Greater-than comparison (`self > other`).
    #[must_use]
    pub fn gt(self, other: Self) -> Self {
        self.bin(BlockBinaryOp::Gt, other)
    }

    /// Greater-than-or-equal comparison (`self >= other`).
    #[must_use]
    pub fn ge(self, other: Self) -> Self {
        self.bin(BlockBinaryOp::Ge, other)
    }

    /// Logical AND (`self && other`).
    #[must_use]
    pub fn and(self, other: Self) -> Self {
        self.bin(BlockBinaryOp::And, other)
    }

    /// Logical OR (`self || other`).
    #[must_use]
    pub fn or(self, other: Self) -> Self {
        self.bin(BlockBinaryOp::Or, other)
    }

    /// BF16 -> F32 codec conversion.
    #[must_use]
    pub fn bf16_to_f32(self) -> Self {
        self.codec(CodecConvertOp::Bf16ToF32)
    }

    /// F32 -> BF16 codec conversion.
    #[must_use]
    pub fn f32_to_bf16(self) -> Self {
        self.codec(CodecConvertOp::F32ToBf16)
    }

    /// F16 -> F32 codec conversion.
    #[must_use]
    pub fn f16_to_f32(self) -> Self {
        self.codec(CodecConvertOp::F16ToF32)
    }

    /// F32 -> F16 codec conversion.
    #[must_use]
    pub fn f32_to_f16(self) -> Self {
        self.codec(CodecConvertOp::F32ToF16)
    }

    /// FP8 E4M3 -> F32 codec conversion.
    #[must_use]
    pub fn e4m3_to_f32(self) -> Self {
        self.codec(CodecConvertOp::E4m3ToF32)
    }

    /// F32 -> FP8 E4M3 codec conversion.
    #[must_use]
    pub fn f32_to_e4m3(self) -> Self {
        self.codec(CodecConvertOp::F32ToE4m3)
    }

    /// FP4 E2M1 nibble -> F32 codec conversion.
    #[must_use]
    pub fn e2m1_to_f32(self) -> Self {
        self.codec(CodecConvertOp::E2m1NibbleToF32)
    }

    /// F32 -> FP4 E2M1 nibble codec conversion.
    #[must_use]
    pub fn f32_to_e2m1(self) -> Self {
        self.codec(CodecConvertOp::F32ToE2m1Nibble)
    }

    /// UE8M0 exponent -> F32 codec conversion.
    #[must_use]
    pub fn ue8m0_to_f32(self) -> Self {
        self.codec(CodecConvertOp::Ue8m0ToF32)
    }

    /// Bitwise `f32` -> `u32` bitcast.
    #[must_use]
    pub fn f32_bits_to_u32(self) -> Self {
        self.codec(CodecConvertOp::F32BitsToU32)
    }

    /// Bitwise `u32` -> `f32` bitcast.
    #[must_use]
    pub fn u32_bits_to_f32(self) -> Self {
        self.codec(CodecConvertOp::U32BitsToF32)
    }

    /// Monotone order-preserving `f32` -> `u32` radix sort key.
    #[must_use]
    pub fn f32_to_ordered_u32(self) -> Self {
        self.codec(CodecConvertOp::F32ToOrderedU32)
    }

    /// Numeric cast to `u64`.
    #[must_use]
    pub fn to_u64(self) -> Self {
        self.cast(ScalarType::U64)
    }

    /// Numeric cast to `u32`.
    #[must_use]
    pub fn to_u32(self) -> Self {
        self.cast(ScalarType::U32)
    }

    /// Numeric cast to `i32`.
    #[must_use]
    pub fn to_i32(self) -> Self {
        self.cast(ScalarType::I32)
    }

    /// Numeric cast to `i64`.
    #[must_use]
    pub fn to_i64(self) -> Self {
        self.cast(ScalarType::I64)
    }

    /// Numeric cast to `f32`.
    #[must_use]
    pub fn to_f32(self) -> Self {
        self.cast(ScalarType::F32)
    }

    /// Numeric cast to `u8`.
    #[must_use]
    pub fn to_u8(self) -> Self {
        self.cast(ScalarType::U8)
    }

    /// Numeric cast to `u16`.
    #[must_use]
    pub fn to_u16(self) -> Self {
        self.cast(ScalarType::U16)
    }
}

// ============================================================================
// Free Expression Constructors
// ============================================================================

/// Local variable or ABI parameter reference.
#[must_use]
pub fn var(name: impl Into<String>) -> BlockExpr {
    BlockExpr::var(name)
}

/// F32 literal.
#[must_use]
pub fn f32_lit(v: f32) -> BlockExpr {
    BlockExpr::f32_lit(v)
}

/// F16 literal.
#[must_use]
pub const fn f16_lit(v: f64) -> BlockExpr {
    BlockExpr::f16_lit(v)
}

/// U32 literal.
#[must_use]
pub const fn u32_lit(v: u32) -> BlockExpr {
    BlockExpr::u32_lit(v)
}

/// I32 literal.
#[must_use]
pub const fn i32_lit(v: i32) -> BlockExpr {
    BlockExpr::i32_lit(v)
}

/// U64 literal.
#[must_use]
pub const fn u64_lit(v: u64) -> BlockExpr {
    BlockExpr::u64_lit(v)
}

/// U8 literal.
#[must_use]
pub const fn u8_lit(v: u8) -> BlockExpr {
    BlockExpr::UIntLit(v as u64, ScalarType::U8)
}

/// Boolean literal.
#[must_use]
pub const fn bool_lit(v: bool) -> BlockExpr {
    BlockExpr::BoolLit(v)
}

/// `threadIdx.x`
#[must_use]
pub const fn tid_x() -> BlockExpr {
    BlockExpr::Builtin(BlockBuiltin::ThreadIdxX)
}

/// `threadIdx.y`
#[must_use]
pub const fn tid_y() -> BlockExpr {
    BlockExpr::Builtin(BlockBuiltin::ThreadIdxY)
}

/// `threadIdx.z`
#[must_use]
pub const fn tid_z() -> BlockExpr {
    BlockExpr::Builtin(BlockBuiltin::ThreadIdxZ)
}

/// `blockIdx.x`
#[must_use]
pub const fn bid_x() -> BlockExpr {
    BlockExpr::Builtin(BlockBuiltin::BlockIdxX)
}

/// `blockIdx.y`
#[must_use]
pub const fn bid_y() -> BlockExpr {
    BlockExpr::Builtin(BlockBuiltin::BlockIdxY)
}

/// `blockIdx.z`
#[must_use]
pub const fn bid_z() -> BlockExpr {
    BlockExpr::Builtin(BlockBuiltin::BlockIdxZ)
}

/// `blockDim.x`
#[must_use]
pub const fn bdim_x() -> BlockExpr {
    BlockExpr::Builtin(BlockBuiltin::BlockDimX)
}

/// `gridDim.x`
#[must_use]
pub const fn gdim_x() -> BlockExpr {
    BlockExpr::Builtin(BlockBuiltin::GridDimX)
}

/// `gridDim.y`
#[must_use]
pub const fn gdim_y() -> BlockExpr {
    BlockExpr::Builtin(BlockBuiltin::GridDimY)
}

/// `warp_id` (`threadIdx.x >> 5`)
#[must_use]
pub const fn warp_id() -> BlockExpr {
    BlockExpr::Builtin(BlockBuiltin::WarpId)
}

/// `lane_id` (`threadIdx.x & 31`)
#[must_use]
pub const fn lane_id() -> BlockExpr {
    BlockExpr::Builtin(BlockBuiltin::LaneId)
}

/// Fused multiply-add (`a * b + c`).
#[must_use]
pub fn fma(a: BlockExpr, b: BlockExpr, c: BlockExpr) -> BlockExpr {
    BlockExpr::fma(a, b, c)
}

/// Branchless ternary select (`cond ? then_val : else_val`).
#[must_use]
pub fn select(cond: BlockExpr, then_val: BlockExpr, else_val: BlockExpr) -> BlockExpr {
    BlockExpr::select(cond, then_val, else_val)
}

/// Intra-warp reduction expression.
#[must_use]
pub fn warp_reduce(op: BlockReduceOp, value: BlockExpr) -> BlockExpr {
    BlockExpr::WarpReduce {
        op,
        value: Box::new(value),
    }
}

/// Intra-warp sum reduction expression.
#[must_use]
pub fn warp_reduce_sum(value: BlockExpr) -> BlockExpr {
    warp_reduce(BlockReduceOp::Sum, value)
}

/// Intra-warp max reduction expression.
#[must_use]
pub fn warp_reduce_max(value: BlockExpr) -> BlockExpr {
    warp_reduce(BlockReduceOp::Max, value)
}

/// Intra-warp min reduction expression.
#[must_use]
pub fn warp_reduce_min(value: BlockExpr) -> BlockExpr {
    warp_reduce(BlockReduceOp::Min, value)
}

/// Intra-warp XOR butterfly shuffle expression.
#[must_use]
pub fn warp_shfl_xor(value: BlockExpr, mask: BlockExpr) -> BlockExpr {
    BlockExpr::WarpShuffleXor {
        value: Box::new(value),
        mask: Box::new(mask),
    }
}

/// Loads a BF16 global element and decodes it to F32.
#[must_use]
pub fn load_bf16(buf: impl Into<String>, idx: BlockExpr) -> BlockExpr {
    BlockExpr::load_global(buf, ScalarType::Bf16, idx).bf16_to_f32()
}

/// Loads a raw BF16 global element without F32 conversion.
#[must_use]
pub fn load_bf16_raw(buf: impl Into<String>, idx: BlockExpr) -> BlockExpr {
    BlockExpr::load_global(buf, ScalarType::Bf16, idx)
}

/// Loads an F16 global element and decodes it to F32.
#[must_use]
pub fn load_f16(buf: impl Into<String>, idx: BlockExpr) -> BlockExpr {
    BlockExpr::load_global(buf, ScalarType::F16, idx).f16_to_f32()
}

/// Loads a raw F16 global element without F32 conversion.
#[must_use]
pub fn load_f16_raw(buf: impl Into<String>, idx: BlockExpr) -> BlockExpr {
    BlockExpr::load_global(buf, ScalarType::F16, idx)
}

/// Loads an F32 global element.
#[must_use]
pub fn load_f32(buf: impl Into<String>, idx: BlockExpr) -> BlockExpr {
    BlockExpr::load_global(buf, ScalarType::F32, idx)
}

/// Loads a U32 global element.
#[must_use]
pub fn load_u32(buf: impl Into<String>, idx: BlockExpr) -> BlockExpr {
    BlockExpr::load_global(buf, ScalarType::U32, idx)
}

/// Loads an I32 global element.
#[must_use]
pub fn load_i32(buf: impl Into<String>, idx: BlockExpr) -> BlockExpr {
    BlockExpr::load_global(buf, ScalarType::I32, idx)
}

/// Loads a U8 global element.
#[must_use]
pub fn load_u8(buf: impl Into<String>, idx: BlockExpr) -> BlockExpr {
    BlockExpr::load_global(buf, ScalarType::U8, idx)
}

/// Loads an FP8 E4M3 byte and decodes it to F32.
#[must_use]
pub fn load_e4m3(buf: impl Into<String>, idx: BlockExpr) -> BlockExpr {
    BlockExpr::load_global(buf, ScalarType::U8, idx).e4m3_to_f32()
}

/// Loads a UE8M0 scale byte and decodes it to F32.
#[must_use]
pub fn load_ue8m0(buf: impl Into<String>, idx: BlockExpr) -> BlockExpr {
    BlockExpr::load_global(buf, ScalarType::U8, idx).ue8m0_to_f32()
}

/// Loads a scalar global element of arbitrary [`ScalarType`].
#[must_use]
pub fn load_global(buf: impl Into<String>, elem_ty: ScalarType, idx: BlockExpr) -> BlockExpr {
    BlockExpr::load_global(buf, elem_ty, idx)
}

/// Loads a shared-memory scalar element.
#[must_use]
pub fn load_shared(
    buf: impl Into<String>,
    elem_ty: ScalarType,
    idx: BlockExpr,
    scope: AccessScope,
) -> BlockExpr {
    BlockExpr::load_shared(buf, elem_ty, idx, scope)
}

/// Loads an F32 shared-memory element.
#[must_use]
pub fn load_shared_f32(buf: impl Into<String>, idx: BlockExpr, scope: AccessScope) -> BlockExpr {
    BlockExpr::load_shared(buf, ScalarType::F32, idx, scope)
}

/// Loads a U32 shared-memory element.
#[must_use]
pub fn load_shared_u32(buf: impl Into<String>, idx: BlockExpr, scope: AccessScope) -> BlockExpr {
    BlockExpr::load_shared(buf, ScalarType::U32, idx, scope)
}

/// Loads an I32 shared-memory element.
#[must_use]
pub fn load_shared_i32(buf: impl Into<String>, idx: BlockExpr, scope: AccessScope) -> BlockExpr {
    BlockExpr::load_shared(buf, ScalarType::I32, idx, scope)
}

/// Loads a thread-private local array element.
#[must_use]
pub fn load_local(buf: impl Into<String>, elem_ty: ScalarType, idx: BlockExpr) -> BlockExpr {
    BlockExpr::load_local(buf, elem_ty, idx)
}

/// Loads an F32 thread-private local array element.
#[must_use]
pub fn load_local_f32(buf: impl Into<String>, idx: BlockExpr) -> BlockExpr {
    BlockExpr::load_local(buf, ScalarType::F32, idx)
}

/// Loads a U32 thread-private local array element.
#[must_use]
pub fn load_local_u32(buf: impl Into<String>, idx: BlockExpr) -> BlockExpr {
    BlockExpr::load_local(buf, ScalarType::U32, idx)
}

/// Loads a U8 thread-private local array element.
#[must_use]
pub fn load_local_u8(buf: impl Into<String>, idx: BlockExpr) -> BlockExpr {
    BlockExpr::load_local(buf, ScalarType::U8, idx)
}

// ============================================================================
// BlockStmt Constructors
// ============================================================================

/// Declares a scalar local variable at CTA level.
#[must_use]
pub fn let_scalar(name: impl Into<String>, ty: ScalarType, expr: BlockExpr) -> BlockStmt {
    BlockStmt::Let {
        name: name.into(),
        ty: BlockType::scalar(ty),
        expr,
    }
}

/// Declares an `f32` local variable at CTA level.
#[must_use]
pub fn let_f32(name: impl Into<String>, expr: BlockExpr) -> BlockStmt {
    let_scalar(name, ScalarType::F32, expr)
}

/// Declares a `u32` local variable at CTA level.
#[must_use]
pub fn let_u32(name: impl Into<String>, expr: BlockExpr) -> BlockStmt {
    let_scalar(name, ScalarType::U32, expr)
}

/// Declares a `u64` local variable at CTA level.
#[must_use]
pub fn let_u64(name: impl Into<String>, expr: BlockExpr) -> BlockStmt {
    let_scalar(name, ScalarType::U64, expr)
}

/// Declares an `i32` local variable at CTA level.
#[must_use]
pub fn let_i32(name: impl Into<String>, expr: BlockExpr) -> BlockStmt {
    let_scalar(name, ScalarType::I32, expr)
}

/// Declares a `bool` local variable at CTA level.
#[must_use]
pub fn let_bool(name: impl Into<String>, expr: BlockExpr) -> BlockStmt {
    let_scalar(name, ScalarType::Bool, expr)
}

/// Declares a `u8` local variable at CTA level.
#[must_use]
pub fn let_u8(name: impl Into<String>, expr: BlockExpr) -> BlockStmt {
    let_scalar(name, ScalarType::U8, expr)
}

/// Declares an `f16` local variable at CTA level.
#[must_use]
pub fn let_f16(name: impl Into<String>, expr: BlockExpr) -> BlockStmt {
    let_scalar(name, ScalarType::F16, expr)
}

/// Declares a `bf16` local variable at CTA level.
#[must_use]
pub fn let_bf16(name: impl Into<String>, expr: BlockExpr) -> BlockStmt {
    let_scalar(name, ScalarType::Bf16, expr)
}

/// Declares a packed vector local variable at CTA level.
#[must_use]
pub fn let_vec(name: impl Into<String>, elem: ScalarType, lanes: u8, expr: BlockExpr) -> BlockStmt {
    BlockStmt::Let {
        name: name.into(),
        ty: BlockType::Vector { elem, lanes },
        expr,
    }
}

/// Declares a thread-private fixed-size local array at CTA level.
#[must_use]
pub fn local_array(name: impl Into<String>, elem_ty: ScalarType, len: usize) -> BlockStmt {
    BlockStmt::LocalArray {
        name: name.into(),
        elem_ty,
        len,
    }
}

/// Assigns to an existing local variable at CTA level.
#[must_use]
pub fn assign(name: impl Into<String>, expr: BlockExpr) -> BlockStmt {
    BlockStmt::Assign {
        name: name.into(),
        expr,
    }
}

/// Adds `rhs` into an existing local variable (`name = name + rhs`) at CTA level.
#[must_use]
pub fn add_assign(name: &str, rhs: BlockExpr) -> BlockStmt {
    assign(name, var(name) + rhs)
}

/// Accumulates `a * b` into an existing local variable (`name = fma(a, b, name)`) at CTA level.
#[must_use]
pub fn fma_assign(name: &str, a: BlockExpr, b: BlockExpr) -> BlockStmt {
    assign(name, fma(a, b, var(name)))
}

/// Stores a scalar value to global memory at CTA level.
#[must_use]
pub fn store_global(
    buf: impl Into<String>,
    elem_ty: ScalarType,
    index: BlockExpr,
    value: BlockExpr,
) -> BlockStmt {
    BlockStmt::Store {
        space: MemSpace::Global,
        buf: buf.into(),
        elem_ty,
        index,
        value,
        scope: AccessScope::CrossWarp,
        align: AlignProof::Unaligned,
    }
}

/// Encodes an F32 value to BF16 and stores it to global memory at CTA level.
#[must_use]
pub fn store_bf16(buf: impl Into<String>, index: BlockExpr, f32_val: BlockExpr) -> BlockStmt {
    store_global(buf, ScalarType::Bf16, index, f32_val.f32_to_bf16())
}

/// Stores a raw BF16 value to global memory at CTA level.
#[must_use]
pub fn store_bf16_raw(buf: impl Into<String>, index: BlockExpr, value: BlockExpr) -> BlockStmt {
    store_global(buf, ScalarType::Bf16, index, value)
}

/// Encodes an F32 value to F16 and stores it to global memory at CTA level.
#[must_use]
pub fn store_f16(buf: impl Into<String>, index: BlockExpr, f32_val: BlockExpr) -> BlockStmt {
    store_global(buf, ScalarType::F16, index, f32_val.f32_to_f16())
}

/// Stores an I32 value to global memory at CTA level.
#[must_use]
pub fn store_i32(buf: impl Into<String>, index: BlockExpr, value: BlockExpr) -> BlockStmt {
    store_global(buf, ScalarType::I32, index, value)
}

/// Stores an F32 value to global memory at CTA level.
#[must_use]
pub fn store_f32(buf: impl Into<String>, index: BlockExpr, value: BlockExpr) -> BlockStmt {
    store_global(buf, ScalarType::F32, index, value)
}

/// Stores a U32 value to global memory at CTA level.
#[must_use]
pub fn store_u32(buf: impl Into<String>, index: BlockExpr, value: BlockExpr) -> BlockStmt {
    store_global(buf, ScalarType::U32, index, value)
}

/// Stores a U8 value to global memory at CTA level.
#[must_use]
pub fn store_u8(buf: impl Into<String>, index: BlockExpr, value: BlockExpr) -> BlockStmt {
    store_global(buf, ScalarType::U8, index, value)
}

/// Stores a scalar value to shared memory at CTA level.
#[must_use]
pub fn store_shared(
    buf: impl Into<String>,
    elem_ty: ScalarType,
    index: BlockExpr,
    value: BlockExpr,
    scope: AccessScope,
) -> BlockStmt {
    BlockStmt::Store {
        space: MemSpace::Shared,
        buf: buf.into(),
        elem_ty,
        index,
        value,
        scope,
        align: AlignProof::Unaligned,
    }
}

/// Stores an F32 value to shared memory at CTA level.
#[must_use]
pub fn store_shared_f32(
    buf: impl Into<String>,
    index: BlockExpr,
    value: BlockExpr,
    scope: AccessScope,
) -> BlockStmt {
    store_shared(buf, ScalarType::F32, index, value, scope)
}

/// Stores a U32 value to shared memory at CTA level.
#[must_use]
pub fn store_shared_u32(
    buf: impl Into<String>,
    index: BlockExpr,
    value: BlockExpr,
    scope: AccessScope,
) -> BlockStmt {
    store_shared(buf, ScalarType::U32, index, value, scope)
}

/// Stores an I32 value to shared memory at CTA level.
#[must_use]
pub fn store_shared_i32(
    buf: impl Into<String>,
    index: BlockExpr,
    value: BlockExpr,
    scope: AccessScope,
) -> BlockStmt {
    store_shared(buf, ScalarType::I32, index, value, scope)
}

/// Stores a scalar value to a thread-private local array at CTA level.
#[must_use]
pub fn store_local(
    buf: impl Into<String>,
    elem_ty: ScalarType,
    index: BlockExpr,
    value: BlockExpr,
) -> BlockStmt {
    BlockStmt::Store {
        space: MemSpace::Register,
        buf: buf.into(),
        elem_ty,
        index,
        value,
        scope: AccessScope::DisjointPerLane,
        align: AlignProof::Unaligned,
    }
}

/// CTA-uniform early return (`if (cond) return;`).
#[must_use]
pub const fn early_return_if(cond: BlockExpr) -> BlockStmt {
    BlockStmt::UniformEarlyReturn { cond }
}

/// CTA-wide shared-memory execution and visibility barrier.
#[must_use]
pub const fn sync_cta() -> BlockStmt {
    BlockStmt::Sync(SyncOp::cta_shared())
}

/// Warp-level synchronization barrier.
#[must_use]
pub const fn sync_warp() -> BlockStmt {
    BlockStmt::Sync(SyncOp {
        scope: SyncScope::Warp,
        mem_space: MemSpace::Shared,
        kind: SyncKind::ExecAndMem,
        synthesized: SynthesizedBarrier {
            vulkan_mem: crate::dsl::memory_model::VulkanMemoryBarrier::None,
            metal_flags: crate::dsl::memory_model::MetalMemFlags::None,
            cuda_drain_async_groups: None,
        },
    })
}

/// CTA-wide floating-point block reduction.
#[must_use]
pub fn block_reduce(
    dst: impl Into<String>,
    op: BlockReduceOp,
    value: BlockExpr,
    scratch: impl Into<String>,
    width: u32,
    trailing_barrier: bool,
) -> BlockStmt {
    BlockStmt::BlockReduce {
        dst: dst.into(),
        op,
        value,
        scratch: scratch.into(),
        width,
        trailing_barrier,
    }
}

/// CTA-wide floating-point sum reduction.
#[must_use]
pub fn block_reduce_sum(
    dst: impl Into<String>,
    value: BlockExpr,
    scratch: impl Into<String>,
    width: u32,
    trailing_barrier: bool,
) -> BlockStmt {
    block_reduce(
        dst,
        BlockReduceOp::Sum,
        value,
        scratch,
        width,
        trailing_barrier,
    )
}

/// CTA-wide floating-point max reduction.
#[must_use]
pub fn block_reduce_max(
    dst: impl Into<String>,
    value: BlockExpr,
    scratch: impl Into<String>,
    width: u32,
    trailing_barrier: bool,
) -> BlockStmt {
    block_reduce(
        dst,
        BlockReduceOp::Max,
        value,
        scratch,
        width,
        trailing_barrier,
    )
}

/// CTA-uniform `if / else` statement.
#[must_use]
pub const fn uniform_if(
    cond: BlockExpr,
    then_body: Vec<BlockStmt>,
    else_body: Vec<BlockStmt>,
) -> BlockStmt {
    BlockStmt::UniformIf {
        cond,
        then_body,
        else_body,
    }
}

/// CTA-uniform `if` statement without an `else` branch.
#[must_use]
pub const fn uniform_when(cond: BlockExpr, then_body: Vec<BlockStmt>) -> BlockStmt {
    BlockStmt::UniformIf {
        cond,
        then_body,
        else_body: Vec::new(),
    }
}

/// CTA-uniform `for` loop with arbitrary type and [`ForStep`].
#[must_use]
pub fn uniform_for(
    var_name: impl Into<String>,
    ty: ScalarType,
    start: BlockExpr,
    end: BlockExpr,
    step: ForStep,
    body: Vec<BlockStmt>,
) -> BlockStmt {
    BlockStmt::UniformFor {
        var: var_name.into(),
        ty,
        start,
        end,
        step,
        unroll: None,
        body,
    }
}

/// CTA-uniform `u32` additive `for` loop (`for (u32 v = start; v < end; v += step)`).
#[must_use]
pub fn uniform_for_u32(
    var_name: impl Into<String>,
    start: BlockExpr,
    end: BlockExpr,
    step: BlockExpr,
    body: Vec<BlockStmt>,
) -> BlockStmt {
    uniform_for(
        var_name,
        ScalarType::U32,
        start,
        end,
        ForStep::Add(step),
        body,
    )
}

/// CTA-uniform `u32` halving `for` loop (`for (u32 v = start; v > end; v >>= shift)`).
#[must_use]
pub fn uniform_for_shr(
    var_name: impl Into<String>,
    start: BlockExpr,
    end: BlockExpr,
    shift: u32,
    body: Vec<BlockStmt>,
) -> BlockStmt {
    uniform_for(
        var_name,
        ScalarType::U32,
        start,
        end,
        ForStep::Shr(shift),
        body,
    )
}

/// Lane-predicated region (`if (cond) { body }`).
#[must_use]
pub const fn lane_pred(cond: BlockExpr, body: Vec<LaneStmt>) -> BlockStmt {
    BlockStmt::LanePredicated { cond, body }
}

/// Lane-divergent `if / else` statement.
#[must_use]
pub const fn lane_if(
    cond: BlockExpr,
    then_body: Vec<LaneStmt>,
    else_body: Vec<LaneStmt>,
) -> BlockStmt {
    BlockStmt::LaneIf {
        cond,
        then_body,
        else_body,
    }
}

/// Lane-divergent `for` loop with arbitrary type and [`ForStep`].
#[must_use]
pub fn lane_for(
    var_name: impl Into<String>,
    ty: ScalarType,
    start: BlockExpr,
    end: BlockExpr,
    step: ForStep,
    body: Vec<LaneStmt>,
) -> BlockStmt {
    BlockStmt::LaneFor {
        var: var_name.into(),
        ty,
        start,
        end,
        step,
        unroll: None,
        body,
    }
}

/// Grid/CTA-stride `u32` lane `for` loop (`for (u32 v = start; v < end; v += step)`).
#[must_use]
pub fn grid_stride_for(
    var_name: impl Into<String>,
    start: BlockExpr,
    end: BlockExpr,
    step: BlockExpr,
    body: Vec<LaneStmt>,
) -> BlockStmt {
    lane_for(
        var_name,
        ScalarType::U32,
        start,
        end,
        ForStep::Add(step),
        body,
    )
}

// ============================================================================
// LaneStmt Constructors
// ============================================================================

/// Declares a scalar local variable inside a lane-divergent region.
#[must_use]
pub fn l_let(name: impl Into<String>, ty: ScalarType, expr: BlockExpr) -> LaneStmt {
    LaneStmt::Let {
        name: name.into(),
        ty: BlockType::scalar(ty),
        expr,
    }
}

/// Declares a packed vector local variable inside a lane-divergent region.
#[must_use]
pub fn l_let_vec(
    name: impl Into<String>,
    elem: ScalarType,
    lanes: u8,
    expr: BlockExpr,
) -> LaneStmt {
    LaneStmt::Let {
        name: name.into(),
        ty: BlockType::Vector { elem, lanes },
        expr,
    }
}

/// Declares an `f32` local variable inside a lane-divergent region.
#[must_use]
pub fn l_let_f32(name: impl Into<String>, expr: BlockExpr) -> LaneStmt {
    l_let(name, ScalarType::F32, expr)
}

/// Declares a `u32` local variable inside a lane-divergent region.
#[must_use]
pub fn l_let_u32(name: impl Into<String>, expr: BlockExpr) -> LaneStmt {
    l_let(name, ScalarType::U32, expr)
}

/// Declares a `u64` local variable inside a lane-divergent region.
#[must_use]
pub fn l_let_u64(name: impl Into<String>, expr: BlockExpr) -> LaneStmt {
    l_let(name, ScalarType::U64, expr)
}

/// Declares an `i32` local variable inside a lane-divergent region.
#[must_use]
pub fn l_let_i32(name: impl Into<String>, expr: BlockExpr) -> LaneStmt {
    l_let(name, ScalarType::I32, expr)
}

/// Declares a `bool` local variable inside a lane-divergent region.
#[must_use]
pub fn l_let_bool(name: impl Into<String>, expr: BlockExpr) -> LaneStmt {
    l_let(name, ScalarType::Bool, expr)
}

/// Declares a `u8` local variable inside a lane-divergent region.
#[must_use]
pub fn l_let_u8(name: impl Into<String>, expr: BlockExpr) -> LaneStmt {
    l_let(name, ScalarType::U8, expr)
}

/// Declares an `f16` local variable inside a lane-divergent region.
#[must_use]
pub fn l_let_f16(name: impl Into<String>, expr: BlockExpr) -> LaneStmt {
    l_let(name, ScalarType::F16, expr)
}

/// Declares a `bf16` local variable inside a lane-divergent region.
#[must_use]
pub fn l_let_bf16(name: impl Into<String>, expr: BlockExpr) -> LaneStmt {
    l_let(name, ScalarType::Bf16, expr)
}

/// Declares a thread-private fixed-size local array inside a lane-divergent region.
#[must_use]
pub fn l_local_array(name: impl Into<String>, elem_ty: ScalarType, len: usize) -> LaneStmt {
    LaneStmt::LocalArray {
        name: name.into(),
        elem_ty,
        len,
    }
}

/// Assigns to an existing local variable inside a lane-divergent region.
#[must_use]
pub fn l_assign(name: impl Into<String>, expr: BlockExpr) -> LaneStmt {
    LaneStmt::Assign {
        name: name.into(),
        expr,
    }
}

/// Adds `rhs` into an existing local variable (`name = name + rhs`) inside a lane region.
#[must_use]
pub fn l_add_assign(name: &str, rhs: BlockExpr) -> LaneStmt {
    l_assign(name, var(name) + rhs)
}

/// Accumulates `a * b` into an existing local variable (`name = fma(a, b, name)`) inside a lane region.
#[must_use]
pub fn l_fma_assign(name: &str, a: BlockExpr, b: BlockExpr) -> LaneStmt {
    l_assign(name, fma(a, b, var(name)))
}

/// Stores a scalar value to global memory inside a lane-divergent region.
#[must_use]
pub fn l_store_global(
    buf: impl Into<String>,
    elem_ty: ScalarType,
    index: BlockExpr,
    value: BlockExpr,
) -> LaneStmt {
    LaneStmt::Store {
        space: MemSpace::Global,
        buf: buf.into(),
        elem_ty,
        index,
        value,
        scope: AccessScope::CrossWarp,
        align: AlignProof::Unaligned,
    }
}

/// Encodes an F32 value to BF16 and stores it to global memory inside a lane-divergent region.
#[must_use]
pub fn l_store_bf16(buf: impl Into<String>, index: BlockExpr, f32_val: BlockExpr) -> LaneStmt {
    l_store_global(buf, ScalarType::Bf16, index, f32_val.f32_to_bf16())
}

/// Stores a raw BF16 value to global memory inside a lane-divergent region.
#[must_use]
pub fn l_store_bf16_raw(buf: impl Into<String>, index: BlockExpr, value: BlockExpr) -> LaneStmt {
    l_store_global(buf, ScalarType::Bf16, index, value)
}

/// Encodes an F32 value to F16 and stores it to global memory inside a lane-divergent region.
#[must_use]
pub fn l_store_f16(buf: impl Into<String>, index: BlockExpr, f32_val: BlockExpr) -> LaneStmt {
    l_store_global(buf, ScalarType::F16, index, f32_val.f32_to_f16())
}

/// Stores an F32 value to global memory inside a lane-divergent region.
#[must_use]
pub fn l_store_f32(buf: impl Into<String>, index: BlockExpr, value: BlockExpr) -> LaneStmt {
    l_store_global(buf, ScalarType::F32, index, value)
}

/// Stores a U32 value to global memory inside a lane-divergent region.
#[must_use]
pub fn l_store_u32(buf: impl Into<String>, index: BlockExpr, value: BlockExpr) -> LaneStmt {
    l_store_global(buf, ScalarType::U32, index, value)
}

/// Stores an I32 value to global memory inside a lane-divergent region.
#[must_use]
pub fn l_store_i32(buf: impl Into<String>, index: BlockExpr, value: BlockExpr) -> LaneStmt {
    l_store_global(buf, ScalarType::I32, index, value)
}

/// Stores a U8 value to global memory inside a lane-divergent region.
#[must_use]
pub fn l_store_u8(buf: impl Into<String>, index: BlockExpr, value: BlockExpr) -> LaneStmt {
    l_store_global(buf, ScalarType::U8, index, value)
}

/// Stores a scalar value to shared memory inside a lane-divergent region.
#[must_use]
pub fn l_store_shared(
    buf: impl Into<String>,
    elem_ty: ScalarType,
    index: BlockExpr,
    value: BlockExpr,
    scope: AccessScope,
) -> LaneStmt {
    LaneStmt::Store {
        space: MemSpace::Shared,
        buf: buf.into(),
        elem_ty,
        index,
        value,
        scope,
        align: AlignProof::Unaligned,
    }
}

/// Stores an F32 value to shared memory inside a lane-divergent region.
#[must_use]
pub fn l_store_shared_f32(
    buf: impl Into<String>,
    index: BlockExpr,
    value: BlockExpr,
    scope: AccessScope,
) -> LaneStmt {
    l_store_shared(buf, ScalarType::F32, index, value, scope)
}

/// Stores a U32 value to shared memory inside a lane-divergent region.
#[must_use]
pub fn l_store_shared_u32(
    buf: impl Into<String>,
    index: BlockExpr,
    value: BlockExpr,
    scope: AccessScope,
) -> LaneStmt {
    l_store_shared(buf, ScalarType::U32, index, value, scope)
}

/// Stores an I32 value to shared memory inside a lane-divergent region.
#[must_use]
pub fn l_store_shared_i32(
    buf: impl Into<String>,
    index: BlockExpr,
    value: BlockExpr,
    scope: AccessScope,
) -> LaneStmt {
    l_store_shared(buf, ScalarType::I32, index, value, scope)
}

/// Stores a scalar value to a thread-private local array inside a lane-divergent region.
#[must_use]
pub fn l_store_local(
    buf: impl Into<String>,
    elem_ty: ScalarType,
    index: BlockExpr,
    value: BlockExpr,
) -> LaneStmt {
    LaneStmt::Store {
        space: MemSpace::Register,
        buf: buf.into(),
        elem_ty,
        index,
        value,
        scope: AccessScope::DisjointPerLane,
        align: AlignProof::Unaligned,
    }
}

/// Packed 4-way signed 8-bit integer dot-product accumulate (`acc + dot4_i8(a, b)`).
#[must_use]
pub fn dot4_i8(a: BlockExpr, b: BlockExpr, acc: BlockExpr) -> BlockExpr {
    BlockExpr::Dot4I8 {
        a: Box::new(a),
        b: Box::new(b),
        acc: Box::new(acc),
    }
}

/// CTA-level atomic add to shared `u32` allocation, optionally writing the old value to `dst`.
#[must_use]
pub fn atomic_add_shared_u32(
    dst: Option<&str>,
    buf: impl Into<String>,
    index: BlockExpr,
    value: BlockExpr,
) -> BlockStmt {
    BlockStmt::AtomicRmw {
        dst: dst.map(str::to_owned),
        space: MemSpace::Shared,
        buf: buf.into(),
        elem_ty: ScalarType::U32,
        index,
        value,
        op: AtomicOp::Add,
    }
}

/// CTA-level atomic add to shared `f32` allocation, optionally writing the old value to `dst`.
#[must_use]
pub fn atomic_add_shared_f32(
    dst: Option<&str>,
    buf: impl Into<String>,
    index: BlockExpr,
    value: BlockExpr,
) -> BlockStmt {
    BlockStmt::AtomicRmw {
        dst: dst.map(str::to_owned),
        space: MemSpace::Shared,
        buf: buf.into(),
        elem_ty: ScalarType::F32,
        index,
        value,
        op: AtomicOp::Add,
    }
}

/// CTA-level atomic add to global `u32` buffer, optionally writing the old value to `dst`.
#[must_use]
pub fn atomic_add_global_u32(
    dst: Option<&str>,
    buf: impl Into<String>,
    index: BlockExpr,
    value: BlockExpr,
) -> BlockStmt {
    BlockStmt::AtomicRmw {
        dst: dst.map(str::to_owned),
        space: MemSpace::Global,
        buf: buf.into(),
        elem_ty: ScalarType::U32,
        index,
        value,
        op: AtomicOp::Add,
    }
}

/// CTA-level atomic add to global `f32` buffer, optionally writing the old value to `dst`.
#[must_use]
pub fn atomic_add_global_f32(
    dst: Option<&str>,
    buf: impl Into<String>,
    index: BlockExpr,
    value: BlockExpr,
) -> BlockStmt {
    BlockStmt::AtomicRmw {
        dst: dst.map(str::to_owned),
        space: MemSpace::Global,
        buf: buf.into(),
        elem_ty: ScalarType::F32,
        index,
        value,
        op: AtomicOp::Add,
    }
}

/// Lane-level atomic add to shared `u32` allocation, optionally writing the old value to `dst`.
#[must_use]
pub fn l_atomic_add_shared_u32(
    dst: Option<&str>,
    buf: impl Into<String>,
    index: BlockExpr,
    value: BlockExpr,
) -> LaneStmt {
    LaneStmt::AtomicRmw {
        dst: dst.map(str::to_owned),
        space: MemSpace::Shared,
        buf: buf.into(),
        elem_ty: ScalarType::U32,
        index,
        value,
        op: AtomicOp::Add,
    }
}

/// Lane-level atomic add to shared `f32` allocation, optionally writing the old value to `dst`.
#[must_use]
pub fn l_atomic_add_shared_f32(
    dst: Option<&str>,
    buf: impl Into<String>,
    index: BlockExpr,
    value: BlockExpr,
) -> LaneStmt {
    LaneStmt::AtomicRmw {
        dst: dst.map(str::to_owned),
        space: MemSpace::Shared,
        buf: buf.into(),
        elem_ty: ScalarType::F32,
        index,
        value,
        op: AtomicOp::Add,
    }
}

/// Lane-level atomic add to global `u32` buffer, optionally writing the old value to `dst`.
#[must_use]
pub fn l_atomic_add_global_u32(
    dst: Option<&str>,
    buf: impl Into<String>,
    index: BlockExpr,
    value: BlockExpr,
) -> LaneStmt {
    LaneStmt::AtomicRmw {
        dst: dst.map(str::to_owned),
        space: MemSpace::Global,
        buf: buf.into(),
        elem_ty: ScalarType::U32,
        index,
        value,
        op: AtomicOp::Add,
    }
}

/// Lane-level atomic add to global `f32` buffer, optionally writing the old value to `dst`.
#[must_use]
pub fn l_atomic_add_global_f32(
    dst: Option<&str>,
    buf: impl Into<String>,
    index: BlockExpr,
    value: BlockExpr,
) -> LaneStmt {
    LaneStmt::AtomicRmw {
        dst: dst.map(str::to_owned),
        space: MemSpace::Global,
        buf: buf.into(),
        elem_ty: ScalarType::F32,
        index,
        value,
        op: AtomicOp::Add,
    }
}

/// Lane-divergent `if / else` inside a lane region.
#[must_use]
pub const fn l_if(cond: BlockExpr, then_body: Vec<LaneStmt>, else_body: Vec<LaneStmt>) -> LaneStmt {
    LaneStmt::If {
        cond,
        then_body,
        else_body,
    }
}

/// Lane-divergent `if` without an `else` branch inside a lane region.
#[must_use]
pub const fn l_when(cond: BlockExpr, then_body: Vec<LaneStmt>) -> LaneStmt {
    LaneStmt::If {
        cond,
        then_body,
        else_body: Vec::new(),
    }
}

/// Lane-divergent `for` loop inside a lane region.
#[must_use]
pub fn l_for(
    var_name: impl Into<String>,
    ty: ScalarType,
    start: BlockExpr,
    end: BlockExpr,
    step: ForStep,
    body: Vec<LaneStmt>,
) -> LaneStmt {
    LaneStmt::For {
        var: var_name.into(),
        ty,
        start,
        end,
        step,
        unroll: None,
        body,
    }
}

/// Lane-divergent `u32` additive `for` loop inside a lane region.
#[must_use]
pub fn l_for_u32(
    var_name: impl Into<String>,
    start: BlockExpr,
    end: BlockExpr,
    step: BlockExpr,
    body: Vec<LaneStmt>,
) -> LaneStmt {
    l_for(
        var_name,
        ScalarType::U32,
        start,
        end,
        ForStep::Add(step),
        body,
    )
}

/// Lane-divergent `u32` additive `for` loop with an explicit unroll hint.
#[must_use]
pub fn l_for_u32_unroll(
    var_name: impl Into<String>,
    start: BlockExpr,
    end: BlockExpr,
    step: BlockExpr,
    unroll: u32,
    body: Vec<LaneStmt>,
) -> LaneStmt {
    LaneStmt::For {
        var: var_name.into(),
        ty: ScalarType::U32,
        start,
        end,
        step: ForStep::Add(step),
        unroll: Some(unroll),
        body,
    }
}

// ============================================================================
// High-Level Kernel Combinators
// ============================================================================

/// Constructs a [`BlockKernel`] with default disabled PDL and empty `pdl_readonly_buffers`
/// (populated automatically by `try_lower_to_block_ir`).
#[must_use]
pub fn mk_kernel(
    name: &str,
    abi: KernelAbi,
    launch: LaunchGeometry,
    shared_allocs: Vec<SharedAlloc>,
    body: Vec<BlockStmt>,
) -> BlockKernel {
    BlockKernel {
        name: name.to_owned(),
        abi,
        pdl_readonly_buffers: BTreeSet::new(),
        launch,
        pdl: PdlPolicy::disabled(),
        shared_allocs,
        body,
    }
}

/// Statically initialized `f16` LUT in CTA shared / threadgroup memory (e.g. NVFP4 E2M1 table).
#[must_use]
pub fn shared_lut_f16(
    name: impl Into<String>,
    offset_bytes: usize,
    values: impl Into<Vec<f64>>,
) -> SharedAlloc {
    SharedAlloc::with_init_values(name, ScalarType::F16, values.into(), offset_bytes)
}

/// Statically initialized `f32` LUT in CTA shared / threadgroup memory.
#[must_use]
pub fn shared_lut_f32(
    name: impl Into<String>,
    offset_bytes: usize,
    values: impl Into<Vec<f64>>,
) -> SharedAlloc {
    SharedAlloc::with_init_values(name, ScalarType::F32, values.into(), offset_bytes)
}

/// Compile-time `if / else` at CTA scope (eliminated by Pass 0 before Pass 1–4 & emission).
#[must_use]
pub const fn comptime_if(
    cond: BlockExpr,
    then_body: Vec<BlockStmt>,
    else_body: Vec<BlockStmt>,
) -> BlockStmt {
    BlockStmt::ComptimeIf {
        cond,
        then_body,
        else_body,
    }
}

/// Compile-time unrolled `for` loop at CTA scope (unrolled by Pass 0 before Pass 1–4 & emission).
#[must_use]
pub fn comptime_for(
    var_name: impl Into<String>,
    start: BlockExpr,
    end: BlockExpr,
    body: Vec<BlockStmt>,
) -> BlockStmt {
    BlockStmt::ComptimeFor {
        var: var_name.into(),
        start,
        end,
        body,
    }
}

/// Compile-time `if / else` inside a lane-divergent region (eliminated by Pass 0).
#[must_use]
pub const fn l_comptime_if(
    cond: BlockExpr,
    then_body: Vec<LaneStmt>,
    else_body: Vec<LaneStmt>,
) -> LaneStmt {
    LaneStmt::ComptimeIf {
        cond,
        then_body,
        else_body,
    }
}

/// Compile-time unrolled `for` loop inside a lane-divergent region (unrolled by Pass 0).
#[must_use]
pub fn l_comptime_for(
    var_name: impl Into<String>,
    start: BlockExpr,
    end: BlockExpr,
    body: Vec<LaneStmt>,
) -> LaneStmt {
    LaneStmt::ComptimeFor {
        var: var_name.into(),
        start,
        end,
        body,
    }
}

/// Constructs a first-class backend-lowered CTA matrix tile MMA (`C (+)= A @ B^T` or `A @ B`)
/// over shared tiles (`SharedTile` x `SharedTile` -> `c_shared` `f32` accumulator tile).
#[expect(
    clippy::too_many_arguments,
    reason = "Explicit tile dimensions, operand buffers, types, and accumulation mode."
)]
#[must_use]
pub fn tile_mma_shared(
    label: impl Into<String>,
    m: u32,
    n: u32,
    k: u32,
    a_buf: impl Into<String>,
    a_ty: ScalarType,
    b_buf: impl Into<String>,
    b_ty: ScalarType,
    c_shared: impl Into<String>,
    transpose_b: bool,
    zero_init_c: bool,
) -> BlockStmt {
    BlockStmt::MmaTile(MmaTileOp {
        label: label.into(),
        m,
        n,
        k,
        a_src: MmaSourceKind::SharedTile,
        b_src: MmaSourceKind::SharedTile,
        a_buf: a_buf.into(),
        b_buf: b_buf.into(),
        in_dynamic_loop: false,
        compute: Some(Box::new(TileMmaCompute {
            c_shared: c_shared.into(),
            direct_dst: None,
            a_ty,
            b_ty,
            transpose_b,
            lda: u32_lit(k),
            ldb: u32_lit(if transpose_b { k } else { n }),
            a_offset: u32_lit(0),
            b_offset: u32_lit(0),
            m_valid: u32_lit(m),
            n_valid: u32_lit(n),
            zero_init_c,
        })),
        fast_body: Vec::new(),
        tail_guard: MmaTailGuard::StaticallyFull,
    })
}

/// High-level 1D elementwise kernel combinator:
/// emits `idx = blockIdx.x * blockDim.x + threadIdx.x; if (idx < count_param) { body_fn(idx) }`.
///
/// The closure receives `var("idx")` (`u32`) as its argument; callers can cast `.to_u64()` when
/// indexing wide buffers or pass it directly.
#[must_use]
pub fn elementwise_1d(
    name: &str,
    abi: KernelAbi,
    launch: LaunchGeometry,
    count_param: &str,
    body_fn: impl FnOnce(BlockExpr) -> Vec<LaneStmt>,
) -> BlockKernel {
    let idx_expr = var("idx");
    let body = vec![
        let_u32("idx", bid_x() * bdim_x() + tid_x()),
        lane_pred(idx_expr.clone().lt(var(count_param)), body_fn(idx_expr)),
    ];
    mk_kernel(name, abi, launch, Vec::new(), body)
}

/// High-level 1D row-per-CTA kernel combinator:
/// emits `row = blockIdx.x; if (row >= rows_param) return; row_base = u64(row) * u64(dim_param);`
/// followed by the caller's CTA statements receiving `(row, row_base)`.
#[must_use]
pub fn row_reduce_1d(
    name: &str,
    abi: KernelAbi,
    launch: LaunchGeometry,
    rows_param: &str,
    dim_param: &str,
    shared_allocs: Vec<SharedAlloc>,
    body_fn: impl FnOnce(BlockExpr, BlockExpr) -> Vec<BlockStmt>,
) -> BlockKernel {
    let row = var("row");
    let row_base = var("row_base");
    let mut body = vec![
        let_u32("row", bid_x()),
        early_return_if(row.clone().ge(var(rows_param))),
        let_u64("row_base", row.clone().to_u64() * var(dim_param).to_u64()),
    ];
    body.extend(body_fn(row, row_base));
    mk_kernel(name, abi, launch, shared_allocs, body)
}
